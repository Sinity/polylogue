//! Allocate the page records first so links within a folder name immutable
//! roots even when the destination file sorts after its first mention.
use super::*;
use crate::protocol::{
    line::{Rows, Step},
    steps::{ImportLinesStep, TagStep},
};
use polylogue_model::{
    markdown::{self, BlockBody},
    page::{order_suffix, position_at_end},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

fn markdown_file(path: &Path) -> bool {
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(polylogue_sources::origin::Package::root_name)
    {
        return false;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown"))
}

fn collect(paths: &[PathBuf]) -> Result<BTreeSet<PathBuf>, Failure> {
    let mut files = BTreeSet::new();
    let mut dirs = Vec::new();
    for path in paths {
        if path.is_dir() {
            dirs.push(path.clone());
        } else if markdown_file(path) {
            files.insert(path.clone());
        } else {
            return Ok(BTreeSet::new());
        }
    }
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).map_err(Failure::io)? {
            let entry = entry.map_err(Failure::io)?;
            let kind = entry.file_type().map_err(Failure::io)?;
            if kind.is_dir() {
                dirs.push(entry.path());
            } else if kind.is_file() {
                // Leave mixed inputs together for the archive importer.
                // A provider export can contain Markdown sidecars.
                if !markdown_file(&entry.path()) {
                    return Ok(BTreeSet::new());
                }
                files.insert(entry.path());
            }
        }
    }
    Ok(files)
}

struct File {
    path: PathBuf,
    name: String,
    title: Option<String>,
    tags: Vec<String>,
    body: String,
}

fn scalar(value: &str) -> String {
    let s = value.trim();
    for quote in ['"', '\''] {
        if let Some(text) = s.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return text.to_owned();
        }
    }
    s.to_owned()
}
fn file(path: PathBuf, source: String, notes: &mut Vec<String>) -> Result<File, Failure> {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(markdown::page_name)
        .filter(|name| valid_page_name(name))
        .ok_or_else(|| Failure::bad_value(format!("{} needs a page name", path.display())))?;
    let mut file = File {
        path,
        name,
        title: None,
        tags: Vec::new(),
        body: source,
    };
    if file.body.lines().next() != Some("---") {
        return Ok(file);
    }
    let mut lines = file.body.split_inclusive('\n');
    let mut offset = lines.next().unwrap_or_default().len();
    let mut list = "";
    for line in lines {
        offset += line.len();
        let line = line.trim();
        if line == "---" {
            file.body.drain(..offset);
            return Ok(file);
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(item) = line.strip_prefix("- ") {
            match list {
                "tags" => file.tags.push(scalar(item)),
                "aliases" => continue,
                _ => return Err(Failure::bad_value("unexpected front matter list")),
            }
            continue;
        }
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| Failure::bad_value("expected key: value in Markdown front matter"))?;
        list = key.trim();
        match list {
            "title" => file.title = Some(scalar(value)),
            "tags" => file.tags.extend(
                value
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .split(',')
                    .map(scalar)
                    .filter(|tag| !tag.is_empty()),
            ),
            "aliases" => notes.push(format!(
                "{}: ignored aliases because a page has one name",
                file.name
            )),
            _ => {
                return Err(Failure::bad_value(format!(
                    "unsupported front matter field {list}"
                )));
            }
        }
    }
    Err(Failure::bad_value("unterminated Markdown front matter"))
}

pub(crate) fn markdown_import(
    paths: &[PathBuf],
    request: &str,
) -> Result<Option<(Rows, Vec<String>)>, Failure> {
    let paths = collect(paths)?;
    if paths.is_empty() {
        return Ok(None);
    }
    let mut files = Vec::new();
    let mut notes = Vec::new();
    let mut names = BTreeSet::new();
    let single = paths.len() == 1;
    for path in paths {
        let source = std::fs::read_to_string(&path).map_err(|error| {
            Failure::bad_value(format!("cannot read {}: {error}", path.display()))
        })?;
        if source.lines().next() == Some("---")
            && source
                .lines()
                .skip(1)
                .take_while(|line| *line != "---")
                .any(|line| line.starts_with("record:") || line.starts_with("page:"))
        {
            if !single {
                return Err(Failure::bad_value("check in one working copy at a time"));
            }
            let copy = markdown::parse_working_copy(&source)
                .map_err(|e| Failure::bad_value(e.to_string()))?;
            let page = copy
                .record
                .split_once('@')
                .ok_or_else(|| Failure::bad_value("expected an exact page record"))?
                .0;
            return Ok(Some((
                Rows {
                    selection: Some(page.into()),
                    steps: vec![Step::Edit(EditStep {
                        text: Some(source),
                        ..Default::default()
                    })],
                    ..Default::default()
                },
                notes,
            )));
        }
        let file = file(path, source, &mut notes)?;
        if !names.insert(file.name.clone()) {
            return Err(Failure::conflict(format!(
                "two files name page:{}",
                file.name
            )));
        }
        files.push(file);
    }
    let mut statements = Vec::new();
    let mut roots = BTreeMap::new();
    // A page with content or tags always has more than one statement.
    let count = files.len()
        + files
            .iter()
            .filter(|f| !f.body.trim().is_empty() || !f.tags.is_empty())
            .count();
    for file in &files {
        let mut record = default_page(&file.name);
        if let Some(title) = &file.title {
            record.value.as_mut().expect("page has a value")["title"] = title.clone().into();
        }
        statements.push(record);
        roots.insert(
            file.path.clone(),
            write_id(request, statements.len(), count),
        );
    }
    for file in files {
        let page = &roots[&file.path];
        for name in file.tags {
            let mut tag = super::super::annotate::tag(&TagStep { name })?;
            tag.links.push(NewAnnotationLink {
                role: LinkRole::About,
                reference: page_reference(page),
            });
            statements.push(tag);
        }
        let text = markdown::imported_links(&file.body, |destination| {
            let path = file.path.parent()?.join(destination);
            roots
                .get(&path)
                .map(|root| page_reference(root).to_string())
        });
        let mut parent = None;
        let mut last = None;
        for block in markdown::markdown_blocks(&markdown::wiki_links(&text)) {
            let item = working_copy::new_item(&block.body)?;
            let first = write_id(request, statements.len() + 1, count);
            let heading = matches!(block.body, BlockBody::Heading { .. });
            if heading {
                parent = None;
            }
            let position = position_at_end(&[], None, last.as_ref(), order_suffix(request));
            statements
                .extend(item.statements(page, parent.as_deref(), &first, || position.clone()));
            last = Some(position);
            if heading {
                parent = Some(first);
            }
        }
    }
    let mut lines = String::new();
    for statement in statements {
        polylogue_store::annotations::check_statement(&statement)?;
        lines.push_str(&serde_json::to_string(&statement).map_err(Failure::internal)?);
        lines.push('\n');
    }
    Ok(Some((
        Rows {
            steps: vec![Step::ImportLines(ImportLinesStep { lines })],
            ..Default::default()
        },
        notes,
    )))
}
