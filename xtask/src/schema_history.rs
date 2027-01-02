//! `schema-history --base REV`: a stored layout only moves forward
//! (docs/archive.md, "How the stored layout changes"). A numbered SQL file
//! that the base has stays as it is, and no index group's rule goes down. A
//! group whose rule went up may have other files, since its tables are made
//! again. A tree committed onto a newer parent can undo a step while every
//! test passes, since no test sees the parent.
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

const SCHEMA: &str = "crates/store/src/schema";
const RULES: &str = "index/rules.json";
// The author set by devkit's landing queue for each staged squash.
const QUEUE_AUTHOR: &str = "landing-queue@users.noreply.github.com";

/// The stored layouts one tree declares: the SQL in archive and index directories
/// without its comments and spacing, and the index groups' rules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Layouts {
    pub files: BTreeMap<String, String>,
    pub rules: BTreeMap<String, u64>,
}

/// Keep quoted names and literal values exactly as the release wrote them.
fn words(sql: &str) -> String {
    polylogue_model::sql_text::schema_tokens(sql)
        .collect::<Vec<_>>()
        .join(" ")
}

/// What in `head` goes back from `base`, one line each; empty when nothing
/// does.
pub(crate) fn steps_back(base: &Layouts, head: &Layouts) -> Vec<String> {
    let mut found = Vec::new();
    for (group, &was) in &base.rules {
        if let Some(&now) = head.rules.get(group)
            && now < was
        {
            found.push(format!(
                "the rule of index group `{group}` went from {was} to {now}"
            ));
        }
    }
    for (path, sql) in &base.files {
        if let Some((group, _)) = path
            .strip_prefix("index/")
            .and_then(|path| path.split_once('/'))
            && head.rules.get(group) != base.rules.get(group)
        {
            continue;
        }
        match head.files.get(path) {
            Some(now) if now == sql => {}
            Some(_) => found.push(format!("{path} was edited: add the next numbered file")),
            None => found.push(format!("{path} was removed")),
        }
    }
    found
}

/// The layouts in the tree of `rev`. A tree without [`RULES`] is from before
/// numbered files and declares nothing.
fn layouts_at(root: &Path, rev: &str) -> Result<Layouts, String> {
    let listing = git(
        root,
        &[
            "ls-tree",
            "-r",
            "--name-only",
            rev,
            "--",
            &format!("{SCHEMA}/"),
        ],
    )?;
    let show = |path: &str| git(root, &["show", &format!("{rev}:{SCHEMA}/{path}")]);
    let paths: Vec<&str> = listing
        .lines()
        .filter_map(|path| path.strip_prefix(SCHEMA)?.strip_prefix('/'))
        .collect();
    if !paths.contains(&RULES) {
        return Ok(Layouts::default());
    }
    Ok(Layouts {
        rules: serde_json::from_str(&show(RULES)?)
            .map_err(|error| format!("{RULES} of {rev}: {error}"))?,
        files: paths
            .into_iter()
            // Layouts belong to subdirectories. Include unnumbered files
            // inside a group too (the search files have their own schema).
            .filter(|path| path.contains('/') && path.ends_with(".sql"))
            .map(|path| Ok((path.to_owned(), words(&show(path)?))))
            .collect::<Result<_, String>>()?,
    })
}

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .map_err(|error| format!("git {}: {error}", args.join(" ")))?;
    if !output.status.success() {
        return Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|error| format!("git {}: {error}", args.join(" ")))
}

/// Compares the checkout's HEAD with `base`; prints each step back.
pub(crate) fn check(base: &str) -> Result<(), String> {
    check_transition(Path::new("."), base, "HEAD")
}

/// A queue batch may publish any prefix. A branch is published as one squash
/// on `merge_base`, so its own commits in between do not count. The host's
/// merge check passes the merge base itself, never master's tip: a file
/// released there since would look removed. Without one, or when it is HEAD
/// itself, HEAD is a published commit and is compared with the one before it.
pub(crate) fn check_head(root: &Path, merge_base: Option<&str>) -> Result<(), String> {
    if git(root, &["show", "-s", "--format=%ae", "HEAD"])?.trim() == QUEUE_AUTHOR {
        check_staging(root)
    } else {
        let head = git(root, &["rev-parse", "HEAD"])?;
        let base = merge_base.filter(|base| *base != head.trim());
        check_transition(root, base.unwrap_or("HEAD^1"), "HEAD")
    }
}

/// Each squash can become a published commit, so check each actual transition
/// through the fixed first parent of the first staged squash.
pub(crate) fn check_staging(root: &Path) -> Result<(), String> {
    let mut head = git(root, &["rev-parse", "HEAD"])?.trim().to_owned();
    let mut found = false;
    while git(root, &["show", "-s", "--format=%ae", &head])?.trim() == QUEUE_AUTHOR {
        let parent = git(root, &["rev-parse", "--verify", &format!("{head}^1")])?;
        let parent = parent.trim();
        check_transition(root, parent, &head)?;
        found = true;
        head = parent.to_owned();
    }
    if !found {
        return Err("HEAD is not a landing queue squash commit".into());
    }
    Ok(())
}

fn check_transition(root: &Path, base: &str, head: &str) -> Result<(), String> {
    let (before, after) = (layouts_at(root, base)?, layouts_at(root, head)?);
    let found = steps_back(&before, &after);
    if found.is_empty() {
        println!(
            "schema history: {} SQL files on {head}, {} on {base}; nothing goes back",
            after.files.len(),
            before.files.len()
        );
        return Ok(());
    }
    for line in &found {
        eprintln!("schema history: {line}");
    }
    Err(format!(
        "the stored layouts on {head} go back from {base}: an archive or index made by {base} would not open"
    ))
}

#[cfg(test)]
mod tests;
