//! The terminal owns the file. Only explicitly changed bodies go back to
//! the daemon, with the exact revisions the operator saw.
use super::*;
use polylogue_model::{
    Reference,
    annotation::AnnotationFact,
    markdown::{Block, BlockBody, parse_note_blocks, print_block},
    user::StaleBase,
};
use std::fs;

#[cfg(test)]
mod tests;

type Change = (String, String);
fn note(reference: &str, text: &str) -> Block {
    Block {
        slot: Some(reference.to_owned()),
        body: BlockBody::Text {
            annotation: reference.to_owned(),
            label: "note".into(),
            text: text.to_owned(),
        },
    }
}
fn print_notes(notes: &[Block]) -> String {
    notes.iter().map(print_block).collect::<Vec<_>>().join("\n")
}
fn changes(notes: &[Block], text: &str) -> Result<Vec<Change>, String> {
    let parsed = parse_note_blocks(text).map_err(|e| e.to_string())?;
    if parsed.len() != notes.len() {
        return Err("keep each note marker in place".into());
    }
    let mut changes = Vec::new();
    for (original, edited) in notes.iter().zip(parsed) {
        let (
            BlockBody::Text {
                annotation: base,
                text: before,
                ..
            },
            BlockBody::Text {
                annotation, text, ..
            },
        ) = (&original.body, edited.body)
        else {
            return Err("keep each note marker in place".into());
        };
        if &annotation != base || edited.slot != original.slot {
            return Err("a note marker changed".into());
        }
        if before.trim_matches('\n').trim_end() != text {
            changes.push((annotation, text));
        }
    }
    Ok(changes)
}
fn retry(changed: Vec<Change>, refused: &[StaleBase]) -> Result<Vec<Block>, String> {
    refused
        .iter()
        .map(|issue| {
            let (_, text) = changed
                .iter()
                .find(|(base, _)| base == &issue.reference)
                .ok_or("unexpected refused revision")?;
            let [current] = issue.current.as_slice() else {
                return Err(format!(
                    "{} has no unique current revision",
                    issue.reference
                ));
            };
            let mut block = note(current, text);
            if let BlockBody::Text { label, .. } = &mut block.body {
                *label = format!(
                    "refused: {} changed; edit the retained text to submit against {current}",
                    issue.reference
                );
            }
            Ok(block)
        })
        .collect()
}

fn checkout(page: &polylogue_model::read::ReadPage) -> Result<Vec<Block>, String> {
    use polylogue_model::read::ItemKind;
    let mut notes = Vec::new();
    for item in &page.document.items {
        let ItemKind::Other { type_name, data } = &item.kind else {
            return Err("edit requires annotations or a page".into());
        };
        let record = &data["record"];
        let fact = match type_name.as_str() {
            "authored" => {
                let selected = data["selection"]["selected"]
                    .as_str()
                    .ok_or("missing selected revision")?;
                let Some(Reference::Annotation(base)) = Reference::parse(selected).ok() else {
                    return Err("expected an annotation".into());
                };
                let id = base.revision.ok_or("missing revision")?;
                record["prepared"]["effect"]["annotations"]
                    .as_array()
                    .and_then(|rows| {
                        rows.iter()
                            .find(|row| row["id"] == id && row["root"] == base.root)
                    })
            }
            "annotation" => record.get("annotation"),
            _ => None,
        }
        .ok_or("expected the selected annotation revision")?;
        let fact: AnnotationFact =
            serde_json::from_value(fact.clone()).map_err(|e| e.to_string())?;
        let text = fact
            .text()
            .ok_or("the selected annotation has no editable text")?;
        notes.push(note(&fact.reference().to_string(), text));
    }
    if notes.is_empty() {
        return Err("no notes selected".into());
    }
    changes(&notes, &print_notes(&notes))?;
    Ok(notes)
}

fn open(editor: &str, path: &std::path::Path, before: &str) -> Result<String, String> {
    fs::write(path, before).map_err(|e| e.to_string())?;
    let status = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!(r#"{editor} "$1""#))
        .arg("polylogue-edit")
        .arg(path)
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("editor exited with {status}"));
    }
    fs::read_to_string(path).map_err(|e| e.to_string())
}

fn exchange(daemon: &crate::client::Address, req: &RunnableRequest) -> Result<LineAnswer, String> {
    let answer = call(daemon, req).map_err(|e| e.message)?;
    decoded(&answer).map_err(|e| e.message)
}
fn outcome(line: &LineAnswer) -> Result<&StepOutcome, String> {
    let LineAnswer::Steps(batch) = line else {
        return Err("expected a step reply".into());
    };
    batch
        .steps
        .first()
        .map(|report| &report.outcome)
        .ok_or_else(|| "missing step reply".into())
}

pub(super) fn run(req: RunnableRequest, client: &crate::config::Client) -> Result<(), String> {
    let editor = client
        .editor
        .as_deref()
        .ok_or("set VISUAL or EDITOR to edit notes")?;
    edit(req, client, |path, before| open(editor, path, before))
}

fn edit(
    mut req: RunnableRequest,
    client: &crate::config::Client,
    mut edit_file: impl FnMut(&std::path::Path, &str) -> Result<String, String>,
) -> Result<(), String> {
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut is_page = req.arguments["selection"]
        .as_str()
        .is_some_and(|s| matches!(Reference::parse(s), Ok(Reference::Page(_))));
    let mut read = req.clone();
    read.request_id = polylogue_store::user_writes::new_request_id();
    read.arguments["steps"] = json!([{"verb":"read","budget":null}]);
    read.arguments.as_object_mut().unwrap().remove("all");
    let line = exchange(&daemon, &read)?;
    let StepOutcome::Done {
        reply: StepAnswer::Read(page),
        ..
    } = outcome(&line)?
    else {
        return Err(crate::cli::print::line(
            &line,
            command_surface::TextStyle::Plain,
        ));
    };
    if page.document.footer.next.is_some() {
        return Err("incomplete working copy; select a narrower set of notes".into());
    }
    let mut notes = if is_page { Vec::new() } else { checkout(page)? };
    if notes.len() > 1
        && req.arguments["all"] != true
        && req.arguments["references"]
            .as_array()
            .is_none_or(Vec::is_empty)
    {
        return Err("edit of several query rows needs --all".into());
    }
    let mut before = if is_page {
        crate::cli::print::read(page, command_surface::Via::Cli)
    } else {
        print_notes(&notes)
    };
    let original = is_page
        .then(|| polylogue_model::markdown::parse_working_copy(&before))
        .transpose()
        .map_err(|e| e.to_string())?;
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("edit.md");
    let result = (|| {
        loop {
            let edited = edit_file(&path, &before)?;
            if edited == before {
                return Ok(());
            }
            let mut changed = Vec::new();
            if is_page {
                let copy = match polylogue_model::markdown::parse_working_copy(&edited) {
                    Ok(copy) => copy,
                    Err(error) => {
                        eprintln!("{}", polylogue_render::terminal::escape(&error.to_string()));
                        before = edited;
                        continue;
                    }
                };
                let original = original.as_ref().expect("page was checked out");
                changed.extend(
                    copy.blocks
                        .into_iter()
                        .filter(|block| !original.blocks.contains(block))
                        .filter_map(|b| match b.body {
                            BlockBody::Text {
                                annotation, text, ..
                            } => Some((annotation, text)),
                            _ => None,
                        }),
                );
                req.arguments["steps"][0]["text"] = json!(edited);
            } else {
                changed = match changes(&notes, &edited) {
                    Ok(changes) => changes,
                    Err(error) => {
                        eprintln!("{}", polylogue_render::terminal::escape(&error));
                        before = edited;
                        continue;
                    }
                };
                if changed.is_empty() {
                    return Ok(());
                }
                req.arguments.as_object_mut().unwrap().remove("selection");
                let (refs, texts): (Vec<_>, Vec<_>) = changed.iter().cloned().unzip();
                req.arguments["references"] = json!(refs);
                req.arguments["steps"][0]["replacements"] = json!(texts);
            }
            let reply = exchange(&daemon, &req)?;
            print!(
                "{}",
                crate::cli::print::line(&reply, command_surface::TextStyle::Plain)
            );
            match outcome(&reply)? {
                StepOutcome::Done {
                    reply: StepAnswer::Revised(report),
                    ..
                } if report.refused.is_empty() => return Ok(()),
                StepOutcome::Done {
                    reply: StepAnswer::Revised(report),
                    ..
                } => {
                    // Only the refused proposals remain editable. Replaying
                    // the original page would insert its new paragraphs twice.
                    notes = retry(changed, &report.refused)?;
                    is_page = false;
                    req.arguments["steps"][0] = json!({"verb":"edit"});
                    before = print_notes(&notes);
                }
                StepOutcome::Failed { error, .. }
                    if matches!(
                        error.code.as_deref(),
                        Some("conflict" | "bad_value" | "bad_request")
                    ) =>
                {
                    eprintln!("{}", polylogue_render::terminal::escape(&error.message));
                    if !changed.is_empty() && error.code.as_deref() == Some("conflict") {
                        // A wholly stale write commits no receipt. Read the roots
                        // again, preserving each proposed body until the editor
                        // explicitly changes it against the new revision.
                        let mut refused = Vec::new();
                        for (base, _) in &changed {
                            let Ok(Reference::Annotation(old)) = Reference::parse(base) else {
                                return Err("expected an annotation".into());
                            };
                            let mut current = read.clone();
                            current.request_id = polylogue_store::user_writes::new_request_id();
                            current.arguments = json!({"selection":format!("annotation:{}",old.root),"steps":read.arguments["steps"]});
                            let line = exchange(&daemon, &current)?;
                            let StepOutcome::Done {
                                reply: StepAnswer::Read(page),
                                ..
                            } = outcome(&line)?
                            else {
                                return Err("cannot read current revision".into());
                            };
                            let heads =
                                checkout(page)?.into_iter().filter_map(|b| b.slot).collect();
                            refused.push(StaleBase {
                                reference: base.clone(),
                                current: heads,
                            });
                        }
                        notes = retry(changed, &refused)?;
                        is_page = false;
                        req.arguments["steps"][0] = json!({"verb":"edit"});
                        before = print_notes(&notes);
                    } else {
                        before = edited;
                    }
                }
                _ => return Err("some edits were refused".to_string()),
            }
            req.request_id = polylogue_store::user_writes::new_request_id();
        }
    })();
    result.map_err(|e: String| {
        format!(
            "{e}. Working copy retained at {}",
            dir.keep().join("edit.md").display()
        )
    })
}
