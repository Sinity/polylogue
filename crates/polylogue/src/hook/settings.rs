//! Merge only the hook commands this installer owns, into Claude Code's
//! `settings.json` or Codex's `hooks.json` (the same layout). Hermes reads
//! its hooks from `config.yaml`; `settings_path` returns the entry to add.

use super::Harness;
use polylogue_model::live::channel::{self, HARNESSES};
use serde_json::{Value, json};
use std::io;
use std::path::{Path, PathBuf};

mod parse;
mod spans;

/// The harness's declaration: its hook events with the rest of what it
/// offers (`polylogue_model::live::channel`).
fn declared(harness: Harness) -> &'static channel::Harness {
    harness.declaration()
}

/// The harness's hook settings file in its configured directory.
pub fn settings_path(
    harness: Harness,
    config: &polylogue_engine::Config,
) -> Result<PathBuf, String> {
    match harness {
        Harness::ClaudeCode => Ok(config
            .root(polylogue_sources::claude_code::ROOT)
            .join("settings.json")),
        Harness::Codex => Ok(config.root(polylogue_sources::codex::ROOT).join("hooks.json")),
        Harness::GeminiCli => Ok(config.root(polylogue_sources::origin::Root::HOME).join(".gemini/settings.json")),
        Harness::Hermes => Err(
            "Hermes reads its hooks from config.yaml: add `hooks: {pre_llm_call: [{command: \"polylogue internal hook pre_llm_call --harness hermes\"}]}`"
                .into(),
        ),
    }
}

/// An installed harness's version, as `--version` prints it: dotted
/// numbers compared part by part.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct HarnessVersion(Vec<u64>);

impl HarnessVersion {
    /// The first word of `text` made of dotted numbers (`2.1.316 (Claude
    /// Code)`, `codex-cli 0.164.0`).
    pub fn parse(text: &str) -> Option<Self> {
        text.split_whitespace().find_map(|word| {
            let parts: Option<Vec<u64>> = word.split('.').map(|p| p.parse().ok()).collect();
            parts.filter(|p| p.len() >= 2).map(Self)
        })
    }
}

/// Asks the harness installed in `programs` (directories searched in order,
/// `crate::config::Config::programs`) for its version; `None` when it is
/// not there or prints none.
pub fn probe_version(harness: Harness, programs: &[PathBuf]) -> Option<HarnessVersion> {
    use std::os::unix::fs::PermissionsExt;
    let name = polylogue_model::live::channel::harness(harness.origin())?.program;
    let program = programs.iter().map(|dir| dir.join(name)).find(|path| {
        std::fs::metadata(path)
            .is_ok_and(|file| file.is_file() && file.permissions().mode() & 0o111 != 0)
    })?;
    let output = std::process::Command::new(program)
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    HarnessVersion::parse(&String::from_utf8_lossy(&output.stdout))
}

/// The events to register for `harness` at `version`: an event of its
/// `hook_events_from` only when the version is known and not older.
fn harness_events(harness: Harness, version: Option<&HarnessVersion>) -> Vec<&'static str> {
    let declared = declared(harness);
    declared
        .hook_events
        .iter()
        .copied()
        .chain(
            declared
                .hook_events_from
                .iter()
                .filter_map(|(event, from)| {
                    version
                        .zip(HarnessVersion::parse(from))
                        .is_some_and(|(v, from)| *v >= from)
                        .then_some(*event)
                }),
        )
        .collect()
}

/// Every event an install may have registered for `harness`, for removal.
fn every_event(harness: Harness) -> Vec<&'static str> {
    let declared = declared(harness);
    declared
        .hook_events
        .iter()
        .chain(declared.hook_events_from.iter().map(|(event, _)| event))
        .copied()
        .collect()
}

fn command(harness: Harness, event: &str) -> String {
    match harness {
        Harness::ClaudeCode => format!("polylogue internal hook {event}"),
        _ => format!(
            "polylogue internal hook {event} --harness {}",
            harness.origin()
        ),
    }
}

/// A settings value at `path` that is not the `expected` shape.
fn invalid(path: &str, expected: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{path}: expected {expected}"),
    )
}

fn validate(settings: &Value) -> io::Result<()> {
    let settings = settings
        .as_object()
        .ok_or_else(|| invalid("settings", "an object"))?;
    let Some(hooks) = settings.get("hooks") else {
        return Ok(());
    };
    let events = hooks
        .as_object()
        .ok_or_else(|| invalid("hooks", "an object"))?;
    for (event, entries) in events {
        let path = format!("hooks.{event}");
        let entries = entries
            .as_array()
            .ok_or_else(|| invalid(&path, "an array"))?;
        for (index, entry) in entries.iter().enumerate() {
            let path = format!("{path}[{index}]");
            let entry = entry
                .as_object()
                .ok_or_else(|| invalid(&path, "an object"))?;
            let hooks = entry
                .get("hooks")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(&format!("{path}.hooks"), "an array"))?;
            for (index, hook) in hooks.iter().enumerate() {
                let path = format!("{path}.hooks[{index}]");
                let hook = hook
                    .as_object()
                    .ok_or_else(|| invalid(&path, "an object"))?;
                let kind = hook
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid(&format!("{path}.type"), "a string"))?;
                if kind == "command" && !hook.get("command").is_some_and(Value::is_string) {
                    return Err(invalid(&format!("{path}.command"), "a string"));
                }
            }
        }
    }
    Ok(())
}

/// A command this installer wrote: `polylogue internal hook EVENT`, with
/// `--harness NAME` for a harness other than Claude Code, and nothing else.
fn ours(hook: &Value) -> bool {
    let Some(rest) = hook["command"]
        .as_str()
        .and_then(|command| command.strip_prefix("polylogue internal hook "))
    else {
        return false;
    };
    let words: Vec<&str> = rest.split(' ').collect();
    let event = words[0];
    let harness_ok = match words[1..] {
        [] => true,
        ["--harness", name] => Harness::parse(name).is_some(),
        _ => false,
    };
    hook["type"] == "command"
        && HARNESSES.iter().any(|declared| {
            declared.hook_events.contains(&event)
                || declared
                    .hook_events_from
                    .iter()
                    .any(|(known, _)| *known == event)
        })
        && harness_ok
}

/// One hook entry this installer writes for `event`.
fn entry(harness: Harness, event: &str) -> Value {
    let seconds = if matches!(event, "SessionStart" | "UserPromptSubmit" | "BeforeAgent") {
        10
    } else {
        2
    };
    let timeout = if harness == Harness::GeminiCli {
        seconds * 1000
    } else {
        seconds
    };
    let mut hook =
        json!({"type": "command", "command": command(harness, event), "timeout": timeout});
    // A recording entry prints nothing the harness reads, so it runs in the
    // background where the settings format has the field (Claude Code's
    // `async`); context entries and the ones that hand over mail stay
    // synchronous, because the harness injects or acts on their output.
    let context = matches!(
        event,
        "SessionStart" | "UserPromptSubmit" | "BeforeAgent" | "PermissionRequest"
    ) || super::accepts_mail(harness, event);
    if harness == Harness::ClaudeCode && !context {
        hook["async"] = json!(true);
    }
    json!({"hooks": [hook]})
}

/// Installs or removes Polylogue's commands in the settings `text`, editing
/// only their own bytes: other hooks, entry metadata, key order, numbers
/// and formatting stay as written. An entry, event or `hooks` object that
/// removing Polylogue's commands leaves empty goes too; one that was empty
/// before stays. Invalid containers are refused instead of replaced.
/// `version` is the installed harness's, which decides the events of its
/// `hook_events_from`; removal covers every event an install may have added.
pub(super) fn edit(
    text: &str,
    harness: Harness,
    version: Option<&HarnessVersion>,
    install: bool,
) -> io::Result<String> {
    use spans::{Kind, splice};
    validate(&parse::settings(text)?)?;
    let root = spans::read(text)?;
    let Kind::Object(members) = &root.kind else {
        return Err(invalid("settings", "an object"));
    };
    let wanted = harness_events(harness, version);
    let mut edits = Vec::new();
    let Some(hooks) = root.member("hooks") else {
        if !install {
            return Ok(text.to_owned());
        }
        let events: serde_json::Map<String, Value> = wanted
            .iter()
            .map(|event| ((*event).to_owned(), json!([entry(harness, event)])))
            .collect();
        let spans: Vec<_> = members
            .iter()
            .map(|(_, start, value)| *start..value.end)
            .collect();
        edits.extend(splice(
            text,
            &root,
            &spans,
            &vec![false; spans.len()],
            |layout| vec![layout.member("hooks", &Value::Object(events.clone()))],
        ));
        return Ok(spans::apply(text, edits));
    };
    let Kind::Object(events) = &hooks.kind else {
        return Err(invalid("hooks", "an object"));
    };
    let is_ours = |hook: &spans::SpannedValue| {
        serde_json::from_str::<Value>(&text[hook.start..hook.end]).is_ok_and(|hook| ours(&hook))
    };
    let mut removed_events = vec![false; events.len()];
    let mut added_events = Vec::new();
    for event in every_event(harness) {
        let install = install && wanted.contains(&event);
        let Some(index) = events.iter().position(|(name, _, _)| name == event) else {
            if install {
                added_events.push(event);
            }
            continue;
        };
        let entries = &events[index].2;
        let mut removed_entries = Vec::new();
        let mut entry_edits = Vec::new();
        for entry in entries.items() {
            let hooks = entry.member("hooks").expect("validated hook array");
            let mine: Vec<bool> = hooks.items().iter().map(is_ours).collect();
            let all_mine = !mine.is_empty() && mine.iter().all(|m| *m);
            removed_entries.push(all_mine);
            if !all_mine && mine.contains(&true) {
                let spans: Vec<_> = hooks.items().iter().map(|h| h.start..h.end).collect();
                entry_edits.extend(splice(text, hooks, &spans, &mine, |_| Vec::new()));
            }
        }
        let emptied = !removed_entries.is_empty() && removed_entries.iter().all(|r| *r);
        if emptied && !install {
            removed_events[index] = true;
            continue;
        }
        edits.extend(entry_edits);
        let spans: Vec<_> = entries.items().iter().map(|e| e.start..e.end).collect();
        edits.extend(splice(text, entries, &spans, &removed_entries, |layout| {
            if install {
                vec![layout.render(&entry(harness, event))]
            } else {
                Vec::new()
            }
        }));
    }
    let every_event_removed = !events.is_empty() && removed_events.iter().all(|r| *r);
    if every_event_removed && added_events.is_empty() {
        let spans: Vec<_> = members
            .iter()
            .map(|(_, start, value)| *start..value.end)
            .collect();
        let removed: Vec<bool> = members.iter().map(|(name, _, _)| name == "hooks").collect();
        edits.extend(splice(text, &root, &spans, &removed, |_| Vec::new()));
        return Ok(spans::apply(text, edits));
    }
    let spans: Vec<_> = events
        .iter()
        .map(|(_, start, value)| *start..value.end)
        .collect();
    edits.extend(splice(text, hooks, &spans, &removed_events, |layout| {
        added_events
            .iter()
            .map(|event| layout.member(event, &json!([entry(harness, event)])))
            .collect()
    }));
    Ok(spans::apply(text, edits))
}

/// Installs or removes the hooks in a settings file, atomically, editing only
/// Polylogue's entries. Before the first edit of an existing file its bytes
/// are kept in [`crate::installation::backup_path`]; a removal restores them exactly when the file
/// is still what installing into them produced. A file that is a symlink
/// (managed by Home Manager or similar) is refused: the hooks belong in the
/// file's declared source. The version provider runs only for an install
/// after the existing file has passed structural validation.
pub fn install(
    path: &Path,
    harness: Harness,
    version: impl FnOnce() -> Option<HarnessVersion>,
    install: bool,
) -> std::io::Result<()> {
    let file = crate::installation::File::read(path)?;
    match change(&file, harness, version, install)? {
        Change::None => Ok(()),
        Change::Restore => file.restore(),
        Change::Write {
            new,
            baseline,
            discard_backup,
        } => {
            file.write_keeping(new.as_bytes(), baseline)?;
            if discard_backup {
                file.discard_backup()?;
            }
            Ok(())
        }
    }
}

/// What [`install`] would leave in the settings file, without writing:
/// its whole text, or `None` when the file would be removed or never made.
pub fn preview(
    path: &Path,
    harness: Harness,
    version: impl FnOnce() -> Option<HarnessVersion>,
    install: bool,
) -> std::io::Result<Option<String>> {
    let file = crate::installation::File::read(path)?;
    let text =
        |bytes: Option<&[u8]>| bytes.map(|bytes| String::from_utf8_lossy(bytes).into_owned());
    Ok(match change(&file, harness, version, install)? {
        Change::None => text(file.current()),
        Change::Restore => text(file.backup()),
        Change::Write { new, .. } => Some(new),
    })
}

/// The edit an install or removal makes to a settings file.
enum Change {
    None,
    /// Put back the bytes kept before the first install, or remove a file
    /// the install made.
    Restore,
    /// Write `new`; keep the file's prior bytes as the rollback baseline
    /// only when `baseline`, and drop a stale generated backup when asked.
    Write {
        new: String,
        baseline: bool,
        discard_backup: bool,
    },
}

fn change(
    file: &crate::installation::File,
    harness: Harness,
    version: impl FnOnce() -> Option<HarnessVersion>,
    install: bool,
) -> std::io::Result<Change> {
    let current = file
        .current()
        .map(std::str::from_utf8)
        .transpose()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if current.is_none() && !install {
        return Ok(Change::None);
    }
    let text = current.unwrap_or("{}\n");
    // Refuse the settings before consulting an external harness launcher.
    validate(&parse::settings(text)?)?;
    let saved = file
        .backup()
        .map(std::str::from_utf8)
        .transpose()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    // A saved copy holding Polylogue's own entries is an earlier install,
    // not the person's settings: removal edits the entries out instead.
    let owns = |text: &str| edit(text, harness, None, false).is_ok_and(|removed| removed != text);
    let generated_backup = saved.is_some_and(owns);
    let restore = !install
        && saved.is_some_and(|saved| !generated_backup && installed_from(saved, harness, text));
    if restore {
        return Ok(Change::Restore);
    }
    let version = install.then(version).flatten();
    let new = edit(text, harness, version.as_ref(), install)?;
    if !install
        && new != text
        && saved.is_none()
        && parse::settings(&new)?
            .as_object()
            .is_some_and(|settings| settings.is_empty())
    {
        return Ok(Change::Restore);
    }
    Ok(Change::Write {
        new,
        // A file already holding Polylogue's entries is not a clean baseline.
        baseline: !owns(text),
        discard_backup: !install && generated_backup,
    })
}

/// Whether `current` is what an install into `saved` produces. The harness
/// version decides only which `hook_events_from` events are added, so each
/// version that changes them is tried.
fn installed_from(saved: &str, harness: Harness, current: &str) -> bool {
    std::iter::once(None)
        .chain(
            declared(harness)
                .hook_events_from
                .iter()
                .map(|(_, from)| HarnessVersion::parse(from)),
        )
        .any(|version| {
            edit(saved, harness, version.as_ref(), true).is_ok_and(|installed| installed == current)
        })
}
