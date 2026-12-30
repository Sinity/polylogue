//! The hook spool: one JSON line per harness hook event (session start,
//! prompt submitted, tool about to run, tool finished, compaction, stop),
//! written by `polylogue internal hook` as `.ndjson` under
//! `$XDG_STATE_HOME/polylogue/hooks/` with lines carrying
//! `{"event_id", "at_ns", "event", "provider", "harness_pid", "session_id", "payload"}`.
//!
//! Each line becomes an event on the session it names, kept whole: what
//! the hook saw (tool input, permission mode, effort, working directory)
//! is information the transcript does not always hold. The session ID is
//! the harness's own, so the events land on the same session as its
//! transcript. A hook line never makes a session: until the transcript or
//! an export provides it, its events wait on a placeholder that reads do
//! not show, and a transcript a payload carries is not read.
//!
//! The daemon's process watcher, harness registry readers and commit
//! watcher write lines of the same shape under `process/`, `registry/` and
//! `git/`, with `route` naming them; their events are `process_<event>`,
//! `registry_<event>` and `git_<event>` instead of `hook_<event>`, and
//! together with hook events they are a session's live events
//! (`polylogue_model::live`).
//!
//! Files under `stream/` hold a harness's own event stream in the same line
//! form, and [`crate::harness_stream`] reads them.
//!
//! An event is one hook invocation. The producer gives each invocation its
//! own `event_id`, so equal payloads and timestamps still name two events.
//! That ID, the line's time and its process stay in its data; storing the
//! same file again adds none.
//! A payload the recorder could not parse has an `unreadable_payload`
//! object containing the original base64 bytes and the reason. The reader
//! accounts for that line as unreadable without inventing a session event.

use polylogue_model::JsonExt;
/// Shared kind-name normalization, also used by Codex's rollout reader.
/// Keep the published part name so unchanged Codex readings stay current.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("hook-spool", 3);
/// Hook-file framing and envelope interpretation, also used in harness streams.
pub const ENVELOPE_PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("hook-envelope", 5);
/// Stream readers only consume current records, so the import change
/// leaves their parses alone.
pub(crate) const STREAM_CHANGE: crate::origin::NarrowChange = crate::origin::NarrowChange {
    part: ENVELOPE_PART,
    from: &[4],
    retry_unreadable: false,
    prompt: |_| false,
    fields: &[],
};
/// Version 4 added HEAD logs. Version 5 can recover records previously
/// counted as unreadable for lack of an event name.
pub(crate) const ENVELOPE_CHANGE: crate::origin::NarrowChange = crate::origin::NarrowChange {
    part: ENVELOPE_PART,
    retry_unreadable: true,
    from: &[3, 4],
    prompt: |_| false,
    fields: &[("record", &FIELDS)],
};

use crate::document::{first_key, session_id};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use crate::lines::{NoState, Record};
use crate::parse::{Output, Parse, Parser};
use crate::{RecordOutcome, Records};
use polylogue_model::{DirectoryStatement, DirectoryWas, Event, Json, RepositoryIdentity};
use std::path::Path;

pub const ORIGIN: &str = "hook-spool";

/// Written only after the hook output was successfully handed over.
pub const CONTEXT_EMITTED: &str = "ContextEmitted";

// These record wrapper fields are copied alongside, rather than inside, the
// payload in Event.data. Keep decoding and event copying on the same list.
const WRAPPER_FIELDS: &[&str] = &[
    "event_id",
    "at_ns",
    "harness_pid",
    "harness_start",
    "git_identity",
    "repo_state",
    "terminal_identity",
    "repository",
    "boot_id",
    "unstated",
    polylogue_model::live::usage::HARNESS_READING,
    polylogue_model::live::head_log::HEAD_LOG,
];

pub(crate) const LOCATIONS: &[&str] = &[
    "polylogue/hooks/*.ndjson",
    "polylogue/hooks/process/*.ndjson",
    "polylogue/hooks/registry/*.ndjson",
    "polylogue/hooks/git/*.ndjson",
];

fn is_spool_file(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "ndjson")
}

/// A canonical spool line starts `{"event_id"` or `{"at_ns"`.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    is_spool_file(path) && matches!(first_key(head.bytes), Some("event_id" | "at_ns"))
}

pub fn open(path: &Path) -> Option<Parse> {
    open_spool(path, false)
}

pub(crate) fn open_spool(path: &Path, imported: bool) -> Option<Parse> {
    let extension = path.extension()?.to_str()?;
    let mut parser = HookSpool {
        imported,
        ..Default::default()
    };
    match extension {
        "json" | "jsonl" => parser.legacy = true,
        "ndjson" => {
            parser.legacy = path.ancestors().any(|part| part.ends_with("carriers"));
        }
        _ => return None,
    }
    if parser.legacy {
        parser.provider = legacy_provider(path);
    }
    Some(Parse::Lines(Box::new(parser)))
}

fn legacy_provider(path: &Path) -> Option<&'static str> {
    let parent = path.parent()?;
    let carrier_provider = parent.parent().filter(|directory| {
        directory
            .parent()
            .is_some_and(|parent| parent.ends_with("carriers"))
    });
    let stem = path.file_stem()?.to_str()?;
    crate::origin::ORIGINS
        .iter()
        .map(|origin| origin.name)
        .filter(|name| {
            if let Some(directory) = carrier_provider {
                directory.ends_with(name)
            } else {
                parent.ends_with("hooks")
                    && path
                        .extension()
                        .is_some_and(|extension| extension == "jsonl")
                    && stem
                        .strip_prefix(name)
                        .and_then(|rest| rest.strip_prefix('-'))
                        .is_some_and(|session| !session.is_empty())
            }
        })
        .max_by_key(|name| name.len())
}

#[derive(Default)]
pub struct HookSpool {
    imported: bool,
    legacy: bool,
    provider: Option<&'static str>,
}

static FIELDS: Fields = Fields::new(
    "record",
    &[
        ("event_id", Rule::Read(T::String)),
        ("event", Rule::Read(T::String)),
        ("event_type", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::String)),
        ("observed_at_ms", Rule::Read(T::Number)),
        ("at_ns", Rule::Read(T::Number)),
        ("harness_pid", Rule::Read(T::Number)),
        ("harness_start", Rule::Read(T::Number)),
        ("route", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("git_identity", Rule::Kept("stated Git snapshot")),
        (
            "repo_state",
            Rule::Kept("repository state a prompt or stop saw"),
        ),
        (
            "terminal_identity",
            Rule::Kept("stated terminal adapter identity"),
        ),
        ("repository", Rule::Read(T::String)),
        ("boot_id", Rule::Kept("the source boot identity")),
        (
            polylogue_model::live::usage::HARNESS_READING,
            Rule::Kept("the harness process's resource counters when the hook ran"),
        ),
        (
            polylogue_model::live::head_log::HEAD_LOG,
            Rule::Kept("the HEAD logs of the worktrees a tool call names"),
        ),
        (
            "unstated",
            Rule::Kept("optional observations that were unavailable"),
        ),
        (
            "payload",
            Rule::Kept("the hook's input, kept whole as the event's data"),
        ),
        (
            "unreadable_payload",
            Rule::Kept("the original bytes and reason for an unreadable hook input"),
        ),
    ],
);

/// The event kind of a line of `route`, or `None` for an unknown route.
fn route_prefix(route: Option<&str>) -> Option<&'static str> {
    match route {
        None | Some("hook") => Some(polylogue_model::live::HOOK_PREFIX),
        Some("process") => Some(polylogue_model::live::PROCESS_PREFIX),
        Some("registry") => Some(polylogue_model::live::REGISTRY_PREFIX),
        Some("git") => Some(polylogue_model::live::GIT_PREFIX),
        Some("stream") => Some(polylogue_model::live::STREAM_PREFIX),
        Some(_) => None,
    }
}

fn routed_kind(prefix: &str, event_type: &str) -> String {
    format!("{prefix}{}", snake_case(event_type))
}

/// `PreToolUse` as `pre_tool_use`, `file-changed` as `file_changed`.
pub(crate) fn snake_case(name: &str) -> String {
    let mut snake = String::new();
    for c in name.chars() {
        if c.is_ascii_uppercase() {
            if !snake.is_empty() && !snake.ends_with('_') {
                snake.push('_');
            }
            snake.push(c.to_ascii_lowercase());
        } else if matches!(c, '-' | ' ' | '.') {
            snake.push('_');
        } else {
            snake.push(c);
        }
    }
    snake
}

impl HookSpool {
    // Older files copied out of their carrier directory can name the
    // provider themselves. Never infer one just because this is an import.
    fn legacy_envelope(&self, value: &Json) -> bool {
        self.legacy
            || (self.imported
                && value.get("event").is_none()
                && value.text("event_type").is_some()
                && value.text("provider").is_some_and(|s| !s.is_empty()))
    }

    fn event_name<'a>(&self, value: &'a Json) -> Option<&'a str> {
        let event = value.text("event");
        if self.legacy_envelope(value) {
            value.text("event_type").or(event)
        } else {
            event
        }
    }

    fn time(&self, value: &Json) -> Option<crate::time::SourceTime> {
        let nanos = || value.get("at_ns").and_then(crate::time::epoch_nanos);
        let time = if self.legacy_envelope(value) {
            value
                .get("timestamp")
                .and_then(crate::time::rfc3339)
                .or_else(|| {
                    value
                        .get("observed_at_ms")
                        .and_then(crate::time::epoch_millis)
                })
                .or_else(nanos)
        } else {
            nanos()
        };
        time.map(crate::time::SourceTime::captured)
    }
}

/// What a line's Git identity says of directories: the one the hook ran in
/// is in a checkout of the repository, and the one above a common `.git`
/// directory is its main checkout.
fn state_directories(value: &Json, at: Option<polylogue_model::Timestamp>, out: &mut Output) {
    let (Some(identity), Some(cwd)) = (
        value.get("git_identity"),
        value.pointer("/payload/cwd").and_then(Json::as_str),
    ) else {
        return;
    };
    let repository = RepositoryIdentity {
        remote: value.text("repository").map(str::to_owned),
        root_commits: identity
            .array("root_commits")
            .into_iter()
            .flatten()
            .filter_map(Json::as_str)
            .map(str::to_owned)
            .collect(),
    };
    let main = identity
        .text("common_dir")
        .and_then(|common| common.strip_suffix("/.git"))
        .filter(|main| !main.is_empty());
    if let Some(main) = main {
        out.directories.push(DirectoryStatement {
            path: main.to_owned(),
            at,
            until: None,
            was: DirectoryWas::Checkout {
                repository: repository.clone(),
                main: None,
            },
        });
    }
    // Below the main checkout its own statement answers.
    if main.is_none_or(|main| !Path::new(cwd).starts_with(main)) {
        out.directories.push(DirectoryStatement {
            path: cwd.to_owned(),
            at,
            until: None,
            was: DirectoryWas::Inside {
                repository,
                main: main.map(str::to_owned),
            },
        });
    }
}

impl Parser for HookSpool {
    type ParserState = NoState;

    fn kind(&self, value: &Json) -> String {
        self.event_name(value).unwrap_or("?").to_owned()
    }

    fn parse_record(
        &self,
        _carry: &mut NoState,
        record: Record<'_>,
        value: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let kind = self.kind(value);
        records.fields(&kind, value, &FIELDS);
        let range = record.range();
        if let Some(payload) = value.get("unreadable_payload") {
            return RecordOutcome::unreadable(
                payload
                    .str("reason")
                    .unwrap_or("unreadable hook payload has no reason"),
            );
        }
        let Some(event_name) = self.event_name(value) else {
            return RecordOutcome::unreadable("no event");
        };
        let route = match value.get("route") {
            None | Some(Json::Null) => None,
            Some(Json::String(route)) => Some(route.as_str()).filter(|s| !s.is_empty()),
            Some(_) => return RecordOutcome::unreadable("route is not a string"),
        };
        let Some(prefix) = route_prefix(route) else {
            return RecordOutcome::unreadable("unknown route");
        };
        let provider = match value.get("provider") {
            None | Some(Json::Null) => None,
            Some(Json::String(provider)) => Some(provider.as_str()).filter(|s| !s.is_empty()),
            Some(_) => return RecordOutcome::unreadable("provider is not a string"),
        };
        let Some(provider) = provider
            .or(self.provider)
            .or_else(|| (self.legacy && value.get("at_ns").is_some()).then_some("claude-code"))
        else {
            return RecordOutcome::unreadable("no provider");
        };
        let native = value.text("session_id").or_else(|| {
            let payload = value.get("payload")?;
            payload
                .text("session_id")
                .or_else(|| payload.text("sessionId"))
        });
        let Some(native) = native else {
            return RecordOutcome::skipped("event names no session");
        };
        let Some(sid) = session_id(provider, native) else {
            return RecordOutcome::unreadable("unusable provider or session ID");
        };
        let at = self.time(value);
        state_directories(value, at.map(|at| at.timestamp()), out);
        let mut data = match value.get("payload") {
            Some(Json::Object(map)) => Json::Object(map.clone()),
            Some(Json::Null) | None => Json::Object(Default::default()),
            Some(other) => serde_json::json!({ "payload": other }),
        };
        if let Json::Object(map) = &mut data {
            for key in WRAPPER_FIELDS {
                if let Some(v) = value.get(*key) {
                    map.insert((*key).into(), v.clone());
                }
            }
        }
        let event = Event {
            range: Some(range),
            ..Event::new(Some(sid), routed_kind(prefix, event_name), at, data)
        };
        out.push_event(event);
        RecordOutcome::Used
    }
}

#[cfg(test)]
mod tests;
