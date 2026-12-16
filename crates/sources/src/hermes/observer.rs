//! ATOF runtime records: each becomes one event, with its run and scope IDs
//! in the event data. The Hermes relay plugin writes the Hermes session the
//! record belongs to as `metadata.session_id`; with the profile whose home
//! holds the file, it names the same session `state.db` does. A record that
//! states no session stays session-less. A subagent's start names its child
//! session and a child's records name their parent session: both are spawn
//! links. Span nesting (`uuid`, `parent_uuid`) stays in the event data.

use super::{Event, Json, Parse, Sink, identity, session_key};
use crate::RecordOutcome;
use crate::export::{ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::export::{decode_row_dump_line, scan_row_dump};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule};
use polylogue_model::{JsonExt, Link, LinkKind, SessionId};
use std::collections::BTreeSet;
use std::path::{Component, Path};

pub(super) fn recognize(path: &Path, head: &[u8]) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "jsonl")
        && (crate::document::first_key(head) == Some("atof_version")
            || path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with(".atof.jsonl"))
            || (path.file_name().is_some_and(|name| name == "events.jsonl")
                && path
                    .components()
                    .any(|part| part.as_os_str() == "nemo-relay")))
}

pub(super) fn open(path: &Path) -> Option<Parse> {
    path.extension().filter(|extension| *extension == "jsonl")?;
    Some(Parse::Export(Box::new(Atof {
        profile: profile(path),
        linked: BTreeSet::new(),
    })))
}

/// The profile of the Hermes home whose `observability/nemo-relay/` holds
/// the file, when the path shows one.
pub(super) fn profile(path: &Path) -> Option<String> {
    let parts: Vec<Component<'_>> = path.components().collect();
    let at = parts.windows(2).rposition(|pair| {
        pair[0].as_os_str() == "observability" && pair[1].as_os_str() == "nemo-relay"
    })?;
    let home: std::path::PathBuf = parts[..at].iter().collect();
    home.file_name()?;
    Some(identity::home_profile(&home))
}

struct Atof {
    profile: Option<String>,
    /// Links already stated by an earlier record of this file.
    linked: BTreeSet<(SessionId, SessionId)>,
}

impl Atof {
    fn session(&self, metadata: Option<&Json>, field: &str) -> Option<SessionId> {
        // Hermes falls back to `default` when it knows no session, so that
        // name says nothing about which session the record belongs to.
        let native = metadata?
            .str(field)
            .filter(|id| !id.is_empty() && *id != "default")?;
        session_key(native, self.profile.as_deref()?)
    }

    fn link(
        &mut self,
        sink: &mut Sink<'_>,
        parent: SessionId,
        child: SessionId,
        call: Option<&str>,
        evidence: &str,
    ) {
        if parent == child || !self.linked.insert((parent.clone(), child.clone())) {
            return;
        }
        sink.out.links.push(Link {
            kind: LinkKind::Spawn,
            copies_prefix: false,
            reason: None,
            parent,
            child,
            branch_point: None,
            call_id: call.map(str::to_owned),
            evidence: evidence.into(),
        });
    }
}

static FIELDS: Fields = Fields::new(
    "atof",
    &[
        // Written as a string ("0.1"); only that version is read.
        ("atof_version", Rule::Read(T::String)),
        ("kind", Rule::Read(T::String)),
        ("uuid", Rule::Read(T::String)),
        ("parent_uuid", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::StringOrNumber)),
        ("name", Rule::Read(T::String)),
        ("scope_category", Rule::Read(T::String)),
        ("category", Rule::Read(T::String)),
        ("data", Rule::Kept("complete ATOF observation event data")),
        ("data_schema", Rule::Kept("ATOF observation schema")),
        (
            "metadata",
            Rule::Kept("ATOF run metadata does not establish a conversation association"),
        ),
        ("attributes", Rule::Kept("ATOF observation attributes")),
        ("category_profile", Rule::Kept("ATOF observation profile")),
    ],
);

fn kind(value: &Json) -> Option<&'static str> {
    match value.str("kind")? {
        "scope" => match (value.str("category")?, value.str("scope_category")?) {
            ("tool", "start") => Some("hermes_tool_start"),
            ("tool", "end") => Some("hermes_tool_end"),
            ("llm", "start") => Some("hermes_llm_start"),
            ("llm", "end") => Some("hermes_llm_end"),
            ("agent", "start") => Some("hermes_agent_start"),
            ("agent", "end") => Some("hermes_agent_end"),
            (_, "start" | "end") => Some("hermes_observer_scope"),
            _ => None,
        },
        "mark" => Some(match value.str("name") {
            Some("hermes.approval.request") => "hermes_approval_request",
            Some("hermes.approval.response") => "hermes_approval_response",
            Some("hermes.subagent.start") => "hermes_subagent_start",
            Some("hermes.subagent.stop") => "hermes_subagent_end",
            Some("hermes.api.error") => "hermes_api_error",
            Some("hermes.api.response.unmatched" | "hermes.tool.response.unmatched") => {
                "hermes_unmatched_response"
            }
            Some("hermes.turn.start") => "hermes_turn_start",
            Some("hermes.turn.end") => "hermes_turn_end",
            Some("hermes.session.start") => "hermes_session_start",
            Some("hermes.session.end") => "hermes_session_end",
            _ => "hermes_observer_mark",
        }),
        _ => None,
    }
}

impl ExportParser for Atof {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        scan_row_dump(reader, |range, raw| {
            item.push(range, Default::default(), raw)
        })
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value = decode_row_dump_line(bytes)?;
        if value.str("atof_version") != Some("0.1") {
            sink.records.record(
                "atof",
                &RecordOutcome::unreadable(format!(
                    "ATOF version {}; this reader reads version 0.1; the record is kept",
                    value.str("atof_version").unwrap_or("not stated")
                )),
            );
            return Ok(());
        }
        let Some(kind) =
            kind(&value).filter(|_| value.str("uuid").is_some_and(|id| !id.is_empty()))
        else {
            sink.records.record(
                "atof",
                &RecordOutcome::unreadable(
                    "an ATOF envelope or scope phase this reader does not know; the record is kept",
                ),
            );
            return Ok(());
        };
        sink.records.fields("atof", &value, &FIELDS);
        let metadata = value.get("metadata");
        let session = self.session(metadata, "session_id");
        if let Some(session) = &session {
            if kind == "hermes_subagent_start"
                && let Some(child) = self.session(metadata, "child_session_id")
            {
                let call = metadata.and_then(|m| m.str("tool_call_id"));
                self.link(
                    sink,
                    session.clone(),
                    child,
                    call,
                    "ATOF hermes.subagent.start metadata.child_session_id",
                );
            }
            if let Some(parent) = self.session(metadata, "parent_session_id") {
                self.link(
                    sink,
                    parent,
                    session.clone(),
                    None,
                    "ATOF metadata.parent_session_id",
                );
            }
        }
        let at = value.get("timestamp").and_then(crate::time::rfc3339);
        if value.get("timestamp").is_some_and(|time| !time.is_null()) && at.is_none() {
            sink.out.push_event({ let (at,time_accuracy)=crate::time::parts(None); Event {
                session: session.clone(), kind: "hermes_import_diagnostic".into(),
 at, at_quality:time_accuracy.quality, at_precision:time_accuracy.precision, at_until:time_accuracy.until, after: None, range: None,
                data: serde_json::json!({"field":"timestamp","reason":"ATOF RFC3339 time unreadable; time remains unknown"}),
            } });
        }
        sink.out.push_event({
            let (at, time_accuracy) = crate::time::parts(at);
            Event {
                session,
                kind: kind.into(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: None,
                data: value,
            }
        });
        sink.records.record("atof", &RecordOutcome::Used);
        Ok(())
    }
}
