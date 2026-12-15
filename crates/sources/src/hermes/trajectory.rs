//! ATIF trajectory files: each becomes a transcript document and a
//! `hermes_trajectory` event. Its run ID (`trajectory_id`) is not a session
//! ID, and a step's role does not say who wrote it. Its `session_id` is the
//! Hermes session the relay plugin exported, so with the profile whose home
//! holds the file the event belongs to that session.

mod step;

use crate::fields::ExpectedType as T;
use polylogue_model::JsonExt;

use super::{Event, Json, Parse, Sink, identity};
use crate::RecordOutcome;
use crate::export::{self, ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::fields::{Fields, Rule};
use crate::parse::{Output, ParseStep};
use polylogue_model::{Document, DocumentId, DocumentPurpose, DocumentRow, NativeId, Origin};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub(super) fn recognize(path: &Path, head: &[u8]) -> bool {
    path.extension().is_some_and(|s| s == "json")
        && ((crate::document::first_key(head) == Some("schema_version")
            && head
                .iter()
                .position(|b| *b == b':')
                .is_some_and(|i| head[i + 1..].trim_ascii_start().starts_with(b"\"ATIF-v")))
            || path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("trajectory-")))
}

pub(super) fn open(path: &Path) -> Parse {
    Parse::Export(Box::new(Trajectory {
        profile: super::observer::profile(path),
        ..Trajectory::default()
    }))
}

#[derive(Default)]
struct Trajectory {
    input: String,
    /// The profile of the Hermes home holding the file, when its path shows one.
    profile: Option<String>,
    objects: BTreeMap<u64, TrajectorySpan>,
    items: Vec<TrajectoryItem>,
    at: usize,
    seen_steps: BTreeMap<(u64, u64), u64>,
}
struct TrajectorySpan {
    start: u64,
    end: u64,
    fields: Json,
    valid: bool,
    diagnostic: Option<&'static str>,
}
struct TrajectoryItem {
    parent: u64,
    start: u64,
}

static ROOT: Fields = Fields::new(
    "root",
    &[
        ("schema_version", Rule::Read(T::StringOrNumber)),
        ("session_id", Rule::Read(T::String)),
        ("trajectory_id", Rule::Read(T::String)),
        (
            "agent",
            Rule::Kept("ATIF agent configuration; only name/version/model descriptors are read"),
        ),
        ("steps", Rule::Read(T::Array)),
        ("subagent_trajectories", Rule::Read(T::Array)),
        ("notes", Rule::Kept("ATIF annotation")),
        ("final_metrics", Rule::Read(T::Object)),
        ("continued_trajectory_ref", Rule::Read(T::String)),
        ("extra", Rule::Kept("ATIF trajectory metadata")),
    ],
);
static STEP: Fields = Fields::new(
    "step",
    &[
        ("step_id", Rule::Read(T::String)),
        ("timestamp", Rule::Read(T::StringOrNumber)),
        ("source", Rule::Read(T::String)),
        ("message", Rule::Read(T::String)),
        ("model_name", Rule::Read(T::String)),
        ("reasoning_effort", Rule::Read(T::String)),
        ("reasoning_content", Rule::Read(T::StringOrArray)),
        ("tool_calls", Rule::Read(T::Array)),
        ("observation", Rule::Read(T::Object)),
        ("metrics", Rule::Read(T::Object)),
        ("llm_call_count", Rule::Read(T::Number)),
        ("is_copied_context", Rule::Read(T::Boolean)),
        ("extra", Rule::Kept("ATIF step extensions")),
    ],
);

fn selected(value: &Json, names: &[&str]) -> Json {
    Json::Object(
        names
            .iter()
            .filter_map(|name| value.get(*name).cloned().map(|v| ((*name).into(), v)))
            .collect(),
    )
}
fn descriptors(value: &Json) -> Json {
    let mut out = selected(
        value,
        &[
            "schema_version",
            "session_id",
            "trajectory_id",
            "continued_trajectory_ref",
        ],
    );
    if let Some(agent) = value.get("agent") {
        out["agent"] = selected(agent, &["name", "version", "model_name"]);
    }
    out
}

fn activity_at(raw: &[u8]) -> Option<i64> {
    let step: Json = serde_json::from_slice(raw).ok()?;
    step.get("timestamp")
        .and_then(crate::time::rfc3339)
        .map(crate::time::SourceTime::unix_ms)
}

impl ExportParser for Trajectory {
    fn scan(
        &mut self,
        input: &str,
        reader: &mut dyn Input,
        sink: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        *self = Self {
            input: input.into(),
            profile: self.profile.take(),
            ..Self::default()
        };
        use export::FieldShape::{Array, Objects};
        let (objects, stats) = export::scan_objects(
            reader,
            false,
            &[("steps", Array), ("subagent_trajectories", Objects)],
            &[
                "schema_version",
                "session_id",
                "trajectory_id",
                "agent",
                "final_metrics",
                "continued_trajectory_ref",
            ],
            |parent, _, _, range, raw| {
                let ordinal = self.items.len() as u64;
                sink.push(
                    range.clone(),
                    crate::export::ItemOrder {
                        sort: ordinal.to_be_bytes().to_vec(),
                        newest_at: activity_at(raw.get().as_bytes()),
                        replace: None,
                    },
                    raw.get().as_bytes(),
                )?;
                self.items.push(TrajectoryItem {
                    parent,
                    start: range.start,
                });
                Ok(())
            },
        )?;
        let mut ids = BTreeSet::new();
        for object in objects {
            let native = object.fields.str("trajectory_id").filter(|s| !s.is_empty());
            let unique = native.is_none_or(|id| ids.insert((object.parent, id.to_owned())));
            let diagnostic = if object.fields.str("schema_version") != Some("ATIF-v1.7") {
                Some("unsupported ATIF version; original trajectory kept")
            } else if !object.fields.get("steps").is_some_and(Json::is_array)
                || !object.fields.get("agent").is_some_and(Json::is_object)
            {
                Some("ATIF requires agent and steps; original trajectory kept")
            } else if object.parent.is_some() && native.is_none() {
                Some("embedded ATIF trajectory has no trajectory_id; original trajectory kept")
            } else if !unique {
                Some(
                    "duplicate embedded ATIF trajectory_id; original trajectory kept without a guessed reference",
                )
            } else {
                None
            };
            self.objects.insert(
                object.start,
                TrajectorySpan {
                    start: object.start,
                    end: object.end,
                    fields: object.fields,
                    valid: diagnostic.is_none(),
                    diagnostic,
                },
            );
        }
        Ok(stats)
    }

    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let mut records = crate::Records::default();
        let mut output = Output::default();
        for facts in self.objects.values() {
            records.fields("atif_trajectory", &facts.fields, &ROOT);
            let data = descriptors(&facts.fields);
            if facts.valid {
                let session = facts
                    .fields
                    .str("session_id")
                    .filter(|id| !id.is_empty())
                    .zip(self.profile.as_deref())
                    .and_then(|(native, profile)| super::session_key(native, profile));
                let mut data = data;
                if let Some(metrics) = facts.fields.get("final_metrics") {
                    data["final_metrics"] = metrics.clone();
                }
                output.push_event({
                    let (at, time_accuracy) = crate::time::parts(None);
                    Event {
                        session,
                        kind: "hermes_trajectory".into(),
                        at,
                        at_quality: time_accuracy.quality,
                        at_precision: time_accuracy.precision,
                        at_until: time_accuracy.until,
                        after: None,
                        range: Some((facts.start, facts.end)),
                        data,
                    }
                });
                records.record("atif_trajectory", &RecordOutcome::Used);
            } else {
                records.record(
                    "atif_trajectory",
                    &RecordOutcome::unreadable(unread_trajectory(facts.diagnostic)),
                );
            }
        }
        Ok(Some(ParseStep {
            output,
            counts: records.finish().map_err(|e| e.to_string())?,
            start: 0,
            consumed: length,
            repeats_whole_conversations: false,
        }))
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let item = self
            .items
            .get(self.at)
            .ok_or("missing ATIF frame context")?;
        self.at += 1;
        let facts = self
            .objects
            .get(&item.parent)
            .ok_or("missing ATIF trajectory context")?;
        if !facts.valid {
            sink.records.record(
                "atif_step",
                &RecordOutcome::unreadable(unread_trajectory(facts.diagnostic)),
            );
            return Ok(());
        }
        let value: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if !value.is_object() {
            sink.records.record(
                "atif_step",
                &RecordOutcome::skipped("ATIF step is not an object; original value kept"),
            );
            return Ok(());
        }
        sink.records.fields("atif_step", &value, &STEP);
        let (blocks, mut limits) = step::blocks(&value);
        if !matches!(value.str("source"), Some("system" | "user" | "agent")) {
            limits.push("unrecognized source role remains a source descriptor");
        }
        if let Some(count) = value.get("llm_call_count").filter(|v| !v.is_null()) {
            if count.as_u64().is_none() {
                limits.push(
                    "llm_call_count is not a nonnegative integer; no inference count assigned",
                );
            }
            if count.as_u64() == Some(0)
                && ["metrics", "reasoning_content"]
                    .iter()
                    .any(|field| value.get(*field).is_some_and(|v| !v.is_null()))
            {
                limits.push("deterministic dispatch carries conflicting inference fields; authorship stays unknown");
            }
        }
        let step_id = value.u64("step_id").filter(|n| *n > 0);
        let suffix = if let Some(n) = step_id {
            let occurrence = self.seen_steps.entry((item.parent, n)).or_default();
            let suffix = format!("step-{n}:occurrence-{occurrence}");
            if *occurrence > 0 {
                limits.push("repeated step_id remains a distinct source occurrence");
            }
            *occurrence += 1;
            suffix
        } else {
            format!("~at-{}", item.start)
        };
        let trajectory = facts
            .fields
            .str("trajectory_id")
            .filter(|s| !s.is_empty())
            .map(identity::component)
            .unwrap_or_else(|| format!("~at-{}", facts.start));
        let id = DocumentId::new(
            Origin::new(super::ORIGIN).map_err(|e| e.to_string())?,
            NativeId::new(&format!(
                "~input:{}:trajectory-at-{}:{trajectory}:{suffix}",
                identity::component(&self.input),
                facts.start
            ))
            .map_err(|e| e.to_string())?,
        );
        let mut document = Document::new(id, DocumentPurpose::Transcript);
        let (at, accuracy) =
            crate::time::parts(value.get("timestamp").and_then(crate::time::rfc3339));
        document
            .set_time(at, accuracy)
            .expect("decoded source time is valid");
        if value.get("timestamp").is_some_and(|v| !v.is_null()) && document.source_time.is_none() {
            limits.push("ATIF RFC3339 time unreadable; time remains unknown");
        }
        if step_id.is_none() {
            limits.push("step_id is not a positive integer; identity is input/range scoped");
        }
        document.blocks = blocks;
        document.metadata = selected(
            &value,
            &[
                "step_id",
                "source",
                "timestamp",
                "model_name",
                "reasoning_effort",
                "llm_call_count",
                "is_copied_context",
                "metrics",
            ],
        );
        if let Some(extra) = value.get("extra") {
            for (key, names) in [
                (
                    "invocation",
                    &[
                        "invocation_id",
                        "framework",
                        "status",
                        "start_timestamp",
                        "end_timestamp",
                    ][..],
                ),
                (
                    "ancestry",
                    &["function_id", "function_name", "parent_id", "parent_name"][..],
                ),
            ] {
                if let Some(object) = extra.get(key).filter(|v| v.is_object()) {
                    document.metadata[key] = selected(object, names);
                }
            }
        }
        if let Some(calls) = value.array("tool_calls") {
            let call_ids:Vec<_> = calls.iter().filter_map(|call| {
                let provider = call.get("extra")?.get("provider_data")?;
                let ids = selected(provider,&["call_id","response_item_id"]);
                (!ids.as_object()?.is_empty()).then(||serde_json::json!({"tool_call_id":call.get("tool_call_id"),"provider_data":ids}))
            }).collect();
            if !call_ids.is_empty() {
                document.metadata["tool_call_evidence"] = Json::Array(call_ids);
            }
        }
        document.metadata["trajectory"] = descriptors(&facts.fields);
        document.metadata["identity"] =
            serde_json::json!({"kind":"input_scoped","input":self.input});
        sink.out.documents.push(DocumentRow {
            offset: 0,
            end: 0,
            document,
        });
        if !limits.is_empty() {
            sink.out.push_event({
                let (at, time_accuracy) = crate::time::parts(None);
                Event {
                    session: None,
                    kind: "hermes_import_diagnostic".into(),
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    after: None,
                    range: None,
                    data: serde_json::json!({"reason":limits}),
                }
            });
        }
        let outcome = if limits.is_empty() {
            RecordOutcome::Used
        } else {
            RecordOutcome::skipped("ATIF step has parts kept unread")
        };
        sink.records.record("atif_step", &outcome);
        Ok(())
    }
}

/// Why a trajectory file is not read, with what becomes of it: its bytes
/// stay stored and are read again when the reader learns its form.
fn unread_trajectory(diagnostic: Option<&str>) -> String {
    format!(
        "an ATIF trajectory this reader cannot read ({}); the file is kept and read again when the reader learns its form",
        diagnostic.unwrap_or("not a trajectory it knows")
    )
}
