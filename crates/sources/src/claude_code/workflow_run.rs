//! A Workflow run's snapshot, `projects/<project>/<session>/workflows/
//! <run>.json`: how the run ended and what each agent it started did. It is
//! one event of the session that ran the workflow. Its script and the
//! agents' prompts and results stay in the stored file: each agent's own
//! transcript holds them.

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("claude-code-workflow-run", 1);

use crate::RecordOutcome;
use crate::document::Sink;
use crate::parse::{DocumentParser, Parse};
use crate::time;
use polylogue_model::{Event, Json, JsonExt, SessionId};
use serde_json::Map;

const RUN: &[&str] = &[
    "runId",
    "workflowName",
    "status",
    "error",
    "summary",
    "taskId",
    "scriptPath",
    "defaultModel",
    "phases",
    "agentCount",
    "durationMs",
    "totalTokens",
    "totalToolCalls",
];

const AGENT: &[&str] = &[
    "agentId",
    "label",
    "phaseTitle",
    "state",
    "attempt",
    "lastAttemptReason",
    "cached",
    "model",
    "tokens",
    "toolCalls",
    "durationMs",
];

pub(crate) fn open(session: SessionId) -> Parse {
    Parse::Document(Box::new(WorkflowRun { session }))
}

struct WorkflowRun {
    session: SessionId,
}

fn picked(value: &Json, fields: &[&str]) -> Map<String, Json> {
    fields
        .iter()
        .filter_map(|field| Some(((*field).to_owned(), value.get(field)?.clone())))
        .collect()
}

impl DocumentParser for WorkflowRun {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let outcome = match serde_json::from_slice::<Json>(bytes) {
            Ok(run) if run.text("runId").is_some() => {
                let mut data = picked(&run, RUN);
                let agents: Vec<Json> = run
                    .array("workflowProgress")
                    .into_iter()
                    .flatten()
                    .filter(|entry| entry.str("type") == Some("workflow_agent"))
                    .map(|agent| Json::Object(picked(agent, AGENT)))
                    .collect();
                data.insert("agents".into(), Json::Array(agents));
                let ended = run.get("timestamp").and_then(time::rfc3339);
                sink.out.push_event(Event {
                    range: Some((0, bytes.len() as u64)),
                    ..Event::new(
                        Some(self.session.clone()),
                        "workflow_run".to_owned(),
                        ended,
                        Json::Object(data),
                    )
                });
                RecordOutcome::Used
            }
            Ok(_) => RecordOutcome::unreadable("no runId"),
            Err(error) => RecordOutcome::unreadable(format!("malformed JSON: {error}")),
        };
        sink.records.record("workflow_run", &outcome);
    }
}
