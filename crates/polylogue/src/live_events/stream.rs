//! A session's native event stream as spool lines, written by whoever holds
//! its control connection: the per-session host for Claude Code and ACP, the
//! daemon for Codex threads. Finished messages are written whole, so the
//! session reads without a transcript.

use polylogue_model::SessionId;
use polylogue_model::live::ProcessIdentity;
use polylogue_sources::harness_stream::{Fact, MESSAGE, RESTATED, ROUTE};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Turns one connection's native messages into spool lines, counting ticks
/// and joining the parts of a message that never arrives whole.
pub(crate) struct StreamFacts {
    protocol: &'static str,
    /// This connection, which numbers its own turns and requests.
    connection: String,
    process: Option<ProcessIdentity>,
    /// Messages not written since the last turn's end, by name.
    counted: BTreeMap<String, u64>,
    /// The digest of each restated setting as last written.
    restated: BTreeMap<String, blake3::Hash>,
    /// The message whose parts are arriving, by name.
    parts: Option<(String, String)>,
}

impl StreamFacts {
    pub(crate) fn new(
        protocol: &'static str,
        connection: String,
        process: Option<ProcessIdentity>,
    ) -> Self {
        Self {
            protocol,
            connection,
            process,
            counted: BTreeMap::new(),
            restated: BTreeMap::new(),
            parts: None,
        }
    }

    pub(crate) fn count(&mut self, name: &str) {
        *self.counted.entry(name.to_owned()).or_default() += 1;
    }

    /// The lines of a message the harness sent: none for a tick or a part,
    /// and first the joined message its arrival finished.
    pub(crate) fn received(
        &mut self,
        session: &SessionId,
        turn: Option<&str>,
        fact: Fact,
    ) -> Vec<Value> {
        let (name, id, data) = match fact {
            Fact::Counted(name) => {
                self.count(&name);
                return Vec::new();
            }
            Fact::Part { name, text } => {
                if let Some((open, joined)) = &mut self.parts
                    && *open == name
                {
                    joined.push_str(&text);
                    return Vec::new();
                }
                let before = self.end_parts(session, turn, true);
                self.parts = Some((name, text));
                return before.into_iter().collect();
            }
            Fact::Message { id, data } => (MESSAGE.to_owned(), id, json!({ "message": data })),
            Fact::Event { name, id, data } => (name, id, data),
        };
        let mut lines: Vec<Value> = self.end_parts(session, turn, true).into_iter().collect();
        if RESTATED.contains(&name.as_str()) {
            let mut setting = data.clone();
            if let Some(map) = setting.as_object_mut() {
                map.remove("uuid");
            }
            let digest = blake3::hash(setting.to_string().as_bytes());
            if self.restated.insert(name.clone(), digest) == Some(digest) {
                self.count(&format!("{name}_unchanged"));
                return lines;
            }
        }
        lines.push(self.line(session, turn, &name, id, "received", data));
        lines
    }

    /// The message whose parts have arrived; `complete` when something after
    /// it, and not the connection's end, finished it.
    pub(crate) fn end_parts(
        &mut self,
        session: &SessionId,
        turn: Option<&str>,
        complete: bool,
    ) -> Option<Value> {
        let (name, text) = self.parts.take()?;
        let data = json!({ "text": text, "complete": complete });
        Some(self.line(session, turn, &name, None, "received", data))
    }

    /// The line of something this side did or saw on the connection.
    pub(crate) fn own(
        &self,
        session: &SessionId,
        turn: Option<&str>,
        name: &str,
        direction: &str,
        data: Value,
    ) -> Value {
        self.line(session, turn, name, None, direction, data)
    }

    /// The counts since the last call, when there are any.
    pub(crate) fn take_counted(&mut self) -> Option<Value> {
        (!self.counted.is_empty()).then(|| json!(std::mem::take(&mut self.counted)))
    }

    fn line(
        &self,
        session: &SessionId,
        turn: Option<&str>,
        name: &str,
        id: Option<String>,
        direction: &str,
        data: Value,
    ) -> Value {
        let mut payload = match data {
            Value::Object(map) => Value::Object(map),
            Value::Null => json!({}),
            other => json!({ "value": other }),
        };
        payload["protocol"] = json!(self.protocol);
        payload["connection"] = json!(self.connection);
        payload["direction"] = json!(direction);
        if let Some(turn) = turn {
            payload["turn_ref"] = json!(turn);
        }
        if let Some(process) = &self.process {
            payload["pid"] = json!(process.pid);
            payload["start"] = json!(process.start);
            payload["boot_id"] = json!(process.boot);
        }
        let mut line = super::line(ROUTE, name, session, jiff::Timestamp::now(), payload);
        line["event_id"] = json!(id.unwrap_or_else(|| uuid::Uuid::now_v7().to_string()));
        line
    }
}
