//! What happens inside sessions: the order of their steps, the time between
//! them, and the sizes of what each one holds.
//!
//! A session's messages, in reading order, are a sequence of *steps*: a
//! prompt, a response, a call (a response that calls tools; the outputs that
//! answer it belong to it) or a compaction. Text the harness wrote is no
//! step. A session keeps only counts: how many values of a numeric measure
//! fell in each bucket (a quarter of a power of two), and how many items
//! each category of a categorical measure has. Every name comes from
//! `MEASURES`, so no word of the archive can enter a census here.
use super::census::{BLOCK_BYTES, sql};
use polylogue_model::ToolAction;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const STEPS: [&str; 4] = ["prompt", "response", "call", "compaction"];
const NEXT: &[&str] = &["prompt", "response", "call", "compaction", "end"];
const OUTCOMES: &[&str] = &["ok", "error", "no_result", "unknown"];

/// Every measure and its categories; a measure without categories is
/// numeric.
pub const MEASURES: &[(&str, &[&str])] = &[
    // Milliseconds since the message before, by the step that follows it.
    ("step.gap_ms.prompt", &[]),
    ("step.gap_ms.response", &[]),
    ("step.gap_ms.call", &[]),
    ("step.gap_ms.output", &[]),
    // Bytes of prose, reasoning included, in one step.
    ("step.text_bytes.prompt", &[]),
    ("step.text_bytes.response", &[]),
    ("step.text_bytes.call", &[]),
    ("step.input_bytes", &[]),
    ("step.output_bytes", &[]),
    // Calls one step makes, and calling steps in a row.
    ("step.calls", &[]),
    ("step.call_run", &[]),
    ("media.bytes", &[]),
    ("step.kind", &STEPS),
    ("step.first", &STEPS),
    ("step.after_prompt", NEXT),
    ("step.after_response", NEXT),
    ("step.after_call", NEXT),
    ("step.after_compaction", NEXT),
    ("call.outcome", OUTCOMES),
    ("call.action", ToolAction::NAMES),
    ("message.copied", &["own", "copied"]),
    ("media.seen", &["first", "again"]),
];

fn measure(name: &str) -> usize {
    MEASURES
        .iter()
        .position(|(n, _)| *n == name)
        .expect("a measure of MEASURES")
}

/// The bucket of a value: 0 below one, then four to each power of two.
pub fn bucket(value: u64) -> u16 {
    if value == 0 {
        0
    } else {
        1 + ((value as f64).log2() * 4.0 + 1e-9).floor() as u16
    }
}

/// The value a bucket stands for: the whole number nearest its middle on a
/// logarithmic scale, and at least its lower end.
pub fn representative(bucket: u16) -> f64 {
    if bucket == 0 {
        return 0.0;
    }
    let low = 2f64.powf(f64::from(bucket - 1) / 4.0);
    (low * 2f64.powf(0.125)).round().max(low.ceil())
}

/// One session's counts: `(measure, bucket or category, items)`.
pub type Cells = Vec<(u8, u16, u32)>;

#[derive(Default)]
struct Counts(BTreeMap<(u8, u16), u32>);

impl Counts {
    fn add(&mut self, measure: usize, value: u16) {
        *self.0.entry((measure as u8, value)).or_default() += 1;
    }
    fn number(&mut self, name: &str, value: u64) {
        self.add(measure(name), bucket(value));
    }
    fn category(&mut self, name: &str, category: &str) {
        let m = measure(name);
        let known = MEASURES[m].1;
        // A name this table does not list counts as its last category.
        let c = known
            .iter()
            .position(|c| *c == category)
            .unwrap_or(known.len() - 1);
        self.add(m, c as u16);
    }
    fn cells(self) -> Cells {
        self.0.into_iter().map(|((m, v), n)| (m, v, n)).collect()
    }
}

/// One message as the walk sees it, its blocks added up.
#[derive(Default)]
struct Message {
    pk: i64,
    order: Vec<u8>,
    assistant: bool,
    written_by: String,
    summary: bool,
    copied: bool,
    at: Option<i64>,
    text: u64,
    inputs: Vec<u64>,
    outputs: Vec<u64>,
}

/// The walk of one session.
#[derive(Default)]
struct Walk {
    counts: Counts,
    previous: Option<usize>,
    at: Option<i64>,
    run: u64,
    compactions: std::collections::VecDeque<Vec<u8>>,
}

impl Walk {
    fn step(&mut self, step: usize) {
        const AFTER: [&str; 4] = [
            "step.after_prompt",
            "step.after_response",
            "step.after_call",
            "step.after_compaction",
        ];
        self.counts.category("step.kind", STEPS[step]);
        match self.previous {
            None => self.counts.category("step.first", STEPS[step]),
            Some(p) => self.counts.category(AFTER[p], STEPS[step]),
        }
        if STEPS[step] == "call" {
            self.run += 1;
        } else {
            self.end_run();
        }
        self.previous = Some(step);
    }

    fn end_run(&mut self) {
        if self.run > 0 {
            self.counts.number("step.call_run", self.run);
        }
        self.run = 0;
    }

    fn gap(&mut self, name: &str, at: Option<i64>) {
        if let (Some(before), Some(at)) = (self.at, at)
            && at >= before
        {
            self.counts.number(name, (at - before) as u64);
        }
        self.at = at.or(self.at);
    }

    fn message(&mut self, m: Message) {
        while self.compactions.front().is_some_and(|c| *c < m.order) {
            self.compactions.pop_front();
            self.step(3);
        }
        self.counts
            .category("message.copied", if m.copied { "copied" } else { "own" });
        if m.copied {
            return;
        }
        for bytes in &m.outputs {
            self.counts.number("step.output_bytes", *bytes);
        }
        if m.summary || m.written_by == "harness" {
            self.at = m.at.or(self.at);
            return;
        }
        if !m.outputs.is_empty() && m.inputs.is_empty() && !m.assistant {
            self.gap("step.gap_ms.output", m.at);
            return;
        }
        let (step, gap, text) = match (m.assistant, m.inputs.is_empty()) {
            (_, false) => (2, "step.gap_ms.call", "step.text_bytes.call"),
            (true, true) => (1, "step.gap_ms.response", "step.text_bytes.response"),
            (false, true) => (0, "step.gap_ms.prompt", "step.text_bytes.prompt"),
        };
        self.gap(gap, m.at);
        self.counts.number(text, m.text);
        if step == 2 {
            self.counts.number("step.calls", m.inputs.len() as u64);
            for bytes in &m.inputs {
                self.counts.number("step.input_bytes", *bytes);
            }
        }
        self.step(step);
    }

    fn finish(mut self) -> Counts {
        for _ in 0..self.compactions.len() {
            self.step(3);
        }
        self.end_run();
        if let Some(p) = self.previous {
            self.counts
                .category(&format!("step.after_{}", STEPS[p]), "end");
        }
        self.counts
    }
}

/// The counts of every session of an index, by the session's row, read in
/// one pass over its messages in reading order.
pub fn read(conn: &Connection) -> Result<HashMap<i64, Cells>, String> {
    let mut compactions: HashMap<i64, Vec<Vec<u8>>> = HashMap::new();
    for row in conn
        .prepare(
            "SELECT session_pk, session_order FROM event
             WHERE kind='compaction' AND session_pk IS NOT NULL AND session_order IS NOT NULL",
        )
        .map_err(sql)?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .map_err(sql)?
    {
        let (session, order) = row.map_err(sql)?;
        compactions.entry(session).or_default().push(order);
    }
    let mut start = |session: i64| {
        let mut orders = compactions.remove(&session).unwrap_or_default();
        orders.sort();
        Walk {
            compactions: orders.into(),
            ..Walk::default()
        }
    };
    let mut done: HashMap<i64, Counts> = HashMap::new();
    let mut statement = conn
        .prepare(&format!(
            "SELECT m.session_pk, m.pk, m.session_order, m.role, m.written_by, m.prompt_kind,
                    m.duplicate_of IS NOT NULL, m.at, b.kind, {BLOCK_BYTES}
             FROM message m LEFT JOIN block b ON b.message_pk=m.pk LEFT JOIN text t ON t.id=b.text_id
             ORDER BY m.session_pk, m.session_order, m.id"
        ))
        .map_err(sql)?;
    let mut rows = statement.query([]).map_err(sql)?;
    let mut session: Option<(i64, Walk)> = None;
    let mut message: Option<Message> = None;
    while let Some(row) = rows.next().map_err(sql)? {
        let of: i64 = row.get(0).map_err(sql)?;
        let pk: i64 = row.get(1).map_err(sql)?;
        if message.as_ref().is_none_or(|m| m.pk != pk) {
            if let (Some(m), Some((_, walk))) = (message.take(), session.as_mut()) {
                walk.message(m);
            }
            if session.as_ref().is_none_or(|(s, _)| *s != of) {
                if let Some((s, walk)) = session.take() {
                    done.insert(s, walk.finish());
                }
                session = Some((of, start(of)));
            }
            message = Some(Message {
                pk,
                order: row.get(2).map_err(sql)?,
                assistant: row.get_ref(3).map_err(sql)?.as_str() == Ok("assistant"),
                written_by: row.get(4).map_err(sql)?,
                summary: row.get_ref(5).map_err(sql)?.as_str() == Ok("compaction_summary"),
                copied: row.get(6).map_err(sql)?,
                at: row.get(7).map_err(sql)?,
                ..Message::default()
            });
        }
        let (Some(m), Ok(kind)) = (message.as_mut(), row.get_ref(8).map_err(sql)?.as_str()) else {
            continue;
        };
        let bytes: u64 = row.get(9).map_err(sql)?;
        match kind {
            "text" | "thinking" => m.text += bytes,
            "tool_call" => m.inputs.push(bytes),
            "tool_result" => m.outputs.push(bytes),
            _ => {}
        }
    }
    if let Some((s, mut walk)) = session {
        if let Some(m) = message {
            walk.message(m);
        }
        done.insert(s, walk.finish());
    }
    let mut each =
        |query: &str,
         put: &mut dyn FnMut(&mut Counts, &rusqlite::Row<'_>) -> rusqlite::Result<()>| {
            let mut statement = conn.prepare(query)?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                put(done.entry(row.get(0)?).or_default(), row)?;
            }
            Ok::<_, rusqlite::Error>(())
        };
    each(
        "SELECT session_pk, action, outcome, result_message_id IS NULL FROM tool_call",
        &mut |counts, row| {
            let action = row.get_ref(1)?.as_str().unwrap_or("other");
            counts.category("call.action", action);
            let outcome = match (row.get_ref(2)?.as_str(), row.get::<_, bool>(3)?) {
                (_, true) => "no_result",
                (Ok(outcome), false) => outcome,
                (Err(_), false) => "unknown",
            };
            counts.category("call.outcome", outcome);
            Ok(())
        },
    )
    .map_err(sql)?;
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    each(
        "SELECT session_pk, blob_hash, size FROM block
         WHERE kind IN ('image','file') AND (blob_hash IS NOT NULL OR size IS NOT NULL) ORDER BY pk",
        &mut |counts, row| {
            if let Some(size) = row.get::<_, Option<u64>>(2)? {
                counts.number("media.bytes", size);
            }
            if let Some(hash) = row.get::<_, Option<Vec<u8>>>(1)? {
                let first = seen.insert(hash);
                counts.category("media.seen", if first { "first" } else { "again" });
            }
            Ok(())
        },
    )
    .map_err(sql)?;
    Ok(done.into_iter().map(|(s, c)| (s, c.cells())).collect())
}

/// A session's cells as `census.db` keeps them.
pub fn to_text(cells: &Cells) -> String {
    json!(
        cells
            .iter()
            .map(|(m, v, n)| json!([MEASURES[usize::from(*m)].0, v, n]))
            .collect::<Vec<_>>()
    )
    .to_string()
}

pub fn from_text(text: &str) -> Result<Cells, String> {
    let value: Vec<(String, u16, u32)> = serde_json::from_str::<Value>(text)
        .and_then(serde_json::from_value)
        .map_err(|e| format!("a census's steps: {e}"))?;
    value
        .into_iter()
        .map(|(name, v, n)| {
            let m = MEASURES
                .iter()
                .position(|(known, _)| *known == name)
                .filter(|m| MEASURES[*m].1.is_empty() || usize::from(v) < MEASURES[*m].1.len())
                .ok_or_else(|| {
                    format!("{name} {v} is no measure of this build; take the census again")
                })?;
            Ok((m as u8, v, n))
        })
        .collect()
}
