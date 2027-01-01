//! A session's own columns (kind, title, working directories, branch,
//! tool version, start) from the facts
//! every input states about it (`session_parse`), by rules that depend on
//! the records and their times, never on which input arrived first:
//!
//! - within one input, merge chains in revision order so returning to
//!   earlier bytes restores their facts and keeps earlier-only evidence;
//! - an input's time is the displayed time span of the session's messages
//!   with a statement associated to them from that input; an input with
//!   none has no time and sorts after every timed one;
//! - kind: the earliest input's (a resumed or copied session's later files
//!   restate the kind the first one recorded); Hermes' state database states
//!   the kind where a snapshot does not;
//! - title: the highest-precedence source, then the latest observation
//!   (last message when no observation time is recorded), then the greater text;
//! - working directories: each input's in its own order, inputs by their
//!   earliest time, each directory once where first used; `cwd` is the
//!   last;
//! - branch, tool version and mode: the latest input that states one; then
//!   the greater value;
//! - start: the earliest.
//!
//! Remaining ties between inputs with equal times go to the greater
//! content, so the result is the same in every arrival order.

use super::ordered::{Context, MessageRow, OrderedSummary, ResumeCheck, SessionRow};
use super::{Kind, Output, Summary};
use crate::Result;
use polylogue_model::Session;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(super) const SUMMARY: Summary = Summary {
    name: "session",
    version: super::Version::Rules(8),
    kind: Kind::AfterOrdered(|conn, pk, out, _| {
        out.session = Some(Box::new(facts(
            conn,
            pk,
            &out.inputs.clone().unwrap_or_default(),
        )?));
        Ok(())
    }),
};

/// The fold the session's columns read: each input's time, the span of the
/// messages it holds for the session, and the session's latest message
/// time.
pub(crate) struct Inputs;

/// What [`Inputs`] folds: each input's earliest and latest message time,
/// by input key, and the latest time of any message.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Spans {
    inputs: BTreeMap<i64, (i64, i64)>,
    latest: LatestPeriod,
}

/// The latest of the messages' times (docs/query.md, times): its start is
/// the latest start, and its period reaches the latest end of any period,
/// so a period `[0,10)` and an instant at 5 give `[5,10)`.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LatestPeriod {
    /// The latest start.
    start: Option<i64>,
    /// The latest last millisecond of a period with a known end.
    last: Option<i64>,
    /// The latest start of a time whose period has no known end (a
    /// calendar grain without a bound), and its precision: the latest
    /// time then has no known end either.
    open: Option<(i64, String)>,
    /// The time that starts latest, with its last millisecond and
    /// precision; the latest time is that time when nothing ends later.
    first_latest: Option<(i64, i64, String)>,
}

impl LatestPeriod {
    pub(crate) fn add(&mut self, at: i64, until: Option<i64>, precision: &str) {
        self.start = Some(self.start.map_or(at, |s| s.max(at)));
        let last = match (until, precision) {
            (Some(until), _) => until - 1,
            (None, "instant") => at,
            (None, _) => {
                if self.open.as_ref().is_none_or(|(start, _)| at > *start) {
                    self.open = Some((at, precision.to_owned()));
                }
                return;
            }
        };
        self.last = Some(self.last.map_or(last, |l| l.max(last)));
        let later = self
            .first_latest
            .as_ref()
            .is_none_or(|(start, end, _)| (at, last) > (*start, *end));
        if later {
            self.first_latest = Some((at, last, precision.to_owned()));
        }
    }

    /// The start, the exclusive end and the precision to store.
    pub(crate) fn columns(&self) -> (Option<i64>, Option<i64>, Option<String>) {
        let Some(start) = self.start else {
            return (None, None, None);
        };
        if let Some((_, precision)) = &self.open {
            return (Some(start), None, Some(precision.clone()));
        }
        let last = self.last.unwrap_or(start).max(start);
        match &self.first_latest {
            Some((at, end, precision)) if *at == start && *end == last => (
                Some(start),
                (precision != "instant").then_some(last + 1),
                Some(precision.clone()),
            ),
            _ if last == start => (Some(start), None, Some("instant".into())),
            _ => (Some(start), Some(last + 1), Some("bounded".into())),
        }
    }
}

impl Spans {
    pub(super) fn add(&mut self, conn: &Connection, m: &MessageRow) -> Result<()> {
        let Some(at) = m.at else {
            return Ok(());
        };
        self.latest.add(
            at,
            m.at_until,
            m.at_precision.as_deref().unwrap_or("instant"),
        );
        let mut include = |input| {
            let span = self.inputs.entry(input).or_insert((at, at));
            span.0 = span.0.min(at);
            span.1 = span.1.max(at);
        };
        if let Some(input) = m.sole_input {
            include(input);
        } else {
            // Extrema do not depend on statement order or repetitions.
            let mut sources =
                conn.prepare_cached("SELECT input_pk FROM message_parse WHERE message_pk = ?1")?;
            for input in sources.query_map([m.pk], |r| r.get(0))? {
                include(input?);
            }
        }
        Ok(())
    }
}

impl OrderedSummary for Inputs {
    type State = Spans;
    const NAME: &'static str = "inputs";
    const VERSION: i64 = 1;

    fn step(
        state: &mut Spans,
        row: &SessionRow,
        cx: &Context<'_>,
        _: &mut Output,
    ) -> Result<ResumeCheck> {
        if let SessionRow::Message(m) = row {
            state.add(cx.conn, m)?;
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &Spans, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.inputs = Some(state.clone());
        Ok(())
    }
}

struct Input {
    facts: Session,
    first: Option<i64>,
    last: Option<i64>,
    hermes_snapshot: bool,
}

/// Earlier first; an input without a time after every timed one.
fn by_first(a: &Input, b: &Input) -> Ordering {
    match (a.first, b.first) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// The later of two optional times; `None` is the earliest.
fn later(a: Option<i64>, b: Option<i64>) -> Ordering {
    a.cmp(&b)
}

/// What the session summary stores for a session.
#[derive(Debug)]
pub(crate) struct SessionSummaryFacts {
    /// The latest message time's start, exclusive end and precision.
    pub(super) last_active: (Option<i64>, Option<i64>, Option<String>),
    /// Its columns from its inputs' facts.
    pub(super) session: Session,
    harness: Option<String>,
}

/// The session's columns from the facts its inputs state and the folded
/// input times, after the folds ran.
pub(super) fn facts(
    conn: &Connection,
    session_pk: i64,
    spans: &Spans,
) -> Result<SessionSummaryFacts> {
    let mut statement = conn.prepare_cached(
        "SELECT r.input_pk, r.session_json,
                CASE WHEN substr(r.session_id,1,7)='hermes:' THEN
                  EXISTS(SELECT 1 FROM input_key WHERE pk=r.input_pk AND origin='hermes-snapshot')
                ELSE 0 END
         FROM session_name x JOIN session_parse r ON r.session_id = x.stated_id
         LEFT JOIN parse_state p ON p.input_pk = r.input_pk AND p.chain = r.chain
         WHERE x.session_pk = ?1
         ORDER BY r.input_pk, coalesce(p.latest_revision, r.chain), r.chain, r.session_id",
    )?;
    let mut rows = statement.query([session_pk])?;
    let mut inputs: Vec<Input> = Vec::new();
    let mut previous = None;
    while let Some(row) = rows.next()? {
        let input: i64 = row.get(0)?;
        let facts: Session = serde_json::from_str(&row.get::<_, String>(1)?)?;
        if previous == Some(input) {
            inputs
                .last_mut()
                .expect("previous input exists")
                .facts
                .merge(&facts);
        } else {
            let span = spans.inputs.get(&input);
            inputs.push(Input {
                facts,
                first: span.map(|s| s.0),
                last: span.map(|s| s.1),
                hermes_snapshot: row.get(2)?,
            });
            previous = Some(input);
        }
    }
    drop(rows);
    drop(statement);
    let session = if inputs.is_empty() {
        // No input states anything of the session: it is named only by
        // events, or by messages whose inputs carry no facts of it. Its
        // columns are those of a session nothing describes, whatever an
        // input that stated it before left there.
        let id: String = conn
            .prepare_cached("SELECT id FROM session WHERE pk=?1")?
            .query_row([session_pk], |r| r.get(0))?;
        let id = polylogue_model::SessionId::parse(&id)
            .map_err(|e| crate::StoreError::stored_data(format!("session id: {e}")))?;
        Session::new(id, polylogue_model::SessionKind::Main)
    } else {
        // A fixed order for every later choice: time, then content.
        inputs.sort_by(|a, b| {
            by_first(a, b)
                .then_with(|| a.last.cmp(&b.last))
                .then_with(|| content(&a.facts).cmp(&content(&b.facts)))
        });
        merge(&inputs)
    };
    let harness = match session.id.origin().as_str() {
        "claude-code" => Some("claude-code".to_owned()),
        "codex" => originating_client(conn, session_pk)?,
        _ => None,
    };
    Ok(SessionSummaryFacts {
        harness,
        last_active: spans.latest.columns(),
        session,
    })
}

/// A fork can carry headers from other threads. Only this thread's own
/// headers identify its client, and conflicting names give no unique answer.
fn originating_client(conn: &Connection, pk: i64) -> Result<Option<String>> {
    let payload = crate::content::sql_for(crate::content::EVENT_DATA_SQL, "e");
    Ok(conn
        .prepare_cached(&format!(
            "WITH headers AS MATERIALIZED (
           SELECT {payload} AS data FROM event e JOIN event_parse ep ON ep.pk=e.statement_pk
           WHERE e.session_pk=?1 AND e.kind='session_meta'
         ), clients AS (
           SELECT json_extract(data,'$.originator') AS name FROM headers
           WHERE json_extract(data,'$.id')=(SELECT native_id FROM session WHERE pk=?1)
             AND json_type(data,'$.originator')='text'
         ) SELECT CASE WHEN count(DISTINCT name)=1 THEN min(name) END FROM clients WHERE name<>''"
        ))?
        .query_row([pk], |row| row.get(0))?)
}

pub(super) fn apply(tx: &Connection, session_pk: i64, facts: &SessionSummaryFacts) -> Result<()> {
    let (at, until, precision) = &facts.last_active;
    tx.prepare_cached(
        "UPDATE session SET last_active_at=?2, last_active_until=?3, last_active_precision=?4, harness=?5
         WHERE pk=?1 AND NOT (last_active_at IS ?2 AND last_active_until IS ?3 AND last_active_precision IS ?4 AND harness IS ?5)",
    )?
    .execute(params![session_pk, at, until, precision, facts.harness])?;
    crate::session_row::write(tx, session_pk, &facts.session)
}

/// The session's facts from every input, `inputs` sorted by time then
/// content.
fn merge(inputs: &[Input]) -> Session {
    let first = &inputs[0].facts;
    let kind = inputs
        .iter()
        .find(|input| !input.hermes_snapshot)
        .map_or(first.kind, |input| input.facts.kind);
    let mut s = Session::new(first.id.clone(), kind);
    // A rename can happen without any new messages.
    s.title = inputs
        .iter()
        .filter_map(|i| {
            let title = i.facts.title.as_ref()?;
            let at = i
                .facts
                .title_observed_at
                .or_else(|| i.last.and_then(polylogue_model::Timestamp::from_unix_ms));
            Some((title, at))
        })
        .max_by(|(a, at), (b, bt)| {
            b.source
                .cmp(&a.source)
                .then_with(|| at.cmp(bt))
                .then_with(|| a.text.cmp(&b.text))
        })
        .map(|(t, _)| t.clone());
    for i in inputs {
        for dir in &i.facts.cwd {
            if !s.cwd.contains(dir) {
                s.cwd.push(dir.clone());
            }
        }
    }
    let latest = |pick: fn(&Session) -> &Option<String>| -> Option<String> {
        inputs
            .iter()
            .filter_map(|i| pick(&i.facts).as_ref().map(|v| (v, i.last)))
            .max_by(|(a, at), (b, bt)| later(*at, *bt).then_with(|| a.cmp(b)))
            .map(|(v, _)| v.clone())
    };
    s.git_branch = latest(|f| &f.git_branch);
    s.git_commit = latest(|f| &f.git_commit);
    s.model_provider = latest(|f| &f.model_provider);
    s.instructions = latest(|f| &f.instructions);
    s.tool_version = latest(|f| &f.tool_version);
    s.mode = latest(|f| &f.mode);
    if let Some(input) = inputs
        .iter()
        .filter(|i| i.facts.started.is_some())
        .min_by_key(|i| i.facts.started)
    {
        s.started = input.facts.started;
        s.started_quality = input.facts.started_quality;
        s.started_precision = input.facts.started_precision;
        s.started_until = input.facts.started_until;
    }
    s
}

fn content(s: &Session) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

#[cfg(test)]
mod tests;
