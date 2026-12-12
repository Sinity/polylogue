//! Folds: session summaries whose value depends on the session's rows in
//! order, computed by one driver ([`Run`]) from a stored state.
//!
//! A session's rows are its messages and events, in the order of their
//! [`Key`]: the row's place (`session_order`), then messages before events,
//! then the row's ID. One ordered read of the rows after a stored state
//! serves every fold. The driver keeps the folds' state after the last row
//! it read, and at every [`EVERY`]th row, so a change before the end starts
//! again from the nearest state before it, not from the first row; it
//! never adds or subtracts what a change contributed. Folding the rows
//! after a state gives what folding every row from the start gives, which
//! `summaries_after_any_appends_equal_those_from_the_final_rows` checks.

use super::lines::{BlockFields, Layout, MessageFields};
use crate::{Result, StoreError};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::cell::RefCell;

/// Rows the fold runs of this process read: what a test counts to show a
/// summary's cost follows the change.
#[cfg(any(test, feature = "fixture"))]
static ROWS_FOLDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(any(test, feature = "fixture"))]
pub fn rows_summarized() -> u64 {
    ROWS_FOLDED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The interval between candidate checkpoints.
pub(crate) const EVERY: u64 = 512;

/// How many of the latest states a session keeps besides those at every
/// [`EVERY`]th row: a change near the end (a call's result pairing its
/// call) starts from one of them.
const LATEST_KEPT: i64 = 4;

/// Rows at the end of a session within which every [`EVERY`]th state is
/// kept. Before them a session keeps only the states at [`EVERY`] times a
/// power of two, so its states number about log2(rows / EVERY) plus eight
/// and do not grow with it: a state can itself grow with the session (the
/// span fold's time per tool key), and keeping one at every 512th row of a
/// 39,185-message session stored 95 MB (applied/write-path.md). A change
/// before the window, which is rare, reads at most half the rows before it.
const DENSE_ROWS: i64 = 4_096;

/// A run's end state larger than this is not stored: every append to a
/// long session would write a state of a megabyte. The summary thread keeps
/// each session's latest end state in memory instead ([`EndStates`]), so the
/// next run resumes from it; only after a restart does a run resume from the
/// last stored state and read up to [`EVERY`] rows again.
const END_STATE_LIMIT: usize = 64 << 10;

/// Bytes of end states the summary thread keeps in memory at most, oldest
/// out first: the end states of every session a pass is folding, a
/// long session's being about a megabyte.
const END_STATES_BYTES: usize = 256 << 20;

/// Each session's latest fold states, in memory, for the index whose
/// instance they were folded on: the state after the last row a run read,
/// and the state before the first row of that run holding a call no result
/// names yet. A state stands for the rows up to its row as a run read
/// them; a change at or before that row marks the session pending from no
/// later than it, so a run resumes from a state only when it is before
/// where the session is pending from, as with a stored state. An append
/// resumes from the end; a result that answers a call of the run before
/// resumes from before that call, and reads again only the rows since.
#[derive(Default)]
pub(crate) struct EndStates {
    states: std::collections::HashMap<i64, (EndStateVersion, Vec<ResumeState>)>,
    next_candidate: u64,
    order: std::collections::VecDeque<i64>,
    bytes: usize,
}

#[derive(PartialEq, Eq)]
enum EndStateVersion {
    Candidate(u64),
    Published(i64),
}

impl EndStates {
    /// Reads only an end state from the publication this snapshot sees.
    fn before(&self, session_pk: i64, commit: Option<i64>, from: &Key) -> Option<&ResumeState> {
        let (published, states) = self.states.get(&session_pk)?;
        if !commit.is_some_and(|commit| *published == EndStateVersion::Published(commit)) {
            return None;
        }
        states
            .iter()
            .filter(|state| state.after < *from)
            .max_by(|a, b| a.after.cmp(&b.after))
    }

    /// Candidates share the cache bound with published states. A concurrent
    /// fold may replace or evict one before its write commits.
    fn put(&mut self, session_pk: i64, states: Vec<ResumeState>) -> u64 {
        self.next_candidate += 1;
        let candidate = self.next_candidate;
        let size = |states: &[ResumeState]| states.iter().map(|s| s.state.len()).sum::<usize>();
        self.bytes += size(&states);
        if let Some((_, old)) = self
            .states
            .insert(session_pk, (EndStateVersion::Candidate(candidate), states))
        {
            self.bytes -= size(&old);
        } else {
            self.order.push_back(session_pk);
        }
        while self.bytes > END_STATES_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old)) = self.states.remove(&oldest) {
                self.bytes -= size(&old);
            }
        }
        candidate
    }

    pub(super) fn publish(&mut self, session_pk: i64, candidate: u64, commit: i64) {
        if let Some((version, _)) = self.states.get_mut(&session_pk)
            && *version == EndStateVersion::Candidate(candidate)
        {
            *version = EndStateVersion::Published(commit);
        }
    }
}

/// A row's place in its session's order, as stored bytes: the row's
/// `session_order`, 0 for a message or 1 for an event, and its ID. No
/// order is a prefix of another, so nothing separates them. The empty key comes before every row and `FF` after every row.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct Key(pub(crate) Vec<u8>);

impl Key {
    pub(crate) fn start() -> Self {
        Self(Vec::new())
    }

    /// After every row: what a cause outside the session's rows marks.
    pub(crate) fn past_every_row() -> Self {
        Self(vec![0xFF])
    }

    pub(crate) fn message(order: &[u8], id: &str) -> Self {
        Self::of(order, 0, id)
    }

    pub(crate) fn event(order: &[u8], id: &str) -> Self {
        Self::of(order, 1, id)
    }

    fn of(order: &[u8], kind: u8, id: &str) -> Self {
        let mut bytes = Vec::with_capacity(order.len() + id.len() + 1);
        bytes.extend_from_slice(order);
        bytes.push(kind);
        bytes.extend_from_slice(id.as_bytes());
        Self(bytes)
    }

    /// The ID of the message the key names; `None` for an event or a key
    /// that names no row.
    pub(crate) fn message_id(&self) -> Option<&str> {
        if self.is_start() || *self >= Self::past_every_row() {
            return None;
        }
        match self.0[self.order().len()..].split_first() {
            Some((0, id)) => std::str::from_utf8(id).ok(),
            _ => None,
        }
    }

    /// The `session_order` the key starts with.
    pub(crate) fn order(&self) -> &[u8] {
        &self.0[..crate::encoding::ORDER_LENGTH.min(self.0.len())]
    }

    pub(crate) fn is_start(&self) -> bool {
        self.0.is_empty()
    }

    /// The row the key names, as a log line says it.
    pub(crate) fn row(&self) -> String {
        if self.is_start() {
            return "the first row".into();
        }
        if *self >= Self::past_every_row() {
            return "no row".into();
        }
        let order = self.order();
        let rest = &self.0[order.len()..];
        let order = hex::encode(order);
        match rest.split_first() {
            Some((kind, id)) => format!(
                "{} {} at {order}",
                if *kind == 0 { "message" } else { "event" },
                String::from_utf8_lossy(id)
            ),
            None => format!("place {order}"),
        }
    }
}

/// One assembled row of a session, as the folds read it.
pub(crate) enum SessionRow {
    Message(Box<MessageRow>),
    Event(EventRow),
}

impl SessionRow {
    pub(crate) fn key(&self) -> &Key {
        match self {
            Self::Message(m) => &m.key,
            Self::Event(e) => &e.key,
        }
    }
}

/// A message with what the folds read of its blocks and calls.
pub(crate) struct MessageRow {
    pub key: Key,
    pub pk: i64,
    pub id: String,
    pub order: Vec<u8>,
    pub written_by: String,
    pub prompt_kind: Option<String>,
    pub model: Option<String>,
    pub at: Option<i64>,
    /// The exclusive end of its time's period, when the time is a period.
    pub at_until: Option<i64>,
    pub at_precision: Option<String>,
    pub words: i64,
    pub stop_reason: Option<String>,
    pub duplicate: bool,
    /// Shown in the session's own population: not a duplicate, and not off
    /// the active path.
    pub own: bool,
    /// Its blocks in order: key, kind and whether a text row holds its text.
    pub blocks: Vec<BlockRow>,
    pub calls: Vec<CallRow>,
    /// The inputs whose parses state the message.
    pub inputs: Vec<i64>,
    pub(super) layout: Option<MessageFields>,
}

pub(crate) struct BlockRow {
    pub pk: i64,
    pub kind: String,
    pub has_text: bool,
    pub(super) layout: Option<BlockFields>,
}

/// A tool call of a message, with its result's place.
pub(crate) struct CallRow {
    pub pk: i64,
    pub block_pk: i64,
    /// `None` when the source does not name the tool.
    pub tool: Option<String>,
    pub action: Option<String>,
    pub command: Option<String>,
    pub command_norm: Option<String>,
    pub run_by_script: bool,
    /// The call's own time, else its message's.
    pub at: Option<i64>,
    pub outcome: String,
    /// A result names the call.
    pub paired: bool,
    /// The result's message, when the call has a result and it is stored.
    pub result: Option<ResultRow>,
}

pub(crate) struct ResultRow {
    pub order: Vec<u8>,
    pub id: String,
    /// The result message's time, when that message is in its session's own
    /// population.
    pub own_at: Option<i64>,
}

impl CallRow {
    /// Whether the call counts as an action of its session: a script call
    /// counts through the commands it recorded, so a code call counts only
    /// while the session holds no recorded command.
    pub(crate) fn is_code(&self) -> bool {
        self.action.as_deref() == Some("code")
    }
}

pub(crate) struct EventRow {
    pub key: Key,
    pub kind: String,
    pub at: Option<i64>,
    /// Where its data is stored.
    pub data: crate::content::ContentRange,
}

/// What a fold may read besides the row: stored content, through the run's
/// connection.
pub(crate) struct Context<'c> {
    pub conn: &'c Connection,
    reader: RefCell<crate::content::Reader>,
}

impl Context<'_> {
    pub(crate) fn json<T: DeserializeOwned>(&self, at: crate::content::ContentRange) -> Result<T> {
        self.reader.borrow_mut().json(self.conn, at)
    }
}

/// Whether a fold can go on from its state.
pub(crate) enum ResumeCheck {
    Continue,
    /// The row comes before what the state already settled: every fold
    /// starts again from the session's first row.
    Restart,
}

/// A summary computed by folding a session's rows in order.
pub(crate) trait OrderedSummary {
    type State: Serialize + DeserializeOwned + Default;
    /// Its key in `summary_state`.
    const NAME: &'static str;
    /// Bumped when its rules change; every session is folded again.
    const VERSION: i64;
    fn step(
        state: &mut Self::State,
        row: &SessionRow,
        cx: &Context<'_>,
        out: &mut super::Output,
    ) -> Result<ResumeCheck>;
    /// Writes the fold's value of the whole session into `out`.
    fn end(state: &Self::State, cx: &Context<'_>, out: &mut super::Output) -> Result<()>;
    /// Prepares the state to be stored after a row: a fold that holds rows
    /// it has not yet added settles what it can.
    fn rest(_state: &mut Self::State) {}
}

/// What a pass does with each ordered summary: [`States::each`] calls it
/// once per summary, in the declared order.
trait Visit {
    fn visit<F: OrderedSummary>(&mut self, state: &mut F::State) -> Result<()>;
}

/// Declares the ordered summaries once: from this list follow their states
/// stored together ([`States`], one read serves them all), the pass over
/// them ([`States::each`]) and their declarations in [`super::ALL`]
/// ([`DECLARED`]).
macro_rules! ordered_summaries {
    ($($field:ident: $summary:ty),* $(,)?) => {
        /// Every ordered summary's state, stored together.
        #[derive(Default, Serialize, Deserialize)]
        pub(crate) struct States {
            $($field: <$summary as OrderedSummary>::State,)*
        }

        impl States {
            fn each(&mut self, visit: &mut impl Visit) -> Result<()> {
                $(visit.visit::<$summary>(&mut self.$field)?;)*
                Ok(())
            }
        }

        /// The name and rule version of every ordered summary.
        pub(super) const DECLARED: &[(&str, i64)] = &[
            $((<$summary as OrderedSummary>::NAME, <$summary as OrderedSummary>::VERSION),)*
        ];
    };
}

ordered_summaries! {
    counts: super::counts::Counts,
    inputs: super::session::Inputs,
    span: super::span::SessionSpan,
    values: super::values::Values,
    title: super::title::Title,
    links: super::links::Links,
    live: super::live::Live,
}

/// Steps every ordered summary over one row, noting the first that has to
/// start the session again.
struct Step<'r, 'c, 'o> {
    row: &'r SessionRow,
    cx: &'r Context<'c>,
    out: &'o mut super::Output,
    restart: Option<&'static str>,
}

impl Visit for Step<'_, '_, '_> {
    fn visit<F: OrderedSummary>(&mut self, state: &mut F::State) -> Result<()> {
        if let ResumeCheck::Restart = F::step(state, self.row, self.cx, self.out)? {
            self.restart = self.restart.or(Some(F::NAME));
        }
        Ok(())
    }
}

/// Settles every ordered summary's state before it is stored.
struct Rest;

impl Visit for Rest {
    fn visit<F: OrderedSummary>(&mut self, state: &mut F::State) -> Result<()> {
        F::rest(state);
        Ok(())
    }
}

/// Ends every ordered summary after the last row.
struct End<'c, 'o> {
    cx: &'c Context<'c>,
    out: &'o mut super::Output,
}

impl Visit for End<'_, '_> {
    fn visit<F: OrderedSummary>(&mut self, state: &mut F::State) -> Result<()> {
        F::end(state, self.cx, self.out)
    }
}

/// A state to store: the folds after the row `after`, the `rows`th of the
/// session.
#[derive(Clone)]
pub(crate) struct ResumeState {
    pub after: Key,
    pub rows: u64,
    /// Packed on disk. The summary thread keeps its own states as JSON.
    pub state: Vec<u8>,
}

fn read_state(bytes: &[u8]) -> Result<States> {
    if bytes.first() == Some(&b'{') {
        // The in-memory state and checkpoints stored before row compression.
        Ok(serde_json::from_slice(bytes)?)
    } else {
        crate::encoding::unpack_json(bytes)
    }
}

/// Where a run started, as its log line says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunStart {
    /// From the state kept after the session's `rows`th row.
    Kept { rows: u64 },
    /// From the first row, and why.
    First(RecomputeCause),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecomputeCause {
    /// The change reached the first row, or the folds' version moved.
    Change,
    /// No state was kept before the earliest change.
    NoState,
    /// The named fold could not continue from the kept state.
    Restart(&'static str),
}

impl std::fmt::Display for RunStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kept { rows } => write!(f, "from the state kept after row {rows}"),
            Self::First(RecomputeCause::Change) => {
                write!(f, "from the first row, which the change reached")
            }
            Self::First(RecomputeCause::NoState) => {
                write!(f, "from the first row: no state kept before the change")
            }
            Self::First(RecomputeCause::Restart(run_ordered_summaries)) => {
                write!(
                    f,
                    "from the first row: the {run_ordered_summaries} fold could not continue"
                )
            }
        }
    }
}

/// What a run folded: from where, every fold's output and the states to
/// keep.
pub(crate) struct OrderedSummaryRun {
    /// The state the run started from stands after this row; the run read
    /// every row after it.
    pub after: Key,
    pub output: super::Output,
    pub kept: Vec<ResumeState>,
    pub(super) end: Option<u64>,
    /// The rows it read.
    pub read: u64,
    /// Where it started.
    pub began: RunStart,
    /// The session's rows after the run.
    pub rows: u64,
}

/// The driver: folds a session's rows on a connection that holds them.
pub(crate) struct OrderedSummaryDriver<'c> {
    pub conn: &'c Connection,
    /// End states that the index writer has published.
    pub end_states: Option<&'c std::sync::Mutex<EndStates>>,
}

impl OrderedSummaryDriver<'_> {
    /// Folds every fold over the session from the nearest stored state
    /// before `from` (from its first row when `from` is the start).
    #[cfg(test)]
    pub(crate) fn session(&self, session_pk: i64, from: &Key) -> Result<OrderedSummaryRun> {
        self.session_with_layout(session_pk, from, None, None)
    }

    pub(super) fn session_with_layout(
        &self,
        session_pk: i64,
        from: &Key,
        lines_from: Option<(&Key, bool)>,
        resume_at: Option<i64>,
    ) -> Result<OrderedSummaryRun> {
        match self.run_ordered_summaries(session_pk, from, lines_from, resume_at, true)? {
            Ok(folded) => Ok(folded),
            // A fold could not go on from a stored state: from the start,
            // keeping no state until the end, so nothing settles early.
            Err(run_ordered_summaries) => {
                match self.run_ordered_summaries(
                    session_pk,
                    &Key::start(),
                    lines_from,
                    resume_at,
                    false,
                )? {
                    Ok(folded) => Ok(OrderedSummaryRun {
                        began: RunStart::First(RecomputeCause::Restart(run_ordered_summaries)),
                        ..folded
                    }),
                    Err(_) => Err(StoreError::internal(
                        "a fold restarted a run from the start",
                    )),
                }
            }
        }
    }

    /// Folds from the nearest state before `from`; `Err` with the name of a
    /// fold that could not continue from it.
    fn run_ordered_summaries(
        &self,
        session_pk: i64,
        from: &Key,
        lines_from: Option<(&Key, bool)>,
        resume_at: Option<i64>,
        sparse: bool,
    ) -> Result<std::result::Result<OrderedSummaryRun, &'static str>> {
        let resumed: Option<(Key, u64, Vec<u8>)> = if from.is_start() {
            None
        } else {
            self.conn
                .prepare_cached(
                    "SELECT after, rows, state FROM summary_resume
                     WHERE session_pk = ?1 AND after < ?2 ORDER BY after DESC LIMIT 1",
                )?
                .query_row(params![session_pk, from.0], |r| {
                    Ok((Key(r.get(0)?), r.get::<_, i64>(1)? as u64, r.get(2)?))
                })
                .optional()?
        };
        // The session's latest state in memory before the change, when it
        // is later than the stored one.
        let resumed = match self.end_states {
            Some(end_states) if !from.is_start() => {
                let end_states = end_states
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match end_states.before(session_pk, resume_at, from) {
                    Some(end)
                        if resumed
                            .as_ref()
                            .is_none_or(|(after, ..)| *after < end.after) =>
                    {
                        Some((end.after.clone(), end.rows, end.state.clone()))
                    }
                    _ => resumed,
                }
            }
            _ => resumed,
        };
        let began = match &resumed {
            Some((_, rows, _)) => RunStart::Kept { rows: *rows },
            None if from.is_start() => RunStart::First(RecomputeCause::Change),
            None => RunStart::First(RecomputeCause::NoState),
        };
        let (mut states, after, mut rows) = match resumed {
            Some((after, rows, state)) => (read_state(&state)?, after, rows),
            None => (States::default(), Key::start(), 0),
        };
        let cx = Context {
            conn: self.conn,
            reader: RefCell::default(),
        };
        let mut output = super::Output::default();
        let mut kept = Vec::new();
        let mut dense_from = None;
        let mut last = None;
        let mut read = 0;
        let mut layout = lines_from
            .map(|(from, rules_changed)| Layout::new(self.conn, session_pk, from, rules_changed))
            .transpose()?;
        let mut reader = Rows::after(self.conn, session_pk, &after, layout.as_ref());
        // The state before the run's first row holding a call no result
        // names yet: where the run after a result's arrival resumes from.
        let mut open: Option<ResumeState> = None;
        while let Some(row) = reader.next(self.conn, layout.as_mut())? {
            // The state kept here is a settled copy, and the run goes on
            // from its own: a run from the first row settles nothing
            // early, yet keeps this state, so the runs after a result's
            // arrival resume from it rather than from a stored state a
            // later row reaches back before (which would start them over
            // from the first row each time).
            if self.end_states.is_some()
                && open.is_none()
                && let Some(before) = &last
                && matches!(&row, SessionRow::Message(message)
                    if message.calls.iter().any(|call| !call.paired))
            {
                open = Some(ResumeState {
                    after: Key::clone(before),
                    rows,
                    state: settled_copy(&states)?,
                });
            }
            let mut step = Step {
                row: &row,
                cx: &cx,
                out: &mut output,
                restart: None,
            };
            states.each(&mut step)?;
            if let Some(run_ordered_summaries) = step.restart {
                return Ok(Err(run_ordered_summaries));
            }
            rows += 1;
            read += 1;
            #[cfg(any(test, feature = "fixture"))]
            ROWS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if sparse && rows % EVERY == 0 {
                states.each(&mut Rest)?;
                let keep = if (rows / EVERY).is_power_of_two() {
                    true
                } else {
                    let first_dense = match dense_from {
                        Some(first) => first,
                        None => {
                            let total: u64 = self.conn.query_row(
                                "SELECT (SELECT count(*) FROM message WHERE session_pk = ?1)
                                      + (SELECT count(*) FROM event WHERE session_pk = ?1)",
                                [session_pk],
                                |row| row.get(0),
                            )?;
                            // If no end state fits, the dense window ends at the
                            // last periodic checkpoint. Keep that window here.
                            let first = (total / EVERY * EVERY).saturating_sub(DENSE_ROWS as u64);
                            dense_from = Some(first);
                            first
                        }
                    };
                    rows >= first_dense
                };
                if keep {
                    kept.push(ResumeState {
                        after: row.key().clone(),
                        rows,
                        state: crate::encoding::pack_json(&states)?,
                    });
                }
            }
            last = Some(row.key().clone());
        }
        let mut end = None;
        if let Some(last) = last {
            let state = rest(&mut states)?;
            if state.len() <= END_STATE_LIMIT && kept.last().is_none_or(|k| k.after != last) {
                kept.push(ResumeState {
                    after: last.clone(),
                    rows,
                    state: crate::encoding::pack_bytes(&state)?,
                });
            }
            if let Some(end_states) = self.end_states {
                end = Some(
                    polylogue_model::LockExt::locked(end_states).put(
                        session_pk,
                        open.into_iter()
                            .chain([ResumeState {
                                after: last,
                                rows,
                                state,
                            }])
                            .collect(),
                    ),
                );
            }
        }
        states.each(&mut End {
            cx: &cx,
            out: &mut output,
        })?;
        output.lines = layout.map(Layout::finish).transpose()?;
        Ok(Ok(OrderedSummaryRun {
            after,
            output,
            kept,
            end,
            read,
            began,
            rows,
        }))
    }
}

fn rest(states: &mut States) -> Result<Vec<u8>> {
    states.each(&mut Rest)?;
    Ok(serde_json::to_vec(states)?)
}

/// The states as [`rest`] would leave them, leaving `states` as they are.
fn settled_copy(states: &States) -> Result<Vec<u8>> {
    let mut copy: States = serde_json::from_slice(&serde_json::to_vec(states)?)?;
    rest(&mut copy)
}

/// Stores a run's states: those after its start are replaced by the ones
/// it kept; of the rest, the latest few, those at every [`EVERY`]th row
/// within the last [`DENSE_ROWS`], and those at [`EVERY`] times a power of
/// two before them stay.
pub(crate) fn keep(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    kept: &[ResumeState],
) -> Result<()> {
    tx.prepare_cached("DELETE FROM summary_resume WHERE session_pk = ?1 AND after > ?2")?
        .execute(params![session_pk, after.0])?;
    let mut insert = tx.prepare_cached(
        "INSERT INTO summary_resume(session_pk, after, rows, state) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for kept in kept {
        insert.execute(params![
            session_pk,
            kept.after.0,
            kept.rows as i64,
            kept.state
        ])?;
    }
    tx.prepare_cached(
        "DELETE FROM summary_resume WHERE session_pk = ?1
           AND after NOT IN (SELECT after FROM summary_resume WHERE session_pk = ?1
                             ORDER BY after DESC LIMIT ?3)
           AND (rows % ?2 <> 0
                OR (rows < (SELECT max(rows) FROM summary_resume WHERE session_pk = ?1) - ?4
                    AND ((rows / ?2) & ((rows / ?2) - 1)) <> 0))",
    )?
    .execute(params![session_pk, EVERY as i64, LATEST_KEPT, DENSE_ROWS])?;
    Ok(())
}

/// Rows a run reads from the index at a time, of messages and of events:
/// a run holds at most this many of each, whatever the session's length.
const PAGE: i64 = 256;

/// A session's rows after a key, messages and events merged in key order,
/// read a page at a time. The narrow columns of a page are read at once; a
/// message's blocks, calls and parses when it is reached.
struct Rows<'c> {
    session_pk: i64,
    after: Key,
    first_line: Option<Key>,
    messages: Page<MessageRow>,
    events: Page<EventRow>,
    /// The message IDs a shown message's parses name it by: a copy's
    /// content-named messages keep the copy's ID in its parses.
    ids: crate::writer::identity::Identities<'c>,
}

/// The rows of one table read so far and not yet folded, and where the
/// next page starts: the last row's `(session_order, id)`.
struct Page<R> {
    rows: std::collections::VecDeque<R>,
    from: (Vec<u8>, String),
    done: bool,
}

impl<R> Page<R> {
    fn new(order: &[u8]) -> Self {
        Self {
            rows: Default::default(),
            from: (order.to_vec(), String::new()),
            done: false,
        }
    }
}

impl<'c> Rows<'c> {
    fn after(
        conn: &'c Connection,
        session_pk: i64,
        after: &Key,
        layout: Option<&Layout<'_>>,
    ) -> Self {
        let first_line = layout.and_then(Layout::first).cloned();
        let messages = Page::new(
            first_line
                .as_ref()
                .map_or(after, |first| first.min(after))
                .order(),
        );
        Self {
            session_pk,
            after: after.clone(),
            first_line,
            messages,
            events: Page {
                done: *after >= Key::past_every_row(),
                ..Page::new(after.order())
            },
            ids: crate::writer::identity::Identities::new(conn),
        }
    }

    /// Reads the next page of messages when none is left unread.
    fn fill_messages(&mut self, conn: &Connection) -> Result<()> {
        while self.messages.rows.is_empty() && !self.messages.done {
            let layout_columns = self
                .first_line
                .as_ref()
                .map_or("", |_| MessageFields::COLUMNS);
            let page: Vec<MessageRow> = conn
                .prepare_cached(&format!(
                    "SELECT m.pk, m.id, m.session_order, m.written_by, m.prompt_kind, m.model,
                            m.at, m.words, m.stop_reason, m.duplicate_of IS NOT NULL,
                            {},
                            m.at_until, m.at_precision{}{layout_columns}
                     FROM message m INDEXED BY message_session
                     WHERE m.session_pk = ?1 AND (m.session_order, m.id) > (?2, ?3)
                     ORDER BY m.session_order, m.id LIMIT ?4",
                    crate::session_sql::own_messages("m", None),
                    if layout_columns.is_empty() { "" } else { ", " },
                ))?
                .query_map(
                    params![
                        self.session_pk,
                        self.messages.from.0,
                        self.messages.from.1,
                        PAGE
                    ],
                    |r| {
                        let id: String = r.get(1)?;
                        let order: Vec<u8> = r.get(2)?;
                        let key = Key::message(&order, &id);
                        let duplicate: bool = r.get(9)?;
                        let layout = if !duplicate
                            && self.first_line.as_ref().is_some_and(|first| key >= *first)
                        {
                            Some(MessageFields::read(r, 13)?)
                        } else {
                            None
                        };
                        Ok(MessageRow {
                            key,
                            pk: r.get(0)?,
                            id,
                            order,
                            written_by: r.get(3)?,
                            prompt_kind: r.get(4)?,
                            model: r.get(5)?,
                            at: r.get(6)?,
                            words: r.get(7)?,
                            stop_reason: r.get(8)?,
                            duplicate,
                            own: r.get(10)?,
                            at_until: r.get(11)?,
                            at_precision: r.get(12)?,
                            blocks: Vec::new(),
                            calls: Vec::new(),
                            inputs: Vec::new(),
                            layout,
                        })
                    },
                )?
                .collect::<rusqlite::Result<_>>()?;
            self.messages.done = (page.len() as i64) < PAGE;
            if let Some(last) = page.last() {
                self.messages.from = (last.order.clone(), last.id.clone());
            }
            let after = &self.after;
            self.messages.rows.extend(
                page.into_iter()
                    .filter(|m| m.key > *after || m.layout.is_some()),
            );
        }
        Ok(())
    }

    /// Reads the next page of events when none is left unread.
    fn fill_events(&mut self, conn: &Connection) -> Result<()> {
        while self.events.rows.is_empty() && !self.events.done {
            let page: Vec<(String, EventRow)> = conn
                .prepare_cached(
                    "SELECT e.id, e.session_order, e.kind, e.at, e.content_group,
                            e.content_start + e.content_length, e.data_length
                     FROM event e INDEXED BY event_session_order
                     WHERE e.session_pk = ?1 AND (e.session_order, e.id) > (?2, ?3)
                     ORDER BY e.session_order, e.id LIMIT ?4",
                )?
                .query_map(
                    params![
                        self.session_pk,
                        self.events.from.0,
                        self.events.from.1,
                        PAGE
                    ],
                    |r| {
                        let id: String = r.get(0)?;
                        let order: Vec<u8> = r.get(1)?;
                        Ok((
                            id.clone(),
                            EventRow {
                                key: Key::event(&order, &id),
                                kind: r.get(2)?,
                                at: r.get(3)?,
                                data: crate::content::ContentRange {
                                    group: r.get(4)?,
                                    start: r.get(5)?,
                                    length: r.get(6)?,
                                },
                            },
                        ))
                    },
                )?
                .collect::<rusqlite::Result<_>>()?;
            self.events.done = (page.len() as i64) < PAGE;
            if let Some((id, last)) = page.last() {
                self.events.from = (last.key.order().to_owned(), id.clone());
            }
            let after = &self.after;
            self.events
                .rows
                .extend(page.into_iter().map(|(_, e)| e).filter(|e| e.key > *after));
        }
        Ok(())
    }

    fn next(
        &mut self,
        conn: &Connection,
        mut layout: Option<&mut Layout<'_>>,
    ) -> Result<Option<SessionRow>> {
        loop {
            self.fill_messages(conn)?;
            self.fill_events(conn)?;
            let message_first = match (self.messages.rows.front(), self.events.rows.front()) {
                (None, None) => return Ok(None),
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (Some(m), Some(e)) => m.key < e.key,
            };
            if !message_first {
                return Ok(self.events.rows.pop_front().map(SessionRow::Event));
            }
            let mut message = self.messages.rows.pop_front().expect("looked at");
            let fields = message.layout.take();
            Self::blocks(conn, &mut message, fields.is_some())?;
            if let Some(fields) = fields {
                layout
                    .as_deref_mut()
                    .expect("layout requested")
                    .message(&message, fields)?;
            }
            if message.key > self.after {
                self.fold_fields(conn, &mut message)?;
                return Ok(Some(SessionRow::Message(Box::new(message))));
            }
        }
    }

    fn blocks(conn: &Connection, m: &mut MessageRow, layout: bool) -> Result<()> {
        static WITH_LAYOUT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
            format!(
                "SELECT b.pk, b.kind, b.text_id IS NOT NULL,
                    coalesce(CAST(b.source_position AS INTEGER), b.position), {}
             FROM block b {} WHERE b.message_pk = ?1 ORDER BY b.position",
                crate::ordered_blocks::COLUMNS,
                crate::ordered_blocks::TEXT_JOIN,
            )
        });
        let sql = if layout {
            WITH_LAYOUT.as_str()
        } else {
            "SELECT pk, kind, text_id IS NOT NULL FROM block WHERE message_pk = ?1 ORDER BY position"
        };
        m.blocks = conn
            .prepare_cached(sql)?
            .query_map([m.pk], |r| {
                Ok(BlockRow {
                    pk: r.get(0)?,
                    kind: r.get(1)?,
                    has_text: r.get(2)?,
                    layout: if layout {
                        Some(BlockFields::read(r, 3)?)
                    } else {
                        None
                    },
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(())
    }

    fn fold_fields(&mut self, conn: &Connection, m: &mut MessageRow) -> Result<()> {
        // Every tool-call row belongs to a tool-call block. The block scan
        // has already told us which messages can have calls.
        if m.blocks.iter().any(|block| block.kind == "tool_call") {
            m.calls = conn
                .prepare_cached(&format!(
                    "SELECT t.pk, t.call_block_pk, t.tool, t.action, t.command, t.command_norm,
                            t.run_by_script, coalesce(t.at, ?2), t.outcome,
                            rm.session_order, rm.id,
                            CASE WHEN {} THEN rm.at END,
                            t.result_message_id IS NOT NULL
                     FROM block b CROSS JOIN tool_call t ON t.call_block_pk = b.pk
                     LEFT JOIN message rm ON rm.id = t.result_message_id
                     WHERE b.message_pk = ?1 AND t.session_pk = ?3
                     ORDER BY b.position, t.call_id, t.command_norm, t.tool",
                    crate::session_sql::own_messages("rm", None)
                ))?
                .query_map(params![m.pk, m.at, self.session_pk], |r| {
                    let order: Option<Vec<u8>> = r.get(9)?;
                    Ok(CallRow {
                        pk: r.get(0)?,
                        block_pk: r.get(1)?,
                        tool: r.get(2)?,
                        action: r.get(3)?,
                        command: r.get(4)?,
                        command_norm: r.get(5)?,
                        run_by_script: r.get(6)?,
                        at: r.get(7)?,
                        outcome: r.get(8)?,
                        paired: r.get(12)?,
                        result: match order {
                            Some(order) => Some(ResultRow {
                                order,
                                id: r.get(10)?,
                                own_at: r.get(11)?,
                            }),
                            None => None,
                        },
                    })
                })?
                .collect::<rusqlite::Result<_>>()?;
        }
        let mut inputs = std::collections::BTreeSet::new();
        let mut of_id = conn
            .prepare_cached("SELECT DISTINCT input_pk FROM message_parse WHERE message_id = ?1")?;
        for stated in self.ids.stated_messages(&m.id)? {
            for input in of_id.query_map([&stated], |r| r.get::<_, i64>(0))? {
                inputs.insert(input?);
            }
        }
        m.inputs = inputs.into_iter().collect();
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn layout_only(
    conn: &Connection,
    session_pk: i64,
    mut layout: Layout<'_>,
) -> Result<super::lines::Lines> {
    let mut rows = Rows::after(conn, session_pk, &Key::past_every_row(), Some(&layout));
    let row = rows.next(conn, Some(&mut layout))?;
    debug_assert!(row.is_none());
    layout.finish()
}
