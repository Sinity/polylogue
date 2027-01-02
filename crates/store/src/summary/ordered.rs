//! Folds: session summaries whose value depends on the session's rows in
//! order, computed by one driver ([`Run`]) from a stored state.
//!
//! A session's rows are its messages and events, in the order of their
//! [`Key`]. One ordered read of the rows after a stored state
//! serves every fold. The driver keeps the folds' state after the last row
//! it read, and at every [`EVERY`]th row, so a change before the end starts
//! again from the nearest state before it, not from the first row; it
//! never adds or subtracts what a change contributed. Folding the rows
//! after a state gives what folding every row from the start gives, which
//! `summaries_after_any_appends_equal_those_from_the_final_rows` checks.

mod restart;

use super::lines;
use super::suffix::Suffix;
use crate::Result;
use crate::measure::time::intervals::{Clock, ReplayData};
pub(crate) use polylogue_model::session_order::Key;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::cell::RefCell;
use std::sync::Arc;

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
/// 39,185-message session stored 95 MB. A change
/// before the window, which is rare, reads at most half the rows before it.
const DENSE_ROWS: i64 = 4_096;

/// Limit end states to this size. Once periodic checkpoints exist, apply
/// the limit before compression too: otherwise every append to a
/// long session could compress megabytes of state. The summary thread keeps
/// each session's latest end state in memory instead ([`EndStates`]), so the
/// next run resumes from it; only after a restart does a run resume from the
/// last stored state and read up to [`EVERY`] rows again.
const END_STATE_LIMIT: usize = 64 << 10;

/// Before the first periodic checkpoint, even a few shared prompts can
/// carry thousands of input spans. Keep a compact encoding if it fits so
/// a restart need not read all the statements of those prompts again.
fn pack_end(rows: u64, state: &[u8]) -> Result<Option<Vec<u8>>> {
    if rows >= EVERY && state.len() > END_STATE_LIMIT {
        return Ok(None);
    }
    let packed = crate::encoding::pack_bytes(state)?;
    Ok((packed.len() <= END_STATE_LIMIT).then_some(packed))
}

#[test]
fn an_append_uses_the_published_end_without_opening_a_checkpoint() {
    let conn = Connection::open_in_memory().unwrap();
    let mut cache = EndStates::default();
    let states = [2, 6].map(|n| ResumeState {
        after: Key(vec![n]),
        rows: u64::from(n),
        state: vec![n],
    });
    let candidate = cache.put(
        1,
        states.into(),
        ReplayData::default(),
        None,
        None,
        Key(vec![5]),
    );
    cache.publish(1, candidate, 7);
    let ends = std::sync::Mutex::new(cache);
    let driver = OrderedSummaryDriver {
        conn: &conn,
        end_states: Some(&ends),
    };
    let before = |commit, n| {
        driver
            .before(1, Some(commit), &Key(vec![n]))
            .unwrap()
            .map(|s| s.rows)
    };
    // No summary_resume table yet. An append must not even prepare that read.
    assert_eq!(before(7, 8), Some(6));
    conn.execute_batch("CREATE TABLE summary_resume(session_pk, after, rows, state);")
        .unwrap();
    conn.execute(
        "INSERT INTO summary_resume VALUES (1, X'04', 4, ?1)",
        [crate::encoding::pack_bytes(&[4]).unwrap()],
    )
    .unwrap();
    assert_eq!(before(7, 6), Some(4));
    assert_eq!(before(7, 4), Some(2));
    assert_eq!(before(7, 2), None);
    assert_eq!(before(8, 8), Some(4));
    assert_eq!(before(8, 4), None);
}

#[test]
fn an_outrun_fold_can_keep_inputs_but_cannot_publish_outputs() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::summary::span::replay_rows;
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 1, 1000, "first"));
    let pk = w.session_pk("claude-code:s");
    let db = w.archive.open_index_read().unwrap();
    let mut timing = ReplayData::default();
    let _ = replay_rows(&db, pk, Some(&mut timing)).unwrap();
    let size = timing.size();
    assert!(size > 0);
    timing.set_span(Some(Arc::new(
        crate::measure::time::Prefix::of_events(1, 2).finish(),
    )));
    assert!(timing.size() > size);
    let mut cache = EndStates::default();
    let order = |at| polylogue_model::session_order::message_order(Some(at), "input", 0, 0);
    let prefix = Arc::new(MessagePrefix {
        through: order(3),
        commands: None,
        tokens: None,
    });
    let later_key = Key::message(&order(4), "later");
    let candidate = cache.put(
        pk,
        Vec::new(),
        timing,
        Some(vec![1]),
        Some(Arc::clone(&prefix)),
        Key::start(),
    );
    let pending = cache.prior(pk, Some(7), &later_key, &Key::start(), true);
    assert!(pending.rows.prefix.is_none());
    assert_eq!(pending.timing.size(), 0);
    cache.settle(
        pk,
        EndStateVersion::Candidate(candidate),
        EndStateVersion::Retry {
            commit: 7,
            unchanged: 0,
            processes_intact: false,
        },
    );
    for dirty in [
        Key::start(),
        Key::message(&order(2), "earlier"),
        Key::message(&prefix.through, "tie"),
    ] {
        let inputs = cache.prior(pk, Some(7), &dirty, &Key::start(), false);
        assert!(inputs.rows.prefix.is_none());
    }
    for commit in [None, Some(8)] {
        let stale = cache.prior(pk, commit, &later_key, &Key::start(), true);
        assert!(stale.rows.prefix.is_none());
        assert_eq!(stale.timing.size(), 0);
    }
    assert!(cache.published(pk, Some(7)).is_none());
    let retry = cache.prior(pk, Some(7), &later_key, &Key::start(), true);
    assert!(matches!(retry.rows.processes, PriorProcesses::Unknown));
    assert!(retry.span.is_none() && retry.rows.last_message.is_none() && !retry.appended);
    assert!(Arc::ptr_eq(&retry.rows.prefix.unwrap(), &prefix));
    assert_eq!(retry.timing.size(), size);
    assert_eq!(cache.bytes, cache.states[&pk].size());
    assert_eq!(
        cache
            .prior(pk, Some(7), &later_key, &Key::start(), true)
            .timing
            .size(),
        0
    );
    // A delayed completion cannot validate the next candidate.
    let later = cache.put(
        pk,
        Vec::new(),
        ReplayData::default(),
        None,
        None,
        Key::start(),
    );
    cache.publish(pk, candidate, 7);
    assert!(cache.published(pk, Some(7)).is_none());
    cache.publish(pk, later, 8);
    assert!(cache.published(pk, Some(8)).is_some());
    let bound = Key(vec![5]);
    let next = cache.put(
        pk,
        Vec::new(),
        ReplayData::default(),
        None,
        None,
        bound.clone(),
    );
    let processes = |cache: &mut EndStates, commit, after: &Key| {
        cache
            .prior(pk, Some(commit), &Key::past_every_row(), after, false)
            .rows
            .processes
    };
    assert!(matches!(
        processes(&mut cache, 8, &bound),
        PriorProcesses::Unknown
    ));
    cache.settle(
        pk,
        EndStateVersion::Candidate(next),
        EndStateVersion::Retry {
            commit: 8,
            unchanged: 0,
            processes_intact: true,
        },
    );
    assert!(
        matches!(processes(&mut cache, 8, &bound), PriorProcesses::Through(key) if key == bound)
    );
    assert!(matches!(
        processes(&mut cache, 8, &Key::start()),
        PriorProcesses::Unknown
    ));
    assert!(cache.published(pk, Some(8)).is_none());
    assert!(matches!(
        processes(&mut cache, 9, &bound),
        PriorProcesses::Unknown
    ));
}

#[test]
fn short_transcripts_can_keep_a_compressible_end_without_relaxing_the_byte_limit() {
    let repeated = vec![b'0'; END_STATE_LIMIT * 2];
    let packed = pack_end(EVERY - 1, &repeated).unwrap().unwrap();
    assert_eq!(crate::encoding::unpack_bytes(&packed).unwrap(), repeated);
    assert!(pack_end(EVERY, &repeated).unwrap().is_none());

    let mut distinct = Vec::new();
    for n in 0..4096_u32 {
        distinct.extend_from_slice(blake3::hash(&n.to_le_bytes()).as_bytes());
    }
    assert!(pack_end(3, &distinct).unwrap().is_none());
}

/// Bytes of end states the summary thread keeps in memory at most, oldest
/// out first: the end states of every session a pass is folding, a
/// long session's being about a megabyte.
const END_STATES_BYTES: usize = 256 << 20;

/// Each session's latest fold states, in memory, for the index whose
/// instance they were folded on: the state after the last row a run read,
/// the state before the first row of that run holding a call no result
/// names yet, and states before the trailing inactive messages and unplaced events. A state stands for the rows up to its row as a run read
/// them; a change at or before that row marks the session pending from no
/// later than it, so a run resumes from a state only when it is before
/// where the session is pending from, as with a stored state. An append
/// resumes from the end, or from before the unplaced events it comes
/// before; a result that answers a call of the run before
/// resumes from before that call, and reads again only the rows since.
#[derive(Default)]
pub(crate) struct EndStates {
    states: std::collections::HashMap<i64, SessionEnd>,
    next_candidate: u64,
    order: std::collections::VecDeque<i64>,
    bytes: usize,
}

pub(super) struct MessagePrefix {
    pub(super) through: Vec<u8>,
    pub(super) commands: Option<super::triage::Prefix>,
    tokens: Option<super::tokens::Prefix>,
}

impl MessagePrefix {
    fn size(&self) -> usize {
        self.through.capacity()
            + self
                .commands
                .as_ref()
                .map_or(0, super::triage::Prefix::size)
            + self.tokens.as_ref().map_or(0, super::tokens::Prefix::size)
    }

    fn precedes(&self, dirty: &[u8]) -> bool {
        self.through.as_slice() < dirty
    }
}

/// A strict cut excludes every message tied at the dirty order. The
/// ordinary query still owns short sessions and unrestricted replays.
pub(super) fn recent(
    conn: &Connection,
    pk: i64,
    dirty: &[u8],
    prior: Option<Arc<MessagePrefix>>,
) -> Result<Option<Arc<MessagePrefix>>> {
    let boundary = |offset: i64| {
        conn.prepare_cached(
        "SELECT session_order FROM message WHERE session_pk=?1 ORDER BY session_order DESC LIMIT 1 OFFSET ?2"
    )?.query_row(params![pk,offset], |r| r.get::<_,Vec<u8>>(0)).optional()
    };
    let prior = prior.filter(|p| p.precedes(dirty));
    if let Some(p) = &prior
        && boundary(512)?.is_none_or(|old| old <= p.through)
    {
        return Ok(prior);
    }
    let Some(through) = boundary(64)? else {
        return Ok(None);
    };
    if through.as_slice() >= dirty {
        return Ok(prior);
    }
    // Move the existing cut forward. A call tied at the old cut is
    // already included, and every tie at the new cut moves with it.
    let (commands, tokens) = if let Some(p) = prior {
        (
            match &p.commands {
                Some(c) => c.advance(conn, pk, &p.through, &through)?,
                None => None,
            },
            match &p.tokens {
                Some(t) => t.advance(conn, pk, &p.through, &through)?,
                None => None,
            },
        )
    } else {
        (
            super::triage::Prefix::read(conn, pk, &through)?,
            super::tokens::Prefix::read(conn, pk, &through)?,
        )
    };
    Ok(Some(Arc::new(MessagePrefix {
        commands,
        tokens,
        through,
    })))
}

struct SessionEnd {
    version: EndStateVersion,
    last_message: Option<Vec<u8>>,
    process_bound: Key,
    states: Vec<ResumeState>,
    timing: ReplayData,
    prefix: Option<Arc<MessagePrefix>>,
}

impl SessionEnd {
    fn messages_before(&self, from: &Key) -> Option<&[u8]> {
        self.last_message
            .as_deref()
            .filter(|old| *old < from.order())
    }

    fn size(&self) -> usize {
        self.states.iter().map(|s| s.state.len()).sum::<usize>()
            + self.process_bound.0.capacity()
            + self.timing.size()
            + self.prefix.as_ref().map_or(0, |p| p.size())
            + self.last_message.as_ref().map_or(0, Vec::len)
    }
}

#[derive(PartialEq, Eq)]
pub(super) enum EndStateVersion {
    Candidate(u64),
    Published(i64),
    // A committed rejection leaves the session pending. Only immutable
    // inputs before that pending change can survive, never its outputs.
    Retry {
        commit: i64,
        unchanged: usize,
        processes_intact: bool,
    },
}

/// Evidence for a single fold, cut at its first dirty key. No lock is
/// needed while ending the folds, even if another run evicts the entry.
#[derive(Default)]
struct Prior {
    rows: PriorRows,
    appended: bool,
    span: Option<Arc<crate::measure::time::Timing>>,
    timing: ReplayData,
}

/// What remains applicable after the folds consume the timing inputs.
#[derive(Default)]
struct PriorRows {
    last_message: Option<Vec<u8>>,
    prefix: Option<Arc<MessagePrefix>>,
    processes: PriorProcesses,
}

#[derive(Default)]
enum PriorProcesses {
    #[default]
    Unknown,
    /// No process rows after the checkpoint. Keep the tighter bound.
    Through(Key),
    /// The checkpoint precedes unchanged lines already published.
    Replayed,
}

impl EndStates {
    fn published(&self, session_pk: i64, commit: Option<i64>) -> Option<&SessionEnd> {
        let saved = self.states.get(&session_pk)?;
        if !commit.is_some_and(|commit| saved.version == EndStateVersion::Published(commit)) {
            return None;
        }
        Some(saved)
    }

    /// Decide what this publication proves before moving any timing inputs.
    /// A retry can supply verified inputs, never the rejected fold's totals.
    fn prior(
        &mut self,
        pk: i64,
        commit: Option<i64>,
        from: &Key,
        after: &Key,
        take_timing: bool,
    ) -> Prior {
        let Some(saved) = self.states.get_mut(&pk) else {
            return Prior::default();
        };
        let retry = match saved.version {
            EndStateVersion::Published(n) if Some(n) == commit => None,
            EndStateVersion::Retry {
                commit: n,
                unchanged,
                processes_intact,
            } if Some(n) == commit => Some((unchanged, processes_intact)),
            _ => return Prior::default(),
        };
        let mut prior = Prior::default();
        if retry.is_none() {
            prior.rows.last_message = saved.messages_before(from).map(<[u8]>::to_vec);
            prior.appended = saved.states.last().is_some_and(|end| &end.after == after);
            prior.span = saved.timing.span();
        }
        // A rejected write leaves the old process rows in place. Its
        // bound still covers them only if no old lines could be withdrawn.
        let bound = &saved.process_bound;
        if bound <= after && retry.is_none_or(|(_, intact)| intact) {
            prior.rows.processes = PriorProcesses::Through(bound.clone());
        } else if retry.is_none() && bound < from {
            prior.rows.processes = PriorProcesses::Replayed;
        }
        // Command and price groups depend only on message inputs through
        // their strict cut, also on retry. Ties belong to the dirty suffix.
        prior.rows.prefix = saved
            .prefix
            .as_ref()
            .filter(|p| p.precedes(from.order()))
            .cloned();
        if take_timing {
            self.bytes -= saved.timing.size();
            prior.timing = std::mem::take(&mut saved.timing);
            if let Some((unchanged, _)) = retry {
                prior.timing.keep_verified(unchanged);
            }
        }
        prior
    }

    /// Candidates share the cache bound with published states. Other folds
    /// can evict a candidate before its write commits.
    fn put(
        &mut self,
        session_pk: i64,
        states: Vec<ResumeState>,
        timing: ReplayData,
        last_message: Option<Vec<u8>>,
        prefix: Option<Arc<MessagePrefix>>,
        process_bound: Key,
    ) -> u64 {
        self.next_candidate += 1;
        let candidate = self.next_candidate;
        let saved = SessionEnd {
            version: EndStateVersion::Candidate(candidate),
            last_message,
            process_bound,
            prefix,
            states,
            timing,
        };
        self.bytes += saved.size();
        if let Some(old) = self.states.insert(session_pk, saved) {
            self.bytes -= old.size();
        } else {
            self.order.push_back(session_pk);
        }
        while self.bytes > END_STATES_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.states.remove(&oldest) {
                self.bytes -= old.size();
            }
        }
        candidate
    }

    pub(super) fn publish(&mut self, pk: i64, candidate: u64, commit: i64) {
        self.settle(
            pk,
            EndStateVersion::Candidate(candidate),
            EndStateVersion::Published(commit),
        );
    }

    pub(super) fn settle(
        &mut self,
        session_pk: i64,
        expected: EndStateVersion,
        version: EndStateVersion,
    ) {
        if let Some(saved) = self.states.get_mut(&session_pk)
            && saved.version == expected
        {
            saved.version = version;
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
    pub role: String,
    pub written_by: String,
    pub prompt_kind: Option<String>,
    pub model: Option<String>,
    pub at: Option<i64>,
    /// The exclusive end of its time's period, when the time is a period.
    pub at_until: Option<i64>,
    pub at_precision: Option<String>,
    pub output_tokens: Option<i64>,
    pub words: i64,
    pub stop_reason: Option<String>,
    pub duplicate: bool,
    /// Shown in the session's own population: not a duplicate, and not off
    /// the active path.
    pub own: bool,
    /// Its blocks in order.
    pub blocks: Vec<BlockRow>,
    pub calls: Vec<CallRow>,
    /// For a timed message stated just once, the input of that statement.
    pub sole_input: Option<i64>,
}

pub(crate) struct BlockRow {
    pub pk: i64,
    pub kind: String,
}

/// A tool call of a message, with its result's place.
pub(crate) struct CallRow {
    pub background: bool,
    pub poll: bool,
    pub block_pk: i64,
    pub position: i64,
    pub call_id: Option<String>,
    pub result_at: Option<i64>,
    /// `None` when the source does not name the tool.
    pub tool: Option<String>,
    pub action: Option<String>,
    /// The working directory the call itself gives.
    pub directory: Option<String>,
    pub path: Option<String>,
    pub command: Option<polylogue_model::command::Invocation>,
    pub command_norm: Option<String>,
    pub run_by_script: bool,
    /// The call's own time, else its message's.
    pub at: Option<i64>,
    pub outcome: String,
    /// Triage checks for the result message itself, including on background calls.
    pub missing_result_message: bool,
    /// A result names the call.
    pub paired: bool,
    /// Whether it counts as an action ([`crate::session_sql::counts_as_action`]).
    pub counted: bool,
    /// The result's message, when the call has a result and it is stored.
    pub result: Option<ResultRow>,
}

pub(crate) struct ResultRow {
    pub inactive: bool,
    pub order: Vec<u8>,
    pub id: String,
    /// When the call ended, when its result message is in its session's own
    /// population: a background call's recorded outcome time (`result_at`),
    /// else the result message's time.
    pub own_at: Option<i64>,
}

pub(crate) struct EventRow {
    pub(super) pk: i64,
    pub key: Key,
    pub kind: String,
    pub at: Option<i64>,
    /// Where its data is stored.
    pub data: crate::content::ContentRange,
    pub hash: polylogue_model::BlobHash,
}

impl EventRow {
    pub(super) fn times_messages(&self) -> bool {
        matches!(self.kind.as_str(), "item_time" | "task_complete")
    }
}

impl Suffix<EventRow> {
    pub(super) fn fill_events(&mut self, conn: &Connection) -> Result<()> {
        self.fill(
            conn,
            "SELECT e.id, e.session_order, e.kind, e.at, s.content_group,
                            s.content_start + s.content_length, s.data_length, e.pk, s.hash
                     FROM event e INDEXED BY event_session_order
                     JOIN event_parse s ON s.pk = e.statement_pk
                     WHERE e.session_pk = ?1",
            "e",
            |r| {
                let id: String = r.get(0)?;
                let order: Vec<u8> = r.get(1)?;
                Ok(EventRow {
                    pk: r.get(7)?,
                    key: Key::event(&order, &id),
                    kind: r.get(2)?,
                    at: r.get(3)?,
                    data: crate::content::ContentRange {
                        group: r.get(4)?,
                        start: r.get(5)?,
                        length: r.get(6)?,
                    },
                    hash: polylogue_model::BlobHash(r.get(8)?),
                })
            },
            |e| &e.key,
        )
    }
}

/// What a fold may read besides the row: stored content, through the run's
/// connection.
pub(crate) struct Context<'c> {
    pub conn: &'c Connection,
    pub session_pk: i64,
    reader: RefCell<crate::content::Reader>,
    pub(super) timing: RefCell<Option<ReplayData>>,
    pub(super) timing_unchanged: bool,
    pub(super) group_calls: bool,
}

impl<'c> Context<'c> {
    pub(super) fn new(conn: &'c Connection, session_pk: i64) -> Self {
        Self {
            conn,
            session_pk,
            reader: RefCell::default(),
            timing: RefCell::default(),
            timing_unchanged: false,
            group_calls: true,
        }
    }

    pub(crate) fn text(&self, at: crate::content::ContentRange) -> Result<String> {
        self.reader.borrow_mut().text(self.conn, at)
    }

    pub(crate) fn json<T: DeserializeOwned>(&self, at: crate::content::ContentRange) -> Result<T> {
        self.reader.borrow_mut().json(self.conn, at)
    }
}

/// Whether a fold can go on from its state.
pub(crate) enum ResumeCheck {
    Continue,
    /// A clock precedes the settled prefix. Resume before that clock.
    Restart(i64),
}

/// A summary computed by folding a session's rows in order.
pub(crate) trait OrderedSummary {
    type State: Serialize + DeserializeOwned + Default;
    /// The publication key and its independent semantic version.
    const NAME: &'static str;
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

#[derive(Clone, Copy)]
pub(super) enum Source {
    Both,
    MessagesAndHeader,
    Messages,
    Events,
    FirstPrompt,
}

/// The same declarations drive joint suffix reads and rule-only refreshes.
macro_rules! ordered_summaries {
    ($( $field:ident: $summary:ty => $source:ident),* $(,)?) => {
        #[derive(Default, Serialize, Deserialize)]
        pub(crate) struct States {
            $($field: <$summary as OrderedSummary>::State,)*
        }

        impl States {
            fn each(&mut self, visit: &mut impl Visit) -> Result<()> {
                $(visit.visit::<$summary>(&mut self.$field)?;)*
                Ok(())
            }

            fn selected(&mut self, names: &[&str], visit: &mut impl Visit) -> Result<()> {
                $(if names.contains(&<$summary as OrderedSummary>::NAME) {
                    visit.visit::<$summary>(&mut self.$field)?;
                })*
                Ok(())
            }
        }

        pub(super) const DECLARED: &[super::Summary] = &[
            $(super::Summary { name: <$summary as OrderedSummary>::NAME,
                version: <$summary as OrderedSummary>::VERSION, kind: super::Kind::Ordered(Source::$source) },)*
        ];
    };
}

pub(super) fn moved(names: &[&str]) -> bool {
    DECLARED.iter().any(|rule| names.contains(&rule.name))
}

ordered_summaries! {
    counts: super::counts::Counts => Both,
    inputs: super::session::Inputs => MessagesAndHeader,
    span: super::span::SessionSpan => Both,
    values: super::values::Values => Messages,
    title: super::title::Title => FirstPrompt,
    live: super::live::Live => Events,
    work: super::work::Work => Messages,
}

/// A rule move has no edited suffix and cannot publish a joint checkpoint.
/// Read only the sources of the affected folds, with the usual row ordering.
pub(super) fn refresh(
    conn: &Connection,
    pk: i64,
    names: &[&str],
    out: &mut super::Output,
) -> Result<()> {
    let mut cx = Context::new(conn, pk);
    cx.group_calls = names.contains(&super::counts::TOOL_COUNTS.name);
    let mut states = States::default();
    let mut reader = Rows::after(pk, &Key::start());
    let (mut messages, mut events, mut prompt) = (false, false, false);
    for rule in DECLARED.iter().filter(|r| names.contains(&r.name)) {
        match rule.kind {
            super::Kind::Ordered(Source::Both) => {
                messages = true;
                events = true;
            }
            super::Kind::Ordered(Source::Messages | Source::MessagesAndHeader) => messages = true,
            super::Kind::Ordered(Source::Events) => events = true,
            super::Kind::Ordered(Source::FirstPrompt) => prompt = true,
            _ => unreachable!("ordered declarations"),
        }
    }
    if !events {
        reader.events.skip();
    }
    if !messages && !prompt {
        reader.messages.skip();
    }
    while let Some(row) = reader.next(conn)? {
        let mut step = Step {
            row: &row,
            cx: &cx,
            out,
            restart: None,
        };
        states.selected(names, &mut step)?;
        if step.restart.is_some() {
            return Err(crate::StoreError::internal(
                "a fold from the beginning requested an earlier state",
            ));
        }
        #[cfg(any(test, feature = "fixture"))]
        ROWS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !messages && prompt && matches!(states.title, super::title::State::Seen(_)) {
            prompt = false;
            reader.messages.skip();
        }
    }
    states.selected(names, &mut Rest)?;
    states.selected(names, &mut End { cx: &cx, out })?;
    Ok(())
}

/// Steps every ordered summary over one row, noting the first that has to
/// start the session again.
struct Step<'r, 'c, 'o> {
    row: &'r SessionRow,
    cx: &'r Context<'c>,
    out: &'o mut super::Output,
    restart: Option<(&'static str, i64)>,
}

impl Visit for Step<'_, '_, '_> {
    fn visit<F: OrderedSummary>(&mut self, state: &mut F::State) -> Result<()> {
        if let ResumeCheck::Restart(at) = F::step(state, self.row, self.cx, self.out)? {
            self.restart = Some((F::NAME, at));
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

impl ResumeState {
    /// The session's intervals this state stands for, which a run resumed
    /// from it does not emit again.
    pub(super) fn intervals(&self) -> Result<super::span::Emitted> {
        Ok(crate::encoding::unpack_json::<States>(&self.state)?
            .span
            .emitted())
    }
}

struct RunInput<'a> {
    message_from: Option<&'a Key>,
    from: &'a Key,
    resume_at: Option<i64>,
    states: States,
    after: Key,
    rows: u64,
    began: RunStart,
    sparse: bool,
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

/// How the session's message rows compare with the last publication.
/// Appended carries the previous last message order, excluding ties.
pub(super) enum MessageChange {
    Replay,
    Unchanged,
    Appended {
        after: Vec<u8>,
        triage: Option<super::triage::Facts>,
    },
}

/// What a run folded: from where, every fold's output and the states to
/// keep.
pub(crate) struct OrderedSummaryRun {
    pub(super) transcript: Option<lines::Lines>,
    pub(super) messages: MessageChange,
    pub(super) processes_intact: bool,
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
        self.resume(session_pk, from, Some(from), None, None)
    }

    pub(super) fn resume(
        &self,
        session_pk: i64,
        from: &Key,
        message_from: Option<&Key>,
        resume_at: Option<i64>,
        unpublished: Option<&str>,
    ) -> Result<OrderedSummaryRun> {
        // A checkpoint covers summary state only. The first transcript
        // needs the entire ordered stream, including its earliest units.
        let start = Key::start();
        let from = if unpublished.is_some() { &start } else { from };
        let mut retry = None;
        loop {
            let mut limit = from.clone();
            let (states, after, rows) = loop {
                let Some(ResumeState { after, rows, state }) =
                    self.before(session_pk, resume_at, &limit)?
                else {
                    break (States::default(), Key::start(), 0);
                };
                let Ok(states) = serde_json::from_slice::<States>(&state) else {
                    // A stored checkpoint can have the current compression
                    // but lack fields required by today's calculation.
                    limit = after;
                    continue;
                };
                if retry.is_none_or(|(_, at)| states.span.can_resume(at)) {
                    break (states, after, rows);
                }
                limit = after;
            };
            let began = match retry {
                _ if !after.is_start() => RunStart::Kept { rows },
                Some((name, _)) => RunStart::First(RecomputeCause::Restart(name)),
                None if from.is_start() => RunStart::First(RecomputeCause::Change),
                None => RunStart::First(RecomputeCause::NoState),
            };
            // A retry must not settle a new prefix across the offending
            // clock. Another rejection therefore strictly lowers the clock
            // bound and rules out at least the state we just tried.
            let initial = RunInput {
                message_from,
                from,
                resume_at,
                states,
                after,
                rows,
                began,
                sparse: retry.is_none(),
            };
            match self.run_ordered_summaries(session_pk, initial, unpublished)? {
                Ok(folded) => return Ok(folded),
                Err(restart) => retry = Some(restart),
            }
        }
    }

    fn before(
        &self,
        session_pk: i64,
        resume_at: Option<i64>,
        from: &Key,
    ) -> Result<Option<ResumeState>> {
        if from.is_start() {
            return Ok(None);
        }
        let cached = if let Some(cache) = self.end_states {
            let cache = polylogue_model::LockExt::locked(cache);
            let saved = cache.published(session_pk, resume_at);
            // The final candidate is the end of this exact publication.
            // No stored checkpoint can be newer. An earlier change (e.g.
            // pairing a call) can still have a better checkpoint on disk.
            if let Some(end) = saved.and_then(|s| s.states.last())
                && end.after < *from
            {
                return Ok(Some(end.clone()));
            }
            saved
                .and_then(|s| {
                    s.states
                        .iter()
                        .filter(|state| state.after < *from)
                        .max_by(|a, b| a.after.cmp(&b.after))
                })
                .cloned()
        } else {
            None
        };
        let stored = self
            .conn
            .prepare_cached(
                "SELECT after, rows, state FROM summary_resume
                 WHERE session_pk = ?1 AND after < ?2 ORDER BY after DESC LIMIT 1",
            )?
            .query_row(params![session_pk, from.0], |r| {
                Ok(ResumeState {
                    after: Key(r.get(0)?),
                    rows: r.get(1)?,
                    state: r.get(2)?,
                })
            })
            .optional()?;
        // Only the database stores compressed states. A discarded or
        // unreadable cache entry costs this session a longer replay. Never
        // reinterpret the bytes with a different decoder.
        if let Some(mut disk) = stored
            && cached.as_ref().is_none_or(|mem| disk.after > mem.after)
            && let Ok(raw) = crate::encoding::unpack_bytes(&disk.state)
        {
            disk.state = raw;
            return Ok(Some(disk));
        }
        Ok(cached)
    }

    fn run_ordered_summaries(
        &self,
        session_pk: i64,
        initial: RunInput<'_>,
        unpublished: Option<&str>,
    ) -> Result<std::result::Result<OrderedSummaryRun, (&'static str, i64)>> {
        let RunInput {
            message_from,
            from,
            resume_at,
            mut states,
            after,
            mut rows,
            began,
            sparse,
        } = initial;
        let mut cx = Context::new(self.conn, session_pk);
        cx.group_calls = message_from.is_some();
        let mut timing_changed = false;
        let mut triage = super::triage::Append::default();
        let mut clocks = Vec::new();
        let mut output = super::Output::default();
        let mut kept = Vec::new();
        let mut dense_from = None;
        let mut last = None;
        let mut read = 0;
        let mut reader = Rows::after(session_pk, &after);
        reader.transcript = unpublished
            .map(|id| lines::First::new(self.conn, session_pk, id))
            .transpose()?;
        // Prefer the open call at the tip. An older call may never get
        // a result, while each new result reaches back to the last message.
        let mut open: Option<ResumeState> = None;
        // The state before the run's first unplaced event: every placed
        // row a later append adds comes before those events, so that run
        // resumes from here and reads again only them.
        let mut placed: Option<ResumeState> = None;
        // Advancing an active leaf can admit messages already stored
        // beyond it. Resume just before that tail, including any event
        // following the old leaf, instead of replaying a checkpoint span.
        let mut inactive = None;
        while let Some(row) = reader.next(self.conn)? {
            match &row {
                SessionRow::Event(e) if !e.times_messages() => {}
                SessionRow::Event(e) => {
                    timing_changed |= e.key >= *from;
                    if self.end_states.is_some() && clocks.len() <= ReplayData::MAX_MEMBERS {
                        clocks.push(Clock::new(e.key.clone(), &e.kind, e.data, e.pk));
                    }
                }
                SessionRow::Message(m) => {
                    timing_changed |= m.key >= *from;
                    // The run can start at a checkpoint before the dirty key.
                    // In a proven append only the suffix can change triage.
                    if message_from.is_some_and(|key| m.order.as_slice() >= key.order()) {
                        triage.observe(m);
                    }
                }
            }
            // A run can resume immediately before the same tail on every
            // publication. Its first row still has a predecessor: the
            // already settled state we resumed from.
            let before = || -> Result<Option<ResumeState>> {
                let (key, state) = if let Some(key) = &last {
                    (key, settled_copy(&states)?)
                } else if !after.is_start() {
                    (&after, serde_json::to_vec(&states)?)
                } else {
                    return Ok(None);
                };
                Ok(Some(ResumeState {
                    after: key.clone(),
                    rows,
                    state,
                }))
            };
            if self.end_states.is_some()
                && let SessionRow::Message(message) = &row
                && !message.duplicate
            {
                // A call reads its result's visibility, so a leaf on
                // the call itself can reach back before the marker.
                if message.own
                    && !message
                        .calls
                        .iter()
                        .any(|call| call.result.as_ref().is_some_and(|result| result.inactive))
                {
                    inactive = None;
                } else if inactive.is_none() {
                    inactive = before()?;
                }
            }
            if self.end_states.is_some() && placed.is_none() && row.key().is_unplaced() {
                placed = before()?;
            }
            // The state kept here is a settled copy, and the run goes on
            // from its own: a run from the first row settles nothing
            // early, yet keeps this state, so the runs after a result's
            // arrival resume from it rather than from a stored state a
            // later row reaches back before (which would start them over
            // from the first row each time).
            if self.end_states.is_some()
                && matches!(&row, SessionRow::Message(message)
                    if message.calls.iter().any(|call| !call.paired))
                && (open.is_none() || reader.last_message(self.conn)?)
            {
                open = before()?;
            }
            let mut step = Step {
                row: &row,
                cx: &cx,
                out: &mut output,
                restart: None,
            };
            states.each(&mut step)?;
            if let Some(restart) = step.restart {
                return Ok(Err(restart));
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
            if kept.last().is_none_or(|k| k.after != last)
                && let Some(packed) = pack_end(rows, &state)?
            {
                kept.push(ResumeState {
                    after: last.clone(),
                    rows,
                    state: packed,
                });
            }
            // A lineage-only publication can supersede the in-memory
            // state without reading any more rows. Keep a small tail
            // checkpoint under the same retention rule as the last row.
            if let Some(tail) = &inactive
                && tail.after > after
                && let Err(at) = kept.binary_search_by(|k| k.after.cmp(&tail.after))
                && let Some(packed) = pack_end(tail.rows, &tail.state)?
            {
                kept.insert(
                    at,
                    ResumeState {
                        after: tail.after.clone(),
                        rows: tail.rows,
                        state: packed,
                    },
                );
            }
            if let Some(end_states) = self.end_states {
                // As with stored states: intervals written whole replace
                // those of the states before the row that asked for it.
                let whole_from = states.span.whole_from();
                let prior = polylogue_model::LockExt::locked(end_states).prior(
                    session_pk,
                    resume_at,
                    from,
                    &after,
                    whole_from.is_some(),
                );
                output.previous_span = prior.span;
                if whole_from.is_some() {
                    let mut timing = prior.timing;
                    // Revisited rows before the dirty key cannot change
                    // published timing. Check both kinds of membership,
                    // including clocks removed by this change.
                    let messages_intact = prior.rows.last_message.is_some();
                    // Even an ordinary event can move a session's endpoints
                    // when it has no own messages.
                    cx.timing_unchanged = states.counts.has_messages()
                        && !timing_changed
                        && (prior.appended || (messages_intact && timing.clocks_before(from)));
                    if !prior.appended && !messages_intact {
                        timing.messages.before(from);
                    }
                    timing.resume(&after, clocks);
                    *cx.timing.get_mut() = Some(timing);
                }
                let candidates = open
                    .into_iter()
                    .chain(placed)
                    .chain(inactive)
                    .chain([ResumeState {
                        after: last,
                        rows,
                        state,
                    }])
                    .filter(|state| whole_from.is_none_or(|from| state.after >= *from))
                    .collect();
                end = Some((end_states, candidates, prior.rows));
            }
        }
        states.each(&mut End {
            cx: &cx,
            out: &mut output,
        })?;
        if message_from.is_none() {
            output.compactions = output.counts.take().map(|c| c.compactions);
            output.values = None;
            output.title = None;
            output.work = None;
        }
        let (end, messages, processes_intact) = if let Some((cache, candidates, rows)) = end {
            let PriorRows {
                last_message: prior,
                mut prefix,
                processes,
            } = rows;
            // Changes to a message, including withdrawal or a duplicate
            // mark, reach its old key. Only a strictly later change can
            // leave the entire published prefix alone. The bound belongs
            // to a publication, never a partial checkpoint.
            let last_message = self
                .conn
                .prepare_cached(
                    "SELECT session_order FROM message WHERE session_pk=?1
                     ORDER BY session_order DESC LIMIT 1",
                )?
                .query_row([session_pk], |row| row.get::<_, Vec<u8>>(0))
                .optional()?;
            let process_bound = output.live.process_bound(match &processes {
                PriorProcesses::Through(bound) => bound,
                _ => &after,
            });
            let processes_intact = !matches!(processes, PriorProcesses::Unknown);
            if matches!(processes, PriorProcesses::Replayed) {
                output.live.skip_published_processes(from);
            }
            let messages = match (prior, last_message.as_ref()) {
                _ if message_from.is_none() => MessageChange::Unchanged,
                (Some(old), Some(new))
                    if &old < new
                        && message_from.is_some_and(|key| old.as_slice() < key.order()) =>
                {
                    MessageChange::Appended {
                        after: old,
                        triage: triage.extend_published(self.conn, session_pk)?,
                    }
                }
                _ => MessageChange::Replay,
            };
            let replay = matches!(messages, MessageChange::Replay);
            if !from.is_start()
                && (replay || matches!(messages, MessageChange::Appended { triage: None, .. }))
            {
                prefix = recent(self.conn, session_pk, from.order(), prefix)?;
                if let Some(p) = &prefix {
                    if let Some(commands) = &p.commands {
                        output.triage = commands.finish(self.conn, session_pk, &p.through)?;
                    }
                    if replay && let Some(tokens) = &p.tokens {
                        output.tokens = Some(tokens.finish(self.conn, session_pk, &p.through)?);
                    }
                }
            }
            let mut timing = cx.timing.take().unwrap_or_default();
            timing.set_span(output.span.clone().or_else(|| output.previous_span.take()));
            let id = polylogue_model::LockExt::locked(cache).put(
                session_pk,
                candidates,
                timing,
                last_message,
                prefix,
                process_bound,
            );
            (Some(id), messages, processes_intact)
        } else {
            (
                None,
                if message_from.is_none() {
                    MessageChange::Unchanged
                } else {
                    MessageChange::Replay
                },
                false,
            )
        };
        let transcript = reader
            .transcript
            .map(|lines| lines.finish(self.conn))
            .transpose()?
            .flatten();
        Ok(Ok(OrderedSummaryRun {
            messages,
            processes_intact,
            transcript,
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

/// A session's messages and events merged in key order. Read a
/// message's blocks, calls and parses only when it is reached.
pub(super) struct Rows {
    session_pk: i64,
    timing_only: bool,
    messages: Suffix<(MessageRow, Option<lines::Header>)>,
    events: Suffix<EventRow>,
    transcript: Option<lines::First>,
}

impl Rows {
    pub(super) fn after(session_pk: i64, after: &Key) -> Self {
        Self {
            session_pk,
            timing_only: false,
            transcript: None,
            messages: Suffix::new(session_pk, after, false),
            events: Suffix::new(session_pk, after, false),
        }
    }

    /// Replaying intervals has no input attribution to publish. Select the
    /// active messages before reading their blocks and calls.
    pub(super) fn for_timing(session_pk: i64) -> Self {
        Self::for_timing_after(session_pk, &Key::start())
    }

    pub(super) fn for_timing_after(session_pk: i64, after: &Key) -> Self {
        Self {
            timing_only: true,
            ..Self::after(session_pk, after)
        }
    }

    fn fill_messages(&mut self, conn: &Connection) -> Result<()> {
        if !self.messages.needs_page() {
            return Ok(());
        }
        let laying_out = self.transcript.is_some();
        let columns = if laying_out {
            format!(", {}", lines::Header::COLUMNS)
        } else {
            String::new()
        };
        let own = crate::session_sql::own_messages("m", None);
        let (input, join, filter, own) = if self.timing_only {
            ("NULL", "", format!(" AND {own}"), "1")
        } else {
            // One statement is enough for the usual input span. Test for a
            // second via the covering index in both initial and resumed folds.
            (
                "CASE WHEN m.at IS NOT NULL AND NOT EXISTS (
                     SELECT 1 FROM message_parse p WHERE p.message_pk = m.pk
                     LIMIT 1 OFFSET 1
                 ) THEN s.input_pk END",
                "JOIN message_parse s ON s.pk=m.statement_pk",
                String::new(),
                own.as_str(),
            )
        };
        self.messages.fill(
            conn,
            &format!(
                "SELECT m.pk, m.id, m.session_order, m.written_by, m.prompt_kind, m.model,
                            m.at, m.words, m.stop_reason, m.duplicate_of IS NOT NULL,
                            {own}, m.at_until, m.at_precision, m.output_tokens,
                            {input}, m.role{columns}
                     FROM message m INDEXED BY message_session {join}
                     WHERE m.session_pk = ?1{filter}"
            ),
            "m",
            |r| {
                let id: String = r.get(1)?;
                let order: Vec<u8> = r.get(2)?;
                let key = Key::message(&order, &id);
                let duplicate: bool = r.get(9)?;
                const INPUT_PK: usize = 14;
                const ROLE: usize = INPUT_PK + 1;
                let header = (laying_out && !duplicate)
                    .then(|| lines::Header::read(r, ROLE + 1))
                    .transpose()?;
                Ok((
                    MessageRow {
                        key,
                        pk: r.get(0)?,
                        id,
                        order,
                        role: r.get(ROLE)?,
                        written_by: r.get(3)?,
                        prompt_kind: r.get(4)?,
                        model: r.get(5)?,
                        at: r.get(6)?,
                        output_tokens: r.get(13)?,
                        words: r.get(7)?,
                        stop_reason: r.get(8)?,
                        duplicate,
                        own: r.get(10)?,
                        at_until: r.get(11)?,
                        at_precision: r.get(12)?,
                        blocks: Vec::new(),
                        calls: Vec::new(),
                        sole_input: r.get(INPUT_PK)?,
                    },
                    header,
                ))
            },
            |(m, _)| &m.key,
        )
    }

    // A full page might end exactly at the last message. Looking ahead
    // fills the same buffer that the next step consumes.
    fn last_message(&mut self, conn: &Connection) -> Result<bool> {
        self.fill_messages(conn)?;
        Ok(self.messages.rows.len() == 0)
    }

    fn next(&mut self, conn: &Connection) -> Result<Option<SessionRow>> {
        self.fill_messages(conn)?;
        self.events.fill_events(conn)?;
        let message_first = match (
            self.messages.rows.as_slice().first(),
            self.events.rows.as_slice().first(),
        ) {
            (None, None) => return Ok(None),
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some((m, _)), Some(e)) => m.key < e.key,
        };
        if !message_first {
            let event = self.events.rows.next().expect("event precedes message");
            if let Some(lines) = &mut self.transcript {
                lines.event(conn, &event)?;
            }
            return Ok(Some(SessionRow::Event(event)));
        }
        Ok(self.next_message(conn)?.map(SessionRow::Message))
    }

    /// The next message, whatever events come before it.
    pub(super) fn next_message(&mut self, conn: &Connection) -> Result<Option<Box<MessageRow>>> {
        self.fill_messages(conn)?;
        let Some((mut message, header)) = self.messages.rows.next() else {
            return Ok(None);
        };
        if let Some(header) = header {
            self.transcript
                .as_mut()
                .expect("requested transcript")
                .message(conn, &mut message, header)?;
        } else {
            message.blocks = conn
                .prepare_cached(
                    "SELECT pk, kind FROM block WHERE message_pk = ?1 ORDER BY position",
                )?
                .query_map([message.pk], |r| {
                    Ok(BlockRow {
                        pk: r.get(0)?,
                        kind: r.get(1)?,
                    })
                })?
                .collect::<rusqlite::Result<_>>()?;
        }
        if message.blocks.iter().any(|block| block.kind == "tool_call") {
            message.calls = conn
                .prepare_cached(&CALLS)?
                .query_map(
                    params![message.pk, message.at, self.session_pk, message.order],
                    CallRow::read,
                )?
                .collect::<rusqlite::Result<_>>()?;
        }
        Ok(Some(Box::new(message)))
    }
}

// One call per block and one message per result ID. Both the ordered
// fold and timing replay bind the same query for every calling message.
static CALLS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "SELECT t.call_block_pk, t.tool, t.action, t.command, t.command_norm,
                t.run_by_script, coalesce(t.at, ?2), t.outcome,
                rm.session_order, rm.id,
                CASE WHEN {} THEN
                  CASE WHEN t.background THEN t.result_at
                       ELSE coalesce(t.result_at, CASE WHEN rm.at_precision IS NULL
                            OR rm.at_precision IN ('instant','second') THEN rm.at END)
                  END
                END,
                (t.result_message_id IS NOT NULL OR (t.background AND t.result_at IS NOT NULL))
                  AND t.outcome_reason IS NOT 'running_in_background', t.directory, t.path, {}, rm.on_active_path IS 0,
                b.position,t.call_id,t.result_at,t.background,t.poll,t.result_message_id IS NULL
         FROM block b CROSS JOIN tool_call t ON t.call_block_pk = b.pk
         LEFT JOIN message rm ON rm.id = t.result_message_id
         WHERE b.message_pk = ?1 AND t.session_pk = ?3
         ORDER BY b.position",
        crate::session_sql::own_messages("rm", None),
        crate::session_sql::counts_joined_action("t", "?4", "rm"),
    )
});

impl CallRow {
    fn read(r: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        let order: Option<Vec<u8>> = r.get(8)?;
        Ok(CallRow {
            block_pk: r.get(0)?,
            position: r.get(16)?,
            call_id: r.get(17)?,
            result_at: r.get(18)?,
            background: r.get(19)?,
            poll: r.get(20)?,
            tool: r.get(1)?,
            action: r.get(2)?,
            directory: r.get(12)?,
            path: r.get(13)?,
            command: r.get::<_, Option<String>>(3)?.map(Into::into),
            command_norm: r.get(4)?,
            run_by_script: r.get(5)?,
            at: r.get(6)?,
            outcome: r.get(7)?,
            paired: r.get(11)?,
            missing_result_message: r.get(21)?,
            counted: r.get(14)?,
            result: match order {
                Some(order) => Some(ResultRow {
                    inactive: r.get(15)?,
                    order,
                    id: r.get(9)?,
                    own_at: r.get(10)?,
                }),
                None => None,
            },
        })
    }
}
