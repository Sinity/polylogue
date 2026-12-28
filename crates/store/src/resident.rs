//! The daemon's resident set (docs/operations.md, The daemon's cache): the
//! decoded transcript lines of the sessions most likely to be read next, and
//! the decoded content groups of their latest messages, held in memory for
//! one physical index under one byte budget.
//!
//! A session's lines are served only when the line state this read sees
//! (the counters cursors bind and the line count) equals the state they
//! were read at, so a late or missed refresh costs a read from SQLite and
//! never a different answer. Groups never change, so they need no check.
//!
//! The preparer fills the set in one order, between requests: sessions with
//! live events, then sessions active in the last seven days by activity,
//! then sessions named in recent query runs. The seven-day sessions take at
//! most three quarters of the lines' share before the named ones get theirs.
//! Lines are read in short stretches that yield to foreground requests, and
//! a load cut short continues on the next turn.
use crate::content::ResidentGroups;
use crate::items::{LineVersion, StoredEntry, line_version, read_entries};
use crate::read::limit::ReadLimit;
use crate::row::Rows as _;
use crate::{ConnectionClass, ReadPool, Reader, Result};
use polylogue_model::read::{EntryClass, EntryKey, EntryKind, IndexEntry};
use rusqlite::Connection;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock, Weak};

/// Lines read in one stretch of a load: a stretch is the unit a foreground
/// request waits for.
const LINES_PER_STRETCH: i64 = 2048;
/// Lines per shared chunk of a held session.
const LINES_PER_CHUNK: usize = 2048;
/// A line's size before any is read; then the mean of those read. A session
/// that cannot fit is passed over without reading it.
const ESTIMATED_LINE_BYTES: u64 = 192;
/// The latest messages of each prepared session whose groups are prepared,
/// and at most this many blocks of them.
const TAIL_MESSAGES: i64 = 64;
const TAIL_BLOCKS: i64 = 256;

/// A session's lines in place order: full chunks of [`LINES_PER_CHUNK`]
/// shared between a held session and the load that extends it, then the
/// open stretch. Extending held lines copies at most the open stretch and
/// one chunk, never the whole session.
#[derive(Default)]
struct Lines {
    chunks: Vec<(Arc<[StoredEntry]>, u64)>,
    open: Vec<StoredEntry>,
    chunk_bytes: u64,
    open_bytes: u64,
    /// The first place whose line's `seq` is not that place.
    misplaced: Option<usize>,
}

impl Lines {
    /// Every line, one per place.
    fn in_place(&self) -> bool {
        self.misplaced.is_none()
    }

    fn len(&self) -> usize {
        self.chunks.len() * LINES_PER_CHUNK + self.open.len()
    }

    fn bytes(&self) -> u64 {
        self.chunk_bytes + self.open_bytes
    }

    fn last(&self) -> Option<&StoredEntry> {
        self.open
            .last()
            .or_else(|| self.chunks.last().and_then(|(chunk, _)| chunk.last()))
    }

    fn get(&self, place: usize) -> &StoredEntry {
        let sealed = self.chunks.len() * LINES_PER_CHUNK;
        if place < sealed {
            &self.chunks[place / LINES_PER_CHUNK].0[place % LINES_PER_CHUNK]
        } else {
            &self.open[place - sealed]
        }
    }

    fn push(&mut self, line: StoredEntry) {
        if self.misplaced.is_none() && line.seq != self.len() as u64 {
            self.misplaced = Some(self.len());
        }
        self.open_bytes += line_bytes(&line);
        self.open.push(line);
        if self.open.len() == LINES_PER_CHUNK {
            let chunk: Arc<[StoredEntry]> = std::mem::take(&mut self.open).into();
            self.chunk_bytes += self.open_bytes;
            self.chunks
                .push((chunk, std::mem::take(&mut self.open_bytes)));
        }
    }

    /// Keeps the first `len` lines; a chunk cut short becomes the open
    /// stretch.
    fn truncate(&mut self, len: usize) {
        if len >= self.len() {
            return;
        }
        let sealed = self.chunks.len() * LINES_PER_CHUNK;
        if len >= sealed {
            self.open.truncate(len - sealed);
        } else {
            self.chunks.truncate(len / LINES_PER_CHUNK + 1);
            let (chunk, _) = self.chunks.pop().expect("a chunk holds the cut");
            self.open = chunk[..len % LINES_PER_CHUNK].to_vec();
        }
        self.open_bytes = self.open.iter().map(line_bytes).sum();
        self.chunk_bytes = self.chunks.iter().map(|(_, bytes)| bytes).sum();
        self.misplaced = self.misplaced.filter(|&place| place < len);
    }

    /// A copy to extend that shares the chunks.
    fn share(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
            open: self.open.clone(),
            chunk_bytes: self.chunk_bytes,
            open_bytes: self.open_bytes,
            misplaced: self.misplaced,
        }
    }

    fn shrink_to_fit(&mut self) {
        self.open.shrink_to_fit();
    }
}

/// One session's lines at one line state.
pub(crate) struct ResidentSession {
    version: LineVersion,
    lines: Lines,
}

impl ResidentSession {
    /// The lines in `range`, forward from its start or backward from its
    /// end, at most `limit` of those whose class `wanted` accepts: what
    /// [`read_entries`] reads from the table at the same state.
    pub(crate) fn window(
        &self,
        range: std::ops::Range<u64>,
        forward: bool,
        limit: usize,
        wanted: impl Fn(EntryClass) -> bool,
    ) -> Vec<StoredEntry> {
        // Held lines are every line, one per place.
        let held = self.lines.len() as u64;
        let start = range.start.min(held) as usize;
        let end = (range.end.min(held) as usize).max(start);
        let lines = (start..end).map(|place| self.lines.get(place));
        let kept = |line: &&StoredEntry| wanted(line.class);
        if forward {
            lines.filter(kept).take(limit).cloned().collect()
        } else {
            lines.rev().filter(kept).take(limit).cloned().collect()
        }
    }
}

/// A session's lines being read across turns.
struct Loading {
    session: i64,
    version: LineVersion,
    lines: Lines,
}

/// The resident set of one physical index.
#[derive(Default)]
pub(crate) struct ResidentSet {
    pub(crate) groups: Arc<ResidentGroups>,
    sessions: RwLock<HashMap<i64, Arc<ResidentSession>>>,
    loading: Mutex<Option<Loading>>,
    budget: AtomicU64,
    /// Lines read and their bytes, for the size of a session not yet read.
    lines_read: AtomicU64,
    line_bytes_read: AtomicU64,
    session_hits: AtomicU64,
    session_misses: AtomicU64,
}

impl ResidentSet {
    /// How many sessions are held and the bytes of their lines, with the
    /// lines being read. The sessions are read under one hold of their
    /// lock, released before the next lock is taken: a thread that asked
    /// for the read lock again while holding it would wait behind a fill
    /// waiting to write, which waits for that first hold, and neither ends.
    fn sessions_held(&self) -> (u64, u64) {
        let (sessions, bytes) = {
            let sessions = self.sessions.read().unwrap_or_else(|e| e.into_inner());
            (
                sessions.len() as u64,
                sessions
                    .values()
                    .map(|held| held.lines.bytes())
                    .sum::<u64>(),
            )
        };
        let loading = self
            .loading
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |loading| loading.lines.bytes());
        (sessions, bytes + loading)
    }

    fn summary(&self) -> ResidentSummary {
        let (groups, group_bytes) = self.groups.size();
        let (group_hits, group_misses) = self.groups.counts();
        let (sessions, session_bytes) = self.sessions_held();
        ResidentSummary {
            budget_bytes: self.budget.load(Relaxed),
            sessions,
            session_bytes,
            session_hits: self.session_hits.load(Relaxed),
            session_misses: self.session_misses.load(Relaxed),
            groups,
            group_bytes,
            group_hits,
            group_misses,
        }
    }
}

/// What the resident set holds and how often reads found it
/// (docs/operations.md, The daemon's cache).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct ResidentSummary {
    /// The bytes it may hold now.
    pub budget_bytes: u64,
    pub sessions: u64,
    /// The sessions' lines, with a load in progress.
    pub session_bytes: u64,
    /// Reads of a session's lines answered from memory, and those read from
    /// the index, each counted once per read transaction and session.
    pub session_hits: u64,
    pub session_misses: u64,
    pub groups: u64,
    pub group_bytes: u64,
    /// Content groups found decoded in memory, and those decoded again.
    pub group_hits: u64,
    pub group_misses: u64,
}

/// The resident set of the index the last preparation used; it ends with
/// that index.
#[derive(Clone, Default)]
pub struct ResidentView(Weak<ResidentSet>);

impl ResidentView {
    pub fn summary(&self) -> Option<ResidentSummary> {
        self.0.upgrade().map(|set| set.summary())
    }
}

/// The sessions to hold, in the order they are filled, by session key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidentOrder {
    /// The index the session keys belong to.
    index: String,
    /// The queries.db commit `named` was read at.
    queries: i64,
    /// Sessions with live events, latest first.
    pub live: Vec<i64>,
    /// Sessions active in the window, latest first.
    pub recent: Vec<i64>,
    /// Sessions named in recent query runs, most recently named first.
    pub named: Vec<i64>,
}

impl ResidentOrder {
    fn ranks(&self) -> HashMap<i64, usize> {
        let mut ranks = HashMap::new();
        for (rank, session) in self
            .live
            .iter()
            .chain(&self.recent)
            .chain(&self.named)
            .enumerate()
        {
            ranks.entry(*session).or_insert(rank);
        }
        ranks
    }
}

/// How a preparation turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prepared {
    /// The set holds what the order and budget select.
    Complete,
    /// A foreground request or the turn's limit stopped it; the next turn
    /// continues.
    Stopped,
}

impl Reader<'_> {
    /// A fixed population names its actual members. For a question only
    /// explicit addresses count, never text in the request or its results.
    fn recently_named_sessions(&self, since: i64) -> Result<Vec<i64>> {
        use polylogue_model::Reference;

        let conn = self.conn()?;
        let mut latest = HashMap::<i64, i64>::new();
        self.visit_recent_names(since, |at, reference| {
            let session = if let Reference::MessageRange { first, last } = reference {
                let Some(session) = self.message_session(first)? else {
                    return Ok(());
                };
                if self.message_session(last)?.as_ref() != Some(&session) {
                    return Ok(());
                }
                session
            } else if let Some(message) = reference.message() {
                let Some(session) = self.message_session(message)? else {
                    return Ok(());
                };
                session
            } else if let Some(session) = reference.session() {
                session.clone()
            } else {
                return Ok(());
            };
            if let Some(pk) = conn.value(
                "SELECT pk FROM session WHERE id=?1 AND has_transcript=1",
                [session.to_string()],
            )? {
                latest
                    .entry(pk)
                    .and_modify(|t| *t = (*t).max(at))
                    .or_insert(at);
            }
            Ok(())
        })?;
        let mut named = latest.into_iter().collect::<Vec<_>>();
        named.sort_unstable_by_key(|&(pk, at)| std::cmp::Reverse((at, pk)));
        self.check()?;
        Ok(named.into_iter().map(|(pk, _)| pk).collect())
    }

    /// A session's resident lines when they are at the line state this read
    /// sees.
    pub(crate) fn resident_session(&self, session_pk: i64) -> Result<Option<Arc<ResidentSession>>> {
        if let Some(found) = self.resident_seen.borrow().get(&session_pk) {
            return Ok(found.clone());
        }
        let set = &self.index_files()?.resident;
        let held = set
            .sessions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&session_pk)
            .cloned();
        let found = match held {
            Some(held) if line_version(self.conn()?, session_pk)? == Some(held.version) => {
                Some(held)
            }
            _ => None,
        };
        match found {
            Some(_) => set.session_hits.fetch_add(1, Relaxed),
            None => set.session_misses.fetch_add(1, Relaxed),
        };
        self.resident_seen
            .borrow_mut()
            .insert(session_pk, found.clone());
        Ok(found)
    }
}

impl ReadPool {
    /// The sessions the resident set would hold now, in fill order: those
    /// with live events at `now`, those active since `since`, and those named
    /// by query runs started since `since`. With no cutoff only live
    /// sessions are wanted. Do not visit query history during replay.
    ///
    /// Finding the named sessions reads every query run since `since`, so
    /// the names of the order `kept` stand for this one: always while
    /// `keep_names`, and otherwise while no query has run since.
    pub fn resident_order(
        &self,
        now: i64,
        since: Option<i64>,
        kept: Option<&ResidentOrder>,
        keep_names: bool,
        limit: &ReadLimit,
    ) -> Result<ResidentOrder> {
        use polylogue_model::live::{LIVE_WINDOW_MS, STALE_FOR_MS};
        let reader = self.checkout(ConnectionClass::Background, limit)?;
        let conn = reader.conn()?;
        let position = reader.read_position()?;
        let (index, queries) = (position.index_instance, position.queries);
        let live = conn.values(
            "SELECT pk FROM session INDEXED BY session_live
             WHERE live_last_at >= ?1 AND has_transcript = 1
             ORDER BY live_last_at DESC, id DESC",
            [now.saturating_sub(STALE_FOR_MS + LIVE_WINDOW_MS)],
        )?;
        let Some(since) = since else {
            return Ok(ResidentOrder {
                index,
                live,
                ..Default::default()
            });
        };
        let recent = conn.values(
            "SELECT pk FROM session INDEXED BY session_last_active
             WHERE last_active_at >= ?1 AND has_transcript = 1
             ORDER BY last_active_at DESC, id DESC",
            [since],
        )?;
        let kept =
            kept.filter(|kept| kept.index == index && (keep_names || kept.queries == queries));
        let (named, queries) = match kept {
            Some(kept) => (kept.named.clone(), kept.queries),
            None => (reader.recently_named_sessions(since)?, queries),
        };
        Ok(ResidentOrder {
            index,
            queries,
            live,
            recent,
            named,
        })
    }

    /// Brings the current index's resident set to what `order` selects
    /// within `budget` bytes: a quarter for content groups, the rest for
    /// lines. Memory over a lowered budget is given back before anything is
    /// read. Stops between two stretches when `idle` turns false or the
    /// limit ends.
    pub fn prepare_resident(
        &self,
        order: &ResidentOrder,
        budget: u64,
        limit: &ReadLimit,
        idle: impl Fn() -> bool,
    ) -> Result<(Prepared, ResidentView)> {
        let reader = self.checkout(ConnectionClass::Background, limit)?;
        let set = Arc::clone(&reader.index_files()?.resident);
        let view = ResidentView(Arc::downgrade(&set));
        let prepared = Filling::new(&reader, &set, order, budget).run(order, &idle)?;
        Ok((prepared, view))
    }
}

/// One preparation turn over one read transaction.
struct Filling<'r> {
    reader: &'r Reader<'r>,
    set: &'r ResidentSet,
    ranks: HashMap<i64, usize>,
    /// The lines' share of the budget.
    room: u64,
    /// Sessions this turn decided to hold, and their bytes.
    kept: HashSet<i64>,
    kept_bytes: u64,
    seen: HashSet<i64>,
}

impl<'r> Filling<'r> {
    fn new(
        reader: &'r Reader<'r>,
        set: &'r ResidentSet,
        order: &ResidentOrder,
        budget: u64,
    ) -> Self {
        set.budget.store(budget, Relaxed);
        let groups = budget / 4;
        set.groups.set_capacity(groups);
        let filling = Self {
            reader,
            set,
            ranks: order.ranks(),
            room: budget - groups,
            kept: HashSet::new(),
            kept_bytes: 0,
            seen: HashSet::new(),
        };
        let mut loading = set.loading.lock().unwrap_or_else(|e| e.into_inner());
        let partial = loading.as_ref().map_or(0, |loading| loading.lines.bytes());
        if !filling.make_room(partial) {
            *loading = None;
            filling.make_room(0);
        }
        drop(loading);
        filling
    }

    fn run(mut self, order: &ResidentOrder, idle: &impl Fn() -> bool) -> Result<Prepared> {
        let mut deferred = Vec::new();
        let recent_room = self.room / 4 * 3;
        for &session in &order.live {
            if self.visit(session, idle)? == Prepared::Stopped {
                return Ok(Prepared::Stopped);
            }
        }
        for (at, &session) in order.recent.iter().enumerate() {
            if self.kept_bytes >= recent_room {
                deferred = order.recent[at..].to_vec();
                break;
            }
            if self.visit(session, idle)? == Prepared::Stopped {
                return Ok(Prepared::Stopped);
            }
        }
        for &session in order.named.iter().chain(&deferred) {
            if self.visit(session, idle)? == Prepared::Stopped {
                return Ok(Prepared::Stopped);
            }
        }
        let kept = &self.kept;
        self.set
            .sessions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|session, _| kept.contains(session));
        let mut loading = self.set.loading.lock().unwrap_or_else(|e| e.into_inner());
        if loading.as_ref().is_some_and(|l| !kept.contains(&l.session)) {
            *loading = None;
        }
        Ok(Prepared::Complete)
    }

    /// Keeps a session's lines current, reading what changed, when they fit.
    fn visit(&mut self, session: i64, idle: &impl Fn() -> bool) -> Result<Prepared> {
        if !self.seen.insert(session) {
            return Ok(Prepared::Complete);
        }
        self.reader.check()?;
        let conn = self.reader.conn()?;
        let Some(version) = line_version(conn, session)? else {
            return Ok(Prepared::Complete);
        };
        let held = self
            .set
            .sessions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&session)
            .cloned();
        if let Some(held) = &held
            && held.version == version
        {
            self.keep(session, held.lines.bytes());
            return Ok(Prepared::Complete);
        }
        if held.is_some() {
            // Not servable at this state; its lines may still seed the load.
            self.set
                .sessions
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&session);
        }
        let line = match self.set.lines_read.load(Relaxed) {
            0 => ESTIMATED_LINE_BYTES,
            lines => self.set.line_bytes_read.load(Relaxed) / lines,
        };
        let estimate = version.entries.saturating_mul(line);
        if version.entries == 0 || self.kept_bytes.saturating_add(estimate) > self.room {
            return Ok(Prepared::Complete);
        }
        if !idle() {
            return Ok(Prepared::Stopped);
        }
        // Lines of the same rewrite only grow at the end: the last unit can
        // change in place and units follow it. Earlier lines stay.
        let resumed = self
            .set
            .loading
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .filter(|loading| loading.session == session)
            .map(|loading| (loading.version, loading.lines));
        let mut lines = match resumed
            .or_else(|| held.as_ref().map(|held| (held.version, held.lines.share())))
        {
            Some((from, lines)) if from == version => lines,
            Some((from, mut lines))
                if from.versions.rewrite_version == version.versions.rewrite_version =>
            {
                let unit = (0..lines.len())
                    .rev()
                    .find(|&place| starts_unit(&lines.get(place).entry))
                    .unwrap_or(0);
                lines.truncate(unit);
                lines
            }
            _ => Lines::default(),
        };
        loop {
            let from = lines.last().map_or(0, |line| line.seq as i64 + 1);
            if from as u64 >= version.entries {
                break;
            }
            if !idle() || self.reader.check().is_err() {
                *self.set.loading.lock().unwrap_or_else(|e| e.into_inner()) = Some(Loading {
                    session,
                    version,
                    lines,
                });
                return Ok(Prepared::Stopped);
            }
            let read = match read_entries(
                conn,
                session,
                from..from + LINES_PER_STRETCH,
                true,
                usize::MAX,
                |_| true,
            ) {
                Ok(read) => read,
                // SQLite can interrupt a stretch too. Only complete
                // stretches have been appended to the private prefix.
                Err(crate::StoreError::ReadDeadlineExceeded) => {
                    *self.set.loading.lock().unwrap_or_else(|e| e.into_inner()) = Some(Loading {
                        session,
                        version,
                        lines,
                    });
                    return Ok(Prepared::Stopped);
                }
                Err(error) => return Err(error),
            };
            if read.is_empty() {
                break;
            }
            let before = lines.bytes();
            let count = read.len() as u64;
            read.into_iter().for_each(|line| lines.push(line));
            self.set.lines_read.fetch_add(count, Relaxed);
            self.set
                .line_bytes_read
                .fetch_add(lines.bytes() - before, Relaxed);
            if !self.make_room(lines.bytes()) {
                return Ok(Prepared::Complete);
            }
        }
        // Held lines are served for every place below the line count, so
        // they must be every line, one per place.
        let bytes = lines.bytes();
        let whole = lines.len() as u64 == version.entries && lines.in_place();
        if !whole || !self.make_room(bytes) {
            return Ok(Prepared::Complete);
        }
        lines.shrink_to_fit();
        let held = Arc::new(ResidentSession { version, lines });
        self.set
            .sessions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(session, held);
        self.keep(session, bytes);
        prepare_tail_groups(conn, &self.set.groups, session, idle)?;
        Ok(Prepared::Complete)
    }

    fn keep(&mut self, session: i64, bytes: u64) {
        self.kept.insert(session);
        self.kept_bytes += bytes;
    }

    /// Gives back sessions not kept this turn, the latest in the order
    /// first, until `loading` more bytes fit beside what is held; false
    /// when they cannot fit beside what this turn keeps.
    fn make_room(&self, loading: u64) -> bool {
        if self.kept_bytes.saturating_add(loading) > self.room {
            return false;
        }
        let mut sessions = self.set.sessions.write().unwrap_or_else(|e| e.into_inner());
        let mut held: u64 = sessions.values().map(|held| held.lines.bytes()).sum();
        if held.saturating_add(loading) <= self.room {
            return true;
        }
        let mut evictable: Vec<(usize, i64, u64)> = sessions
            .iter()
            .filter(|(session, _)| !self.kept.contains(session))
            .map(|(session, entry)| {
                let rank = self.ranks.get(session).copied().unwrap_or(usize::MAX);
                (rank, *session, entry.lines.bytes())
            })
            .collect();
        evictable.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        for (_, session, bytes) in evictable {
            if held.saturating_add(loading) <= self.room {
                break;
            }
            sessions.remove(&session);
            held -= bytes;
        }
        held.saturating_add(loading) <= self.room
    }
}

/// A message's first line or an event's line: where a unit starts.
fn starts_unit(entry: &IndexEntry) -> bool {
    matches!(entry.kind, EntryKind::Header | EntryKind::Event)
}

/// What one held line costs: the value and the text it owns.
fn line_bytes(line: &StoredEntry) -> u64 {
    let entry = &line.entry;
    let key = match &entry.key {
        EntryKey::Message { message, .. } => {
            message.origin().as_str().len() + message.native().as_str().len()
        }
        EntryKey::Event { event } => event.len(),
    };
    let owned = [&entry.target, &entry.call_id, &entry.event_kind]
        .into_iter()
        .flatten()
        .map(String::len)
        .sum::<usize>()
        + entry.cleared.iter().map(|id| id.len() + 24).sum::<usize>();
    (std::mem::size_of::<StoredEntry>() + key + owned) as u64
}

/// Decodes the groups of a session's latest messages into the group cache.
fn prepare_tail_groups(
    conn: &Connection,
    groups: &ResidentGroups,
    session: i64,
    idle: &impl Fn() -> bool,
) -> Result<()> {
    let mut statement = conn.prepare_cached(
        "WITH recent AS MATERIALIZED (
            SELECT pk FROM message WHERE session_pk=?1 ORDER BY session_order DESC,id DESC LIMIT ?2
         )
         SELECT b.content_group,t.group_id FROM recent m JOIN block b ON b.message_pk=m.pk
         LEFT JOIN text t ON t.id=b.text_id LIMIT ?3",
    )?;
    let mut rows = statement.query([session, TAIL_MESSAGES, TAIL_BLOCKS])?;
    while idle()
        && let Some(row) = rows.next()?
    {
        groups.prepare(conn, row.get(0)?)?;
        if let Some(group) = row.get(1)? {
            groups.prepare(conn, group)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
