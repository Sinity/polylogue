//! The entries a composed reading shows, read from transcript lines
//! in windows next to a page. Where an entry sits among the shown entries
//! comes from the counts stored per entry class, so a page in the
//! middle of a long session reads its own entries and the unit it starts
//! in, not the entries before it.
use super::compose::{ComposedSession, Runs, SessionIndex};
use crate::Error;
use polylogue_model::read::{BranchState, IndexEntry, ItemCounts, ShowProfile};
use polylogue_store::Reader;

/// One shown entry: its part, its place in the part's session, and itself.
#[derive(Debug, Clone)]
pub(crate) struct PageEntry {
    pub part: usize,
    pub seq: usize,
    pub entry: IndexEntry,
    pub previous: Option<(usize, usize)>,
}
impl PageEntry {
    pub(super) fn place(&self) -> (usize, usize) {
        (self.part, self.seq)
    }
}

/// A run of one part's entries in the reading.
struct Span {
    part: usize,
    start: usize,
    end: usize,
    /// Shown entries before the span.
    before: u64,
}

pub(crate) struct ShownEntries<'r, 'c> {
    reader: &'r Reader<'r>,
    composed: &'c ComposedSession,
    profile: ShowProfile,
    spans: Vec<Span>,
    total: u64,
    physical: Vec<usize>,
}

/// Rows read per window at first; later windows of one page read more.
const FIRST_WINDOW: usize = 16;

impl<'r, 'c> ShownEntries<'r, 'c> {
    pub(super) fn new(
        reader: &'r Reader<'r>,
        composed: &'c ComposedSession,
        runs: &Runs,
        profile: ShowProfile,
    ) -> Result<Self, Error> {
        let mut out = Self {
            reader,
            composed,
            profile,
            spans: Vec::new(),
            total: 0,
            physical: Vec::new(),
        };
        for &(part, start, end) in &runs.spans {
            if start >= end {
                continue;
            }
            if matches!(
                composed.parts[part].inherited_branch,
                Some(BranchState::Abandoned { .. })
            ) && !profile.branches
            {
                continue;
            }
            let shown = composed
                .counts_at(reader, part, end)?
                .since(&composed.counts_at(reader, part, start)?)
                .shown(&out.part_profile(part));
            out.spans.push(Span {
                part,
                start,
                end,
                before: out.total,
            });
            out.total += shown;
        }
        // A summary precedes the messages it kept, even though it was
        // recorded after them. Only cursor lookup uses transcript order.
        if !out.spans.is_sorted_by_key(|s| (s.part, s.start)) {
            out.physical = (0..out.spans.len()).collect();
            out.physical
                .sort_unstable_by_key(|&i| (out.spans[i].part, out.spans[i].start));
        }
        Ok(out)
    }

    /// How many entries the reading shows.
    pub(super) fn len(&self) -> u64 {
        self.total
    }

    fn part_profile(&self, part: usize) -> ShowProfile {
        let mut profile = self.profile;
        profile.branches |= self.composed.parts[part].inherited_branch.is_some();
        profile
    }

    fn entry(&self, part: usize, seq: usize, mut entry: IndexEntry) -> PageEntry {
        if let Some(branch) = &self.composed.parts[part].inherited_branch {
            entry.active_path = match branch {
                BranchState::Active => Some(true),
                BranchState::Abandoned { .. } => Some(false),
                BranchState::Unknown { .. } => None,
            };
        }
        PageEntry {
            part,
            seq,
            entry,
            previous: None,
        }
    }

    /// The shown entries before a place.
    pub(super) fn position(&self, (part, seq): (usize, usize)) -> Result<u64, Error> {
        let Some(at) = self.span_at(part, seq) else {
            return Ok(self.total);
        };
        let span = &self.spans[at];
        if (part, seq) <= (span.part, span.start) {
            return Ok(span.before);
        }
        let shown = self
            .composed
            .counts_at(self.reader, part, seq)?
            .since(&self.composed.counts_at(self.reader, part, span.start)?)
            .shown(&self.part_profile(part));
        Ok(span.before + shown)
    }

    /// The first span that holds a place or comes after it.
    fn span_at(&self, part: usize, seq: usize) -> Option<usize> {
        if !self.physical.is_empty() {
            let at = self
                .physical
                .partition_point(|&i| (self.spans[i].part, self.spans[i].end) <= (part, seq));
            return self.physical.get(at).copied();
        }
        let at = self
            .spans
            .partition_point(|span| (span.part, span.end) <= (part, seq));
        (at < self.spans.len()).then_some(at)
    }

    /// A cursor just past a span follows presentation order. The next
    /// physical line may already have appeared before a kept message.
    pub(super) fn past(&self, place: (usize, usize)) -> (usize, usize) {
        let (part, seq) = place;
        if let Some(i) = self.span_at(part, seq)
            && self.spans[i].part == part
            && self.spans[i].end == seq + 1
        {
            return self
                .spans
                .get(i + 1)
                .map_or((usize::MAX, usize::MAX), |s| (s.part, s.start));
        }
        (part, seq + 1)
    }

    /// Shown entries from a place on, in order, while `more` accepts them.
    pub(super) fn walk(
        &self,
        from: (usize, usize),
        mut more: impl FnMut(&PageEntry) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        let Some(first) = self.span_at(from.0, from.1) else {
            return Ok(());
        };
        let mut window = FIRST_WINDOW;
        let mut previous = None;
        for (n, span) in self.spans[first..].iter().enumerate() {
            let index = &self.composed.indexes[span.part];
            let profile = self.part_profile(span.part);
            let mut seq = if n == 0 && span.part == from.0 {
                from.1.max(span.start)
            } else {
                span.start
            };
            while seq < span.end {
                let rows = self.reader.item_window(
                    index.pk,
                    seq as u64..span.end as u64,
                    true,
                    window,
                    |class| profile.shows(class),
                )?;
                window = (window * 2).min(256);
                let Some(last) = rows.last() else { break };
                seq = last.seq as usize + 1;
                for stored in rows {
                    let mut entry = self.entry(span.part, stored.seq as usize, stored.entry);
                    entry.previous = previous.replace(entry.place());
                    if !more(&entry)? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    /// Shown entries before a place, nearest first, while `more` accepts them.
    pub(super) fn walk_back(
        &self,
        before: (usize, usize),
        mut more: impl FnMut(&PageEntry) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        let at = self.span_at(before.0, before.1);
        let last = at.map_or(self.spans.len(), |i| i + 1);
        let mut window = FIRST_WINDOW;
        for (i, span) in self.spans[..last].iter().enumerate().rev() {
            let index = &self.composed.indexes[span.part];
            let profile = self.part_profile(span.part);
            let mut end = if at == Some(i) {
                if span.part != before.0 {
                    continue;
                }
                before.1.min(span.end)
            } else {
                span.end
            };
            while end > span.start {
                let rows = self.reader.item_window(
                    index.pk,
                    span.start as u64..end as u64,
                    false,
                    window,
                    |class| profile.shows(class),
                )?;
                window = (window * 2).min(256);
                let Some(last) = rows.last() else { break };
                end = last.seq as usize;
                let mut rows = rows.into_iter().peekable();
                while let Some(stored) = rows.next() {
                    let mut entry = self.entry(span.part, stored.seq as usize, stored.entry);
                    entry.previous = rows.peek().map(|row| (span.part, row.seq as usize));
                    if !more(&entry)? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn cost(&self, entry: &IndexEntry) -> u64 {
        self.profile.cost(entry).unwrap_or(0)
    }

    /// The first shown entry at or after a place.
    pub(super) fn first_at(&self, from: (usize, usize)) -> Result<Option<PageEntry>, Error> {
        let mut found = None;
        self.walk(from, |entry| {
            found = Some(entry.clone());
            Ok(false)
        })?;
        Ok(found)
    }

    /// The last shown entry before a place.
    pub(super) fn last_before(&self, before: (usize, usize)) -> Result<Option<PageEntry>, Error> {
        let mut found = None;
        self.walk_back(before, |entry| {
            found = Some(entry.clone());
            Ok(false)
        })?;
        Ok(found)
    }

    /// Where the reading starts.
    pub(super) fn start(&self) -> (usize, usize) {
        self.spans
            .first()
            .map_or((0, 0), |span| (span.part, span.start))
    }
}

/// The counts of a part's session before `seq`.
pub(super) fn counts_before(
    reader: &Reader<'_>,
    index: &SessionIndex,
    seq: usize,
) -> Result<ItemCounts, Error> {
    Ok(if seq == 0 {
        ItemCounts::default()
    } else if seq as u64 >= index.entries {
        index.counts.clone()
    } else {
        reader.item_counts_before(index.pk, seq as u64)?
    })
}
