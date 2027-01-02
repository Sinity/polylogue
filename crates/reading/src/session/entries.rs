//! The entries a composed reading shows, read from transcript lines
//! in windows next to a page. Where an entry sits among the shown entries
//! comes from the counts stored per entry class, so a page in the
//! middle of a long session reads its own entries and the unit it starts
//! in, not the entries before it.
use super::compose::{ComposedSession, Runs, SessionIndex};
use crate::Error;
use polylogue_model::read::{
    BranchState, EntryKey, IndexEntry, ItemCounts, PagePosition, ReadDirection, ShowProfile,
};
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
    shown: u64,
}

pub(crate) struct ShownEntries<'r, 'c> {
    pub(super) reader: &'r Reader<'r>,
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
                shown,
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
        if span.shown == 0 || (part, seq) <= (span.part, span.start) {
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

    /// Selected entries between consecutive shown places, including hidden
    /// entries and the current place. Follow presentation order even when a
    /// summary precedes its kept messages. Never bridge omitted ranges.
    pub(super) fn selected_through(
        &self,
        previous: Option<(usize, usize)>,
        current: (usize, usize),
    ) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let span = |(part, seq)| self.span_at(part, seq).expect("shown entry has a span");
        let first = previous.map_or(0, span);
        let last = span(current);
        (first..=last).map(move |i| {
            let selected = &self.spans[i];
            let start = if i == first
                && let Some((_, seq)) = previous
            {
                seq + 1
            } else {
                selected.start
            };
            let end = if i == last {
                current.1 + 1
            } else {
                selected.end
            };
            (selected.part, start, end)
        })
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

    pub(super) fn cursor(&self, entry: &PageEntry) -> PagePosition {
        let owner = &self.composed.parts[entry.part].session;
        let occurrence = self.composed.parts[..entry.part]
            .iter()
            .filter(|part| &part.session == owner && (part.start..part.end).contains(&entry.seq))
            .count() as u64;
        PagePosition::Entry {
            owner: owner.clone(),
            occurrence,
            key: entry.entry.key.clone(),
            inside: None,
        }
    }

    pub(super) fn locate(
        &self,
        owner: &polylogue_model::SessionId,
        occurrence: u64,
        key: &EntryKey,
    ) -> Result<(usize, usize), Error> {
        let mut remaining = occurrence;
        for (at, part) in self.composed.parts.iter().enumerate() {
            if &part.session == owner
                && let Some(seq) = self.reader.item_place(self.composed.indexes[at].pk, key)?
                && (part.start..part.end).contains(&(seq as usize))
            {
                if remaining == 0 {
                    return Ok((at, seq as usize));
                }
                remaining -= 1;
            }
        }
        Err(Error::stale_cursor(
            "the entry's placement changed since this page was issued",
        ))
    }

    /// The caller resolves a cursor to a physical place once. Traverse the
    /// spans in presentation order, including that place going forward and
    /// excluding it going back. Only the starting span can be clipped.
    pub(super) fn walk(
        &self,
        from: (usize, usize),
        direction: ReadDirection,
        mut more: impl FnMut(&PageEntry) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        let forward = direction != ReadDirection::Before;
        let at = self.span_at(from.0, from.1);
        let mut spans = if forward {
            at.unwrap_or(self.spans.len())..self.spans.len()
        } else {
            0..at.map_or(self.spans.len(), |i| i + 1)
        };
        let mut window = FIRST_WINDOW;
        let mut previous = None;
        while let Some(i) = if forward {
            spans.next()
        } else {
            spans.next_back()
        } {
            let span = &self.spans[i];
            // Keep empty spans in the cursor map, including reordered
            // context ranges, but never scan their hidden rows.
            if span.shown == 0 {
                continue;
            }
            let mut range = span.start as u64..span.end as u64;
            if at == Some(i) {
                if span.part == from.0 {
                    if forward {
                        range.start = range.start.max(from.1 as u64);
                    } else {
                        range.end = range.end.min(from.1 as u64);
                    }
                } else if !forward {
                    continue;
                }
            }
            let profile = self.part_profile(span.part);
            while !range.is_empty() {
                let rows = self.reader.item_window(
                    self.composed.indexes[span.part].pk,
                    range.clone(),
                    forward,
                    window,
                    |class| profile.shows(class),
                )?;
                // A short window scanned through the end of the range,
                // even if its final visible entry was far from that end.
                let exhausted = rows.len() < window;
                window = (window * 2).min(256);
                let Some(last) = rows.last() else { break };
                if forward {
                    range.start = last.seq + 1;
                } else {
                    range.end = last.seq;
                }
                let mut rows = rows.into_iter().peekable();
                while let Some(stored) = rows.next() {
                    let mut entry = self.entry(span.part, stored.seq as usize, stored.entry);
                    entry.previous = if forward {
                        previous.replace(entry.place())
                    } else {
                        rows.peek().map(|row| (span.part, row.seq as usize))
                    };
                    if !more(&entry)? {
                        return Ok(());
                    }
                }
                if exhausted {
                    break;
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
        self.walk(from, ReadDirection::After, |entry| {
            found = Some(entry.clone());
            Ok(false)
        })?;
        Ok(found)
    }

    /// The last shown entry before a place.
    pub(super) fn last_before(&self, before: (usize, usize)) -> Result<Option<PageEntry>, Error> {
        let mut found = None;
        self.walk(before, ReadDirection::Before, |entry| {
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

#[cfg(test)]
mod tests;
