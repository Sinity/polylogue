//! Composing a session reading: the parts of physical sessions it reads (an
//! inherited prefix, the session itself, joined continuations and inline
//! spawned sessions), the cards placed after entries, and the runs of
//! entries the view shows.
use super::{Neighbours, Scope, still_wanted};
use crate::Error;
use polylogue_model::Reason;
use polylogue_model::{MessageId, SessionId, read::*};
use polylogue_store::Reader;
use polylogue_store::items::{ItemLookup, ItemVersions};
use polylogue_store::requests::RequestAttribution;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// What a reading needs of one composed session before reading its
/// entries: where its index is, its counters, and its counts.
pub(super) struct SessionIndex {
    pub pk: i64,
    pub versions: ItemVersions,
    pub entries: u64,
    pub counts: ItemCounts,
}

/// A session's index, or `None` when the session is not stored.
pub(super) fn session_index(
    reader: &Reader<'_>,
    session: &SessionId,
) -> Result<Option<Arc<SessionIndex>>, Error> {
    Ok(reader.item_state(session)?.map(|state| {
        Arc::new(SessionIndex {
            pk: state.session_pk,
            versions: state.versions,
            entries: state.entries,
            counts: state.counts,
        })
    }))
}

/// A card shown after one entry: a fork at its branch point, a spawned
/// session at its call. Composition finds where every card goes; the card
/// itself is built for the page that shows it, since a session can have
/// thousands of children.
pub(super) struct CardAfterEntry {
    pub session: SessionId,
    pub seq: usize,
    pub link: polylogue_store::lineage::SessionLink,
    pub child: SessionId,
}

/// Half-open range of entries in one session.
type EntryRange = (usize, usize);

/// One composed session reading: its parts, each with the index of its
/// session, and the link problems found while composing.
pub(super) struct ComposedSession {
    pub parts: Vec<CompositionPart>,
    pub indexes: Vec<Arc<SessionIndex>>,
    pub issues: Vec<ParentIssue>,
    /// A copied prefix whose source session is not stored.
    pub unstored_copy: bool,
    /// Lines shown before an entry (a `continues` line at a continuation).
    pub before: HashMap<EntryKey, Vec<ReadItem>>,
    pub after: Vec<CardAfterEntry>,
    /// What a joint reading leaves out between the messages of the row before
    /// and this one's: the entries of the one part, in this session.
    pub gap: Option<EntryRange>,
}
/// A part that reads a spawned session inline.
pub(super) fn spawned(part: &CompositionPart) -> bool {
    part.joined_by.as_deref() == Some("spawn")
}

impl ComposedSession {
    /// The counts of a part's session before `seq`.
    pub(super) fn counts_at(
        &self,
        reader: &Reader<'_>,
        part: usize,
        seq: usize,
    ) -> Result<ItemCounts, Error> {
        super::entries::counts_before(reader, &self.indexes[part], seq)
    }
    /// The entries of a part's session in `start..end` whose class `which`
    /// accepts.
    pub(super) fn count(
        &self,
        reader: &Reader<'_>,
        part: usize,
        (start, end): (usize, usize),
        which: impl Fn(EntryClass) -> bool,
    ) -> Result<u64, Error> {
        if start >= end {
            return Ok(0);
        }
        Ok(self
            .counts_at(reader, part, end)?
            .since(&self.counts_at(reader, part, start)?)
            .count(which))
    }
    /// The entry of a part's session at `seq`.
    pub(super) fn entry(
        &self,
        reader: &Reader<'_>,
        part: usize,
        seq: usize,
    ) -> Result<Option<IndexEntry>, Error> {
        Ok(reader
            .item_window(
                self.indexes[part].pk,
                seq as u64..seq as u64 + 1,
                true,
                1,
                |_| true,
            )?
            .pop()
            .map(|stored| stored.entry))
    }
    /// Which parts share a context with `part`: an inline spawned session
    /// has its own; the reading's other parts share one.
    pub(super) fn same_context(&self, part: usize) -> impl Fn(&CompositionPart) -> bool + '_ {
        let own = &self.parts[part];
        move |other: &CompositionPart| {
            if spawned(own) {
                other.session == own.session
            } else {
                !spawned(other)
            }
        }
    }
    /// The parts with every part outside `part`'s context made empty, so
    /// places keep their part numbers.
    pub(super) fn context_parts(&self, part: usize) -> Vec<CompositionPart> {
        let same = self.same_context(part);
        self.parts
            .iter()
            .map(|other| {
                if same(other) {
                    other.clone()
                } else {
                    CompositionPart {
                        end: other.start,
                        ..other.clone()
                    }
                }
            })
            .collect()
    }
    pub(super) fn versions(&self, reader: &Reader<'_>) -> Result<Vec<SessionVersion>, Error> {
        let mut seen = HashSet::new();
        self.parts
            .iter()
            .zip(&self.indexes)
            .filter(|(part, _)| seen.insert(part.session.clone()))
            .map(|(part, index)| {
                Ok(SessionVersion {
                    session: part.session.clone(),
                    rewrite_version: index.versions.rewrite_version,
                    attachments: reader.session_attachment_version(&part.session)?,
                })
            })
            .collect()
    }
}

/// Where a session's index holds the spawning call of each spawn link that
/// names one, by call ID. A session can have thousands of spawn links, so
/// they are looked up together.
fn spawning_calls(
    reader: &Reader<'_>,
    index: &SessionIndex,
    links: &[polylogue_store::lineage::SessionLink],
) -> Result<HashMap<String, u64>, Error> {
    let calls: Vec<&str> = links
        .iter()
        .filter(|link| link.kind == "spawn")
        .filter_map(|link| link.spawning_call.as_deref())
        .collect();
    Ok(reader.item_call_places(index.pk, &calls)?)
}

/// Parent ranges and link issues come from the store's message selection.
pub(super) fn prefix(
    reader: &Reader<'_>,
    session: &SessionId,
    composed: &mut ComposedSession,
) -> Result<(), Error> {
    let (parts, parents, unstored) = reader.parent_parts(session)?;
    composed.issues.extend(parents.issues);
    composed.unstored_copy = unstored;
    for part in parts {
        if let Some(index) = session_index(reader, &part.session)? {
            composed.parts.push(part);
            composed.indexes.push(index);
        }
    }
    Ok(())
}

/// Composes the reading from its resolved scope. `kept` is the composition
/// of the row before in a joint reading: another range of the same session
/// has its index and its cards.
pub(super) fn compose(
    reader: &Reader<'_>,
    scope: &Scope,
    options: &ReadOptions,
    neighbours: Neighbours<'_>,
    kept: Option<ComposedSession>,
) -> Result<ComposedSession, Error> {
    let around = options.around.unwrap_or(0);
    // The prefix is composed always: hidden, it is one `continues` line.
    let context = options.view == View::Context && scope.has_context_anchor() && around == 0;
    let inline = matches!(options.spawns(), SpawnDisplay::Inline { .. });
    let kept = kept.filter(|kept| {
        scope.range.is_some()
            && !context
            && !inline
            && matches!(kept.parts.as_slice(), [part] if part.session == scope.session)
    });
    let reused = kept.is_some();
    let mut composed = match kept {
        Some(kept) => kept,
        None => ComposedSession {
            parts: Vec::new(),
            indexes: Vec::new(),
            issues: Vec::new(),
            unstored_copy: false,
            before: Default::default(),
            after: Vec::new(),
            gap: None,
        },
    };
    let own = match composed.indexes.pop() {
        Some(own) => own,
        None => session_index(reader, &scope.session)?
            .ok_or_else(|| Error::not_found(format!("no session {}", scope.session)))?,
    };
    composed.parts.clear();
    composed.issues.clear();
    composed.unstored_copy = false;
    if scope.range.is_none() || context {
        prefix(reader, &scope.session, &mut composed)?;
    }
    composed.gap = None;
    let (start, end) = match &scope.range {
        None => (0, own.entries as usize),
        Some(range) => {
            let window = Window::of(reader, &own, range, around)?;
            if window.last < window.first {
                return Err(Reason::RangeEndsBeforeStart {}.into());
            }
            if context {
                (0, window.end)
            } else {
                let (shown, gap) = window.between(reader, &own, neighbours, around)?;
                composed.gap = gap;
                shown
            }
        }
    };
    composed.parts.push(CompositionPart {
        session: scope.session.clone(),
        start,
        end,
        inherited: false,
        inherited_branch: None,
        joined_by: None,
    });
    composed.indexes.push(own);
    if !reused {
        children(reader, scope, &mut composed)?;
    }
    if let SpawnDisplay::Inline { depth } = options.spawns() {
        inline_spawns(reader, &mut composed, depth)?;
    }
    Ok(composed)
}

/// Where a range of messages lies in its session's entries: the headers of
/// its first and last message, and its entries with `around` messages
/// either side, as far as there are.
struct Window {
    first: usize,
    last: usize,
    start: usize,
    end: usize,
}

impl Window {
    fn of(
        reader: &Reader<'_>,
        own: &SessionIndex,
        (first, last): &(MessageId, MessageId),
        around: u64,
    ) -> Result<Self, Error> {
        let header = |message: &MessageId| -> Result<usize, Error> {
            reader
                .item_place(own.pk, &EntryKey::header(message))?
                .map(|seq| seq as usize)
                .ok_or_else(|| Error::not_found(format!("message {message} is not in the reading")))
        };
        let (first, last) = (header(first)?, header(last)?);
        let (mut start, mut last_at) = (first, last);
        if around > 0 {
            let headers = |range: std::ops::Range<u64>, forward: bool| {
                reader.item_window(
                    own.pk,
                    range,
                    forward,
                    around as usize,
                    EntryClass::is_header,
                )
            };
            if let Some(stored) = headers(0..first as u64, false)?.last() {
                start = stored.seq as usize;
            }
            if let Some(stored) = headers(last as u64 + 1..own.entries, true)?.last() {
                last_at = stored.seq as usize;
            }
        }
        Ok(Self {
            first,
            last,
            start,
            end: reader.item_unit_end(own.pk, last_at as u64)? as usize,
        })
    }

    /// The entries this row shows of its window beside its neighbours in the
    /// same session, and the entries left out since the row before. Where
    /// windows meet, each entry is shown once, and a row's own messages
    /// always in that row. Rows out of the session's order show whole windows.
    fn between(
        &self,
        reader: &Reader<'_>,
        own: &SessionIndex,
        neighbours: Neighbours<'_>,
        around: u64,
    ) -> Result<(EntryRange, Option<EntryRange>), Error> {
        let (mut start, mut end, mut gap) = (self.start, self.end, None);
        if let Some(before) = neighbours.before {
            let before = Self::of(reader, own, before, around)?;
            if before.last < self.first {
                let shown = before.end.min(self.first);
                gap = (shown < start).then_some((shown, start));
                start = start.max(shown);
            }
        }
        if let Some(after) = neighbours.after {
            let after = Self::of(reader, own, after, 0)?;
            if after.first > self.last {
                end = end.min(after.first);
            }
        }
        Ok(((start, end), gap))
    }
}

/// Continuations and resumes follow their parent in a logical reading,
/// each after a `continues` line; forks and spawned sessions appear as cards
/// at their branch point or spawning call. The walk is iterative and visits
/// each session once.
fn children(
    reader: &Reader<'_>,
    scope: &Scope,
    composed: &mut ComposedSession,
) -> Result<(), Error> {
    let mut visited: HashSet<SessionId> = HashSet::from([scope.session.clone()]);
    let mut at = composed.parts.len() - 1;
    while at < composed.parts.len() {
        let session = composed.parts[at].session.clone();
        let index = Arc::clone(&composed.indexes[at]);
        at += 1;
        let links = reader.child_links(&session)?;
        let calls = spawning_calls(reader, &index, &links)?;
        for link in links {
            still_wanted(reader)?;
            if link.is_reference() {
                continue;
            }
            let Ok(child) = SessionId::parse(&link.child) else {
                continue;
            };
            let joins = matches!(link.kind.as_str(), "continuation" | "resume");
            if joins && scope.logical {
                if !visited.insert(child.clone()) {
                    composed.issues.push(ParentIssue::Cycle { session: child });
                    continue;
                }
                let Some(child_index) = session_index(reader, &child)? else {
                    composed.issues.push(ParentIssue::MissingParent {
                        child,
                        parent: session.clone(),
                    });
                    continue;
                };
                let first = reader
                    .item_window(child_index.pk, 0..child_index.entries, true, 1, |_| true)?
                    .pop();
                if let Some(first) = first {
                    composed
                        .before
                        .entry(first.entry.key)
                        .or_default()
                        .push(ReadItem {
                            source: Source::record(format!("session:{child}")),
                            kind: ItemKind::Indicator {
                                indicator: IndicatorKind::Continues,
                                text: format!("continues {session} ({})", link.kind),
                                expand: None,
                            },
                        });
                }
                composed.parts.push(CompositionPart {
                    session: child,
                    start: 0,
                    end: child_index.entries as usize,
                    inherited: false,
                    inherited_branch: None,
                    joined_by: Some(link.kind.clone()),
                });
                composed.indexes.push(child_index);
                continue;
            }
            if joins {
                continue;
            }
            // A card at the branch point or the spawning call.
            let slot = match link.kind.as_str() {
                "spawn" => link
                    .spawning_call
                    .as_deref()
                    .and_then(|call| calls.get(call))
                    .map(|seq| *seq as usize),
                _ => {
                    let point = link
                        .branch_point
                        .as_deref()
                        .and_then(|point| MessageId::parse(point).ok());
                    let end = match point {
                        Some(point) => reader.item_message_span(index.pk, &point)?,
                        None => None,
                    };
                    end.and_then(|(_, end)| end.checked_sub(1))
                        .map(|seq| seq as usize)
                }
            };
            let Some(slot) = slot else { continue };
            composed.after.push(CardAfterEntry {
                session: session.clone(),
                seq: slot,
                link,
                child,
            });
        }
    }
    Ok(())
}

/// Spawned sessions inline (`--show spawns:full` or `spawns:N`): each
/// spawned child's reading follows its card at the spawning call, by
/// splitting the spawning part there. Nested spawns are expanded to `depth`
/// levels and are cards below it; a session already in the reading stays a
/// card, so the walk ends.
fn inline_spawns(
    reader: &Reader<'_>,
    composed: &mut ComposedSession,
    depth: Option<u32>,
) -> Result<(), Error> {
    let deepest = depth.unwrap_or(u32::MAX);
    let mut levels: Vec<u32> = vec![0; composed.parts.len()];
    // Parts whose spawns are already placed: the pieces of a split part.
    let mut done: Vec<bool> = vec![false; composed.parts.len()];
    let mut seen: HashSet<SessionId> = composed
        .parts
        .iter()
        .map(|part| part.session.clone())
        .collect();
    let mut at = 0;
    while at < composed.parts.len() {
        if done[at] || composed.parts[at].inherited {
            at += 1;
            continue;
        }
        let level = levels[at];
        let part = composed.parts[at].clone();
        let index = Arc::clone(&composed.indexes[at]);
        let mut spawned = Vec::new();
        let links = reader.child_links(&part.session)?;
        let calls = spawning_calls(reader, &index, &links)?;
        for link in links {
            still_wanted(reader)?;
            if link.kind != "spawn" {
                continue;
            }
            let Ok(child) = SessionId::parse(&link.child) else {
                continue;
            };
            let Some(entry) = link
                .spawning_call
                .as_deref()
                .and_then(|call| calls.get(call))
                .map(|seq| *seq as usize)
                .filter(|seq| (part.start..part.end).contains(seq))
            else {
                continue;
            };
            spawned.push((entry, child, link));
        }
        spawned.sort_by_key(|(entry, _, _)| *entry);
        // (part, its index, its spawn level, whether its spawns are placed)
        let mut pieces: Vec<(CompositionPart, Arc<SessionIndex>, u32, bool)> = Vec::new();
        let mut cut = part.start;
        for (entry, child, link) in spawned {
            still_wanted(reader)?;
            // The first level's cards come from composition; deeper levels
            // place their own.
            if level > 0 {
                composed.after.push(CardAfterEntry {
                    session: part.session.clone(),
                    seq: entry,
                    link: link.clone(),
                    child: child.clone(),
                });
            }
            if level >= deepest || !seen.insert(child.clone()) {
                continue;
            }
            let Some(child_index) = session_index(reader, &child)? else {
                continue;
            };
            pieces.push((
                CompositionPart {
                    start: cut,
                    end: entry + 1,
                    ..part.clone()
                },
                Arc::clone(&index),
                level,
                true,
            ));
            let end = child_index.entries as usize;
            pieces.push((
                CompositionPart {
                    session: child,
                    start: 0,
                    end,
                    inherited: false,
                    inherited_branch: None,
                    joined_by: Some(link.kind.clone()),
                },
                child_index,
                level + 1,
                false,
            ));
            cut = entry + 1;
        }
        if pieces.is_empty() {
            done[at] = true;
            at += 1;
            continue;
        }
        if cut < part.end {
            pieces.push((
                CompositionPart {
                    start: cut,
                    ..part.clone()
                },
                Arc::clone(&index),
                level,
                true,
            ));
        }
        let mut new_parts = Vec::new();
        let mut new_indexes = Vec::new();
        let mut new_levels = Vec::new();
        let mut new_done = Vec::new();
        for (piece, index, level, placed) in pieces {
            new_parts.push(piece);
            new_indexes.push(index);
            new_levels.push(level);
            new_done.push(placed);
        }
        composed.parts.splice(at..=at, new_parts);
        composed.indexes.splice(at..=at, new_indexes);
        levels.splice(at..=at, new_levels);
        done.splice(at..=at, new_done);
        at += 1;
    }
    Ok(())
}

/// The logical header of `root:REF`: the root, the physical sessions the
/// reading joins in order, and its own and inherited messages. Spawned
/// sessions read inline are not members.
pub(super) fn logical_header(
    reader: &Reader<'_>,
    root: &SessionId,
    composed: &ComposedSession,
) -> Result<HeaderKind, Error> {
    let messages = |inherited: bool| -> Result<u64, Error> {
        let mut total = 0;
        for (at, part) in composed.parts.iter().enumerate() {
            if part.inherited == inherited && !spawned(part) {
                total +=
                    composed.count(reader, at, (part.start, part.end), EntryClass::is_header)?;
            }
        }
        Ok(total)
    };
    let mut physical: Vec<SessionId> = Vec::new();
    for part in &composed.parts {
        if !part.inherited && !spawned(part) && !physical.contains(&part.session) {
            physical.push(part.session.clone());
        }
    }
    Ok(HeaderKind::Logical {
        root: root.clone(),
        physical_sessions: physical,
        own_messages: ValueState::known(messages(false)?),
        inherited_messages: ValueState::known(messages(true)?),
    })
}

/// The runs of entries a reading shows, as segments over the parts.
pub(super) struct Runs {
    /// (part, first entry, end entry) for each segment.
    pub spans: Vec<(usize, usize, usize)>,
    pub removed_messages: u64,
    pub removed_events: u64,
    pub context: Option<(bool, Option<String>)>,
    /// A context difference: the counts are what left between the two places
    /// and the spans are what entered.
    pub left: bool,
    /// Request attribution and the physical message used to establish it.
    pub request: Option<(Source, RequestAttribution)>,
}

pub(super) fn runs(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    options: &ReadOptions,
    target: &str,
    selected: Option<&Source>,
) -> Result<Runs, Error> {
    if options.view != View::Context || composed.parts.iter().all(|part| part.start == part.end) {
        return Ok(Runs {
            spans: composed
                .parts
                .iter()
                .enumerate()
                .filter(|(_, part)| options.inherited() || !part.inherited)
                .map(|(at, part)| (at, part.start, part.end))
                .collect(),
            removed_messages: 0,
            removed_events: 0,
            context: None,
            left: false,
            request: None,
        });
    }
    let Some(diff) = &options.diff else {
        let mut anchor = None;
        for (part, index) in composed.parts.iter().zip(&composed.indexes).rev() {
            if let Some(header) = reader
                .item_window(
                    index.pk,
                    part.start as u64..part.end as u64,
                    false,
                    1,
                    EntryClass::is_header,
                )?
                .pop()
            {
                anchor = header.entry.key.message().cloned().map(|id| (part, id));
                break;
            }
        }
        let request = if let Some((part, message)) = &anchor {
            let selected_part = match super::context_message(target) {
                Some(id) if &id != message && reader.canonical_message_id(&id)? == *message => {
                    Some(id)
                }
                _ => None,
            };
            let selected = selected.filter(|selected| selected.message.as_ref() == Some(message));
            let source = selected.cloned().unwrap_or_else(|| {
                let original = selected_part.as_ref().unwrap_or(message);
                Source {
                    reference: format!("message:{original}"),
                    message: Some(original.clone()),
                    block: None,
                    source_session: Some(part.session.clone()),
                    inherited: part.inherited,
                }
            });
            let request = reader.recorded_request(
                &part.session,
                message,
                selected_part.as_ref(),
                source.block,
            )?;
            Some((source, request))
        } else {
            None
        };
        return context_runs(reader, composed, request);
    };
    let last = composed.parts.len() - 1;
    let at = CompositionPlace {
        part: last,
        entry: composed.parts[last].end.saturating_sub(1),
    };
    // The other place: a message, or just before the Nth-last boundary.
    let other = if let Some(rest) = diff.strip_prefix("compaction") {
        let back: usize = match rest.strip_prefix(':') {
            Some(n) => {
                let Ok(count) = n.parse() else {
                    return Err(Reason::CompactionCount { text: n.to_owned() }.into());
                };
                count
            }
            None if rest.is_empty() => 1,
            None => {
                return Err(Reason::DiffTarget {}.into());
            }
        };
        let mut boundaries = Vec::new();
        for (i, part) in composed.parts.iter().enumerate() {
            for entry in reader.item_find_all(
                composed.indexes[i].pk,
                ItemLookup::Compaction,
                part.start as u64..part.end as u64,
            )? {
                boundaries.push(CompositionPlace {
                    part: i,
                    entry: entry as usize,
                });
            }
        }
        let boundary = back
            .checked_sub(1)
            .and_then(|from_end| boundaries.iter().rev().nth(from_end))
            .ok_or_else(|| Error::not_found("the reading has no such compaction"))?;
        if boundary.entry == composed.parts[boundary.part].start {
            return Err(Error::not_found("the compaction is the first entry"));
        }
        CompositionPlace {
            part: boundary.part,
            entry: boundary.entry - 1,
        }
    } else {
        let id = MessageId::parse(diff).map_err(|error| Reason::BadReference {
            text: diff.to_owned(),
            problem: error.to_string(),
        })?;
        message_span(reader, composed, &reader.canonical_message_id(&id)?, None)?
            .map(|(place, _)| place)
            .ok_or_else(|| Error::not_found(format!("message {id} is not in the reading")))?
    };
    let (earlier, _) = load_context(reader, composed, other)?;
    let (later, _) = load_context(reader, composed, at)?;
    let difference = context_difference(&earlier, &later);
    let mut messages = HashSet::new();
    let mut removed_events = 0;
    for (part, start, end) in spans(&difference.left) {
        for row in reader.item_window(
            composed.indexes[part].pk,
            start as u64..end as u64,
            true,
            usize::MAX,
            |_| true,
        )? {
            match row.entry.key {
                EntryKey::Message { message, .. } => {
                    messages.insert(message);
                }
                EntryKey::Event { .. } => removed_events += 1,
            }
        }
    }
    Ok(Runs {
        spans: spans(&difference.entered),
        removed_messages: messages.len() as u64,
        removed_events,
        context: Some((later.complete, later.reason)),
        left: true,
        request: None,
    })
}

/// Places as runs of consecutive entries of one part.
fn spans(places: &[CompositionPlace]) -> Vec<(usize, usize, usize)> {
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    for place in places {
        match spans.last_mut() {
            Some((part, _, end)) if *part == place.part && *end == place.entry => *end += 1,
            _ => spans.push((place.part, place.entry, place.entry + 1)),
        }
    }
    spans
}

/// A kept range ends with the whole last message, even when the next
/// header is outside this part.
fn message_span(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    id: &MessageId,
    before: Option<CompositionPlace>,
) -> Result<Option<(CompositionPlace, usize)>, Error> {
    for (part, run) in composed.parts.iter().enumerate() {
        if before.is_some_and(|b| part > b.part) {
            break;
        }
        if let Some((header, end)) = reader.item_message_span(composed.indexes[part].pk, id)? {
            let place = CompositionPlace {
                part,
                entry: header as usize,
            };
            if (run.start..run.end).contains(&place.entry) && before.is_none_or(|b| place < b) {
                return Ok(Some((place, run.end.min(end as usize))));
            }
        }
    }
    Ok(None)
}

fn context_runs(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    request: Option<(Source, RequestAttribution)>,
) -> Result<Runs, Error> {
    let last = composed.parts.len() - 1;
    let at = CompositionPlace {
        part: last,
        entry: composed.parts[last].end.saturating_sub(1),
    };
    // Without transitions the ordinary page walker already has the ranges.
    for (i, part) in composed.parts.iter().enumerate().rev() {
        let pk = composed.indexes[i].pk;
        let range = part.start as u64..part.end as u64;
        if reader
            .item_find(pk, ItemLookup::Compaction, range.clone(), false)?
            .is_some()
            || reader
                .item_find(pk, ItemLookup::Microcompaction, range, false)?
                .is_some()
        {
            let (context, removed_messages) = load_context(reader, composed, at)?;
            return Ok(Runs {
                spans: spans(&context.members),
                removed_messages,
                removed_events: 0,
                context: Some((context.complete, context.reason)),
                left: false,
                request,
            });
        }
    }
    Ok(Runs {
        spans: composed
            .parts
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.start, p.end))
            .collect(),
        removed_messages: 0,
        removed_events: 0,
        context: Some((true, None)),
        left: false,
        request,
    })
}

/// Present only the kept ranges and the live suffix to the context rules.
/// Keep the original coordinates even where consecutive ranges have gaps.
fn load_context(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    at: CompositionPlace,
) -> Result<(ModelContext, u64), Error> {
    let mut boundary = None;
    let mut ranges = Vec::new();
    let mut removed = 0;
    for i in (0..=at.part).rev() {
        let part = &composed.parts[i];
        let end = if i == at.part {
            part.end.min(at.entry + 1)
        } else {
            part.end
        };
        if end <= part.start {
            continue;
        }
        if boundary.is_some() {
            removed += composed.count(reader, i, (part.start, end), EntryClass::is_header)?;
            continue;
        }
        let mut start = part.start;
        if let Some(seq) = reader.item_find(
            composed.indexes[i].pk,
            ItemLookup::Compaction,
            start as u64..end as u64,
            false,
        )? {
            start = seq as usize;
            boundary = Some(CompositionPlace {
                part: i,
                entry: start,
            });
            removed += composed.count(reader, i, (part.start, start), EntryClass::is_header)?;
        }
        ranges.push((i, start, end));
    }
    if let Some(b) = boundary
        && let Some(data) = composed
            .entry(reader, b.part, b.entry)?
            .and_then(|e| e.compaction)
    {
        for id in &data.kept {
            if let Some((p, end)) = message_span(reader, composed, id, Some(b))? {
                ranges.push((p.part, p.entry, end));
            }
        }
        if let Some(range) = data.kept_range
            && let Some((first, _)) = message_span(reader, composed, &range.first, Some(b))?
            && let Some((last, end)) = message_span(reader, composed, &range.last, Some(b))?
            && first <= last
        {
            for i in first.part..=last.part {
                let part = &composed.parts[i];
                ranges.push((
                    i,
                    if i == first.part {
                        first.entry
                    } else {
                        part.start
                    },
                    if i == last.part { end } else { part.end },
                ));
            }
        }
    }
    ranges.sort_unstable();
    let mut loaded = Vec::new();
    let mut previous = None;
    for (part, mut start, end) in ranges {
        if let Some((i, until)) = previous
            && part == i
        {
            start = start.max(until);
        }
        if start >= end {
            continue;
        }
        previous = Some((part, end));
        let rows = reader.item_window(
            composed.indexes[part].pk,
            start as u64..end as u64,
            true,
            usize::MAX,
            |_| true,
        )?;
        loaded.push((part, rows));
    }
    let places = loaded
        .iter()
        .flat_map(|(part, rows)| {
            rows.iter().map(|row| {
                (
                    CompositionPlace {
                        part: *part,
                        entry: row.seq as usize,
                    },
                    &row.entry,
                )
            })
        })
        .collect::<Vec<_>>();
    // Of the headers before the boundary only those retained by the
    // model should be subtracted from the prefix count.
    let supplied = places
        .iter()
        .take_while(|(p, _)| Some(*p) < boundary)
        .filter(|(_, e)| e.kind == EntryKind::Header)
        .count();
    let context = context_from_entries(places);
    removed -= (supplied - context.evicted.len()) as u64;
    Ok((context, removed))
}
