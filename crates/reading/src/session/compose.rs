//! Composing a session reading: the parts of physical sessions it reads (an
//! inherited prefix, the session itself, joined continuations and inline
//! spawned sessions), the cards placed after entries, and the runs of
//! entries the view shows.
use super::{Neighbours, Scope, still_wanted};
use crate::Error;
use polylogue_model::Reason;
use polylogue_model::{MessageId, SessionId, read::*};
use polylogue_store::Reader;
use polylogue_store::cloud::{Gaps, RetrievedRecord};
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
    /// The records retrieved of a cloud session.
    pub retrieved: Vec<RetrievedRecord>,
    /// The prompts of it that hold, within them, a message sent to it.
    pub holding: HashSet<MessageId>,
    pub gaps: Gaps,
}

/// A session's index, or `None` when the session is not stored.
pub(super) fn session_index(
    reader: &Reader<'_>,
    session: &SessionId,
) -> Result<Option<Arc<SessionIndex>>, Error> {
    let Some(state) = reader.item_state(session)? else {
        return Ok(None);
    };
    let retrieved = reader.retrieved_records(session)?;
    let sent_to = retrieved.iter().any(RetrievedRecord::is_submission);
    Ok(Some(Arc::new(SessionIndex {
        pk: state.session_pk,
        versions: state.versions,
        entries: state.entries,
        counts: state.counts,
        retrieved,
        holding: match sent_to {
            true => reader.prompts_with_submissions(session)?,
            false => HashSet::new(),
        },
        gaps: reader.cloud_gaps(session)?,
    })))
}

/// A card shown after one entry: a fork at its branch point, a spawned
/// session at its call. Composition finds where every card goes; the card
/// itself is built for the page that shows it, since a session can have
/// thousands of children.
pub(super) struct CardAfterEntry {
    pub seq: usize,
    pub kind: String,
    order: (usize, usize),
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
    // Keep link order when several hidden calls move to one visible entry.
    pub after: HashMap<SessionId, Vec<CardAfterEntry>>,
    /// What a joint reading leaves out between the messages of the row before
    /// and this one's: the entries of the one part, in this session.
    pub gap: Option<EntryRange>,
}
/// A part that reads a spawned session inline.
pub(super) fn spawned(part: &CompositionPart) -> bool {
    part.joined_by.as_deref() == Some("spawn")
}

impl ComposedSession {
    fn slots_in(&self, part: &CompositionPart, start: usize, end: usize) -> &[CardAfterEntry] {
        let Some(cards) = self.after.get(&part.session) else {
            return &[];
        };
        let first = cards.partition_point(|card| card.seq < start);
        let last = cards.partition_point(|card| card.seq < end);
        &cards[first..last]
    }

    /// The cards between consecutive visible entries, including hidden calls.
    pub(super) fn cards_through(
        &self,
        previous: Option<(usize, usize)>,
        current: (usize, usize),
    ) -> Vec<(usize, &CardAfterEntry)> {
        let mut cards = Vec::new();
        for part in previous.map_or(0, |p| p.0)..=current.0 {
            let bounds = &self.parts[part];
            let mut start = bounds.start;
            if let Some((i, seq)) = previous
                && i == part
            {
                start = start.max(seq + 1);
            }
            let end = if part == current.0 {
                bounds.end.min(current.1 + 1)
            } else {
                bounds.end
            };
            if start < end {
                cards.extend(
                    self.slots_in(bounds, start, end)
                        .iter()
                        .map(|card| (part, card)),
                );
            }
        }
        cards.sort_by_key(|(_, card)| card.order);
        cards
    }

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

/// Resolve call positions together once per physical session. Inline children
/// contribute only spawn cards. Only logical roots join continuations.
fn child_cards(
    reader: &Reader<'_>,
    composed: &mut ComposedSession,
    session: &SessionId,
    index: &SessionIndex,
    show_spawns: bool,
    nested: bool,
) -> Result<Vec<(SessionId, String)>, Error> {
    let range = composed
        .parts
        .last()
        .filter(|part| !nested && part.session == *session)
        .map_or(0..index.entries as usize, |part| part.start..part.end);
    let links = reader.reading_links(session, range, show_spawns)?;
    let mut joins = Vec::new();
    let mut cards = Vec::new();
    for (order, link) in links.into_iter().enumerate() {
        still_wanted(reader)?;
        if nested && link.kind != "spawn" {
            continue;
        }
        let Ok(child) = SessionId::parse(&link.child) else {
            continue;
        };
        let slot = match link.kind.as_str() {
            "continuation" | "resume" => {
                joins.push((child, link.kind));
                continue;
            }
            "spawn" => link.position.map(|seq| seq as u64),
            _ => {
                let Some(point) = link
                    .branch_point
                    .as_deref()
                    .and_then(|point| MessageId::parse(point).ok())
                else {
                    continue;
                };
                reader
                    .item_message_span(index.pk, &point)?
                    .and_then(|(_, end)| end.checked_sub(1))
            }
        };
        if let Some(seq) = slot {
            cards.push(CardAfterEntry {
                seq: seq as usize,
                child,
                kind: link.kind,
                order: (composed.after.len(), order),
            });
        } else if show_spawns && link.kind == "spawn" {
            composed.issues.push(ParentIssue::MissingSpawningCall {
                child,
                parent: session.clone(),
            });
        }
    }
    if !cards.is_empty() {
        cards.sort_by_key(|card| card.seq);
        if nested {
            for (position, card) in cards.iter_mut().enumerate() {
                card.order.1 = position;
            }
        }
        composed.after.insert(session.clone(), cards);
    }
    Ok(joins)
}

/// Parent ranges and link issues come from the store's message selection.
pub(super) fn prefix(
    reader: &Reader<'_>,
    session: &SessionId,
    composed: &mut ComposedSession,
) -> Result<(), Error> {
    let (parts, parents, unstored) = reader.parent_parts(session)?;
    composed.issues.extend(parents.issues);
    composed.issues.extend(reader.contested_parts(session)?);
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
            after: HashMap::new(),
            gap: None,
        },
    };
    let own = match composed.indexes.pop() {
        Some(own) => own,
        None => session_index(reader, &scope.session)?
            .ok_or_else(|| Error::not_found(format!("no session {}", scope.session)))?,
    };
    composed.parts.clear();
    if scope.range.is_none() || context {
        prefix(reader, &scope.session, &mut composed)?;
    } else if !reused {
        // A message range excludes inherited bodies, not evidence of gaps.
        let (parents, unstored) = reader.parent_status(&scope.session)?;
        composed.issues = parents.issues;
        composed
            .issues
            .extend(reader.contested_parts(&scope.session)?);
        composed.unstored_copy = unstored;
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
    if reused {
        // The parent evidence survives a window change. Its visible
        // children and missing-call issues are read together below.
        composed.after.clear();
        composed
            .issues
            .retain(|issue| !matches!(issue, ParentIssue::MissingSpawningCall { .. }));
    }
    children(
        reader,
        scope,
        &mut composed,
        options.spawns() != SpawnDisplay::Hidden,
    )?;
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
    show_spawns: bool,
) -> Result<(), Error> {
    let mut visited: HashSet<SessionId> = HashSet::from([scope.session.clone()]);
    let mut at = composed.parts.len() - 1;
    while at < composed.parts.len() {
        let session = composed.parts[at].session.clone();
        let index = Arc::clone(&composed.indexes[at]);
        at += 1;
        let joins = child_cards(reader, composed, &session, &index, show_spawns, false)?;
        if !scope.logical {
            continue;
        }
        for (child, kind) in joins {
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
                            time: None,
                            indicator: IndicatorKind::Continues,
                            text: format!("continues {session} ({kind})"),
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
                joined_by: Some(kind),
            });
            composed.indexes.push(child_index);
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
    let mut seen: HashSet<SessionId> = composed
        .parts
        .iter()
        .map(|part| part.session.clone())
        .collect();
    // Expand depth first without shifting the remaining siblings on every
    // split. A finished piece has no level left to expand.
    let mut pending: Vec<_> = std::mem::take(&mut composed.parts)
        .into_iter()
        .zip(std::mem::take(&mut composed.indexes))
        .rev()
        .map(|(part, index)| (part, index, Some(0u32)))
        .collect();
    while let Some((part, index, level)) = pending.pop() {
        let Some(level) = level.filter(|_| !part.inherited) else {
            composed.parts.push(part);
            composed.indexes.push(index);
            continue;
        };
        // The root and its continuations already have their cards. Resolve
        // only newly reached sessions, even at the last displayed level.
        if level > 0 {
            child_cards(reader, composed, &part.session, &index, true, true)?;
        }
        let base = pending.len();
        let mut cut = part.start;
        for card in composed.slots_in(&part, part.start, part.end) {
            still_wanted(reader)?;
            if card.kind != "spawn" || level >= deepest || !seen.insert(card.child.clone()) {
                continue;
            }
            let entry = card.seq;
            let child = card.child.clone();
            let Some(child_index) = session_index(reader, &child)? else {
                continue;
            };
            pending.push((
                CompositionPart {
                    start: cut,
                    end: entry + 1,
                    ..part.clone()
                },
                Arc::clone(&index),
                None,
            ));
            let end = child_index.entries as usize;
            pending.push((
                CompositionPart {
                    session: child,
                    start: 0,
                    end,
                    inherited: false,
                    inherited_branch: None,
                    joined_by: Some(card.kind.clone()),
                },
                child_index,
                Some(level + 1),
            ));
            cut = entry + 1;
        }
        if base == pending.len() || cut < part.end {
            pending.push((CompositionPart { start: cut, ..part }, index, None));
        }
        pending[base..].reverse();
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

/// Where messages the read sessions state are shown, when no part of this
/// reading has them; most first.
pub(super) fn shown_elsewhere(
    reader: &Reader<'_>,
    composed: &ComposedSession,
) -> Result<ShownElsewhere, Error> {
    let mut asked = HashSet::new();
    let mut found = HashMap::<SessionId, u64>::new();
    for part in &composed.parts {
        if part.inherited || spawned(part) || !asked.insert(&part.session) {
            continue;
        }
        for (session, messages) in reader.shown_elsewhere(&part.session)?.0 {
            *found.entry(session).or_default() += messages;
        }
    }
    let mut found: Vec<_> = found
        .into_iter()
        .filter(|(session, _)| !asked.contains(session))
        .collect();
    found.sort_by(|a, b| (b.1, &a.0).cmp(&(a.1, &b.0)));
    Ok(ShownElsewhere(found))
}

/// The runs of entries a reading shows, as segments over the parts.
pub(super) struct Runs {
    /// (part, first entry, end entry) for each segment.
    pub spans: Vec<(usize, usize, usize)>,
    pub removed_messages: u64,
    pub context: Option<(bool, Option<String>)>,
    /// A context difference records what left in reading order. Its spans
    /// cover only what entered.
    pub left: Option<Vec<Source>>,
    /// Request attribution and the physical message used to establish it.
    pub request: Option<(Source, RequestAttribution)>,
}

pub(super) fn runs(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    options: &ReadOptions,
    request: &crate::ReadRequest,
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
            context: None,
            left: None,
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
            let selected_part = match super::context_message(request) {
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
                    text_start: None,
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
    let (earlier, _) = load_context(reader, composed, composed.context_suffix(reader, other)?)?;
    let (later, _) = load_context(reader, composed, composed.context_suffix(reader, at)?)?;
    let difference = context_difference(&earlier, &later);
    let mut messages = HashSet::new();
    let mut left = Vec::new();
    for (part, start, end) in spans(&difference.left) {
        reader.visit_items(composed.indexes[part].pk, start as u64..end as u64, |row| {
            match row.entry.key {
                EntryKey::Message { message, block } => {
                    if messages.insert(message.clone()) {
                        left.push(Source {
                            reference: block.map_or_else(
                                || format!("message:{message}"),
                                |n| format!("block:{message}#{n}"),
                            ),
                            message: Some(message),
                            block,
                            text_start: None,
                            source_session: Some(composed.parts[part].session.clone()),
                            inherited: composed.parts[part].inherited,
                        });
                    }
                }
                EntryKey::Event { event } => left.push(Source::record(format!("event:{event}"))),
            }
            std::ops::ControlFlow::<()>::Continue(())
        })?;
    }
    Ok(Runs {
        spans: spans(&difference.entered),
        removed_messages: 0,
        context: Some((later.complete, later.reason)),
        left: Some(left),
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
    let suffix = composed.context_suffix(reader, at)?;
    if suffix.boundary.is_none() {
        return Ok(Runs {
            spans: suffix.surviving_spans(reader, composed)?,
            removed_messages: 0,
            context: Some((true, None)),
            left: None,
            request,
        });
    }
    let (context, removed_messages) = load_context(reader, composed, suffix)?;
    Ok(Runs {
        spans: spans(&context.members),
        removed_messages,
        context: Some((context.complete, context.reason)),
        left: None,
        request,
    })
}

/// The newest compaction and the entries that followed it through an
/// inclusive anchor. The meter estimates only those entries. Reconstructing
/// model context also needs the boundary and any messages it kept.
pub(super) struct ContextSuffix {
    boundary: Option<CompositionPlace>,
    pub spans: Vec<(usize, usize, usize)>,
}

impl ContextSuffix {
    /// A microcompaction removes individual results, never their headers.
    /// Apply these sparse cuts directly when there is no summary or kept
    /// history to reorder. No ordinary messages need to be materialized.
    fn surviving_spans(
        self,
        reader: &Reader<'_>,
        composed: &ComposedSession,
    ) -> Result<Vec<(usize, usize, usize)>, Error> {
        let removed = self.cleared_results(reader, composed)?;
        if removed.is_empty() {
            return Ok(self.spans);
        }
        let mut spans = Vec::with_capacity(self.spans.len() + removed.len());
        for (part, mut start, end) in self.spans {
            let from = CompositionPlace { part, entry: start };
            let until = CompositionPlace { part, entry: end };
            for (place, _) in removed.range(from..until) {
                if start < place.entry {
                    spans.push((part, start, place.entry));
                }
                start = place.entry + 1;
            }
            if start < end {
                spans.push((part, start, end));
            }
        }
        Ok(spans)
    }

    pub(super) fn cleared_results(
        &self,
        reader: &Reader<'_>,
        composed: &ComposedSession,
    ) -> Result<std::collections::BTreeMap<CompositionPlace, u64>, Error> {
        // Only the last clearing of each call matters. Looking up its
        // results once also avoids subtracting a repeated clearing twice.
        let mut cleared_at = std::collections::HashMap::new();
        for &(index, start, end) in &self.spans {
            let pk = composed.indexes[index].pk;
            for micro in
                reader.item_find_all(pk, ItemLookup::Microcompaction, start as u64..end as u64)?
            {
                if let Some(cleared) = composed.entry(reader, index, micro as usize)? {
                    for call in cleared.cleared {
                        cleared_at.insert(call, (index, micro as usize));
                    }
                }
            }
        }
        let mut removed = std::collections::BTreeMap::new();
        for (call, cleared) in cleared_at {
            for &(part, start, end) in &self.spans {
                if (part, start) >= cleared {
                    break;
                }
                for stored in reader.item_calls(composed.indexes[part].pk, &call)? {
                    let seq = stored.seq as usize;
                    if stored.entry.kind == EntryKind::Result
                        && (start..end).contains(&seq)
                        && (part, seq) < cleared
                    {
                        removed.insert(
                            CompositionPlace { part, entry: seq },
                            stored.entry.tokens_full,
                        );
                    }
                }
            }
        }
        Ok(removed)
    }
}

impl ComposedSession {
    pub(super) fn context_suffix(
        &self,
        reader: &Reader<'_>,
        at: CompositionPlace,
    ) -> Result<ContextSuffix, Error> {
        let same = self.same_context(at.part);
        let mut spans = Vec::new();
        let mut boundary = None;
        for i in (0..=at.part).rev() {
            let part = &self.parts[i];
            if !same(part) {
                continue;
            }
            let end = if i == at.part {
                part.end.min(at.entry + 1)
            } else {
                part.end
            };
            if end <= part.start {
                continue;
            }
            let mut start = part.start;
            if let Some(seq) = reader.item_find(
                self.indexes[i].pk,
                ItemLookup::Compaction,
                start as u64..end as u64,
                false,
            )? {
                boundary = Some(CompositionPlace {
                    part: i,
                    entry: seq as usize,
                });
                start = seq as usize + 1;
            }
            if start < end {
                spans.push((i, start, end));
            }
            if boundary.is_some() {
                break;
            }
        }
        spans.reverse();
        Ok(ContextSuffix { boundary, spans })
    }
}

/// Present only the kept ranges and the live suffix to the context rules.
/// Keep the original coordinates even where consecutive ranges have gaps.
fn load_context(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    suffix: ContextSuffix,
) -> Result<(ModelContext, u64), Error> {
    let ContextSuffix {
        boundary,
        spans: mut ranges,
    } = suffix;
    let mut removed = 0;
    if let Some(b) = boundary {
        for (i, part) in composed.parts.iter().enumerate().take(b.part + 1) {
            let end = if i == b.part { b.entry } else { part.end };
            if part.start < end {
                removed += composed.count(reader, i, (part.start, end), EntryClass::is_header)?;
            }
        }
        ranges.push((b.part, b.entry, b.entry + 1));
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
        reader.visit_items(composed.indexes[part].pk, start as u64..end as u64, |row| {
            loaded.push((
                CompositionPlace {
                    part,
                    entry: row.seq as usize,
                },
                row.entry,
            ));
            std::ops::ControlFlow::<()>::Continue(())
        })?;
    }
    let places = loaded
        .iter()
        .map(|(place, entry)| (*place, entry))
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
