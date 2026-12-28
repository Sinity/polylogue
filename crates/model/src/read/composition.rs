//! A composed reading is a list of parts, each a run of one physical
//! session's index entries; nothing is copied. The context at a message is a
//! function over the same parts: the newest compaction boundary before it is
//! chosen first and then checked, and an incomplete newest boundary is
//! reported, never replaced by an older one. Tool results a later
//! microcompaction names are then removed.
use super::{Boundary, BranchState, EntryKind, IndexEntry};
use crate::SessionId;

/// A run of one session's entries, `start..end`, in a composed reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositionPart {
    pub session: SessionId,
    pub start: usize,
    pub end: usize,
    /// Messages the read session did not write: a parent's prefix.
    pub inherited: bool,
    /// A copied run can be on a different path in the reading than in its owner.
    pub inherited_branch: Option<BranchState>,
    /// For a logical reading, the link that brought this session in.
    pub joined_by: Option<String>,
}

/// A place in a composed reading: the part and the entry index in that
/// part's session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompositionPlace {
    pub part: usize,
    pub entry: usize,
}

/// What the model had been given at a place.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelContext {
    /// Entries in context, in the order the model received them.
    pub members: Vec<CompositionPlace>,
    /// Messages the applied boundary removed, by their header entries.
    pub evicted: Vec<CompositionPlace>,
    /// The boundary applied, when there is one.
    pub boundary: Option<CompositionPlace>,
    pub complete: bool,
    pub reason: Option<String>,
}

/// The context at `at` (inclusive). `entries(part)` gives a part's
/// session entries.
pub fn context_at<'a>(
    parts: &[CompositionPart],
    entries: impl Fn(usize) -> &'a [IndexEntry],
    at: CompositionPlace,
) -> ModelContext {
    let mut places = Vec::new();
    for (index, part) in parts.iter().enumerate().take(at.part + 1) {
        let end = if index == at.part {
            (at.entry + 1).min(part.end)
        } else {
            part.end
        };
        let rows = entries(index);
        places.extend(
            (part.start..end).map(|entry| (CompositionPlace { part: index, entry }, &rows[entry])),
        );
    }
    context_from_entries(places)
}

/// Context of an ordered transcript or an indexed selection ending at
/// the anchor. A selection must include the newest boundary, its kept
/// messages and everything since. Evictions cover only supplied headers.
pub fn context_from_entries(places: Vec<(CompositionPlace, &IndexEntry)>) -> ModelContext {
    let boundary = places
        .iter()
        .rposition(|place| place.1.boundary == Some(Boundary::Compaction));
    let Some(boundary_at) = boundary else {
        return ModelContext {
            members: without_microcompacted(places),
            evicted: Vec::new(),
            boundary: None,
            complete: true,
            reason: None,
        };
    };
    let (boundary_place, boundary_entry) = places[boundary_at];
    let before = &places[..boundary_at];
    let after = &places[boundary_at + 1..];
    let boundary_data = boundary_entry.compaction.as_ref();
    let summary = after.iter().position(|place| {
        let entry = place.1;
        entry.kind == EntryKind::Header
            && match boundary_data.and_then(|data| data.summary.as_ref()) {
                Some(id) => entry.key.message() == Some(id),
                None => entry.boundary == Some(Boundary::CompactionSummary),
            }
    });
    let mut reasons = Vec::new();
    if summary.is_none() {
        reasons.push("the newest compaction's summary is not recorded".to_owned());
    }
    let mut kept = Vec::new();
    let mut kept_ids = std::collections::HashSet::new();
    if let Some(data) = boundary_data {
        let mut ids = data.kept.clone();
        if let Some(range) = &data.kept_range {
            let first = before.iter().position(|place| {
                let entry = place.1;
                entry.kind == EntryKind::Header && entry.key.message() == Some(&range.first)
            });
            let last = before.iter().position(|place| {
                let entry = place.1;
                entry.kind == EntryKind::Header && entry.key.message() == Some(&range.last)
            });
            match (first, last) {
                (Some(first), Some(last)) if first <= last => {
                    // The range follows the listed messages; one in both is
                    // kept once, at its listed place.
                    ids.extend(before[first..=last].iter().filter_map(|place| {
                        let entry = place.1;
                        (entry.kind == EntryKind::Header)
                            .then(|| entry.key.message().cloned())
                            .flatten()
                    }))
                }
                _ => reasons.push(format!(
                    "kept context range {} through {} is not available",
                    range.first, range.last
                )),
            }
        }
        // Only explicitly kept messages need a list of their blocks.
        let mut by_message: std::collections::HashMap<_, Vec<_>> =
            ids.iter().map(|id| (id, Vec::new())).collect();
        if !by_message.is_empty() {
            for place in &places {
                if let Some(id) = place.1.key.message()
                    && let Some(found) = by_message.get_mut(id)
                {
                    found.push(*place);
                }
            }
        }
        for id in &ids {
            let found = by_message[id].as_slice();
            if !found.iter().any(|place| place.1.kind == EntryKind::Header) {
                reasons.push(format!("kept context message {id} is not available"));
            } else if kept_ids.insert(id.clone()) {
                kept.extend_from_slice(found);
            }
        }
        if !data.replacement_history.is_null()
            && !data
                .replacement_history
                .as_array()
                .is_some_and(Vec::is_empty)
        {
            reasons.push(
                "replacement history is kept in the compaction boundary event but is not fully reconstructed"
                    .into(),
            );
        }
    }
    let mut members = Vec::new();
    let summary_end = summary.map(|start| {
        let end = after[start + 1..]
            .iter()
            .position(|place| matches!(place.1.kind, EntryKind::Header | EntryKind::Event))
            .map_or(after.len(), |offset| start + 1 + offset);
        members.extend_from_slice(&after[start..end]);
        (start, end)
    });
    members.extend(kept);
    members.extend(after.iter().enumerate().filter_map(|(index, place)| {
        if summary_end.is_some_and(|(start, end)| (start..end).contains(&index))
            || place
                .1
                .key
                .message()
                .is_some_and(|id| kept_ids.contains(id))
        {
            None
        } else {
            Some(*place)
        }
    }));
    let evicted = before
        .iter()
        .copied()
        .filter(|place| {
            let entry = place.1;
            entry.kind == EntryKind::Header
                && !entry.key.message().is_some_and(|id| kept_ids.contains(id))
        })
        .map(|(place, _)| place)
        .collect();
    ModelContext {
        members: without_microcompacted(members),
        evicted,
        boundary: Some(boundary_place),
        complete: reasons.is_empty(),
        reason: (!reasons.is_empty()).then(|| reasons.join("; ")),
    }
}

/// Members less the tool results that a later microcompaction among them
/// removed. A microcompaction clears only results that came before it.
fn without_microcompacted(members: Vec<(CompositionPlace, &IndexEntry)>) -> Vec<CompositionPlace> {
    let mut cleared = std::collections::HashSet::new();
    let mut visible = Vec::with_capacity(members.len());
    for (place, entry) in members.into_iter().rev() {
        if entry.boundary == Some(Boundary::Microcompaction) {
            cleared.extend(entry.cleared.iter().map(String::as_str));
        } else if entry.kind == EntryKind::Result
            && entry
                .call_id
                .as_deref()
                .is_some_and(|call| cleared.contains(call))
        {
            continue;
        }
        visible.push(place);
    }
    visible.reverse();
    visible
}

/// The two halves of a context difference between two places.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ContextDifference {
    /// In context at the earlier place and not at the later one.
    pub left: Vec<CompositionPlace>,
    /// In context at the later place and not at the earlier one.
    pub entered: Vec<CompositionPlace>,
}

pub fn context_difference(earlier: &ModelContext, later: &ModelContext) -> ContextDifference {
    let later_set: std::collections::HashSet<_> = later.members.iter().collect();
    let earlier_set: std::collections::HashSet<_> = earlier.members.iter().collect();
    ContextDifference {
        left: earlier
            .members
            .iter()
            .filter(|place| !later_set.contains(place))
            .copied()
            .collect(),
        entered: later
            .members
            .iter()
            .filter(|place| !earlier_set.contains(place))
            .copied()
            .collect(),
    }
}

/// The context meter of a model message: the provider-reported input of the
/// response, or else the estimate of what was in context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextMeter {
    Reported(u64),
    Estimated(u64),
    Unknown,
}

/// Messages a session's files state that other sessions show and that no
/// recorded copy or link brings into this one: how many each of them shows,
/// most first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShownElsewhere(pub Vec<(SessionId, u64)>);

impl ShownElsewhere {
    /// Sessions the sentence names; it counts the rest.
    const NAMED: usize = 8;

    /// The sentence a reading and a brief say it with; none when nothing is
    /// shown elsewhere.
    #[must_use]
    pub fn sentence(&self) -> Option<String> {
        let total: u64 = self.0.iter().map(|(_, messages)| messages).sum();
        let are = if total == 1 { "is" } else { "are" };
        let said = format!("{total} of its messages {are} shown in");
        match self.0.as_slice() {
            [] => None,
            [(session, _)] => Some(format!("{said} session {session}")),
            several => {
                let named: Vec<_> = several
                    .iter()
                    .take(Self::NAMED)
                    .map(|(session, messages)| format!("{session} ({messages})"))
                    .collect();
                let rest = several.len() - named.len();
                let more = if rest == 0 {
                    String::new()
                } else {
                    format!(" and {rest} more")
                };
                Some(format!(
                    "{said} {} other sessions: {}{more}",
                    several.len(),
                    named.join(", ")
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests;
