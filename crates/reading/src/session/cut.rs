//! Bind the indexed transcript walk to the shared pager. A layout item can
//! cite a different source than the entry that owns its place in the walk.
use super::bind::seen_marks;
use super::entries::PageEntry;
use super::{SessionReading, still_wanted};
use crate::{
    Error, ReadRequest, ReadServices,
    rows::{Places, Step},
};
use polylogue_model::read::*;
use polylogue_render::pager::{Frame, PageBuilder, PagerPush};
use polylogue_store::Reader;
use polylogue_store::read::limit::ReadLimit;
use std::sync::Arc;

fn record(entry: &PageEntry) -> ReadRecordLocator {
    ReadRecordLocator {
        kind: match entry.entry.key {
            EntryKey::Message { .. } => ReadRecordKind::Message,
            EntryKey::Event { .. } => ReadRecordKind::Event,
        },
        ordinal: entry.seq as u64,
    }
}

fn opening(index: usize) -> ReadRecordLocator {
    ReadRecordLocator {
        kind: ReadRecordKind::Presentation,
        ordinal: index as u64,
    }
}

impl SessionReading {
    fn position(&self, entry: &PageEntry) -> PagePosition {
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

    fn locate(
        &self,
        reader: &Reader<'_>,
        owner: &polylogue_model::SessionId,
        occurrence: u64,
        key: &EntryKey,
    ) -> Result<(usize, usize), Error> {
        let mut remaining = occurrence;
        for (at, part) in self.composed.parts.iter().enumerate() {
            if &part.session == owner
                && let Some(seq) = reader.item_place(self.composed.indexes[at].pk, key)?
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

    /// Offer the reading to a page in either direction, from `within` it
    /// when the page resumes there; false once the page is full. A reading
    /// of one session and each row of several are placed by this one walk.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn place(
        &self,
        reader: &Reader<'_>,
        services: &impl ReadServices,
        operation: &crate::operation::Context,
        shown: &super::ShownEntries<'_, '_>,
        (within, direction): (Option<&PagePosition>, ReadDirection),
        pager: &mut PageBuilder,
        places: &mut Places,
    ) -> Result<bool, Error> {
        let backwards = direction == ReadDirection::Before;
        let mut from = if backwards {
            (usize::MAX, usize::MAX)
        } else {
            shown.start()
        };
        let mut lead = 0..self.opening_len();
        match within {
            None => (),
            Some(PagePosition::Opening { place }) => {
                let at = place.selection.record.ordinal as usize;
                if at >= lead.end
                    || opening(at) != place.selection.record
                    || direction == ReadDirection::Past
                {
                    return Err(Error::stale_cursor("the opening line no longer exists"));
                }
                if backwards {
                    // Every transcript entry follows the opening card.
                    from = shown.start();
                    lead.end = at + 1;
                } else {
                    lead.start = at;
                }
            }
            Some(PagePosition::Entry {
                owner,
                occurrence,
                key,
                inside,
            }) => {
                from = self.locate(reader, owner, *occurrence, key)?;
                if !backwards {
                    lead.end = 0;
                }
                if inside.is_some()
                    && shown
                        .first_at(from)?
                        .is_none_or(|entry| entry.place() != from)
                {
                    return Err(Error::stale_cursor("the entry is no longer shown"));
                }
                if direction == ReadDirection::Past || (backwards && inside.is_some()) {
                    from = shown.past(from);
                }
            }
            Some(_) => {
                return Err(Error::invalid_query(
                    "the cursor does not name a transcript entry",
                ));
            }
        }
        let open = |pager: &mut PageBuilder, places: &mut Places| {
            let mut lines = lead.clone();
            while let Some(i) = if backwards {
                lines.next_back()
            } else {
                lines.next()
            } {
                let at = places.at(0, opening(i));
                places.steps.push(Step {
                    at,
                    entry: None,
                    payload: false,
                    position: PagePosition::Opening {
                        place: ItemPlace::start(at),
                    },
                });
                if pager.push_entry(at, None, vec![self.opening_item(reader, i)?])?
                    == PagerPush::Full
                {
                    return Ok::<_, Error>(false);
                }
            }
            Ok(true)
        };
        if !backwards && !open(pager, places)? {
            return Ok(false);
        }
        let mut cache = None;
        let mut keep = true;
        let visit = |entry: &PageEntry| {
            still_wanted(reader)?;
            let at = places.at(entry.part as u64, record(entry));
            places.steps.push(Step {
                at,
                entry: Some(entry.clone()),
                payload: false,
                position: self.position(entry),
            });
            let cost = shown.cost(&entry.entry);
            keep = pager.accepts_entry(at, cost);
            if keep {
                let laid =
                    self.lay_out(reader, services, shown, entry, operation, &mut cache, false)?;
                if let Some(step) = places.steps.last_mut() {
                    step.payload = laid.has_payload;
                }
                keep = pager.push_entry(at, Some(cost), laid.items)? != PagerPush::Full;
            }
            Ok(keep)
        };
        if backwards {
            shown.walk_back(from, visit)?;
            Ok(keep && open(pager, places)?)
        } else {
            shown.walk(from, visit)?;
            Ok(keep)
        }
    }
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    original: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    reading: &SessionReading,
    header: ReadHeader,
    (opened, key): (Option<&PageCursor>, &CursorSeal),
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>), Error> {
    ReadLimit::set_stage("read message selection");
    let (format, limits, digest) = crate::page_terms(original);
    let request = &reading.request;
    let continuation = &reading.continuation;
    let composed = &reading.composed;
    let versions = reading.versions(reader)?;
    if opened.is_some_and(|opened| opened.rewritten(&versions)) {
        return Err(Error::stale_cursor(
            "this session or one of its linked sessions changed since this page was issued",
        ));
    }
    still_wanted(reader)?;
    let shown = reading.shown(reader)?;
    let direction = opened.map_or(ReadDirection::After, |cursor| cursor.direction);
    let backwards = direction == ReadDirection::Before;
    let snapshot = ReadPageSnapshot {
        selection: SelectionKey::address(&reading.addressed).map_err(Error::internal)?,
        execution: None,
        ran_at: operation.invocation().at,
        read_position: reader.read_position()?,
        missing: ReadLimit::during_stage("read coverage", || services.missing(reader))?,
        incomplete: Vec::new(),
    };
    let mut pager = PageBuilder::new(
        Frame {
            format,
            header,
            snapshot,
        },
        limits,
        direction,
        opened.and_then(|cursor| cursor.position.inside()),
        ReadFraming::Address {
            reference: original.target.clone(),
        },
    )?;
    let mut places = Places::default();
    reading.place(
        reader,
        services,
        operation,
        &shown,
        (opened.map(|cursor| &cursor.position), direction),
        &mut pager,
        &mut places,
    )?;
    still_wanted(reader)?;
    let call = |position, direction| {
        let cursor = PageCursor {
            session_read: reading.accepted_start().cloned(),
            target: continuation.target.clone(),
            digest: digest.clone(),
            alternates: request.alternates.clone(),
            versions,
            position,
            direction,
        };
        crate::next_call(services, continuation, cursor.seal(key), operation)
    };
    let entry_at = |place: ItemPlace| places.step(&place).and_then(|step| step.entry.as_ref());
    let position = |place| {
        places
            .within(&place)
            .expect("a packed item came from the indexed walk")
    };
    let referenced_by = crate::layout_facts::backlinks(
        reader,
        Some(&reading.addressed),
        &request.options,
        operation,
    )?;
    // Several fragment candidates can share a single indexed lower bound.
    let mut ranked = None;
    let (page, interval) = pager.finish_with(|interval| {
        still_wanted(reader)?;
        let start = match interval.first {
            Some(first) => match entry_at(first) {
                Some(entry) => {
                    if let Some((place, rank)) = ranked
                        && place == entry.place()
                    {
                        rank
                    } else {
                        let rank = shown.position(entry.place())?;
                        ranked = Some((entry.place(), rank));
                        rank
                    }
                }
                None => 0,
            },
            None => shown.len(),
        };
        let has_previous = |first: &ItemPlace| {
            first.item != 0
                || first.character != 0
                || if first.selection.record.kind == ReadRecordKind::Presentation {
                    first.selection.record.ordinal > 0
                } else {
                    start > 0 || !reading.lead.is_empty()
                }
        };
        let previous = interval
            .first
            .filter(has_previous)
            .map(|p| call(position(p), ReadDirection::Before))
            .transpose()?;
        let next = if backwards {
            opened.map(|cursor| cursor.position.clone())
        } else {
            interval.more.map(position)
        }
        .map(|p| call(p, ReadDirection::After))
        .transpose()?;
        let follow = if next.is_none() {
            interval
                .last
                .and_then(|place| places.step(&place))
                .filter(|step| step.entry.is_some())
                .map(|step| call(step.position.clone(), ReadDirection::Past))
                .transpose()?
        } else {
            None
        };
        Ok::<_, Error>(ReadFooter {
            referenced_by: referenced_by.clone(),
            previous,
            next,
            follow,
            // Use the surviving indexed placement, including after a
            // backward cut. Opening lines and events have no message anchor.
            place: opened
                .and(interval.first)
                .and_then(entry_at)
                .and_then(|entry| entry.entry.key.message().cloned()),
            position: Some(start),
            count: ValueState::known(shown.len()),
            ..ReadFooter::default()
        })
    })?;
    // Only entries with a surviving payload that reaches their upper edge
    // are eligible for a display acknowledgement. A forward suffix can
    // complete an entry. A backward prefix ending inside it cannot.
    let mut entries: Vec<PageEntry> = places
        .steps
        .iter()
        .filter(|step| step.payload && interval.completed.contains(&step.at))
        .filter_map(|step| step.entry.clone())
        .collect();
    if backwards {
        entries.reverse();
    }
    let marks = seen_marks(
        reader,
        composed,
        request,
        &entries,
        &page.snapshot.read_position,
    )?;
    still_wanted(reader)?;
    Ok((page, marks))
}
