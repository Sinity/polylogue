//! Bind the indexed transcript walk to the shared pager. A layout item can
//! cite a different source than the entry that owns its place in the walk.
use super::bind::{seen_marks, session_read};
use super::entries::PageEntry;
use super::{SessionReading, still_wanted};
use crate::{Error, ReadRequest, ReadServices};
use polylogue_model::read::*;
use polylogue_render::pager::{Frame, PageBuilder, PagerPush};
use polylogue_store::Reader;
use polylogue_store::read::limit::ReadLimit;
use std::sync::Arc;

fn locator(entry: &PageEntry) -> SelectionLocator {
    let kind = match entry.entry.key {
        EntryKey::Message { .. } => ReadRecordKind::Message,
        EntryKey::Event { .. } => ReadRecordKind::Event,
    };
    SelectionLocator {
        row: entry.part as u64,
        record: ReadRecordLocator {
            kind,
            ordinal: entry.seq as u64,
        },
    }
}

fn opening(index: usize) -> SelectionLocator {
    SelectionLocator {
        row: 0,
        record: ReadRecordLocator {
            kind: ReadRecordKind::Presentation,
            ordinal: index as u64,
        },
    }
}

impl SessionReading {
    fn position(&self, entry: &PageEntry, inside: Option<ItemPlace>) -> PagePosition {
        let owner = &self.composed.parts[entry.part].session;
        let occurrence = self.composed.parts[..entry.part]
            .iter()
            .filter(|part| &part.session == owner && (part.start..part.end).contains(&entry.seq))
            .count() as u64;
        PagePosition::Entry {
            owner: owner.clone(),
            occurrence,
            key: entry.entry.key.clone(),
            inside,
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
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    original: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    reading: &SessionReading,
    (opened, key): (Option<&PageCursor>, &CursorSeal),
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>), Error> {
    ReadLimit::set_stage("read message selection");
    let (format, limits, digest) = crate::page_terms(original);
    let request = &reading.request;
    let continuation = &reading.continuation;
    let composed = &reading.composed;
    let versions = PageCursor::version(&composed.versions(reader)?);
    if opened.is_some_and(|opened| opened.rewritten(&versions)) {
        return Err(Error::stale_cursor(
            "this session or one of its linked sessions changed since this page was issued",
        ));
    }
    still_wanted(reader)?;
    let shown = reading.shown(reader)?;
    let direction = opened.map_or(ReadDirection::After, |cursor| cursor.direction);
    let backwards = direction == ReadDirection::Before;
    let mut from = shown.start();
    let mut lead = 0..reading.lead.len();
    let mut inside = None;
    match opened.map(|cursor| &cursor.position) {
        None => (),
        Some(PagePosition::Opening { place }) => {
            let at = place.selection.record.ordinal as usize;
            if at >= reading.lead.len()
                || opening(at) != place.selection
                || direction == ReadDirection::Past
            {
                return Err(Error::stale_cursor("the opening line no longer exists"));
            }
            inside = Some(*place);
            if backwards {
                lead.end = at + 1;
            } else {
                lead.start = at;
            }
        }
        Some(PagePosition::Entry {
            owner,
            occurrence,
            key,
            inside: resume,
        }) => {
            from = reading.locate(reader, owner, *occurrence, key)?;
            if !backwards {
                lead.end = 0;
            }
            if let Some(place) = resume {
                let entry = shown
                    .first_at(from)?
                    .filter(|entry| entry.place() == from)
                    .ok_or_else(|| Error::stale_cursor("the entry is no longer shown"))?;
                // The sealed key and occurrence select the enclosing part.
                // Its transient vector index can change when another part grows.
                inside = Some(ItemPlace {
                    selection: locator(&entry),
                    ..*place
                });
            }
            if direction == ReadDirection::Past || (backwards && inside.is_some()) {
                from.1 += 1;
            }
        }
        _ => {
            return Err(Error::invalid_query(
                "the cursor does not name a transcript entry",
            ));
        }
    }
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
            header: reading.header.clone(),
            snapshot,
        },
        limits,
        direction,
        inside,
        ReadFraming::Address {
            reference: original.target.clone(),
        },
    )?;
    let opening_lines = |pager: &mut PageBuilder| -> Result<bool, Error> {
        let mut indices = lead.clone();
        while let Some(i) = if backwards {
            indices.next_back()
        } else {
            indices.next()
        } {
            if pager.push_entry(opening(i), None, vec![reading.lead[i].clone()])? == PagerPush::Full
            {
                return Ok(false);
            }
        }
        Ok(true)
    };
    let mut entries = Vec::new();
    let mut decorations_only = Vec::new();
    let mut after = None;
    let mut cache = None;
    if backwards || opening_lines(&mut pager)? {
        let mut stopped = false;
        let mut visit = |entry: &PageEntry| {
            still_wanted(reader)?;
            let cost = shown.cost(&entry.entry);
            if !pager.accepts_entry(cost) {
                after = Some(reading.position(entry, None));
                stopped = true;
                return Ok(false);
            }
            let laid = reading.lay_out(
                reader, services, &shown, entry, operation, &mut cache, false,
            )?;
            if !laid.items.is_empty() {
                if !laid.has_payload {
                    decorations_only.push(locator(entry));
                }
                entries.push(entry.clone());
            }
            stopped = pager.push_entry(locator(entry), Some(cost), laid.items)? == PagerPush::Full;
            Ok(!stopped)
        };
        if backwards {
            shown.walk_back(from, &mut visit)?;
            if !stopped {
                opening_lines(&mut pager)?;
            }
            entries.reverse();
        } else {
            shown.walk(from, visit)?;
        }
    }
    still_wanted(reader)?;
    let call = |position, direction| {
        let cursor = PageCursor {
            session_read: session_read(request).cloned(),
            target: continuation.target.clone(),
            digest: digest.clone(),
            alternates: request.alternates.clone(),
            versions,
            position,
            direction,
        };
        crate::next_call(services, continuation, cursor.seal(key), operation)
    };
    let entry_at = |place: ItemPlace| {
        entries
            .iter()
            .find(|entry| locator(entry) == place.selection)
    };
    let position = |place: ItemPlace| {
        if place.selection.record.kind == ReadRecordKind::Presentation {
            PagePosition::Opening { place }
        } else {
            let entry = entry_at(place).expect("a packed item came from the indexed walk");
            reading.position(
                entry,
                (place.item != 0 || place.character != 0).then_some(place),
            )
        }
    };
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
            interval.more.map(position).or_else(|| after.clone())
        }
        .map(|p| call(p, ReadDirection::After))
        .transpose()?;
        let follow = if next.is_none() {
            interval
                .last
                .and_then(entry_at)
                .map(|entry| call(reading.position(entry, None), ReadDirection::Past))
                .transpose()?
        } else {
            None
        };
        Ok::<_, Error>(ReadFooter {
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
    entries.retain(|entry| {
        interval.completed.contains(&locator(entry)) && !decorations_only.contains(&locator(entry))
    });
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
