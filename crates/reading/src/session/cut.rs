//! Cutting a composed reading into a page: the entries a cursor starts at,
//! as many whole entries as the budget and transfer size hold, fragments of
//! an entry too large for a page alone, and the continuations in the
//! footer.
use super::bind::{seen_marks, session_read};
use super::entries::PageEntry;
use super::{SessionReading, still_wanted};
use crate::{Error, ReadRequest, ReadServices};
use polylogue_model::read::*;
use polylogue_store::Reader;
use polylogue_store::read::limit::ReadLimit;
use std::sync::Arc;

/// The page of `reading` its cursor names, or its first page.
pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    original: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    reading: &SessionReading,
    (opened, key): (Option<&PageCursor>, &CursorSeal),
    room: usize,
) -> Result<(ReadPage, Vec<polylogue_model::user::SeenMark>), Error> {
    ReadLimit::set_stage("read message selection");
    let (format, limits, digest) = crate::page_terms(original);
    let byte_bound = limits.bytes.get() as u64;
    let target = &original.target;
    let request = &reading.request;
    let continuation = &reading.continuation;
    let composed = &reading.composed;
    let versions = PageCursor::version(&composed.versions(reader)?);
    if let Some(opened) = opened
        && opened.rewritten(&versions)
    {
        return Err(Error::stale_cursor(
            "this session or one of its linked sessions changed since this page was issued",
        ));
    }
    still_wanted(reader)?;
    let shown = reading.shown(reader)?;
    still_wanted(reader)?;
    // Where a key sits in the reading: the first part that holds it.
    let locate = |key: &EntryKey| -> Result<Option<(usize, usize)>, Error> {
        for (at, (part, index)) in composed.parts.iter().zip(&composed.indexes).enumerate() {
            if let Some(seq) = reader.item_place(index.pk, key)?
                && (part.start..part.end).contains(&(seq as usize))
            {
                return Ok(Some((at, seq as usize)));
            }
        }
        Ok(None)
    };
    let lead = &reading.lead;
    let tokens = limits.tokens.get();
    let items = limits.items.get();
    let (page_entries, next_entry): (Vec<PageEntry>, Option<PageEntry>) = match opened {
        // The first page's lead lines spend its budget first; when they
        // use all of it, the page is those lines alone.
        None => {
            let lead_tokens: u64 = lead
                .iter()
                .map(|item| {
                    serde_json::to_string(item).map_or(0, |text| estimate_tokens(&text) as u64)
                })
                .sum();
            if lead_tokens >= tokens || lead.len() >= items {
                (Vec::new(), shown.first_at(shown.start())?)
            } else {
                let page =
                    shown.page_after(shown.start(), tokens - lead_tokens, items - lead.len())?;
                (page.entries, page.next)
            }
        }
        Some(opened) => {
            let PagePosition::Entry { key, inside } = &opened.position else {
                return Err(Error::invalid_query(
                    "the cursor names a row position, not a session entry",
                ));
            };
            let place = locate(key)?.ok_or_else(|| {
                Error::stale_cursor(
                    "the message or event this page continues from is no longer in the reading",
                )
            })?;
            let after = (place.0, place.1 + 1);
            match opened.direction {
                // The rest of an entry too large for one page is a page of
                // its own.
                ReadDirection::After if inside.is_some() => {
                    let entry = shown
                        .first_at(place)?
                        .filter(|entry| entry.place() == place)
                        .ok_or_else(|| {
                            Error::stale_cursor("the message or event this page continues from is no longer shown by these options")
                        })?;
                    (vec![entry], shown.first_at(after)?)
                }
                ReadDirection::After => {
                    let page = shown.page_after(place, tokens, items)?;
                    (page.entries, page.next)
                }
                // The page before a page that starts inside an entry ends
                // with that entry's start, up to where the later page begins.
                ReadDirection::Before if inside.is_some() => {
                    let entry = shown
                        .first_at(place)?
                        .filter(|entry| entry.place() == place)
                        .ok_or_else(|| {
                            Error::stale_cursor("the message or event this page continues from is no longer shown by these options")
                        })?;
                    let mut entries = shown.page_before(place, tokens, items)?;
                    entries.push(entry.clone());
                    (entries, Some(entry))
                }
                ReadDirection::Before => (
                    shown.page_before(place, tokens, items)?,
                    shown.first_at(place)?,
                ),
                ReadDirection::Past => {
                    let page = shown.page_after(after, tokens, items)?;
                    (page.entries, page.next)
                }
            }
        }
    };
    still_wanted(reader)?;
    let start = match page_entries.first().or(next_entry.as_ref()) {
        Some(first) => shown.position(first.place())?,
        None => shown.len(),
    };
    let header = reading.header.clone();
    let mut items_out: Vec<ReadItem> = Vec::new();
    // Lead lines open the reading: on its first page, and on a backward
    // page that reaches the start; never again after a lead-only page.
    let continues_forward = opened.is_some_and(|opened| {
        matches!(opened.direction, ReadDirection::After | ReadDirection::Past)
    });
    // A forward page at the start that left out the lead lines has them
    // on the page before it.
    let lead_before = start == 0 && continues_forward;
    let mut lead_reserved = 0;
    if start == 0 && !continues_forward {
        items_out.extend(lead.iter().cloned());
        lead_reserved = lead.len();
    }
    let mut cache = None;
    let mut laid = reading
        .lay_out(
            reader,
            services,
            &shown,
            &page_entries,
            operation.invocation().at,
            &mut cache,
            false,
        )?
        .items;
    // The transfer bound: what one page may carry, whatever the budget.
    let used = serde_json::to_vec(&header)
        .map(|bytes| bytes.len())
        .unwrap_or(0)
        + items_out
            .iter()
            .map(|item| serde_json::to_vec(item).map_or(0, |bytes| bytes.len()))
            .sum::<usize>();
    if request.options.view == View::Raw && used >= room {
        return Err(polylogue_model::Reason::BudgetBelowFraming {}.into());
    }
    let sizes: Vec<usize> = laid
        .iter()
        .map(|items| {
            items
                .iter()
                .map(|item| serde_json::to_vec(item).map_or(0, |bytes| bytes.len()))
                .sum()
        })
        .collect();
    // A backward page keeps the entries next to its cursor, at least one,
    // and gives up its first ones. A forward page takes the whole entries
    // that fit the transfer and cuts the first one that does not into the
    // room left, so a long message starts on the page it reaches.
    let backward = opened.is_some_and(|opened| opened.direction == ReadDirection::Before);
    let inside = opened.and_then(|opened| match &opened.position {
        PagePosition::Entry { inside, .. } => *inside,
        _ => None,
    });
    let mut filled = used;
    // A backward page that ends inside its last entry: that entry's items up
    // to the place the later page starts, then the whole entries before it
    // that fit.
    let mut ends_inside = Vec::new();
    let mut starts_inside = None;
    if let (true, Some(place), Some(last)) = (backward, inside, page_entries.last()) {
        let kind = match last.entry.key {
            EntryKey::Message { .. } => ReadRecordKind::Message,
            EntryKey::Event { .. } => ReadRecordKind::Event,
        };
        let items = laid.pop().expect("the entry the backward page ends in");
        (ends_inside, starts_inside) = items_before(
            items,
            place,
            target,
            kind,
            room.saturating_sub(used),
            tokens,
        )?;
        filled += ends_inside
            .iter()
            .map(|item| serde_json::to_vec(item).map_or(0, |bytes| bytes.len()))
            .sum::<usize>();
    }
    let (whole, cut) = if starts_inside.is_some() {
        (laid.len()..laid.len(), None)
    } else if backward {
        let mut count = 0;
        for index in (0..laid.len()).rev() {
            if count > 0 && filled + sizes[index] > room {
                break;
            }
            filled += sizes[index];
            count += 1;
        }
        let keep = laid.len() - count..laid.len();
        if count == 1 && filled > room {
            filled = used;
            (keep.start..keep.start, Some(keep.start))
        } else {
            (keep, None)
        }
    } else if inside.is_some() {
        (0..0, Some(0))
    } else {
        let mut count = 0;
        while count < laid.len() && filled + sizes[count] <= room {
            filled += sizes[count];
            count += 1;
        }
        (0..count, (count < laid.len()).then_some(count))
    };
    for offset in whole.clone() {
        items_out.append(&mut laid[offset]);
    }
    let mut unfinished = None;
    let mut cut_ended = None;
    let mut kept_end = whole.end;
    if let (Some(place), Some(last)) = (inside.filter(|_| backward), page_entries.last()) {
        items_out.append(&mut ends_inside);
        kept_end = page_entries.len();
        unfinished = Some((last.entry.key.clone(), place));
    }
    if let Some(offset) = cut {
        let entry = &page_entries[offset];
        let kind = match entry.entry.key {
            EntryKey::Message { .. } => ReadRecordKind::Message,
            EntryKey::Event { .. } => ReadRecordKind::Event,
        };
        let outcome = fragments(
            std::mem::take(&mut laid[offset]),
            inside,
            Cutting {
                target,
                kind,
                room: room.saturating_sub(filled),
                tokens,
                bound: PageEnd::Bytes { limit: byte_bound },
                token_bound: PageEnd::Tokens { limit: tokens },
                force: whole.is_empty(),
            },
            &mut items_out,
        )?;
        if outcome.placed {
            kept_end = offset + 1;
            cut_ended = outcome.ended;
            unfinished = outcome.next.map(|place| (entry.entry.key.clone(), place));
        }
    }
    let keep = whole.start..kept_end.max(whole.start);
    let start = start + keep.start as u64;
    // A backward page that gave up its first entries does not reach the
    // start, so the lead lines its room was reserved for are not on it.
    if start > 0 && lead_reserved > 0 {
        items_out.drain(..lead_reserved);
    }
    let kept = &page_entries[keep.clone()];
    // The entry after the page: the first one left out, or the one after
    // every entry read.
    let after_page = page_entries.get(keep.end).or(next_entry.as_ref());
    let call = |entry: &PageEntry, direction: ReadDirection| -> Result<ReadyCall, Error> {
        let next = PageCursor {
            session_read: session_read(request).cloned(),
            target: continuation.target.clone(),
            digest: digest.clone(),
            alternates: request.alternates.clone(),
            versions,
            position: PagePosition::Entry {
                key: entry.entry.key.clone(),
                inside: None,
            },
            direction,
        };
        crate::next_call(
            services,
            continuation,
            next.seal(key),
            crate::deadline(operation),
        )
    };
    let positions = reader.read_position()?;
    let marks = seen_marks(
        reader,
        composed,
        request,
        kept,
        unfinished.as_ref().map(|(key, _)| key),
        &positions,
    )?;
    // What ended a forward page that has a next one.
    let ended_by = if backward {
        None
    } else if unfinished.is_some() {
        cut_ended
    } else if keep.end < page_entries.len() {
        Some(PageEnd::Bytes { limit: byte_bound })
    } else if next_entry.is_some() {
        Some(
            if page_entries.len() + if opened.is_none() { lead.len() } else { 0 } >= items {
                PageEnd::Items {
                    limit: items as u64,
                }
            } else {
                PageEnd::Tokens { limit: tokens }
            },
        )
    } else {
        None
    };
    let finished = unfinished.is_none();
    let next = match unfinished {
        Some((entry_key, place)) => {
            let cursor = PageCursor {
                session_read: session_read(request).cloned(),
                target: continuation.target.clone(),
                digest: digest.clone(),
                alternates: request.alternates.clone(),
                versions,
                position: PagePosition::Entry {
                    key: entry_key,
                    inside: Some(place),
                },
                direction: ReadDirection::After,
            };
            Some(crate::next_call(
                services,
                continuation,
                cursor.seal(key),
                crate::deadline(operation),
            )?)
        }
        None => after_page
            .map(|entry| call(entry, ReadDirection::After))
            .transpose()?,
    };
    let first = kept.first().or(after_page);
    let footer = ReadFooter {
        estimator: Some(TOKEN_ESTIMATOR.into()),
        follow: match (finished && after_page.is_none(), kept.last()) {
            (true, Some(last)) => Some(call(last, ReadDirection::Past)?),
            _ => None,
        },
        next,
        previous: match (first, inside.filter(|_| !backward).or(starts_inside)) {
            // A page that starts inside an entry: the page before ends there.
            (Some(first), Some(place)) => Some(crate::next_call(
                services,
                continuation,
                PageCursor {
                    session_read: session_read(request).cloned(),
                    target: continuation.target.clone(),
                    digest: digest.clone(),
                    alternates: request.alternates.clone(),
                    versions,
                    position: PagePosition::Entry {
                        key: first.entry.key.clone(),
                        inside: Some(place),
                    },
                    direction: ReadDirection::Before,
                }
                .seal(key),
                crate::deadline(operation),
            )?),
            (Some(first), None) if start > 0 || lead_before => {
                Some(call(first, ReadDirection::Before)?)
            }
            _ => None,
        },
        shown: items_out.len() as u64,
        position: Some(start),
        count: ValueState::known(shown.len()),
        ended_by,
        ..ReadFooter::default()
    };
    let snapshot = ReadPageSnapshot {
        query: target.clone(),
        ran_at: operation.invocation().at,
        read_position: positions,
        missing: ReadLimit::during_stage("read coverage", || services.missing(reader))?,
        incomplete: Vec::new(),
    };
    Ok((
        ReadPage {
            format,
            snapshot,
            document: ReadDocument {
                header,
                items: items_out,
                footer,
            },
        },
        marks,
    ))
}

/// How one entry is cut into what is left of a page.
struct Cutting<'a> {
    target: &'a str,
    kind: ReadRecordKind,
    /// Bytes left on the page.
    room: usize,
    tokens: u64,
    /// The page's transfer bound and token budget, named when one ends it.
    bound: PageEnd,
    token_bound: PageEnd,
    /// Nothing else is on the page: place at least one character.
    force: bool,
}

/// What [`fragments`] placed of an entry.
struct EntryPlacement {
    /// Whether any of the entry is on the page.
    placed: bool,
    /// Where the next page continues inside the entry, when it is not
    /// finished.
    next: Option<ItemPlace>,
    /// The bound that stopped it, when it is not finished.
    ended: Option<PageEnd>,
}

/// The items of one entry as whole items while they fit, starting at `from`
/// when the page continues inside the entry, then the first item that does
/// not fit cut into the room left. A text item is cut in its text, as
/// `TextPiece` items whose positions say how many characters came before and
/// follow; any other item into fragments of its JSON encoding, whose
/// concatenation gives back the encoding.
fn fragments(
    items: Vec<ReadItem>,
    from: Option<ItemPlace>,
    cutting: Cutting<'_>,
    out: &mut Vec<ReadItem>,
) -> Result<EntryPlacement, Error> {
    let Cutting {
        target,
        kind,
        room,
        tokens,
        bound,
        token_bound,
        force,
    } = cutting;
    let first = from.map_or(0, |place| place.item as usize);
    if first >= items.len() && !items.is_empty() {
        return Err(Error::stale_cursor(
            "the part this page continues from is no longer in its message or event",
        ));
    }
    let size = |item: &ReadItem| -> Result<usize, Error> {
        Ok(polylogue_render::json_bytes(item)
            .map_err(Error::internal)?
            .len())
    };
    let mut used = 0;
    let mut placed = false;
    for (index, item) in items.into_iter().enumerate().skip(first) {
        let encoded = polylogue_render::json_bytes(&item).map_err(Error::internal)?;
        let encoded = String::from_utf8(encoded).map_err(Error::internal)?;
        let item_hash = polylogue_model::BlobHash::of(encoded.as_bytes());
        let place = |character: usize| ItemPlace {
            selection: SelectionLocator {
                row: 0,
                record: ReadRecordLocator { kind, ordinal: 0 },
            },
            item: index as u64,
            character: character as u64,
            item_hash,
        };
        let start = match from {
            Some(from) if index == first => {
                if from.item_hash != item_hash {
                    return Err(Error::stale_cursor(
                        "the part this page continues from changed since this page was issued",
                    ));
                }
                from.character as usize
            }
            _ => 0,
        };
        if start == 0 && used + encoded.len() <= room {
            used += encoded.len();
            placed = true;
            out.push(item);
            continue;
        }
        // The text cut, or the encoding cut, and the items around it.
        let (text, text_cut) = match &item.kind {
            ItemKind::Text { text } => (text.as_str(), true),
            _ => (encoded.as_str(), false),
        };
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(text.len()))
            .collect();
        let total = boundaries.len() - 1;
        if start >= total && total > 0 {
            return Err(Error::stale_cursor(
                "the part this page continues from is shorter than when this page was issued",
            ));
        }
        let lines = text_cut.then(|| super::markdown::Lines::of(text));
        let opens_inside = lines
            .as_ref()
            .and_then(|lines| lines.opening(text, boundaries[start.min(total)]))
            .map(str::to_owned);
        let make = |until: usize| -> ReadItem {
            let piece: String = text[boundaries[start]..boundaries[until]].into();
            if text_cut {
                ReadItem {
                    source: item.source.clone(),
                    kind: ItemKind::TextPiece {
                        text: piece,
                        position: place(start),
                        until: until as u64,
                        total: total as u64,
                        opens_inside: opens_inside.clone(),
                    },
                }
            } else {
                // A fragment is sourced at the reading, as the row pager's
                // are; its position names the item.
                ReadItem {
                    source: Source::record(target),
                    kind: ItemKind::Fragment {
                        text: piece,
                        position: place(start),
                        until: until as u64,
                        total: total as u64,
                    },
                }
            }
        };
        let fits = |until: usize| -> Result<bool, Error> {
            let bytes = used + size(&make(until))?;
            let payload = &text[boundaries[start]..boundaries[until]];
            Ok(bytes <= room && estimate_tokens(payload) as u64 <= tokens)
        };
        if (total == 0 || !fits(start + 1)?) && (placed || !force) {
            // Not even one character fits beside what the page holds.
            return Ok(EntryPlacement {
                placed,
                next: Some(place(start)),
                ended: Some(bound),
            });
        }
        // At least one character, so every page moves forward.
        let (mut low, mut high) = (start + 1, total.max(start + 1));
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if fits(middle)? {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        let low = low.min(total);
        // A piece that leaves text for the next page ends before a line
        // (markdown::Lines) when one starts in its second half, so a page
        // gives up at most half its room to keep a construct whole.
        let low = match &lines {
            Some(lines) if low < total => lines
                .end_before(boundaries[start + (low - start) / 2], boundaries[low])
                .and_then(|byte| boundaries.binary_search(&byte).ok())
                .unwrap_or(low),
            _ => low,
        };
        let made = make(low);
        used += size(&made)?;
        out.push(made);
        placed = true;
        if low < total {
            let ended = if estimate_tokens(&text[boundaries[start]..boundaries[low.min(total)]])
                as u64
                >= tokens
            {
                token_bound
            } else {
                bound
            };
            return Ok(EntryPlacement {
                placed,
                next: Some(place(low)),
                ended: Some(ended),
            });
        }
    }
    Ok(EntryPlacement {
        placed,
        next: None,
        ended: None,
    })
}

/// The items of an entry before `place`, as much as `room` bytes and
/// `tokens` hold: its
/// whole items before the place's item, then that item up to the place's
/// character, cut as the forward page that starts there cut it. When the
/// room holds only the end of that, it is the last part of the item up to the
/// place, and the place it starts at is returned for the page before.
fn items_before(
    items: Vec<ReadItem>,
    place: ItemPlace,
    target: &str,
    kind: ReadRecordKind,
    room: usize,
    tokens: u64,
) -> Result<(Vec<ReadItem>, Option<ItemPlace>), Error> {
    let at = place.item as usize;
    if at >= items.len() {
        return Err(Error::stale_cursor(
            "the part this page continues from is no longer in its message or event",
        ));
    }
    let size = |item: &ReadItem| -> Result<usize, Error> {
        Ok(polylogue_render::json_bytes(item)
            .map_err(Error::internal)?
            .len())
    };
    let mut items = items;
    items.truncate(at + 1);
    let item = items.pop().expect("the place's item");
    let encoded = polylogue_render::json_bytes(&item).map_err(Error::internal)?;
    let encoded = String::from_utf8(encoded).map_err(Error::internal)?;
    let item_hash = polylogue_model::BlobHash::of(encoded.as_bytes());
    if item_hash != place.item_hash {
        return Err(Error::stale_cursor(
            "the part this page continues from changed since this page was issued",
        ));
    }
    let until = place.character as usize;
    let (text, text_cut) = match &item.kind {
        ItemKind::Text { text } => (text.as_str(), true),
        _ => (encoded.as_str(), false),
    };
    let boundaries: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .chain(std::iter::once(text.len()))
        .collect();
    let total = boundaries.len() - 1;
    if until > total {
        return Err(Error::stale_cursor(
            "the part this page continues from is shorter than when this page was issued",
        ));
    }
    let lines = text_cut.then(|| super::markdown::Lines::of(text));
    let piece = |from: usize| -> ReadItem {
        let position = ItemPlace {
            selection: SelectionLocator {
                row: 0,
                record: ReadRecordLocator { kind, ordinal: 0 },
            },
            item: at as u64,
            character: from as u64,
            item_hash,
        };
        let opens_inside = lines
            .as_ref()
            .and_then(|lines| lines.opening(text, boundaries[from]))
            .map(str::to_owned);
        let text = text[boundaries[from]..boundaries[until]].to_owned();
        if text_cut {
            ReadItem {
                source: item.source.clone(),
                kind: ItemKind::TextPiece {
                    text,
                    position,
                    until: until as u64,
                    total: total as u64,
                    opens_inside,
                },
            }
        } else {
            ReadItem {
                source: Source::record(target),
                kind: ItemKind::Fragment {
                    text,
                    position,
                    until: until as u64,
                    total: total as u64,
                },
            }
        }
    };
    if until == 0 {
        return Ok((items, None));
    }
    // The longest piece ending at the place that fits, at least one character.
    let (mut low, mut high) = (0, until - 1);
    while low < high {
        let middle = low + (high - low) / 2;
        let payload = &text[boundaries[middle]..boundaries[until]];
        if size(&piece(middle))? <= room && estimate_tokens(payload) as u64 <= tokens {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    // A piece that starts inside the text starts at a line
    // (markdown::Lines) when one starts in its first half and the piece
    // from there fits with the lines it then opens inside.
    let from = match &lines {
        Some(lines) if low > 0 => lines
            .start_after(boundaries[low], boundaries[low + (until - low) / 2])
            .and_then(|byte| boundaries.binary_search(&byte).ok())
            .filter(|from| size(&piece(*from)).is_ok_and(|bytes| bytes <= room))
            .unwrap_or(low),
        _ => low,
    };
    if from > 0 {
        let start = ItemPlace {
            selection: SelectionLocator {
                row: 0,
                record: ReadRecordLocator { kind, ordinal: 0 },
            },
            item: at as u64,
            character: from as u64,
            item_hash,
        };
        return Ok((vec![piece(from)], Some(start)));
    }
    // The whole items before it in the entry: the forward page held them
    // beside the start of the cut item.
    let mut before = items;
    before.push(piece(0));
    Ok((before, None))
}
