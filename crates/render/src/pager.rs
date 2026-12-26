//! One page of a reading, built within a budget of bytes, tokens and items.
//! An item that cannot fit whole is cut at a character position, in its text
//! or in its JSON encoding, and the page records where the next one resumes.
//! A page is built forward from a position, or backward from the items before
//! one. The store finds the items for a position; the service seals positions
//! into the cursors callers hold.
use polylogue_model::{BlobHash, read::*};
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageError {
    MetadataTooLarge,
    InvalidPosition,
    ItemChanged,
    AlreadyFull,
    Serialization(String),
}
impl std::fmt::Display for PageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MetadataTooLarge => f.write_str("the page's header and footer exceed its budget"),
            Self::InvalidPosition => f.write_str("the page position is not in this reading"),
            Self::ItemChanged => f.write_str("the item at the page position changed"),
            Self::AlreadyFull => f.write_str("the page is already full"),
            Self::Serialization(error) => write!(f, "a page item could not be encoded: {error}"),
        }
    }
}
impl std::error::Error for PageError {}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagerPush {
    Accepted,
    Full,
}

mod markdown;
mod split;

use crate::encode::{json_bytes, json_size, piece_is_markdown};

pub struct Frame {
    pub format: Format,
    pub snapshot: ReadPageSnapshot,
    pub header: ReadHeader,
}

/// Positions in source coordinates, before local row numbering. The fixed
/// boundary comes from the seek. Only the other end moves when framing trims.
#[derive(Debug)]
pub struct Interval {
    pub first: Option<ItemPlace>,
    pub last: Option<ItemPlace>,
    pub more: Option<ItemPlace>,
    pub ended_by: Option<PageEnd>,
    /// Transcript entries with visible payload reaching their upper edge.
    pub completed: Vec<SelectionLocator>,
}

struct Placed {
    item: ReadItem,
    bytes: usize,
    lower: ItemPlace,
    tokens_before: u64,
    // A resumed item can be trimmed again if signing takes more space.
    resumed: Option<Slice>,
    // Pushed by `push_entry`.
    transcript: bool,
}

/// The uncut source of one candidate. Only the part within a page of the
/// anchored edge is searched. No per-character table of the source is built.
struct Slice {
    lower: ItemPlace,
    high: usize,
    total: usize,
    body: String,
    source: Source,
    text: bool,
    headings: Option<Headings>,
    tokens_before: u64,
}

/// What stands above a text piece that is not the item's whole content.
struct Headings {
    first: Box<ItemKind>,
    later: Box<ItemKind>,
}

/// The text of an item that is cut along it.
type Cut = (String, Option<Headings>);

impl Slice {
    fn new(
        source: Source,
        cut: Option<Cut>,
        encoded: Vec<u8>,
        mut lower: ItemPlace,
        pager: &PageBuilder,
        tokens_before: u64,
    ) -> Result<Self, PageError> {
        let text = cut.is_some();
        let (body, headings, source) = match cut {
            Some((text, headings)) => (text, headings, source),
            None => (
                String::from_utf8(encoded).expect("JSON is UTF-8"),
                None,
                pager.framing.source(),
            ),
        };
        let total = body.chars().count();
        let high = if pager.backwards {
            let end = pager.start.map_or(total as u64, |p| p.character);
            lower.character = 0;
            let Ok(end) = usize::try_from(end) else {
                return Err(PageError::InvalidPosition);
            };
            end
        } else {
            total
        };
        if high > total || lower.character >= high as u64 {
            return Err(if total == 0 && lower.character == 0 {
                PageError::MetadataTooLarge
            } else {
                PageError::InvalidPosition
            });
        }
        Ok(Self {
            lower,
            high,
            total,
            body,
            source,
            text,
            headings,
            tokens_before,
        })
    }

    fn len(&self) -> usize {
        self.high - self.lower.character as usize
    }

    fn window(&self, backwards: bool, bytes: usize) -> Window<'_> {
        let at = if backwards {
            self.high
        } else {
            self.lower.character as usize
        };
        let anchor = self
            .body
            .char_indices()
            .nth(at)
            .map_or(self.body.len(), |(at, _)| at);
        Window {
            slice: self,
            backwards,
            anchor,
            bytes,
            lines: self.text.then(|| {
                markdown::Lines::within(
                    &self.body,
                    if backwards {
                        anchor.saturating_sub(bytes)..anchor
                    } else {
                        anchor..anchor.saturating_add(bytes)
                    },
                )
            }),
        }
    }
}

struct Window<'a> {
    slice: &'a Slice,
    backwards: bool,
    anchor: usize,
    bytes: usize,
    lines: Option<markdown::Lines>,
}
impl Window<'_> {
    fn range(&self, keep: usize) -> std::ops::Range<usize> {
        let text = &self.slice.body;
        if self.backwards {
            let from = text[..self.anchor]
                .char_indices()
                .rev()
                .nth(keep - 1)
                .expect("validated range")
                .0;
            from..self.anchor
        } else {
            let end = text[self.anchor..]
                .char_indices()
                .nth(keep)
                .map_or(text.len(), |(i, _)| self.anchor + i);
            self.anchor..end
        }
    }

    fn preferred(&self, keep: usize) -> Option<usize> {
        let lines = self.lines.as_ref()?;
        if keep < 2 || keep == self.slice.len() {
            return None;
        }
        let range = self.range(keep);
        let middle = self.range(keep / 2);
        let body = &self.slice.body;
        if self.backwards {
            let at = lines.start_after(range.start, middle.start + 1)?;
            Some(body[at..range.end].chars().count())
        } else {
            let at = lines.end_before(middle.end, range.end)?;
            Some(body[range.start..at].chars().count())
        }
    }

    fn make(&self, keep: usize) -> Option<ReadItem> {
        let s = self.slice;
        let range = self.range(keep);
        if range.len() > self.bytes {
            return None;
        }
        let low = if self.backwards {
            s.high - keep
        } else {
            s.lower.character as usize
        };
        let position = ItemPlace {
            character: low as u64,
            ..s.lower
        };
        let until = (low + keep) as u64;
        let total = s.total as u64;
        let kind = if let Some(lines) = &self.lines {
            let above = s.headings.as_ref().map(|headings| &*headings.first);
            let opening = piece_is_markdown(above)
                .then(|| lines.opening(&s.body, range.start))
                .flatten();
            if opening.is_some_and(|opener| opener.len() > self.bytes - range.len()) {
                return None;
            }
            let opens_inside = opening.map(str::to_owned);
            ItemKind::TextPiece {
                text: s.body[range].into(),
                position,
                until,
                total,
                opens_inside,
                heading: s.headings.as_ref().map(|headings| {
                    if low == 0 {
                        headings.first.clone()
                    } else {
                        headings.later.clone()
                    }
                }),
            }
        } else {
            ItemKind::Fragment {
                text: s.body[range].into(),
                position,
                until,
                total,
            }
        };
        Some(ReadItem {
            source: s.source.clone(),
            kind,
        })
    }
}

pub struct PageBuilder {
    frame: Frame,
    framing: ReadFraming,
    budget: PageBudget,
    backwards: bool,
    /// Whether the item in hand is a transcript entry's. A joint reading
    /// holds both transcript entries and records.
    transcript: bool,
    origin: Option<ItemPlace>,
    start: Option<ItemPlace>,
    previous_input: Option<(SelectionLocator, u64)>,
    placed: Vec<Placed>,
    bytes: usize,
    tokens: u64,
    units: usize,
    pending: Option<Slice>,
    more: Option<ItemPlace>,
    ended_by: Option<PageEnd>,
}

impl PageBuilder {
    pub fn new(
        frame: Frame,
        budget: PageBudget,
        direction: ReadDirection,
        start: Option<ItemPlace>,
        framing: ReadFraming,
    ) -> Result<Self, PageError> {
        let bytes = json_size(&frame.header).map_err(serialization)?
            + json_size(&frame.snapshot).map_err(serialization)?;
        if bytes >= budget.bytes.get() {
            return Err(PageError::MetadataTooLarge);
        }
        Ok(Self {
            frame,
            budget,
            framing,
            backwards: direction == ReadDirection::Before,
            transcript: false,
            origin: start,
            start,
            previous_input: None,
            placed: Vec::new(),
            bytes,
            tokens: 0,
            units: 0,
            pending: None,
            more: None,
            ended_by: None,
        })
    }

    /// Whether a person reads the page, and not a JSON reader that joins the
    /// pieces of an item back into its encoding.
    fn prose(&self) -> bool {
        matches!(
            self.frame.format,
            Format::Terminal | Format::Markdown | Format::Html
        )
    }

    /// The text `item` is cut along; `None` when its encoding is cut. What
    /// stands above a first piece must leave most of a page for the text.
    /// The byte bound is the same on every page, so a position in the text
    /// keeps its meaning.
    fn cut(&self, item: &ReadItem) -> Result<Option<Cut>, PageError> {
        if let ItemKind::Text { text } = &item.kind {
            return Ok((self.transcript || self.prose()).then(|| (text.clone(), None)));
        }
        let Some(split) = self
            .prose()
            .then(|| split::split(&item.kind, self.frame.format))
            .flatten()
        else {
            return Ok(None);
        };
        let above = json_size(&split.first).map_err(serialization)?;
        Ok((above <= self.budget.bytes.get() / 3).then(|| {
            let headings = Headings {
                first: Box::new(split.first),
                later: Box::new(split.later),
            };
            (split.text, Some(headings))
        }))
    }

    /// Rows and slots defer an oversized item until it has a page of its own.
    pub fn push_at(
        &mut self,
        selection: SelectionLocator,
        ordinal: u64,
        item: ReadItem,
    ) -> Result<PagerPush, PageError> {
        if self.backwards
            && self.previous_input.is_some_and(|last| {
                backward_order(selection, ordinal) >= backward_order(last.0, last.1)
            })
        {
            return Err(PageError::InvalidPosition);
        }
        self.previous_input = Some((selection, ordinal));
        self.transcript = false;
        self.push(selection, ordinal, item, None, true)
    }

    /// Index costs can rule out a whole later entry without opening its body.
    /// The next page starts at the entry refused here.
    pub fn accepts_entry(&mut self, selection: SelectionLocator, cost: u64) -> bool {
        if self.placed.is_empty() {
            return true;
        }
        if self.units >= self.budget.items.get() {
            self.ended_by = Some(PageEnd::Items {
                limit: self.budget.items.get() as u64,
            });
        } else if self.budget.tokens == 0 || self.tokens.saturating_add(cost) > self.budget.tokens {
            self.ended_by = Some(self.token_end());
        } else if self.bytes >= self.budget.bytes.get() {
            self.ended_by = Some(self.byte_end());
        }
        if self.ended_by.is_some() {
            self.more = Some(ItemPlace::start(selection));
        }
        self.ended_by.is_none()
    }

    /// Visit one indexed transcript entry. Its token and item charge belongs
    /// to the group, even if decoration adds several presentation items.
    /// Opening lines have no index cost and are charged individually.
    pub fn push_entry(
        &mut self,
        selection: SelectionLocator,
        cost: Option<u64>,
        items: Vec<ReadItem>,
    ) -> Result<PagerPush, PageError> {
        self.transcript = true;
        if let Some(start) = self.start
            && (start.selection != selection || start.item >= items.len() as u64)
        {
            return Err(PageError::InvalidPosition);
        }
        let mut first = true;
        let mut items = items.into_iter().enumerate();
        while let Some((i, item)) = if self.backwards {
            items.next_back()
        } else {
            items.next()
        } {
            let i = i as u64;
            if self.start.is_some_and(|s| {
                if self.backwards {
                    i > s.item
                } else {
                    i < s.item
                }
            }) {
                continue;
            }
            let before = self.placed.len();
            if self.push(selection, i, item, cost, first)? == PagerPush::Full {
                return Ok(PagerPush::Full);
            }
            if self.placed.len() > before {
                first = false;
            }
        }
        Ok(PagerPush::Accepted)
    }

    fn push(
        &mut self,
        selection: SelectionLocator,
        ordinal: u64,
        item: ReadItem,
        cost: Option<u64>,
        first: bool,
    ) -> Result<PagerPush, PageError> {
        if self.ended_by.is_some() {
            return Err(PageError::AlreadyFull);
        }
        if let Some(start) = self.start {
            if start.selection != selection
                || ordinal > start.item
                || (self.backwards && ordinal != start.item)
            {
                return Err(PageError::InvalidPosition);
            }
            if ordinal < start.item {
                return Ok(PagerPush::Accepted);
            }
        }
        let encoded = json_bytes(&item).map_err(serialization)?;
        let item_hash = BlobHash::of(&encoded);
        if self.start.is_some_and(|s| s.item_hash != item_hash) {
            return Err(PageError::ItemChanged);
        }
        let place = ItemPlace {
            selection,
            item: ordinal,
            character: self.start.map_or(0, |p| p.character),
            item_hash,
        };
        if self.backwards && self.start.is_some() && place.character == 0 {
            self.start = None;
            return Ok(PagerPush::Accepted);
        }
        let prior = self.tokens;
        let charge = if !first {
            0
        } else {
            cost.unwrap_or_else(|| item_cost(&item, &encoded))
        };
        let empty = self.placed.is_empty();
        let limited = first && self.units >= self.budget.items.get();
        // A positive transcript budget has always admitted one whole entry
        // when it fits the transfer. Zero requests minimum progress instead.
        let empty_text = matches!(&item.kind, ItemKind::Text {text} if text.is_empty());
        let zero = self.budget.tokens == 0;
        let exceeds = if zero {
            !empty || !empty_text
        } else {
            prior.saturating_add(charge) > self.budget.tokens && !(empty && self.transcript)
        };
        let partial = place.character != 0;
        let oversized = self.bytes + encoded.len() > self.budget.bytes.get();
        let cut = if partial || oversized || exceeds {
            self.cut(&item)?
        } else {
            None
        };
        // Cutting an encoding shows a person nothing of the item, so it waits
        // for a page that may hold it whole.
        let waits = !self.transcript || empty_text || (self.prose() && cut.is_none());
        if limited || (!empty && (exceeds || (oversized && waits))) {
            self.ended_by = Some(if limited {
                PageEnd::Items {
                    limit: self.budget.items.get() as u64,
                }
            } else if exceeds {
                self.token_end()
            } else {
                self.byte_end()
            });
            self.more = Some(place);
            return Ok(PagerPush::Full);
        }
        // Any item but a text cut to fit shows a person nothing, so the first
        // on a page is placed whole over the token budget.
        let uncut = self.prose() && cut.is_none() && !partial;
        let not_shown = (uncut && oversized)
            .then(|| split::not_shown(&item))
            .flatten();
        let (item, resumed, charge, bytes) = if let Some(item) = not_shown {
            let encoded = json_bytes(&item).map_err(serialization)?;
            let charge = item_cost(&item, &encoded);
            (item, None, charge, encoded.len())
        } else if partial || oversized || (exceeds && !uncut) {
            let slice = Slice::new(item.source, cut, encoded, place, self, prior)?;
            self.start = None;
            // An item's text can fit where the item, which may hold the same
            // text twice, does not.
            if (partial || slice.headings.is_some() || slice.len() == 1)
                && slice.len() <= self.budget.bytes.get()
                && let Some(piece) = slice
                    .window(self.backwards, self.budget.bytes.get())
                    .make(slice.len())
            {
                let charge = payload_cost(&piece)?;
                let bytes = json_size(&piece).map_err(serialization)?;
                if (charge <= self.budget.tokens.saturating_sub(prior)
                    || (empty && slice.len() == 1))
                    && self.bytes + bytes <= self.budget.bytes.get()
                {
                    (piece, Some(slice), charge, bytes)
                } else {
                    self.ended_by = Some(if charge > self.budget.tokens.saturating_sub(prior) {
                        self.token_end()
                    } else {
                        self.byte_end()
                    });
                    self.pending = Some(slice);
                    return Ok(PagerPush::Full);
                }
            } else {
                self.ended_by = Some(if exceeds {
                    self.token_end()
                } else {
                    self.byte_end()
                });
                self.pending = Some(slice);
                return Ok(PagerPush::Full);
            }
        } else {
            (item, None, charge, encoded.len())
        };
        self.start = None;
        self.bytes += bytes + 1;
        self.tokens = prior.saturating_add(charge);
        self.units += usize::from(first);
        self.placed.push(Placed {
            item,
            bytes,
            lower: ItemPlace {
                character: if self.backwards { 0 } else { place.character },
                ..place
            },
            tokens_before: prior,
            resumed,
            transcript: self.transcript,
        });
        Ok(PagerPush::Accepted)
    }

    fn byte_end(&self) -> PageEnd {
        PageEnd::Bytes {
            limit: self.budget.bytes.get() as u64,
        }
    }
    fn token_end(&self) -> PageEnd {
        PageEnd::Tokens {
            limit: self.budget.tokens,
        }
    }

    /// Rows and authored slots differ only in how they seal a placement.
    /// `origin` is the place the page's own cursor names.
    pub fn finish_records(
        self,
        base: ReadFooter,
        origin: Option<ItemPlace>,
        mut call: impl FnMut(&ItemPlace, ReadDirection) -> Result<ReadyCall, PageError>,
    ) -> Result<ReadPage, PageError> {
        let backwards = self.backwards;
        self.finish_with(|interval| {
            let (previous, next) = if backwards {
                (interval.more, origin)
            } else {
                (origin, interval.more)
            };
            let mut footer = base.clone();
            footer.next = next
                .as_ref()
                .map(|p| call(p, ReadDirection::After))
                .transpose()?
                .or(footer.next);
            footer.previous = previous
                .as_ref()
                .map(|p| call(p, ReadDirection::Before))
                .transpose()?;
            Ok::<_, PageError>(footer)
        })
        .map(|(page, _)| page)
    }

    /// Sign and measure the actual interval, including any local renumbering.
    /// A candidate is never fetched again when the footer displaces content.
    pub fn finish_with<E: From<PageError>>(
        mut self,
        mut footer: impl FnMut(&Interval) -> Result<ReadFooter, E>,
    ) -> Result<(ReadPage, Interval), E> {
        if self.start.is_some() {
            return Err(PageError::InvalidPosition.into());
        }
        loop {
            if let Some(slice) = self.pending.take() {
                let window = slice.window(self.backwards, self.budget.bytes.get());
                let remaining = self.budget.tokens.saturating_sub(slice.tokens_before);
                let mut try_piece = |keep| -> Result<_, E> {
                    let Some(item) = window.make(keep) else {
                        return Ok(None);
                    };
                    let cost = payload_cost(&item)?;
                    if cost > remaining && !(keep == 1 && self.placed.is_empty()) {
                        return Ok(None);
                    }
                    let (lower, until) = match &item.kind {
                        ItemKind::Fragment {
                            position, until, ..
                        }
                        | ItemKind::TextPiece {
                            position, until, ..
                        } => (*position, *until),
                        _ => unreachable!(),
                    };
                    let next = ItemPlace {
                        character: until,
                        ..lower
                    };
                    // A transfer-sized source can run out of tokens first.
                    // Include the actual stopping reason in the sized frame.
                    let bound = if cost > remaining
                        || (remaining < self.budget.bytes.get() as u64
                            && text_cost(&slice.body[window.range(keep + 1)])? > remaining)
                    {
                        self.token_end()
                    } else {
                        self.byte_end()
                    };
                    self.trial(Some((lower, item)), Some(next), Some(bound), &mut footer)
                };
                // The uncut interval either failed or is too large even
                // without a footer. Search only within the byte ceiling.
                // Each character costs at least one encoded byte. Do not
                // construct and serialize pieces that cannot fit even before
                // quoting. A first character always gets a chance to fit.
                let mut high = (slice.len() - 1)
                    .min(self.budget.bytes.get())
                    .min(max_bytes_for_tokens(remaining).max(1));
                let mut low = 0;
                let mut best = None;
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if let Some(trial) = try_piece(mid)? {
                        low = mid;
                        best = Some(trial);
                    } else {
                        high = mid - 1;
                    }
                }
                // A shorter backward piece may acquire a longer opener.
                if let Some(keep) = window.preferred(low)
                    && keep != low
                    && let Some(preferred) = try_piece(keep)?
                {
                    return self.assemble(preferred).map_err(E::from);
                }
                if let Some(result) = best {
                    return self.assemble(result).map_err(E::from);
                }
                if self.placed.is_empty() {
                    return Err(PageError::MetadataTooLarge.into());
                }
                self.more = Some(slice.lower);
            }
            if let Some(result) = self.trial(None, self.more, self.ended_by, &mut footer)? {
                return self.assemble(result).map_err(E::from);
            }
            let Some(mut last) = self.placed.pop() else {
                return Err(PageError::MetadataTooLarge.into());
            };
            // The signed calls can leave too little room for a slot alone on
            // its page.
            if self.placed.is_empty()
                && self.prose()
                && last.resumed.is_none()
                && let Some(item) = split::not_shown(&last.item)
                && item != last.item
                && self.cut(&last.item)?.is_none()
            {
                last.bytes = json_size(&item).map_err(serialization)?;
                last.item = item;
                self.placed.push(last);
                continue;
            }
            self.ended_by = Some(self.byte_end());
            self.more = Some(last.lower);
            self.transcript = last.transcript;
            if self.transcript || self.placed.is_empty() {
                if let Some(slice) = last.resumed {
                    self.pending = Some(slice);
                } else if !matches!(&last.item.kind,ItemKind::Text{text} if text.is_empty() && self.transcript)
                {
                    let cut = self.cut(&last.item)?;
                    if cut.is_some() || self.placed.is_empty() || !self.prose() {
                        let bytes = json_bytes(&last.item).map_err(serialization)?;
                        self.pending = Some(Slice::new(
                            last.item.source,
                            cut,
                            bytes,
                            last.lower,
                            &self,
                            last.tokens_before,
                        )?);
                    }
                }
            }
            if self.pending.is_none() && self.placed.is_empty() {
                return Err(PageError::MetadataTooLarge.into());
            }
        }
    }

    /// The trial page holds only the proposed edge piece. Move the accepted
    /// items into it once the signed interval fits.
    fn assemble(
        self,
        (mut page, interval): (ReadPage, Interval),
    ) -> Result<(ReadPage, Interval), PageError> {
        let items = &mut page.document.items;
        let edge = items.pop();
        *items = self.placed.into_iter().map(|p| p.item).collect();
        if self.backwards
            && let Some(first) = interval.first
        {
            for item in &mut *items {
                number_from(item, first)?;
            }
        }
        items.extend(edge);
        if self.backwards {
            items.reverse();
        }
        Ok((page, interval))
    }

    fn trial<E: From<PageError>>(
        &self,
        extra: Option<(ItemPlace, ReadItem)>,
        more: Option<ItemPlace>,
        ended_by: Option<PageEnd>,
        footer: &mut impl FnMut(&Interval) -> Result<ReadFooter, E>,
    ) -> Result<Option<(ReadPage, Interval)>, E> {
        let near = self
            .placed
            .first()
            .map(|p| p.lower)
            .or_else(|| extra.as_ref().map(|p| p.0));
        let far = extra
            .as_ref()
            .map(|p| p.0)
            .or_else(|| self.placed.last().map(|p| p.lower));
        let (first, last) = if self.backwards {
            (far, near)
        } else {
            (near, far)
        };
        let mut completed = Vec::new();
        let upper = if self.backwards { self.origin } else { more };
        for place in self
            .placed
            .iter()
            .filter(|p| p.transcript)
            .map(|p| p.lower)
            .chain(extra.as_ref().filter(|_| self.transcript).map(|p| p.0))
        {
            if place.selection.record.kind != ReadRecordKind::Presentation
                && upper.is_none_or(|p| p.selection != place.selection)
                && completed.last() != Some(&place.selection)
            {
                completed.push(place.selection);
            }
        }
        let interval = Interval {
            completed,
            first,
            last,
            more: if self.backwards && more.is_some() {
                first
            } else {
                more
            },
            ended_by: if self.backwards { None } else { ended_by },
        };
        let mut footer = footer(&interval)?;
        let mut items: Vec<_> = extra.into_iter().map(|(_, item)| item).collect();
        let shown = self.placed.len() + items.len();
        // The compact array already has its brackets. Only its commas and
        // the previously measured items are missing from the trial encoding.
        let mut bytes = shown.saturating_sub(1);
        for placed in &self.placed {
            bytes += if self.backwards
                && let Some(first) = first
                && matches!(
                    placed.item.kind,
                    ItemKind::Fragment { .. } | ItemKind::TextPiece { .. }
                ) {
                let mut piece = placed.item.clone();
                number_from(&mut piece, first)?;
                json_size(&piece).map_err(serialization)?
            } else {
                placed.bytes
            };
        }
        if self.backwards
            && let Some(first) = first
            && let Some(piece) = items.first_mut()
        {
            number_from(piece, first)?;
        }
        footer.shown = shown as u64;
        footer.estimator = Some(TOKEN_ESTIMATOR.into());
        footer.ended_by = interval.ended_by;
        let page = ReadPage {
            format: self.frame.format,
            snapshot: self.frame.snapshot.clone(),
            document: ReadDocument {
                header: self.frame.header.clone(),
                items,
                footer,
            },
        };
        Ok(
            (bytes + json_size(&page).map_err(serialization)? <= self.budget.bytes.get())
                .then_some((page, interval)),
        )
    }
}

fn number_from(item: &mut ReadItem, first: ItemPlace) -> Result<(), PageError> {
    if let ItemKind::Fragment { position, .. } | ItemKind::TextPiece { position, .. } =
        &mut item.kind
    {
        position.selection.row = first
            .selection
            .row
            .checked_sub(position.selection.row)
            .ok_or(PageError::InvalidPosition)?;
    }
    Ok(())
}

fn backward_order(
    selection: SelectionLocator,
    ordinal: u64,
) -> (std::cmp::Reverse<u64>, ReadRecordLocator, u64) {
    (std::cmp::Reverse(selection.row), selection.record, ordinal)
}

fn item_cost(item: &ReadItem, encoded: &[u8]) -> u64 {
    if matches!(&item.kind, ItemKind::Text { text } if text.is_empty()) {
        0
    } else {
        estimate_tokens(std::str::from_utf8(encoded).expect("JSON is UTF-8")) as u64
    }
}

fn payload_cost(item: &ReadItem) -> Result<u64, PageError> {
    match &item.kind {
        ItemKind::TextPiece {
            text,
            position,
            heading: Some(heading),
            ..
        } if position.character == 0 => {
            let heading = json_bytes(heading).map_err(serialization)?;
            let heading = std::str::from_utf8(&heading).expect("JSON is UTF-8");
            Ok(text_cost(text)? + estimate_tokens(heading) as u64)
        }
        ItemKind::TextPiece { text, .. } | ItemKind::Fragment { text, .. } => text_cost(text),
        _ => unreachable!("only pieces are charged by payload"),
    }
}
fn text_cost(text: &str) -> Result<u64, PageError> {
    let bytes = json_bytes(&text).map_err(serialization)?;
    Ok(estimate_tokens(std::str::from_utf8(&bytes).expect("JSON is UTF-8")) as u64)
}

fn serialization(error: std::io::Error) -> PageError {
    PageError::Serialization(error.to_string())
}
