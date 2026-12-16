//! Locate a written quotation against the pinned source, before storing its link.
use super::*;

pub(crate) fn pin(
    original: &rusqlite::Connection,
    authored: &rusqlite::Connection,
    container: &Reference,
    written: &str,
) -> Result<Reference> {
    pinned(original)?;
    let mut text = String::new();
    let found = ReferenceText::new(original, authored).reference_text(container, &mut |chunk| {
        text.push_str(chunk);
        Ok(ControlFlow::Continue(()))
    })?;
    if !found {
        return Err(StoreError::ReferenceUnavailable {
            reference: container.to_string(),
            reason: "the source text for this quotation is unavailable".into(),
        });
    }
    locate(container, &text, written)
}

fn folded(text: &str) -> impl Iterator<Item = (usize, char)> + '_ {
    let mut space = false;
    text.char_indices().filter_map(move |(offset, ch)| {
        let previous = space;
        space = ch.is_whitespace();
        match ch {
            _ if previous && space => None,
            _ if space => Some((offset, ' ')),
            '“' | '”' => Some((offset, '"')),
            '‘' | '’' => Some((offset, '\'')),
            _ => Some((offset, ch)),
        }
    })
}

pub(super) fn locate(container: &Reference, text: &str, written: &str) -> Result<Reference> {
    let invalid = |message| StoreError::Selection {
        code: polylogue_model::Code::BadValue,
        message,
    };
    let missing = || invalid(format!("this text is not in {container}"));
    let normalize = |value: &str| folded(value).map(|(_, ch)| ch).collect::<String>();
    let haystack = normalize(text);
    let needle = normalize(written).replace("...", "…");
    let parts = needle
        .split('…')
        .map(str::trim)
        .filter(|part| !part.is_empty());
    // The earliest possible end and latest possible start bound every
    // valid interval. Equal outer bounds give a unique span, even when
    // several middle fragments could account for the gap.
    let mut first = None;
    let mut end = 0;
    for part in parts.clone() {
        let start = end + haystack[end..].find(part).ok_or_else(missing)?;
        first.get_or_insert(start);
        end = start + part.len();
    }
    let first = first.ok_or_else(missing)?;
    let mut last_end = 0;
    let mut last = haystack.len();
    for part in parts.rev() {
        last = haystack[..last].rfind(part).ok_or_else(missing)?;
        if last_end == 0 {
            last_end = last + part.len();
        }
    }
    let original_offset = |position: usize| {
        folded(text)
            .nth(haystack[..position].chars().count())
            .map_or(text.len(), |(offset, _)| offset)
    };
    let span = |start, end| {
        format!(
            "span:{container}#b={}-{}",
            original_offset(start),
            original_offset(end)
        )
    };
    let found = span(first, end);
    if (first, end) != (last, last_end) {
        return Err(invalid(format!(
            "this quotation matches several passages: {found}, {}",
            span(last, last_end)
        )));
    }
    Reference::parse(&found).map_err(|error| invalid(error.to_string()))
}
