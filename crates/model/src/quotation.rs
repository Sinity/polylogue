//! When a written quotation has the same words as a source. Runs of white
//! space are one space, straight and curly quotes are equal, and `…` or `...`
//! stands for words left out.
use crate::Reference;

/// `text` as it is compared, each character with its byte in `text`.
pub fn folded(text: &str) -> impl Iterator<Item = (usize, char)> + '_ {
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

pub fn compared(text: &str) -> String {
    folded(text).map(|(_, ch)| ch).collect()
}

/// The pieces of a quotation in [`compared`] form, in order.
pub fn pieces(compared: &str) -> impl DoubleEndedIterator<Item = &str> + Clone {
    compared
        .split('…')
        .map(str::trim)
        .filter(|piece| !piece.is_empty())
}

/// Whether `written` quotes the whole of `exact`.
fn quotes(written: &str, exact: &str) -> bool {
    let (written, exact) = (compared(written).replace("...", "…"), compared(exact));
    let exact = exact.trim();
    let mut rest = exact;
    let mut last = None;
    for piece in pieces(&written) {
        let Some(at) = rest.find(piece) else {
            return false;
        };
        if last.is_none() && at > 0 {
            return false;
        }
        rest = &rest[at + piece.len()..];
        last = Some(piece);
    }
    last.is_some_and(|piece| exact.ends_with(piece))
}

/// Whether the place a footnote writes, with its quotation, is the one stored
/// for it. A quotation of a container is stored as the span of its words.
pub fn is_cited(
    stored: &Reference,
    exact: Option<&str>,
    written: &Reference,
    quotation: Option<&str>,
) -> bool {
    stored == written
        || matches!(stored, Reference::Span { container, .. } if **container == *written)
            && quotation
                .zip(exact)
                .is_some_and(|(quotation, exact)| quotes(quotation, exact))
}

#[cfg(test)]
mod tests;
