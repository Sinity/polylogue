//! The shown value of an item seen through several routes: a pure function of
//! each input's latest reading and the route precedence (docs/sessions.md, one
//! conversation through several routes). [`super::shown`] gathers the
//! parses and writes the result.
use polylogue_model::{FieldGroup, FinishState, Message, Route, Timestamp};
use std::{cmp::Reverse, collections::BinaryHeap};

/// One input's latest reading of a message.
pub(super) struct ComposeMessageParse<'a> {
    /// The input's ID: between parses with the same content, the main
    /// route is the one whose input ID sorts first, which changes nothing
    /// shown but where the message's parse is stored.
    pub input: &'a str,
    pub route: Route,
    /// The parse's session is a main session, not a sidechain's copy of it.
    pub main: bool,
    pub completion: FinishState,
    pub hash: &'a [u8],
    /// The hash of the blocks it holds; `None` when it holds none.
    pub blocks: Option<&'a [u8]>,
    pub has_content: bool,
    pub message: &'a Message,
}

impl ComposeMessageParse<'_> {
    /// Whether this parse states the content `main` shows: it holds the
    /// same blocks, or none. Only such a parse supplies another field group
    /// to the message `main` shows, so no shown message combines fields of
    /// statements that said different things.
    fn agrees_with(&self, main: &Self) -> bool {
        self.blocks.is_none() || self.blocks == main.blocks
    }
}

/// The shown message composed from several parses.
#[derive(Debug, PartialEq)]
pub(super) struct Composition {
    /// The parse whose content is shown: the main route.
    pub main: usize,
    /// Each other field group whose value comes from another parse.
    pub groups: Vec<(FieldGroup, usize)>,
    pub message: Message,
}

type FieldOrder<'a> = (
    bool,
    Reverse<bool>,
    bool,
    u8,
    FinishState,
    &'a [u8],
    &'a str,
);

/// Source precedence after the content's explicit-session preference.
/// Content known to be in progress ranks after content that is not, ahead
/// of the route: an origin that records no stop reason gives each of its
/// parses the state unknown, so ranking finished ahead of unknown there
/// would make every export outrank its capture.
fn field_order<'a>(parse: &ComposeMessageParse<'a>, group: FieldGroup) -> FieldOrder<'a> {
    let present = match group {
        FieldGroup::Content => parse.has_content,
        _ => group.present(parse.message),
    };
    (
        !present,
        Reverse(parse.main),
        group == FieldGroup::Content && parse.completion == FinishState::InProgress,
        group.rank(parse.route),
        parse.completion,
        parse.hash,
        parse.input,
    )
}

/// Content comes from an explicitly recorded work session. Otherwise it
/// prefers a parse that has content, then a main session's parse, then one
/// not known to be in progress, then the route precedence, then finished
/// before unknown before in-progress, and last the content hash, so the
/// result never depends on arrival order. Each other field group comes from
/// a parse that states the same content ([`ComposeMessageParse::agrees_with`]),
/// by the same order without the in-progress rank. `None` without parses.
pub(super) fn message(
    parses: &[ComposeMessageParse<'_>],
    mut explicit_session: impl FnMut(usize) -> crate::Result<bool>,
) -> crate::Result<Option<Composition>> {
    // Build in linear time, then inspect possible explicit winners only
    // until the first one is confirmed. The input index preserves stable ties.
    let mut order = BinaryHeap::from(
        parses
            .iter()
            .enumerate()
            .map(|(n, parse)| Reverse((field_order(parse, FieldGroup::Content), n)))
            .collect::<Vec<_>>(),
    );
    let Some(Reverse((_, first))) = order.peek() else {
        return Ok(None);
    };
    let mut main = *first;
    if parses.len() > 1 {
        while let Some(Reverse((_, n))) = order.pop() {
            if explicit_session(n)? {
                main = n;
                break;
            }
        }
    }
    let best = |group: FieldGroup| {
        (0..parses.len())
            .filter(|&n| parses[n].agrees_with(&parses[main]))
            .min_by_key(|&n| field_order(&parses[n], group))
    };
    let mut message = parses[main].message.clone();
    let mut groups = Vec::new();
    for &group in FieldGroup::ALL {
        if group == FieldGroup::Content {
            continue;
        }
        let winner = best(group).expect("the main parse agrees with itself");
        if winner != main && group.present(parses[winner].message) {
            group.take(&mut message, parses[winner].message);
            groups.push((group, winner));
        }
    }
    Ok(Some(Composition {
        main,
        groups,
        message,
    }))
}

/// One input's latest reading of a document.
pub(super) struct DocumentParse<'a> {
    pub input: &'a str,
    pub time: Option<Timestamp>,
    pub route: Route,
    pub hash: &'a [u8],
}

/// The shown document: the newest source time, then route precedence, then
/// the content hash; between equal versions, the first input ID.
pub(super) fn document(parses: &[DocumentParse<'_>]) -> Option<usize> {
    (0..parses.len()).min_by_key(|&n| {
        let r = &parses[n];
        (
            Reverse(r.time),
            FieldGroup::Content.rank(r.route),
            Reverse(r.hash),
            r.input,
        )
    })
}

/// The shown reading of an event or link value: route precedence, then the
/// value's hash; between equal values, the first input ID.
pub(super) fn value(parses: &[(Route, &[u8], &str)]) -> Option<usize> {
    (0..parses.len()).min_by_key(|&n| {
        let (route, hash, input) = parses[n];
        (FieldGroup::Content.rank(route), hash, input)
    })
}

#[cfg(test)]
mod tests;
