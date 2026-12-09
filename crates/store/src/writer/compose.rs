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
    /// The session the parse states the message in, its aliases resolved.
    pub session: &'a str,
    /// For an export's parse, the newest message time its export states:
    /// between two parses of equal rank the later export is the newer
    /// reading of the conversation. `None` for other routes.
    pub observed: Option<i64>,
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
    Reverse<Option<i64>>,
    &'a [u8],
    &'a str,
);

/// Source precedence after the content's explicit-session preference.
/// A parse known to be in progress ranks after one that is not, ahead of
/// the route, for every group: a record written while the response streamed
/// holds its early usage and no stop reason, and the finished record of the
/// same blocks holds the final ones. Finished and unknown rank alike: a route that records no
/// stop reason says nothing of the finish, so it neither outranks nor
/// yields to one that does. Between parses of equal rank the later export
/// wins (a newer export of the conversation over an older one), and only
/// then the content hash, so the result never depends on arrival order.
fn field_order<'a>(parse: &ComposeMessageParse<'a>, group: FieldGroup) -> FieldOrder<'a> {
    let present = match group {
        FieldGroup::Content => parse.has_content,
        _ => group.present(parse.message),
    };
    (
        !present,
        Reverse(parse.main),
        parse.completion == FinishState::InProgress,
        group.rank(parse.route),
        Reverse(parse.observed),
        parse.hash,
        parse.input,
    )
}

/// Content comes from an explicitly recorded work session. Otherwise it
/// prefers a parse that has content, then a main session's parse, then one
/// not known to be in progress, then the route precedence, then the later
/// observed input, and last the content hash. Each other field group comes
/// from a parse that states the same content
/// ([`ComposeMessageParse::agrees_with`]), by the same order; the parent
/// also from any parse of the shown session,
/// whatever its blocks, and from another session's parse of the same
/// content only when its parent resolves in a session that states the
/// message (`parent_resolves(n)`: parse `n`'s own session states that
/// parent). `None` without parses.
pub(super) fn message(
    parses: &[ComposeMessageParse<'_>],
    mut explicit_session: impl FnMut(usize) -> crate::Result<bool>,
    mut parent_resolves: impl FnMut(usize) -> crate::Result<bool>,
    mut same_texts: impl FnMut(usize, usize) -> crate::Result<bool>,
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
    let shown = &parses[main];
    let mut eligible = Vec::with_capacity(parses.len());
    let mut parent_eligible = Vec::with_capacity(parses.len());
    for (n, parse) in parses.iter().enumerate() {
        let agrees = parse.agrees_with(shown);
        eligible.push(agrees);
        // A parent names a message of the conversation the parse states:
        // within the shown session any parse's parent is a parent there.
        // Another session's parse lends it with the same content, and only
        // when the parent resolves in a session that states the message, so
        // a path that runs through this row from that session finds it.
        parent_eligible.push(
            n == main
                || parse.session == shown.session
                || (agrees && FieldGroup::Parent.present(parse.message) && parent_resolves(n)?),
        );
    }
    // The single exception to "other groups come from a parse of the same
    // content": the model and the stop reason may come from a finished parse
    // of the same message in the same session whose text blocks are the
    // content parse's text blocks, and there is text, whatever its other
    // blocks (a claude.ai
    // export and the browser capture of the same response render tool and
    // file blocks differently, the text alike). A parse whose text is
    // shorter or other never gives a stop reason, so truncated text never
    // reads finished through it.
    let mut text_twin = vec![false; parses.len()];
    if !FieldGroup::Model.present(shown.message) || !FieldGroup::Stop.present(shown.message) {
        for (n, twin) in text_twin.iter_mut().enumerate() {
            *twin = n != main
                && !eligible[n]
                && parses[n].session == shown.session
                && parses[n].completion == FinishState::Finished
                && same_texts(n, main)?;
        }
    }
    let best = |group: FieldGroup| {
        let candidates = (0..parses.len()).filter(|&n| match group {
            FieldGroup::Parent => parent_eligible[n],
            FieldGroup::Model | FieldGroup::Stop => eligible[n] || text_twin[n],
            _ => eligible[n],
        });
        if group == FieldGroup::Parent {
            // The shown session's own statement of the parent first: a
            // forked or resumed copy stating the same blocks under another
            // parent never wins over it by route, recency or hash.
            candidates.min_by_key(|&n| {
                (
                    !group.present(parses[n].message),
                    parses[n].session != shown.session,
                    field_order(&parses[n], group),
                )
            })
        } else {
            candidates.min_by_key(|&n| field_order(&parses[n], group))
        }
    };
    let mut message = parses[main].message.clone();
    let mut groups = Vec::new();
    for &group in FieldGroup::ALL {
        if group == FieldGroup::Content {
            continue;
        }
        let winner = best(group).expect("the main parse is always allowed");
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
