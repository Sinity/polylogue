//! The shown value of an item seen through several routes: a pure function of
//! each input's latest reading and the route precedence (docs/sessions.md, one
//! conversation through several routes). [`super::shown`] gathers the
//! readings and writes the result.
use polylogue_model::{FieldGroup, FinishState, Message, Route, Timestamp};
use std::{cmp::Reverse, collections::BinaryHeap};

/// One input's latest reading of a message.
pub(super) struct ComposeMessageParse<'a> {
    /// The input's ID: between readings with the same content, the main
    /// route is the one whose input ID sorts first, which changes nothing
    /// shown but where the message's reading is stored.
    pub input: &'a str,
    pub route: Route,
    /// The reading's session is a main session, not a sidechain's copy of it.
    pub main: bool,
    pub completion: FinishState,
    pub hash: &'a [u8],
    pub message: &'a Message,
}

/// The shown message composed from several readings.
#[derive(Debug, PartialEq)]
pub(super) struct Composition {
    /// The reading whose content is shown: the main route.
    pub main: usize,
    /// Each other field group whose value comes from another reading.
    pub groups: Vec<(FieldGroup, usize)>,
    pub message: Message,
}

type FieldOrder<'a> = (bool, Reverse<bool>, u8, FinishState, &'a [u8], &'a str);

/// Source precedence after the content's explicit-session preference.
fn field_order<'a>(reading: &ComposeMessageParse<'a>, group: FieldGroup) -> FieldOrder<'a> {
    (
        !group.present(reading.message),
        Reverse(reading.main),
        group.rank(reading.route),
        reading.completion,
        reading.hash,
        reading.input,
    )
}

/// Content comes from an explicitly recorded work session.
/// Each field group otherwise prefers a reading that has a value for it, then
/// a main session's reading, then the group's route precedence, then
/// finished before unknown before in-progress, and last by content hash, so
/// the result never depends on arrival order. `None` without readings.
pub(super) fn message(
    readings: &[ComposeMessageParse<'_>],
    mut explicit_session: impl FnMut(usize) -> crate::Result<bool>,
) -> crate::Result<Option<Composition>> {
    // Build in linear time, then inspect possible explicit winners only
    // until the first one is confirmed. The input index preserves stable ties.
    let mut order = BinaryHeap::from(
        readings
            .iter()
            .enumerate()
            .map(|(n, reading)| Reverse((field_order(reading, FieldGroup::Content), n)))
            .collect::<Vec<_>>(),
    );
    let Some(Reverse((_, first))) = order.peek() else {
        return Ok(None);
    };
    let mut main = *first;
    if readings.len() > 1 {
        while let Some(Reverse((_, n))) = order.pop() {
            if explicit_session(n)? {
                main = n;
                break;
            }
        }
    }
    let best =
        |group: FieldGroup| (0..readings.len()).min_by_key(|&n| field_order(&readings[n], group));
    let mut message = readings[main].message.clone();
    let mut groups = Vec::new();
    for &group in FieldGroup::ALL {
        if group == FieldGroup::Content {
            continue;
        }
        let winner = best(group).expect("readings are not empty");
        if winner != main && group.present(readings[winner].message) {
            group.take(&mut message, readings[winner].message);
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
pub(super) fn document(readings: &[DocumentParse<'_>]) -> Option<usize> {
    (0..readings.len()).min_by_key(|&n| {
        let r = &readings[n];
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
pub(super) fn value(readings: &[(Route, &[u8], &str)]) -> Option<usize> {
    (0..readings.len()).min_by_key(|&n| {
        let (route, hash, input) = readings[n];
        (FieldGroup::Content.rank(route), hash, input)
    })
}

#[cfg(test)]
mod tests;
