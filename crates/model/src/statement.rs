//! How stored statements determine shown values and field provenance.
//! A caller supplies the stored statements and looks up supporting facts on
//! demand, from the same input cut. The rules do not depend on how the
//! statements were stored or when the result is written.
use crate::batch::BackgroundUpdate;
use crate::{
    Block, FieldGroup, FinishState, Json, Message, MessageId, Precision, Route, SessionKind,
    TimeQuality, Timestamp, ToolOutcome, UnknownReason,
};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
};

/// Evidence that a native ChatGPT node belongs in one conversation.
pub struct ChatGptPlacement<'a> {
    pub session: &'a str,
    pub message: &'a Message,
    pub start: Option<Timestamp>,
}

/// Infer ownership only if exactly one candidate survives recorded copy
/// facts and intrinsic time. Chronology alone establishes no session link.
pub fn chatgpt_owner<'a, E>(
    statements: impl IntoIterator<Item = ChatGptPlacement<'a>>,
    copies: impl IntoIterator<Item = Result<(String, String), E>>,
) -> Result<Option<String>, E> {
    let mut possible = BTreeMap::new();
    for statement in statements {
        let accuracy = statement.message.time_accuracy();
        let before = statement
            .message
            .at
            .zip(statement.start)
            .is_some_and(|(at, start)| {
                accuracy.quality == TimeQuality::Intrinsic
                    && match accuracy.precision {
                        Some(Precision::Instant) => at < start,
                        Some(Precision::Second) => at.unix_ns() + 1_000_000_000 <= start.unix_ns(),
                        _ => accuracy.until.is_some_and(|until| until <= start),
                    }
            });
        *possible.entry(statement.session).or_insert(false) |= !before;
    }
    let eligible = |session: &str| possible.get(session) == Some(&true);
    let mut by_child = BTreeMap::<String, BTreeSet<String>>::new();
    for copy in copies {
        let (child, parent) = copy?;
        if eligible(&child) && eligible(&parent) {
            by_child.entry(child).or_default().insert(parent);
        }
    }
    let mut owners = possible
        .iter()
        .filter(|(session, eligible)| {
            **eligible
                && by_child
                    .get(**session)
                    .is_none_or(|parents| parents.len() != 1)
        })
        .map(|(&session, _)| session);
    Ok(owners
        .next()
        .filter(|_| owners.next().is_none())
        .map(str::to_owned))
}

/// One input's latest reading of a message.
pub struct StatedMessage<'a> {
    /// The input's ID: between parses with the same content, the main
    /// route is the one whose input ID sorts first, which changes nothing
    /// shown but where the message's parse is stored.
    pub input: &'a str,
    pub route: Route,
    /// The kind stated by this input, absent if the session was only inferred.
    pub kind: Option<SessionKind>,
    /// The session the parse states the message in, its aliases resolved.
    pub session: &'a str,
    /// For an export's parse, the newest message time its export states:
    /// between two parses of equal rank the later export is the newer
    /// reading of the conversation. `None` for other routes.
    pub observed: Option<i64>,
    pub completion: FinishState,
    /// For a reading of an item that other records of its session repeat,
    /// each as the item stood when that record was made: how much it holds.
    /// The fullest reading is shown. `None` for any other statement.
    pub fullness: Option<Fullness>,
    pub hash: &'a [u8],
    /// The hash of the blocks it holds; `None` when it holds none.
    pub blocks: Option<&'a [u8]>,
    pub has_content: bool,
    pub message: &'a Message,
}

/// How much one reading of an item holds that only its blocks can give: the
/// values there are, then their length. An outcome and a duration are not
/// among them, since those of all readings make the call's own
/// ([`call_reading`]), and neither is a note of what was left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fullness {
    values: usize,
    characters: usize,
}

impl Fullness {
    pub fn of(blocks: &[Block]) -> Self {
        let mut held = Self {
            values: 0,
            characters: 0,
        };
        for block in blocks.iter().filter(|block| block.omission().is_none()) {
            let mut block = block.clone();
            if let Block::ToolResult {
                outcome,
                reported_duration_ms,
                ..
            } = &mut block
            {
                *outcome = ToolOutcome::NoResult;
                *reported_duration_ms = None;
            }
            held.add(&serde_json::to_value(&block).unwrap_or_default());
        }
        held
    }

    fn add(&mut self, value: &Json) {
        match value {
            Json::Null => {}
            Json::Array(values) => values.iter().for_each(|value| self.add(value)),
            Json::Object(fields) => fields.values().for_each(|value| self.add(value)),
            Json::String(text) => {
                self.values += 1;
                self.characters += text.len();
            }
            Json::Bool(_) | Json::Number(_) => self.values += 1,
        }
    }
}

impl StatedMessage<'_> {
    fn is_main(&self) -> bool {
        matches!(self.kind, None | Some(SessionKind::Main))
    }

    /// Whether this parse states the content `main` shows: it holds the
    /// same blocks, or none, or both are readings of one item. Only such a
    /// parse supplies another field group to the message `main` shows, so no
    /// shown message combines fields of statements that said different
    /// things.
    fn agrees_with(&self, main: &Self) -> bool {
        self.blocks.is_none()
            || self.blocks == main.blocks
            || (self.fullness.is_some() && main.fullness.is_some())
    }
}

/// The shown message composed from several parses.
#[derive(Debug, PartialEq)]
pub struct Composition {
    /// The parse whose content is shown: the main route.
    pub main: usize,
    /// The statement chosen for content by the ordinary order, which determines placement unless the
    /// caller has separate ownership evidence.
    pub placement: usize,
    /// Each other field group whose value comes from another parse.
    pub groups: Vec<(FieldGroup, usize)>,
    pub message: Message,
}

/// A source's tie-break order when its statement ranks a parent in the graph.
/// Observation time never ranks parent identities.
pub fn structural_source_order<'a>(hash: &'a [u8], input: &'a str) -> (&'a [u8], &'a str) {
    (hash, input)
}

type CreditOrder<'a> = (Reverse<Option<i64>>, (&'a [u8], &'a str));

/// A source's tie-break order when its statement receives field credit.
/// A caller may use it to keep the best credit within equivalent statements.
pub fn credited_source_order<'a>(
    observed: Option<i64>,
    hash: &'a [u8],
    input: &'a str,
) -> CreditOrder<'a> {
    (Reverse(observed), structural_source_order(hash, input))
}

type FieldOrder<'a> = (
    bool,
    Reverse<bool>,
    bool,
    Reverse<Option<Fullness>>,
    bool,
    u8,
    CreditOrder<'a>,
);

/// Source precedence after the content's explicit-session preference.
/// A parse known to be in progress ranks after one that is not, ahead of
/// the route, for every group: a record written while the response streamed
/// holds its early usage and no stop reason, and the finished record of the
/// same blocks holds the final ones. Finished and unknown rank alike: a route that records no
/// stop reason says nothing of the finish, so it neither outranks nor
/// yields to one that does. Of the readings of a cloud session's item that
/// disagree on it, the fullest is shown ([`StatedMessage::fullness`]), and a
/// record that says it was copied out of the session yields to the original.
/// Both hold whatever the routes. Between parses of equal rank the later
/// export wins (a newer export of the conversation over an older one), and
/// only then the content hash, so the result never depends on arrival order.
fn field_order<'a>(parse: &StatedMessage<'a>, group: FieldGroup) -> FieldOrder<'a> {
    let present = match group {
        FieldGroup::Content => parse.has_content,
        _ => group.present(parse.message),
    };
    (
        !present,
        Reverse(parse.is_main()),
        parse.completion == FinishState::InProgress,
        Reverse(parse.fullness),
        parse.message.attrs.contains_key(crate::cloud::COPIED_OUT),
        group.rank(parse.route),
        credited_source_order(parse.observed, parse.hash, parse.input),
    )
}

/// Content comes from an explicitly recorded work session. Otherwise it
/// prefers a parse that has content, then a main session's parse, then one
/// not known to be in progress, then the route precedence, then the later
/// observed input, and last the content hash; between exports that state the
/// message in different sessions, the input ID instead. A finished compaction may
/// extend an in-progress main statement (`copy_extends`) without changing
/// placement or which parents are eligible. Competing extensions must
/// agree on the blocks. Each other field group comes from a parse that
/// states the same content ([`StatedMessage::agrees_with`]), by the same
/// order. The parent can also come from any parse of the owning session,
/// whatever its blocks. From another session it requires agreement with
/// the statement chosen for content and a parent that resolves there (`parent_resolves`).
/// When the owning session's parses state different parents, the nearest
/// one is shown ([`parent`]); `parents_of(session, id)` gives the parents
/// the session's statements of message `id` state. `None` without parses.
pub fn message<E>(
    parses: &[StatedMessage<'_>],
    owner: Option<&str>,
    mut copy_extends: impl FnMut(usize, usize) -> Result<bool, E>,
    mut parent_resolves: impl FnMut(usize) -> Result<bool, E>,
    mut same_texts: impl FnMut(usize, usize) -> Result<bool, E>,
    parents_of: impl FnMut(&str, &str) -> Result<Vec<String>, E>,
) -> Result<Option<Composition>, E> {
    let rank = |n: usize| {
        let statement = &parses[n];
        let (absent, main, running, fullness, copied_out, route, (observed, _)) =
            field_order(statement, FieldGroup::Content);
        let inferred = matches!(statement.kind, None | Some(SessionKind::Compaction));
        (
            inferred, absent, main, running, fullness, copied_out, route, observed,
        )
    };
    let tie_break = |n: usize| structural_source_order(parses[n].hash, parses[n].input);
    // Stable ties follow source order.
    let Some(mut main) = (0..parses.len()).min_by_key(|&n| (rank(n), tie_break(n))) else {
        return Ok(None);
    };
    // Exports of one newest time can state a conversation's messages in
    // different sessions, each message with a hash of its own. Taking all of
    // them from one input keeps the messages of a conversation together.
    let tied = |&n: &usize| rank(n) == rank(main);
    if parses[main].observed.is_some()
        && (0..parses.len())
            .filter(tied)
            .any(|n| parses[n].session != parses[main].session)
        && let Some(first) = (0..parses.len())
            .filter(tied)
            .min_by_key(|&n| (parses[n].input, parses[n].hash))
    {
        main = first;
    }
    let placement = main;
    let original = &parses[placement];
    if original.is_main() && original.has_content && original.completion == FinishState::InProgress
    {
        let mut finished: Option<usize> = None;
        for (n, parse) in parses.iter().enumerate() {
            if parse.session == original.session
                || parse.completion != FinishState::Finished
                || !parse.has_content
                || parse.blocks == original.blocks
                || !copy_extends(placement, n)?
            {
                continue;
            }
            if let Some(prior) = finished {
                if parse.blocks != parses[prior].blocks {
                    finished = None;
                    break;
                }
                if field_order(parse, FieldGroup::Content)
                    >= field_order(&parses[prior], FieldGroup::Content)
                {
                    continue;
                }
            }
            finished = Some(n);
        }
        main = finished.unwrap_or(placement);
    }
    let shown = &parses[main];
    let parent_session = owner.unwrap_or(original.session);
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
            parse.session == parent_session
                || (parse.agrees_with(original)
                    && FieldGroup::Parent.present(parse.message)
                    && parent_resolves(n)?),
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
        (0..parses.len())
            .filter(|&n| match group {
                FieldGroup::Model | FieldGroup::Stop => eligible[n] || text_twin[n],
                _ => eligible[n],
            })
            .min_by_key(|&n| field_order(&parses[n], group))
    };
    let parent_from = parent(parses, &parent_eligible, parent_session, parents_of)?;
    let mut message = parses[main].message.clone();
    if owner.is_some() || main != placement {
        message.parent = None;
        if let Some(from) = parent_from {
            message.parent.clone_from(&parses[from].message.parent);
        }
    }
    let mut groups = Vec::new();
    for &group in FieldGroup::ALL {
        if group == FieldGroup::Content {
            continue;
        }
        let Some(chosen) = (match group {
            FieldGroup::Parent => parent_from,
            _ => best(group),
        }) else {
            continue;
        };
        if chosen != main && group.present(parses[chosen].message) {
            group.take(&mut message, parses[chosen].message);
            groups.push((group, chosen));
        }
    }
    if shown.fullness.is_some() {
        let mut readings: Vec<_> = parses
            .iter()
            .filter(|parse| parse.fullness.is_some())
            .collect();
        readings.sort_by_key(|parse| field_order(parse, FieldGroup::Content));
        for reading in readings {
            fill(&mut message, reading.message);
        }
    }
    Ok(Some(Composition {
        main,
        placement,
        groups,
        message,
    }))
}

/// Takes from a reading of the item what the fuller ones say nothing of: a
/// value an item once had is not lost because a later record leaves it out.
fn fill(shown: &mut Message, reading: &Message) {
    for (name, value) in &reading.attrs {
        if shown.attrs.get(name).is_none_or(Json::is_null) {
            shown.attrs.insert(name.clone(), value.clone());
        }
    }
    if shown.production.phase.is_none() {
        shown.production.phase.clone_from(&reading.production.phase);
    }
}

/// What the readings different records give of one call's own item say
/// together ([`BackgroundUpdate::of_item`]). An item only goes forward: a
/// reading that knows how it ended stands before one that does not, and what
/// that one lacks another has.
pub fn call_reading(mut readings: Vec<BackgroundUpdate>) -> Option<BackgroundUpdate> {
    readings.sort_by_cached_key(|reading| {
        let known = match &reading.outcome {
            ToolOutcome::ExitZero | ToolOutcome::Error { reason: Some(_) } => 3,
            ToolOutcome::Ok | ToolOutcome::Error { reason: None } => 2,
            ToolOutcome::NoResult => 1,
            ToolOutcome::Unknown { .. } => 0,
        };
        let waits = reading.outcome
            == ToolOutcome::Unknown {
                reason: UnknownReason::StillRunning,
            };
        (
            Reverse(known),
            Reverse(reading.result_at),
            Reverse(waits),
            Reverse(reading.reported_duration_ms),
            serde_json::to_string(reading).unwrap_or_default(),
        )
    });
    let mut readings = readings.into_iter();
    let mut together = readings.next()?;
    for reading in readings {
        if together.result_at.is_none() {
            together.result_at = reading.result_at;
            together.result_at_evidence = reading.result_at_evidence;
        }
        together.reported_duration_ms = together
            .reported_duration_ms
            .or(reading.reported_duration_ms);
        together.output_file = together.output_file.or(reading.output_file);
    }
    Some(together)
}

/// The parse whose parent is shown, among the `eligible` ones.
///
/// The shown session's own statements of the parent come first: a forked
/// or resumed copy stating the same blocks under another parent never wins
/// over them by route or hash. When they state different parents, the
/// nearest one wins: the parent the others are ancestors of. An export that
/// leaves nodes out (a later ChatGPT export drops tool, system and hidden
/// nodes) links what it keeps across the gap, so it names an ancestor of
/// the parent a fuller export names, and the fuller statement wins whichever
/// export is newer: the date of an export never decides a parent. Of two
/// parents neither of which is an ancestor of the other, the one with more
/// ancestors wins, since the path through the message keeps the ancestors
/// of the parent it shows; then route precedence and the content hash.
/// Among the parses stating the chosen parent, the usual order picks the
/// one recorded as its source, which changes nothing shown.
fn parent<E>(
    parses: &[StatedMessage<'_>],
    eligible: &[bool],
    session: &str,
    mut parents_of: impl FnMut(&str, &str) -> Result<Vec<String>, E>,
) -> Result<Option<usize>, E> {
    let group = FieldGroup::Parent;
    let credited = |n: usize| {
        (
            !group.present(parses[n].message),
            parses[n].session != session,
            field_order(&parses[n], group),
        )
    };
    let structural = |n: usize| {
        let statement = &parses[n];
        (
            group.rank(statement.route),
            structural_source_order(statement.hash, statement.input),
        )
    };
    struct StatedParent<'a> {
        id: &'a MessageId,
        credited: usize,
        structural: usize,
    }
    // Keep the source credited with a parent separate from the statement that
    // ranks it among other parents. Changing export dates can change the
    // former while the candidate graph and its structural order stay fixed.
    let mut stated: Vec<StatedParent<'_>> = Vec::new();
    for n in (0..parses.len()).filter(|&n| eligible[n] && parses[n].session == session) {
        let Some(id) = &parses[n].message.parent else {
            continue;
        };
        match stated.iter_mut().find(|other| other.id == id) {
            Some(parent) => {
                if credited(n) < credited(parent.credited) {
                    parent.credited = n;
                }
                if structural(n) < structural(parent.structural) {
                    parent.structural = n;
                }
            }
            None => stated.push(StatedParent {
                id,
                credited: n,
                structural: n,
            }),
        }
    }
    // All agreeing is the common case, and costs no walk.
    if stated.len() < 2 {
        return Ok((0..parses.len())
            .filter(|&n| eligible[n])
            .min_by_key(|&n| credited(n)));
    }
    stated.sort_by_key(|parent| (structural(parent.structural), parent.id));
    let mut chosen = &stated[0];
    for next in &stated[1..] {
        let (first, second) = (chosen.id.to_string(), next.id.to_string());
        match nearer(&first, &second, |id| parents_of(session, id))? {
            Nearer::First => {}
            Nearer::Second => chosen = next,
            Nearer::Neither {
                first_ancestors,
                second_ancestors,
            } => {
                if second_ancestors > first_ancestors {
                    chosen = next;
                }
            }
        }
    }
    Ok(Some(chosen.credited))
}

/// Which of two parents stated for one message is nearer to it.
#[derive(Debug, PartialEq)]
enum Nearer {
    /// The second is an ancestor of the first.
    First,
    /// The first is an ancestor of the second.
    Second,
    /// Neither is an ancestor of the other; each has this many ancestors.
    Neither {
        first_ancestors: usize,
        second_ancestors: usize,
    },
}

/// Walks up from both messages at once, one message from each side in
/// turn, through every parent `parents_of` gives (statements of a message
/// may state several). The first walk to reach the other's start decides;
/// in a tree only one can. Each side visits a message once, so cycles in
/// the stated parents end the walk. When one parent lies `d` steps above
/// the other, the walk reads about `2d` messages; only unrelated parents
/// are walked to their roots.
fn nearer<E>(
    first: &str,
    second: &str,
    mut parents_of: impl FnMut(&str) -> Result<Vec<String>, E>,
) -> Result<Nearer, E> {
    let starts = [first, second];
    let mut queues = starts.map(|start| VecDeque::from([start.to_owned()]));
    let mut seen = starts.map(|start| HashSet::from([start.to_owned()]));
    loop {
        let mut walked = false;
        for side in 0..2 {
            let Some(at) = queues[side].pop_front() else {
                continue;
            };
            walked = true;
            for parent in parents_of(&at)? {
                if parent == starts[1 - side] {
                    return Ok(if side == 0 {
                        Nearer::First
                    } else {
                        Nearer::Second
                    });
                }
                if seen[side].insert(parent.clone()) {
                    queues[side].push_back(parent);
                }
            }
        }
        if !walked {
            return Ok(Nearer::Neither {
                first_ancestors: seen[0].len() - 1,
                second_ancestors: seen[1].len() - 1,
            });
        }
    }
}

/// One input's latest reading of a document.
pub struct StatedDocument<'a> {
    pub input: &'a str,
    pub source_order: Option<u64>,
    pub time: Option<Timestamp>,
    pub route: Route,
    pub hash: &'a [u8],
}

/// The shown document follows reported source time, then the provider's
/// order within that time, then route and hash. Later observations may
/// arrive without an order or cursor.
pub fn document(parses: &[StatedDocument<'_>]) -> Option<usize> {
    (0..parses.len()).min_by_key(|&n| {
        let r = &parses[n];
        (
            Reverse(r.time),
            Reverse(r.source_order),
            FieldGroup::Content.rank(r.route),
            Reverse(r.hash),
            r.input,
        )
    })
}

/// The shown reading of an event or link value: route precedence, then the
/// value's hash; between equal values, the first input ID.
pub fn value_order<'a>(route: Route, hash: &'a [u8], input: &'a str) -> (u8, &'a [u8], &'a str) {
    (FieldGroup::Content.rank(route), hash, input)
}

#[cfg(test)]
mod tests;
