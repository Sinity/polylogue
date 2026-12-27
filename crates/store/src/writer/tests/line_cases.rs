//! What a transcript lists, and in which order (docs/transcripts.md,
//! docs/sessions.md, order), as cases.
use super::*;
use crate::Reader;
use crate::fixture::arrivals::{
    Case, Input, Part, Shows, World, check, input, numbered, sorting_before, sources, states,
};
use crate::fixture::writer::{event, result_block, shell_block};
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::read::{EntryKey, EntryKind, IndexEntry};
use polylogue_model::{Event, TimeQuality};
use serde_json::json;

fn said(name: &str, at: i64) -> Message {
    let mut message = text_message(name, "s", Role::User, name, Some("end_turn"));
    message.at = Timestamp::from_unix_ms(at);
    message
}

fn part(messages: Vec<Message>) -> Part {
    let session = |id| Session::new(sid(id), SessionKind::Main);
    let mut sessions = vec![session("s")];
    if messages.iter().any(|m| m.session != sid("s")) {
        sessions.push(session("other"));
    }
    states(sessions, messages)
}

/// `part` with this event, named `id`.
fn with_event(mut part: Part, id: &str, event: Event) -> Part {
    let mut row = polylogue_model::batch::EventRow::from(event);
    row.id = Some(id.into());
    part.stated.events.push(row);
    part
}

/// An event at `at`, or at no time, after the message `after`.
fn happened(kind: &str, at: Option<i64>, after: Option<&str>, start: u64) -> Event {
    let after = after.map(|name| format!("claude-code:{name}"));
    let mut event = event("claude-code:s", kind, at.unwrap_or(0), after.as_deref());
    if at.is_none() {
        event.at = None;
        event.at_quality = TimeQuality::Unknown;
        event.at_precision = None;
    }
    event.range = Some((start, start + 1));
    event
}

fn live(name: &'static str, parts: Vec<Part>) -> Input {
    input(name, Route::Live, parts)
}

fn world(inputs: Vec<Input>) -> World {
    World {
        inputs,
        ..World::default()
    }
}

fn lines(reader: &Reader<'_>, session: &str) -> Vec<IndexEntry> {
    reader.item_index(&sid(session)).unwrap().unwrap().entries
}

/// The messages and events the transcript lists, in its order.
fn units(reader: &Reader<'_>, session: &str) -> Vec<String> {
    let units = lines(reader, session)
        .into_iter()
        .filter_map(|line| match line.key {
            EntryKey::Message {
                message,
                block: None,
            } => Some(message.native().to_string()),
            EntryKey::Message { .. } => None,
            EntryKey::Event { event } => Some(event),
        });
    units.collect()
}

fn event_position(reader: &Reader<'_>) -> i64 {
    let rows = reader.query("SELECT position FROM event", &[]).unwrap();
    rows[0]["position"].as_i64().unwrap()
}

/// An event a new parse states otherwise shows the new statement, also when
/// its data has the stored length of the old, and stands after the message
/// it now follows.
#[test]
fn a_changed_event_shows_its_new_statement_in_its_new_place() {
    use polylogue_model::{CompactionBoundary, MicrocompactionBoundary};
    let compacted = |tokens| {
        serde_json::to_value(CompactionBoundary {
            pre_tokens: Some(tokens),
            ..Default::default()
        })
        .unwrap()
    };
    let removed = |call: &str| {
        serde_json::to_value(MicrocompactionBoundary {
            removed_calls: vec![call.into()],
            ..Default::default()
        })
        .unwrap()
    };
    let observed = || Event {
        data: json!({"value": 1}),
        ..happened("synthetic.observation", None, Some("anchor"), 1)
    };
    let boundary = |kind: &str, data| Event {
        data,
        ..happened(kind, None, Some("anchor"), 1)
    };
    let follows = |event: Event, name: &str| Event {
        after: Some(MessageId::parse(&format!("claude-code:{name}")).unwrap()),
        ..event
    };
    let mut variants: Vec<(_, Shows)> = Vec::new();
    for (n, (name, before, after, last)) in [
        (
            "data",
            observed(),
            Event {
                data: json!({"value": "a longer payload"}),
                ..observed()
            },
            "next",
        ),
        (
            "kind",
            observed(),
            Event {
                kind: "synthetic.revised".into(),
                ..observed()
            },
            "next",
        ),
        (
            "time",
            observed(),
            happened("synthetic.observation", Some(1_000), Some("anchor"), 1),
            "next",
        ),
        (
            "the message it follows",
            observed(),
            follows(observed(), "next"),
            "changed",
        ),
        (
            "range",
            observed(),
            Event {
                range: Some((2, 3)),
                ..observed()
            },
            "next",
        ),
        (
            "compaction",
            boundary("compaction", compacted(111)),
            boundary("compaction", compacted(222)),
            "next",
        ),
        (
            "microcompaction",
            boundary("microcompaction", removed("call-a")),
            boundary("microcompaction", removed("call-b")),
            "next",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let stating = |event: &Event| {
            let messages = vec![said("anchor", 1_000), said("next", 2_000)];
            vec![with_event(part(messages), "changed", event.clone())]
        };
        let input = Input {
            older: Some(stating(&before)),
            ..live("events", stating(&after))
        };
        let input = input.numbered(n);
        let after = input.parts[0].stated.events[0].event.clone();
        let shows = move |r: &Reader<'_>| {
            let (session, changed) = (numbered("s", n), numbered("changed", n));
            let found = r.event_record(&changed).unwrap().unwrap().event;
            assert_eq!(found, after, "{name}");
            assert_eq!(*units(r, &session).last().unwrap(), numbered(last, n));
            let line = lines(r, &session)
                .into_iter()
                .find(|line| line.event_kind.is_some());
            let line = line.unwrap();
            assert_eq!(line.event_kind.as_deref(), Some(after.kind.as_str()));
            assert_eq!(
                line.compaction.map(|boundary| boundary.pre_tokens),
                (name == "compaction").then_some(Some(222))
            );
        };
        variants.push((vec![input], Box::new(shows)));
    }
    check(&Case::variants("an event stated otherwise", variants));
}

/// An event takes the position of the message it follows from the input
/// that supplies the message, though another input orders the session.
#[test]
fn an_event_takes_the_position_the_messages_source_gives_it_now() {
    let placed = |from| Part {
        order_from: Some(from),
        ..part(vec![said("anchor", 1_000)])
    };
    let main = Input {
        older: Some(vec![placed(9)]),
        ..live("z-main", vec![placed(1)])
    };
    let events = with_event(
        Part::default(),
        "position",
        Event {
            range: None,
            ..happened("message_position", None, Some("anchor"), 1)
        },
    );
    check(&Case::new(
        "the shown source moves",
        world(vec![
            input(
                sorting_before("z-main"),
                Route::Capture,
                vec![part(vec![said("anchor", 1_000)])],
            ),
            main,
            live("events", vec![events]),
        ]),
        |r| {
            assert_eq!(sources(r, "claude-code:anchor")[0], "z-main 10..15 shown");
            assert_eq!(event_position(r), 1);
        },
    ));
}

/// Events stand after the message they follow; at their own time while the
/// session does not show that message; and after everything when they have
/// neither.
#[test]
fn events_stand_by_their_message_or_their_time() {
    let foreign = || Message {
        session: sid("other"),
        ..said("foreign", 30_000)
    };
    let opening = || {
        part(vec![
            said("first", 10_000),
            said("second", 20_000),
            foreign(),
        ])
    };
    let events = || {
        [
            ("early", Some(5_000), Some("late")),
            ("elsewhere", Some(15_000), Some("foreign")),
            ("unplaced", None, Some("missing")),
            ("timed", Some(12_000), None),
            ("untimed", None, Some("first")),
        ]
        .into_iter()
        .zip(1..)
        .fold(Part::default(), |part, ((id, at, after), start)| {
            with_event(part, id, happened("hook_run", at, after, start))
        })
    };
    // The page's text of a turn the tool's own file states in full later.
    let page = || Input {
        format: "browser-capture",
        ..input(
            "capture",
            Route::Capture,
            vec![part(vec![said("late", 30_000)])],
        )
    };
    let mut exported = said("exported", 40_000);
    exported.blocks = vec![Block::Text {
        text: "late".into(),
    }];
    let exported = part(vec![exported]);
    let mut variants: Vec<(_, Shows)> = Vec::new();
    for (n, (name, messages, pages, expected)) in [
        (
            "the followed message is not stated",
            vec![opening()],
            false,
            [
                "early",
                "first",
                "untimed",
                "timed",
                "elsewhere",
                "second",
                "unplaced",
            ]
            .to_vec(),
        ),
        (
            "it is stated",
            vec![opening()],
            true,
            [
                "first",
                "untimed",
                "timed",
                "elsewhere",
                "second",
                "late",
                "early",
                "unplaced",
            ]
            .to_vec(),
        ),
        (
            "another statement of its turn is shown instead",
            vec![opening(), exported],
            true,
            [
                "early",
                "first",
                "untimed",
                "timed",
                "elsewhere",
                "second",
                "exported",
                "unplaced",
            ]
            .to_vec(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut inputs = vec![live("messages", messages), live("events", vec![events()])];
        inputs.extend(pages.then(page));
        let inputs = inputs.into_iter().map(|input| input.numbered(n)).collect();
        let shows = move |r: &Reader<'_>| {
            let expected: Vec<_> = expected.iter().map(|name| numbered(name, n)).collect();
            assert_eq!(units(r, &numbered("s", n)), expected, "{name}");
        };
        variants.push((inputs, Box::new(shows)));
    }
    check(&Case::variants("events of a session", variants));
}

/// A message that holds some blocks of a longer one lists a line for each,
/// under the block's place in the whole, with its size.
#[test]
fn a_sparse_message_lists_its_blocks_by_their_place_in_the_whole() {
    let mut whole = text_message("sparse", "s", Role::Assistant, "step α", Some("end_turn"));
    whole.at = Timestamp::from_unix_ms(3_000);
    whole.usage = Usage {
        input: Some(17),
        cached_input: Some(5),
        cache_write: Some(11),
        ..Usage::default()
    };
    let omitted = || Block::Text {
        text: "omitted".into(),
    };
    let mut call = shell_block("c1", "printf x");
    if let Block::ToolCall { input, .. } = &mut call {
        *input = json!({"command": "printf x"});
    }
    whole.blocks.extend([
        omitted(),
        call,
        omitted(),
        result_block("c1", ToolOutcome::Ok, "one\ntwo"),
    ]);
    let selection = ShownBlocks {
        source_version: whole.content_hash().unwrap(),
        block_count: 5,
        block_ordinals: vec![0, 2, 4],
    };
    let mut sparse = whole;
    sparse.blocks.remove(3);
    sparse.blocks.remove(1);
    let opening = with_event(
        part(vec![said("turn", 1_000)]),
        "hook",
        happened("hook_run", Some(500), Some("sparse"), 20),
    );
    let mut appended = part(vec![sparse.clone()]);
    appended.stated.messages[0].attributes.block_selection = Some(selection.clone());
    check(&Case::new(
        "a sparse append",
        world(vec![live("messages", vec![opening, appended])]),
        move |r| {
            assert_eq!(units(r, "s"), ["turn", "sparse", "hook"]);
            let lines = lines(r, "s");
            assert_eq!(lines.len(), 7);
            let found: Vec<_> = lines[2..6]
                .iter()
                .map(|line| {
                    let EntryKey::Message { message, block } = &line.key else {
                        panic!("a message's line")
                    };
                    assert_eq!(message, &sparse.id);
                    let sizes = (line.body_bytes, line.tokens_line, line.tokens_full);
                    (*block, line.kind, sizes)
                })
                .collect();
            assert_eq!(
                found,
                [
                    (None, EntryKind::Header, (Some(0), 13, 13)),
                    (Some(0), EntryKind::Text, (Some(7), 3, 3)),
                    (Some(2), EntryKind::Call, (Some(22), 9, 15)),
                    (Some(4), EntryKind::Result, (Some(7), 0, 3)),
                ]
            );
            assert_eq!(lines[2].context_tokens, Some(33));
            assert_eq!(lines[4].target.as_deref(), Some("printf x"));
            assert_eq!(lines[4].call_id.as_deref(), Some("c1"));
            assert_eq!(lines[5].call_id.as_deref(), Some("c1"));
            assert_eq!(lines[5].output_lines, 2);
            let stated = r.message_with_block_selection(&sparse.id).unwrap().unwrap();
            assert_eq!(
                (stated.0.blocks, stated.1),
                (sparse.blocks.clone(), selection.clone())
            );
            let state = r.item_state(&sid("s")).unwrap().unwrap();
            assert_eq!(state.counts.count(|_| true), 7);
            let tokens: u64 = lines.iter().map(|line| line.tokens_full).sum();
            assert_eq!(state.counts.tokens_full, tokens);
        },
    ));
}

/// A message becomes a branch point when a second reply to it is stated,
/// whether or not it is stated again itself; its own correction is shown in
/// its old place.
#[test]
fn a_message_with_two_replies_is_a_branch_point() {
    let reply = |name: &str, parent: &str, at| Message {
        parent: Some(MessageId::parse(&format!("claude-code:{parent}")).unwrap()),
        role: Role::Assistant,
        prompt_kind: None,
        ..said(name, at)
    };
    let opening = |words: &str| {
        let mut root = said("root", 1_000);
        root.blocks = vec![Block::Text { text: words.into() }];
        part(vec![root, reply("old-tail", "root", 2_000)])
    };
    let chain = || {
        let replies = (0..128).map(|n| {
            let parent = match n {
                0 => "root".to_owned(),
                _ => format!("reply-{}", n - 1),
            };
            reply(&format!("reply-{n}"), &parent, 3_000 + n * 10)
        });
        let mut part = part(replies.collect());
        for (n, row) in (0..).zip(&mut part.stated.messages) {
            row.offset = 10 + n / 3;
            row.end = row.offset;
        }
        part
    };
    let first = || vec![opening("root"), chain()];
    let mut corrected = vec![opening("root, corrected"), chain()];
    let third = part(vec![reply("last-reply", "root", 6_000)]);
    corrected[1].stated.messages.extend(third.stated.messages);
    let mut variants: Vec<(_, Shows)> = Vec::new();
    for (n, (name, older, parts, text, messages)) in [
        ("one reply", None, vec![opening("root")], "root", 2),
        ("a second reply", None, first(), "root", 130),
        (
            "a correction with a third",
            Some(first()),
            corrected,
            "root, corrected",
            131,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let source = Input {
            older,
            ..live("replies", parts)
        };
        let shows = move |r: &Reader<'_>| {
            let session = numbered("s", n);
            let lines = lines(r, &session);
            // A header and a text for each message.
            assert_eq!(lines.len(), 2 * messages, "{name}");
            assert_eq!(
                units(r, &session)[..2],
                ["root", "old-tail"].map(|name| numbered(name, n))
            );
            let root = r.messages(&sid(&session), false).unwrap().remove(0);
            assert_eq!(root.text(), text);
            assert_eq!(lines[0].at, Some(1_000));
            assert_eq!(lines[0].branch_point, messages > 2);
            assert!(!lines[2].branch_point);
        };
        variants.push((vec![source.numbered(n)], Box::new(shows)));
    }
    check(&Case::variants("replies to one message", variants));
}
