//! Every row of a reading reads as it does alone, and neighbours in one
//! session share its card and their messages (docs/reading.md).
use super::*;
use serde_json::json;

/// Eight prompts in each of three sessions; `needle` is in the sixth of the
/// second.
fn three_sessions() -> (ClaudeHome, Runtime) {
    let home = ClaudeHome::new();
    for id in ["one", "two", "three"] {
        for n in 0..8 {
            let word = if (id, n) == ("two", 5) {
                "needle"
            } else {
                "prose"
            };
            home.append(
                &format!("{id}.jsonl"),
                &polylogue_testkit::claude_user(
                    &format!("{id}-{n}"),
                    id,
                    &format!("{word} {n} of {id}. {}", "More words. ".repeat(12)),
                ),
            );
        }
    }
    let runtime = captured(&home, 1 << 16);
    (home, runtime)
}

/// Twenty messages, a second apart. The fourth makes three calls, the
/// seventh and the sixteenth one each.
fn session_of_calls() -> (ClaudeHome, Runtime) {
    let home = ClaudeHome::new();
    for n in 0..20 {
        let calls = match n {
            3 => 3,
            6 | 15 => 1,
            _ => 0,
        };
        let content: Vec<_> = if calls == 0 {
            vec![json!({"type": "text", "text": format!("text {n}")})]
        } else {
            (0..calls)
                .map(|call| {
                    json!({"type": "tool_use", "id": format!("call-{n}-{call}"), "name": "Bash",
                        "input": {"command": format!("step {n} {call}")}})
                })
                .collect()
        };
        let record = json!({
            "type": "assistant", "uuid": format!("m{n}"), "sessionId": "calls",
            "timestamp": format!("2026-03-01T10:00:{n:02}Z"),
            "message": {"id": format!("msg_{n}"), "role": "assistant",
                "stop_reason": "end_turn", "content": content}
        });
        home.append("calls.jsonl", &format!("{record}\n"));
    }
    let runtime = captured(&home, 1 << 16);
    (home, runtime)
}

fn rows(references: &[&str], options: ReadOptions) -> ReadRequest {
    ReadRequest {
        references: Some(
            references
                .iter()
                .map(|text| Reference::parse(text).unwrap())
                .collect(),
        ),
        ..ReadRequest::new("", options)
    }
}

/// The items of a reading, the same streamed, in pages of `budget` tokens,
/// and in the pages back from its last.
fn every_way(d: &Daemon, request: ReadRequest, budget: u64) -> Vec<ReadItem> {
    let stream = stream_of(d, request.clone());
    let paged = ReadRequest {
        budget: ReadBudget::Tokens(budget),
        ..request
    };
    let mut pages = vec![page(d, read_call(paged))];
    while let Some(next) = &pages.last().unwrap().document.footer.next {
        let next = ready_page(d, next);
        pages.push(next);
    }
    assert!(pages.len() > 1, "the reading spans several pages");
    let mut back = vec![pages.last().unwrap().clone()];
    while let Some(previous) = &back.last().unwrap().document.footer.previous {
        let previous = ready_page(d, previous);
        back.push(previous);
    }
    back.reverse();
    for (way, pages) in [("forward", pages), ("backward", back)] {
        let mut items = Items::default();
        for page in &pages {
            items.extend(&page.document.items);
        }
        assert_eq!(items.finish(), stream, "{way}, pages of {budget} tokens");
    }
    stream
}

fn messages(items: &[ReadItem]) -> Vec<&str> {
    items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .map(|item| {
            item.source
                .reference
                .strip_prefix("message:claude-code:")
                .unwrap()
        })
        .collect()
}

fn omissions(items: &[ReadItem]) -> Vec<(u64, &str)> {
    items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Omission {
                count: ValueState::Value { value },
                why,
                ..
            } => Some((*value, why.as_str())),
            _ => None,
        })
        .collect()
}

fn session_cards(items: &[ReadItem]) -> usize {
    items
        .iter()
        .filter(|item| {
            matches!(&item.kind, ItemKind::Card { card } if matches!(**card, Card::Session { .. }))
        })
        .count()
}

fn marks(items: &[ReadItem]) -> Vec<&str> {
    items
        .iter()
        .filter(|item| {
            matches!(
                item.kind,
                ItemKind::Indicator {
                    indicator: IndicatorKind::Selected,
                    ..
                }
            )
        })
        .map(|item| item.source.reference.as_str())
        .collect()
}

#[test]
fn the_ends_of_a_fork_cite_the_parent_then_the_child_in_either_direction() {
    // Morrow L5 copies four messages from L1, then contributes eight.
    let archive = Morrow::build(MorrowSet::Parents);
    let runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    let fork = ReadRequest::new(
        "session:claude-code:7f3a2c10-0105-4000-8000-000000000105",
        ReadOptions {
            show: vec!["inherited".into()],
            first: Some(1),
            last: Some(1),
            ..Default::default()
        },
    );
    let items = every_way(&runtime.daemon, fork, 100);
    assert_eq!(
        messages(&items),
        [
            "d1000000-0000-4000-8000-000000000001",
            "d5000000-0000-4000-8000-000000000008",
        ]
    );
    let text: Vec<_> = items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some((text.as_str(), item.source.text_start)),
            _ => None,
        })
        .collect();
    assert_eq!(
        text,
        [
            (
                "Prepare the 0.1.0 release: check the changelog and the docs.",
                Some(0)
            ),
            ("Tagged v0.1.0.", Some(0)),
        ]
    );
    assert_eq!(
        omissions(&items),
        [(10, "outside the requested message window")]
    );
}

#[test]
fn sessions_read_together_read_as_each_does_alone() {
    let (_home, runtime) = three_sessions();
    let d = &runtime.daemon;
    let sessions = [
        "session:claude-code:two",
        "session:claude-code:one",
        "session:claude-code:three",
    ];
    for (view, first, last) in [
        (View::Transcript, Some(2), Some(2)),
        (View::Transcript, None, None),
        (View::Dialogue, None, Some(1)),
        (View::Raw, Some(1), None),
        (View::Context, None, None),
    ] {
        let options = ReadOptions {
            view,
            first,
            last,
            ..Default::default()
        };
        let alone: Vec<_> = sessions
            .iter()
            .flat_map(|session| stream_of(d, ReadRequest::new(*session, options.clone())))
            .collect();
        assert_eq!(
            every_way(d, rows(&sessions, options), 200),
            alone,
            "{view} --first {first:?} --last {last:?}"
        );
    }
}

#[test]
fn calls_read_with_their_surroundings_show_each_message_once() {
    let (_home, runtime) = session_of_calls();
    let calls = [
        "block:claude-code:m3#0",
        "block:claude-code:m3#1",
        "block:claude-code:m3#2",
        "block:claude-code:m6#0",
        "block:claude-code:m15#0",
    ];
    let options = ReadOptions {
        around: Some(2),
        ..Default::default()
    };
    let items = every_way(&runtime.daemon, rows(&calls, options), 150);
    assert_eq!(
        messages(&items),
        [
            "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m13", "m14", "m15", "m16", "m17"
        ]
    );
    assert_eq!(marks(&items), calls);
    assert_eq!(omissions(&items), [(4, "between the selected rows")]);
    assert_eq!(session_cards(&items), 1);
}

#[test]
fn rows_out_of_order_and_repeated_rows_keep_their_places() {
    let (_home, runtime) = three_sessions();
    let selected = [
        "message:claude-code:one-5",
        "message:claude-code:one-2",
        "message:claude-code:one-2",
        "message:claude-code:two-0",
    ];
    let options = ReadOptions {
        around: Some(1),
        ..Default::default()
    };
    let items = every_way(&runtime.daemon, rows(&selected, options), 150);
    assert_eq!(
        messages(&items),
        [
            "one-4", "one-5", "one-6", "one-1", "one-2", "one-3", "one-1", "one-2", "one-3",
            "two-0", "two-1"
        ]
    );
    assert!(omissions(&items).is_empty());
    assert_eq!(session_cards(&items), 2);
}

#[test]
fn a_word_search_reads_each_session_from_the_hit_its_listing_shows() {
    let (_home, runtime) = three_sessions();
    let d = &runtime.daemon;
    let from_hit = every_way(d, ReadRequest::new("needle", ReadOptions::default()), 150);
    assert_eq!(messages(&from_hit), ["two-5", "two-6", "two-7"]);
    assert_eq!(
        omissions(&from_hit),
        [(5, "before the hit the search lists")]
    );
    let windowed = ReadOptions {
        first: Some(1),
        ..Default::default()
    };
    let items = stream_of(d, ReadRequest::new("needle", windowed));
    assert_eq!(messages(&items), ["two-0"]);
}

#[test]
fn an_event_row_refuses_the_views_it_has_no_part_in() {
    let (_archive, runtime) = morrow();
    for view in ["raw", "context"] {
        let failure = crate::test_answers::refusal(
            Call::new(
                "rows",
                json!({"selection": "events | limit 1", "steps": [{"verb": "read", "view": view}]}),
            )
            .answer(&runtime.daemon),
        );
        assert_eq!(failure.code.as_deref(), Some("invalid_query"));
        assert!(
            failure.message.starts_with("event:")
                && failure.message.ends_with(&format!("has no {view} view")),
            "{failure:?}"
        );
    }
}

/// A page numbers its rows from its first, so a text cut over several pages
/// is joined by its record, item and digest, not by its row.
#[test]
fn a_text_cut_across_pages_joins_whatever_part_of_the_session_holds_it() {
    let home = ClaudeHome::new();
    let long = "A long answer in the continued session. ".repeat(2_000);
    home.append(
        "first.jsonl",
        &format!(
            "{}{}\n",
            polylogue_testkit::claude_user("first-0", "first", "start here"),
            json!({"type": "continued-in", "sessionId": "first", "continuedInSessionId": "second"})
        ),
    );
    home.append(
        "second.jsonl",
        &polylogue_testkit::claude_user("second-0", "second", &long),
    );
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let whole = ReadRequest::new("root:claude-code:first", ReadOptions::default());
    let items = every_way(d, whole.clone(), 200);
    assert!(
        items
            .iter()
            .any(|item| matches!(&item.kind, ItemKind::Text { text } if *text == long))
    );
    let mut current = page(
        d,
        read_call(ReadRequest {
            budget: ReadBudget::Tokens(200),
            ..whole
        }),
    );
    let mut opened_inside = 0;
    while let Some(next) = &current.document.footer.next {
        current = ready_page(d, next);
        if let ItemKind::TextPiece { position, .. } = &current.document.items[0].kind {
            assert_eq!(position.selection.row, 0);
            opened_inside += 1;
        }
    }
    assert!(opened_inside > 1, "the text goes over several pages");
}
