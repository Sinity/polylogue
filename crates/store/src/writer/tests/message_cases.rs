//! Which statement of a message is shown, and what others add to it, when
//! several inputs state it (docs/sessions.md, one conversation through
//! several routes), as cases: each world gives its answer in every order.
use super::*;
use crate::Reader;
use crate::fixture::arrivals::{
    Case, Input, Op, Orders, Part, Rewritten, World, check, input, part, sorting_before, sources,
    states, texts,
};
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::{IdKind, Precision, TimeQuality};
use serde_json::json;

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

fn id(name: &str) -> MessageId {
    MessageId::parse(&format!("claude-code:{name}")).unwrap()
}

fn prompt(name: &str, text: &str, at: i64) -> Message {
    let mut message = text_message(name, "s", Role::User, text, Some("end_turn"));
    message.at = Timestamp::from_unix_ms(at);
    message
}

fn text(text: &str) -> Block {
    Block::Text { text: text.into() }
}

/// Session `s` stating these messages.
fn in_s(messages: Vec<Message>) -> Part {
    states(vec![session("claude-code:s")], messages)
}

fn live(name: &'static str, messages: Vec<Message>) -> Input {
    input(name, Route::Live, vec![in_s(messages)])
}

fn capture(name: &'static str, messages: Vec<Message>) -> Input {
    input(name, Route::Capture, vec![in_s(messages)])
}

/// `input`, whose chain an earlier parser version read as `older`.
fn once(older: Vec<Part>, input: Input) -> Input {
    Input {
        older: Some(older),
        ..input
    }
}

fn world(inputs: Vec<Input>) -> World {
    World {
        inputs,
        ..World::default()
    }
}

fn shown(reader: &Reader<'_>, session: &str) -> Vec<Message> {
    let session = SessionId::parse(session).unwrap();
    reader.messages(&session, false).unwrap()
}

fn ids(messages: &[Message]) -> Vec<&str> {
    messages.iter().map(|m| m.id.native().as_str()).collect()
}

/// The live statement is shown over a capture's; a message one input states
/// has that input as its one source.
#[test]
fn a_live_statement_is_shown_over_a_captures() {
    check(&Case::new(
        "live and capture",
        world(vec![
            live(
                "live",
                vec![
                    prompt("a", "as the tool wrote it", 1_000),
                    prompt("b", "second", 2_000),
                ],
            ),
            capture("capture", vec![prompt("a", "as the page showed it", 1_000)]),
        ]),
        |r| {
            assert_eq!(
                texts(r, "claude-code:s"),
                ["as the tool wrote it", "second"]
            );
            assert_eq!(
                sources(r, "claude-code:a"),
                ["live 10..15 shown", "capture 10..15"]
            );
            assert_eq!(sources(r, "claude-code:b"), ["live 20..25 shown"]);
        },
    ));
}

/// A chain parsed again shows what its new parse states: a changed text, no
/// message it dropped, and another input's statement of a shared one.
#[test]
fn a_replaced_chain_keeps_only_the_messages_its_new_parse_states() {
    let kept = || prompt("kept", "kept", 1_000);
    let shared = || prompt("shared", "shared", 4_000);
    check(
        &Case::new(
            "replaced chain",
            world(vec![
                once(
                    vec![in_s(vec![
                        kept(),
                        prompt("dropped", "dropped", 2_000),
                        prompt("changed", "before", 3_000),
                        shared(),
                    ])],
                    live("chain", vec![kept(), prompt("changed", "after", 3_000)]),
                ),
                live("other", vec![shared()]),
            ]),
            |r| {
                assert_eq!(texts(r, "claude-code:s"), ["kept", "after", "shared"]);
                assert_eq!(sources(r, "claude-code:shared"), ["other 10..15 shown"]);
            },
        )
        .after(&[part(0, 0), part(1, 0)], |r| {
            let before = ["kept", "dropped", "before", "shared"];
            assert_eq!(texts(r, "claude-code:s"), before);
        }),
    );
}

/// Corrected and withdrawn statements leave only the last ones, with the
/// events beside them.
#[test]
fn corrections_and_withdrawals_leave_the_last_statements() {
    let stated = |text: Option<&str>| {
        let mut part = in_s(
            text.map(|text| prompt("a", text, 1_000))
                .into_iter()
                .collect(),
        );
        for message in &mut part.stated.messages {
            let block = message.message.blocks[0].clone();
            message.message.blocks.push(block);
            let mut marker =
                crate::fixture::writer::event("claude-code:s", "marker", 0, Some("claude-code:a"));
            marker.range = Some((16, 17));
            part.stated.events.push(marker.into());
        }
        part
    };
    let withdrawn = |name| {
        once(
            vec![stated(Some("different"))],
            input(name, Route::Live, vec![stated(None)]),
        )
    };
    check(
        &Case::new(
            "corrections and withdrawals",
            world(vec![
                once(
                    vec![stated(Some("original"))],
                    input("owner", Route::Live, vec![stated(Some("final"))]),
                ),
                withdrawn("second"),
                withdrawn("third"),
            ]),
            |r| {
                assert_eq!(texts(r, "claude-code:s"), ["final\n\nfinal"]);
                assert_eq!(sources(r, "claude-code:a"), ["owner 10..15 shown"]);
                let lines = r.item_index(&sid("s")).unwrap().unwrap().entries;
                let events = lines.iter().filter(|line| line.event_kind.is_some());
                assert_eq!(events.count(), 1);
            },
        )
        .after(&[part(0, 0)], |r| {
            assert_eq!(texts(r, "claude-code:s"), ["original\n\noriginal"]);
        })
        .after(&[part(0, 0), part(1, 0), Op::Replace { input: 1 }], |r| {
            assert_eq!(texts(r, "claude-code:s"), ["original\n\noriginal"]);
        })
        .after(&[part(1, 0), Op::Replace { input: 1 }], |r| {
            assert!(texts(r, "claude-code:s").is_empty());
        }),
    );
}

/// A message named by its content leaves when its file is saved without it,
/// and stays where another input still states it, credited to that input
/// alone.
#[test]
fn a_content_named_message_a_rewrite_dropped_is_shown_only_from_another_input() {
    let gone = || {
        let mut part = in_s(vec![
            prompt("s~user-00-0", "dropped by the rewrite", 1_000),
            prompt("kept", "kept", 2_000),
        ]);
        part.stated.messages[0].id_kind = IdKind::Content;
        part
    };
    let supplier = || {
        let mut part = gone();
        part.stated.messages.pop();
        input("a-supplier", Route::Live, vec![part])
    };
    for supplied in [false, true] {
        check(&Case {
            orders: match supplied {
                true => Orders::Few,
                false => Orders::Every,
            },
            ..Case::new(
                "a rewrite drops a message",
                World {
                    inputs: supplied.then(supplier).into_iter().collect(),
                    rewritten: Some(Rewritten {
                        session: "s",
                        contents: vec![gone(), in_s(vec![prompt("kept", "kept", 2_000)])],
                        revisions: vec![0, 1],
                    }),
                },
                move |r| {
                    if supplied {
                        assert_eq!(
                            texts(r, "claude-code:s"),
                            ["dropped by the rewrite", "kept"]
                        );
                        assert_eq!(
                            sources(r, "claude-code:s~user-00-0"),
                            ["a-supplier 10..15 shown"]
                        );
                    } else {
                        assert_eq!(texts(r, "claude-code:s"), ["kept"]);
                    }
                },
            )
        });
    }
}

/// Inputs that state the same messages differ only in the order they give
/// them: the one whose ID's digest sorts first orders them, and its later
/// contents replace the order it gave before.
#[test]
fn equal_statements_are_ordered_by_the_first_input_and_its_latest_contents() {
    let names = |names: [&str; 2]| in_s(names.map(|name| prompt(name, name, 1_000)).to_vec());
    let first = sorting_before("a");
    check(&Case::new(
        "two inputs, opposite orders",
        world(vec![
            input("a", Route::Live, vec![names(["x", "y"])]),
            input(first, Route::Live, vec![names(["y", "x"])]),
        ]),
        move |r| {
            assert_eq!(texts(r, "claude-code:s"), ["y", "x"]);
            // The input ID that sorts first supplies equal content.
            assert_eq!(
                sources(r, "claude-code:x"),
                ["a 10..15 shown".to_owned(), format!("{first} 20..25")]
            );
        },
    ));
    // The rewritten file is the input `r`.
    let later = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"]
        .into_iter()
        .find(|name| blake3::hash(b"r").as_bytes() < blake3::hash(name.as_bytes()).as_bytes())
        .expect("some name sorts after");
    check(&Case::new(
        "the first input is saved in the other order",
        World {
            inputs: vec![input(later, Route::Live, vec![names(["x", "y"])])],
            rewritten: Some(Rewritten {
                session: "s",
                contents: vec![names(["y", "x"]), names(["x", "y"])],
                revisions: vec![0, 1],
            }),
        },
        |r| assert_eq!(texts(r, "claude-code:s"), ["x", "y"]),
    ));
}

/// Seven inputs state one conversation. The one that sorts first by ID
/// supplies the content, the one whose digest sorts first the order; when
/// they stop stating it, the next ones do.
#[test]
fn repeated_inputs_hand_over_when_the_shown_ones_withdraw() {
    let earliest = ["a", "b", "c", "d", "e", "f"]
        .into_iter()
        .min_by_key(|name| *blake3::hash(name.as_bytes()).as_bytes())
        .unwrap();
    let first = sorting_before(earliest);
    let part = |name: &str| {
        let mut second = prompt("b", "second", 1_000);
        second.parent = Some(id("a"));
        let mut messages = vec![prompt("a", "first", 1_000), second];
        if name == first {
            messages.reverse();
        }
        let mut call = call_message("call", "c1");
        call.at = Timestamp::from_unix_ms(2_000);
        messages.push(call);
        in_s(messages)
    };
    for withdrawn in [vec![], vec!["a", "b", first]] {
        let inputs = ["f", "e", "d", "c", "b", "a", first].map(|name| {
            if withdrawn.contains(&name) {
                once(vec![part(name)], live(name, vec![]))
            } else {
                input(name, Route::Live, vec![part(name)])
            }
        });
        let all = withdrawn.is_empty();
        check(&Case::new("seven inputs", world(inputs.into()), move |r| {
            let (order, source) = if all {
                (["second", "first"], "a ")
            } else {
                (["first", "second"], "c ")
            };
            assert_eq!(texts(r, "claude-code:s")[..2], order);
            assert!(sources(r, "claude-code:a")[0].starts_with(source));
        }));
    }
}

/// A repeat that sorts first moves the reply to its place and supplies it;
/// an edge from another input makes the capture's parent the nearer one.
/// Each leaves with the statement it came from.
#[test]
fn a_repeat_and_a_late_ancestor_decide_place_and_parent_while_they_are_stated() {
    let reply = |parent: &str| {
        let mut message = prompt("reply", "same reply", 1_000);
        message.parent = Some(id(parent));
        message
    };
    let q = || prompt("q", "second parent", 4_000);
    let edge = || {
        let mut edge = q();
        edge.parent = Some(id("p"));
        edge
    };
    for (repeats, edges) in [(false, false), (true, true), (false, true)] {
        let while_stated = |stated: bool, name, route, message: Message| {
            let whole = in_s(vec![message]);
            if stated {
                input(name, route, vec![whole])
            } else {
                once(vec![whole], input(name, route, vec![in_s(vec![])]))
            }
        };
        let inputs = vec![
            live(
                "z-original",
                vec![
                    prompt("marker", "marker", 2_000),
                    prompt("p", "first parent", 3_000),
                    reply("p"),
                ],
            ),
            capture("competing", vec![q(), reply("q")]),
            while_stated(repeats, "a-repeat", Route::Live, reply("p")),
            while_stated(edges, "ancestry", Route::Recorded, edge()),
        ];
        check(&Case::new("repeat and ancestor", world(inputs), move |r| {
            let messages = shown(r, "claude-code:s");
            let order = if repeats {
                ["reply", "marker", "p", "q"]
            } else {
                ["marker", "p", "reply", "q"]
            };
            assert_eq!(ids(&messages), order);
            let parent = if edges { "q" } else { "p" };
            let found = messages.iter().find(|m| m.id == id("reply"));
            assert_eq!(found, Some(&reply(parent)));
            let competing = if edges {
                "competing 20..25 parent"
            } else {
                "competing 20..25"
            };
            let expected = if repeats {
                vec!["a-repeat 10..15 shown", competing, "z-original 30..35"]
            } else {
                vec!["z-original 30..35 shown", competing]
            };
            assert_eq!(sources(r, "claude-code:reply"), expected);
        }));
    }
}

/// A compaction file that holds the finished form of a streaming answer
/// supplies its content; the main session keeps the message, its place and
/// its parent. Another continuation, or another kind of session, does not.
#[test]
fn a_compaction_completes_only_the_answer_it_continues() {
    let mut call = call_message("call", "c1");
    call.at = Timestamp::from_unix_ms(2_000);
    call.usage.output = Some(2);
    call.blocks.push(text("Found the"));
    let finished = |second: Block| {
        let mut answer = call.clone();
        answer.session = sid("replay");
        answer.parent = Some(id("replay-root"));
        answer.stop_reason = Some("tool_use".into());
        answer.model = Some("complete-model".into());
        answer.usage.output = Some(11);
        answer.blocks[1] = second;
        answer
    };
    let extended = finished(text("Found the matching record."));
    let mut another_block = finished(call.blocks[1].clone());
    another_block
        .blocks
        .extend(call_message("call", "c2").blocks);
    let mut another_call = extended.clone();
    another_call.blocks[0] = call_message("call", "other-call").blocks.remove(0);
    let compaction = |kind: SessionKind, response: &str, answer: &Message| {
        let mut root = text_message("replay-root", "replay", Role::User, "Replay context", None);
        root.prompt_kind = None;
        let mut copied = prompt("a", "first", 1_000);
        copied.session = sid("replay");
        copied.prompt_kind = None;
        let mut replay = session("claude-code:replay");
        replay.kind = kind;
        let mut part = states(vec![replay], vec![root, copied, answer.clone()]);
        part.stated.messages[2].response = Some(response.into());
        part
    };
    let compacted = SessionKind::Compaction;
    let whole = |answer: &Message| compaction(compacted, "response-1", answer);
    let input = |part: Part| input("compaction-log", Route::Live, vec![part]);
    let rival = || {
        let mut part = whole(&finished(text("Found the older record.")));
        part.stated.messages.drain(..2);
        part
    };
    let empty = || {
        let mut part = rival();
        part.stated.messages.clear();
        part
    };
    let dropped = || {
        let mut part = whole(&extended);
        part.stated.messages.pop();
        part
    };
    let another = |part: Part| crate::fixture::arrivals::input("another", Route::Live, vec![part]);
    for (name, parent, replays, supplied) in [
        (
            "extended text",
            true,
            vec![input(whole(&extended))],
            Some(&extended),
        ),
        (
            "another block",
            true,
            vec![input(whole(&another_block))],
            Some(&another_block),
        ),
        (
            "parent unstated",
            false,
            vec![input(whole(&extended))],
            Some(&extended),
        ),
        (
            "different text",
            true,
            vec![input(whole(&finished(text("Nothing matched."))))],
            None,
        ),
        (
            "different call",
            true,
            vec![input(whole(&another_call))],
            None,
        ),
        (
            "different response",
            true,
            vec![input(compaction(compacted, "response-2", &extended))],
            None,
        ),
        (
            "other work session",
            true,
            vec![input(compaction(
                SessionKind::Sidechain,
                "response-1",
                &extended,
            ))],
            None,
        ),
        (
            "two different completions",
            true,
            vec![input(whole(&extended)), another(rival())],
            None,
        ),
        (
            "the rival withdrawn",
            true,
            vec![
                input(whole(&extended)),
                once(vec![rival()], another(empty())),
            ],
            Some(&extended),
        ),
        (
            "the completion withdrawn",
            true,
            vec![once(vec![whole(&extended)], input(dropped()))],
            None,
        ),
    ] {
        let mut main = call.clone();
        main.parent = parent.then(|| id("a"));
        let mut result = prompt("result", "", 3_000);
        result.parent = Some(id("call"));
        result.blocks = vec![crate::fixture::writer::result_block(
            "c1",
            ToolOutcome::Ok,
            "done",
        )];
        let mut original = in_s(vec![prompt("a", "first", 1_000), main.clone(), result]);
        original.stated.messages[1].response = Some("response-1".into());
        let mut leaf = crate::fixture::writer::event(
            "claude-code:s",
            "active_leaf",
            4_000,
            Some("claude-code:result"),
        );
        leaf.range = Some((90, 99));
        original.stated.events.push(leaf.into());
        let mut inputs = vec![crate::fixture::arrivals::input(
            "work-log",
            Route::Live,
            vec![original],
        )];
        let compactions = replays.len();
        inputs.extend(replays);
        let supplier = supplied.unwrap_or(&main).clone();
        let promoted = supplied.is_some();
        let calls_twice = name == "another block";
        check(&Case::new(name, world(inputs), move |r| {
            let messages = shown(r, "claude-code:s");
            assert_eq!(ids(&messages), ["a", "call", "result"]);
            assert_eq!(messages[0].prompt_kind, Some(PromptKind::Prose));
            let answer = &messages[1];
            assert_eq!(answer.parent, main.parent);
            assert_eq!(answer.blocks, supplier.blocks);
            assert_eq!(answer.stop_reason, supplier.stop_reason);
            assert_eq!(answer.model, supplier.model);
            assert_eq!(answer.usage, supplier.usage);
            assert_eq!(ids(&shown(r, "claude-code:replay")), ["replay-root"]);
            let on_path = r
                .query(
                    "SELECT id FROM message WHERE on_active_path=1 ORDER BY id",
                    &[],
                )
                .unwrap();
            let path = ["a", "call", "result"].map(|name| json!({"id": id(name)}));
            assert_eq!(on_path, path[usize::from(!parent)..]);
            let result = r.message_tool_pair(&id("call"), 0).unwrap().unwrap().result;
            assert_eq!(result.unwrap().source.message, Some(id("result")));
            let second = r.message_tool_pair(&id("call"), 2).unwrap();
            assert_eq!(second.is_some(), calls_twice);
            let withdrawn = name == "the completion withdrawn";
            let in_progress = r
                .query(
                    "SELECT in_progress FROM message WHERE id='claude-code:call'",
                    &[],
                )
                .unwrap();
            assert_eq!(in_progress[0]["in_progress"], i64::from(withdrawn));
            let shown_from = sources(r, "claude-code:call");
            if promoted {
                assert_eq!(shown_from[0], "compaction-log 30..35 shown");
                let kept = if parent { " parent" } else { "" };
                assert_eq!(shown_from[1], format!("work-log 20..25{kept}"));
            } else {
                assert_eq!(shown_from[0], "work-log 20..25 shown");
            }
            let stated = if withdrawn || name == "the rival withdrawn" {
                compactions
            } else {
                compactions + 1
            };
            assert_eq!(shown_from.len(), stated);
        }));
    }
}

const SHARED_NODE: &str = "chatgpt:shared";

/// A ChatGPT message every conversation here states by the same ID.
fn node(conversation: &str, words: Option<&str>) -> Message {
    let mut message = text_message("shared", "s", Role::Assistant, "", None);
    message.id = MessageId::parse(SHARED_NODE).unwrap();
    message.session = SessionId::parse(&format!("chatgpt:{conversation}")).unwrap();
    message.set_time(None);
    message.blocks = words.into_iter().map(text).collect();
    message
}

fn conversation(name: &str, started: Option<i64>) -> Session {
    let mut facts = session(&format!("chatgpt:{name}"));
    facts.started = started.and_then(Timestamp::from_unix_ms);
    if started.is_some() {
        facts.started_quality = TimeQuality::Intrinsic;
    }
    facts
}

fn chatgpt(name: &'static str, route: Route, parts: Vec<Part>) -> Input {
    Input {
        format: "chatgpt",
        ..input(name, route, parts)
    }
}

/// A branched conversation restates its original's message. The branch was
/// created after the message, so the original owns it, and supplies the model
/// the branch's better-ranked statement lacks; the parent the branch names is shown
/// while the branch states that parent. Equal starts leave the message with
/// the content's conversation, unless a source records the copy.
#[test]
fn a_message_older_than_the_branch_belongs_to_the_original() {
    let parent = || MessageId::parse("chatgpt:parent").unwrap();
    let stated = |conversation: &str| {
        let mut shared = prompt("shared", "same words", 1_000);
        shared.id = MessageId::parse(SHARED_NODE).unwrap();
        shared.session = SessionId::parse(&format!("chatgpt:{conversation}")).unwrap();
        shared
    };
    let branch = |parts: u8| {
        let mut shared = stated("branch");
        shared.parent = Some(parent());
        let mut all = vec![states(
            vec![conversation("branch", Some(3_000))],
            vec![shared],
        )];
        let mut earlier = prompt("parent", "earlier", 500);
        earlier.id = parent();
        earlier.session = SessionId::parse("chatgpt:branch").unwrap();
        all.push(states(vec![], vec![earlier]));
        all.push(states(vec![conversation("branch", Some(0))], vec![]));
        let mut copied = states(vec![], vec![]);
        copied
            .stated
            .copies
            .push(polylogue_model::CopyObservation::Member {
                run: polylogue_model::CopyRun {
                    parent: SessionId::parse("chatgpt:original").unwrap(),
                    child: SessionId::parse("chatgpt:branch").unwrap(),
                    mode: polylogue_model::CopyMode::Listed,
                    source: None,
                },
                message: MessageId::parse(SHARED_NODE).unwrap(),
                agreeing_blocks: None,
                position: [310, 0],
            });
        all.push(copied);
        all.truncate(parts.into());
        chatgpt("branch", Route::Live, all)
    };
    let without = |mut input: Input, part: usize| {
        input.older = Some(input.parts.clone());
        input.parts[part].stated.messages.clear();
        input
    };
    let repeat = || {
        let mut again = branch(1);
        again.name = "another-branch";
        again
    };
    let both = ["branch 10..15 shown", "original 10..15 model"];
    for (name, branches, owner, resolved, from) in [
        (
            "branch alone resolves nothing",
            vec![branch(1)],
            "original",
            false,
            both.to_vec(),
        ),
        (
            "the branch states the parent",
            vec![branch(2)],
            "original",
            true,
            both.to_vec(),
        ),
        (
            "the parent is withdrawn",
            vec![without(branch(2), 1)],
            "original",
            false,
            both.to_vec(),
        ),
        (
            "equal starts",
            vec![branch(3)],
            "branch",
            true,
            both.to_vec(),
        ),
        (
            "a recorded copy",
            vec![branch(4)],
            "original",
            true,
            both.to_vec(),
        ),
        (
            "a second copy of the branch",
            vec![branch(1), repeat()],
            "original",
            false,
            vec![
                "another-branch 10..15 shown",
                "branch 10..15",
                "original 10..15 model",
            ],
        ),
        (
            "the second copy is withdrawn",
            vec![branch(1), without(repeat(), 0)],
            "original",
            false,
            both.to_vec(),
        ),
        (
            "the branch no longer states it",
            vec![without(branch(1), 0)],
            "original",
            false,
            vec!["original 10..15 shown"],
        ),
    ] {
        let mut owned = stated("original");
        owned.model = Some("source-model".into());
        let mut inputs = branches;
        inputs.push(chatgpt(
            "original",
            Route::Capture,
            vec![states(vec![conversation("original", Some(0))], vec![owned])],
        ));
        let case = Case::new(name, world(inputs), move |r| {
            let shared = MessageId::parse(SHARED_NODE).unwrap();
            let messages = shown(r, &format!("chatgpt:{owner}"));
            let message = messages.iter().find(|m| m.id == shared).unwrap();
            assert_eq!(message.text(), "same words");
            assert_eq!(message.model.as_deref(), Some("source-model"));
            assert_eq!(message.parent, resolved.then(parent));
            assert_eq!(sources(r, SHARED_NODE), from);
            if owner == "branch" || from.len() == 1 {
                return;
            }
            // Read in either conversation, it is the branch's statement,
            // which the branch inherits.
            for (name, inherited) in [("original", false), ("branch", true)] {
                let mut stated = Vec::new();
                r.select_messages(&SessionId::parse(&format!("chatgpt:{name}")).unwrap(), true)
                    .unwrap()
                    .visit_with_sources(Default::default(), |message, parse| {
                        if message.id == shared {
                            stated.push((message.session, message.model, parse.inherited));
                        }
                        std::ops::ControlFlow::Continue(())
                    })
                    .unwrap();
                let branch = SessionId::parse("chatgpt:branch").unwrap();
                assert_eq!(stated, [(branch, None, inherited)]);
            }
        });
        // Until the original arrives the message is the branch's own.
        check(&case.after(&[part(0, 0)], |r| {
            assert_eq!(texts(r, "chatgpt:branch"), ["same words"]);
        }));
    }
}

/// Two conversations of one input state a message with different words;
/// when one no longer does, the message is the other's.
#[test]
fn a_joint_input_withdraws_each_conversations_statement_alone() {
    let reading = |kept: &[&str]| {
        let mut part = states(
            vec![
                conversation("original", Some(0)),
                conversation("branch", Some(3_000)),
            ],
            vec![
                node("original", Some("original")),
                node("branch", Some("branch")),
            ],
        );
        part.stated
            .messages
            .retain(|row| kept.contains(&row.message.session.native().as_str()));
        part
    };
    for (kept, from) in [
        ("original", "both 10..15 shown"),
        ("branch", "both 20..25 shown"),
    ] {
        check(&Case::new(
            "one of two statements stays",
            world(vec![once(
                vec![reading(&["original", "branch"])],
                chatgpt("both", Route::Live, vec![reading(&[kept])]),
            )]),
            move |r| {
                assert_eq!(texts(r, &format!("chatgpt:{kept}")), [kept]);
                assert_eq!(sources(r, SHARED_NODE), [from]);
            },
        ));
    }
}

/// In a joint export the conversations that state a message without content
/// lend it their fields, each credited with what it lent; the statement
/// that supplies the content reads back as it was made.
#[test]
fn a_joint_exports_empty_statements_lend_their_fields() {
    let body = || node("original", Some("original answer"));
    let export = |lenders: Vec<Message>| {
        states(
            ["original", "branch", "sibling"]
                .map(|name| conversation(name, None))
                .to_vec(),
            [vec![body()], lenders].concat(),
        )
    };
    let lent = |name: &str, time: Option<i64>, model: Option<&str>, output: Option<u64>| {
        let mut message = node(name, None);
        if let Some(time) = time {
            message.at = Timestamp::from_unix_ms(time);
            message.at_quality = TimeQuality::Intrinsic;
            message.at_precision = Some(Precision::Second);
        }
        message.model = model.map(str::to_owned);
        message.usage.output = output;
        message
    };
    let one = |time, model| export(vec![lent("branch", Some(time), Some(model), Some(17))]);
    let two = |model_from: &str, usage_from: &str| {
        let mut lenders = vec![
            lent(model_from, None, Some("second"), None),
            lent(usage_from, None, None, Some(17)),
        ];
        lenders.sort_by_key(|message| message.session.to_string());
        export(lenders)
    };
    let timed = "import 20..25 model time usage";
    let model = "import 20..25 model";
    for (name, older, part, time, lends, from) in [
        (
            "one lender",
            None,
            one(1_000, "second"),
            Some(1_000),
            true,
            vec![timed],
        ),
        (
            "its fields change",
            Some(one(1_000, "first")),
            one(2_000, "second"),
            Some(2_000),
            true,
            vec![timed],
        ),
        (
            "it leaves",
            Some(one(1_000, "first")),
            export(vec![]),
            None,
            false,
            vec![],
        ),
        (
            "two lenders",
            None,
            two("branch", "sibling"),
            None,
            true,
            vec![model, "import 30..35 usage"],
        ),
        (
            "they change places",
            Some(two("branch", "sibling")),
            two("sibling", "branch"),
            None,
            true,
            vec!["import 20..25 usage", "import 30..35 model"],
        ),
    ] {
        let export = Input {
            older: older.map(|part| vec![part]),
            ..chatgpt("x", Route::Export, vec![part])
        };
        check(&Case::new(name, world(vec![export]), move |r| {
            let mut expected = body();
            if let Some(time) = time {
                expected.at = Timestamp::from_unix_ms(time);
                expected.at_quality = TimeQuality::Intrinsic;
                expected.at_precision = Some(Precision::Second);
            }
            if lends {
                expected.model = Some("second".into());
                expected.usage.output = Some(17);
            }
            assert_eq!(shown(r, "chatgpt:original"), [expected]);
            assert_eq!(
                sources(r, SHARED_NODE),
                [vec!["import 10..15 shown"], from.clone()].concat()
            );
            let id = MessageId::parse(SHARED_NODE).unwrap();
            let (stated, _) = r.message_with_block_selection(&id).unwrap().unwrap();
            assert_eq!(stated, body());
        }));
    }
}

/// Statements that hold different blocks of a message show their union, and
/// another statement lends its fields only when it agrees with the whole
/// union. With one block missing nothing agrees.
#[test]
fn fields_are_lent_only_by_a_statement_that_agrees_with_every_block() {
    let full = node("original", Some("first"));
    let full = Message {
        blocks: vec![text("first"), text("second")],
        ..full
    };
    let fragment = |words: Block, ordinal: u64| {
        let mut message = full.clone();
        message.blocks = vec![words];
        let selection = ShownBlocks {
            source_version: full.content_hash().unwrap(),
            block_count: 2,
            block_ordinals: vec![ordinal],
        };
        (message, selection)
    };
    let part = |fragment: Option<(Message, ShownBlocks)>, others: Vec<Message>| {
        let (messages, selections): (Vec<_>, Vec<_>) = fragment.into_iter().unzip();
        let mut part = states(
            vec![conversation("original", None), conversation("branch", None)],
            [messages, others].concat(),
        );
        for (row, selection) in part.stated.messages.iter_mut().zip(selections) {
            row.attributes.block_selection = Some(selection);
        }
        part
    };
    let lender = |blocks: Vec<Block>| {
        let mut message = node("branch", None);
        message.blocks = blocks;
        message.model = Some("lent-model".into());
        message.usage.output = Some(1);
        message
    };
    let (first, second) = (
        || fragment(text("first"), 0),
        || fragment(text("second"), 1),
    );
    let mut finished = node("original", Some("first"));
    finished.model = Some("short-finished".into());
    finished.stop_reason = Some("end_turn".into());
    let finished = || {
        chatgpt(
            "finished",
            Route::Recorded,
            vec![part(None, vec![finished.clone()])],
        )
    };
    let short = || lender(vec![text("first")]);
    let whole = || lender(full.blocks.clone());
    let mut with_fields = full.clone();
    with_fields.model = whole().model;
    with_fields.usage = whole().usage;
    let before = || Some(vec![part(Some(second()), vec![short()])]);
    for (name, older, export, others, expected) in [
        (
            "a shorter lender",
            None,
            part(Some(second()), vec![short()]),
            vec![],
            full.clone(),
        ),
        (
            "a shorter finished statement",
            None,
            part(Some(second()), vec![short()]),
            vec![finished()],
            full.clone(),
        ),
        (
            "a lender of both blocks",
            before(),
            part(Some(second()), vec![whole()]),
            vec![],
            with_fields,
        ),
        (
            "a block is missing",
            before(),
            part(None, vec![short()]),
            vec![],
            first().0,
        ),
        (
            "no lender",
            before(),
            part(Some(second()), vec![]),
            vec![],
            full.clone(),
        ),
    ] {
        let mut inputs = vec![
            chatgpt("capture", Route::Capture, vec![part(Some(first()), vec![])]),
            Input {
                older,
                ..chatgpt("x", Route::Export, vec![export])
            },
        ];
        inputs.extend(others);
        check(&Case::new(name, world(inputs), move |r| {
            assert_eq!(
                shown(r, "chatgpt:original"),
                std::slice::from_ref(&expected)
            );
        }));
    }

    // Within one chain the first statement stands, or the last in a chain
    // whose records restate whole conversations; the fragments of the
    // chosen version join.
    let mut original = node("original", Some("original"));
    original.at = Timestamp::from_unix_ms(100);
    for repeats in [false, true] {
        let mut chain = part(Some(first()), vec![second().0]);
        chain.stated.messages[1].attributes.block_selection = Some(second().1);
        let first_said = part(None, vec![original.clone()]).stated.messages;
        for row in &mut chain.stated.messages {
            row.offset += 10;
            row.end += 10;
        }
        chain.stated.messages = [first_said, chain.stated.messages].concat();
        let source = Input {
            repeats,
            ..chatgpt("source", Route::Live, vec![chain])
        };
        let expected = if repeats { &full } else { &original }.clone();
        check(&Case::new(
            "one chain, two versions",
            world(vec![source]),
            move |r| {
                assert_eq!(
                    shown(r, "chatgpt:original"),
                    std::slice::from_ref(&expected)
                );
            },
        ));
    }
    // A fragment that replaces a whole statement takes nothing from it, also
    // where its words differ.
    for words in ["first", "mistaken"] {
        let stated = fragment(text(words), 0);
        let source = once(
            vec![part(None, vec![full.clone()])],
            chatgpt(
                "source",
                Route::Live,
                vec![part(Some(stated.clone()), vec![])],
            ),
        );
        check(&Case::new(
            "a fragment after the whole",
            world(vec![source]),
            move |r| {
                let found = r.message_with_block_selection(&stated.0.id).unwrap();
                assert_eq!(found, Some(stated.clone()));
            },
        ));
    }
}

/// A message without a time stays with the message before it, by whatever
/// time the chain states at last: another input's timed messages show where
/// it stands.
#[test]
fn untimed_messages_move_with_the_times_stated_before_them() {
    let ordered = |rows: Vec<(&str, &str, u64, Option<i64>)>| {
        let messages = rows.iter().map(|(name, session, _, at)| {
            let mut message = text_message(name, session, Role::User, name, Some("end_turn"));
            message.at = at.and_then(Timestamp::from_unix_ms);
            if at.is_none() {
                message.set_time(None);
            }
            message
        });
        let sessions = ["claude-code:s", "claude-code:other"].map(session);
        let mut part = states(sessions.to_vec(), messages.collect());
        for (row, stated) in part.stated.messages.iter_mut().zip(&rows) {
            row.attributes.order = Some(stated.2);
        }
        part
    };
    let source = once(
        vec![
            ordered(vec![
                ("zero", "s", 1, Some(0)),
                ("moved", "s", 2, Some(50)),
                ("gone", "s", 2, Some(80)),
            ]),
            ordered(vec![("after", "s", 3, None), ("other", "other", 4, None)]),
        ],
        input(
            "source",
            Route::Live,
            vec![
                ordered(vec![
                    ("zero", "s", 1, Some(0)),
                    ("moved", "other", 2, Some(50)),
                ]),
                ordered(vec![("after", "s", 3, None), ("other", "other", 4, None)]),
            ],
        ),
    );
    check(&Case::new(
        "the latest time before it is withdrawn",
        world(vec![
            source,
            live("clock", vec![prompt("clock", "clock", 60)]),
        ]),
        |r| {
            assert_eq!(ids(&shown(r, "claude-code:s")), ["zero", "after", "clock"]);
            assert_eq!(ids(&shown(r, "claude-code:other")), ["moved", "other"]);
        },
    ));

    // Many messages at one stated position, so a page of the chain ends
    // among them, and a later part puts one more there.
    let names: Vec<String> = (0..270).map(|n| format!("m{n:03}")).collect();
    let mut rows: Vec<(&str, &str, u64, Option<i64>)> = names
        .iter()
        .rev()
        .map(|name| {
            let at = match name.as_str() {
                "m001" => Some(0),
                "m267" => Some(20),
                _ => None,
            };
            (name.as_str(), "s", 7, at)
        })
        .collect();
    rows.push(("tail", "s", 8, None));
    let mut opening = ordered(rows);
    for (n, row) in (0..).zip(&mut opening.stated.messages) {
        row.offset = if n < 270 { 10 } else { 20 };
        row.end = row.offset;
    }
    let source = input(
        "source",
        Route::Live,
        vec![opening, ordered(vec![("m001a", "s", 7, Some(9))])],
    );
    let clocks = live(
        "clock",
        vec![prompt("five", "five", 5), prompt("ten", "ten", 10)],
    );
    // Until it arrives they all stand at the time stated before them.
    let mut opening: Vec<String> = names[..267].to_vec();
    opening.extend(["five", "ten", "m267", "m268", "m269", "tail"].map(str::to_owned));
    let shows = move |r: &Reader<'_>| {
        let expected: Vec<&str> = [
            &["m000", "m001", "five", "m001a"][..],
            &names[2..267].iter().map(String::as_str).collect::<Vec<_>>(),
            &["ten", "m267", "m268", "m269", "tail"],
        ]
        .concat();
        assert_eq!(ids(&shown(r, "claude-code:s")), expected);
    };
    check(
        &Case::new(
            "an insert among equal positions",
            world(vec![source, clocks]),
            shows,
        )
        .after(&[part(0, 0), part(1, 0)], move |r| {
            assert_eq!(ids(&shown(r, "claude-code:s")), opening);
        }),
    );
}

/// A reader opened before a write keeps its whole answer after it.
#[test]
fn an_open_reader_keeps_its_answer_through_a_write() {
    let w = test_archive();
    let page = vec![row(10, prompt("a", "as the page showed it", 1_000))];
    let page = batch("capture", Route::Capture, 0, page, &["s"]);
    w.store_reading(page, Some(&[b'c'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = w.reads().unwrap();
    let answer = |r: &Reader<'_>| {
        let lines = r.item_index(&sid("s")).unwrap();
        (
            shown(r, "claude-code:s"),
            sources(r, "claude-code:a"),
            lines,
        )
    };
    let open = pool.reader().unwrap();
    let before = answer(&open);
    let live = batch(
        "live",
        Route::Live,
        0,
        vec![
            row(10, prompt("a", "as the tool wrote it", 1_000)),
            row(20, prompt("b", "second", 2_000)),
        ],
        &["s"],
    );
    w.store_reading(live, Some(&[b'l'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(answer(&open), before);
    assert_eq!(
        texts(&pool.reader().unwrap(), "claude-code:s"),
        ["as the tool wrote it", "second"]
    );
}
