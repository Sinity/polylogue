//! Particular sequences of arrivals, each stored in the orders named and
//! compared with one build of the final parses.
use super::*;
use std::collections::BTreeMap;

fn records_the_copy() -> Option<Header> {
    Some(Header {
        subagent: false,
        title: None,
        records_copy: true,
        in_directory: false,
    })
}

fn titled(title: u8) -> Option<Header> {
    Some(Header {
        subagent: false,
        title: Some(title),
        records_copy: false,
        in_directory: false,
    })
}

fn blocks(name: &str, ordinals: &[u64]) -> Turn {
    turn(name, None, Body::Blocks(ordinals.to_vec()))
}

#[test]
fn a_replaced_parent_stops_supporting_other_messages_before_recomposition() {
    let parent = |name, at, text, in_copy, output_tokens, call_elsewhere, order| Turn {
        parent: Some(in_copy),
        output_tokens,
        call_elsewhere,
        order,
        ..turn(name, at, Body::Text(text))
    };
    let doc = |id, time| Doc {
        id,
        text: 1,
        time: Some(time),
    };
    let world = World {
        inputs: vec![
            Input {
                session: "c",
                older: Some(vec![Part {
                    turns: vec![parent("t2", None, 0, false, None, false, 0)],
                    ..Part::default()
                }]),
                ..input(
                    "a",
                    Route::Live,
                    vec![Part {
                        turns: vec![parent("t3", None, 0, false, None, false, 0)],
                        ..Part::default()
                    }],
                )
            },
            input(
                "b",
                Route::Capture,
                vec![Part {
                    turns: vec![Turn {
                        output_tokens: Some(1),
                        call_elsewhere: true,
                        order: 6,
                        ..blocks("t3", &[0, 1, 2, 3])
                    }],
                    header: Some(Header {
                        subagent: true,
                        title: None,
                        records_copy: true,
                        in_directory: true,
                    }),
                    events: vec![StatedEvent {
                        after_elsewhere: true,
                        ..event_after(Some("t0"), false, None, 0)
                    }],
                    documents: vec![doc(1, 1_000)],
                    ..Part::default()
                }],
            ),
            Input {
                reparsed: true,
                ..input(
                    "b3",
                    Route::Capture,
                    vec![Part {
                        turns: vec![
                            parent("t0", Some(2_000), 0, true, None, true, 0),
                            parent("t2", None, 0, true, Some(1), false, 7),
                        ],
                        events: vec![event_after(Some("t1"), false, Some(1_500), 0)],
                        documents: vec![doc(0, 2_000)],
                        ..Part::default()
                    }],
                )
            },
            Input {
                session: "c",
                reparsed: true,
                delivered: true,
                ..input(
                    "x",
                    Route::Export,
                    vec![Part {
                        turns: vec![parent("t3", Some(3_000), 1, true, None, true, 1)],
                        documents: vec![doc(0, 2_000)],
                        outcomes: vec![Outcome {
                            name: "t0".into(),
                            native_call: true,
                            failed: false,
                            result_at: None,
                        }],
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let order = [
        part(3, 0),
        Op::Replace { input: 3 },
        part(2, 0),
        Op::Replace { input: 2 },
        part(1, 0),
        part(0, 0),
        Op::Replace { input: 0 },
    ];
    let reference = built_once(&world);
    let candidate = stored(
        &world,
        &order,
        &Schedule {
            flush: vec![false],
            derive: vec![false],
            ..Schedule::flushed()
        },
    );
    let parent_route = |archive| {
        query(
            archive,
            "SELECT m.parent_id, i.route, i.id AS input
             FROM message m JOIN message_route r ON r.message_pk=m.pk
             JOIN message_parse donor ON donor.pk=r.statement_pk
             JOIN input_key i ON i.pk=donor.input_pk
             WHERE m.id='claude-code:s~t3' AND r.field_group='parent'",
        )
    };
    // Both raw parents render as s~t2. Their source credit must come from
    // the export, whose parent alone has a ancestor in this cut.
    assert_eq!(
        parent_route(&reference),
        [json!({
            "parent_id":"claude-code:s~t2", "route":"export",
            "input":polylogue_model::BlobHash::of(&bytes("x", 0)).to_string(),
        })]
    );
    assert_eq!(parent_route(&candidate), parent_route(&reference));
    assert_eq!(differences(&reference, &candidate), "");
}

#[test]
fn a_late_ancestor_changes_the_credited_parent_of_an_existing_message() {
    let in_copy = |name, route, turns| Input {
        session: "c",
        ..input(name, route, turns)
    };
    let world = World {
        inputs: vec![
            in_copy(
                "a",
                Route::Live,
                vec![Part {
                    turns: vec![Turn {
                        parent: Some(false),
                        ..turn("t1", None, Body::Text(0))
                    }],
                    ..Part::default()
                }],
            ),
            in_copy(
                "b",
                Route::Capture,
                vec![stating(vec![Turn {
                    parent: Some(true),
                    ..turn("t2", Some(1_000), Body::Text(0))
                }])],
            ),
            in_copy(
                "x",
                Route::Export,
                vec![Part {
                    turns: vec![
                        turn("t0", Some(2_000), Body::Text(1)),
                        Turn {
                            parent: Some(false),
                            ..turn("t2", None, Body::Text(0))
                        },
                    ],
                    ..Part::default()
                }],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(&world, &[vec![part(2, 0), part(1, 0), part(0, 0)]]);
    assert_eq!(
        query(
            &w,
            "SELECT m.parent_id, i.id AS content, p.route AS parent_route
             FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk
             JOIN message_route r ON r.message_pk=m.pk AND r.field_group='parent'
             JOIN message_parse donor ON donor.pk=r.statement_pk
             JOIN input_key p ON p.pk=donor.input_pk WHERE m.id='claude-code:c~t2'",
        ),
        [json!({"parent_id":"claude-code:c~t1","content":"b","parent_route":"export"})]
    );
}

/// Two sources each hold one block of a message, and the blocks have no
/// words: the union shows both blocks, in either order and whether or not
/// the first was composed before the second arrived.
#[test]
fn statements_holding_other_blocks_of_one_message_show_their_union() {
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![stating(vec![blocks("t0", &[0])])]),
            input("b", Route::Live, vec![stating(vec![blocks("t0", &[1])])]),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT position, source_position FROM block ORDER BY position"
        ),
        [
            json!({"position": 0, "source_position": null}),
            json!({"position": 1, "source_position": null}),
        ]
    );
}

/// One of the two sources is parsed again and no longer holds the message:
/// the block it held leaves, and the other's stays.
#[test]
fn a_source_that_stops_stating_its_block_takes_it_from_the_union() {
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![stating(vec![blocks("t0", &[0])])]),
            Input {
                older: Some(vec![stating(vec![blocks("t0", &[1])])]),
                ..input("b", Route::Live, vec![stating(Vec::new())])
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), Op::Replace { input: 1 }],
            vec![part(1, 0), part(0, 0), Op::Replace { input: 1 }],
            vec![part(1, 0), Op::Replace { input: 1 }, part(0, 0)],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT position, source_position FROM block ORDER BY position"
        ),
        [json!({"position": 0, "source_position": null})]
    );
}

/// A source parsed again holds another block of the message than before,
/// with the same words: the shown block is the one it holds now.
#[test]
fn a_source_parsed_again_with_another_block_shows_that_block() {
    let world = World {
        inputs: vec![Input {
            older: Some(vec![stating(vec![blocks("t0", &[0])])]),
            ..input("a", Route::Live, vec![stating(vec![blocks("t0", &[1])])])
        }],
        ..World::default()
    };
    let w = assert_orders_agree(&world, &[vec![part(0, 0), Op::Replace { input: 0 }]]);
    assert_eq!(
        query(
            &w,
            "SELECT position, source_position FROM block ORDER BY position"
        ),
        [json!({"position": 0, "source_position": "1"})]
    );
    use crate::query::fields::{Aliases, FieldId, expr};
    let aliases = Aliases {
        cb: "b".into(),
        ..Aliases::plain()
    };
    for field in [FieldId::BlocksId, FieldId::ToolCallsBlock] {
        let reference = expr(field, &aliases, 0).unwrap();
        let rows = query(
            &w,
            &format!("SELECT {reference} AS ref FROM block b JOIN message m ON m.pk=b.message_pk"),
        );
        assert!(rows[0]["ref"].as_str().unwrap().ends_with("#1"));
    }
}

/// A message of the session names its parent and a call by names of the
/// copy that no statement of the copy declares. Whenever the session's
/// record of the copy arrives, they are kept as the source wrote them.
#[test]
fn a_parent_and_a_call_named_in_an_unstated_copy_message_are_kept_in_every_order() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![Turn {
                    parent: Some(true),
                    call_elsewhere: true,
                    ..turn("t1", Some(1_000), Body::Result)
                }])],
            ),
            input(
                "b",
                Route::Live,
                vec![Part {
                    header: records_the_copy(),
                    ..Part::default()
                }],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.parent_id, b.call_id FROM message m JOIN block b ON b.message_pk = m.pk"
        ),
        [json!({"parent_id": "claude-code:c~t0", "call_id": "c~t0:code1"})]
    );
}

/// Two sources state a message and give the session different titles. One
/// is parsed again and no longer holds the message, after the session's
/// summaries were derived: the title is the one a build of the final
/// parses gives. The source that stays is the one whose input the
/// message's place in the session is taken from, so the message's row does
/// not change when the other leaves.
#[test]
fn a_source_that_stops_stating_a_message_no_longer_counts_for_the_title() {
    let said = |title| Part {
        header: titled(title),
        ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
    };
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![said(0)]),
            Input {
                older: Some(vec![said(1)]),
                ..input(
                    "c",
                    Route::Capture,
                    vec![Part {
                        header: titled(1),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0), Op::Replace { input: 1 }]],
    );
    assert_eq!(
        query(&w, "SELECT title FROM session"),
        [json!({"title": "title 0"})]
    );
}

/// The copy's message is shown in the session that records it, beside the
/// session's own statement, and the copy's input states a title for the
/// session too. A second session then records the copy: the copy's
/// message leaves the first session, and with it the time that made the
/// copy's title the latest.
#[test]
fn a_copy_claimed_by_a_second_session_leaves_the_firsts_summaries() {
    let said = |title| Part {
        header: Some(Header {
            subagent: false,
            title: Some(title),
            records_copy: title == 0,
            in_directory: false,
        }),
        ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
    };
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![said(0)]),
            Input {
                session: "c",
                ..input(
                    "c",
                    Route::Capture,
                    vec![Part {
                        header: header(),
                        other_session: Some(("s", titled(1).unwrap())),
                        ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
                    }],
                )
            },
            Input {
                session: "o",
                ..input(
                    "o",
                    Route::Live,
                    vec![Part {
                        header: records_the_copy(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), part(2, 0)],
            vec![part(0, 0), part(2, 0), part(1, 0)],
        ],
    );
    assert_eq!(
        query(&w, "SELECT title FROM session WHERE id = 'claude-code:s'"),
        [json!({"title": "title 0"})]
    );
}

/// The copy's statement is the one shown, in the session that records the
/// copy; a second session then records the copy too, and the message is
/// shown in both sessions again, whichever of them is composed first.
#[test]
fn a_copy_shown_in_a_session_returns_to_itself_when_a_second_session_claims_it() {
    let world = World {
        inputs: vec![
            Input {
                session: "c",
                ..input(
                    "a",
                    Route::Live,
                    vec![stating(vec![turn("t0", Some(1_000), Body::Text(0))])],
                )
            },
            input(
                "x",
                Route::Export,
                vec![Part {
                    header: records_the_copy(),
                    ..stating(vec![turn("t0", Some(1_000), Body::Text(1))])
                }],
            ),
            Input {
                session: "o",
                ..input(
                    "o",
                    Route::Live,
                    vec![Part {
                        header: records_the_copy(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(1, 0), part(0, 0), part(2, 0)],
            vec![part(0, 0), part(1, 0), part(2, 0)],
        ],
    );
    assert_eq!(
        query(&w, "SELECT id FROM message ORDER BY id"),
        [
            json!({"id": "claude-code:c~t0"}),
            json!({"id": "claude-code:s~t0"}),
        ]
    );
}

/// One step states an event twice: once following a name of the copy and
/// once following the session's message. No statement of the copy declares
/// that name, so it is not renamed with the copy: the two events stay two,
/// the copy's unresolved, in every order.
#[test]
fn one_step_stating_an_event_after_an_unstated_copy_name_keeps_two_rows() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![
                    Part {
                        header: records_the_copy(),
                        ..Part::default()
                    },
                    Part {
                        events: vec![
                            StatedEvent {
                                after_elsewhere: true,
                                ..event_after(Some("t3"), false, None, 0)
                            },
                            event_after(Some("t3"), false, None, 0),
                        ],
                        ..Part::default()
                    },
                ],
            ),
            input(
                "b",
                Route::Capture,
                vec![stating(vec![
                    turn("t2", None, Body::Text(0)),
                    turn("t3", None, Body::Text(0)),
                ])],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(0, 1), part(1, 0)],
            vec![part(1, 0), part(0, 0), part(0, 1)],
            vec![part(0, 0), part(1, 0), part(0, 1)],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT e.position, (SELECT count(*) FROM event_parse) AS statements FROM event e"
        ),
        [
            json!({"position": 0, "statements": 2}),
            json!({"position": 10, "statements": 2})
        ]
    );
}

/// A chain is parsed again in two steps. The first states a message
/// without the time the earlier parser gave it; the second states one that
/// takes its order from the chain's statements before it.
#[test]
fn a_time_the_new_parse_dropped_does_not_order_its_later_messages() {
    let world = World {
        inputs: vec![Input {
            repeats: true,
            older: Some(vec![
                stating(vec![turn("t0", Some(3_000), Body::Text(0))]),
                stating(Vec::new()),
            ]),
            ..input(
                "a",
                Route::Live,
                vec![
                    stating(vec![turn("t0", None, Body::Text(0))]),
                    stating(vec![turn("t1", None, Body::Text(0))]),
                ],
            )
        }],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(0, 1), Op::Replace { input: 0 }]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, chosen.order_time FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk ORDER BY m.id"
        ),
        [
            json!({"id": "claude-code:s~t0", "order_time": null}),
            json!({"id": "claude-code:s~t1", "order_time": null}),
        ]
    );
}

/// A step states an earlier message with a time and, after it in the same
/// step, more blocks of a message the chain stated before, which the
/// reading order places after the timed one: the merged statement has the
/// order time the timed message gives, whether the chain was read in two
/// steps or parsed whole.
#[test]
fn blocks_joined_in_a_step_that_reorders_the_chain_take_the_new_order_time() {
    let ordered = |turns: Vec<Turn>| Part {
        ordered: true,
        ..stating(turns)
    };
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![
                    ordered(vec![Turn {
                        order: 10,
                        ..blocks("t1", &[0])
                    }]),
                    ordered(vec![
                        Turn {
                            order: 5,
                            ..turn("t0", Some(2_000), Body::Text(0))
                        },
                        Turn {
                            order: 20,
                            ..blocks("t1", &[1])
                        },
                    ]),
                ],
            ),
            input("b", Route::Capture, vec![Part::default()]),
        ],
        ..World::default()
    };
    let ops = vec![part(0, 0), part(0, 1), part(1, 0)];
    let reference = built_once(&world);
    // The whole chain parsed again in one group, before the last arrival.
    let parsed_whole = stored(
        &world,
        &ops,
        &Schedule {
            flush: vec![true],
            derive: vec![false],
            recompute: Some((2, "parse")),
            restart: None,
        },
    );
    assert_eq!(differences(&reference, &parsed_whole), "");
}

/// A file states a message before it states the session; another source
/// states both. Whenever the file's statement of the session arrives, the
/// file's message is the one shown.
#[test]
fn a_session_stated_after_its_message_counts_for_which_statement_is_shown() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![
                    Part {
                        header: None,
                        ..stating(vec![turn("t0", None, Body::Text(0))])
                    },
                    Part {
                        header: header(),
                        ..Part::default()
                    },
                ],
            ),
            input(
                "b",
                Route::Capture,
                vec![stating(vec![turn("t0", None, Body::Text(1))])],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(0, 1), part(1, 0)],
            vec![part(0, 0), part(1, 0), part(0, 1)],
            vec![part(1, 0), part(0, 0), part(0, 1)],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT i.id AS input FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk"
        ),
        [json!({"input": "a"})]
    );
}

/// A file parsed again no longer states the session its message is in;
/// another source states both: the other source's message is shown.
#[test]
fn a_session_no_longer_stated_stops_counting_for_which_statement_is_shown() {
    let world = World {
        inputs: vec![
            Input {
                older: Some(vec![stating(vec![turn("t0", None, Body::Text(0))])]),
                ..input(
                    "a",
                    Route::Live,
                    vec![Part {
                        header: None,
                        ..stating(vec![turn("t0", None, Body::Text(0))])
                    }],
                )
            },
            input(
                "b",
                Route::Capture,
                vec![stating(vec![turn("t0", None, Body::Text(1))])],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), Op::Replace { input: 0 }],
            vec![part(1, 0), part(0, 0), Op::Replace { input: 0 }],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT i.id AS input FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk"
        ),
        [json!({"input": "b"})]
    );
}

/// A file with no statement of its session, a document and an event about
/// the file itself is rewritten and then saved back to its first contents:
/// the first contents are shown again, whenever each was parsed.
#[test]
fn a_file_saved_back_to_earlier_contents_shows_them_whatever_it_states() {
    let contents = |text: u8| Part {
        header: None,
        documents: vec![Doc {
            id: 0,
            text,
            time: None,
        }],
        events: vec![StatedEvent {
            of_input: true,
            ..event_after(None, true, None, text)
        }],
        ..stating(vec![turn("t0", None, Body::Text(text))])
    };
    let world = World {
        rewritten: Some(Rewritten {
            contents: vec![contents(0), contents(1)],
            revisions: vec![0, 1, 0],
            session: "s",
        }),
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![
                Op::Revision(0),
                Op::Contents(0),
                Op::Revision(1),
                Op::Contents(1),
                Op::Revision(2),
            ],
            vec![
                Op::Revision(0),
                Op::Revision(1),
                Op::Revision(2),
                Op::Contents(1),
                Op::Contents(0),
            ],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT chosen.chain AS message, d.source_chain AS document
             FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk CROSS JOIN document d"
        ),
        [json!({"message": 1, "document": 1})]
    );
}

/// A file that states no message, but an event of the session and that the
/// session spawned another, is rewritten and saved back: its events and
/// the link are shown as in an index built once, for a session and for a
/// copy the session records.
#[test]
fn a_file_saved_back_shows_its_events_and_link_as_a_build_does() {
    for (session, header) in [("s", None), ("c", records_the_copy())] {
        let contents = |data: u8, link| Part {
            events: vec![event_after(Some("t0"), true, Some(1_500), data)],
            link,
            ..Part::default()
        };
        let world = World {
            inputs: vec![input(
                "a",
                Route::Live,
                vec![Part {
                    header,
                    ..stating(vec![
                        turn("t0", Some(1_000), Body::Text(0)),
                        turn("t1", Some(2_000), Body::Call),
                    ])
                }],
            )],
            rewritten: Some(Rewritten {
                contents: vec![
                    contents(0, Some((LinkKind::Spawn, false))),
                    contents(1, Some((LinkKind::Spawn, true))),
                    contents(0, None),
                ],
                revisions: vec![0, 1, 2, 0, 1, 0],
                session,
            }),
        };
        assert_orders_agree(
            &world,
            &[
                vec![
                    part(0, 0),
                    Op::Revision(0),
                    Op::Contents(0),
                    Op::Revision(1),
                    Op::Contents(1),
                    Op::Revision(2),
                    Op::Contents(2),
                    Op::Revision(3),
                    Op::Revision(4),
                    Op::Revision(5),
                ],
                vec![
                    Op::Revision(0),
                    Op::Revision(1),
                    Op::Revision(2),
                    Op::Contents(2),
                    Op::Contents(1),
                    part(0, 0),
                    Op::Revision(3),
                    Op::Contents(0),
                    Op::Revision(4),
                    Op::Revision(5),
                ],
            ],
        );
    }
}

/// A file had three contents, each parsed. It is saved back to its first
/// and then to its third before the index follows either revision: a
/// message the first and second contents state is shown from the first,
/// the more recent, although the newest contents are the same before and
/// after.
#[test]
fn two_revisions_followed_together_reorder_the_chains_below_the_newest() {
    let world = World {
        rewritten: Some(Rewritten {
            contents: vec![
                stating(vec![turn("t0", None, Body::Text(0))]),
                stating(vec![turn("t0", None, Body::Text(1))]),
                stating(vec![turn("t1", None, Body::Text(0))]),
            ],
            revisions: vec![0, 1, 2, 0, 2],
            session: "s",
        }),
        ..World::default()
    };
    let reference = built_once(&world);
    let mut build = Build {
        world: &world,
        w: test_archive(),
        parsed: BTreeMap::new(),
        contents: BTreeMap::new(),
    };
    for op in [
        Op::Revision(0),
        Op::Contents(0),
        Op::Revision(1),
        Op::Contents(1),
        Op::Revision(2),
        Op::Contents(2),
    ] {
        build.arrive(op);
    }
    flushed(&build.w);
    // The two saves reach the archive in one commit, so the index takes
    // both revisions in together.
    let saved_back = |contents: u8| {
        let mut back = batch("r", Route::Live, 0, Vec::new(), &[]);
        back.change = Change::Rewritten;
        back.parse.clear();
        let file = build
            .w
            .archive
            .prepare_bytes([b'1' + contents; 100].as_slice())
            .unwrap();
        crate::fixture::changes::PreparedBatch::new(back, vec![file])
    };
    // The second save was compared with the first, which returned to chain 1.
    let archive = build.w.writer.archive();
    let units = [saved_back(0), saved_back(2).with_expected_head(4, 1, 100)]
        .map(|save| archive.steps(vec![save]).unwrap());
    let results = archive.commit_groups(units.into()).unwrap().outcome;
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    crate::fixture::arrivals::settled(&build.w);
    assert_eq!(differences(&reference, &build.w), "");
    assert_eq!(
        query(
            &reference,
            "SELECT m.id, chosen.chain AS source_chain FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk ORDER BY m.id"
        ),
        [
            json!({"id": "claude-code:s~t0", "source_chain": 1}),
            json!({"id": "claude-code:s~t1", "source_chain": 3}),
        ]
    );
}

/// Outcomes of background calls reported in one step are numbered as those
/// reported one step at a time.
#[test]
fn background_outcomes_are_numbered_alike_in_one_step_and_in_two() {
    let positions = |parts: Vec<Part>| {
        let world = World {
            inputs: vec![input("a", Route::Live, parts)],
            ..World::default()
        };
        let w = built_once(&world);
        query(
            &w,
            "SELECT call_id, position FROM background_outcome ORDER BY position",
        )
    };
    let reported = |names: &[&str]| Part {
        outcomes: names
            .iter()
            .map(|name| Outcome {
                name: (*name).to_owned(),
                native_call: false,
                failed: false,
                result_at: None,
            })
            .collect(),
        ..Part::default()
    };
    let numbered = positions(vec![reported(&["t0", "t1", "t2"])]);
    assert_eq!(
        numbered,
        positions(vec![reported(&["t0"]), reported(&["t1", "t2"])])
    );
    assert_eq!(
        numbered,
        [
            json!({"call_id": "s~t0:code1", "position": 0}),
            json!({"call_id": "s~t1:code1", "position": 1}),
            json!({"call_id": "s~t2:code1", "position": 2}),
        ]
    );
}

fn outcome(name: &str, native_call: bool, failed: bool) -> Outcome {
    Outcome {
        name: name.to_owned(),
        native_call,
        failed,
        result_at: None,
    }
}

/// Each call's ID, outcome and reason as readers see them.
fn calls() -> String {
    crate::fixture::writer::calls_with_reasons("t.call_id")
}

/// A file reports the outcome of a call another input's message makes: ok
/// in its first contents, an error in its rewrite. Saved back to its first
/// contents, the call's outcome is the first again, whenever each was
/// parsed.
#[test]
fn a_file_saved_back_to_earlier_contents_gives_its_calls_their_earlier_outcome() {
    let reports = |failed| Part {
        outcomes: vec![outcome("t0", false, failed)],
        ..Part::default()
    };
    let world = World {
        inputs: vec![input(
            "a",
            Route::Live,
            vec![stating(vec![turn("t0", Some(1_000), Body::Call)])],
        )],
        rewritten: Some(Rewritten {
            contents: vec![reports(false), reports(true)],
            revisions: vec![0, 1, 0],
            session: "s",
        }),
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![
                part(0, 0),
                Op::Revision(0),
                Op::Contents(0),
                Op::Revision(1),
                Op::Contents(1),
                Op::Revision(2),
            ],
            vec![
                Op::Revision(0),
                Op::Revision(1),
                Op::Revision(2),
                Op::Contents(1),
                Op::Contents(0),
                part(0, 0),
            ],
        ],
    );
    assert_eq!(
        query(&w, &calls()),
        [json!({"call_id": "s~t0:code1", "outcome": "ok", "outcome_reason": null})]
    );
    assert_eq!(
        query(&w, "SELECT error_count FROM session"),
        [json!({"error_count": 0})]
    );
}

#[test]
fn an_inputs_route_change_reselects_a_background_outcome_on_another_chain() {
    let reports = |failed| Part {
        outcomes: vec![outcome("t0", false, failed)],
        ..Part::default()
    };
    let empty_chain = |route| reading("report", route, "s", false, 0, &Part::default());
    let build = |route| {
        let w = test_archive();
        for (name, route, part) in [
            (
                "call",
                Route::Live,
                stating(vec![turn("t0", Some(1_000), Body::Call)]),
            ),
            ("rival", Route::Capture, reports(true)),
            ("report", route, reports(false)),
        ] {
            w.store_reading(
                reading(name, route, "s", false, 0, &part),
                Some(&bytes(name, 0)),
            )
            .unwrap();
        }
        let mut sibling = empty_chain(route);
        sibling.change = Change::Rewritten;
        let stored = w
            .store_reading(sibling, Some(&bytes("sibling", 0)))
            .unwrap();
        assert_eq!(stored.chain, 2);
        flushed(&w);
        (w, stored.chain)
    };
    let (incremental, sibling) = build(Route::Live);
    assert_eq!(
        query(&incremental, &calls()),
        [json!({"call_id": "s~t0:code1", "outcome": "ok", "outcome_reason": null})]
    );

    // Only the sibling's empty parse arrives with the corrected route.
    // Its older chain still reports the call and competes with the capture.
    let mut replay = empty_chain(Route::Recorded);
    replay.change = Change::Reparse { chain: sibling };
    replay.observation = None;
    incremental.store_reading(replay, None).unwrap();
    crate::fixture::arrivals::settled(&incremental);

    let (rebuilt, _) = build(Route::Recorded);
    crate::fixture::arrivals::settled(&rebuilt);
    assert_eq!(
        query(&rebuilt, &calls()),
        [json!({"call_id": "s~t0:code1", "outcome": "error", "outcome_reason": null})]
    );
    assert_eq!(differences(&rebuilt, &incremental), "");
}

/// A session's message makes a call the tool named; a copy's input reports
/// its outcome; a third input records the copy as the session's alias.
fn a_call_whose_outcome_a_copy_reports(claimed_twice: bool) -> World {
    let mut inputs = vec![
        input(
            "a",
            Route::Live,
            vec![stating(vec![Turn {
                native_call: true,
                ..turn("t0", Some(1_000), Body::Call)
            }])],
        ),
        Input {
            session: "c",
            ..input(
                "b",
                Route::Live,
                vec![Part {
                    header: header(),
                    outcomes: vec![outcome("t0", true, false)],
                    ..Part::default()
                }],
            )
        },
        input(
            "d",
            Route::Live,
            vec![Part {
                header: records_the_copy(),
                ..Part::default()
            }],
        ),
    ];
    if claimed_twice {
        inputs.push(Input {
            session: "o",
            ..input(
                "o",
                Route::Live,
                vec![Part {
                    header: records_the_copy(),
                    ..Part::default()
                }],
            )
        });
    }
    World {
        inputs,
        ..World::default()
    }
}

/// The outcome a copy reports is its session's call's outcome whether the
/// record of the copy arrived before the call and the outcome or after
/// both.
#[test]
fn an_outcome_reported_under_a_copy_pairs_when_the_record_arrives_last() {
    let world = a_call_whose_outcome_a_copy_reports(false);
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(2, 0), part(0, 0), part(1, 0)],
            vec![part(0, 0), part(1, 0), part(2, 0)],
        ],
    );
    assert_eq!(
        query(&w, &calls()),
        [json!({"call_id": "toolu-t0", "outcome": "ok", "outcome_reason": null})]
    );
}

/// An outcome the copy states for a call named after a message the copy
/// never states (`c~t2`) names no message of the copy: it is not renamed
/// to the session's call, which stays unknown, in every order.
#[test]
fn an_outcome_for_a_call_of_an_unstated_copy_message_leaves_the_call_unknown() {
    let world = World {
        inputs: vec![
            input(
                "b",
                Route::Capture,
                vec![Part {
                    header: records_the_copy(),
                    ..Part::default()
                }],
            ),
            input(
                "b2",
                Route::Capture,
                vec![Part {
                    turns: vec![turn("t2", None, Body::Call)],
                    ..Part::default()
                }],
            ),
            Input {
                session: "c",
                delivered: true,
                ..input(
                    "x",
                    Route::Export,
                    vec![Part {
                        outcomes: vec![outcome("t2", false, false)],
                        ..Part::default()
                    }],
                )
            },
        ],
        rewritten: None,
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), part(2, 0)],
            vec![part(0, 0), part(2, 0), part(1, 0)],
            vec![part(2, 0), part(0, 0), part(1, 0)],
        ],
    );
    assert_eq!(query(&w, &calls()).len(), 1);
    assert_eq!(query(&w, &calls())[0]["outcome"], "unknown");
}

/// A second session records the copy too: the copy's outcome is the first
/// session's call's no longer, whether the second record arrived before
/// the call and the outcome or after both.
#[test]
fn an_outcome_reported_under_a_copy_leaves_when_a_second_session_claims_it() {
    let world = a_call_whose_outcome_a_copy_reports(true);
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(2, 0), part(3, 0), part(0, 0), part(1, 0)],
            vec![part(2, 0), part(0, 0), part(1, 0), part(3, 0)],
        ],
    );
    assert_eq!(
        query(&w, &calls()),
        [json!({"call_id": "toolu-t0", "outcome": "unknown", "outcome_reason": "no_result"})]
    );
}

/// A copy's message makes a call named after the message, and the copy's
/// input reports its outcome under that name. Shown in the session that
/// records the copy, the call has the session's name for it, and the
/// outcome is still its outcome.
#[test]
fn an_outcome_named_after_a_copys_message_pairs_with_the_call_as_the_session_shows_it() {
    let world = World {
        inputs: vec![
            Input {
                session: "c",
                ..input(
                    "a",
                    Route::Capture,
                    vec![Part {
                        outcomes: vec![outcome("t0", false, false)],
                        ..stating(vec![turn("t0", Some(1_000), Body::Call)])
                    }],
                )
            },
            input(
                "d",
                Route::Live,
                vec![Part {
                    header: records_the_copy(),
                    ..Part::default()
                }],
            ),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(&w, &calls()),
        [json!({"call_id": "s~t0:code1", "outcome": "ok", "outcome_reason": null})]
    );
}

/// A session names a copy's message as a parent, as the call a result
/// answers and as the message an event follows, without recording the
/// copy; another session records the copy. The session's rows name the
/// copy's message as their source did, whichever arrived first.
#[test]
fn a_session_that_names_a_copy_without_recording_it_names_it_as_its_source_did() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![Part {
                    events: vec![StatedEvent {
                        after_elsewhere: true,
                        ..event_after(Some("t0"), false, None, 0)
                    }],
                    ..stating(vec![Turn {
                        parent: Some(true),
                        call_elsewhere: true,
                        ..turn("t1", Some(1_000), Body::Result)
                    }])
                }],
            ),
            Input {
                session: "o",
                ..input(
                    "o",
                    Route::Live,
                    vec![Part {
                        header: records_the_copy(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(1, 0), part(0, 0)], vec![part(0, 0), part(1, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.parent_id, b.call_id,
                    (SELECT after_message_id FROM event) AS followed
             FROM message m JOIN block b ON b.message_pk = m.pk"
        ),
        [json!({
            "parent_id": "claude-code:c~t0",
            "call_id": "c~t0:code1",
            "followed": "claude-code:c~t0",
        })]
    );
}

/// A capture states a prompt without its session's facts and an export
/// states the same prompt; a second capture states only the session. The
/// repeats marked are the same whether the session was stated before the
/// messages or after their summaries were derived.
#[test]
fn a_session_a_capture_states_later_marks_the_same_repeated_messages() {
    let prompt = |id: &str, text: &str| text_message(id, "s", Role::User, text, None);
    let marked = |stated_first: bool| {
        let w = test_archive();
        let mut captured = batch(
            "a-messages",
            Route::Capture,
            0,
            vec![
                row(0, prompt("captured-1", "plan the work")),
                row(10, prompt("captured-2", "and then test it")),
            ],
            &[],
        );
        captured.input.format = "browser-capture".into();
        let mut exported = batch(
            "b",
            Route::Export,
            0,
            vec![
                row(0, prompt("exported-1", "plan the work")),
                row(10, prompt("exported-2", "and then test it")),
            ],
            &["s"],
        );
        exported.input.id = polylogue_model::BlobHash::of(&bytes("b", 0)).to_string();
        let mut stated = batch("a-session", Route::Capture, 0, Vec::new(), &["s"]);
        stated.input.format = "browser-capture".into();
        let order = if stated_first {
            [
                ("a-session", stated),
                ("a-messages", captured),
                ("b", exported),
            ]
        } else {
            [
                ("a-messages", captured),
                ("b", exported),
                ("a-session", stated),
            ]
        };
        for (name, read) in order {
            w.store_reading(read, Some(&bytes(name, 0))).unwrap();
            flushed(&w);
            w.writer.summarize().unwrap();
        }
        crate::fixture::arrivals::settled(&w);
        query(&w, "SELECT id, duplicate_of FROM message ORDER BY id")
    };
    let stated_first = marked(true);
    assert_eq!(stated_first, marked(false));
    assert!(
        stated_first
            .iter()
            .any(|row| !row["duplicate_of"].is_null()),
        "{stated_first:?}"
    );
}

fn path_end_after(name: &str, elsewhere: bool) -> StatedEvent {
    StatedEvent {
        after_elsewhere: elsewhere,
        kind: 2,
        ..event_after(Some(name), true, Some(3_000), 0)
    }
}

/// A file under a copy the session records marks the end of the active
/// path, is rewritten to mark another message, and is saved back: the path
/// ends where the contents saved last say, whether the summaries were
/// derived between the saves or after them all.
#[test]
fn a_file_saved_back_under_a_copy_ends_the_path_where_its_latest_contents_say() {
    let marks = |name: &str| Part {
        events: vec![path_end_after(name, true)],
        ..Part::default()
    };
    let world = World {
        inputs: vec![input(
            "a",
            Route::Live,
            vec![Part {
                header: records_the_copy(),
                ..stating(vec![
                    turn("t0", Some(1_000), Body::Text(0)),
                    turn("t1", Some(2_000), Body::Text(0)),
                ])
            }],
        )],
        rewritten: Some(Rewritten {
            contents: vec![marks("t0"), marks("t1")],
            revisions: vec![0, 1, 0],
            session: "c",
        }),
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![
                part(0, 0),
                Op::Revision(0),
                Op::Contents(0),
                Op::Revision(1),
                Op::Contents(1),
                Op::Revision(2),
            ],
            vec![
                part(0, 0),
                Op::Revision(0),
                Op::Revision(1),
                Op::Revision(2),
                Op::Contents(1),
                Op::Contents(0),
            ],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT id, on_active_path AS on_path FROM message ORDER BY id"
        ),
        [
            json!({"id": "claude-code:s~t0", "on_path": 1}),
            json!({"id": "claude-code:s~t1", "on_path": 0}),
        ]
    );
}

/// A call's result is far enough after it for a stored state of the
/// session's summaries to lie between them, a background outcome reports
/// the call, and then another source gives the result a later time: the
/// time the tool ran ends at the result's time as shown, whether the
/// summaries were derived before that source arrived or after.
#[test]
fn a_result_given_another_time_ends_its_calls_run_at_that_time() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Capture,
                vec![stating(vec![
                    turn("t0", Some(1_000), Body::Call),
                    turn("t1", Some(2_000), Body::Result),
                ])],
            ),
            input(
                "f",
                Route::Capture,
                vec![Part {
                    filler: 520,
                    ..Part::default()
                }],
            ),
            input(
                "bg",
                Route::Live,
                vec![Part {
                    outcomes: vec![Outcome {
                        name: "t0".into(),
                        native_call: false,
                        failed: false,
                        result_at: Some(3_000),
                    }],
                    header: header(),
                    ..Part::default()
                }],
            ),
            input(
                "b",
                Route::Live,
                vec![stating(vec![turn("t1", Some(5_000), Body::Result)])],
            ),
        ],
        ..World::default()
    };
    assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0), part(2, 0), part(3, 0)]],
    );
}

/// A message stated in one session under an ID of a copy keeps that ID and
/// that session, whether a third session records the copy before or after.
#[test]
fn a_message_under_a_copys_id_stays_as_stated_in_another_session() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![Turn {
                    id_elsewhere: true,
                    ..turn("t0", Some(1_000), Body::Text(0))
                }])],
            ),
            Input {
                session: "o",
                ..input(
                    "o",
                    Route::Live,
                    vec![Part {
                        header: records_the_copy(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, s.id AS session FROM message m JOIN session s ON s.pk = m.session_pk"
        ),
        [json!({"id": "claude-code:c~t0", "session": "claude-code:s"})]
    );
}

/// A session's path runs through its parent in the copy `c`, whose own
/// parent is the session's first message, until `o` records the copy: the
/// parent's row is then shown as `o`'s and renamed, the session's message
/// still names it as its source did, and the walk ends there. The result is
/// the same whether the copy's message, the session or the record arrives
/// first, though the walk read the renamed row before the record arrived.
#[test]
fn a_parent_renamed_by_a_recorded_copy_ends_the_active_path_in_every_order() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![Part {
                    events: vec![path_end_after("t2", false)],
                    ..stating(vec![
                        turn("t0", Some(1_000), Body::Text(0)),
                        Turn {
                            parent: Some(true),
                            ..turn("t2", Some(2_000), Body::Text(0))
                        },
                        turn("t3", Some(3_000), Body::Text(0)),
                    ])
                }],
            ),
            Input {
                session: "c",
                ..input(
                    "b",
                    Route::Live,
                    vec![stating(vec![Turn {
                        parent: Some(true),
                        ..turn("t1", Some(1_500), Body::Text(0))
                    }])],
                )
            },
            Input {
                session: "o",
                ..input(
                    "o",
                    Route::Live,
                    vec![Part {
                        header: records_the_copy(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(2, 0), part(1, 0), part(0, 0)],
            vec![part(1, 0), part(0, 0), part(2, 0)],
            vec![part(0, 0), part(1, 0), part(2, 0)],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, m.on_active_path AS on_path FROM message m
             JOIN session s ON s.pk = m.session_pk WHERE s.id = 'claude-code:s' ORDER BY m.id"
        ),
        [
            json!({"id": "claude-code:s~t0", "on_path": 0}),
            json!({"id": "claude-code:s~t2", "on_path": 1}),
            json!({"id": "claude-code:s~t3", "on_path": 0}),
        ]
    );
}

/// Two conversations state the same messages, and some of them are stored
/// in the other conversation's session (a live statement is shown before an
/// export's): the session's path runs through those rows, from a leaf the
/// other session shows, to the root, in either arrival order. Only the
/// session's own messages are marked; one on no branch of the leaf is off.
#[test]
fn the_active_path_runs_through_messages_another_session_shows() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Export,
                vec![Part {
                    events: vec![path_end_after("t3", false)],
                    ..stating(vec![
                        turn("t0", Some(1_000), Body::Text(0)),
                        Turn {
                            parent: Some(false),
                            ..turn("t1", Some(2_000), Body::Text(0))
                        },
                        Turn {
                            parent: Some(false),
                            ..turn("t2", Some(3_000), Body::Text(0))
                        },
                        Turn {
                            parent: Some(false),
                            ..turn("t3", Some(4_000), Body::Text(0))
                        },
                        turn("t4", Some(5_000), Body::Text(0)),
                    ])
                }],
            ),
            Input {
                session: "c",
                ..input(
                    "b",
                    Route::Live,
                    vec![stating(vec![
                        // Finished, as a live file records its answers: the live
                        // route then outranks the export, whose finish is unknown.
                        Turn {
                            id_elsewhere: true,
                            stop: true,
                            ..turn("t1", Some(2_000), Body::Text(0))
                        },
                        Turn {
                            id_elsewhere: true,
                            stop: true,
                            ..turn("t3", Some(4_000), Body::Text(0))
                        },
                    ])],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0)], vec![part(1, 0), part(0, 0)]],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, s.id AS session, m.on_active_path AS on_path FROM message m
             JOIN session s ON s.pk = m.session_pk ORDER BY m.id"
        ),
        [
            json!({"id": "claude-code:s~t0", "session": "claude-code:s", "on_path": 1}),
            json!({"id": "claude-code:s~t1", "session": "claude-code:c", "on_path": null}),
            json!({"id": "claude-code:s~t2", "session": "claude-code:s", "on_path": 1}),
            json!({"id": "claude-code:s~t3", "session": "claude-code:c", "on_path": null}),
            json!({"id": "claude-code:s~t4", "session": "claude-code:s", "on_path": 0}),
        ]
    );
}

/// A message the session's path runs through is shown in another session,
/// and that session's statement of it, which named another parent, is
/// replaced by one that names none: the path is walked again through the
/// parent the session states, though none of the session's own rows changed.
#[test]
fn a_parent_changed_in_another_session_walks_the_path_again() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Export,
                vec![Part {
                    events: vec![path_end_after("t2", false)],
                    ..stating(vec![
                        turn("t0", Some(1_000), Body::Text(0)),
                        Turn {
                            parent: Some(false),
                            ..turn("t1", Some(2_000), Body::Text(0))
                        },
                        Turn {
                            parent: Some(false),
                            ..turn("t2", Some(3_000), Body::Text(0))
                        },
                    ])
                }],
            ),
            Input {
                session: "c",
                older: Some(vec![stating(vec![
                    Turn {
                        id_elsewhere: true,
                        ..turn("tx", Some(1_500), Body::Text(0))
                    },
                    Turn {
                        id_elsewhere: true,
                        parent: Some(true),
                        stop: true,
                        ..turn("t1", Some(2_000), Body::Text(0))
                    },
                ])]),
                ..input(
                    "b",
                    Route::Live,
                    vec![stating(vec![Turn {
                        id_elsewhere: true,
                        stop: true,
                        ..turn("t1", Some(2_000), Body::Text(0))
                    }])],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), Op::Replace { input: 1 }],
            vec![part(1, 0), part(0, 0), Op::Replace { input: 1 }],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT m.id, m.parent_id AS parent, m.on_active_path AS on_path FROM message m
             JOIN session s ON s.pk = m.session_pk WHERE s.id = 'claude-code:s' ORDER BY m.id"
        ),
        [
            json!({"id": "claude-code:s~t0", "parent": null, "on_path": 1}),
            json!({"id": "claude-code:s~t2", "parent": "claude-code:s~t1", "on_path": 1}),
        ]
    );
}

/// A session whose only path marker names another session's message, and
/// whose parse is then replaced by one without the marker: nothing of the
/// walk it had stays recorded, so a later change of that message does not
/// walk a path the session no longer has.
#[test]
fn a_path_marker_withdrawn_leaves_nothing_of_its_walk() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![turn("t0", Some(1_000), Body::Text(0))])],
            ),
            Input {
                session: "c",
                older: Some(vec![Part {
                    events: vec![path_end_after("t0", true)],
                    header: header(),
                    ..Part::default()
                }]),
                ..input(
                    "b",
                    Route::Live,
                    vec![Part {
                        header: header(),
                        ..Part::default()
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![part(0, 0), part(1, 0), Op::Replace { input: 1 }],
            vec![part(1, 0), part(0, 0), Op::Replace { input: 1 }],
        ],
    );
    assert_eq!(
        query(&w, "SELECT count(*) AS n FROM active_path_elsewhere"),
        [json!({"n": 0})]
    );
}

/// An export's deliveries state a message time, and the chain is then
/// parsed again by a parser that fails at its start: the export's place in
/// the catch-up order is its file's, as when it was only ever read by the
/// failing parser.
#[test]
fn a_parse_that_fails_in_place_of_an_exports_leaves_no_stated_activity() {
    let world = World {
        inputs: vec![Input {
            older: Some(vec![stating(vec![turn("t0", Some(3_000), Body::Text(0))])]),
            delivered: true,
            fails: true,
            ..input("x", Route::Export, vec![Part::default()])
        }],
        ..World::default()
    };
    let w = assert_orders_agree(&world, &[vec![part(0, 0), Op::Replace { input: 0 }]]);
    assert_eq!(
        query(&w, "SELECT stated_activity_at AS at FROM parse_state"),
        [json!({"at": null})]
    );
}

/// Export deliveries can also come from an origin whose route is Copy.
/// A replacement without deliveries no longer states the scan's time.
#[test]
fn replacing_an_export_scan_with_a_copy_restores_file_activity() {
    for route in [Route::Export, Route::Copy] {
        let w = test_archive();
        let mut read = batch("scan", route, 0, Vec::new(), &[]);
        read.input.id = BlobHash::of(&SOURCE_RECORD).to_string();
        read.observation.as_mut().unwrap().seen_at_ms = 1_000;
        read.parse = delivered(read.parse.remove(0));
        for step in &mut read.parse {
            step.export_newest_at = Some(300);
        }
        let mut input = read.input.clone();
        let stored = w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        flushed(&w);
        let activity = || {
            query(
                &w,
                "SELECT stated_activity_at AS stated, observed_at AS ordered
                 FROM parse_state CROSS JOIN catch_up_order",
            )
        };
        assert_eq!(activity(), [json!({"stated": 300, "ordered": 300})]);

        input.route = Route::Copy;
        let mut replacement = Replacement::new().unwrap();
        let mut step = ParsePart::new(Output::default(), RecordCounts::default(), 0..100, true);
        step.parse_version = "synthetic=2".into();
        replacement.push(step).unwrap();
        w.writer
            .replace_chain(input, stored.chain, stored.length, replacement)
            .unwrap();
        flushed(&w);
        assert_eq!(activity(), [json!({"stated": null, "ordered": 1_000})]);
    }
}

/// A chain states which repository a directory is, and its parse is
/// replaced by one that does not: the sessions that ran there are of no
/// repository, as when the chain was only ever read that way.
#[test]
fn a_repository_a_replaced_parse_no_longer_states_leaves_its_sessions() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![Part {
                    header: Some(Header {
                        subagent: false,
                        title: None,
                        records_copy: false,
                        in_directory: true,
                    }),
                    ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
                }],
            ),
            Input {
                older: Some(vec![Part {
                    repository: Some(0),
                    ..Part::default()
                }]),
                ..input("l", Route::Live, vec![Part::default()])
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(0, 0), part(1, 0), Op::Replace { input: 1 }]],
    );
    assert_eq!(
        query(
            &w,
            &format!(
                "SELECT {} AS repo FROM session s WHERE id = 'claude-code:s'",
                crate::places::attribution::session("s", "repo")
            )
        ),
        [json!({"repo": null})]
    );
}

/// Four messages of session `s` as one input states them.
fn four_messages(input: &str, text: &str) -> Batch {
    let rows = (0..4u64)
        .map(|n| {
            let mut said = text_message(
                &format!("s~{input}-{n}"),
                "s",
                Role::Assistant,
                text,
                Some("end_turn"),
            );
            said.at = Timestamp::from_unix_ms(1_000 + n as i64);
            row(10 * n, said)
        })
        .collect();
    batch(input, Route::Live, 0, rows, &["s"])
}

/// A session of two hundred messages stated by fifty chains.
fn fifty_chains(w: &TestArchive) -> Vec<Batch> {
    let readings = (0..50).map(|n| {
        let input = format!("i{n:02}");
        let file = w
            .archive
            .prepare_bytes(bytes(&input, 0).as_slice())
            .unwrap();
        (four_messages(&input, "first reading"), file)
    });
    let mut replacements = Vec::new();
    for (stored, original) in w.commit_readings(readings).unwrap() {
        w.writer.send(original).unwrap();
        replacements.push(four_messages(&stored.input, "as parsed again").into_parsed(&stored));
    }
    crate::fixture::arrivals::settled(w);
    replacements
}

/// Sharing a session alone creates no dependency between disjoint statements.
#[test]
fn fifty_disjoint_replacements_reduce_only_the_changed_messages() {
    use crate::fault::{self, Action};
    let w = test_archive();
    let replacements = fifty_chains(&w);
    let mut edit = replacements[0].clone();
    let pause = w.writer.pause_summary_for_test();
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let pending = || {
        let from: Vec<u8> = read
            .query_row("SELECT from_order FROM summary_pending", [], |row| {
                row.get(0)
            })
            .unwrap();
        crate::summary::Key(from).message_id().unwrap().to_owned()
    };
    let first: String = read
        .query_row(
            "SELECT id FROM message ORDER BY session_order,id LIMIT 1",
            [],
            |row| row.get(0),
        )
        .unwrap();

    // Keep the queue closed to the consumer until all fifty replacements
    // are adjacent. The last unit stops after commit, before publication.
    let mut gate = w
        .commit_source(batch("gate", Route::Live, 0, vec![], &[]), &SOURCE_RECORD)
        .unwrap();
    let (entered, inside) = sync_channel(1);
    let (open, wait) = sync_channel::<()>(1);
    gate.release = InFlight::new(move || {
        // The gate runs in a destructor, including when the test unwinds.
        entered.send(()).ok();
        // Dropping the gate on panic also releases the writer.
        wait.recv().ok();
    });
    w.writer.send(gate).unwrap();
    inside.recv().unwrap();
    let before = (facts().messages, counted::WHOLE_SESSIONS.get());
    fault::arm("reparse.commit", "i49", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let mut replies = Vec::new();
    for mut batch in replacements {
        let Change::Reparse { chain } = batch.change else {
            unreachable!()
        };
        let mut parse = Replacement::new().unwrap();
        parse.push(batch.parse.remove(0)).unwrap();
        let (reply, ready) = sync_channel(1);
        w.writer
            .send_chain(batch.input, chain, batch.length, parse, reply)
            .unwrap();
        replies.push(ready);
    }
    open.send(()).unwrap();
    fault::wait_held();
    assert_eq!(facts().messages, before.0);
    let batches = counted::BATCHES.get();
    assert!(
        replies
            .iter()
            .all(|reply| matches!(reply.try_recv(), Err(TryRecvError::Empty)))
    );
    assert_eq!(
        query(&w, "SELECT count(*) AS n FROM message WHERE words=3"),
        [json!({"n":0})]
    );
    drop(release);
    for reply in replies {
        reply.recv().unwrap().unwrap();
    }
    fault::clear();
    assert_eq!(counted::BATCHES.get() - batches, 1);
    assert_eq!(counted::WHOLE_SESSIONS.get(), before.1);
    // The session's two hundred messages once, not once for each chain.
    assert!(facts().messages - before.0 <= 200);
    assert_eq!(
        query(&w, "SELECT count(*) AS n FROM message WHERE words=3"),
        [json!({"n":200})]
    );
    assert_eq!(pending(), first);
    pause.release();
    w.writer.summarize().unwrap();

    let pause = w.writer.pause_summary_for_test();
    edit.parse[0].output.messages[2].message.blocks = vec![Block::Text {
        text: "corrected".into(),
    }];
    let before = facts().messages;
    w.store_reading(edit, None).unwrap();
    let composed = facts().messages - before;
    assert!(
        composed <= 4,
        "{composed} messages composed for one changed"
    );
    assert_eq!(pending(), "claude-code:s~i00-2");
    assert_eq!(
        query(&w, "SELECT id FROM message WHERE words=1"),
        [json!({"id":"claude-code:s~i00-2"})]
    );
    pause.release();
}

#[test]
fn adjacent_replacements_publish_together_and_compose_the_shared_session_once() {
    use crate::fault::{self, Action};
    let w = test_archive();
    for input in ["gate", "first", "second"] {
        w.store_reading(four_messages(input, "original"), Some(&bytes(input, 0)))
            .unwrap();
    }
    flushed(&w);
    w.writer.summarize().unwrap();
    let send = |input, content| {
        let head = w.head(input).unwrap();
        let mut batch = four_messages(input, content);
        // A change of session kind affects the precedence of every
        // statement from this chain. Exercise genuine deferred work, even
        // in the batch that loses its outer commit.
        if input != "gate" {
            batch.parse[0].output.sessions[0].kind = SessionKind::Compaction;
        }
        let mut parse = Replacement::new().unwrap();
        parse.push(batch.parse.remove(0)).unwrap();
        let (reply, ready) = std::sync::mpsc::sync_channel(1);
        w.writer
            .sender()
            .send_chain(batch.input, head.chain, head.length, parse, reply)
            .unwrap();
        ready
    };
    let read = || crate::archive::open_read(&w.archive.index_db()).unwrap();
    let count = |conn: &rusqlite::Connection| {
        conn.query_row("SELECT count(*) FROM message WHERE words=2", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap()
    };
    for (reject_commit, reject_first, old_rows, published_rows) in [
        (true, false, 0, 0),
        (false, true, 0, 4),
        (false, false, 4, 8),
    ] {
        fault::clear();
        fault::arm("reparse.commit", "gate", Action::Hold, 0, 1);
        let gate = send("gate", "original");
        fault::wait_held();
        let first = send("first", "new text");
        let second = send("second", "new text");
        let pinned = read();
        pinned.execute_batch("BEGIN").unwrap();
        assert_eq!(count(&pinned), old_rows);
        let before = counted::WHOLE_SESSIONS.get();
        if reject_commit {
            // The gate's own batch commits first.
            fault::arm("write.batch_commit", "", Action::Fail, 1, 1);
        }
        if reject_first {
            fault::arm("reparse.commit", "first", Action::Fail, 0, 1);
        }
        fault::release();
        gate.recv().unwrap().unwrap();
        assert_eq!(
            first.recv().unwrap().is_err(),
            reject_commit || reject_first
        );
        assert_eq!(second.recv().unwrap().is_err(), reject_commit);
        assert_eq!(counted::WHOLE_SESSIONS.get() - before, 1);
        assert_eq!(count(&pinned), old_rows);
        assert_eq!(count(&read()), published_rows);
    }
    fault::clear();
}

/// A chain that recorded a copy as its session's alias is parsed again and
/// no longer does: the copy's message, which was shown in the session, is
/// shown in the copy again.
#[test]
fn a_replaced_parse_that_drops_an_alias_gives_the_copy_its_messages_back() {
    let world = World {
        inputs: vec![
            Input {
                older: Some(vec![Part {
                    header: records_the_copy(),
                    ..stating(vec![Turn {
                        output_tokens: Some(1),
                        ..turn("t0", None, Body::Text(0))
                    }])
                }]),
                ..input(
                    "a",
                    Route::Live,
                    vec![Part {
                        header: None,
                        ..stating(vec![turn("t0", None, Body::Text(0))])
                    }],
                )
            },
            Input {
                session: "c",
                delivered: true,
                ..input(
                    "x",
                    Route::Export,
                    vec![Part {
                        header: None,
                        ..stating(vec![turn("t0", None, Body::Text(0))])
                    }],
                )
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[vec![part(1, 0), part(0, 0), Op::Replace { input: 0 }]],
    );
    assert_eq!(
        query(&w, "SELECT id FROM message ORDER BY id"),
        [
            json!({"id": "claude-code:c~t0"}),
            json!({"id": "claude-code:s~t0"}),
        ]
    );
}

/// A session states a message under an ID of a copy and then records the
/// copy, whose own source states the message too: both statements are of
/// the one message the session shows.
#[test]
fn a_message_under_a_copys_id_joins_the_copys_statement_when_its_session_records_the_copy() {
    let named_as_the_copys = |header: Option<Header>| Part {
        header,
        ..stating(vec![Turn {
            id_elsewhere: true,
            ..turn("t0", None, Body::Text(0))
        }])
    };
    let world = World {
        inputs: vec![
            Input {
                repeats: true,
                ..input(
                    "a",
                    Route::Live,
                    vec![
                        named_as_the_copys(None),
                        named_as_the_copys(records_the_copy()),
                    ],
                )
            },
            Input {
                session: "c",
                repeats: true,
                delivered: true,
                ..input(
                    "x",
                    Route::Export,
                    vec![Part {
                        header: None,
                        ..stating(vec![Turn {
                            stop: true,
                            ..turn("t0", Some(2_000), Body::Text(0))
                        }])
                    }],
                )
            },
        ],
        ..World::default()
    };
    assert_orders_agree(
        &world,
        &[
            vec![part(1, 0), part(0, 0), part(0, 1)],
            vec![part(0, 0), part(1, 0), part(0, 1)],
            vec![part(0, 0), part(0, 1), part(1, 0)],
        ],
    );
}

/// Composition in pages of one and two event IDs gives the rows that
/// composing every event at once gives: a row and each statement naming it,
/// whatever ID it was stated under, are composed on one page.
#[test]
fn the_copy_sequences_give_the_same_rows_in_pages_of_one_and_two_events() {
    for events in [1, 2] {
        crate::writer::session_rows::set_events_per_page(events);
        a_parent_and_a_call_named_in_an_unstated_copy_message_are_kept_in_every_order();
        a_copy_claimed_by_a_second_session_leaves_the_firsts_summaries();
        a_copy_shown_in_a_session_returns_to_itself_when_a_second_session_claims_it();
        one_step_stating_an_event_after_an_unstated_copy_name_keeps_two_rows();
        an_outcome_reported_under_a_copy_pairs_when_the_record_arrives_last();
    }
}

/// A new parser can find a later activity time elsewhere in the same
/// export without changing the message it shares with another export.
#[test]
fn correcting_an_exports_activity_reselects_its_unchanged_competing_claims() {
    let export = |input: &str, activity, version: &str| {
        let mut read = batch(
            input,
            Route::Export,
            0,
            vec![
                row(5, text_message("shared", "s", Role::User, input, None)),
                // Activity must move credit for identical versions too.
                row(10, text_message("copy", "s", Role::User, "same", None)),
            ],
            &["s"],
        );
        read.input.id = BlobHash::of(&bytes(input, 0)).to_string();
        read.observation.as_mut().unwrap().seen_at_ms = 1000;
        let mut item = read.parse.remove(0);
        item.parse_version = version.into();
        read.parse = delivered(item);
        for part in &mut read.parse {
            part.export_newest_at = activity;
        }
        read
    };
    let w = test_archive();
    let a = w
        .store_reading(
            export("first", Some(100), "synthetic=1"),
            Some(&bytes("first", 0)),
        )
        .unwrap();
    let b = w
        .store_reading(
            export("second", Some(200), "synthetic=1"),
            Some(&bytes("second", 0)),
        )
        .unwrap();
    let check = |w: &TestArchive, expected: &str| {
        flushed(w);
        assert_eq!(texts(w, "s"), [expected, "same"]);
        assert_eq!(
            query(
                w,
                "SELECT k.id FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
                 JOIN input_key k ON k.pk=chosen.input_pk"
            ),
            vec![json!({"id":BlobHash::of(&bytes(expected, 0)).to_string()}); 2]
        );
    };
    check(&w, "second");
    for (version, activity, selected) in [
        ("synthetic=2", Some(300), "first"),
        ("synthetic=3", None, "second"),
    ] {
        let first = export("first", activity, version);
        let mut changed = first.clone();
        changed.observation = None;
        changed.change = Change::Reparse { chain: a.chain };
        w.store_reading(changed, None).unwrap();
        let fresh = test_archive();
        fresh
            .store_reading(
                export("second", Some(200), "synthetic=1"),
                Some(&bytes("second", 0)),
            )
            .unwrap();
        fresh
            .store_reading(first, Some(&bytes("first", 0)))
            .unwrap();
        check(&fresh, selected);
        check(&w, selected);
    }
    // Both prefixes match their stored seals. Rereading just the first
    // one must already change the chosen statement before its rival is replayed.
    assert_eq!(
        w.writer.again(Again::Origin("claude-code".into())).unwrap(),
        2
    );
    for (chain, mut read) in [
        (a.chain, export("first", Some(300), "synthetic=3")),
        (b.chain, export("second", Some(200), "synthetic=1")),
    ] {
        read.observation = None;
        read.change = Change::Reparse { chain };
        w.store_reading(read, None).unwrap();
        check(&w, "first");
    }
    assert_eq!(
        w.writer
            .again(Again::OriginWaiting("claude-code".into()))
            .unwrap(),
        0
    );
}
