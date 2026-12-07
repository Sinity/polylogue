//! Sequences a review of the write path named as giving rows that depend on
//! arrival order, each as the review gave it: stored in the orders it
//! names and compared with one build of the final parses.
use super::*;

fn records_the_copy() -> Option<Header> {
    Some(Header {
        subagent: false,
        title: None,
        records_copy: true,
    })
}

fn titled(title: u8) -> Option<Header> {
    Some(Header {
        subagent: false,
        title: Some(title),
        records_copy: false,
    })
}

fn blocks(name: &str, ordinals: &[u64]) -> Turn {
    turn(name, None, Body::Blocks(ordinals.to_vec()))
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
}

/// A message of the session names its parent and a call in the copy. The
/// session's record of the copy arrives before or after the message: the
/// parent and the call are named as the session shows them.
#[test]
fn a_parent_and_a_call_in_the_copy_are_renamed_when_the_record_arrives_later() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![Turn {
                    parent: Some(true),
                    call_in_copy: true,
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
        [json!({"parent_id": "claude-code:s~t0", "call_id": "s~t0:code1"})]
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

/// One step states an event twice: once following the copy's message and
/// once following the session's. The session records the copy, so both are
/// one event; it has one row.
#[test]
fn one_step_stating_an_event_under_the_copy_and_the_session_writes_one_row() {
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
                                after_in_copy: true,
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
            "SELECT e.position, (SELECT count(*) FROM event_other_parse) AS beside FROM event e"
        ),
        [json!({"position": 10, "beside": 1})]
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
        query(&w, "SELECT id, order_time FROM message ORDER BY id"),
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
            "SELECT i.id AS input FROM message m JOIN input_key i ON i.pk = m.input_pk"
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
            "SELECT i.id AS input FROM message m JOIN input_key i ON i.pk = m.input_pk"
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
            "SELECT m.source_chain AS message, d.source_chain AS document
             FROM message m, document d"
        ),
        [json!({"message": 1, "document": 1})]
    );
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
        let (blob, file) = build
            .w
            .archive
            .prepare_blob(&[b'1' + contents; 100])
            .unwrap();
        back.new_blob = Some(blob);
        crate::staging::PreparedBatch {
            batch: back,
            files: file.into_iter().collect(),
        }
    };
    let results = build
        .w
        .writer
        .store_group(vec![saved_back(0), saved_back(2)])
        .unwrap();
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    super::super::recompute::settled(&build.w);
    assert_eq!(differences(&reference, &build.w), "");
    assert_eq!(
        query(
            &reference,
            "SELECT id, source_chain FROM message ORDER BY id"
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
    }
}

const CALLS: &str = "SELECT c.call_id, c.outcome, c.outcome_reason FROM tool_call c";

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
        query(&w, CALLS),
        [json!({"call_id": "s~t0:code1", "outcome": "ok", "outcome_reason": null})]
    );
    assert_eq!(
        query(&w, "SELECT error_count FROM session"),
        [json!({"error_count": 0})]
    );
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
        query(&w, CALLS),
        [json!({"call_id": "toolu-t0", "outcome": "ok", "outcome_reason": null})]
    );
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
        query(&w, CALLS),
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
        query(&w, CALLS),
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
                        after_in_copy: true,
                        ..event_after(Some("t0"), false, None, 0)
                    }],
                    ..stating(vec![Turn {
                        parent: Some(true),
                        call_in_copy: true,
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
            w.writer.derive().unwrap();
        }
        super::super::recompute::settled(&w);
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
