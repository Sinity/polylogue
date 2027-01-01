//! The index's rows do not depend on the order its statements arrived in,
//! how their writes were divided into transactions, whether summaries were
//! derived or a table group recomputed on the way, or whether a chain was
//! first read by another parser version (docs/architecture.md, one path).
//!
//! A world is a session `s` stated by several inputs: a live file read in
//! two steps, two captures, an export, a file whose contents were rewritten
//! (and possibly saved back to earlier contents), and an input that records
//! a second session as holding the same copy. An input states its messages
//! under `s` or under the copy `c`, which `s` may record as its alias. Its
//! parts hold messages (text, no content, a tool call, a tool result, some
//! blocks of a longer message), with times, stop reasons, models, token
//! counts, parents and explicit reading order; a session header or none;
//! events that follow messages or are about the input; documents; a link
//! to a session that continues it, was spawned by it or forked from it
//! with a copy of its history. Two exports, either of them the newer,
//! restate the conversations, one beside another conversation as a joint
//! export does; an input's interpretation can be withdrawn after an older
//! parse of it was shown, taking the fields it supplied with it.
//! Each world is stored through the writer under generated schedules and
//! compared row by row ([`crate::index_rows`]) with one build of its final
//! parses in the inputs' own order.
mod sequences;

use super::{texts, *};
use crate::fixture::arrivals::{Part, *};
use proptest::prelude::*;
use serde_json::json;

fn query(w: &TestArchive, sql: &str) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().query(sql, &[]).unwrap()
}

/// An event that takes its position from the message it follows has that
/// message's position whether it arrived before or after the message, and
/// its statement still says that it stated none.
#[test]
fn an_event_stated_before_the_message_it_follows_takes_that_messages_position() {
    let world = World {
        inputs: vec![
            input(
                "a",
                Route::Live,
                vec![stating(vec![
                    turn("t0", Some(1_000), Body::Text(0)),
                    turn("t1", Some(2_000), Body::Text(0)),
                ])],
            ),
            input(
                "b",
                Route::Live,
                vec![Part {
                    events: vec![
                        event_after(Some("t1"), false, None, 0),
                        event_after(Some("t1"), true, Some(1_500), 1),
                    ],
                    header: header(),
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
            "SELECT e.kind, e.position, e.after_message_id AS after,
                    p.position AS stated
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk ORDER BY e.kind"
        ),
        [
            json!({"kind": "kind-0", "position": 10, "after": "claude-code:s~t1", "stated": -1}),
            json!({"kind": "kind-1", "position": 10, "after": "claude-code:s~t1", "stated": 10}),
        ]
    );
}

/// Many stored versions of one session restate the same messages and
/// events, as recovered copies of one file do. Selection among a version
/// that only adds statements and the statement already shown gives the
/// rows building every statement at once gives, in any order and however
/// the arrivals are flushed, including when a later version also states
/// more than the earlier ones.
#[test]
fn many_versions_restating_one_session_show_the_rows_of_one_build() {
    let stated = || Part {
        events: vec![
            event_after(Some("t0"), false, Some(1_200), 0),
            event_after(Some("t1"), true, Some(2_500), 1),
            event_after(None, false, Some(3_000), 2),
        ],
        ..stating(vec![
            turn("t0", Some(1_000), Body::Text(0)),
            turn("t1", Some(2_000), Body::Text(1)),
        ])
    };
    let longer = || {
        let mut part = stated();
        part.turns.push(turn("t2", Some(4_000), Body::Text(0)));
        part.events
            .push(event_after(Some("t2"), false, Some(4_500), 3));
        part
    };
    let world = World {
        inputs: vec![
            input("a", Route::Live, vec![stated()]),
            input("b", Route::Capture, vec![stated()]),
            input("b2", Route::Capture, vec![stated()]),
            input("b3", Route::Capture, vec![longer()]),
            input("x", Route::Export, vec![stated()]),
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            (0..5).map(|i| part(i, 0)).collect(),
            (0..5).rev().map(|i| part(i, 0)).collect(),
            vec![part(2, 0), part(4, 0), part(0, 0), part(3, 0), part(1, 0)],
            vec![part(3, 0), part(1, 0), part(4, 0), part(2, 0), part(0, 0)],
        ],
    );
    assert_eq!(
        query(&w, "SELECT count(*) AS events FROM event"),
        [json!({"events": 4})]
    );
}

/// Versions of one session from inputs of one route state the same
/// messages: a later version joins the shown message without composing it,
/// whichever input's ID sorts first, and a version that states a message
/// differently, places it earlier or completes it is composed. Every order
/// and flush gives the rows of one build of all of them.
#[test]
fn same_route_versions_of_one_session_show_the_rows_of_one_build() {
    let stated = |body: u8| Part {
        events: vec![event_after(Some("t1"), false, Some(2_100), 0)],
        ..stating(vec![
            turn("t0", Some(1_000), Body::Text(0)),
            turn("t1", Some(2_000), Body::Text(body)),
        ])
    };
    let earlier = || {
        let mut part = stated(1);
        part.turns[0].at = Some(500);
        part
    };
    let world = World {
        inputs: vec![
            input("b", Route::Capture, vec![stated(1)]),
            input("b2", Route::Capture, vec![stated(1)]),
            input("b3", Route::Capture, vec![stated(0)]),
            input("a", Route::Capture, vec![stated(1)]),
            input("c", Route::Capture, vec![earlier()]),
        ],
        ..World::default()
    };
    assert_orders_agree(
        &world,
        &[
            (0..5).map(|i| part(i, 0)).collect(),
            (0..5).rev().map(|i| part(i, 0)).collect(),
            vec![part(1, 0), part(3, 0), part(0, 0), part(4, 0), part(2, 0)],
            vec![part(4, 0), part(2, 0), part(1, 0), part(0, 0), part(3, 0)],
        ],
    );
}

/// A message's time taken from another source is not that source's
/// statement about the messages after it: a file's later untimed messages
/// are ordered by the file's own times whenever the other source arrived,
/// and whether or not the file's next step states the message again.
#[test]
fn a_time_taken_from_another_source_does_not_order_the_first_sources_later_messages() {
    for restated in [false, true] {
        let mut appended = vec![turn("t1", None, Body::Text(0))];
        if restated {
            appended.insert(0, turn("t0", None, Body::Text(0)));
        }
        let world = World {
            inputs: vec![
                input(
                    "a",
                    Route::Live,
                    vec![
                        stating(vec![turn("t0", None, Body::Text(0))]),
                        stating(appended),
                    ],
                ),
                input(
                    "b",
                    Route::Capture,
                    vec![stating(vec![turn("t0", Some(1_000), Body::Nothing)])],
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
        // The shown message has the capture's time; the live file's
        // statement of it, and the message after it, have none.
        assert_eq!(
            query(
                &w,
                "SELECT m.id, m.at, chosen.order_time,
                        (SELECT p.at FROM message_parse p JOIN input_key i ON i.pk = p.input_pk
                         WHERE p.message_pk=m.pk AND i.id='a') AS stated
                 FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk ORDER BY m.id"
            ),
            [
                json!({"id": "claude-code:s~t0", "at": 1_000, "order_time": null, "stated": null}),
                json!({"id": "claude-code:s~t1", "at": null, "order_time": null, "stated": null}),
            ],
            "restated: {restated}"
        );
    }
}

/// A source's own statement stays readable when the shown message takes
/// its time, model and stop reason from other sources.
#[test]
fn a_statement_keeps_its_own_values_when_other_sources_supply_fields() {
    let w = test_archive();
    // Both finished and of the same text: the live statement supplies the
    // content, and the export the time and model it lacks.
    let (live, _) = message(
        "s",
        SHARED,
        &Turn {
            stop: true,
            ..turn("t0", None, Body::Text(0))
        },
    );
    let (exported, _) = message(
        "s",
        SHARED,
        &Turn {
            stop: true,
            model: Some(7),
            ..turn("t0", Some(5_000), Body::Text(0))
        },
    );
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, live.clone())], &["s"]),
        Some(&bytes("a", 0)),
    )
    .unwrap();
    let mut export = batch(
        "x",
        Route::Export,
        0,
        vec![row(0, exported.clone())],
        &["s"],
    );
    export.input.id = polylogue_model::BlobHash::of(&bytes("x", 0)).to_string();
    let export_input = export.input.id.clone();
    w.store_reading(export, Some(&bytes("x", 0))).unwrap();
    flushed(&w);
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let shown = reader.messages(&sid("s"), false).unwrap().remove(0);
    assert_eq!(shown.blocks, live.blocks);
    assert_eq!((shown.at, &shown.model), (exported.at, &exported.model));
    // Each source's whole statement is read back as the source made it.
    for stated in [&live, &exported] {
        let kept = crate::writer::parses::read_version_parse(
            reader.conn().unwrap(),
            &mut crate::content::Reader::default(),
            &[stated.id.to_string()],
            &stated.content_hash().unwrap().0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(&kept.message, stated);
    }
    assert_eq!(
        reader
            .query(
                "SELECT i.id AS input, p.at FROM message_parse p
                 JOIN input_key i ON i.pk = p.input_pk ORDER BY p.at",
                &[]
            )
            .unwrap(),
        [
            json!({"input": "a", "at": null}),
            json!({"input": export_input, "at": 5_000}),
        ]
    );
}

/// A content-named message that a file's rewrite no longer holds is not
/// shown, whichever contents are parsed first, and an event that names it
/// as the message it follows has no message to take a position from.
#[test]
fn a_message_the_rewrite_dropped_is_not_shown_when_the_older_contents_are_parsed_last() {
    let kept = |names: &[(&str, i64)]| {
        stating(
            names
                .iter()
                .map(|(name, at)| turn(name, Some(*at), Body::Text(0)))
                .collect(),
        )
    };
    let world = World {
        inputs: vec![input(
            "b",
            Route::Live,
            vec![Part {
                events: vec![event_after(Some("user-00-0"), false, None, 0)],
                header: header(),
                ..Part::default()
            }],
        )],
        rewritten: Some(Rewritten {
            contents: vec![
                kept(&[("user-00-0", 1_000), ("user-01-0", 2_000), ("t0", 3_000)]),
                kept(&[("user-01-0", 2_000), ("t0", 3_000)]),
            ],
            revisions: vec![0, 1],
            session: "s",
        }),
    };
    let (first, rewrite, events) = (Op::Contents(0), Op::Contents(1), part(0, 0));
    let stored_first = [Op::Revision(0), Op::Revision(1)];
    let w = assert_orders_agree(
        &world,
        &[
            [&stored_first[..], &[first, rewrite, events]].concat(),
            [&stored_first[..], &[rewrite, first, events]].concat(),
            [&stored_first[..], &[events, rewrite, first]].concat(),
            [&stored_first[..], &[rewrite, events, first]].concat(),
        ],
    );
    assert_eq!(
        query(&w, "SELECT id FROM message ORDER BY id"),
        [
            json!({"id": "claude-code:s~t0"}),
            json!({"id": "claude-code:s~user-01-0"}),
        ]
    );
    assert_eq!(
        query(&w, "SELECT after_message_id AS after, position FROM event"),
        [json!({"after": "claude-code:s~user-00-0", "position": 0})]
    );
}

/// A copy's message is shown once, in the session that records the copy as
/// an alias, whether the alias is known before or after the copy's rows.
#[test]
fn a_copys_message_is_shown_in_the_session_that_names_the_copy_in_either_order() {
    let world = World {
        inputs: vec![
            Input {
                session: "c",
                ..input(
                    "b",
                    Route::Capture,
                    vec![Part {
                        events: vec![event_after(Some("t0"), false, None, 0)],
                        ..stating(vec![turn("t0", Some(1_000), Body::Text(0))])
                    }],
                )
            },
            input(
                "a",
                Route::Live,
                vec![Part {
                    header: Some(Header {
                        subagent: false,
                        title: None,
                        records_copy: true,
                        in_directory: false,
                    }),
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
            "SELECT m.id, s.id AS session, e.after_message_id AS followed
             FROM message m JOIN session s ON s.pk = m.session_pk
             LEFT JOIN event e ON e.after_message_id = m.id"
        ),
        [json!({
            "id": "claude-code:s~t0",
            "session": "claude-code:s",
            "followed": "claude-code:s~t0",
        })]
    );
}

/// How often a generated world takes each of its rarer shapes. Every world
/// comes from the one generator; a family of worlds turns some of these up,
/// so shapes that need several rare things together are generated often.
#[derive(Debug, Clone, Copy)]
struct Odds {
    /// Of ten bodies and twice this many, how many are a call, and how
    /// many a result.
    calls: u32,
    timed: f64,
    /// A timed turn has the time its place among the names gives it.
    in_order: f64,
    parent: f64,
    /// A name (a parent, a followed message, a call, a message's own ID)
    /// is in the other session.
    elsewhere: f64,
    /// An event marks where the active path ends.
    path_marker: f64,
    records_copy: f64,
    /// An input states its rows under the copy.
    in_copy: f64,
    /// The rewritten file states its rows under the copy.
    file_in_copy: f64,
    /// A part reports outcomes of background calls.
    outcomes: f64,
    /// One input holds several hundred more messages.
    long: f64,
    /// A second session records the copy.
    claimed: f64,
    /// A part's turns are a call and its result by turns, as their places
    /// among the names give them.
    paired: f64,
    /// An event follows one of the messages every input can state.
    follows_stated: f64,
    /// A part states at least this many events.
    events: usize,
    /// The live file's times are a second later than the other inputs'
    /// times for the same messages.
    live_later: f64,
    /// An input's interpretation is withdrawn: its last parse fails at the
    /// chain's start, after an older parse was shown.
    withdrawn: f64,
    /// An input was first read by another parser version.
    parsed_before: f64,
    /// An input restates whole conversations.
    restates: f64,
    /// A second export, older or newer than the first, restates the
    /// conversations.
    second_export: f64,
    /// A part states another conversation beside its own, as a joint
    /// export does.
    joint: f64,
    /// A part states a session `k` that follows the session.
    linked: f64,
}

const GENERAL: Odds = Odds {
    calls: 1,
    timed: 0.5,
    in_order: 0.3,
    parent: 0.3,
    elsewhere: 0.17,
    path_marker: 0.2,
    records_copy: 0.17,
    in_copy: 0.3,
    file_in_copy: 0.2,
    outcomes: 0.2,
    long: 0.03,
    claimed: 0.17,
    paired: 0.0,
    follows_stated: 0.3,
    events: 0,
    live_later: 0.1,
    withdrawn: 1.0 / 6.0,
    parsed_before: 1.0 / 6.0,
    restates: 1.0 / 6.0,
    second_export: 0.1,
    joint: 0.1,
    linked: 1.0 / 6.0,
};
/// A file rewritten and saved back under a copy the session records, with
/// marks of the active path.
const A_COPYS_FILE: Odds = Odds {
    timed: 0.9,
    path_marker: 0.8,
    records_copy: 0.8,
    in_copy: 0.1,
    file_in_copy: 0.9,
    claimed: 0.03,
    follows_stated: 0.9,
    events: 1,
    ..GENERAL
};
/// Calls, their results, the outcomes reported for them, and enough
/// messages between a call and its result for a stored summary state.
const BACKGROUND_CALLS: Odds = Odds {
    calls: 3,
    timed: 0.95,
    in_order: 0.9,
    in_copy: 0.05,
    outcomes: 0.8,
    long: 0.7,
    claimed: 0.03,
    paired: 0.7,
    live_later: 0.8,
    ..GENERAL
};
/// Sources that state the same messages and displace each other: a better
/// statement arriving before or after the shown one, interpretations and
/// donors withdrawn, exports newer and older than each other restating
/// whole and joint conversations, and sessions spawned or forked with a
/// copy of their history.
const SWAPS_AND_WITHDRAWALS: Odds = Odds {
    timed: 0.8,
    in_copy: 0.1,
    claimed: 0.05,
    withdrawn: 0.35,
    parsed_before: 0.5,
    restates: 0.4,
    second_export: 0.7,
    joint: 0.4,
    linked: 0.4,
    ..GENERAL
};
/// Sessions whose rows name each other's messages.
const ACROSS_SESSIONS: Odds = Odds {
    parent: 0.8,
    elsewhere: 0.5,
    path_marker: 0.6,
    in_copy: 0.5,
    claimed: 0.4,
    ..GENERAL
};

fn body(odds: Odds) -> impl Strategy<Value = Body> {
    prop_oneof![
        4 => Just(Body::Text(0)),
        3 => Just(Body::Text(1)),
        1 => Just(Body::Nothing),
        odds.calls => Just(Body::Call),
        odds.calls => Just(Body::Result),
        2 => prop::sample::subsequence(vec![0u64, 1, 2, 3], 1..=4).prop_map(Body::Blocks),
    ]
}

fn rarely() -> impl Strategy<Value = bool> {
    prop::bool::weighted(1.0 / 6.0)
}

fn turns(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Vec<Turn>> {
    prop::collection::vec(
        (
            any::<bool>(),
            (
                prop::bool::weighted(odds.timed),
                prop::bool::weighted(odds.in_order),
                prop::sample::select(vec![1_000i64, 2_000, 3_000]),
            ),
            (body(odds), prop::bool::weighted(odds.paired)),
            any::<bool>(),
            prop::option::weighted(0.3, 0u8..2),
            prop::option::weighted(0.3, 1u64..3),
            prop::option::weighted(odds.parent, prop::bool::weighted(odds.elsewhere)),
            (
                prop::bool::weighted(odds.elsewhere),
                rarely(),
                prop::bool::weighted(odds.elsewhere / 2.0),
            ),
            0u64..8,
        ),
        names.len(),
    )
    .prop_map(move |stated| {
        names
            .iter()
            .zip(stated)
            .enumerate()
            .filter(|(_, (_, (held, ..)))| *held)
            .map(
                |(
                    place,
                    (
                        name,
                        (
                            _,
                            (timed, in_order, time),
                            (body, paired),
                            stop,
                            model,
                            output_tokens,
                            parent,
                            (call_elsewhere, native_call, id_elsewhere),
                            order,
                        ),
                    ),
                )| {
                    Turn {
                        name: (*name).to_owned(),
                        content_named: name.starts_with("user-"),
                        at: timed.then(|| {
                            if in_order {
                                1_000 * (place as i64 + 1).min(3)
                            } else {
                                time
                            }
                        }),
                        body: match (paired, place % 2) {
                            (false, _) => body,
                            (true, 0) => Body::Call,
                            (true, _) => Body::Result,
                        },
                        stop,
                        model,
                        output_tokens,
                        parent,
                        call_elsewhere,
                        id_elsewhere,
                        native_call,
                        order,
                    }
                },
            )
            .collect()
    })
}

fn events(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Vec<StatedEvent>> {
    let followed: Vec<Option<String>> = names
        .iter()
        .chain(&["stated-by-nothing"])
        .map(|name| Some((*name).to_owned()))
        .chain([None])
        .collect();
    let stated: Vec<Option<String>> = names
        .iter()
        .filter(|name| SHARED.contains(name))
        .map(|name| Some((*name).to_owned()))
        .collect();
    prop::collection::vec(
        (
            (
                prop::sample::select(followed),
                prop::sample::select(stated),
                prop::bool::weighted(odds.follows_stated),
            ),
            prop::bool::weighted(odds.elsewhere),
            any::<bool>(),
            prop::option::of(prop::sample::select(vec![1_500i64, 2_500])),
            (prop::bool::weighted(odds.path_marker), 0u8..2),
            rarely(),
        ),
        odds.events..3,
    )
    .prop_map(|events| {
        events
            .into_iter()
            .map(
                |(
                    (any, stated, follows_stated),
                    after_elsewhere,
                    ranged,
                    at,
                    (path_marker, kind),
                    of_input,
                )| StatedEvent {
                    after: if follows_stated { stated } else { any },
                    after_elsewhere,
                    ranged,
                    at,
                    kind: if path_marker { 2 } else { kind },
                    of_input,
                },
            )
            .collect()
    })
}

fn stated_part(names: &'static [&'static str], odds: Odds) -> impl Strategy<Value = Part> {
    (
        turns(names, odds),
        prop::option::weighted(
            0.8,
            (
                rarely(),
                prop::option::weighted(0.4, 0u8..2),
                prop::bool::weighted(odds.records_copy),
                any::<bool>(),
            ),
        ),
        events(names, odds),
        prop::collection::vec(
            (
                0u8..2,
                0u8..2,
                prop::option::of(prop::sample::select(vec![1_000i64, 2_000])),
            ),
            0..2,
        ),
        prop::option::weighted(
            odds.linked,
            (
                prop::sample::select(vec![
                    LinkKind::Continuation,
                    LinkKind::Spawn,
                    LinkKind::Fork,
                ]),
                any::<bool>(),
            ),
        ),
        rarely(),
        prop::option::weighted(
            odds.outcomes,
            prop::collection::vec(
                (
                    prop::sample::select(SHARED.to_vec()),
                    rarely(),
                    any::<bool>(),
                    prop::option::of(prop::sample::select(vec![2_500i64, 3_500])),
                ),
                1..4,
            ),
        ),
        (
            prop::option::weighted(odds.joint, prop::option::weighted(0.5, 0u8..2)),
            prop::option::weighted(0.2, 0u8..2),
        ),
    )
        .prop_map(
            |(turns, header, events, documents, link, ordered, outcomes, (other, repository))| {
                Part {
                    turns,
                    header: header.map(|(subagent, title, records_copy, in_directory)| Header {
                        subagent,
                        title,
                        records_copy,
                        in_directory,
                    }),
                    events,
                    documents: documents
                        .into_iter()
                        .map(|(id, text, time)| Doc { id, text, time })
                        .collect(),
                    link,
                    ordered,
                    outcomes: outcomes
                        .into_iter()
                        .flatten()
                        .map(|(name, native_call, failed, result_at)| Outcome {
                            name: name.to_owned(),
                            native_call,
                            failed,
                            result_at,
                        })
                        .collect(),
                    // Facts of `s` stated beside the part's own session: its
                    // session is then one that `s` can record as a copy.
                    other_session: other.map(|title| {
                        (
                            "s",
                            Header {
                                subagent: false,
                                title,
                                records_copy: false,
                                in_directory: false,
                            },
                        )
                    }),
                    filler: 0,
                    stated: Default::default(),
                    order_from: None,
                    repository,
                }
            },
        )
}

fn stated_input(
    name: &'static str,
    route: Route,
    parts: usize,
    odds: Odds,
) -> impl Strategy<Value = Option<Input>> {
    prop::option::weighted(
        0.75,
        (
            prop::bool::weighted(odds.in_copy),
            prop::bool::weighted(odds.restates),
            prop::collection::vec(stated_part(SHARED, odds), 1..=parts),
            prop::collection::vec(stated_part(SHARED, odds), parts),
            prop::bool::weighted(odds.parsed_before),
            rarely(),
            prop::bool::weighted(odds.withdrawn),
            prop::bool::weighted(odds.live_later),
        )
            .prop_map(
                move |(
                    in_copy,
                    repeats,
                    mut parts,
                    older,
                    parsed_before,
                    reparsed,
                    fails,
                    later,
                )| {
                    if later && route == Route::Live {
                        for turn in parts.iter_mut().flat_map(|part| &mut part.turns) {
                            turn.at = turn.at.map(|at| at + 1_000);
                        }
                    }
                    // An export arrives as deliveries, and a parse that
                    // fails does so at the start of its chain: each is one
                    // part.
                    let delivered = route == Route::Export;
                    if delivered || fails {
                        parts.truncate(1);
                    }
                    Input {
                        name,
                        format: "claude-code",
                        route,
                        session: if in_copy { "c" } else { "s" },
                        repeats,
                        older: parsed_before.then(|| older[..parts.len()].to_vec()),
                        parts,
                        reparsed,
                        delivered,
                        fails,
                    }
                },
            ),
    )
}

fn world(odds: Odds) -> impl Strategy<Value = World> {
    (
        stated_input("a", Route::Live, 2, odds),
        stated_input("b", Route::Capture, 2, odds),
        stated_input("b2", Route::Capture, 1, odds),
        stated_input("b3", Route::Capture, 1, odds),
        stated_input("x", Route::Export, 1, odds),
        // A second export, delivered before or after the first, that
        // restates the same conversations with what it holds then.
        (
            stated_input("x2", Route::Export, 1, odds),
            prop::bool::weighted(odds.second_export),
        )
            .prop_map(|(x2, present)| x2.filter(|_| present)),
        // A second session that records the copy: the copy then belongs to
        // neither when `s` records it too.
        prop::bool::weighted(odds.claimed),
        prop::bool::weighted(odds.long),
        prop::option::weighted(
            0.5,
            (
                prop::bool::weighted(odds.file_in_copy),
                prop::collection::vec(stated_part(IN_THE_FILE, odds), 3),
                prop::sample::select(vec![
                    vec![0usize, 1],
                    vec![0, 1, 0],
                    vec![0, 1, 2],
                    vec![0, 1, 2, 0],
                    vec![0, 1, 0, 1],
                    vec![0, 1, 2, 0, 1],
                    vec![0, 1, 2, 0, 2],
                ]),
            ),
        ),
    )
        .prop_map(|(a, b, b2, b3, x, x2, claimed_twice, long, rewritten)| {
            let mut inputs: Vec<Input> = [a, b, b2, b3, x, x2].into_iter().flatten().collect();
            if claimed_twice {
                inputs.push(Input {
                    session: "o",
                    ..input(
                        "o",
                        Route::Live,
                        vec![Part {
                            header: Some(Header {
                                subagent: false,
                                title: None,
                                records_copy: true,
                                in_directory: false,
                            }),
                            ..Part::default()
                        }],
                    )
                });
            }
            if long {
                inputs.push(input(
                    "f",
                    Route::Capture,
                    vec![Part {
                        filler: 520,
                        ..Part::default()
                    }],
                ));
            }
            World {
                inputs,
                rewritten: rewritten.map(|(in_copy, contents, revisions)| Rewritten {
                    session: if in_copy { "c" } else { "s" },
                    contents,
                    revisions,
                }),
            }
        })
}

fn worlds() -> impl Strategy<Value = World> {
    prop_oneof![
        5 => world(GENERAL),
        1 => world(A_COPYS_FILE),
        1 => world(BACKGROUND_CALLS),
        1 => world(ACROSS_SESSIONS),
        2 => world(SWAPS_AND_WITHDRAWALS),
    ]
}

/// One generated case: a world, the order its arrivals take, and what
/// happens around them.
type Generated = (
    World,
    Vec<u32>,
    Vec<bool>,
    Vec<bool>,
    Option<(usize, &'static str)>,
);

fn case() -> impl Strategy<Value = Generated> {
    (
        worlds(),
        prop::collection::vec(any::<u32>(), 16),
        prop::collection::vec(any::<bool>(), 8),
        prop::collection::vec(any::<bool>(), 8),
        prop::option::of((
            0usize..16,
            prop::sample::select(vec!["parse", "summary", "live", "capture_facts", "search"]),
        )),
    )
}

/// The world stored in the generated order, under the generated schedule
/// and with the summaries derived after every arrival, and in the reverse
/// of its inputs' order without a flush between, holds the rows of one
/// build of its final parses. So does an archive whose entries have other
/// numbers, which end with the digits of its own ID.
fn same_rows_in_any_order(
    (world, priorities, flush, derive, recompute): Generated,
) -> std::result::Result<(), TestCaseError> {
    prop_assume!(!world.ops().is_empty());
    let reference = built_once(&world);
    let order = world.ops_by(&priorities);
    let reversed: Vec<u32> = (0..16).rev().collect();
    for (order, schedule) in [
        (
            order.clone(),
            Schedule {
                flush,
                derive,
                recompute,
                restart: None,
            },
        ),
        // The same order with the summaries derived after every arrival:
        // a summary computed before a later arrival is what goes stale.
        (order, Schedule::committed(true)),
        (world.ops_by(&reversed), Schedule::committed(false)),
    ] {
        let other = stored(&world, &order, &schedule);
        let found = differences(&reference, &other);
        prop_assert!(found.is_empty(), "{:?}, {:?}\n{}", order, schedule, found);
    }
    let order = world.ops_by(&priorities);
    let numbered = stored_in(
        TestArchive::with_digits(),
        &world,
        &order,
        &Schedule::committed(false),
        &mut |_, _| {},
    );
    let found = differences(&reference, &numbered);
    prop_assert!(found.is_empty(), "other numbers: {:?}\n{}", order, found);
    Ok(())
}

/// The minimal cases proptest saved in
/// `proptest-regressions/writer/tests/arrival_orders.txt`, kept as named
/// examples so they run whatever seed the property draws from.
mod saved_cases {
    use super::*;

    /// The same untimed response follows a timed message in just one capture.
    /// Its placement comes from that capture even when the other supplies its fields.
    fn check_repeated_response(inputs: Vec<Input>, response: &str) {
        let world = World {
            inputs,
            ..World::default()
        };
        let mut order = world.ops();
        let forward = order.clone();
        order.reverse();
        let archive = assert_orders_agree(&world, &[forward, order]);
        assert_eq!(
            query(
                &archive,
                "SELECT id FROM message ORDER BY session_order, id"
            ),
            [json!({"id": "claude-code:s~t0"}), json!({"id": response})]
        );
    }

    #[test]
    fn repeated_response_follows_a_timed_text() {
        let response = turn("t2", None, Body::Text(1));
        let capture = |name, turns| {
            input(
                name,
                Route::Capture,
                vec![Part {
                    turns,
                    ..Part::default()
                }],
            )
        };
        check_repeated_response(
            vec![
                input("a", Route::Live, vec![Part::default()]),
                capture("b", vec![response.clone()]),
                capture("b3", vec![turn("t0", Some(1_000), Body::Text(0)), response]),
            ],
            "claude-code:s~t2",
        );
    }

    #[test]
    fn repeated_response_follows_a_timed_block() {
        let response = Turn {
            stop: true,
            output_tokens: Some(1),
            ..turn("t1", None, Body::Text(0))
        };
        check_repeated_response(
            vec![
                input("b", Route::Capture, vec![stating(vec![response.clone()])]),
                input(
                    "b3",
                    Route::Capture,
                    vec![stating(vec![
                        turn("t0", None, Body::Blocks(vec![1])),
                        response,
                    ])],
                ),
            ],
            "claude-code:s~t1",
        );
    }

    /// The live statement displaces the call but leaves a tied result in place.
    #[test]
    fn a_replaced_call_leaves_no_work_span_at_a_tied_result() {
        let live = Part {
            turns: vec![
                turn("t1", Some(1000), Body::Text(0)),
                turn("t3", None, Body::Text(0)),
            ],
            ..Default::default()
        };
        let export = Part {
            ordered: true,
            turns: vec![
                Turn {
                    order: 7,
                    ..turn("t0", None, Body::Result)
                },
                Turn {
                    order: 7,
                    ..turn("t3", None, Body::Call)
                },
            ],
            ..Default::default()
        };
        let mut priorities = vec![0; 16];
        priorities[0] = 1_444_115_658;
        same_rows_in_any_order((
            World {
                inputs: vec![
                    input("a", Route::Live, vec![live]),
                    chain("b", Route::Capture, "c", vec![Part::default()]),
                    Input {
                        delivered: true,
                        ..input("x", Route::Export, vec![export])
                    },
                ],
                ..Default::default()
            },
            priorities,
            vec![false; 8],
            vec![false; 8],
            None,
        ))
        .unwrap();
    }

    /// A live file states a call, then a part that holds only a header. (saved as `cc 5b62912b3537…`)
    #[test]
    fn a_call_then_a_part_holding_only_a_header() {
        same_rows_in_any_order((
            World {
                inputs: vec![input(
                    "a",
                    Route::Live,
                    vec![
                        Part {
                            turns: vec![turn("t3", None, Body::Call)],
                            ..Default::default()
                        },
                        Part {
                            header: header(),
                            ..Default::default()
                        },
                    ],
                )],
                ..Default::default()
            },
            vec![0; 16],
            vec![false; 8],
            vec![false; 8],
            None,
        ))
        .unwrap();
    }

    /// An export restates a captured message and names its parent in the copy, beside a session that records the copy. (saved as `cc 85b8f63f02d0…`)
    #[test]
    fn an_export_restating_a_captured_message_whose_parent_is_in_the_copy() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    input(
                        "b2",
                        Route::Capture,
                        vec![Part {
                            turns: vec![turn("t2", None, Body::Text(0))],
                            ..Default::default()
                        }],
                    ),
                    input(
                        "x",
                        Route::Export,
                        vec![Part {
                            turns: vec![Turn {
                                parent: Some(true),
                                ..turn("t2", None, Body::Text(0))
                            }],
                            ..Default::default()
                        }],
                    ),
                    chain(
                        "o",
                        Route::Live,
                        "o",
                        vec![Part {
                            header: Some(Header {
                                records_copy: true,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }],
                    ),
                ],
                ..Default::default()
            },
            vec![0; 16],
            vec![false; 8],
            vec![false; 8],
            None,
        ))
        .unwrap();
    }

    /// A reparsed capture of `s` and a delivered export of the copy first read by another parser version, beside a rewritten file. (saved as `cc efaae6d2227e…`)
    #[test]
    fn a_reparsed_capture_and_a_delivered_export_of_the_copy_read_first_by_another_parser() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        reparsed: true,
                        ..input(
                            "b3",
                            Route::Capture,
                            vec![Part {
                                turns: vec![Turn {
                                    stop: true,
                                    output_tokens: Some(2),
                                    parent: Some(false),
                                    order: 2,
                                    ..turn("t2", None, Body::Call)
                                }],
                                events: vec![event_after(Some("t0"), true, None, 0)],
                                documents: vec![Doc::default()],
                                link: Some((LinkKind::Continuation, false)),
                                repository: Some(1),
                                ..Default::default()
                            }],
                        )
                    },
                    Input {
                        older: Some(vec![Part {
                            turns: vec![
                                Turn {
                                    stop: true,
                                    model: Some(1),
                                    native_call: true,
                                    order: 2,
                                    ..turn("t0", Some(1000), Body::Text(0))
                                },
                                Turn {
                                    parent: Some(true),
                                    id_elsewhere: true,
                                    ..turn("t1", None, Body::Text(0))
                                },
                                Turn {
                                    stop: true,
                                    order: 7,
                                    ..turn("t3", Some(2000), Body::Result)
                                },
                            ],
                            header: Some(Header {
                                subagent: true,
                                ..Default::default()
                            }),
                            events: vec![
                                event_after(Some("t3"), true, Some(2500), 0),
                                StatedEvent {
                                    of_input: true,
                                    ..event_after(Some("stated-by-nothing"), true, Some(2500), 0)
                                },
                            ],
                            documents: vec![Doc {
                                id: 1,
                                text: 1,
                                ..Default::default()
                            }],
                            ..Default::default()
                        }]),
                        delivered: true,
                        ..chain(
                            "x",
                            Route::Export,
                            "c",
                            vec![Part {
                                turns: vec![Turn {
                                    stop: true,
                                    model: Some(0),
                                    output_tokens: Some(1),
                                    parent: Some(false),
                                    id_elsewhere: true,
                                    order: 4,
                                    ..turn("t1", Some(1000), Body::Text(0))
                                }],
                                header: header(),
                                documents: vec![Doc {
                                    time: Some(2000),
                                    ..Default::default()
                                }],
                                ..Default::default()
                            }],
                        )
                    },
                ],
                rewritten: Some(Rewritten {
                    session: "s",
                    contents: vec![
                        Part {
                            events: vec![
                                event_after(Some("t1"), false, Some(1500), 0),
                                StatedEvent {
                                    after_elsewhere: true,
                                    ..event_after(Some("t1"), false, None, 0)
                                },
                            ],
                            ordered: true,
                            ..Default::default()
                        },
                        Part {
                            turns: vec![
                                Turn {
                                    parent: Some(true),
                                    order: 7,
                                    ..turn("user-00-0", None, Body::Result)
                                },
                                Turn {
                                    parent: Some(true),
                                    order: 2,
                                    ..turn("t0", Some(3000), Body::Text(0))
                                },
                            ],
                            header: Some(Header {
                                records_copy: true,
                                in_directory: true,
                                ..Default::default()
                            }),
                            events: vec![
                                StatedEvent {
                                    after_elsewhere: true,
                                    ..event_after(Some("t1"), true, Some(1500), 1)
                                },
                                event_after(Some("t0"), false, None, 1),
                            ],
                            documents: vec![Doc {
                                id: 1,
                                text: 1,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                        Part {
                            header: Some(Header {
                                subagent: true,
                                ..Default::default()
                            }),
                            events: vec![
                                StatedEvent {
                                    of_input: true,
                                    ..event_after(Some("t1"), false, Some(1500), 2)
                                },
                                event_after(Some("user-00-0"), true, Some(2500), 0),
                            ],
                            documents: vec![Doc::default()],
                            link: Some((LinkKind::Continuation, false)),
                            repository: Some(0),
                            ..Default::default()
                        },
                    ],
                    revisions: vec![0, 1, 0, 1],
                }),
            },
            vec![
                3259283791, 954913340, 23193632, 2035159817, 2245079816, 1304344221, 1573892175,
                2073942899, 3605446553, 2381870695, 1888265780, 2477710037, 3844877116, 3792191284,
                271185709, 3243991487,
            ],
            vec![true, false, false, true, true, true, false, true],
            vec![false, true, true, false, false, false, true, true],
            None,
        ))
        .unwrap();
    }

    /// Five inputs across `s`, the copy and `o`, one parse failing at its start, background-call outcomes and a rewritten file, with the summary group recomputed first. (saved as `cc 3fca79da0eb2…`)
    #[test]
    fn a_failing_parse_and_background_outcomes_with_the_summary_group_recomputed() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    Input {
                        fails: true,
                        ..input("a", Route::Live, vec![Part::default()])
                    },
                    input(
                        "b",
                        Route::Capture,
                        vec![
                            Part {
                                turns: vec![
                                    Turn {
                                        stop: true,
                                        parent: Some(false),
                                        order: 6,
                                        ..turn("t1", None, Body::Text(1))
                                    },
                                    Turn {
                                        parent: Some(false),
                                        order: 6,
                                        ..turn("t2", None, Body::Call)
                                    },
                                    Turn {
                                        stop: true,
                                        output_tokens: Some(1),
                                        parent: Some(true),
                                        call_elsewhere: true,
                                        id_elsewhere: true,
                                        order: 5,
                                        ..turn("t3", None, Body::Text(0))
                                    },
                                ],
                                header: Some(Header {
                                    subagent: true,
                                    in_directory: true,
                                    ..Default::default()
                                }),
                                events: vec![
                                    event_after(Some("t3"), false, None, 2),
                                    StatedEvent {
                                        of_input: true,
                                        ..event_after(Some("t3"), true, Some(2500), 1)
                                    },
                                ],
                                outcomes: vec![
                                    Outcome {
                                        name: "t3".into(),
                                        failed: true,
                                        result_at: Some(3500),
                                        ..Default::default()
                                    },
                                    Outcome {
                                        name: "t1".into(),
                                        native_call: true,
                                        failed: true,
                                        result_at: Some(2500),
                                    },
                                ],
                                ..Default::default()
                            },
                            Part {
                                turns: vec![
                                    Turn {
                                        stop: true,
                                        call_elsewhere: true,
                                        order: 5,
                                        ..turn("t0", Some(3000), Body::Text(1))
                                    },
                                    Turn {
                                        stop: true,
                                        parent: Some(true),
                                        order: 1,
                                        ..turn("t3", None, Body::Text(1))
                                    },
                                ],
                                header: Some(Header {
                                    title: Some(0),
                                    ..Default::default()
                                }),
                                events: vec![
                                    StatedEvent {
                                        after_elsewhere: true,
                                        of_input: true,
                                        ..event_after(Some("t3"), true, None, 2)
                                    },
                                    StatedEvent {
                                        after_elsewhere: true,
                                        of_input: true,
                                        ..event_after(
                                            Some("stated-by-nothing"),
                                            false,
                                            Some(2500),
                                            2,
                                        )
                                    },
                                ],
                                documents: vec![Doc {
                                    id: 1,
                                    text: 1,
                                    ..Default::default()
                                }],
                                repository: Some(0),
                                ..Default::default()
                            },
                        ],
                    ),
                    chain(
                        "b3",
                        Route::Capture,
                        "c",
                        vec![Part {
                            turns: vec![
                                Turn {
                                    stop: true,
                                    model: Some(0),
                                    parent: Some(true),
                                    ..turn("t0", Some(3000), Body::Nothing)
                                },
                                Turn {
                                    parent: Some(false),
                                    order: 6,
                                    ..turn("t1", None, Body::Call)
                                },
                                Turn {
                                    model: Some(0),
                                    parent: Some(false),
                                    order: 3,
                                    ..turn("t2", Some(3000), Body::Text(0))
                                },
                            ],
                            header: header(),
                            documents: vec![Doc {
                                time: Some(2000),
                                ..Default::default()
                            }],
                            repository: Some(1),
                            ..Default::default()
                        }],
                    ),
                    Input {
                        delivered: true,
                        ..chain(
                            "x",
                            Route::Export,
                            "c",
                            vec![Part {
                                turns: vec![Turn {
                                    parent: Some(false),
                                    order: 4,
                                    ..turn("t2", None, Body::Nothing)
                                }],
                                header: Some(Header {
                                    in_directory: true,
                                    ..Default::default()
                                }),
                                documents: vec![Doc {
                                    time: Some(1000),
                                    ..Default::default()
                                }],
                                repository: Some(0),
                                ..Default::default()
                            }],
                        )
                    },
                    chain(
                        "o",
                        Route::Live,
                        "o",
                        vec![Part {
                            header: Some(Header {
                                records_copy: true,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }],
                    ),
                ],
                rewritten: Some(Rewritten {
                    session: "s",
                    contents: vec![
                        Part {
                            turns: vec![Turn {
                                parent: Some(false),
                                order: 1,
                                ..turn("t0", Some(3000), Body::Text(0))
                            }],
                            header: Some(Header {
                                title: Some(1),
                                in_directory: true,
                                ..Default::default()
                            }),
                            events: vec![event_after(Some("user-01-0"), false, Some(1500), 2)],
                            documents: vec![Doc::default()],
                            ..Default::default()
                        },
                        Part {
                            turns: vec![
                                Turn {
                                    stop: true,
                                    parent: Some(false),
                                    order: 6,
                                    ..turn("user-01-0", None, Body::Nothing)
                                },
                                Turn {
                                    output_tokens: Some(2),
                                    parent: Some(false),
                                    id_elsewhere: true,
                                    native_call: true,
                                    order: 1,
                                    ..turn("t0", Some(3000), Body::Text(0))
                                },
                            ],
                            header: header(),
                            events: vec![StatedEvent {
                                after_elsewhere: true,
                                ..event_after(Some("stated-by-nothing"), true, None, 0)
                            }],
                            outcomes: vec![
                                Outcome {
                                    name: "t1".into(),
                                    failed: true,
                                    result_at: Some(2500),
                                    ..Default::default()
                                },
                                Outcome {
                                    name: "t0".into(),
                                    failed: true,
                                    result_at: Some(2500),
                                    ..Default::default()
                                },
                            ],
                            ..Default::default()
                        },
                        Part {
                            turns: vec![Turn {
                                stop: true,
                                model: Some(0),
                                output_tokens: Some(2),
                                parent: Some(false),
                                call_elsewhere: true,
                                order: 1,
                                ..turn("user-01-0", None, Body::Text(0))
                            }],
                            header: Some(Header {
                                in_directory: true,
                                ..Default::default()
                            }),
                            documents: vec![Doc {
                                id: 1,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                    ],
                    revisions: vec![0, 1],
                }),
            },
            vec![
                2807183448, 51927968, 1371551245, 3620243750, 3105088876, 4281170604, 1984865180,
                2358461812, 143784858, 4234070207, 449582275, 3736696823, 498652160, 527402797,
                3172327773, 656297550,
            ],
            vec![true, false, true, true, false, false, false, false],
            vec![true, false, false, false, true, false, false, true],
            Some((0, "summary")),
        ))
        .unwrap();
    }

    /// A capture of the copy first read by another parser version, a reparsed delivered export and a session recording the copy. (saved as `cc 6c11faae7aa4…`)
    #[test]
    fn a_capture_of_the_copy_read_first_by_another_parser_and_a_reparsed_export() {
        same_rows_in_any_order((
            World {
                inputs: vec![
                    input(
                        "a",
                        Route::Live,
                        vec![
                            Part {
                                turns: vec![turn("t0", None, Body::Text(0))],
                                ..Default::default()
                            },
                            Part {
                                header: Some(Header {
                                    records_copy: true,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            },
                        ],
                    ),
                    Input {
                        older: Some(vec![Part {
                            turns: vec![
                                Turn {
                                    parent: Some(true),
                                    call_elsewhere: true,
                                    order: 1,
                                    ..turn("t1", None, Body::Blocks(vec![1]))
                                },
                                Turn {
                                    stop: true,
                                    output_tokens: Some(1),
                                    parent: Some(true),
                                    order: 4,
                                    ..turn("t3", Some(3000), Body::Text(0))
                                },
                            ],
                            header: Some(Header {
                                records_copy: true,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }]),
                        ..chain(
                            "b",
                            Route::Capture,
                            "c",
                            vec![Part {
                                turns: vec![
                                    Turn {
                                        output_tokens: Some(2),
                                        parent: Some(true),
                                        call_elsewhere: true,
                                        order: 4,
                                        ..turn("t0", Some(1000), Body::Text(1))
                                    },
                                    Turn {
                                        stop: true,
                                        output_tokens: Some(2),
                                        parent: Some(false),
                                        call_elsewhere: true,
                                        order: 7,
                                        ..turn("t1", Some(2000), Body::Call)
                                    },
                                    Turn {
                                        stop: true,
                                        parent: Some(false),
                                        call_elsewhere: true,
                                        native_call: true,
                                        order: 3,
                                        ..turn("t2", Some(1000), Body::Text(0))
                                    },
                                ],
                                header: Some(Header {
                                    subagent: true,
                                    in_directory: true,
                                    ..Default::default()
                                }),
                                events: vec![StatedEvent {
                                    after_elsewhere: true,
                                    ..event_after(Some("t0"), true, Some(2500), 2)
                                }],
                                documents: vec![Doc {
                                    id: 1,
                                    text: 1,
                                    time: Some(1000),
                                }],
                                ..Default::default()
                            }],
                        )
                    },
                    Input {
                        reparsed: true,
                        delivered: true,
                        ..chain(
                            "x",
                            Route::Export,
                            "c",
                            vec![Part {
                                turns: vec![Turn {
                                    stop: true,
                                    model: Some(0),
                                    parent: Some(true),
                                    id_elsewhere: true,
                                    ..turn("t2", Some(3000), Body::Text(0))
                                }],
                                header: Some(Header {
                                    subagent: true,
                                    title: Some(0),
                                    records_copy: true,
                                    in_directory: true,
                                }),
                                ..Default::default()
                            }],
                        )
                    },
                    chain(
                        "o",
                        Route::Live,
                        "o",
                        vec![Part {
                            header: Some(Header {
                                records_copy: true,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }],
                    ),
                ],
                ..Default::default()
            },
            vec![
                2488183091, 3548353285, 3358318094, 159977615, 482422093, 4249056697, 1118188243,
                120161316, 1427339350, 412925854, 3398286079, 3572542662, 2506978776, 3588746953,
                1223635092, 3079413697,
            ],
            vec![false, true, true, true, false, true, true, true],
            vec![false, true, true, false, true, true, true, false],
            None,
        ))
        .unwrap();
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A generated world stored under any schedule holds the rows of one
    /// build of its final parses.
    #[test]
    fn any_arrival_order_and_division_gives_the_same_rows(case in case()) {
        same_rows_in_any_order(case)?;
    }

    /// The same, with sessions composed whole in pages of one or two event
    /// IDs.
    #[test]
    fn any_arrival_order_gives_the_same_rows_in_pages_of_one_or_two_events(
        case in case(),
        events in 1usize..=2,
    ) {
        crate::writer::session_rows::set_events_per_page(events);
        same_rows_in_any_order(case)?;
    }
}

/// The same property over two thousand cases, on every core.
fn two_thousand_generated_worlds_give_the_same_rows_in_any_order() {
    // Each case holds archives open, with their files: many at once pass a
    // process's usual limit on open files, which is raised to the most the
    // process may have.
    let mut files = rustix::process::getrlimit(rustix::process::Resource::Nofile);
    files.current = files.maximum;
    rustix::process::setrlimit(rustix::process::Resource::Nofile, files).unwrap();
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let cases = 2_000u32.div_ceil(threads as u32);
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(move || {
                    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
                        cases,
                        failure_persistence: None,
                        // Each thread and each run draws its own cases; a
                        // seed pinned for the gate would repeat one set
                        // on every core. A failure prints its case.
                        rng_seed: proptest::test_runner::RngSeed::Random,
                        ..ProptestConfig::default()
                    });
                    runner
                        .run(&case(), same_rows_in_any_order)
                        .map_err(|error| error.to_string())
                })
            })
            .collect();
        let failed: Vec<String> = runs
            .into_iter()
            .filter_map(|run| run.join().expect("a run ends").err())
            .collect();
        assert!(failed.is_empty(), "{}", failed.join("\n\n"));
    });
}

/// The same property over twenty thousand cases, for a run that asks for
/// it by name: ten tests of two thousand cases, each on every core, run
/// one after another so that each is a process of its own and what a
/// thousand archives leave open goes with it (`--run-ignored only
/// --test-threads 1 -E 'test(twenty_thousand_generated_worlds)'`). The
/// runner's time limit for these tests is raised in `.config/nextest.toml`.
mod twenty_thousand_generated_worlds {
    macro_rules! two_thousand_cases {
        ($($part:ident)*) => {$(
            #[test]
            #[ignore = "two thousand cases take every core for some minutes"]
            fn $part() {
                super::two_thousand_generated_worlds_give_the_same_rows_in_any_order();
            }
        )*};
    }
    two_thousand_cases!(first second third fourth fifth sixth seventh eighth ninth tenth);
}

/// A message ID two conversations state with different content shows in
/// each what its own source recorded, whichever arrives first: the origin
/// keeps the ID, and the copy's file shows its own message, named from the
/// ID and its text, in the origin's place when the copy is read.
#[test]
fn a_message_two_conversations_state_differently_shows_each_its_own_source() {
    use polylogue_model::{CopyMode, CopyObservation, CopyRun};
    let mut names = Vec::new();
    for origin_first in [true, false] {
        let w = test_archive();
        let at = |mut message: Message, ms: i64| {
            message.at = Timestamp::from_unix_ms(ms);
            message
        };
        let first = at(
            text_message("h1", "s", Role::User, "the original text", None),
            1_000,
        );
        let second = at(
            text_message("h2", "s", Role::User, "the same after", None),
            2_000,
        );
        let origin = batch(
            "origin",
            Route::Live,
            0,
            vec![row(0, first.clone()), row(1, second.clone())],
            &["s"],
        );
        let redacted = at(
            text_message("h1", "s", Role::User, "[redacted]", None),
            1_000,
        );
        let own = at(
            text_message("b1", "b", Role::User, "the copy's own prompt", None),
            3_000,
        );
        let mut copy = batch(
            "copy",
            Route::Live,
            0,
            vec![row(0, redacted), row(1, second), row(2, own)],
            &["b"],
        );
        copy.parse[0].output.copies.push(CopyObservation::Source {
            run: CopyRun {
                parent: sid("s"),
                child: sid("b"),
                mode: CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        });
        let (a, b) = if origin_first {
            (origin, copy)
        } else {
            (copy, origin)
        };
        w.store_reading(a, Some(&SOURCE_RECORD)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let when = format!("origin first: {origin_first}");
        assert_eq!(
            texts(&w, "s"),
            ["the original text", "the same after"],
            "{when}"
        );
        let pool = ReadPool::open(&w.archive).unwrap();
        let r = pool.reader().unwrap();
        let read: Vec<String> = r
            .messages(&sid("b"), true)
            .unwrap()
            .iter()
            .map(Message::text)
            .collect();
        assert_eq!(
            read,
            ["[redacted]", "the same after", "the copy's own prompt"],
            "{when}"
        );
        let rows = query(
            &w,
            "SELECT m.id, m.copy_of FROM message m JOIN session s ON s.pk=m.session_pk
             WHERE s.id='claude-code:b' ORDER BY m.session_order",
        );
        assert_eq!(rows.len(), 2, "{when}: {rows:?}");
        assert_eq!(rows[0]["copy_of"], "claude-code:h1", "{when}");
        names.push(rows[0]["id"].clone());
    }
    assert_eq!(names[0], names[1], "the name does not depend on arrival");
    let digest = blake3::hash(b"claude-code:h1\n[redacted]").to_hex();
    assert_eq!(
        names[0],
        format!("claude-code:b~{}", &digest.as_str()[..16])
    );
}

/// Two conversations state one message with different content, and a link
/// says which is its origin. Two files state that link. It decides the
/// origin until the last of them no longer states it, as in an archive
/// that never read the statement.
#[test]
fn a_link_decides_the_origin_until_its_last_statement_is_withdrawn() {
    let conversations = || {
        [("zebra", "the first text"), ("apple", "another text")].map(|(session, text)| {
            batch(
                &format!("{session}-file"),
                Route::Live,
                0,
                vec![row(0, text_message("m", session, Role::User, text, None))],
                &[session],
            )
        })
    };
    let link_file = |name: &str, stated: bool| {
        let own = format!("{name}-session");
        let id = format!("{name}-message");
        let mut file = batch(
            name,
            Route::Live,
            0,
            vec![row(0, text_message(&id, &own, Role::User, name, None))],
            &[&own, "zebra", "apple"],
        );
        if stated {
            file.parse[0].output.links = vec![Link {
                parent: sid("zebra"),
                child: sid("apple"),
                kind: LinkKind::Continuation,
                copies_prefix: false,
                reason: None,
                branch_point: None,
                call_id: None,
                evidence: "synthetic explicit marker".into(),
            }];
        }
        file
    };
    let shown = |w: &TestArchive| {
        query(
            w,
            "SELECT s.id AS session, m.id, m.copy_of, m.session_order
             FROM message m JOIN session s ON s.pk=m.session_pk ORDER BY s.id, m.id",
        )
    };
    let built = |stated: [bool; 2]| {
        let w = test_archive();
        let mut chains = Vec::new();
        for file in conversations() {
            w.store_reading(file, Some(&SOURCE_RECORD)).unwrap();
        }
        for (name, stated) in ["one", "two"].into_iter().zip(stated) {
            let stored = w
                .store_reading(link_file(name, stated), Some(&SOURCE_RECORD))
                .unwrap();
            chains.push(stored.chain);
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        (w, chains)
    };

    let owner = |w: &TestArchive| {
        query(
            w,
            "SELECT i.id FROM session_link l JOIN input_key i ON i.pk=l.input_pk",
        )
    };
    let (w, chains) = built([true, true]);
    // Tied statements choose the first input by name. Retracting that
    // input moves the source even while the shown messages remain linked.
    assert_eq!(owner(&w), [json!({"id":"one"})]);
    let linked = shown(&w);
    let unlinked = shown(&built([false, false]).0);
    assert_ne!(linked, unlinked, "the link decides something");
    for (name, chain, expected) in [("one", chains[0], &linked), ("two", chains[1], &unlinked)] {
        let file = link_file(name, false);
        let mut replacement = Replacement::new().unwrap();
        replacement.push(file.parse[0].clone()).unwrap();
        w.writer
            .replace_chain(file.input.clone(), chain, file.length, replacement)
            .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        assert_eq!(&shown(&w), expected, "after {name} no longer states it");
        if name == "one" {
            assert_eq!(owner(&w), [json!({"id":"two"})]);
        } else {
            assert!(owner(&w).is_empty());
        }
    }
}

/// Two captures state the same message, each with a generated title of the
/// session. The later statement joins the shown message without changing
/// its row; the title still counts its input's times.
#[test]
fn a_repeat_of_the_shown_message_counts_for_the_sessions_title() {
    for titles in [[0, 1], [1, 0]] {
        let stated = |title| Part {
            turns: vec![Turn {
                stop: true,
                ..turn("t0", Some(1000), Body::Call)
            }],
            header: header().map(|header| Header {
                title: Some(title),
                ..header
            }),
            ..Part::default()
        };
        let part = |input| Op::Part { input, part: 0 };
        assert_orders_agree(
            &World {
                inputs: vec![
                    input("b", Route::Capture, vec![stated(titles[0])]),
                    input("b3", Route::Capture, vec![stated(titles[1])]),
                ],
                rewritten: None,
            },
            &[vec![part(0), part(1)], vec![part(1), part(0)]],
        );
    }
}

#[test]
fn three_distinct_copies_keep_their_own_contents_when_links_or_prefixes_arrive_last() {
    use polylogue_model::{CopyMode, CopyObservation, CopyRun};
    let mut previous = None;
    for (prefix, links_first) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut w = test_archive();
        let mut edges = batch(
            "edges",
            Route::Live,
            0,
            vec![],
            &["zebra", "apple", "berry"],
        );
        for child in ["apple", "berry"] {
            if prefix {
                edges.parse[0].output.copies.push(CopyObservation::Source {
                    run: CopyRun {
                        parent: sid("zebra"),
                        child: sid(child),
                        mode: CopyMode::FromChain,
                        source: None,
                    },
                    expected_members: None,
                });
                continue;
            }
            edges.parse[0].output.links.push(Link {
                parent: sid("zebra"),
                child: sid(child),
                kind: LinkKind::Continuation,
                copies_prefix: false,
                reason: None,
                branch_point: None,
                call_id: None,
                evidence: "synthetic continuation".into(),
            });
        }
        let stated = edges.parse[0].clone();
        let source = (edges.input.clone(), edges.length);
        let mut batches = vec![edges];
        for name in ["zebra", "apple", "berry"] {
            batches.push(batch(
                name,
                Route::Live,
                0,
                vec![row(0, text_message("common", name, Role::User, name, None))],
                &[name],
            ));
        }
        if !links_first {
            batches.reverse();
        }
        let shown = |w: &TestArchive| {
            query(
                w,
                "SELECT s.id AS session, m.id, m.copy_of FROM message m JOIN session s ON s.pk=m.session_pk ORDER BY s.id",
            )
        };
        let mut unlinked = None;
        for (n, file) in batches.into_iter().enumerate() {
            if n == 3 && !links_first {
                w = w.reopen_after(|_| {});
                unlinked = Some(shown(&w));
            }
            w.store_reading(file, Some(&SOURCE_RECORD)).unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        }
        for name in ["zebra", "apple", "berry"] {
            assert_eq!(texts(&w, name), [name]);
        }
        let rows = shown(&w);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2]["id"], "claude-code:common");
        assert!(
            rows[..2]
                .iter()
                .all(|row| row["copy_of"] == "claude-code:common")
        );
        assert_eq!(previous.get_or_insert_with(|| rows.clone()), &rows);
        if let Some(before) = unlinked {
            // A reference alone cannot explain copies. Restoring the
            // original evidence in a reparse must recover the same IDs.
            let mut reference = stated.clone();
            reference.output.copies.clear();
            reference.output.links.clear();
            for child in ["apple", "berry"] {
                let mut link = Link::new(LinkKind::Reference, sid("zebra"), sid(child), "mention");
                link.reason = Some(polylogue_model::ReferenceReason::Mention);
                reference.output.links.push(link);
            }
            for (part, expected) in [(reference, before), (stated, rows)] {
                let mut replacement = Replacement::new().unwrap();
                replacement.push(part).unwrap();
                w.writer
                    .replace_chain(source.0.clone(), 1, source.1, replacement)
                    .unwrap();
                assert!(w.writer.flush().unwrap().errors.is_empty());
                assert_eq!(shown(&w), expected);
            }
        }
    }
}
