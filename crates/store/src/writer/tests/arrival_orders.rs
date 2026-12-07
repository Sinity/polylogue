//! The index's rows do not depend on the order its statements arrived in,
//! how their writes were divided into transactions, or whether a table
//! group was recomputed on the way (docs/architecture.md, one path).
//!
//! One session is stated by a live file read in two steps, a capture, an
//! export, a file whose contents were rewritten, and events that follow
//! messages. The sources may hold the same message with different text,
//! times and stop reasons, and the live file's second step may state a
//! message of its first again; the rewrite may drop messages its first
//! contents named by their content; an event may arrive before the message
//! it follows, or follow one that nothing states. Each world is stored through
//! the writer in several arrival orders and compared row by row
//! ([`crate::index_rows`]).
use super::*;
use proptest::prelude::*;
use serde_json::json;

/// One message as one source states it.
#[derive(Debug, Clone)]
struct Turn {
    id: String,
    /// Named by its content: a later rewrite of its file that no longer
    /// holds it retracts it.
    content_named: bool,
    at: Option<i64>,
    /// Which text the source holds for it; `2` is no content at all.
    text: u8,
    stop: bool,
}

/// One event of the session: the message it follows when it names one,
/// whether it has a record range of its own, and its time.
#[derive(Debug, Clone)]
struct Follows {
    after: Option<String>,
    ranged: bool,
    at: Option<i64>,
}

#[derive(Debug, Clone, Default)]
struct World {
    /// The live file's first step and the step appended to it.
    live: [Vec<Turn>; 2],
    capture: Vec<Turn>,
    export: Vec<Turn>,
    /// A file's first contents, and which of their turns its rewrite holds.
    first_contents: Vec<Turn>,
    kept: Vec<bool>,
    events: Vec<Follows>,
}

/// One arrival at the writer.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Arrival {
    Live(usize),
    Capture,
    Export,
    FirstContents,
    Rewrite,
    Events,
}

impl World {
    fn live_parts(&self) -> Vec<&[Turn]> {
        self.live
            .iter()
            .filter(|part| !part.is_empty())
            .map(Vec::as_slice)
            .collect()
    }

    /// Every arrival the world has, in the order a single pass over the
    /// sources would bring them.
    fn arrivals(&self) -> Vec<Arrival> {
        let mut found: Vec<Arrival> = (0..self.live_parts().len()).map(Arrival::Live).collect();
        if !self.capture.is_empty() {
            found.push(Arrival::Capture);
        }
        if !self.export.is_empty() {
            found.push(Arrival::Export);
        }
        if !self.first_contents.is_empty() {
            found.extend([Arrival::FirstContents, Arrival::Rewrite]);
        }
        if !self.events.is_empty() {
            found.push(Arrival::Events);
        }
        found
    }

    /// The arrivals sorted by `priorities`; an append still follows the
    /// bytes it extends.
    fn arrivals_by(&self, priorities: &[u32]) -> Vec<Arrival> {
        let all = self.arrivals();
        let mut keyed: Vec<(u32, usize)> = (0..all.len())
            .map(|n| (priorities[n % priorities.len()], n))
            .collect();
        keyed.sort_unstable();
        let mut found: Vec<Arrival> = keyed.into_iter().map(|(_, n)| all[n]).collect();
        let place = |found: &[Arrival], part| found.iter().position(|a| *a == Arrival::Live(part));
        if let (Some(first), Some(second)) = (place(&found, 0), place(&found, 1))
            && second < first
        {
            found.swap(first, second);
        }
        found
    }
}

fn message(turn: &Turn) -> Message {
    let mut message = text_message(
        &turn.id,
        "s",
        Role::Assistant,
        &format!("{} as source text {}", turn.id, turn.text),
        turn.stop.then_some("end_turn"),
    );
    if turn.text == 2 {
        message.blocks.clear();
    }
    message.at = turn.at.and_then(Timestamp::from_unix_ms);
    if message.at.is_none() {
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
    }
    message
}

fn rows_of(start: u64, turns: &[Turn]) -> Vec<MessageRow> {
    turns
        .iter()
        .enumerate()
        .map(|(n, turn)| MessageRow {
            id_kind: if turn.content_named {
                polylogue_model::IdKind::Content
            } else {
                polylogue_model::IdKind::Native
            },
            ..row(start + 10 * n as u64, message(turn))
        })
        .collect()
}

/// The bytes of one step of an input: an imported input is named by them.
fn bytes(input: &str, start: u64) -> Vec<u8> {
    format!("{input}@{start};")
        .bytes()
        .cycle()
        .take(100)
        .collect()
}

fn event(n: usize, follows: &Follows) -> Event {
    Event {
        session: Some(sid("s")),
        kind: format!("kind-{n}"),
        at: follows.at.and_then(Timestamp::from_unix_ms),
        at_quality: if follows.at.is_some() {
            polylogue_model::TimeQuality::Intrinsic
        } else {
            polylogue_model::TimeQuality::Unknown
        },
        at_precision: follows.at.map(|_| polylogue_model::Precision::Instant),
        at_until: None,
        after: follows
            .after
            .as_ref()
            .map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap()),
        range: follows.ranged.then_some((10 * n as u64, 10 * n as u64 + 5)),
        data: json!({"n": n}),
    }
}

fn flushed(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// Every text is held by a block row or a statement kept apart from block
/// rows, the counts of the latter are right, and every row names rows the
/// index holds.
fn assert_custody(w: &TestArchive, when: &str) {
    assert_eq!(
        super::reparse::text_custody(w),
        json!([{"texts": 0, "wrong_owner_counts": 0}]),
        "{when}"
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query(
                "SELECT \"table\", rowid, parent FROM pragma_foreign_key_check",
                &[]
            )
            .unwrap(),
        Vec::<Json>::new(),
        "{when}"
    );
}

/// Stores the world through the writer: `arrivals` in order, a flush after
/// each one `flush` marks, and before arrival `recompute.0` the table group
/// `recompute.1` dropped and recomputed as an index whose rule for it moved.
fn stored(
    world: &World,
    arrivals: &[Arrival],
    flush: &[bool],
    recompute: Option<(usize, &str)>,
) -> TestArchive {
    let mut w = test_archive();
    // Both contents of the rewritten file are in the archive before either
    // is parsed: a build from stored originals parses the newest first.
    let rewritten = (!world.first_contents.is_empty()).then(|| {
        let first = batch(
            "r",
            Route::Live,
            0,
            rows_of(0, &world.first_contents),
            &["s"],
        );
        let first = w.commit_source(first, &[b'1'; 100]).unwrap();
        let kept: Vec<Turn> = world
            .first_contents
            .iter()
            .zip(&world.kept)
            .filter(|(_, kept)| **kept)
            .map(|(turn, _)| turn.clone())
            .collect();
        let mut second = batch("r", Route::Live, 0, rows_of(0, &kept), &["s"]);
        second.change = Change::Rewritten;
        let second = w.commit_source(second, &[b'2'; 100]).unwrap();
        (first, second)
    });
    for (n, arrival) in arrivals.iter().enumerate() {
        if let Some((at, group)) = recompute
            && at == n
        {
            (w, _) = super::recompute::recomputed(w, group);
        }
        let reading = |input: &str, route: Route, start: u64, turns: &[Turn]| {
            let mut read = batch(input, route, start, rows_of(start, turns), &["s"]);
            if route.is_imported() {
                read.input.id = polylogue_model::BlobHash::of(&bytes(input, 0)).to_string();
            }
            w.store_reading(read, Some(&bytes(input, start))).unwrap();
        };
        match *arrival {
            Arrival::Live(part) => reading(
                "a",
                Route::Live,
                100 * part as u64,
                world.live_parts()[part],
            ),
            Arrival::Capture => reading("b", Route::Capture, 0, &world.capture),
            Arrival::Export => reading("x", Route::Export, 0, &world.export),
            Arrival::FirstContents => w
                .writer
                .send(rewritten.as_ref().unwrap().0.clone())
                .unwrap(),
            Arrival::Rewrite => w
                .writer
                .send(rewritten.as_ref().unwrap().1.clone())
                .unwrap(),
            Arrival::Events => {
                let mut read = batch("e", Route::Live, 0, Vec::new(), &["s"]);
                read.parse[0].output.events = world
                    .events
                    .iter()
                    .enumerate()
                    .map(|(n, follows)| event(n, follows))
                    .collect();
                w.store_reading(read, Some(&bytes("e", 0))).unwrap();
            }
        }
        if flush[n % flush.len()] {
            flushed(&w);
            assert_custody(&w, &format!("after {arrival:?} of {arrivals:?}"));
        }
    }
    super::recompute::settled(&w);
    assert_custody(&w, &format!("after {arrivals:?}"));
    w
}

/// What differs between the rows of two stored worlds, as text; empty when
/// nothing does.
pub(super) fn differences(first: &TestArchive, second: &TestArchive) -> String {
    crate::index_rows::compare(&first.archive.index_db(), &second.archive.index_db(), 5)
        .unwrap()
        .differences
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// Every one of `orders` gives the rows of the world's own order, flushed
/// after each arrival; returns that first index.
fn assert_orders_agree(world: &World, orders: &[Vec<Arrival>]) -> TestArchive {
    let reference = stored(world, &world.arrivals(), &[true], None);
    for order in orders {
        for flush in [true, false] {
            let other = stored(world, order, &[flush], None);
            let found = differences(&reference, &other);
            assert!(
                found.is_empty(),
                "{order:?}, flushed after each arrival: {flush}\n{found}"
            );
        }
    }
    reference
}

fn turn(id: &str, at: Option<i64>, text: u8) -> Turn {
    Turn {
        id: id.into(),
        content_named: false,
        at,
        text,
        stop: false,
    }
}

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
        live: [
            vec![turn("t0", Some(1_000), 0), turn("t1", Some(2_000), 0)],
            Vec::new(),
        ],
        events: vec![
            Follows {
                after: Some("t1".into()),
                ranged: false,
                at: None,
            },
            Follows {
                after: Some("t1".into()),
                ranged: true,
                at: Some(1_500),
            },
        ],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![Arrival::Live(0), Arrival::Events],
            vec![Arrival::Events, Arrival::Live(0)],
        ],
    );
    assert_eq!(
        query(
            &w,
            "SELECT e.kind, e.position, e.after_message_id AS after,
                    (SELECT p.position FROM event_parse p WHERE p.event_id = e.id) AS stated
             FROM event e ORDER BY e.kind"
        ),
        [
            json!({"kind": "kind-0", "position": 10, "after": "claude-code:t1", "stated": -1}),
            json!({"kind": "kind-1", "position": 10, "after": "claude-code:t1", "stated": 10}),
        ]
    );
}

/// A message's time taken from another source is not that source's
/// statement about the messages after it: a file's later untimed messages
/// are ordered by the file's own times whenever the other source arrived,
/// and whether or not the file's next step states the message again.
#[test]
fn a_time_taken_from_another_source_does_not_order_the_first_sources_later_messages() {
    for restated in [false, true] {
        let mut appended = vec![turn("t1", None, 0)];
        if restated {
            appended.insert(0, turn("t0", None, 0));
        }
        let world = World {
            live: [vec![turn("t0", None, 0)], appended],
            capture: vec![turn("t0", Some(1_000), 2)],
            ..World::default()
        };
        let w = assert_orders_agree(
            &world,
            &[
                vec![Arrival::Live(0), Arrival::Live(1), Arrival::Capture],
                vec![Arrival::Live(0), Arrival::Capture, Arrival::Live(1)],
                vec![Arrival::Capture, Arrival::Live(0), Arrival::Live(1)],
            ],
        );
        // The shown message has the capture's time; the live file's
        // statement of it, and the message after it, have none.
        assert_eq!(
            query(
                &w,
                "SELECT m.id, m.at, m.order_time,
                        (SELECT p.at FROM message_parse p JOIN input_key i ON i.pk = p.input_pk
                         WHERE p.message_id = m.id AND i.id = 'a') AS stated
                 FROM message m ORDER BY m.id"
            ),
            [
                json!({"id": "claude-code:t0", "at": 1_000, "order_time": null, "stated": null}),
                json!({"id": "claude-code:t1", "at": null, "order_time": null, "stated": null}),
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
    let mut live = message(&turn("t0", None, 0));
    live.model = None;
    let mut exported = message(&Turn {
        stop: true,
        ..turn("t0", Some(5_000), 1)
    });
    exported.model = Some("model-x".into());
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
    let named = |n: usize, at| Turn {
        content_named: true,
        ..turn(&format!("s~user-0{n}-0"), Some(at), 0)
    };
    let world = World {
        first_contents: vec![
            named(0, 1_000),
            named(1, 2_000),
            turn("kept", Some(3_000), 0),
        ],
        kept: vec![false, true, true],
        events: vec![Follows {
            after: Some("s~user-00-0".into()),
            ranged: false,
            at: None,
        }],
        ..World::default()
    };
    let w = assert_orders_agree(
        &world,
        &[
            vec![Arrival::FirstContents, Arrival::Rewrite, Arrival::Events],
            vec![Arrival::Rewrite, Arrival::FirstContents, Arrival::Events],
            vec![Arrival::Events, Arrival::Rewrite, Arrival::FirstContents],
            vec![Arrival::Rewrite, Arrival::Events, Arrival::FirstContents],
        ],
    );
    assert_eq!(
        query(&w, "SELECT id FROM message ORDER BY id"),
        [
            json!({"id": "claude-code:kept"}),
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
    let copy = SessionId::parse("ai-studio:content-copy").unwrap();
    let known = SessionId::parse("ai-studio:drive-file").unwrap();
    let found = |alias_first: bool| {
        let w = test_archive();
        let mut copied_message = text_message("m", "m", Role::User, "copied", None);
        copied_message.id = MessageId::parse("ai-studio:content-copy~prompt").unwrap();
        copied_message.session = copy.clone();
        let mut event = event(
            0,
            &Follows {
                after: None,
                ranged: false,
                at: None,
            },
        );
        event.session = Some(copy.clone());
        event.after = Some(copied_message.id.clone());
        let mut copied = batch(
            "copied",
            Route::Capture,
            0,
            vec![row(1, copied_message)],
            &[],
        );
        copied.parse[0]
            .output
            .sessions
            .push(Session::new(copy.clone(), SessionKind::Main));
        copied.parse[0].output.events.push(event);
        let mut native = batch("native", Route::Live, 0, vec![], &[]);
        let mut facts = Session::new(known.clone(), SessionKind::Main);
        facts.aliases.push(copy.clone());
        native.parse[0].output.sessions.push(facts);
        let order = if alias_first {
            [native, copied]
        } else {
            [copied, native]
        };
        for read in order {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
            flushed(&w);
        }
        super::recompute::settled(&w);
        assert_custody(&w, "a copy and its alias");
        w
    };
    let (alias_first, copy_first) = (found(true), found(false));
    assert_eq!(differences(&alias_first, &copy_first), "");
    assert_eq!(
        query(
            &alias_first,
            "SELECT m.id, s.id AS session, e.after_message_id AS followed
             FROM message m JOIN session s ON s.pk = m.session_pk
             LEFT JOIN event e ON e.after_message_id = m.id"
        ),
        [json!({
            "id": "ai-studio:drive-file~prompt",
            "session": "ai-studio:drive-file",
            "followed": "ai-studio:drive-file~prompt",
        })]
    );
}

fn turns(ids: &'static [&'static str], content_named: bool) -> impl Strategy<Value = Vec<Turn>> {
    prop::collection::vec(
        (
            any::<bool>(),
            prop::option::of(prop::sample::select(vec![1_000i64, 2_000, 3_000])),
            prop_oneof![4 => Just(0u8), 3 => Just(1u8), 1 => Just(2u8)],
            any::<bool>(),
        ),
        ids.len(),
    )
    .prop_map(move |held| {
        ids.iter()
            .zip(held)
            .filter(|(_, (held, ..))| *held)
            .map(|(id, (_, at, text, stop))| Turn {
                id: (*id).to_owned(),
                content_named,
                at,
                text,
                stop,
            })
            .collect()
    })
}

const SHARED: &[&str] = &["t0", "t1", "t2", "t3"];
const NAMED_BY_CONTENT: &[&str] = &["s~user-00-0", "s~user-01-0", "s~user-02-0"];

fn world() -> impl Strategy<Value = World> {
    let followed: Vec<Option<String>> = SHARED
        .iter()
        .chain(NAMED_BY_CONTENT)
        .chain(&["stated-by-nothing"])
        .map(|id| Some((*id).to_owned()))
        .chain([None])
        .collect();
    (
        (turns(SHARED, false), turns(SHARED, false)),
        turns(SHARED, false),
        turns(SHARED, false),
        (
            turns(NAMED_BY_CONTENT, true),
            prop::collection::vec(any::<bool>(), NAMED_BY_CONTENT.len() + 1),
        ),
        prop::collection::vec(
            (
                prop::sample::select(followed),
                any::<bool>(),
                prop::option::of(prop::sample::select(vec![1_500i64, 2_500])),
            ),
            0..4,
        ),
    )
        .prop_map(
            |((first, appended), capture, export, (mut first_contents, kept), events)| {
                if !first_contents.is_empty() {
                    // The file always keeps one message with an ID of its own,
                    // so its rewrite is a parse with rows.
                    first_contents.push(turn("r-kept", Some(2_000), 0));
                }
                let mut kept: Vec<bool> = kept.into_iter().take(first_contents.len()).collect();
                if let Some(last) = kept.last_mut() {
                    *last = true;
                }
                World {
                    live: [first, appended],
                    capture,
                    export,
                    first_contents,
                    kept,
                    events: events
                        .into_iter()
                        .map(|(after, ranged, at)| Follows { after, ranged, at })
                        .collect(),
                }
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// A generated world stored in any arrival order, flushed wherever, with
    /// any table group but the statements' own recomputed on the way, holds
    /// the rows its own order gives.
    #[test]
    fn any_arrival_order_and_division_gives_the_same_rows(
        world in world(),
        priorities in prop::collection::vec(any::<u32>(), 8),
        flush in prop::collection::vec(any::<bool>(), 8),
        recompute in prop::option::of((
            0usize..8,
            prop::sample::select(vec!["summary", "live", "capture_facts", "search"]),
        )),
    ) {
        let reference = stored(&world, &world.arrivals(), &[true], None);
        let order = world.arrivals_by(&priorities);
        let mut reversed = world.arrivals();
        reversed.reverse();
        let place = |found: &[Arrival], part| found.iter().position(|a| *a == Arrival::Live(part));
        if let (Some(first), Some(second)) = (place(&reversed, 0), place(&reversed, 1)) {
            reversed.swap(first, second);
        }
        let recompute = recompute.map(|(at, group)| (at % order.len().max(1), group));
        for (order, flush, recompute) in [
            (&order, &flush[..], recompute),
            (&reversed, &[false][..], None),
        ] {
            let other = stored(&world, order, flush, recompute);
            let found = differences(&reference, &other);
            prop_assert!(
                found.is_empty(),
                "{:?}, flushes {:?}, recompute {:?}\n{}",
                order, flush, recompute, found
            );
        }
    }
}
