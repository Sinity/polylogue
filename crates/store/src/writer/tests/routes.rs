//! One conversation through several routes: the shown message is composed
//! field group by field group by route precedence (docs/sessions.md).
use super::*;
use proptest::prelude::*;

fn answer(text: &str) -> Message {
    let mut message = text_message("r", "s", Role::Assistant, text, None);
    message.at = None;
    message.at_quality = polylogue_model::TimeQuality::Unknown;
    message.at_precision = None;
    message
}

fn at(ms: i64) -> (Option<Timestamp>, polylogue_model::TimeQuality) {
    (
        Timestamp::from_unix_ms(ms),
        polylogue_model::TimeQuality::Intrinsic,
    )
}

fn timed(mut message: Message, ms: i64) -> Message {
    (message.at, message.at_quality) = at(ms);
    message.at_precision = Some(polylogue_model::Precision::Instant);
    message
}

/// Each input's bytes: an imported input is named by them.
fn bytes(input: &str) -> Vec<u8> {
    input.bytes().cycle().take(100).collect()
}

fn input_id(input: &str, route: Route) -> String {
    if route.is_imported() {
        polylogue_model::BlobHash::of(&bytes(input)).to_string()
    } else {
        input.to_owned()
    }
}

struct RouteInput {
    batch: Batch,
    bytes: Vec<u8>,
}

fn route_input(input: &str, route: Route, message: Message, page_text: bool) -> RouteInput {
    let mut row = row(0, message);
    row.page_text = page_text;
    let mut batch = batch(input, route, 0, vec![row], &["s"]);
    batch.input.id = input_id(input, route);
    RouteInput {
        batch,
        bytes: bytes(input),
    }
}

/// Stores the parses in the given order, each through the writer.
fn store(inputs: &[RouteInput], order: &[usize]) -> TestArchive {
    let w = test_archive();
    for &n in order {
        let parse = w
            .commit_source(inputs[n].batch.clone(), &inputs[n].bytes)
            .unwrap();
        w.writer.send(parse).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
    }
    w
}

fn shown(w: &TestArchive) -> Message {
    let pool = ReadPool::open(&w.archive).unwrap();
    let mut messages = pool.reader().unwrap().messages(&sid("s"), false).unwrap();
    assert_eq!(messages.len(), 1);
    messages.remove(0)
}

/// The main route's input, then each other field group and its input.
fn routes(w: &TestArchive) -> (String, Vec<(String, String)>) {
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let main = conn
        .query_row(
            "SELECT i.id FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let groups = conn
        .prepare(
            "SELECT r.field_group,i.id FROM message_route r JOIN message_parse donor ON donor.pk=r.statement_pk
             JOIN input_key i ON i.pk=donor.input_pk
             ORDER BY r.field_group",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    (main, groups)
}

#[test]
fn routes_merge_by_field() {
    // The capture has the provider's text and stop reason; the export of
    // the same text adds the time, model and usage the capture lacks.
    let mut captured = answer("the text");
    captured.stop_reason = Some("end_turn".into());
    let mut exported = timed(answer("the text"), 5_000);
    exported.model = Some("model-x".into());
    exported.usage.output = Some(7);
    let inputs = [
        route_input("capture", Route::Capture, captured.clone(), false),
        route_input("export", Route::Export, exported.clone(), false),
    ];
    let mut expected = captured;
    expected.at = exported.at;
    expected.at_quality = exported.at_quality;
    expected.at_precision = exported.at_precision;
    expected.model = exported.model.clone();
    expected.usage = exported.usage.clone();
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), expected, "order {order:?}");
        super::items::assert_entry_kinds(
            &w,
            "s",
            &[
                (None, polylogue_model::read::EntryKind::Header),
                (Some(0), polylogue_model::read::EntryKind::Text),
            ],
        );
        assert_eq!(
            routes(&w),
            (
                "capture".into(),
                vec![
                    ("model".into(), input_id("export", Route::Export)),
                    ("time".into(), input_id("export", Route::Export)),
                    ("usage".into(), input_id("export", Route::Export)),
                ]
            ),
            "order {order:?}"
        );
    }
}

#[test]
fn newer_export_keeps_dropped_field() {
    // The newer export no longer carries the model the older one recorded.
    let mut older = timed(answer("text"), 5_000);
    older.model = Some("model-x".into());
    older.stop_reason = Some("end_turn".into());
    let mut newer = older.clone();
    newer.model = None;
    let inputs = [
        route_input("export-older", Route::Export, older.clone(), false),
        route_input("export-newer", Route::Export, newer, false),
    ];
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), older, "order {order:?}");
    }
}

#[test]
fn page_capture_never_overrides_a_field() {
    // Page text outranks nothing, though the capture route outranks exports;
    // it supplies only a field no other route has.
    let mut page = timed(answer("the text"), 9_000);
    page.model = Some("model-from-page".into());
    let mut exported = timed(answer("the text"), 5_000);
    exported.stop_reason = Some("end_turn".into());
    let inputs = [
        route_input("page", Route::Capture, page, true),
        route_input("export", Route::Export, exported.clone(), false),
    ];
    let mut expected = exported;
    expected.model = Some("model-from-page".into());
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), expected, "order {order:?}");
        assert_eq!(
            routes(&w),
            (
                input_id("export", Route::Export),
                vec![("model".into(), "page".into())]
            ),
            "order {order:?}"
        );
    }
}

/// A field group comes only from a parse that states the content shown, so
/// a parse of other text supplies nothing to it: the export's time, model and
/// usage stay with the export's text, which the capture outranks.
#[test]
fn a_parse_of_other_text_lends_no_field() {
    let mut captured = answer("captured text");
    captured.stop_reason = Some("end_turn".into());
    let mut exported = timed(answer("exported text"), 5_000);
    exported.model = Some("model-x".into());
    exported.usage.output = Some(7);
    let inputs = [
        route_input("capture", Route::Capture, captured.clone(), false),
        route_input("export", Route::Export, exported, false),
    ];
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), captured, "order {order:?}");
        assert_eq!(routes(&w), ("capture".into(), vec![]), "order {order:?}");
    }
}

/// A capture known to be in progress (no stop reason from an origin that
/// records one) does not supply the content while a finished export of
/// other text exists, and supplies it nothing: the export's whole message is
/// shown, never the capture's truncated text marked finished by the
/// export's stop reason.
#[test]
fn a_finished_export_outranks_an_in_progress_capture_of_other_text() {
    let captured = answer("the text cut sh");
    let mut exported = timed(answer("the text cut short by the capture"), 5_000);
    exported.stop_reason = Some("end_turn".into());
    exported.model = Some("model-x".into());
    let inputs = [
        route_input("capture", Route::Capture, captured, false),
        route_input("export", Route::Export, exported.clone(), false),
    ];
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), exported, "order {order:?}");
        assert_eq!(
            routes(&w),
            (input_id("export", Route::Export), vec![]),
            "order {order:?}"
        );
        let in_progress: bool = rusqlite::Connection::open(w.archive.index_db())
            .unwrap()
            .query_row("SELECT in_progress FROM message", [], |r| r.get(0))
            .unwrap();
        assert!(!in_progress, "order {order:?}");
    }
}

/// Every row the composition writes, named by natural keys.
fn composed_rows(w: &TestArchive) -> Vec<String> {
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let mut rows = Vec::new();
    for sql in [
        "SELECT m.id,s.id,i.id,chosen.chain,chosen.message_id,chosen.session_id,m.session_order,
                m.role,m.written_by,m.prompt_kind,m.model,m.at,hex(m.at_time),m.parent_id,m.in_progress,
                m.input_tokens,m.output_tokens,m.stop_reason,m.attrs_json,m.words,m.cost_nusd
         FROM message m JOIN session s ON s.pk=m.session_pk JOIN message_parse chosen ON chosen.pk=m.statement_pk
         JOIN input_key i ON i.pk=chosen.input_pk",
        "SELECT m.id,r.field_group,i.id,donor.chain,donor.message_id,donor.session_id
         FROM message m JOIN message_route r ON r.message_pk=m.pk JOIN message_parse donor ON donor.pk=r.statement_pk
             JOIN input_key i ON i.pk=donor.input_pk",
        "SELECT m.id,b.position,b.kind,(SELECT pl_text_at(pl_group_body(g.body,g.at,g.length),b.content_start,b.content_length) FROM content_group g WHERE g.id=b.content_group),t.id IS NOT NULL FROM block b JOIN message m ON m.pk=b.message_pk LEFT JOIN text t ON t.id=b.text_id",
        "SELECT i.id,s.chain,s.message_id,s.session_id,m.id,s.source_start,s.source_length,
                s.route,s.finish_state,hex(s.hash) FROM message_parse s
         JOIN input_key i ON i.pk=s.input_pk LEFT JOIN message m ON m.pk=s.message_pk",
    ] {
        let mut statement = conn.prepare(sql).unwrap();
        let columns = statement.column_count();
        let mut found: Vec<String> = statement
            .query_map([], |r| {
                (0..columns)
                    .map(|n| r.get::<_, rusqlite::types::Value>(n).map(|v| format!("{v:?}")))
                    .collect::<rusqlite::Result<Vec<_>>>()
                    .map(|values| values.join("|"))
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        found.sort();
        rows.extend(found);
    }
    rows
}

/// A parse's route as the precedence names it: page text is its own class.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Class {
    route: Route,
    page_text: bool,
}

/// The route precedence of docs/sessions.md, step 3: `live`, `capture`,
/// `recorded`, `export`, `copy`, then `page_text`.
fn precedence(class: Class) -> usize {
    if class.page_text {
        return 5;
    }
    match class.route {
        Route::Live => 0,
        Route::Capture => 1,
        Route::Recorded => 2,
        Route::Export => 3,
        Route::Copy => 4,
        Route::PageText => 5,
    }
}

#[derive(Debug, Clone)]
struct Generated {
    class: Class,
    text: u8,
    at: Option<i64>,
    model: Option<u8>,
    output: Option<u64>,
    stop: bool,
}

impl Generated {
    fn message(&self) -> Message {
        let mut message = answer(&format!("text {}", self.text));
        if let Some(ms) = self.at {
            message = timed(message, ms);
        }
        message.model = self.model.map(|m| format!("model-{m}"));
        message.usage.output = self.output;
        message.stop_reason = self.stop.then(|| "end_turn".into());
        message
    }
}

/// The shown message by docs/sessions.md: the content from the reading not
/// known to be in progress (no stop reason, and not page text or an export,
/// whose finish is unknown), then by route precedence; each other field group
/// from the reading of the same text that has it, one not in progress first,
/// then by route precedence. The classes
/// of one case are distinct, so the same-route and content-hash tie-breaks
/// never apply. Returns the message and the class that supplied its content.
fn precedence_model(inputs: &[Generated]) -> (Message, Class) {
    // Exports and page text record no stop reason: their finish is unknown.
    let in_progress =
        |r: &Generated| !r.stop && !r.class.page_text && r.class.route != Route::Export;
    let content = inputs
        .iter()
        .min_by_key(|r| (in_progress(r), precedence(r.class)))
        .unwrap();
    // The generated readings hold one text block each, so a reading of the
    // same text holds the same blocks.
    let supplier = |has: fn(&Message) -> bool| {
        inputs
            .iter()
            .filter(|r| r.text == content.text && has(&r.message()))
            .min_by_key(|r| (in_progress(r), precedence(r.class)))
    };
    let mut shown = content.message();
    if let Some(r) = supplier(|m| m.at.is_some()) {
        let m = r.message();
        (shown.at, shown.at_quality, shown.at_precision) = (m.at, m.at_quality, m.at_precision);
    }
    if let Some(r) = supplier(|m| m.model.is_some()) {
        shown.model = r.message().model;
    }
    if let Some(r) = supplier(|m| m.usage.output.is_some()) {
        shown.usage = r.message().usage;
    }
    if let Some(r) = supplier(|m| m.stop_reason.is_some()) {
        shown.stop_reason = r.message().stop_reason;
    }
    (shown, content.class)
}

fn generated() -> impl Strategy<Value = Vec<Generated>> {
    let classes = [
        (Route::Live, false),
        (Route::Capture, false),
        (Route::Export, false),
        (Route::Copy, false),
        (Route::Capture, true),
    ]
    .map(|(route, page_text)| Class { route, page_text });
    (
        prop::sample::subsequence(classes.to_vec(), 2..=4),
        prop::collection::vec(
            (
                0u8..3,
                prop::option::of(1_000i64..1_003),
                prop::option::of(0u8..2),
                prop::option::of(1u64..3),
                any::<bool>(),
            ),
            4,
        ),
    )
        .prop_map(|(classes, fields)| {
            classes
                .into_iter()
                .zip(fields)
                .map(|(class, (text, at, model, output, stop))| Generated {
                    class,
                    text,
                    at,
                    model,
                    output,
                    stop,
                })
                .collect()
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Parses arriving in any order show the message the route precedence
    /// composes and write identical rows.
    #[test]
    fn arrival_order_property_identical_rows(
        inputs in generated(),
        rotation in 0usize..4,
    ) {
        let batches: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(n, r)| {
                route_input(&format!("input-{n}"), r.class.route, r.message(), r.class.page_text)
            })
            .collect();
        let forward: Vec<usize> = (0..batches.len()).collect();
        let reversed: Vec<usize> = forward.iter().rev().copied().collect();
        let mut rotated = forward.clone();
        rotated.rotate_left(rotation % batches.len());
        let (expected, content) = precedence_model(&inputs);
        let main = {
            let n = inputs.iter().position(|r| r.class == content).unwrap();
            input_id(&format!("input-{n}"), content.route)
        };
        let mut first_rows = None;
        for order in [&forward, &reversed, &rotated] {
            let w = store(&batches, order);
            prop_assert_eq!(&shown(&w), &expected, "order {:?}", order);
            prop_assert_eq!(&routes(&w).0, &main, "order {:?}", order);
            let rows = composed_rows(&w);
            prop_assert_eq!(first_rows.get_or_insert_with(|| rows.clone()), &rows);
        }
    }
}

/// A claude.ai export records no model or stop reason; its browser capture
/// of the same response does, with the same text and another block beside
/// it (the page renders a file the export lists apart). In either arrival
/// order the export's content is shown with the capture's model and stop
/// reason: the capture states the same text and is finished.
#[test]
fn an_exports_message_shows_the_model_and_stop_reason_of_a_capture_of_the_same_text() {
    let exported = timed(answer("the whole answer"), 5_000);
    let mut captured = answer("the whole answer");
    captured.blocks.push(polylogue_model::Block::Other {
        type_name: "rendered_file".into(),
        data: serde_json::json!({"name": "a.png"}),
    });
    captured.model = Some("model-x".into());
    captured.stop_reason = Some("end_turn".into());
    let inputs = [
        route_input("export", Route::Export, exported.clone(), false),
        route_input("capture", Route::Copy, captured, false),
    ];
    let mut expected = exported;
    expected.model = Some("model-x".into());
    expected.stop_reason = Some("end_turn".into());
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), expected, "order {order:?}");
    }
}

/// An export taken while the response was still being written holds
/// shorter text; a finished capture of the whole response, outranked by the
/// export's route, has other text and gives it no stop reason, so the
/// truncated text never reads finished.
#[test]
fn a_finished_statement_of_other_text_gives_no_stop_reason() {
    let exported = timed(answer("the answer cut sh"), 5_000);
    let mut captured = answer("the answer cut short by the export");
    captured.model = Some("model-x".into());
    captured.stop_reason = Some("end_turn".into());
    let inputs = [
        route_input("export", Route::Export, exported.clone(), false),
        route_input("capture", Route::Copy, captured, false),
    ];
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), exported, "order {order:?}");
    }
}

/// Two statements without text state nothing alike: an export holding only
/// a tool block takes no stop reason from a finished capture holding only
/// another block, in either arrival order.
#[test]
fn statements_without_text_lend_no_stop_reason() {
    let only = |name: &str| {
        let mut message = answer("unused");
        message.blocks = vec![polylogue_model::Block::Other {
            type_name: name.into(),
            data: serde_json::json!({}),
        }];
        message
    };
    let exported = timed(only("exported_block"), 5_000);
    let mut captured = only("captured_block");
    captured.model = Some("model-x".into());
    captured.stop_reason = Some("end_turn".into());
    let inputs = [
        route_input("export", Route::Export, exported.clone(), false),
        route_input("capture", Route::Copy, captured, false),
    ];
    for order in [[0, 1], [1, 0]] {
        let w = store(&inputs, &order);
        assert_eq!(shown(&w), exported, "order {order:?}");
    }
}
