//! Changes a display diff would miss. Two inputs A and B state the same
//! blocks of message `m` at different record ranges; A's covering
//! observation is earlier and B's finished statement is shown. B's export
//! states `m` without blocks under another conversation, supplying its
//! usage. (B's own live chain cannot: within one input a chain keeps only
//! its first statement of a message, docs/sessions.md, Sources.) Each cut varies one fact and checks what the shown text cannot:
//! the trace, first-seen time, which statement is credited with each field
//! group, the original coordinates a citation holds, a pinned reader, and
//! ancestry after a parent edge is supplied and retracted.
//!
//! The access-revocation case belongs to delivery scope, not to the index,
//! and is not exercised here.
use super::*;
use polylogue_model::{FieldGroup, Reference, read::TraceStep};
use serde_json::json;

const TEXT: &str = "the same blocks";
const A_SEEN: i64 = 1_000;
const B_SEEN: i64 = 2_000;
const USAGE: u64 = 17;

fn bytes_of(input: &str) -> [u8; 100] {
    [input.as_bytes()[0]; 100]
}

fn shown_message(stop: Option<&str>) -> Message {
    text_message("m", "s", Role::Assistant, TEXT, stop)
}

/// `m` stated under `session` with no blocks and only its usage.
fn usage_supplier(session: &str, offset: u64) -> MessageRow {
    let mut message = text_message("m", session, Role::Assistant, "", None);
    message.set_time(None);
    message.blocks.clear();
    message.usage.output = Some(USAGE);
    let mut claim = row(offset, message);
    claim.end = offset + 5;
    claim
}

fn ranged(offset: u64, message: Message) -> MessageRow {
    let mut claim = row(offset, message);
    claim.end = offset + 5;
    claim
}

fn seen_at(mut read: Batch, at: i64) -> Batch {
    read.observation.as_mut().unwrap().seen_at_ms = at;
    read
}

/// A: the open statement of `m` at 10..15, beside `q`, the message `m`
/// may follow.
fn input_a() -> Batch {
    let mut q = text_message("q", "s", Role::User, "a question", None);
    q.at = Timestamp::from_unix_ms(500);
    seen_at(
        batch(
            "a",
            Route::Live,
            0,
            vec![ranged(4, q), ranged(10, shown_message(None))],
            &["s"],
        ),
        A_SEEN,
    )
}

/// B: the finished statement of `m` at `offset`.
fn input_b(offset: u64) -> Batch {
    seen_at(
        batch(
            "b",
            Route::Live,
            0,
            vec![ranged(offset, shown_message(Some("end_turn")))],
            &["s"],
        ),
        B_SEEN,
    )
}

const EXPORT_BYTES: [u8; 100] = [b'x'; 100];

fn export_id() -> String {
    polylogue_model::BlobHash::of(&EXPORT_BYTES).to_string()
}

/// B's export: `m` without blocks under `usage_from`, with its usage.
fn export_of_b(usage_from: &str) -> Batch {
    seen_at(
        batch(
            &export_id(),
            Route::Export,
            0,
            vec![usage_supplier(usage_from, 70)],
            &[usage_from],
        ),
        B_SEEN,
    )
}

/// C: a statement of `m` that names `q` as its parent.
fn input_c() -> Batch {
    let mut stated = shown_message(None);
    stated.parent = Some(MessageId::parse("claude-code:q").unwrap());
    seen_at(
        batch("c", Route::Live, 0, vec![ranged(20, stated)], &["s"]),
        3_000,
    )
}

fn withdrawn(mut read: Batch) -> Batch {
    read.parse = vec![ParsePart::failed(
        0..100,
        polylogue_model::ChainFailure::malformed("an invalid record"),
    )];
    read
}

fn flushed(w: &TestArchive) {
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

fn store(w: &TestArchive, read: Batch) {
    let body = if read.input.id == export_id() {
        EXPORT_BYTES
    } else {
        bytes_of(&read.input.id)
    };
    w.store_reading(read, Some(&body)).unwrap();
    flushed(w);
}

/// Replaces the parse of the input's current chain with `read`'s.
fn replace(w: &TestArchive, mut read: Batch) {
    let head = w.head(&read.input.id).unwrap();
    let mut parse = Replacement::new().unwrap();
    for step in read.parse.drain(..) {
        parse.push(step).unwrap();
    }
    w.writer
        .replace_chain(read.input, head.chain, head.length, parse)
        .unwrap();
    flushed(w);
}

fn base() -> TestArchive {
    let w = test_archive();
    store(&w, input_a());
    store(&w, input_b(40));
    store(&w, export_of_b("t"));
    w
}

fn m() -> MessageId {
    MessageId::parse("claude-code:m").unwrap()
}

/// One statement of `m` in its trace.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Statement {
    input: String,
    chain: i64,
    range: (u64, u64),
    shown: bool,
    stated_session: String,
    credited: Vec<FieldGroup>,
}

fn trace(reader: &crate::Reader<'_>) -> Vec<Statement> {
    let card = reader
        .record_chain(&Reference::Message(m()))
        .unwrap()
        .unwrap();
    card.chain
        .into_iter()
        .filter_map(|step| match step {
            TraceStep::InputRecord {
                input,
                chain,
                start,
                end,
                shown,
                stated_session,
                field_groups,
                ..
            } => Some(Statement {
                input,
                chain,
                range: (start, end),
                shown,
                stated_session: stated_session.unwrap().to_string(),
                credited: field_groups,
            }),
            _ => None,
        })
        .collect()
}

fn first_seen(reader: &crate::Reader<'_>) -> Option<i64> {
    let rows = reader
        .query(
            &format!(
                "SELECT {} AS seen FROM message m WHERE m.id='claude-code:m'",
                crate::query::fields::first_seen_of("m")
            ),
            &[],
        )
        .unwrap();
    rows[0]["seen"].as_i64()
}

fn shown(reader: &crate::Reader<'_>) -> Vec<(String, Option<u64>)> {
    reader
        .messages(&sid("s"), false)
        .unwrap()
        .into_iter()
        .filter(|message| message.id == m())
        .map(|message| (message.text(), message.usage.output))
        .collect()
}

fn statement(input: &str, chain: i64, range: (u64, u64), shown: bool, session: &str) -> Statement {
    Statement {
        input: input.into(),
        chain,
        range,
        shown,
        stated_session: format!("claude-code:{session}"),
        credited: Vec::new(),
    }
}

/// What the base archive shows: B's statement, its usage credited to the
/// statement under `t`, and the time A's covering revision was read.
#[test]
fn the_base_credits_each_field_to_the_statement_that_supplied_it() {
    let w = base();
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(shown(&reader), [(TEXT.to_owned(), Some(USAGE))]);
    assert_eq!(first_seen(&reader), Some(A_SEEN));
    let found = trace(&reader);
    let digits = crate::input_rows::EntryNumber::digits(reader.conn().unwrap()).unwrap();
    let number = |seen_at_ms: i64| seen_at_ms * 1000 + digits;
    let expected = [
        statement("b", number(B_SEEN), (40, 45), true, "s"),
        statement("a", number(A_SEEN), (10, 15), false, "s"),
        Statement {
            credited: vec![FieldGroup::Usage],
            ..statement(&export_id(), number(B_SEEN), (70, 75), false, "t")
        },
    ];
    assert_eq!(found[0], expected[0]);
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for statement in &expected {
        assert!(found.contains(statement), "{statement:?} in {found:?}");
    }
}

/// Withdrawing A's interpretation removes its statement and the earlier
/// first-seen time with it; B's blocks stay and A's bytes survive.
#[test]
fn withdrawing_an_interpretation_advances_first_seen_and_keeps_the_bytes() {
    let w = base();
    replace(&w, withdrawn(input_a()));
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(shown(&reader), [(TEXT.to_owned(), Some(USAGE))]);
    assert_eq!(first_seen(&reader), Some(B_SEEN));
    assert!(
        trace(&reader)
            .iter()
            .all(|statement| statement.input != "a"),
        "{:?}",
        trace(&reader)
    );
    assert_eq!(retained_bytes(&w, "a"), bytes_of("a"));
}

/// The same usage from another conversation is another credit, though the
/// tokens, text and order are the same.
#[test]
fn moving_usage_to_another_conversation_changes_its_credit_alone() {
    let w = base();
    let pool = ReadPool::open(&w.archive).unwrap();
    let pinned = pool.reader().unwrap();
    let before = trace(&pinned);
    replace(&w, export_of_b("u"));
    let reader = pool.reader().unwrap();
    assert_eq!(shown(&reader), shown(&pinned));
    let after = trace(&reader);
    let credited = |trace: &[Statement]| -> Vec<String> {
        trace
            .iter()
            .filter(|statement| statement.credited.contains(&FieldGroup::Usage))
            .map(|statement| statement.stated_session.clone())
            .collect()
    };
    assert_eq!(credited(&before), ["claude-code:t"]);
    assert_eq!(credited(&after), ["claude-code:u"]);
    assert_eq!(trace(&pinned), before);
}

/// B rewritten under the same key with `m` at another range: a reader
/// pinned before sees only the earlier revision and range, and the earlier
/// coordinates still read the bytes they named.
#[test]
fn a_rewrite_at_the_same_key_leaves_earlier_coordinates_readable() {
    let w = base();
    let pool = ReadPool::open(&w.archive).unwrap();
    let pinned = pool.reader().unwrap();
    let cited = trace(&pinned)
        .into_iter()
        .find(|statement| statement.shown)
        .unwrap();
    assert_eq!((cited.input.as_str(), cited.range), ("b", (40, 45)));
    let mut rewritten = input_b(60);
    rewritten.change = Change::Rewritten;
    let body = [b'B'; 100];
    w.store_reading(rewritten, Some(&body)).unwrap();
    // The pinned reader is read between the rewrite's commit and its flush,
    // and again after it.
    assert_eq!(trace(&pinned)[0], cited);
    flushed(&w);
    assert_eq!(trace(&pinned)[0], cited);
    let reader = pool.reader().unwrap();
    let now = trace(&reader)
        .into_iter()
        .find(|statement| statement.shown)
        .unwrap();
    assert_eq!(now.input, "b");
    assert_ne!((now.chain, now.range), (cited.chain, cited.range));
    assert_eq!(now.range, (60, 65));
    let blobs = w.archive.blobs().unwrap();
    assert_eq!(
        reader
            .stored_range("b", cited.chain, cited.range.0, cited.range.1, &blobs)
            .unwrap(),
        bytes_of("b")[40..45]
    );
    assert_eq!(
        reader
            .stored_range("b", now.chain, now.range.0, now.range.1, &blobs)
            .unwrap(),
        body[60..65]
    );
}

/// What a reader sees of session `s`: each message with its parent, the
/// active path, the transcript, inherited cost and events in order.
fn observed(w: &TestArchive) -> Json {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let messages: Vec<Json> = reader
        .messages(&sid("s"), true)
        .unwrap()
        .into_iter()
        .map(|message| {
            json!({
                "id": message.id.to_string(),
                "parent": message.parent.as_ref().map(ToString::to_string),
                "text": message.text(),
                "usage": message.usage.output,
            })
        })
        .collect();
    let path = reader
        .query(
            "SELECT id, parent_id, on_active_path, output_tokens FROM message ORDER BY session_order",
            &[],
        )
        .unwrap();
    let events = reader
        .query(
            "SELECT kind, position, after_message_id FROM event ORDER BY position",
            &[],
        )
        .unwrap();
    json!({"messages": messages, "path": path, "events": events})
}

/// A third input names `q` as `m`'s parent and is withdrawn before a
/// restart: the index then holds what a fresh build of the inputs it has
/// accepted holds.
#[test]
fn a_parent_edge_supplied_then_withdrawn_before_restart_leaves_a_fresh_builds_ancestry() {
    let mut w = base();
    store(&w, input_c());
    let supplied = observed(&w);
    replace(&w, withdrawn(input_c()));
    w.restart();
    let fresh = test_archive();
    store(&fresh, input_a());
    store(&fresh, input_b(40));
    store(&fresh, export_of_b("t"));
    store(&fresh, withdrawn(input_c()));
    let found = crate::fixture::arrivals::differences(&fresh, &w);
    assert!(found.is_empty(), "{found}");
    assert_eq!(observed(&w), observed(&fresh));
    assert_ne!(
        supplied,
        observed(&fresh),
        "the edge was shown while stated"
    );
}
