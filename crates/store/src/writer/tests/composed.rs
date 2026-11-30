//! Composition on the parse workers gives what the writer composes for the
//! same part: the shown message, its main parse and field routes, its words
//! and version, and where each of its blocks' pieces lies.
use super::*;
use crate::writer::composed::{ComposedMessage, Piece, Source};
use polylogue_model::Block;
use polylogue_model::bundle::ShownBlocks;

/// One message as shown: what the writer stores for it, or what a
/// composition says it will store.
#[derive(Debug, PartialEq)]
struct Shown {
    message: Message,
    /// The main parse's input and chain.
    main: (String, i64),
    version: Vec<u8>,
    words: i64,
    /// Each other field group's input and chain.
    routes: Vec<(String, String, i64)>,
    /// Each block's piece: group, start, length, data length.
    pieces: Vec<(i64, i64, i64, Option<i64>)>,
}

fn assistant(id: &str, session: &str, text: &str) -> Message {
    text_message(id, session, Role::Assistant, text, None)
}

/// A message of four blocks, and the part of it holding `ordinals`.
fn split(session: &str, ordinals: &[u64]) -> (Message, ShownBlocks) {
    let mut whole = assistant("split", session, "");
    whole.blocks = (0..4)
        .map(|n| Block::Text {
            text: format!("split block {n}"),
        })
        .collect();
    let mut part = whole.clone();
    part.blocks = ordinals
        .iter()
        .map(|&n| whole.blocks[n as usize].clone())
        .collect();
    let selection = ShownBlocks {
        source_version: whole.content_hash().unwrap(),
        block_count: 4,
        block_ordinals: ordinals.to_vec(),
    };
    (part, selection)
}

/// An input's batch of `messages`, the last of them stated in part.
fn input(name: &str, route: Route, messages: Vec<Message>, selection: ShownBlocks) -> Batch {
    let last = messages.len() - 1;
    let rows = messages
        .into_iter()
        .enumerate()
        .map(|(n, message)| row(n as u64 * 10, message))
        .collect();
    let mut batch = batch(name, route, 0, rows, &["a", "b", "c", "d"]);
    batch.parse[0]
        .output
        .block_selections
        .insert(last, selection);
    batch.parse[0].prepare();
    batch
}

/// Stores the batch's bytes alone and points its parse at their chain.
fn store_bytes(w: &TestArchive, batch: &mut Batch) -> i64 {
    let bytes: Vec<u8> = batch.input.id.bytes().cycle().take(100).collect();
    let prepared = w.archive.prepare_bytes(bytes.as_slice()).unwrap();
    if batch.input.route.is_imported() {
        batch.input.id = prepared.hash().to_string();
    }
    let mut captured = batch.clone();
    captured.parse.clear();
    let stored = w.writer.store_bytes(prepared, captured).unwrap();
    batch.input.id = stored.input;
    batch.change = Change::Reparse {
        chain: stored.chain,
    };
    batch.observation = None;
    stored.chain
}

fn write(w: &TestArchive, batch: Batch) {
    w.writer.send(batch).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// What the writer stored for message `id`.
fn stored(w: &TestArchive, conn: &rusqlite::Connection, id: &str, session: &str) -> Shown {
    let pool = ReadPool::open(&w.archive).unwrap();
    let message = pool
        .reader()
        .unwrap()
        .messages(&sid(session), false)
        .unwrap()
        .into_iter()
        .find(|m| m.id.to_string() == id)
        .expect("the message is shown");
    let (pk, input, chain, version, words): (i64, String, i64, Vec<u8>, i64) = conn
        .query_row(
            "SELECT m.pk,i.id,m.source_chain,m.version_hash,m.words FROM message m
             JOIN input_key i ON i.pk=m.input_pk WHERE m.id=?1",
            [id],
            |r| <(i64, String, i64, Vec<u8>, i64)>::try_from(r),
        )
        .unwrap();
    let routes = conn
        .prepare(
            "SELECT r.field_group,i.id,r.chain FROM message_route r JOIN input_key i ON i.pk=r.input_pk
             WHERE r.message_pk=?1 ORDER BY r.field_group",
        )
        .unwrap()
        .query_map([pk], |r| <(String, String, i64)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let pieces = conn
        .prepare(
            "SELECT content_group,content_start,content_length,data_length FROM block
             WHERE message_pk=?1 ORDER BY position",
        )
        .unwrap()
        .query_map([pk], |r| <(i64, i64, i64, Option<i64>)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    Shown {
        message,
        main: (input, chain),
        version,
        words,
        routes,
        pieces,
    }
}

/// What the composition says the writer will store; the part's own pieces
/// are placed where its parse's content was stored.
fn composed(conn: &rusqlite::Connection, composed: &ComposedMessage, own: (&str, i64)) -> Shown {
    let source = |n: usize| match &composed.sources[n] {
        Source::Part { hash, .. } => ((own.0.to_owned(), own.1), hash.to_vec()),
        Source::Index(r) => ((r.input.clone(), r.chain), r.hash.clone()),
    };
    let (main, version) = source(composed.main);
    let mut routes: Vec<(String, String, i64)> = composed
        .groups
        .iter()
        .map(|(group, n)| {
            let ((input, chain), _) = source(*n);
            (group.as_str().to_owned(), input, chain)
        })
        .collect();
    routes.sort();
    let (group, start): (i64, i64) = conn
        .query_row(
            "SELECT r.content_group,r.content_start FROM message_parse r JOIN input_key i ON i.pk=r.input_pk
             WHERE i.id=?1 AND r.chain=?2 AND r.message_id=?3",
            rusqlite::params![own.0, own.1, composed.value.message.id.to_string()],
            |r| <(i64, i64)>::try_from(r),
        )
        .unwrap();
    let pieces = composed
        .value
        .pieces
        .iter()
        .map(|piece| match piece {
            Piece::Part(piece) => (
                group,
                start + piece.start as i64,
                piece.length as i64,
                piece.data_length.map(|n| n as i64),
            ),
            Piece::Stored(piece) => (piece.group, piece.start, piece.length, piece.data_length),
        })
        .collect();
    Shown {
        message: composed.value.message.clone(),
        main,
        version,
        words: composed.value.words,
        routes,
        pieces,
    }
}

#[test]
fn a_part_composed_on_its_worker_equals_what_the_writer_composes() {
    let w = test_archive();
    // The export: a message the capture also carries, the parent of a
    // message only the capture has, and half of a split message.
    let mut exported = assistant("both", "a", "exported text");
    exported.model = Some("model-x".into());
    exported.usage.output = Some(7);
    let (export_split, export_selection) = split("c", &[0, 1]);
    let mut export = input(
        "export",
        Route::Export,
        vec![
            exported,
            text_message("parent", "b", Role::User, "the question", None),
            export_split,
        ],
        export_selection,
    );
    store_bytes(&w, &mut export);
    write(&w, export);

    let mut captured = assistant("both", "a", "captured text");
    captured.stop_reason = Some("end_turn".into());
    let mut child = assistant("child", "b", "the answer");
    child.parent = Some(MessageId::parse("claude-code:parent").unwrap());
    let (capture_split, capture_selection) = split("c", &[2, 3]);
    let mut capture = input(
        "capture",
        Route::Live,
        vec![
            captured,
            child,
            assistant("alone", "d", "only here"),
            capture_split,
        ],
        capture_selection,
    );
    let chain = store_bytes(&w, &mut capture);
    crate::writer::compose_part(&w.archive, &capture.input, Some(chain), &mut capture.parse)
        .unwrap();
    let part = capture.parse[0]
        .composed
        .clone()
        .expect("the part is composed");
    let own = capture.input.id.clone();
    write(&w, capture);

    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let sessions = ["a", "b", "d", "c"];
    assert_eq!(part.messages.len(), sessions.len());
    for (composition, session) in part.messages.iter().zip(sessions) {
        assert_eq!(composition.shown, composition.value.message.id.to_string());
        let expected = stored(&w, &conn, &composition.shown, session);
        assert_eq!(
            composed(&conn, composition, (&own, chain)),
            expected,
            "{}",
            composition.shown
        );
    }
    // Two inputs carry the shared message and the split one; the parent
    // and the lone message have one each.
    let sources: Vec<usize> = part.messages.iter().map(|m| m.sources.len()).collect();
    assert_eq!(sources, [2, 1, 1, 2]);
    // The split message shows every block, from both inputs' content.
    let split = &part.messages[3];
    assert_eq!(split.value.message.blocks.len(), 4);
    assert!(
        split
            .value
            .pieces
            .iter()
            .any(|p| matches!(p, Piece::Part(_)))
    );
    assert!(
        split
            .value
            .pieces
            .iter()
            .any(|p| matches!(p, Piece::Stored(_)))
    );
}
