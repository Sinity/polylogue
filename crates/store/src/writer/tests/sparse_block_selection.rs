use super::*;
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::read::EntryKind::{Attachment, Call, Header, Other, Result as Output, Text};
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
mod order;

fn original() -> Message {
    let mut message = text_message("sparse", "s", Role::Assistant, "source", Some("end_turn"));
    message.blocks = [
        serde_json::json!({"type":"text","text":"first source text"}),
        serde_json::json!({"type":"tool_call","call_id":"call","tool":"shell","input":{"opaque":[null,false,42]},"command":"true"}),
        serde_json::json!({"type":"tool_result","call_id":"call","outcome":{"kind":"ok"},"output":"source output","data":{"opaque":[{},null]}}),
        serde_json::json!({"type":"other","type_name":"synthetic","data":{"exact":null}}),
    ].into_iter().map(|value| serde_json::from_value(value).unwrap()).collect();
    message
}

fn selected(message: &Message, ordinals: &[u64]) -> (Message, ShownBlocks) {
    let mut part = message.clone();
    part.blocks = ordinals
        .iter()
        .map(|&ordinal| message.blocks[ordinal as usize].clone())
        .collect();
    (
        part,
        ShownBlocks {
            source_version: message.content_hash().unwrap(),
            block_count: message.blocks.len() as u64,
            block_ordinals: ordinals.to_vec(),
        },
    )
}

fn projected_batch(input: &str, message: Message, block_selection: ShownBlocks) -> Batch {
    let mut batch = batch(input, Route::Live, 0, vec![row(0, message)], &["s"]);
    batch.parse[0].output.messages[0].attributes.block_selection = Some(block_selection);
    batch
}

fn write(w: &TestArchive, mut batch: Batch) {
    if matches!(batch.change, Change::First) {
        let bytes = vec![b' '; batch.length as usize];
        if batch.input.route.is_imported() {
            batch.input.id = polylogue_model::BlobHash::of(&bytes).to_string();
        }
        batch = w.commit_source(batch, &bytes).unwrap();
    }
    batch.observation = None;
    w.writer.send(batch).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    // Statements that each hold some of a message's blocks are kept apart
    // from its block rows; each text is held by exactly those that list it.
    assert_eq!(
        crate::fixture::arrivals::text_storage(w),
        serde_json::json!([{"texts": 0, "wrong_owner_counts": 0}])
    );
}

fn current(w: &TestArchive, id: &MessageId) -> (Message, ShownBlocks) {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .message_with_block_selection(id)
        .unwrap()
        .unwrap()
}

#[test]
fn sparse_original_positions_survive_reopen_and_streaming_reads() {
    let w = test_archive();
    let message = original();
    let part = selected(&message, &[1, 3]);
    let expected = part.clone();
    write(&w, projected_batch("partial", part.0, part.1));
    assert_eq!(current(&w, &message.id), expected);
    super::items::assert_entry_kinds(
        &w,
        "s",
        &[(None, Header), (Some(1), Call), (Some(3), Other)],
    );
    let (writer, archive, _lock, _dir) = w.into_parts();
    drop(writer);
    let root = archive.root.clone();
    drop(archive);
    drop(_lock);
    let (archive, _lock) = Archive::open_or_create(&root).unwrap();
    let pool = ReadPool::open(&archive).unwrap();
    let mut reader = pool.reader().unwrap();
    let opts = crate::fixture::options::query_options(
        "2026-10-29T12:00:00Z",
        "Etc/UTC",
        0,
        &["claude-code"],
    );
    for (query, field) in [
        ("blocks | fields id", "id"),
        ("tool_calls | fields block", "block"),
    ] {
        let listing = crate::query::compile(query, &opts).unwrap();
        let rows = reader.query_rows(&listing).unwrap();
        assert!(!rows.is_empty(), "{query}");
        for row in rows {
            let target = crate::selection::row_reference(&listing, &row).unwrap();
            assert_eq!(
                row[listing.column_slot(field)],
                target.to_string(),
                "{query}"
            );
        }
    }
    assert_eq!(
        reader.message_with_block_selection(&message.id).unwrap(),
        Some(expected.clone())
    );
    assert!(
        reader
            .message_commit(&message.id)
            .unwrap()
            .is_some_and(|commit| commit > 0)
    );
    let pk = reader.item_state(&sid("s")).unwrap().unwrap().session_pk;
    let at = crate::read::TranscriptPosition {
        session_pk: pk,
        seq: 2,
    };
    reader
        .conn_mut()
        .unwrap()
        .authorizer(Some(|context: AuthContext<'_>| match context.action {
            AuthAction::Read {
                table_name: "message_alias",
                ..
            } => Authorization::Deny,
            _ => Authorization::Allow,
        }))
        .unwrap();
    let before = crate::ordered_blocks::BLOCKS_DECODED.get();
    let (one, parse) = reader
        .sourced_message(&message.id, Some(at), Some(3))
        .unwrap()
        .unwrap();
    assert_eq!(crate::ordered_blocks::BLOCKS_DECODED.get() - before, 1);
    assert_eq!((one, parse.blocks), selected(&message, &[3]));
    assert_eq!((parse.owner, parse.ordinal), (sid("s"), 0));
    reader
        .conn_mut()
        .unwrap()
        .authorizer(None::<fn(AuthContext<'_>) -> Authorization>)
        .unwrap();
    let (missing, parse) = reader
        .sourced_message(&message.id, None, Some(2))
        .unwrap()
        .unwrap();
    assert!(missing.blocks.is_empty());
    assert_eq!(parse.blocks.block_count, 4);
    assert_eq!(crate::ordered_blocks::BLOCKS_DECODED.get() - before, 1);
    let mut streamed = Vec::new();
    reader
        .select_messages(&sid("s"), false)
        .unwrap()
        .visit_with_sources(
            0,
            |message,
             crate::read::MessageParse {
                 owner: _,
                 blocks: block_selection,
                 committed: _,
                 ordinal: _,
                 inherited,
                 on_active_path: _,
             }| {
                assert!(!inherited);
                streamed.push((message, block_selection));
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(streamed, vec![expected]);
    assert_eq!(
        reader
            .query(
                "SELECT position,source_position FROM block ORDER BY position",
                &[]
            )
            .unwrap(),
        [
            serde_json::json!({"position":0,"source_position":"1"}),
            serde_json::json!({"position":1,"source_position":"3"}),
        ]
    );
}

#[test]
fn compatible_partials_union_without_downgrading_full_or_pinned_readings() {
    let w = test_archive();
    let message = original();
    let first = selected(&message, &[2]);
    write(
        &w,
        projected_batch("first", first.0.clone(), first.1.clone()),
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let pinned = pool.reader().unwrap();
    assert_eq!(
        pinned.message_with_block_selection(&message.id).unwrap(),
        Some(first.clone())
    );
    super::items::assert_entry_kinds(&w, "s", &[(None, Header), (Some(2), Output)]);
    let all = [
        (None, Header),
        (Some(0), Text),
        (Some(1), Call),
        (Some(2), Output),
        (Some(3), Other),
    ];
    let second = selected(&message, &[0, 1, 3]);
    write(
        &w,
        projected_batch("second", second.0.clone(), second.1.clone()),
    );
    assert_eq!(
        pinned.message_with_block_selection(&message.id).unwrap(),
        Some(first)
    );
    let before = crate::ordered_blocks::BLOCKS_DECODED.get();
    let credit = pinned.source_attribution(&message.id).unwrap().unwrap();
    assert_eq!(credit.author, polylogue_model::WrittenBy::Tool);
    assert_eq!(credit.session, message.session);
    assert_eq!(credit.time.at, message.at);
    assert_eq!(crate::ordered_blocks::BLOCKS_DECODED.get(), before);
    drop(pinned);
    let full = selected(&message, &[0, 1, 2, 3]);
    assert_eq!(current(&w, &message.id), full);
    super::items::assert_entry_kinds(&w, "s", &all);
    let mut replay = projected_batch("second", second.0, second.1);
    replay.change = Change::Reparse {
        chain: w.head(&replay.input.id).unwrap().chain,
    };
    write(&w, replay);
    assert_eq!(current(&w, &message.id), full);
    super::items::assert_entry_kinds(&w, "s", &all);
    let reader = pool.reader().unwrap();
    let before = crate::ordered_blocks::BLOCKS_DECODED.get();
    let (credit, removed) = reader
        .transcript_excerpt(&message.id, Some(2))
        .unwrap()
        .unwrap();
    assert_eq!(credit.author, polylogue_model::WrittenBy::Model);
    assert!(
        removed.is_none(),
        "a cleared result cannot quote retained text"
    );
    assert_eq!(crate::ordered_blocks::BLOCKS_DECODED.get(), before);
    let (_, text) = reader
        .transcript_excerpt(&message.id, None)
        .unwrap()
        .unwrap();
    assert_eq!(text.as_deref(), Some("first source text"));
    assert_eq!(crate::ordered_blocks::BLOCKS_DECODED.get() - before, 1);
    assert_eq!(
        reader
            .query(
                "SELECT position,source_position FROM block ORDER BY position",
                &[]
            )
            .unwrap(),
        [0, 1, 2, 3]
            .map(|position| { serde_json::json!({"position":position,"source_position":null}) })
    );
    assert_eq!(
        reader
            .query("SELECT count(DISTINCT hash) AS n FROM message_parse", &[])
            .unwrap()[0]["n"],
        1
    );
    assert_eq!(
        reader
            .query(
                "SELECT count(*) AS n FROM message_parse p CROSS JOIN json_each(p.text_keys)",
                &[]
            )
            .unwrap()[0]["n"],
        2
    );
}

/// Statements that each hold some blocks of one version give the same
/// rows whichever arrives first.
#[test]
fn partial_statements_of_one_version_give_the_same_rows_in_either_order() {
    let message = original();
    let first: (&str, &[u64]) = ("first", &[2]);
    let second: (&str, &[u64]) = ("second", &[0, 1, 3]);
    let stored = |order: [(&str, &[u64]); 2]| {
        let w = test_archive();
        for (input, ordinals) in order {
            let part = selected(&message, ordinals);
            write(&w, projected_batch(input, part.0, part.1));
        }
        crate::fixture::arrivals::settled(&w);
        w
    };
    assert_eq!(
        crate::fixture::arrivals::differences(&stored([first, second]), &stored([second, first])),
        ""
    );
}

#[test]
fn sparse_observation_cannot_replace_a_complete_value() {
    let w = test_archive();
    let message = original();
    write(
        &w,
        batch(
            "native",
            Route::Live,
            0,
            vec![row(0, message.clone())],
            &["s"],
        ),
    );
    let part = selected(&message, &[1]);
    write(&w, projected_batch("import", part.0, part.1));
    assert_eq!(current(&w, &message.id), selected(&message, &[0, 1, 2, 3]));
}

#[test]
fn sparse_parts_at_later_records_of_one_input_still_union() {
    let w = test_archive();
    let message = original();
    let first = selected(&message, &[0]);
    let second = selected(&message, &[1, 2, 3]);
    let mut input = batch(
        "same-input",
        Route::Live,
        0,
        vec![row(0, first.0), row(50, second.0)],
        &["s"],
    );
    input.parse[0].output.messages[0].attributes.block_selection = Some(first.1);
    input.parse[0].output.messages[1].attributes.block_selection = Some(second.1);
    write(&w, input);
    assert_eq!(current(&w, &message.id), selected(&message, &[0, 1, 2, 3]));
}

#[test]
fn sparse_union_keeps_the_later_required_bytes() {
    let w = test_archive();
    let message = original();
    for (input, ordinals) in [("a-first", &[0][..]), ("z-second", &[1, 2, 3][..])] {
        let part = selected(&message, ordinals);
        write(&w, projected_batch(input, part.0, part.1));
    }
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let first = crate::source::committed_through(reader.conn().unwrap(), "a-first", 1, 100)
        .unwrap()
        .unwrap();
    let second = crate::source::committed_through(reader.conn().unwrap(), "z-second", 1, 100)
        .unwrap()
        .unwrap();
    assert!(second > first);
    let shown: String = reader
        .conn()
        .unwrap()
        .query_row(
            "SELECT i.id FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(shown, "a-first");
    assert_eq!(reader.message_commit(&message.id).unwrap(), Some(second));
    assert_eq!(current(&w, &message.id), selected(&message, &[0, 1, 2, 3]));
}

#[test]
fn sparse_distinct_source_versions_keep_the_existing_selection_rule() {
    let w = test_archive();
    let message = original();
    let first = selected(&message, &[0]);
    write(
        &w,
        projected_batch("preferred", first.0.clone(), first.1.clone()),
    );
    let mut different = message.clone();
    different.blocks[3] = Block::Text {
        text: "another source parse".into(),
    };
    let second = selected(&different, &[3]);
    let mut batch = projected_batch("other", second.0, second.1);
    batch.input.route = polylogue_model::Route::Export;
    write(&w, batch);
    assert_eq!(current(&w, &message.id), first);
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query("SELECT count(DISTINCT hash) AS n FROM message_parse", &[])
            .unwrap()[0]["n"],
        2
    );
}

#[test]
fn sparse_unsigned_ordinals_are_not_renumbered_by_attachment_or_tool_reads() {
    let w = test_archive();
    let mut message = original();
    message.blocks = vec![
        serde_json::from_value(serde_json::json!({"type":"image","direction":"input","url":"https://example.invalid/image.png"})).unwrap(),
        message.blocks[1].clone(),
    ];
    let ordinals = vec![1_u64 << 63, u64::MAX - 1];
    let block_selection = ShownBlocks {
        source_version: BlobHash::of(b"synthetic unknown complete source"),
        block_count: u64::MAX,
        block_ordinals: ordinals.clone(),
    };
    write(
        &w,
        projected_batch("large-positions", message.clone(), block_selection.clone()),
    );
    assert_eq!(current(&w, &message.id), (message.clone(), block_selection));
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let asset = reader
        .attachment(&message.id, ordinals[0] as usize, 0)
        .unwrap();
    assert_eq!(asset.block as u64, ordinals[0]);
    let opts = crate::fixture::options::query_options(
        "2026-10-29T12:00:00Z",
        "Etc/UTC",
        0,
        &["claude-code"],
    );
    let calls = crate::query::compile("tool_calls | fields block", &opts).unwrap();
    let rows = reader.query_rows(&calls).unwrap();
    assert_eq!(rows.len(), 1);
    let target = crate::selection::row_reference(&calls, &rows[0]).unwrap();
    assert_eq!(
        target.to_string(),
        format!("block:{}#{}", message.id, ordinals[1])
    );
    assert_eq!(rows[0][calls.column_slot("block")], target.to_string());
    let listing = crate::query::compile("attachments", &opts).unwrap();
    let rows = reader.query_rows(&listing).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0][listing.column_slot("block")],
        ordinals[0].to_string()
    );
    assert!(matches!(
        reader.attachment(&message.id, 0, 0),
        Err(StoreError::NotFound(_))
    ));
    assert_eq!(
        reader.tool_outcomes(&message.id).unwrap()[0].0 as u64,
        ordinals[1]
    );
    super::items::assert_entry_kinds(
        &w,
        "s",
        &[
            (None, Header),
            (Some(ordinals[0]), Attachment),
            (Some(ordinals[1]), Call),
        ],
    );
}

#[test]
fn complete_repeated_readings_do_not_reload_historical_message_bodies() {
    let w = test_archive();
    let message = original();
    write(
        &w,
        batch(
            "native",
            Route::Live,
            0,
            vec![row(0, message.clone())],
            &["s"],
        ),
    );
    let mut replay = batch(
        "native",
        Route::Live,
        0,
        vec![row(0, message.clone())],
        &["s"],
    );
    replay.change = Change::Reparse {
        chain: w.head("native").unwrap().chain,
    };
    let work = || {
        (
            facts().messages,
            counted::HEADERS_DECODED.get(),
            counted::VALUES_READ.get(),
        )
    };
    let before = work();
    w.store_reading(replay, None).unwrap();
    assert_eq!(work(), before);
    assert_eq!(current(&w, &message.id).0, message);
}

#[test]
fn replay_of_the_same_frame_still_replaces_text_and_placement() {
    let w = test_archive();
    let message = original();
    let reading = |text, offset| {
        let sibling = text_message("sibling", "s", Role::User, text, None);
        batch(
            "native",
            Route::Live,
            0,
            vec![row(10, sibling), row(offset, message.clone())],
            &["s"],
        )
    };
    write(&w, reading("before", 20));
    // Neither the dictionary text nor the source offset is in the frame.
    let mut replay = reading("after", 5);
    replay.change = Change::Reparse {
        chain: w.head("native").unwrap().chain,
    };
    write(&w, replay);
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.messages(&sid("s"), false).unwrap(),
        [
            message,
            text_message("sibling", "s", Role::User, "after", None)
        ]
    );
    assert_eq!(
        reader
            .query(
                "SELECT source_start FROM message_parse ORDER BY position",
                &[]
            )
            .unwrap(),
        [
            serde_json::json!({"source_start":5}),
            serde_json::json!({"source_start":10})
        ]
    );
}

#[test]
fn sparse_statement_text_uses_local_positions_and_rejects_broken_references() {
    let w = test_archive();
    let (part, selection) = selected(&original(), &[1, 2]);
    write(
        &w,
        projected_batch("partial", part.clone(), selection.clone()),
    );
    let mut index = Connection::open(w.archive.index_db()).unwrap();
    crate::content::register_group_body(&index).unwrap();
    let (pk, text_id): (i64, i64) = index
        .query_row(
            "SELECT m.statement_pk,b.text_id FROM message m
             JOIN block b ON b.message_pk=m.pk WHERE b.position=1",
            [],
            |r| <(_, _)>::try_from(r),
        )
        .unwrap();
    let mut reader = crate::content::Reader::with_group_cache();
    let stored = crate::read::read_statement(&index, &mut reader, pk).unwrap();
    assert_eq!(stored.message, part);
    assert_eq!(stored.selection, selection);
    assert_eq!(stored.text_ids, [None, Some(text_id)]);

    // Source ordinal 2 is outside this two-block body. A dangling key
    // must also fail, even after the reader has seen the valid group.
    for change in [
        "UPDATE message_parse SET text_keys=json_object('2',(SELECT text_id FROM block WHERE position=1))",
        "UPDATE message_parse SET text_keys=json_object('bad',(SELECT text_id FROM block WHERE position=1))",
        "UPDATE message_parse SET text_keys='{\"1\":-1}'",
        "UPDATE message_parse SET text_keys='{\"1\":null}'",
        "UPDATE text SET group_id=-1",
        "UPDATE text SET start=-1",
        "UPDATE text SET length=9223372036854775807",
    ] {
        let tx = index.transaction().unwrap();
        tx.execute_batch("PRAGMA defer_foreign_keys=ON").unwrap();
        tx.execute(change, []).unwrap();
        assert!(
            matches!(
                crate::read::read_statement(&tx, &mut reader, pk),
                Err(StoreError::StoredValue { .. })
            ),
            "{change}"
        );
    }
}

#[test]
fn sparse_replacement_resolves_its_own_text_even_when_the_piece_matches() {
    let w = test_archive();
    let message = original();
    let (part, selection) = selected(&message, &[0]);
    let mut earlier = part.clone();
    earlier.blocks[0] = Block::Text {
        text: "earlier interpretation".into(),
    };
    write(&w, projected_batch("partial", earlier, selection.clone()));

    // Only the dictionary text changes. The sparse version still names
    // the original whole message, so its hash cannot prove text equality.
    let mut replay = projected_batch("partial", part.clone(), selection.clone());
    replay.change = Change::Reparse {
        chain: w.head("partial").unwrap().chain,
    };
    write(&w, replay);
    assert_eq!(current(&w, &message.id), (part, selection));
    let (rest, selection) = selected(&message, &[1, 2, 3]);
    write(&w, projected_batch("rest", rest, selection));
    assert_eq!(current(&w, &message.id), selected(&message, &[0, 1, 2, 3]));
}

#[test]
fn a_new_record_pointer_replaces_an_equal_length_piece_of_the_same_version() {
    let w = test_archive();
    let mut bytes = br#"{"a":"opaque","b":"opaque"}"#.to_vec();
    bytes.resize(100, b' ');
    let mut message = original();
    message.blocks = vec![Block::Thinking {
        summary: None,
        text: None,
        signature: Some("opaque".into()),
        redacted: true,
    }];
    let reading = |pointer: &str| {
        let mut claim = row(0, message.clone());
        claim.end = bytes.len() as u64;
        claim
            .attributes
            .stored_fields
            .push(polylogue_model::StoredField {
                block: Some(0),
                field: "/signature".into(),
                start: 0,
                end: claim.end,
                pointer: pointer.into(),
            });
        batch("native", Route::Live, 0, vec![claim], &["s"])
    };
    w.store_reading(reading("/a"), Some(&bytes)).unwrap();
    let mut replay = reading("/b");
    replay.change = Change::Reparse {
        chain: w.head("native").unwrap().chain,
    };
    w.store_reading(replay, None).unwrap();
    assert_eq!(current(&w, &message.id).0, message);

    // Both pointers restore the same value. Inspect the exact selected
    // statement before restoration to distinguish their source evidence.
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let pk = conn
        .query_row("SELECT statement_pk FROM message", [], |r| r.get(0))
        .unwrap();
    let stored =
        crate::read::read_statement(conn, &mut crate::content::Reader::default(), pk).unwrap();
    let Block::Thinking {
        signature: Some(marker),
        ..
    } = &stored.message.blocks[0]
    else {
        panic!("the chosen statement lost the signature")
    };
    assert_eq!(crate::content::stored_at(marker), Some((0, 100, "/b")));
}

/// The refused unit had written its statements, so its batch rolls back
/// with it; the unit before it is read again, as catch-up reads a chain
/// whose rows did not commit.
#[test]
fn a_conflicting_partial_view_is_refused_with_its_batch() {
    let w = test_archive();
    let message = original();
    let part = |input, ordinals: &[u64], conflict| {
        let (mut view, selection) = selected(&message, ordinals);
        if conflict {
            view.blocks[0] = Block::Text {
                text: "different".into(),
            };
        }
        w.commit_source(projected_batch(input, view, selection), &SOURCE_RECORD)
            .unwrap()
    };
    let first = part("a", &[0], false);
    let first_again = part("a", &[0], false);
    let conflict = part("b", &[0], true);
    let last = part("c", &[1, 2, 3], false);
    w.writer.flush_rows().unwrap();
    commit_unit(&w.writer, first).unwrap();
    let refusal = commit_unit(&w.writer, conflict).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("partial message observations conflict"),
        "{refusal}"
    );
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .message_with_block_selection(&message.id)
            .unwrap(),
        None
    );
    drop(pool);
    commit_unit(&w.writer, first_again).unwrap();
    commit_unit(&w.writer, last).unwrap();
    w.writer.flush_rows().unwrap();
    assert_eq!(current(&w, &message.id), selected(&message, &[0, 1, 2, 3]));
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let sources = reader
        .query(
            "SELECT i.id FROM message_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id",
            &[],
        )
        .unwrap();
    assert_eq!(
        sources,
        [serde_json::json!({"id":"a"}), serde_json::json!({"id":"c"})]
    );
}

#[test]
fn a_completed_sparse_union_does_not_admit_a_later_conflicting_view() {
    let w = test_archive();
    let message = original();
    let (first, first_selection) = selected(&message, &[0]);
    write(
        &w,
        projected_batch("a", first.clone(), first_selection.clone()),
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let pinned = pool.reader().unwrap();
    let old_commit = pinned.message_commit(&message.id).unwrap();
    let (rest, rest_selection) = selected(&message, &[1, 2, 3]);
    let rest = w
        .commit_source(projected_batch("b", rest, rest_selection), &SOURCE_RECORD)
        .unwrap();
    let mut conflicting = first.clone();
    conflicting.blocks[0] = Block::Text {
        text: "contradicts the first block".into(),
    };
    let conflicting = w
        .commit_source(
            projected_batch("z", conflicting, first_selection.clone()),
            &SOURCE_RECORD,
        )
        .unwrap();
    w.writer.flush_rows().unwrap();
    commit_unit(&w.writer, rest).unwrap();
    w.writer.flush_rows().unwrap();
    let refusal = commit_unit(&w.writer, conflicting).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("partial message observations conflict")
    );
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());

    assert_eq!(
        pinned.message_with_block_selection(&message.id).unwrap(),
        Some((first, first_selection))
    );
    assert_eq!(pinned.message_commit(&message.id).unwrap(), old_commit);
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.message_with_block_selection(&message.id).unwrap(),
        Some(selected(&message, &[0, 1, 2, 3]))
    );
    let conn = reader.conn().unwrap();
    let completed = crate::source::committed_through(conn, "b", 1, 100).unwrap();
    assert!(completed > old_commit);
    assert_eq!(reader.message_commit(&message.id).unwrap(), completed);
    assert_eq!(
        reader
            .query(
                "SELECT i.id FROM message_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id",
                &[]
            )
            .unwrap(),
        [serde_json::json!({"id":"a"}), serde_json::json!({"id":"b"})]
    );
}

#[test]
fn a_complete_witness_conflicts_with_a_sparse_view_in_either_arrival_order() {
    let original = original();
    let (mut partial, selection) = selected(&original, &[0]);
    partial.blocks[0] = Block::Text {
        text: "different block".into(),
    };
    let complete = |id| batch(id, Route::Live, 0, vec![row(0, original.clone())], &["s"]);
    let sparse = |id| projected_batch(id, partial.clone(), selection.clone());
    for complete_first in [true, false] {
        let w = test_archive();
        let (first, conflicting) = if complete_first {
            (complete("a"), sparse("b"))
        } else {
            (sparse("a"), complete("b"))
        };
        write(&w, first);
        let before = current(&w, &original.id);
        let conflicting = w.commit_source(conflicting, &SOURCE_RECORD).unwrap();
        w.writer.flush_rows().unwrap();

        let refusal = commit_unit(&w.writer, conflicting).unwrap_err();
        assert!(
            refusal
                .to_string()
                .contains("partial message observations conflict")
        );
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        assert_eq!(current(&w, &original.id), before);
    }
}

#[test]
fn a_retired_complete_witness_does_not_certify_reused_bytes() {
    let w = test_archive();
    let message = original();
    let complete = |id, route, message| batch(id, route, 0, vec![row(0, message)], &["s"]);
    let mut other = message.clone();
    other.blocks[0] = Block::Text {
        text: "earlier version".into(),
    };
    write(&w, complete("a", Route::Capture, other));
    let commit = |part| w.commit_source(part, &SOURCE_RECORD).unwrap();
    let other_copy = commit(complete("b", Route::Live, message.clone()));
    let mut withdrawn = batch("b", Route::Live, 0, Vec::new(), &[]);
    withdrawn.change = other_copy.change.clone();
    withdrawn.observation = None;
    withdrawn.parse[0].parse_version = "synthetic=2".into();
    let (mut partial, selection) = selected(&message, &[0]);
    partial.blocks[0] = Block::Text {
        text: "conflicting block".into(),
    };
    let sparse = commit(projected_batch("c", partial.clone(), selection.clone()));
    let complete_again = commit(complete("d", Route::Live, message.clone()));
    w.writer.flush_rows().unwrap();

    for part in [other_copy, withdrawn, sparse] {
        commit_unit(&w.writer, part).unwrap();
    }
    w.writer.flush_rows().unwrap();
    let refusal = commit_unit(&w.writer, complete_again).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("partial message observations conflict")
    );
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(current(&w, &message.id), (partial, selection));
}

#[test]
fn a_losing_sparse_version_still_refuses_late_overlap_and_rolls_back_its_unit() {
    for restates in [false, true] {
        let w = test_archive();
        let losing = original();
        let mut preferred = losing.clone();
        preferred.blocks = vec![Block::Text {
            text: "preferred".into(),
        }];
        write(
            &w,
            batch(
                "main",
                Route::Live,
                0,
                vec![row(0, preferred.clone())],
                &["s"],
            ),
        );
        for (source, ordinals) in [("a", &[0, 2][..]), ("b", &[1, 3][..])] {
            let (part, selection) = selected(&losing, ordinals);
            let mut read = projected_batch(source, part, selection);
            read.input.route = Route::Capture;
            read.parse[0].repeats_whole_conversations = restates;
            write(&w, read);
        }
        assert_eq!(current(&w, &preferred.id), selected(&preferred, &[0]));

        // The first overlap agrees. Only the last, structured block
        // contradicts the already covered version.
        let (mut part, selection) = selected(&losing, &[0, 3]);
        part.blocks[1] = serde_json::from_value(serde_json::json!(
            {"type":"other","type_name":"synthetic","data":{"exact":false}}
        ))
        .unwrap();
        let mut late = row(40, part);
        late.attributes.block_selection = Some(selection);
        let sibling = text_message("sibling", "s", Role::User, "must roll back", None);
        let mut bad = batch("z", Route::Capture, 0, vec![row(10, sibling), late], &["s"]);
        bad.parse[0].repeats_whole_conversations = restates;
        let bad = w.commit_source(bad, &SOURCE_RECORD).unwrap();
        w.writer.flush_rows().unwrap();
        let refusal = commit_unit(&w.writer, bad).unwrap_err();
        assert!(
            refusal
                .to_string()
                .contains("partial message observations conflict"),
            "{refusal}"
        );
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        assert_eq!(current(&w, &preferred.id), selected(&preferred, &[0]));
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader.query("SELECT i.id FROM message_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id", &[]).unwrap(),
            [serde_json::json!({"id":"a"}), serde_json::json!({"id":"b"}), serde_json::json!({"id":"main"})]
        );
        assert_eq!(
            crate::fixture::arrivals::text_storage(&w),
            serde_json::json!([{"texts":0,"wrong_owner_counts":0}])
        );
    }
}

/// Measure just the last supplier's commit and publication. Each
/// earlier supplier already has a standing statement at the start of the window.
fn sparse_publication(suppliers: usize, width: usize, distinct: bool) {
    let w = test_archive();
    let mut header = text_message("wide", "s", Role::Assistant, "", Some("end_turn"));
    header.blocks.clear();
    let mut full = header.clone();
    full.blocks = (0..suppliers)
        .map(|i| Block::Text {
            text: format!("{i:08}{}", "x".repeat(width - 8)),
        })
        .collect();
    let version = full.content_hash().unwrap();
    let mut expected: Option<(Message, ShownBlocks)> = None;
    for (i, block) in full.blocks.iter().enumerate() {
        let mut part = header.clone();
        part.blocks.push(block.clone());
        let selection = if distinct {
            let mut other = part.clone();
            other.blocks.push(Block::Text {
                text: "unobserved".into(),
            });
            ShownBlocks {
                source_version: other.content_hash().unwrap(),
                block_count: 2,
                block_ordinals: vec![0],
            }
        } else {
            ShownBlocks {
                source_version: version,
                block_count: suppliers as u64,
                block_ordinals: vec![i as u64],
            }
        };
        if distinct
            && expected
                .as_ref()
                .is_none_or(|(_, best)| selection.source_version < best.source_version)
        {
            expected = Some((part.clone(), selection.clone()));
        }
        let source = format!("supplier-{i:03}");
        let read = projected_batch(&source, part, selection);
        if i + 1 < suppliers {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
            continue;
        }
        let last = w.commit_source(read, &SOURCE_RECORD).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let before = counted::VALUES_READ.get();
        w.store_reading(last, None).unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        let versions = if distinct { suppliers } else { 1 };
        let values = counted::VALUES_READ.get() - before;
        // At most one transient body per version plus the preferred.
        assert!(
            values <= versions as u64 + 1,
            "{values} full reads for {versions} versions"
        );
    }
    let id = full.id.clone();
    let expected = expected.unwrap_or_else(|| {
        (
            full,
            ShownBlocks {
                source_version: version,
                block_count: suppliers as u64,
                block_ordinals: (0..suppliers as u64).collect(),
            },
        )
    });
    assert_eq!(current(&w, &id), expected);
    assert_eq!(
        crate::fixture::arrivals::text_storage(&w),
        serde_json::json!([{"texts":0,"wrong_owner_counts":0}])
    );
}

#[test]
fn sparse_publication_reads_by_version_instead_of_by_vote() {
    for distinct in [false, true] {
        sparse_publication(8, 64, distinct);
    }
}

#[test]
fn only_the_same_ordered_sparse_texts_can_lend_a_model() {
    let w = test_archive();
    let mut full = text_message("answer", "s", Role::Assistant, "start", Some("end_turn"));
    full.blocks.push(Block::Text { text: "end".into() });
    let mut supplier = full.clone();
    supplier.model = Some("reported".into());
    supplier.usage.output = Some(42);
    supplier.blocks.push(original().blocks.remove(3));
    let mut reversed = supplier.clone();
    reversed.blocks.swap(0, 1);
    reversed.model = Some("wrong-order".into());

    // Each supplying statement disagrees on non-text content. The text exception
    // permits model credit only, even when usage would otherwise be useful.
    for (source, version, ordinal, route) in [
        ("z", &full, 1, Route::Live),
        ("a", &full, 0, Route::Live),
        ("c", &reversed, 0, Route::Capture),
        ("d", &reversed, 1, Route::Capture),
        ("e", &reversed, 2, Route::Capture),
        ("f", &supplier, 1, Route::Recorded),
        ("g", &supplier, 2, Route::Recorded),
    ] {
        let (part, selection) = selected(version, &[ordinal]);
        let mut read = projected_batch(source, part, selection);
        read.input.route = route;
        write(&w, read);
    }
    let pool = ReadPool::open(&w.archive).unwrap();
    let shown = || pool.reader().unwrap().messages(&sid("s"), false).unwrap();
    assert_eq!(shown().as_slice(), std::slice::from_ref(&full));
    let (part, selection) = selected(&supplier, &[0]);
    let mut read = projected_batch("h", part, selection);
    read.input.route = Route::Recorded;
    write(&w, read);
    // The source still has its own header, including the absent model.
    assert_eq!(current(&w, &full.id), selected(&full, &[0, 1]));
    full.model = supplier.model;
    assert_eq!(shown(), [full]);
    assert_eq!(
        pool.reader()
            .unwrap()
            .query(
                "SELECT c.id AS content, d.id AS donor, r.field_group
             FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key c ON c.pk=chosen.input_pk
             JOIN message_route r ON r.message_pk=m.pk
             JOIN message_parse p ON p.pk=r.statement_pk JOIN input_key d ON d.pk=p.input_pk",
                &[]
            )
            .unwrap(),
        [serde_json::json!({"content":"a", "donor":"f", "field_group":"model"})]
    );
}

#[test]
fn incomplete_sparse_source_cannot_establish_a_commit() {
    let w = test_archive();
    let message = original();
    for (input, ordinals) in [("a-first", &[0][..]), ("z-second", &[1, 2, 3][..])] {
        let part = selected(&message, ordinals);
        let mut batch = projected_batch(input, part.0, part.1);
        batch.parse[0].output.messages[0].end = 100;
        write(&w, batch);
    }
    let inputs = rusqlite::Connection::open(w.archive.paths().inputs_db()).unwrap();
    assert_eq!(
        inputs
            .execute("UPDATE extent SET length=1 WHERE input='z-second'", [])
            .unwrap(),
        1
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader().unwrap().message_commit(&message.id).unwrap(),
        None
    );
}
