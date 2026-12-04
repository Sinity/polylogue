use super::*;
use crate::fixture::writer::{WriterArchive, bash, prose};

#[test]
fn trace_shows_matching_stored_bytes_without_inventing_a_reading() {
    let mut archive = WriterArchive::new();
    archive.write("trace", prose("trace", 1, 1, "first"));
    for (chain, bytes) in [(2, b"rx"), (3, b"xz"), (4, b"ry")] {
        let mut capture = crate::fixture::writer::step(
            "input-trace",
            "claude-code",
            "/p/trace",
            Default::default(),
            0,
            0,
        );
        capture.change = crate::Change::Rewritten;
        capture.parse.clear();
        capture.length = bytes.len() as u64;
        let prepared = archive.archive.prepare_bytes(bytes.as_slice()).unwrap();
        let stored = archive.writer.store_bytes(prepared, capture).unwrap();
        assert_eq!(stored.chain, chain);
    }
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let card = reader
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        card.chain.last(),
        Some(&TraceStep::MatchingInputBytes {
            input: "input-trace".into(),
            chains: vec![2, 4],
            start: 0,
            end: 1,
        })
    );
    assert_eq!(
        card.chain
            .iter()
            .filter(|step| matches!(step, TraceStep::ReaderVersion { .. }))
            .count(),
        1
    );
    for chain in [1, 2, 4] {
        assert_eq!(
            reader
                .stored_range(
                    "input-trace",
                    chain,
                    0,
                    1,
                    &archive.archive.blobs().unwrap()
                )
                .unwrap(),
            b"r"
        );
    }
}

#[test]
fn trace_maps_a_record_across_every_stored_extent() {
    let mut archive = WriterArchive::new();
    archive.write("trace", prose("trace", 1, 1, "first"));
    archive.write("trace", prose("trace", 2, 2, "second"));
    let index = crate::archive::open_write(&archive.archive.index_db(), 4).unwrap();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx.execute("UPDATE message_parse SET source_start=1,source_length=2 WHERE message_id='claude-code:trace-p1'", [])?;
        Ok(())
    }).unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let card = reader
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert!(
        matches!(&card.chain[1],TraceStep::InputRecord{input,chain:1,start:1,end:3,route:Route::Live,shown:true} if input=="input-trace")
    );
    let extents: Vec<_> = card
        .chain
        .iter()
        .filter_map(|step| match step {
            TraceStep::StoredBytes {
                blob,
                size,
                offset,
                length,
                blob_offset,
            } => Some((*blob, *size, *offset, *length, *blob_offset)),
            _ => None,
        })
        .collect();
    let hash = polylogue_model::BlobHash::of(b"r\n");
    assert_eq!(extents, vec![(hash, 2, 0, 2, 0), (hash, 2, 2, 2, 0)]);
    assert!(card.chain.iter().any(|step|matches!(step,TraceStep::ReaderVersion{parse_version,..} if parse_version=="synthetic=1")));
    assert_eq!(
        reader
            .stored_range("input-trace", 1, 1, 3, &archive.archive.blobs().unwrap())
            .unwrap(),
        b"\nr"
    );
}

#[test]
fn trace_states_a_record_beyond_the_reader_checkpoint() {
    let mut archive = WriterArchive::new();
    archive.write("trace", prose("trace", 1, 1, "first"));
    archive.write("trace", prose("trace", 2, 2, "second"));
    let index = crate::archive::open_write(&archive.archive.index_db(), 4).unwrap();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx.execute("UPDATE message_parse SET source_start=1,source_length=2 WHERE message_id='claude-code:trace-p1'", [])?;
        Ok(())
    }).unwrap();
    for (parsed_upto, covered) in [(3_i64, true), (2, false)] {
        index.execute("UPDATE parse_state SET parsed_length=?1 WHERE input_pk=(SELECT pk FROM input_key WHERE id='input-trace')",[parsed_upto]).unwrap();
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        let card = reader
            .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
            .unwrap()
            .unwrap();
        let flagged = card.chain.iter().any(|step| matches!(step, TraceStep::Unavailable { reason } if reason.contains("does not cover this record")));
        assert_eq!(flagged, !covered, "parsed_upto {parsed_upto}");
        assert!(card.chain.iter().any(|step| matches!(step, TraceStep::ReaderVersion { parsed_upto: at, .. } if *at == parsed_upto as u64)));
    }
}

#[test]
fn trace_preserves_missing_range_and_checks_block_span_and_call_identity() {
    let mut archive = WriterArchive::new();
    archive.write("trace", prose("trace", 1, 1, "hello"));
    archive.write("trace", bash("trace", 2, 2, "printf hi", true, "hi"));
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    {
        let reader = pool.reader().unwrap();
        let tool = reader
            .record_chain(&Reference::parse("tool:claude-code:trace#t2").unwrap())
            .unwrap()
            .unwrap();
        assert!(tool.chain.iter().any(|step|matches!(step,TraceStep::Record{reference:Reference::Message(id)} if id.to_string()=="claude-code:trace-c2")));
        assert!(
            matches!(reader.record_chain(&Reference::parse("block:claude-code:trace-p1#99").unwrap()),Err(StoreError::ReferenceUnavailable{reason,..}) if reason=="the original block is unavailable")
        );
        assert!(
            matches!(reader.record_chain(&Reference::parse("span:message:claude-code:trace-p1#c=0-99").unwrap()),Err(StoreError::Refused(polylogue_model::Reason::BadSpan { problem })) if problem=="span bounds exceed the source text")
        );
        assert!(
            reader
                .record_chain(&Reference::parse("message:claude-code:absent").unwrap())
                .unwrap()
                .is_none()
        );
    }
    let index = crate::archive::open_write(&archive.archive.index_db(), 4).unwrap();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx.execute(
            "UPDATE message_parse SET source_length=0 WHERE message_id='claude-code:trace-p1'",
            [],
        )?;
        tx.execute("DELETE FROM parse_state WHERE input_pk=(SELECT pk FROM input_key WHERE id='input-trace')",[])?;
        Ok(())
    }).unwrap();
    let reader = pool.reader().unwrap();
    let card = reader
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert!(
        !card
            .chain
            .iter()
            .any(|step| matches!(step, TraceStep::StoredBytes { .. }))
    );
    assert!(card.chain.iter().any(|step|matches!(step,TraceStep::Unavailable{reason} if reason=="record byte end is not recorded for input-trace chain 1")));
    assert!(
        !card
            .chain
            .iter()
            .any(|step| matches!(step, TraceStep::ReaderVersion { .. }))
    );
    assert!(card.chain.iter().any(|step| matches!(step,TraceStep::Unavailable{reason} if reason=="reader version is unavailable for input-trace chain 1")));
    assert_eq!(
        card.missing,
        ["quote origins", "paste origins", "file-line lineage"]
    );
}

/// Two tool calls that share a session and call ID are refused as ambiguous,
/// naming both messages (docs/references.md: ambiguity is an error).
#[test]
fn trace_refuses_a_call_id_two_messages_share() {
    let mut archive = WriterArchive::new();
    archive.write("trace", bash("trace", 2, 2, "printf one", true, "one"));
    archive.write("trace", bash("trace", 3, 3, "printf two", true, "two"));
    let index = crate::archive::open_write(&archive.archive.index_db(), 4).unwrap();
    index
        .execute("UPDATE tool_call SET call_id='t2' WHERE call_id='t3'", [])
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let error = reader
        .record_chain(&Reference::parse("tool:claude-code:trace#t2").unwrap())
        .unwrap_err();
    assert!(
        matches!(&error, StoreError::Ambiguous { candidates, .. }
            if candidates == &["message:claude-code:trace-c2", "message:claude-code:trace-c3"]),
        "{error:?}"
    );
}

#[test]
fn trace_span_does_not_require_unknown_text_after_its_end() {
    use polylogue_model::{Block, Role};
    let mut archive = WriterArchive::new();
    let original = crate::fixture::writer::message(
        "prefix",
        "trace",
        Role::Assistant,
        1,
        vec![
            Block::Text {
                text: "hello".into(),
            },
            Block::Thinking {
                text: None,
                signature: Some("unavailable".into()),
                redacted: true,
            },
            Block::Text {
                text: "outside the selected span".into(),
            },
        ],
    );
    archive.write("trace", vec![original]);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let span = Reference::parse("span:message:claude-code:trace-prefix#c=0-5").unwrap();
    let card = reader.record_chain(&span).unwrap().unwrap();
    assert_eq!(card.item, span);
    assert!(
        card.chain
            .iter()
            .any(|step| matches!(step, TraceStep::StoredBytes { .. }))
    );
}

#[test]
fn trace_states_when_the_reader_checkpoint_stops_before_the_record() {
    let mut archive = WriterArchive::new();
    archive.write("trace", prose("trace", 1, 1, "first"));
    archive.write("trace", prose("trace", 2, 2, "second"));
    let index = crate::archive::open_write(&archive.archive.index_db(), 4).unwrap();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx.execute("UPDATE message_parse SET source_start=1,source_length=2 WHERE message_id='claude-code:trace-p1'", [])?;
        Ok(())
    }).unwrap();
    index.execute("UPDATE parse_state SET parsed_length=0 WHERE input_pk=(SELECT pk FROM input_key WHERE id='input-trace')",[]).unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let card = reader
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert!(card.chain.iter().any(|step| matches!(step,TraceStep::Unavailable{reason} if reason=="the current reader checkpoint does not cover this record; its original reader version is unavailable")));
    assert!(card.chain.iter().any(|step| matches!(step,TraceStep::ReaderVersion{parse_version,parsed_upto:0,..} if parse_version=="synthetic=1")));
}

#[test]
fn trace_seeks_only_the_message_and_its_unique_aliases() {
    use crate::fixture::writer::message_in;
    use crate::row::Row;
    use polylogue_model::{Block, Role};
    use rusqlite::StatementStatus;

    let mut archive = WriterArchive::new();
    for session in ["trace", "copy", "shared", "other"] {
        archive.write(
            session,
            vec![message_in(
                &format!("claude-code:{session}"),
                &format!("claude-code:{session}~answer"),
                Role::Assistant,
                1,
                vec![Block::Text {
                    text: "answer".into(),
                }],
            )],
        );
    }
    let index = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx
        .execute_batch(
            "INSERT INTO session_alias(input_pk,chain,session_id,alias)
             SELECT pk,1,'claude-code:trace','claude-code:copy' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,2,'claude-code:trace','claude-code:copy' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,1,'claude-code:copy','claude-code:copy' FROM input_key WHERE id='input-copy'
             UNION ALL SELECT pk,1,'claude-code:trace','claude-code:shared' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,1,'claude-code:other','claude-code:shared' FROM input_key WHERE id='input-other'
             UNION ALL SELECT pk,1,'claude-code:other','claude-code:trace' FROM input_key WHERE id='input-other';
             UPDATE message_parse SET route='copy' WHERE message_id='claude-code:copy~answer';",
        )
        ?;
        Ok(())
    }).unwrap();
    let pool = archive.reads().unwrap();
    let expected = vec![
        TraceSource {
            input: "input-trace".into(),
            chain: 1,
            source_start: 0,
            source_end: 1,
            route: Route::Live,
            shown: true,
        },
        TraceSource {
            input: "input-copy".into(),
            chain: 1,
            source_start: 0,
            source_end: 1,
            route: Route::Copy,
            shown: false,
        },
    ];
    let measure = || {
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let mut query = conn.prepare(TraceSource::OF_MESSAGE.sql()).unwrap();
        let sources = query
            .query_map(["claude-code:trace~answer"], TraceSource::from_row)
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sources, expected);
        query.get_status(StatementStatus::VmStep)
    };
    let before = measure();
    crate::message_claims::edit_in_test(&index, |tx| {
        tx
        .execute_batch(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
             INSERT INTO message_parse_pending(
                input_pk,chain,message_id,session_id,source_start,source_length,position,
                record_position,route,finish_state,id_kind,hash,layout,content_group,content_start,content_length
             )
             SELECT p.input_pk,p.chain,'claude-code:unrelated-'||x,p.session_id,p.source_start,p.source_length,
                p.position,p.record_position,p.route,p.finish_state,p.id_kind,p.hash,p.layout,
                p.content_group,p.content_start,p.content_length
             FROM n CROSS JOIN message_parse p WHERE p.message_id='claude-code:other~answer';",
        )
        ?;
        Ok(())
    }).unwrap();
    let after = measure();
    assert!(
        after <= before + 500,
        "tracing one message grew from {before} to {after} SQLite VM steps"
    );
}
