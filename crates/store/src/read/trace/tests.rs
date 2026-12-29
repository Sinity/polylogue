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
    let index = Connection::open(archive.archive.index_db()).unwrap();
    index
        .execute(
            "UPDATE message_parse SET source_start=1,source_length=2
             WHERE pk=(SELECT statement_pk FROM message WHERE id='claude-code:trace-p1')",
            [],
        )
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let card = reader
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert!(
        matches!(&card.chain[1],TraceStep::InputRecord{input,chain:1,start:1,end:3,route:Route::Live,shown:true,..} if input=="input-trace")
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
    let index = Connection::open(archive.archive.index_db()).unwrap();
    index
        .execute(
            "UPDATE message_parse SET source_start=1,source_length=2
             WHERE pk=(SELECT statement_pk FROM message WHERE id='claude-code:trace-p1')",
            [],
        )
        .unwrap();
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
    let index = Connection::open(archive.archive.index_db()).unwrap();
    index
        .execute(
            "UPDATE message_parse SET source_length=0
             WHERE pk=(SELECT statement_pk FROM message WHERE id='claude-code:trace-p1')",
            [],
        )
        .unwrap();
    index.execute("DELETE FROM parse_state WHERE input_pk=(SELECT pk FROM input_key WHERE id='input-trace')",[]).unwrap();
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
}

/// Two tool calls that share a session and call ID are refused as ambiguous,
/// naming both messages (docs/references.md: ambiguity is an error).
#[test]
fn trace_refuses_a_call_id_two_messages_share() {
    let mut archive = WriterArchive::new();
    archive.write("trace", bash("trace", 2, 2, "printf one", true, "one"));
    archive.write("trace", bash("trace", 3, 3, "printf two", true, "two"));
    let index = Connection::open(archive.archive.index_db()).unwrap();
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
                summary: None,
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
    let index = Connection::open(archive.archive.index_db()).unwrap();
    index
        .execute(
            "UPDATE message_parse SET source_start=1,source_length=2
             WHERE pk=(SELECT statement_pk FROM message WHERE id='claude-code:trace-p1')",
            [],
        )
        .unwrap();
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
fn trace_reads_the_statements_of_its_message_and_no_other() {
    use crate::fixture::writer::message_in;
    use crate::row::Row;
    use polylogue_model::{Block, Role};
    use rusqlite::StatementStatus;

    let mut archive = WriterArchive::new();
    for session in ["trace", "copy", "shared", "other"] {
        let name = if session == "copy" { "local" } else { "answer" };
        archive.write(
            session,
            vec![message_in(
                &format!("claude-code:{session}"),
                &format!("claude-code:{session}~{name}"),
                Role::Assistant,
                1,
                vec![Block::Text {
                    text: "answer".into(),
                }],
            )],
        );
    }
    let index = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
    index
        .execute_batch(
            // The copy states the traced message under its own source coordinates.
            "INSERT INTO message_parse(input_pk,chain,message_id,session_id,source_start,source_length,
                position,record_position,route,finish_state,id_kind,hash,content_group,content_start,
                content_length,text_keys,block_shape,message_pk)
             SELECT p.input_pk,p.chain,'claude-code:copy~answer',p.session_id,p.source_start,p.source_length,
                p.position,p.record_position,'copy',p.finish_state,p.id_kind,p.hash,
                p.content_group,p.content_start,p.content_length,p.text_keys,p.block_shape,
                (SELECT pk FROM message WHERE id='claude-code:trace~answer')
             FROM message m JOIN message_parse p ON p.pk=m.statement_pk
             WHERE m.id='claude-code:copy~local';
             INSERT INTO message_route(message_pk,field_group,statement_pk)
             SELECT p.message_pk,'model',p.pk FROM message_parse p
             WHERE p.message_id='claude-code:copy~answer';",
        )
        .unwrap();
    let pool = archive.reads().unwrap();
    let expected = vec![
        TraceSource {
            input: "input-trace".into(),
            chain: 1,
            source_start: 0,
            source_end: 1,
            route: Route::Live,
            shown: true,
            stated_message: MessageId::parse("claude-code:trace~answer").unwrap(),
            stated_session: SessionId::parse("claude-code:trace").unwrap(),
            renamed: false,
            sparse: false,
            field_groups: Json(vec![]),
        },
        TraceSource {
            input: "input-copy".into(),
            chain: 1,
            source_start: 0,
            source_end: 1,
            route: Route::Copy,
            shown: false,
            stated_message: MessageId::parse("claude-code:copy~answer").unwrap(),
            stated_session: SessionId::parse("claude-code:copy").unwrap(),
            renamed: true,
            sparse: false,
            field_groups: Json(vec![FieldGroup::Model]),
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
    index
        .execute_batch(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
             INSERT INTO message_parse(
                input_pk,chain,message_id,session_id,source_start,source_length,position,record_position,
                route,finish_state,id_kind,hash,block_shape,content_group,content_start,content_length,text_keys
             )
             SELECT p.input_pk,p.chain,'claude-code:unrelated-'||x,p.session_id,p.source_start,
                p.source_length,p.position,p.record_position,p.route,p.finish_state,p.id_kind,p.hash,
                p.block_shape,p.content_group,p.content_start,p.content_length,p.text_keys
             FROM n CROSS JOIN message m JOIN message_parse p ON p.pk=m.statement_pk
             WHERE m.id='claude-code:other~answer';",
        )
        .unwrap();
    let after = measure();
    assert!(
        after <= before + 500,
        "tracing one message grew from {before} to {after} SQLite VM steps"
    );
}

#[test]
fn the_statements_of_a_traced_message_are_found_by_its_id_and_row() {
    let plan = crate::read::tests::statement_plans::plan(
        &TraceSource::OF_MESSAGE.sql().replace("?1", "'x'"),
    );
    assert_eq!(
        crate::read::tests::statement_plans::scans(&plan),
        Vec::<String>::new(),
        "{plan:#?}"
    );
}

#[test]
fn trace_file_line_names_read_commit() {
    let mut archive = WriterArchive::new();
    let head = "0123456789abcdef0123456789abcdef01234567";
    let read = format!("git show {head}:src/lib.rs");
    for (n, command, success) in [
        (1, read.clone(), true),
        (5, format!("git show '{head}:my notes.md'"), true),
        (6, format!("git show {head}:notatki/żółć.md"), true),
        (7, format!(r#"git show {head}:"other notes.md""#), true),
        (2, "git show HEAD:src/lib.rs".into(), true),
        (3, format!("{read} | head -1"), true),
        (4, format!("git show {}:src/lib.rs", "f".repeat(40)), false),
    ] {
        archive.write(
            "trace",
            bash("trace", n, n as i64, &command, success, "first\nsecond\n"),
        );
    }
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    for path in ["my notes.md", "notatki/żółć.md", "other notes.md"] {
        let found = reader.file_line_trace(path, None, 2).unwrap().unwrap();
        assert_eq!(
            found.item,
            Reference::File {
                path: path.into(),
                commit: head.into()
            }
        );
    }
    let trace = reader
        .file_line_trace("src/lib.rs", None, 2)
        .unwrap()
        .unwrap();
    assert!(
        matches!(trace.chain.first(),Some(TraceStep::FileRead {path,commit,line:2}) if path=="src/lib.rs" && commit==head)
    );
    assert_eq!(
        trace.item,
        Reference::File {
            path: "src/lib.rs".into(),
            commit: head.into()
        }
    );
    assert!(trace.chain.iter().any(|step|matches!(step, TraceStep::Record {reference:Reference::Block {message,..}} if message.to_string()=="claude-code:trace-c1")));
    assert!(
        reader
            .file_line_trace("src/lib.rs", None, 3)
            .unwrap()
            .is_none()
    );
    assert!(
        reader
            .file_line_trace("src/lib.rs", Some(&"f".repeat(40)), 1)
            .unwrap()
            .is_none()
    );
}

#[test]
fn trace_quote_of_earlier_message_checks_original_bytes() {
    let mut archive = WriterArchive::new();
    archive.write("later", prose("later", 1, 500, "«blue fern»"));
    archive.write("variant", prose("variant", 1, 100, "BLUE FERN"));
    archive.write("first", prose("first", 1, 200, "a blue fern grows"));
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let trace = reader
        .record_chain(&Reference::parse("span:message:claude-code:later-p1#c=1-10").unwrap())
        .unwrap()
        .unwrap();
    let matches: Vec<_> = trace
        .chain
        .iter()
        .filter_map(|step| match step {
            TraceStep::Occurrence { span, at_ms, .. } => Some((span.to_string(), *at_ms)),
            _ => None,
        })
        .collect();
    assert_eq!(
        matches,
        [(
            "span:block:claude-code:first-p1#0#b=2-11".to_owned(),
            Some(200)
        )]
    );
}

#[test]
fn trace_distinguishes_queue_from_writers_and_partial_staging() {
    use polylogue_model::{BlobHash, ToolAction};
    let mut archive = WriterArchive::new();
    let revision = "0123456789abcdef0123456789abcdef01234567";
    for (session, content, ok) in [
        ("writer", "one\nstaged\nother\n", true),
        ("duplicate", "one\nstaged\n", true),
        ("overwritten", "one\nold\n", true),
        ("failed", "one\nstaged\n", false),
    ] {
        let mut messages = crate::fixture::writer::call(
            session,
            1,
            1,
            "Write",
            None,
            serde_json::Value::Null,
            if ok { Ok("written") } else { Err("failed") },
        );
        let Block::ToolCall {
            action,
            path,
            written_text,
            ..
        } = &mut messages[0].blocks[0]
        else {
            panic!()
        };
        *action = ToolAction::FileWrite;
        *path = Some("/shared/src/lib.rs".into());
        *written_text = Some(content.into());
        archive.write(session, messages);
    }
    archive.write(
        "resolver",
        bash("resolver", 1, 2, "git add -p src/lib.rs", true, ""),
    );
    archive.write(
        "queue",
        bash(
            "queue",
            1,
            3,
            "git commit -m combined",
            true,
            "[main 0123456] combined",
        ),
    );
    archive.write(
        "observer",
        bash(
            "observer",
            1,
            4,
            &format!("git show {revision}:src/lib.rs"),
            true,
            "one\nstaged\nunchanged\n",
        ),
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(matches!(
        reader.file_line_trace("/shared/src/lib.rs", None, 2),
        Err(StoreError::Ambiguous { candidates, .. }) if candidates.len() == 3
    ));
    let file = reader
        .file_line_trace("src/lib.rs", Some(revision), 2)
        .unwrap()
        .unwrap();
    let writers: Vec<_> = file
        .chain
        .iter()
        .filter_map(|step| match step {
            TraceStep::MatchingWrite {
                session, line_hash, ..
            } => {
                assert_eq!(*line_hash, BlobHash::of(b"staged"));
                Some(session.to_string())
            }
            _ => None,
        })
        .collect();
    assert_eq!(writers, ["claude-code:duplicate", "claude-code:writer"]);
    let unstaged = reader
        .file_line_trace("src/lib.rs", Some(revision), 3)
        .unwrap()
        .unwrap();
    assert!(
        !unstaged
            .chain
            .iter()
            .any(|s| matches!(s, TraceStep::MatchingWrite { .. }))
    );
    let queue = reader
        .record_chain(&Reference::parse("tool:claude-code:queue#t1").unwrap())
        .unwrap()
        .unwrap();
    assert!(queue.chain.iter().any(|s|matches!(s,TraceStep::Invocation{session,result:Some(_),reported_commits,..} if session.to_string()=="claude-code:queue" && reported_commits==&["0123456"])));
}

#[test]
fn trace_git_stage_does_not_imply_a_commit() {
    let mut archive = WriterArchive::new();
    for (n, command, ok, reported) in [
        (1, "git cherry-pick deadbee", true, true),
        (2, "git merge side", true, false),
        (3, "git commit -m failed", false, false),
        (
            4,
            "git commit -m skipped || echo '[main 1234567] spoof'",
            true,
            false,
        ),
        (5, "git add -- file", true, false),
        (6, "git commit -m missing", true, false),
    ] {
        let mut messages = bash("git", n, n as i64, command, ok, "[main 1234567] example");
        if n == 6 {
            messages.pop();
        }
        archive.write("git", messages);
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        let card = reader
            .record_chain(&Reference::parse(&format!("tool:claude-code:git#t{n}")).unwrap())
            .unwrap()
            .unwrap();
        assert!(card.chain.iter().any(|step|matches!(step,TraceStep::Invocation{git,result,reported_commits,..} if !git.is_empty() && result.is_some()==(n!=6) && reported_commits.is_empty()!=reported)),"{command}: {card:?}");
    }
}

#[test]
fn trace_checks_merge_identity_and_both_parents() {
    let mut archive = WriterArchive::new();
    let (id, left, right) = ("a".repeat(40), "b".repeat(40), "c".repeat(40));
    let command = format!("git show -s --format=%H%x20%P {id}");
    for (n, result) in [
        (1, format!("{id} {left} {right}\n")),
        (2, format!("{left} {right}")),
        (3, format!("{id} deadbee")),
    ] {
        archive.write(
            "inspect",
            bash("inspect", n, n as i64, &command, true, &result),
        );
    }
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    for n in 1..=3 {
        let card = reader
            .record_chain(&Reference::parse(&format!("tool:claude-code:inspect#t{n}")).unwrap())
            .unwrap()
            .unwrap();
        let objects: Vec<_> = card
            .chain
            .iter()
            .filter_map(|s| match s {
                TraceStep::CommitObject {
                    commit, parents, ..
                } => Some((commit, parents)),
                _ => None,
            })
            .collect();
        if n == 1 {
            assert_eq!(objects, vec![(&id, &vec![left.clone(), right.clone()])])
        } else {
            assert!(objects.is_empty())
        }
    }
}

#[test]
fn trace_edit_counts_only_added_lines_and_separates_directory_mentions() {
    use polylogue_model::ToolAction;
    let mut archive = WriterArchive::new();
    let mut messages = crate::fixture::writer::call(
        "edit",
        1,
        1,
        "Edit",
        None,
        serde_json::Value::Null,
        Ok("done"),
    );
    let Block::ToolCall { action, path, .. } = &mut messages[0].blocks[0] else {
        panic!()
    };
    *action = ToolAction::FileEdit;
    *path = Some("/tree/project/file".into());
    let Block::ToolResult { data, .. } = &mut messages[1].blocks[0] else {
        panic!()
    };
    *data = Some(
        serde_json::json!({"structuredPatch":[{"newStart":1,"lines":[" common","-old","+new"]}]}),
    );
    let mut previous = crate::fixture::writer::call(
        "edit",
        0,
        -1,
        "Write",
        None,
        serde_json::Value::Null,
        Ok("done"),
    );
    let Block::ToolCall {
        action,
        path,
        written_text,
        ..
    } = &mut previous[0].blocks[0]
    else {
        panic!()
    };
    *action = ToolAction::FileWrite;
    *path = Some("/tree/project/file".into());
    *written_text = Some("before\nold\n".into());
    previous.extend(messages);
    archive.write("edit", previous);
    archive.write(
        "look",
        bash(
            "look",
            1,
            4,
            &format!("git show {}:file", "a".repeat(40)),
            true,
            "common\nnew\n",
        ),
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    for line in 1..=2 {
        let card = reader.file_line_trace("file", None, line).unwrap().unwrap();
        assert_eq!(
            card.chain
                .iter()
                .any(|s| matches!(s, TraceStep::MatchingWrite { .. })),
            line == 2
        );
    }
    let last = reader
        .file_line_trace("/tree/project/file", None, 2)
        .unwrap()
        .unwrap();
    let edit = reader
        .record_chain(&Reference::parse("tool:claude-code:edit#t1").unwrap())
        .unwrap()
        .expect("recorded edit call");
    assert!(
        edit.chain
            .iter()
            .any(|e| matches!(e, TraceStep::Invocation { call, .. } if call == &last.item))
    );
    assert!(
        reader
            .file_line_trace("/tree/project/file", Some(&"b".repeat(40)), 2)
            .unwrap()
            .is_none()
    );
    assert!(edit.chain.iter().any(
        |s| matches!(s,TraceStep::Directory{path,repository:None,..} if path=="/tree/project")
    ));
}

#[test]
fn trace_git_selection_index_transformation_and_remote_are_independent() {
    use polylogue_model::read::GitObservation::*;
    let mut archive = WriterArchive::new();
    let (a, b, tree, old, staged, landed) = (
        "a".repeat(40),
        "b".repeat(40),
        "c".repeat(40),
        "1".repeat(40),
        "2".repeat(40),
        "3".repeat(40),
    );
    let raw = format!("git diff --cached --raw --no-abbrev {a} -- src/lib.rs");
    let delta = format!(":100644 100644 {old} {staged} M\tsrc/lib.rs");
    let mut trace = |n: u32, command: &str, output: &str, ok| {
        archive.write(
            "inspect",
            bash("inspect", n, i64::from(n), command, ok, output),
        );
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader
            .record_chain(&Reference::parse(&format!("tool:claude-code:inspect#t{n}")).unwrap())
            .unwrap()
            .unwrap()
            .chain
            .into_iter()
            .find(|step| {
                matches!(
                    step,
                    TraceStep::GitObservation { .. } | TraceStep::CommitObject { .. }
                )
            })
    };
    assert!(
        matches!(trace(1,"git add -p -- src/lib.rs","",true),Some(TraceStep::GitObservation{observation:Selection{operation,operands},..}) if operation=="add -p" && operands==["src/lib.rs"])
    );
    assert!(
        matches!(trace(2,&raw,&delta,true),Some(TraceStep::GitObservation{observation:BlobChange{base,target:None,before:Some(left),after:Some(right),..},..}) if base==a && left==old && right==staged)
    );
    assert!(
        matches!(trace(3,&format!("git diff-tree -r --raw --no-abbrev --no-commit-id {a} {b} -- src/lib.rs"),&delta.replace(&staged,&landed),true),Some(TraceStep::GitObservation{observation:BlobChange{target:Some(target),after:Some(right),..},..}) if target==b && right==landed)
    );
    assert!(
        matches!(trace(4,&format!("git show -s --format=%H%x20%T%x20%P {b}"),&format!("{b} {tree} {a}"),true),Some(TraceStep::CommitObject{tree:Some(t),..}) if t==tree)
    );
    assert!(
        matches!(trace(5,&format!("git ls-tree {b} -- src/lib.rs"),&format!("100644 blob {landed}\tsrc/lib.rs"),true),Some(TraceStep::GitObservation{observation:TreeEntry{revision,blob,..},..}) if revision==b && blob==landed)
    );
    let remote = "git ls-remote --refs origin refs/heads/main";
    assert!(
        matches!(trace(6,remote,&format!("{b}\trefs/heads/main"),true),Some(TraceStep::GitObservation{observation:RemoteHead{commit,..},..}) if commit==b)
    );
    assert!(trace(7, remote, &format!("{b}\trefs/heads/other"), true).is_none());
    assert!(trace(8, &raw, &delta, false).is_none());
    assert!(trace(9, &raw, &delta.replace(&staged, "1234567"), true).is_none());
    assert!(trace(10, &raw, &delta.replace("lib.rs", "other.rs"), true).is_none());
    assert!(trace(11, &format!("{raw} || true"), &delta, true).is_none());
    assert!(
        matches!(trace(12,"git apply --cached -- change.patch","",true),Some(TraceStep::GitObservation{observation:Selection{operands,..},..}) if operands==["change.patch"])
    );
    assert!(
        matches!(trace(13,&format!("git cherry-pick {a}"),"[main abcdef1] picked",true),Some(TraceStep::GitObservation{observation:Selection{operands,..},..}) if operands==[a.clone()])
    );
    assert!(
        matches!(trace(14,"git write-tree",&tree,true),Some(TraceStep::GitObservation{observation:IndexTree{tree:t},..}) if t==tree)
    );
    let create = format!("git commit-tree {tree} -p {a} -F message.txt");
    assert!(
        matches!(trace(15,&create,&b,true),Some(TraceStep::GitObservation{observation:CommitTree{tree:t,parents,commit},..}) if t==tree && parents==[a.clone()] && commit==b)
    );
    assert!(trace(16, &create, "deadbee", true).is_none());
    assert!(trace(17, &create.replace(&a, "HEAD"), &b, true).is_none());
}

#[test]
fn quote_inside_words_finds_repeated_original_byte_ranges() {
    let mut archive = WriterArchive::new();
    archive.write("earlier", prose("earlier", 1, 100, "ab cd ef ab cd ef"));
    archive.write("later", prose("later", 1, 200, "b cd e"));
    let pool = archive.reads().unwrap();
    let trace = pool
        .reader()
        .unwrap()
        .record_chain(&Reference::parse("span:message:claude-code:later-p1#b=0-6").unwrap())
        .unwrap()
        .unwrap();
    let ranges: Vec<_> = trace
        .chain
        .iter()
        .filter_map(|step| match step {
            TraceStep::Occurrence {
                span: Reference::Span { start, end, .. },
                ..
            } => Some((*start, *end)),
            _ => None,
        })
        .collect();
    assert_eq!(ranges, [(1, 7), (10, 16)]);
}

#[test]
fn file_trace_refuses_conflicting_observations_of_one_revision() {
    let mut archive = WriterArchive::new();
    let command = "git show 0123456789abcdef0123456789abcdef01234567:src/lib.rs";
    for (n, content) in [(1, "one\n"), (2, "other\n")] {
        archive.write("trace", bash("trace", n, n as i64, command, true, content));
    }
    let pool = archive.reads().unwrap();
    assert!(
        matches!(pool.reader().unwrap().file_line_trace("src/lib.rs",None,1),
        Err(StoreError::ReferenceUnavailable{reason,..}) if reason.contains("disagree"))
    );
}

#[test]
fn paste_boundaries_follow_stored_history_and_unique_project_prompts() {
    use crate::fixture::writer::{sid, step};
    use polylogue_model::{BlobHash, SessionKind, read::PasteBoundary::*};
    use serde_json::json;
    let mut archive = WriterArchive::new();
    let store = |input, format, path, bytes: &[u8]| {
        let mut batch = step(input, format, path, Default::default(), 0, 1);
        batch.length = bytes.len() as u64;
        batch.parse[0].parsed_upto = batch.length;
        archive.store_reading(batch, Some(bytes)).unwrap();
    };
    let history=[
        json!({"display":"use blue fern","project":"/p","pastedContents":{"1":{"type":"text","content":"blue fern"}}}),
        json!({"display":"see [Pasted text #2]","sessionId":"trace","pastedContents":{"2":{"type":"text","contentHash":"fern"}}}),
        json!({"display":"use [Pasted text #3]","sessionId":"trace","pastedContents":{"3":{"type":"text","contentHash":"absent"}}}),
        json!({"display":"fern fern","sessionId":"trace","pastedContents":{"4":{"type":"text","content":"fern"}}}),
    ].map(|v|format!("{v}\n")).concat();
    store(
        "history",
        "claude-code-history",
        "/home/test/.claude/history.jsonl",
        history.as_bytes(),
    );
    store(
        "cache",
        "claude-code-side",
        "/home/test/.claude/paste-cache/fern.txt",
        b"blue fern",
    );
    let session = |id, path: &str| {
        let mut s = Session::new(sid(id), SessionKind::Main);
        s.offer_cwd(path);
        s
    };
    archive.write_session(
        session("other", "/q"),
        prose("other", 1, 20, "use blue fern"),
    );
    let texts = [
        "use blue fern",
        "see [Pasted text #2]",
        "use [Pasted text #3]",
        "fern fern",
    ];
    archive.write_session(
        session("trace", "/p"),
        texts
            .iter()
            .enumerate()
            .flat_map(|(i, text)| prose("trace", i as u32 + 1, 100 + i as i64, text))
            .collect(),
    );
    let pool = archive.reads().unwrap();
    let trace = |n: u32| {
        pool.reader()
            .unwrap()
            .record_chain(&Reference::parse(&format!("message:claude-code:trace-p{n}")).unwrap())
            .unwrap()
            .unwrap()
    };
    for (n, expected, range) in [
        (1, Exact, Some((4, 13))),
        (2, Projected, Some((4, 20))),
        (3, HashOnly, None),
        (4, WholeMessageFallback, Some((0, 9))),
    ] {
        let card = trace(n);
        let matches: Vec<_> = card
            .chain
            .iter()
            .filter_map(|step| match step {
                TraceStep::Paste {
                    boundary,
                    span,
                    history: Some(source),
                    cache,
                    body_hash,
                    ..
                } => {
                    let bounds = span.as_ref().map(|s| match s {
                        Reference::Span { start, end, .. } => (*start, *end),
                        _ => panic!(),
                    });
                    assert_eq!(source.input, "history");
                    assert_eq!(cache.is_some(), n == 2);
                    if n == 2 {
                        assert_eq!(*body_hash, Some(BlobHash::of(b"blue fern")))
                    }
                    if n == 3 {
                        assert!(body_hash.is_none())
                    }
                    Some((*boundary, bounds))
                }
                _ => None,
            })
            .collect();
        assert_eq!(matches, [(expected, range)]);
    }
    archive.write_session(session("tie", "/p"), prose("tie", 1, 300, "use blue fern"));
    let tied = trace(1);
    assert!(
        !tied
            .chain
            .iter()
            .any(|s| matches!(s, TraceStep::Paste { .. }))
    );
    assert!(
        tied.chain.iter().any(
            |s| matches!(s,TraceStep::Unavailable{reason} if reason.contains("Several prompts"))
        )
    );
}

#[test]
fn a_prompt_id_projects_the_submission_to_its_only_placeholder() {
    use crate::fixture::writer::sid;
    use polylogue_model::{BlobHash, Event, read::PasteBoundary};
    let mut archive = WriterArchive::new();
    let mut messages = prose("trace", 1, 100, "see [Pasted text #2] here");
    messages[0]
        .attrs
        .insert("prompt_id".into(), "submission".into());
    let mut hook = Event::new(
        Some(sid("trace")),
        "hook_user_prompt_submit",
        None,
        serde_json::json!({"promptId":"submission","prompt":"see blue fern here"}),
    );
    hook.range = Some((0, 1));
    archive.events.push(hook);
    archive.write("trace", messages);
    let pool = archive.reads().unwrap();
    let trace = pool
        .reader()
        .unwrap()
        .record_chain(&Reference::parse("message:claude-code:trace-p1").unwrap())
        .unwrap()
        .unwrap();
    assert!(trace.chain.iter().any(|s| matches!(s,TraceStep::Paste{
        boundary:PasteBoundary::Projected,hook:Some(_),history:None,body_hash:Some(hash),
        span:Some(Reference::Span{start:4,end:20,..}),..
    } if *hash==BlobHash::of(b"blue fern"))));
}
