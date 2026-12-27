//! Hook events through the loop: they attach to sessions that transcripts
//! and exports provide, and each hook invocation is one event however often
//! its file is stored.
//! Transcript fields and bundle claims keep their distinct source evidence.

use super::*;
use polylogue_model::{
    BlobHash, Block, MessageId, Reference, Route,
    bundle::{
        BundleSelection, Counts, Flags, Format, Manifest, MessageRecord, ReadSnapshot, Record,
        SessionRecord, ShownBlocks,
    },
    injection::{InjectionEvidence, StatedHookField},
    read::TraceStep,
};

/// The hook command's line for one invocation.
fn hook_line(at_ns: u64, event: &str, session: &str, payload: serde_json::Value) -> String {
    let mut payload = payload;
    payload["session_id"] = session.into();
    let line = serde_json::json!({
        "event_id": uuid::Uuid::now_v7().to_string(),
        "at_ns": at_ns.to_string(), "event": event, "harness_pid": 4242,
        "provider": "claude-code", "session_id": session, "payload": payload,
    });
    format!("{line}\n")
}

fn hook_spool(w: &ClaudeHome) -> std::path::PathBuf {
    let spool = w
        .config(64 << 20)
        .spool_dir(polylogue_sources::hook_spool::ORIGIN);
    fs::create_dir_all(&spool).unwrap();
    spool
}

#[test]
fn a_hook_event_never_creates_a_session() {
    let w = ClaudeHome::new();
    let spool = hook_spool(&w);
    let nested = user("n1", "nested", "a transcript inside a payload");
    let lines = hook_line(
        1_790_856_000_000_000_000,
        "SessionStart",
        "h1",
        serde_json::json!({"cwd": "/proj"}),
    ) + &hook_line(
        1_790_856_001_000_000_000,
        "PreCompact",
        "h1",
        serde_json::json!({"transcript": [serde_json::from_str::<serde_json::Value>(nested.trim()).unwrap()]}),
    );
    fs::write(spool.join("4242.ndjson"), lines).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE has_transcript = 1"),
        0
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE id = 'claude-code:nested'"),
        0,
        "a transcript inside a payload was read as a session"
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM message"), 0);
    let on_h1 = "SELECT count(*) AS n FROM event e JOIN session s ON s.pk = e.session_pk \
                 WHERE s.id = 'claude-code:h1' AND e.kind LIKE 'hook_%'";
    assert_eq!(w.count(on_h1), 2);

    w.append(
        "h1.jsonl",
        &(user("u1", "h1", "hello") + &assistant("a1", "h1", "hi")),
    );
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.texts("h1"), ["hello", "hi"]);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE has_transcript = 1"),
        1,
        "the transcript made the session"
    );
    assert_eq!(w.count(on_h1), 2, "the events attached to it");
}

/// Hook files stored under the envelope version before the current one take
/// the current one at the index's open, without their originals being read.
#[test]
fn hook_files_of_the_version_before_are_not_read_again() {
    let w = ClaudeHome::new();
    let spool = hook_spool(&w);
    let line = hook_line(1, "SessionStart", "h1", serde_json::json!({"cwd": "/proj"}));
    fs::write(spool.join("4242.ndjson"), line).unwrap();
    let pass = |w: &ClaudeHome| {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        pass.bytes_read
    };
    assert_ne!(pass(&w), 0);
    {
        let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
        polylogue_store::fixture::parse_before_narrow_change(&archive, "hook-spool").unwrap();
    }
    let older =
        "SELECT count(*) AS n FROM parse_state WHERE parser_version LIKE '%hook-envelope=3%'";
    assert_eq!(w.count(older), 1);
    assert_eq!(pass(&w), 0);
    assert_eq!(w.count(older), 0);
}

/// Lines written while no daemon runs, in a file it knows and in one a hook
/// made for itself, are read at the next start, each once.
#[test]
fn hook_lines_written_while_the_daemon_is_stopped_are_read_at_its_start() {
    let w = ClaudeHome::new();
    let spool = hook_spool(&w);
    let line = |at| hook_line(at, "Stop", "h1", serde_json::json!({}));
    let known = spool.join("4242.ndjson");
    let first = line(1);
    fs::write(&known, &first).unwrap();
    let events = "SELECT count(*) AS n FROM event WHERE kind = 'hook_stop'";
    let pass = || {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        w.count(events)
    };
    assert_eq!(pass(), 1);
    fs::write(&known, first + &line(2)).unwrap();
    fs::write(spool.join("4242.77.ndjson"), line(3)).unwrap();
    assert_eq!(w.count(events), 1, "nothing reads while it is stopped");
    assert_eq!(pass(), 3);
    assert_eq!(pass(), 3);
}

#[test]
fn a_stored_hook_line_is_one_event_however_often_it_is_stored() {
    let w = ClaudeHome::new();
    let spool = hook_spool(&w);
    w.append("h2.jsonl", &user("u1", "h2", "run it"));
    // Two invocations with exactly the same payload and timestamp.
    let payload = serde_json::json!({"tool_name": "Bash", "tool_input": {"command": "ls"}});
    let lines = hook_line(
        1_790_856_000_000_000_001,
        "PreToolUse",
        "h2",
        payload.clone(),
    ) + &hook_line(1_790_856_000_000_000_001, "PreToolUse", "h2", payload);
    fs::write(spool.join("4242.ndjson"), &lines).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    let events = "SELECT count(*) AS n FROM event WHERE kind = 'hook_pre_tool_use'";
    assert_eq!(w.count(events), 2, "two invocations are two events");

    // The same file stored again, under another name and as the same file
    // rewritten with identical bytes.
    fs::write(spool.join("4243.ndjson"), &lines).unwrap();
    fs::write(spool.join("4242.ndjson"), &lines).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.count(events), 2, "storing the lines again added events");
}

#[test]
fn a_hook_file_rewritten_on_the_same_inode_keeps_both_original_chains() {
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;
    use std::sync::Arc;
    let w = ClaudeHome::new();
    let config = w.config(64 << 20);
    let path = hook_spool(&w).join("4242-00000000000000000000.ndjson");
    let first = hook_line(
        1_790_856_000_000_000_000,
        "PreToolUse",
        "same-inode",
        serde_json::json!({"tool_name": "before"}),
    );
    fs::write(&path, &first).unwrap();
    let inode = fs::metadata(&path).unwrap().ino();
    let (mut engine, _lock) = w.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let reads = ReadPool::open(&engine.archive).unwrap();
    let known = || {
        reads
            .reader()
            .unwrap()
            .known_input_at(&config.machine, path.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap()
    };
    let old = known();
    let replaced = first.replace("before", "edited");
    let appended = hook_line(
        1_790_856_001_000_000_000,
        "PostToolUse",
        "same-inode",
        serde_json::json!({}),
    );
    let full = replaced.clone() + &appended;
    fs::write(&path, &full).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let new = known();
    assert_eq!(old.input_id, new.input_id);
    assert_ne!(
        old.chain, new.chain,
        "a rewritten prefix starts a new chain"
    );

    fs::write(&path, &replaced).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(known().chain, new.chain, "a shorter prefix keeps its chain");
    for (input, bytes) in [(old, first), (new, full)] {
        let blobs = Arc::new(engine.archive.blobs().unwrap());
        let reader = reads.reader().unwrap();
        let stored = reader
            .stored_chain(&input.input_id, input.chain.unwrap(), input.stored)
            .unwrap();
        let mut actual = Vec::new();
        stored.reader(blobs).read_to_end(&mut actual).unwrap();
        assert_eq!(actual, bytes.into_bytes());
    }
}

#[test]
fn native_hook_fields_remain_declarations_across_reparse() {
    let home = ClaudeHome::new();
    let name = "hook-input.jsonl";
    let prefix = user("prompt", "hook-input", "run a hook");
    let summary = concat!(
        r#"{"type":"system","subtype":"stop_hook_summary","uuid":"hook-summary","sessionId":"hook-input","timestamp":"2026-01-01T00:00:00Z","hookErrors":["diagnostic"],"hookAdditionalContext":[null,null,null,"hook context"]}"#,
        "\n"
    );
    home.append(name, &prefix);
    home.append(name, summary);
    let message = MessageId::parse("claude-code:hook-summary").unwrap();
    let check = |expected: &StatedHookField| {
        home.read(|reader| {
            let (parsed, blocks) = reader.message_with_block_selection(&message)?.unwrap();
            assert_eq!(
                parsed.blocks,
                [
                    Block::Text {
                        text: "Stop hook error:\ndiagnostic".into()
                    },
                    Block::Text {
                        text: "hook context".into()
                    },
                ]
            );
            assert_eq!(parsed.content_hash().unwrap(), blocks.source_version);
            assert_eq!(
                reader.injection_evidence(&message, blocks.source_version)?,
                [InjectionEvidence {
                    message: message.clone(),
                    source_version: blocks.source_version,
                    block: 1,
                    observed: None,
                    declared: vec![expected.clone()],
                }]
            );
            Ok(())
        });
    };
    let expected = {
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let input = home
            .read(|reader| {
                reader.known_watched_input_at(
                    &engine.config.machine,
                    home.file(name).as_os_str().as_encoded_bytes(),
                )
            })
            .unwrap();
        let expected = StatedHookField {
            input: input.input_id,
            chain: input.chain.unwrap(),
            start: prefix.len() as u64,
            end: (prefix.len() + summary.len() - 1) as u64,
            pointer: "/hookAdditionalContext/3".into(),
        };
        check(&expected);
        assert_eq!(
            polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap(),
            (1, (prefix.len() + summary.len()) as u64)
        );
        expected
    };
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert!(pass.bytes_read > 0, "the retained chain was not reparsed");
    }
    check(&expected);
}

#[test]
fn bundle_hook_fields_keep_sparse_ordinals_and_local_storage_across_replay() {
    let home = ClaudeHome::new();
    let origin = polylogue_sources::polylogue_bundle::ORIGIN;
    let session = SessionId::parse("codex:hook-input").unwrap();
    let message: Message = serde_json::from_value(serde_json::json!({
        "id":"codex:hook-summary", "session":session, "role":"system",
        "prompt_kind":"injected_context", "blocks":[{"type":"text","text":"hook context"}]
    }))
    .unwrap();
    let reference = Reference::Message(message.id.clone());
    let source_version = BlobHash::of(b"unavailable complete source message");
    let block = u64::MAX - 1;
    let field = StatedHookField {
        input: "other-input".into(),
        chain: 77,
        start: 900,
        end: 1000,
        pointer: "/hookAdditionalContext/0".into(),
    };
    let expected = InjectionEvidence {
        message: message.id.clone(),
        source_version,
        block,
        observed: None,
        declared: vec![field.clone()],
    };
    let path = home.dir.path().join("sparse-hook.jsonl");
    let bundle;
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        let manifest = Manifest::from_snapshot(
            ReadSnapshot {
                selection: BundleSelection::fixed(vec![reference.clone()]).unwrap(),
                selector: reference.to_string(),
                execution: None,
                ran_at: polylogue_model::Timestamp::from_unix_ms(1_767_225_600_000).unwrap(),
                read_position: polylogue_model::ReadPosition::parse("synthetic-source:1:1:0:0")
                    .unwrap(),
                missing: Vec::new(),
                enabled_alternates: Vec::new(),
                author: polylogue_model::Author::Operator,
                notes: Vec::new(),
                incomplete: Vec::new(),
            },
            Counts {
                sessions: 1,
                messages: 1,
                ..Default::default()
            },
            Flags {
                format: Format::Jsonl,
                with_blobs: false,
                read: Default::default(),
            },
            None,
        );
        let records = [
            Record::Manifest(Box::new(manifest)),
            Record::Session(SessionRecord {
                reference: format!("session:{session}"),
                commit: 1,
                copy_sources: Vec::new(),
                session: polylogue_model::Session::new(
                    session.clone(),
                    polylogue_model::SessionKind::Main,
                ),
            }),
            Record::Message(Box::new(MessageRecord {
                reference: reference.to_string(),
                commit: 1,
                owner: session,
                order: 0,
                source_version,
                block_count: u64::MAX,
                block_ordinals: vec![block],
                injections: vec![InjectionEvidence {
                    observed: Some(field),
                    declared: Vec::new(),
                    ..expected.clone()
                }],
                bindings: Vec::new(),
                copied_for: Vec::new(),
                message: message.clone(),
            })),
        ];
        let mut bytes = Vec::new();
        for record in &records {
            serde_json::to_writer(&mut bytes, record).unwrap();
            bytes.push(b'\n');
        }
        fs::write(&path, &bytes).unwrap();
        bundle = BlobHash::of(&bytes);
        let report = engine.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(report.imported.as_slice(), std::slice::from_ref(&path));
        assert_eq!(report.packages[0].original, Some(bundle));
        assert_bundle_hook_evidence(&home, &message, &expected, bundle);
        assert_eq!(
            polylogue_store::fixture::older_parse(&engine.archive, origin).unwrap(),
            (1, bytes.len() as u64)
        );
    }
    fs::remove_file(path).unwrap();
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert!(pass.bytes_read > 0, "the retained bundle was not replayed");
    }
    assert_bundle_hook_evidence(&home, &message, &expected, bundle);
}

fn assert_bundle_hook_evidence(
    home: &ClaudeHome,
    message: &Message,
    expected: &InjectionEvidence,
    bundle: BlobHash,
) {
    home.read(|reader| {
        let (parsed, blocks) = reader.message_with_block_selection(&message.id)?.unwrap();
        assert_eq!(parsed.blocks, message.blocks);
        assert_eq!(
            blocks,
            ShownBlocks {
                source_version: expected.source_version,
                block_count: u64::MAX,
                block_ordinals: vec![u64::MAX - 1],
            }
        );
        assert_eq!(
            reader
                .injection_evidence(&message.id, expected.source_version)?
                .as_slice(),
            std::slice::from_ref(expected)
        );
        let selected = Reference::Block {
            message: message.id.clone(),
            n: u64::MAX - 1,
        };
        let absent = Reference::Block {
            message: message.id.clone(),
            n: u64::MAX - 2,
        };
        assert_eq!(
            reader.reading_item(&selected)?.unwrap().block,
            Some(u64::MAX - 1)
        );
        assert!(matches!(
            reader.reading_item(&absent),
            Err(polylogue_store::StoreError::ReferenceUnavailable { .. })
        ));
        let trace = reader
            .record_chain(&Reference::Message(message.id.clone()))?
            .unwrap();
        let sources: Vec<_> = trace
            .chain
            .iter()
            .filter_map(|step| match step {
                TraceStep::InputRecord {
                    input,
                    chain,
                    route,
                    ..
                } => Some((input.as_str(), *chain, *route)),
                _ => None,
            })
            .collect();
        let bundle = bundle.to_string();
        let chain = reader.latest_chain(&bundle)?.unwrap().chain;
        assert_eq!(sources, [(bundle.as_str(), chain, Route::Copy)]);
        assert!(reader.schema_input("other-input", None)?.is_none());
        Ok(())
    });
}
