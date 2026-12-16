//! Properties of the Morrow example archive, built through the real loop and
//! import (`polylogue-testkit`).

use polylogue_engine::Config;
use polylogue_store::SqlValue;
use polylogue_testkit::{Morrow, MorrowSet, session};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

#[test]
fn morrow_has_one_delivered_session_brief() {
    let morrow = Morrow::build(MorrowSet::Main);
    let reads = morrow.reads();
    let reader = reads.reader().unwrap();
    let midnight = jiff::civil::Time::constant(0, 0, 0, 0);
    let day = query_language::time::DaySetting::new(jiff::tz::TimeZone::UTC, midnight).unwrap();
    let mut options = polylogue_store::query::Options::fixture(
        query_language::time::Clock::new(morrow.config().clock.now(), day),
        vec!["claude-code".into()],
    );
    options.fields = ["id", "recipient", "sender", "event", "outcome", "at"]
        .map(str::to_owned)
        .into();
    let rows = |query: &str| {
        let program = polylogue_store::query::compile(query, &options).unwrap();
        let mut rows = reader.query_rows(&program).unwrap();
        for row in &mut rows {
            polylogue_store::query::execute::present(&program, row).unwrap();
        }
        rows
    };

    let delivery = "01a101c9-1dc0-7000-8000-000000000d01";
    let reference = format!("session:{}", session(2));
    let expected = [serde_json::json!({
        "id": delivery,
        "recipient": session(4).to_string(),
        "sender": "hook",
        "event": "session_brief",
        "outcome": "delivered",
        "at": "2026-10-03T12:42:00.181Z",
    })];
    assert_eq!(rows("deliveries where outcome:delivered"), expected);
    assert_eq!(
        rows(&format!(
            "deliveries where outcome:delivered refs:\"{reference}\""
        )),
        expected
    );
    assert_eq!(
        reader.delivery_refs(delivery).unwrap(),
        Some(vec![reference])
    );
    assert_eq!(
        rows("deliveries where outcome:not_sent"),
        Vec::<serde_json::Value>::new()
    );

    let handoffs: Vec<_> = reader
        .events(&session(4))
        .unwrap()
        .into_iter()
        .filter(|event| event.kind == "hook_context_emitted")
        .map(|event| {
            (
                event.at,
                event.data["invocation"].clone(),
                event.data["deliveries"].clone(),
            )
        })
        .collect();
    assert_eq!(
        handoffs,
        [(
            Some(polylogue_model::Timestamp::parse_rfc3339("2026-10-03T12:42:00.180Z").unwrap()),
            serde_json::json!("01a101c9-1dc0-7000-8000-000000000001"),
            serde_json::json!([format!("delivery:{delivery}")])
        )],
        "the hook spool records the handoff to session #4"
    );
}

fn jsonl_files(w: &Morrow) -> Vec<PathBuf> {
    w.provider_files()
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl" || e == "ndjson"))
        .collect()
}

fn count(w: &Morrow, sql: &str) -> i64 {
    let pool = w.reads();
    pool.reader().unwrap().query(sql, &[]).unwrap()[0]["n"]
        .as_i64()
        .unwrap()
}

/// Original bytes survive the source. Deleting any provider file and
/// running a pass leaves the view unchanged, and the file's bytes still read
/// back exactly from the store.
#[test]
fn original_bytes_survive_the_source() {
    let probe = Morrow::build(MorrowSet::Main);
    let home = probe.home.clone();
    // Every provider file stored as an input of its own; the rest are side
    // files read with another (a subagent's .meta.json) or databases kept
    // as row dumps.
    let (inputs, side): (Vec<PathBuf>, Vec<PathBuf>) = probe
        .provider_files()
        .into_iter()
        .partition(|f| probe.stored_bytes(f).is_ok());
    assert!(
        side.iter().all(|f| {
            let n = f.to_string_lossy();
            n.ends_with(".meta.json") || n.ends_with(".sqlite")
        }),
        "provider files that were never stored: {side:?}"
    );
    for rel in inputs.iter().map(|f| f.strip_prefix(&home).unwrap()) {
        let w = Morrow::build(MorrowSet::Main);
        let file = w.home.join(rel);
        let bytes = w.stored_bytes(&file).unwrap();
        if !polylogue_sources::ORIGINS
            .iter()
            .any(|origin| origin.is_row_dump(&file))
        {
            assert_eq!(bytes, fs::read(&file).unwrap(), "{}", file.display());
        }
        let before = w.view();
        fs::remove_file(&file).unwrap();
        let (pass, _) = w.run_until_idle();
        assert!(
            pass.errors.is_empty(),
            "deleting {}: {:?}",
            rel.display(),
            pass.errors
        );
        assert_eq!(
            w.view(),
            before,
            "deleting {} changed the view",
            rel.display()
        );
        assert_eq!(
            w.stored_bytes(&file).unwrap(),
            bytes,
            "{} does not read back from the store",
            rel.display()
        );
    }
}

/// identity stability. An unrelated new session, an append to
/// another session's file, and a renamed session file leave every recorded
/// message with the same ID and content (a session may gain messages), and
/// the appended message arrives.
#[test]
fn message_ids_survive_unrelated_changes() {
    let w = Morrow::build(MorrowSet::Main);
    let before = w.view();
    let project = w.file(".claude/projects/-home-op-morrow");
    // An unrelated session.
    fs::write(
        project.join("7f3a2c10-0901-4000-8000-000000000901.jsonl"),
        r#"{"type":"user","uuid":"u901","sessionId":"7f3a2c10-0901-4000-8000-000000000901","timestamp":"2026-10-08T08:00:00Z","promptSource":"typed","message":{"role":"user","content":"unrelated"}}
"#,
    )
    .unwrap();
    // An append to #1.
    let one = project.join("7f3a2c10-0001-4000-8000-000000000001.jsonl");
    let mut text = fs::read_to_string(&one).unwrap();
    text.push_str(r#"{"type":"user","uuid":"u1-late","parentUuid":null,"sessionId":"7f3a2c10-0001-4000-8000-000000000001","timestamp":"2026-10-08T09:00:00Z","promptSource":"typed","message":{"role":"user","content":"one more thing"}}
"#);
    fs::write(&one, text).unwrap();
    w.run_until_idle();
    // #2's file moved to another name in the same project directory.
    let two = project.join("7f3a2c10-0002-4000-8000-000000000002.jsonl");
    fs::rename(&two, project.join("renamed.jsonl")).unwrap();
    w.run_until_idle();

    let after = w.view();
    let messages = |doc: &serde_json::Value| -> Vec<serde_json::Value> {
        doc.as_array()
            .unwrap()
            .iter()
            .filter(|record| record["record"] == "message")
            .map(|record| record["data"]["message"].clone())
            .collect()
    };
    let unrelated = "claude-code:7f3a2c10-0901-4000-8000-000000000901";
    let mut expected_sessions_with_messages: BTreeSet<_> = before
        .iter()
        .filter(|(_, doc)| !messages(doc).is_empty())
        .map(|(id, _)| id.clone())
        .collect();
    expected_sessions_with_messages.insert(unrelated.to_owned());
    assert_eq!(
        after
            .iter()
            .filter(|(_, doc)| !messages(doc).is_empty())
            .map(|(id, _)| id.clone())
            .collect::<BTreeSet<_>>(),
        expected_sessions_with_messages
    );
    let added = messages(&after[unrelated]);
    assert_eq!(added.len(), 1);
    assert_eq!(added[0]["id"], "claude-code:u901");
    assert_eq!(added[0]["session"], unrelated);
    assert_eq!(
        added[0]["blocks"],
        serde_json::json!([{"type":"text", "text":"unrelated"}])
    );
    let one = session(1).to_string();
    let mut current = messages(&after[&one]);
    let appended = current.pop().expect("session one gains a last message");
    assert_eq!(appended["id"], "claude-code:u1-late");
    assert_eq!(appended["session"], one);
    assert_eq!(
        appended["blocks"],
        serde_json::json!([{"type":"text", "text":"one more thing"}])
    );
    assert_eq!(current, messages(&before[&one]));
    for (id, doc) in &before {
        if id != &one {
            assert_eq!(messages(&after[id]), messages(doc), "{id}");
        }
    }
}

/// corruption is loud. A stored blob with one byte flipped fails
/// the read, naming the blob; nothing is returned silently.
#[test]
fn a_corrupt_blob_fails_its_read() {
    let w = Morrow::build(MorrowSet::Main);
    let file =
        w.file(".claude/projects/-home-op-morrow/7f3a2c10-0002-4000-8000-000000000002.jsonl");
    let bytes = fs::read(&file).unwrap();
    assert_eq!(w.stored_bytes(&file).unwrap(), bytes);
    let archive =
        rusqlite::Connection::open(polylogue_store::paths::HomePaths::of(&w.root).inputs_db())
            .unwrap();
    let descriptors: Vec<Vec<u8>> = archive
        .prepare(
            "SELECT DISTINCT b.location FROM extent e JOIN blob b ON b.hash=e.blob
         JOIN observation o ON o.input=e.input WHERE CAST(o.path_bytes AS TEXT)=?1
         AND e.chain=(SELECT chain FROM revision WHERE input=e.input ORDER BY number DESC LIMIT 1)
         ORDER BY e.chain_offset LIMIT 1",
        )
        .unwrap()
        .query_map([file.to_string_lossy()], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let extent =
        hashed_blobs::Extent::decode(descriptors.first().expect("stored blob extent")).unwrap();
    let path = polylogue_store::paths::HomePaths::of(&w.root)
        .archive_dir()
        .join(&extent.segment);
    use std::os::unix::fs::FileExt;
    let stored = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut byte = [0];
    stored.read_exact_at(&mut byte, extent.offset).unwrap();
    byte[0] ^= 1;
    stored.write_all_at(&byte, extent.offset).unwrap();
    drop(archive);
    let err = w
        .stored_bytes(&file)
        .expect_err("a corrupt blob must not read back");
    assert!(
        err.contains(&extent.segment),
        "the error does not name the damaged segment: {err}"
    );
    assert!(
        err.contains(&format!("extent {}+{}", extent.offset, extent.len)),
        "the error does not name the damaged extent: {err}"
    );
}

/// one subagent parent. No session has two incoming subagent
/// links, also when a subagent's file is symlinked into a second session's
/// `subagents/` folder.
#[test]
fn a_subagent_has_one_parent() {
    let w = Morrow::lay_out(MorrowSet::Main);
    let project = w.file(".claude/projects/-home-op-morrow");
    let sub = project
        .join("7f3a2c10-0002-4000-8000-000000000002/subagents/agent-a7f3a2c1000000003.jsonl");
    let other = project.join("7f3a2c10-0001-4000-8000-000000000001/subagents");
    fs::create_dir_all(&other).unwrap();
    std::os::unix::fs::symlink(&sub, other.join("agent-a7f3a2c1000000003.jsonl")).unwrap();
    w.run_until_idle();
    let twice = count(
        &w,
        "SELECT count(*) AS n FROM (SELECT child_id FROM session_link WHERE kind = 'spawn'
             GROUP BY child_id HAVING count(DISTINCT parent_id) > 1)",
    );
    assert_eq!(twice, 0, "a session has two subagent parents");
    let parent = w
        .reads()
        .reader()
        .unwrap()
        .query(
            "SELECT parent_id FROM session_link WHERE kind = 'spawn' AND child_id = ?1",
            &[SqlValue::Text(session(3).to_string())],
        )
        .unwrap();
    assert_eq!(parent.len(), 1, "{parent:?}");
    assert_eq!(parent[0]["parent_id"], session(2).to_string());
}

/// compaction keeps the tree connected. Every message of #4 (its
/// parent messages and its own, across the compaction) has a parent chain
/// that reaches a root inside the session's read with its parents.
#[test]
fn compaction_keeps_the_tree_connected() {
    let w = Morrow::build(MorrowSet::Main);
    let pool = w.reads();
    let msgs = pool.reader().unwrap().messages(&session(4), true).unwrap();
    let ids: BTreeSet<String> = msgs.iter().map(|m| m.id.to_string()).collect();
    let parent: BTreeMap<String, Option<String>> = msgs
        .iter()
        .map(|m| (m.id.to_string(), m.parent.as_ref().map(ToString::to_string)))
        .collect();
    let roots = msgs.iter().filter(|m| m.parent.is_none()).count();
    let mut broken = Vec::new();
    for m in &msgs {
        let mut at = m.id.to_string();
        let mut steps = 0;
        while let Some(Some(p)) = parent.get(&at) {
            if !ids.contains(p) {
                broken.push(format!("{} → {p}: parent not in the session", m.id));
                break;
            }
            at = p.clone();
            steps += 1;
            assert!(steps <= msgs.len(), "a parent cycle through {}", m.id);
        }
    }
    assert_eq!(roots, 1, "#4 should have one root, has {roots}");
    assert!(broken.is_empty(), "{}", broken.join("\n"));
}

/// every Morrow JSONL file stored in many appended steps reads
/// back identical to the file, and the view equals storing each whole.
#[test]
fn appended_steps_reassemble_exactly() {
    let whole = Morrow::build(MorrowSet::Main);
    let mut new_blobs = Morrow::lay_out(MorrowSet::Main);
    // Source IDs include paths, so both archives read the same home.
    new_blobs.home = whole.home.clone();
    let files = jsonl_files(&new_blobs);
    let full: Vec<Vec<u8>> = files.iter().map(|f| fs::read(f).unwrap()).collect();
    // Grow every file in three steps, cut at line ends, running a pass after each.
    for f in &files {
        fs::write(f, b"").unwrap();
    }
    for step in 1..=3 {
        for (f, bytes) in files.iter().zip(&full) {
            let lines: Vec<&[u8]> = bytes.split_inclusive(|b| *b == b'\n').collect();
            let upto = lines.len() * step / 3;
            fs::write(f, lines[..upto].concat()).unwrap();
        }
        let (pass, _) = new_blobs.run_until_idle();
        assert!(pass.errors.is_empty(), "step {step}: {:?}", pass.errors);
    }
    for (f, bytes) in files.iter().zip(&full) {
        assert_eq!(
            &new_blobs.stored_bytes(f).unwrap(),
            bytes,
            "{}",
            f.display()
        );
    }
    assert_eq!(new_blobs.view(), whole.view());
}

/// deleting the index and running a pass builds one index
/// again, and idle passes after it change nothing.
#[test]
fn a_rebuild_leaves_one_index() {
    let w = Morrow::build(MorrowSet::Main);
    let before = w.view();
    let index = polylogue_store::paths::HomePaths::of(&w.root).index_db();
    fs::remove_file(&index).unwrap();
    w.run_until_idle();
    let counts = |w: &Morrow| -> Vec<i64> {
        [
            "session",
            "message",
            "block",
            "tool_call",
            "session_link",
            "event",
        ]
        .iter()
        .map(|t| count(w, &format!("SELECT count(*) AS n FROM {t}")))
        .collect()
    };
    let after_rebuild = counts(&w);
    w.run_until_idle();
    w.run_until_idle();
    assert_eq!(counts(&w), after_rebuild, "idle passes changed the index");
    assert_eq!(w.view(), before);
    let dbs: Vec<String> = fs::read_dir(w.root.join("index"))
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("index") && n.ends_with(".db"))
        .collect();
    assert_eq!(dbs, ["index.db"], "{dbs:?}");
}

/// the same home under a renamed host re-stores
/// nothing and classes every file unchanged.
#[test]
fn a_host_rename_restores_nothing() {
    let w = Morrow::build(MorrowSet::Main);
    let revisions = count(&w, "SELECT count(*) AS n FROM inputs.revision");
    let blobs = count(&w, "SELECT count(*) AS n FROM inputs.blob");
    let config = Config {
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        host: "morrow-renamed".into(),
        ..w.config()
    };
    let (mut engine, _lock) = w.engine_with(config);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert!(pass.inputs_seen > 0, "{pass:?}");
    assert_eq!(pass.inputs_changed, 0, "{pass:?}");
    assert_eq!(pass.bytes_stored, 0, "{pass:?}");
    drop(engine);
    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM inputs.revision"),
        revisions
    );
    assert_eq!(count(&w, "SELECT count(*) AS n FROM inputs.blob"), blobs);
}

#[test]
fn codex_membership_survives_rebuild_without_the_provider_databases() {
    let w = Morrow::lay_out(MorrowSet::Main);
    let root = w.file(".codex");
    fs::create_dir_all(root.join("sessions")).unwrap();
    let db = root.join("thread_history_84.sqlite");
    let catalog = root.join("state_84.sqlite");
    let empty = root.join("thread_history_85.sqlite");
    let missing = root.join("thread_history_86.sqlite");
    rusqlite::Connection::open(&empty)
        .unwrap()
        .execute_batch("CREATE TABLE thread_items(thread_id TEXT,item_json TEXT);")
        .unwrap();
    rusqlite::Connection::open(&db).unwrap().execute_batch(
        "CREATE TABLE thread_items(thread_id TEXT,item_json TEXT);
         INSERT INTO thread_items VALUES ('orchard-history','hidden'),('orchard-history','body'),('orchard-shared','third');
         CREATE TABLE thread_history_projection_state(thread_id TEXT PRIMARY KEY);
         INSERT INTO thread_history_projection_state VALUES ('orchard-projection');"
    ).unwrap();
    rusqlite::Connection::open(&catalog)
        .unwrap()
        .execute_batch(
            "CREATE TABLE threads(id TEXT PRIMARY KEY);
         INSERT INTO threads VALUES ('orchard-catalog'),('orchard-shared');",
        )
        .unwrap();
    let history = root.join("history.jsonl");
    let mut prompts = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&history)
        .unwrap();
    use std::io::Write;
    for id in ["orchard-prompt", "orchard-shared"] {
        writeln!(
            prompts,
            "{}",
            serde_json::json!({"session_id":id,"ts":1772359200,"text":"Inspect"})
        )
        .unwrap();
    }
    drop(prompts);
    for id in ["orchard-rollout", "orchard-shared"] {
        fs::write(
            root.join(format!("sessions/rollout-{id}.jsonl")),
            format!(
                "{}\n",
                serde_json::json!({"type":"session_meta","payload":{"id":id}})
            ),
        )
        .unwrap();
    }
    let check = || {
        let pool = w.reads();
        let reader = pool.reader().unwrap();
        for (kind, field, ids) in [
            (
                "session_meta",
                "id",
                vec!["orchard-rollout", "orchard-shared"],
            ),
            (
                "thread_facts",
                "thread_id",
                vec!["orchard-catalog", "orchard-shared"],
            ),
            (
                "thread_history",
                "thread_id",
                vec!["orchard-history", "orchard-projection", "orchard-shared"],
            ),
            (
                "prompt",
                "session_id",
                vec!["orchard-prompt", "orchard-shared"],
            ),
        ] {
            let mut found = Vec::new();
            reader
                .visit_events_by_kind(kind, |event| {
                    if let Some(id) = event.data[field]
                        .as_str()
                        .filter(|id| id.starts_with("orchard-"))
                    {
                        found.push(id.to_owned());
                    }
                    std::ops::ControlFlow::Continue(())
                })
                .unwrap();
            found.sort();
            assert_eq!(found, ids, "{kind}");
        }
    };
    w.run_until_idle();
    check();
    let stored = String::from_utf8(w.stored_bytes(&empty).unwrap()).unwrap();
    assert!(stored.lines().any(|line| {
        let header: serde_json::Value = serde_json::from_str(line).unwrap();
        header["table_metadata"]["thread_items"]["membership"] == "thread_id"
    }));
    assert!(
        w.reads()
            .reader()
            .unwrap()
            .known_watched_input_at(&w.config().machine, missing.as_os_str().as_encoded_bytes())
            .unwrap()
            .is_none()
    );
    fs::remove_dir_all(&root).unwrap();
    fs::remove_file(polylogue_store::paths::HomePaths::of(&w.root).index_db()).unwrap();
    w.run_until_idle();
    check();
}
