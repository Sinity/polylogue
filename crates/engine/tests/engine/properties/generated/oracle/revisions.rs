//! A rewrite replaces an unnamed turn. A continuation page and a
//! fork's recorded history can arrive before or after their source.
use super::*;
use polylogue_model::{LinkKind, Message, SessionId};
use polylogue_testkit::schedule::{chatgpt_export, newer_chatgpt_export};
use serde_json::{Value, json};

fn line(second: usize, ordinal: usize, kind: &str, payload: Value) -> String {
    let record = json!({"timestamp":format!("2026-03-01T10:00:{second:02}Z"), "ordinal":ordinal,"type":kind,"payload":payload});
    format!("{record}\n")
}

fn shown(home: &ClaudeHome, id: &str) -> Vec<String> {
    home.read(|r| r.messages(&SessionId::parse(id).unwrap(), false))
        .iter()
        .map(Message::text)
        .collect()
}

fn rewritten(seed: u16, page_first: bool, legacy: bool) {
    let home = ClaudeHome::new();
    let thread = format!("019a0000-0000-7000-8000-{seed:012}");
    let session = format!("codex:{thread}");
    let dir = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("rollout-2026-03-01T10-00-00-{thread}.jsonl"));
    let page = dir.join(format!(
        "rollout-2026-03-01T10-00-03-{thread}_019a0000-0000-7000-8000-00000000ffff.jsonl"
    ));
    let parent = format!("source-{seed}");
    let inherited = format!("original answer {seed}");
    let prefix = line(
        1,
        2,
        "response_item",
        json!({"type":"message","id":"source-answer","role":"assistant",
        "content":[{"type":"output_text","text":inherited}]}),
    );
    let header = json!({"id":thread,"cli_version":"0.160.0","thread_source":"subagent",
        "parent_thread_id":parent,"forked_from_id":parent,"subagent_history_start_ordinal":3});
    let prompt = |sec, ordinal, text: &str| {
        line(
            sec,
            ordinal,
            "response_item",
            json!({"type":"message","role":"user","content":[{"type":"input_text","text":text}]}),
        )
    };
    let gone = format!("withdrawn {seed}");
    let revised = format!("replacement {seed}");
    let next = format!("continued {seed}");
    let old = line(0, 1, "session_meta", header.clone()) + &prefix + &prompt(2, 3, &gone);
    let mut paginated = header;
    paginated["history_mode"] = json!("paginated");
    let first = line(0, 1, "session_meta", paginated)
        + &prefix
        + &prompt(2, 3, &revised)
        + &line(
            3,
            4,
            "event_msg",
            json!({"type":"thread_rolled_back","num_turns":1}),
        );
    let later = line(
        3,
        1,
        "session_meta",
        json!({"id":thread,"history_mode":"paginated","history_base":{"thread_id":thread,"end_ordinal_exclusive":5,"end_byte_offset":first.len()}}),
    ) + &prompt(4, 2, &next);
    let (mut engine, lock) = home.engine(WHOLE_FILES);
    if legacy {
        fs::write(&path, &old).unwrap();
        store_pass(&mut engine);
        assert_eq!(shown(&home, &session), [gone]);
    }
    let mut parts = [(&path, &first), (&page, &later)];
    if page_first {
        parts.reverse();
    }
    for (file, body) in parts {
        fs::write(file, body).unwrap();
        store_pass(&mut engine);
    }
    let id = SessionId::parse(&session).unwrap();
    let links = home.read(|r| r.links(&id));
    assert_eq!(links.len(), 1);
    assert!(links[0].copies_prefix);
    assert_eq!(links[0].parent.to_string(), format!("codex:{parent}"));
    let logical: Vec<_> = home
        .read(|r| r.messages(&id, true))
        .iter()
        .map(Message::text)
        .collect();
    assert_eq!(logical, [inherited, revised.clone(), next.clone()]);
    let expected = [revised, next];
    assert_eq!(shown(&home, &session), expected);
    let events = home.read(|r| r.events(&id));
    let rollback = events
        .iter()
        .find(|e| e.kind == "thread_rolled_back")
        .unwrap();
    assert_eq!(rollback.data["num_turns"], 1);
    if legacy {
        assert_eq!(
            archived(&home, &path, Some((1, old.len() as u64))),
            old.as_bytes()
        );
    } else {
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 2);
    }
    drop((engine, lock));
    delete_index(&home.root);
    let (mut engine, _lock) = home.engine(512);
    store_pass(&mut engine);
    assert_eq!(shown(&home, &session), expected);
}

fn fork_and_hooks(seed: u16, split: bool) {
    let home = ClaudeHome::new();
    let child = format!("child-{seed}");
    let parent = format!("parent-{seed}");
    let point = format!("point-{seed}");
    let id = SessionId::parse(&format!("codex:{child}")).unwrap();
    let dir = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("rollout-2026-03-01T10-00-00-{child}.jsonl"));
    let header = line(
        0,
        1,
        "session_meta",
        json!({"id":child,"forked_from_id":parent}),
    );
    let compact = |n, p: &str| {
        line(
            n,
            n + 1,
            "compacted",
            json!({"replacement_history":[{"id":p,"type":"message","role":"assistant"}]}),
        )
    };
    let (mut engine, _lock) = home.engine(WHOLE_FILES);
    let spool = engine
        .config
        .spool_dir(polylogue_sources::hook_spool::ORIGIN);
    fs::create_dir_all(&spool).unwrap();
    let log = spool.join("4242.ndjson");
    let mut hooks = String::new();
    for (n, event) in ["SessionStart", "PreCompact"].iter().enumerate() {
        let row = json!({"event_id":format!("019a0000-0000-7000-800{n}-{seed:012}"),"event":event,"at_ns":(1_790_856_000_000_000_000u64+n as u64).to_string(),"harness_pid":4242,"provider":"claude-code","session_id":parent,"payload":{"session_id":parent}});
        hooks.push_str(&format!("{row}\n"));
        fs::write(&log, &hooks).unwrap();
        if split {
            store_pass(&mut engine);
        }
    }
    if split {
        fs::write(&path, &header).unwrap();
        store_pass(&mut engine);
        let links = home.read(|r| r.links(&id));
        assert_eq!(links.len(), 1);
        assert!(links[0].branch_point.is_none());
    }
    fs::write(path, header + &compact(1, &point) + &compact(2, "later")).unwrap();
    store_pass(&mut engine);
    let links = home.read(|r| r.links(&id));
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].kind, LinkKind::Fork);
    assert_eq!(links[0].parent.to_string(), format!("codex:{parent}"));
    assert_eq!(
        links[0]
            .branch_point
            .as_ref()
            .map(|id| id.native().as_str()),
        Some(point.as_str())
    );
    let hooks =
        home.read(|r| r.events(&SessionId::parse(&format!("claude-code:{parent}")).unwrap()));
    assert_eq!(
        hooks.iter().map(|e| e.kind.as_str()).collect::<Vec<_>>(),
        ["hook_session_start", "hook_pre_compact"]
    );
}

fn exports(count: usize, newer_first: bool) {
    let home = ClaudeHome::new();
    let mut files = [
        chatgpt_export("conversations.json", count),
        newer_chatgpt_export("conversations-later.json", count),
    ];
    if newer_first {
        files.reverse();
    }
    let (mut engine, _lock) = home.engine(WHOLE_FILES);
    for (i, file) in files.iter().enumerate() {
        let path = path_of(&home, file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &file.bytes).unwrap();
        assert!(engine.import(&[path]).unwrap().work.errors.is_empty());
        store_pass(&mut engine);
        check_providers(
            &home,
            &super::super::generate::Providers {
                rollouts: vec![],
                conversations: count,
                newer: newer_first || i == 1,
            },
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 3, ..ProptestConfig::default() })]
    #[test]
    fn rollout_retraction(seed in any::<u16>()){
        rewritten(seed,false,true);
        rewritten(seed,true,true);
        rewritten(seed,true,false);
    }
    #[test]
    fn fork_across_an_append(seed in any::<u16>()){
        fork_and_hooks(seed,true);
        fork_and_hooks(seed,false);
    }
    #[test]
    fn export_swap(count in 2usize..9){
        exports(count,false);
        exports(count,true);
    }
}
