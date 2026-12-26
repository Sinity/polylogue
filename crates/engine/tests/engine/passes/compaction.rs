//! Kept context a harness records crosses parsing, writing and the stored transcript lines.
use super::*;
use polylogue_model::read::{CompositionPart, CompositionPlace, EntryKind, context_at};

#[test]
fn codex_fork_keeps_its_first_compaction_branch_point_across_appends() {
    use std::io::Write as _;

    let header = serde_json::json!({"type":"session_meta", "payload":{
        "id":"child", "forked_from_id":"parent", "timestamp":"2026-11-21T10:00:00Z"
    }});
    let compaction = |id| {
        serde_json::json!({"type":"compacted", "payload":{
            "replacement_history":[{"type":"message", "id":id, "role":"assistant"}]
        }})
    };
    let links = |home: &ClaudeHome| {
        home.read(|reader| reader.links(&SessionId::parse("codex:child").unwrap()))
    };
    let run = |split| {
        let home = ClaudeHome::new();
        let dir = home.home.join(".codex/sessions/2026/11/21");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rollout-2026-11-21T10-00-00-child.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "{header}").unwrap();
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = |engine: &mut Engine| {
            let result = engine.run_until_idle().unwrap();
            assert!(result.errors.is_empty(), "{result:?}");
        };
        if split {
            pass(&mut engine);
            let header_links = links(&home);
            assert_eq!(header_links.len(), 1);
            assert!(header_links[0].branch_point.is_none());
        }
        for point in ["parent-last", "later-compaction"] {
            writeln!(file, "{}", compaction(point)).unwrap();
            if split {
                pass(&mut engine);
            }
        }
        if !split {
            pass(&mut engine);
        }
        links(&home)
    };
    let complete = run(false);
    assert_eq!(complete.len(), 1);
    assert_eq!(complete[0].kind, polylogue_model::LinkKind::Fork);
    assert_eq!(
        complete[0].branch_point.as_ref().unwrap().native().as_str(),
        "parent-last"
    );
    assert_eq!(run(true), complete);
}

fn matched(home: &ClaudeHome, text: &str) -> u64 {
    let options = polylogue_store::query::Options {
        clock: query_language::time::Clock::new(
            "2026-10-29T12:00:00Z".parse().unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::UTC,
                jiff::civil::time(0, 0, 0, 0),
            )
            .unwrap(),
        ),
        origins: vec!["claude-code".into()],
        page_size: Some(20),
        random_seed: Some(7),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields: vec!["id".into()],
        conversation_session: None,
    };
    let program =
        polylogue_store::query::compile(&format!("messages where {text}"), &options).unwrap();
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    reader.query_count(&program).unwrap().unwrap().0
}

#[test]
fn compaction_kept_ids_and_ranges_reach_context() {
    for (kept, expected, evicted) in [
        (
            serde_json::json!({"preservedMessages":{"uuids":["third","first"],"anchorUuid":"summary"}}),
            vec!["summary", "third", "first", "tail"],
            vec!["second"],
        ),
        (
            serde_json::json!({"preservedSegment":{"headUuid":"second","tailUuid":"third","anchorUuid":"summary"}}),
            vec!["summary", "second", "third", "tail"],
            vec!["first"],
        ),
    ] {
        let home = ClaudeHome::new();
        let boundary = serde_json::json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"s","logicalParentUuid":"third","compactMetadata":kept});
        let summary = serde_json::json!({"type":"user","uuid":"summary","sessionId":"s","parentUuid":"boundary","isCompactSummary":true,"message":{"role":"user","content":"Kept synthetic context."}});
        home.append(
            "s.jsonl",
            &(user("first", "s", "first")
                + &user("second", "s", "second")
                + &user("third", "s", "third")
                + &format!("{boundary}\n{summary}\n")
                + &user("tail", "s", "tail")),
        );
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let pool = home.reads();
        let reader = pool.reader().unwrap();
        let session = SessionId::parse("claude-code:s").unwrap();
        let index = reader.item_index(&session).unwrap().unwrap();
        let entries = index.entries;
        let parts = [CompositionPart {
            session,
            start: 0,
            end: entries.len(),
            inherited: false,
            inherited_branch: None,
            joined_by: None,
        }];
        let context = context_at(
            &parts,
            |_| &entries,
            CompositionPlace {
                part: 0,
                entry: entries.len() - 1,
            },
        );
        assert!(context.complete, "{context:?}");
        let headers = |places: &[CompositionPlace]| {
            places
                .iter()
                .filter_map(|p| {
                    let entry = &entries[p.entry];
                    (entry.kind == EntryKind::Header)
                        .then(|| entry.key.message().unwrap().native().as_str().to_owned())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(headers(&context.members), expected);
        assert_eq!(headers(&context.evicted), evicted);
        assert_eq!(matched(&home, "\"Kept synthetic context\""), 1);
        // The records carry no time: their texts follow the dated ones.
        let mut prose = Vec::new();
        let mut cursor = Some(polylogue_store::vectors::ProseCursor::default());
        while let Some(after) = cursor {
            let (texts, next) = reader
                .prose_after(&after, 20, Some(&["claude-code:s".to_owned()]))
                .unwrap();
            prose.extend(texts);
            cursor = next;
        }
        assert!(
            prose
                .iter()
                .any(|text| reader.prose_text(text.id).unwrap() == "Kept synthetic context.")
        );
    }
}

#[test]
fn unknown_compaction_replays_keep_sessions_in_any_order() {
    for subagent in [false, true] {
        for carrier_first in [false, true] {
            let home = ClaudeHome::new();
            let directory = home.file("root/subagents");
            fs::create_dir_all(&directory).unwrap();
            let known = if subagent {
                serde_json::json!({"type":"user","uuid":"shared-native","sessionId":"root","agentId":"worker","isSidechain":true,"message":{"role":"user","content":"known original prose"}})
            } else {
                serde_json::from_str::<serde_json::Value>(&user(
                    "shared-native",
                    "known",
                    "known original prose",
                ))
                .unwrap()
            };
            let known_path = if subagent {
                directory.join("agent-worker.jsonl")
            } else {
                home.file("known.jsonl")
            };
            let carrier_path = directory.join("agent-acompact-one.jsonl");
            let carrier = serde_json::json!({"type":"user","uuid":"shared-native","sessionId":"root-carrier","agentId":"acompact-one","isSidechain":true,"message":{"role":"user","content":"copied alternative prose"}});
            let unique = serde_json::json!({"type":"user","uuid":"unique-carrier","sessionId":"root-carrier","agentId":"acompact-one","isSidechain":true,"message":{"role":"user","content":"uniquecarrierword"}});
            let (mut engine, _lock) = home.engine(64 << 20);
            for put_carrier in [carrier_first, !carrier_first] {
                if put_carrier {
                    fs::write(&carrier_path, format!("{carrier}\n{unique}\n")).unwrap();
                } else {
                    fs::write(&known_path, format!("{known}\n")).unwrap();
                }
                let pass = engine.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{pass:?}");
            }
            let pool = home.reads();
            let reader = pool.reader().unwrap();
            let id = polylogue_model::MessageId::parse("claude-code:shared-native").unwrap();
            let message = reader.message_with_block_selection(&id).unwrap().unwrap().0;
            let expected_session = if subagent {
                "claude-code:agent-worker"
            } else {
                "claude-code:known"
            };
            assert_eq!(message.session.to_string(), expected_session);
            assert_eq!(message.text(), "known original prose");
            assert_eq!(reader.query("SELECT count(*) AS n FROM message_parse s WHERE s.message_id='claude-code:shared-native'",&[]).unwrap()[0]["n"],2);
            assert_eq!(matched(&home, "uniquecarrierword"), 1);
        }
    }
}

/// Neither harness lists what a compaction removed. What Claude Code says it
/// kept, and the history Codex restates, do not make such a list.
#[test]
fn missing_pre_compaction_state_stays_unknown() {
    let home = ClaudeHome::new();
    let boundary = |uuid: &str, metadata| {
        serde_json::json!({"type":"system","subtype":"compact_boundary","uuid":uuid,
            "sessionId":"s","timestamp":"2026-03-01T10:00:01Z","compactMetadata":metadata})
    };
    home.append(
        "s.jsonl",
        &format!(
            "{}{}\n{}\n{}",
            user("first", "s", "first"),
            boundary("bare", serde_json::json!({"trigger":"auto"})),
            boundary(
                "kept",
                serde_json::json!({"preservedMessages":{"uuids":["first"],"anchorUuid":"kept"}})
            ),
            // A boundary waits for the record after it, which may be its summary.
            user("next", "s", "next"),
        ),
    );
    let dir = home.home.join(".codex/sessions/2026/11/21");
    fs::create_dir_all(&dir).unwrap();
    let records = [
        serde_json::json!({"type":"session_meta","payload":{"id":"c","timestamp":"2026-11-21T10:00:00Z"}}),
        serde_json::json!({"type":"compacted","payload":{"message":"Known context.",
            "replacement_history":[{"type":"message","id":"held","role":"assistant"}]}}),
    ]
    .map(|record| format!("{record}\n"));
    fs::write(
        dir.join("rollout-2026-11-21T10-00-00-c.jsonl"),
        records.concat(),
    )
    .unwrap();
    let (mut engine, _lock) = home.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    for (session, boundaries) in [("claude-code:s", 2), ("codex:c", 1)] {
        let session = SessionId::parse(session).unwrap();
        let index = home
            .read(|reader| reader.item_index(&session))
            .expect("the session has entries");
        let found: Vec<_> = index
            .entries
            .iter()
            .filter_map(|entry| entry.compaction.as_ref())
            .collect();
        assert_eq!(found.len(), boundaries, "{session}");
        assert!(
            found.iter().all(|boundary| boundary.evicted.is_none()),
            "{found:?}"
        );
    }
}
