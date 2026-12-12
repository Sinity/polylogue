use super::*;
use polylogue_model::BlobHash;
use polylogue_store::archive::writer::HookOriginal;
use polylogue_store::input_rows::{ObservationEffect, ObservationRow, Revision, RevisionKind};
use std::collections::BTreeMap;

const ORIGINALS: &str = include_str!("hook_originals/original-lines.ndjson");
const CARRIER: &str = concat!(
    r#"{"event_id":"local","at_ns":"1769904000123000000","event":"PreToolUse","provider":"claude-code","session_id":"blue","repo_state":{"branch":"topic"},"payload":{"tool_name":"Read"}}"#,
    "\n"
);

fn original(body: &str, ordinal: u64, second_path: bool) -> HookOriginal {
    let hash = BlobHash::of(body.as_bytes());
    let seen = ObservationEffect::Stored {
        produced: RevisionKind::Imported,
        revision: 1,
        length: body.len() as u64,
    };
    let observation = |seq, order, path: Vec<u8>| ObservationRow {
        id: format!("{seq:016x}-{order:016x}-00000000-0000-4000-8000-000000000000-{hash}"),
        machine: "old-machine".into(),
        host: None,
        path_bytes: path,
        seen,
        device: None,
        inode: None,
        size: None,
        mtime_ns: None,
        ctime_ns: None,
        polylogue_version: "0.1.0".into(),
        seen_at: seq,
        details_json: Some(r#"{"import_format":"hook-spool"}"#.into()),
        container: None,
    };
    let mut observations = vec![observation(
        42,
        ordinal,
        format!("/historical/{ordinal}.json").into_bytes(),
    )];
    if second_path {
        observations.push(observation(
            42,
            ordinal + 10,
            b"/historical/capture.json".to_vec(),
        ));
        observations.push(observation(43, ordinal, b"/historical/other.json".to_vec()));
    }
    HookOriginal {
        hash,
        original_commit: 42,
        revision: Revision {
            number: 1,
            produced: RevisionKind::Imported,
            chain: 1,
            length: body.len() as i64,
            seen_at: Some(42),
            mtime_ns: None,
            ctime_ns: None,
        },
        observations,
    }
}

fn observations(home: &ClaudeHome, id: &str) -> Vec<polylogue_model::Json> {
    home.read(|reader| {
        reader.query(
            "SELECT id, CAST(path_bytes AS TEXT) AS path, seen_at, host, commit_number
         FROM inputs.observation WHERE input=?1 ORDER BY id",
            &[polylogue_store::read::SqlValue::Text(id.into())],
        )
    })
}

fn exact_original(home: &ClaudeHome, original: &HookOriginal) -> Option<Vec<u8>> {
    let blobs = polylogue_store::paths::HomePaths::of(&home.root).blobs();
    home.read(|reader| {
        reader
            .schema_input(&original.hash.to_string(), Some(1))?
            .map(|revision| {
                reader.stored_range(&revision.input, revision.chain, 0, revision.length, &blobs)
            })
            .transpose()
    })
}

fn round_trip(reverse: bool) -> BTreeMap<String, Vec<polylogue_model::Event>> {
    let home = ClaudeHome::new();
    home.append("blue.jsonl", &user("u1", "blue", "blue transcript"));
    home.append("red.jsonl", &user("u1", "red", "red transcript"));
    let carrier = home.dir.path().join("carrier.ndjson");
    fs::write(&carrier, CARRIER).unwrap();
    let bodies: Vec<_> = ORIGINALS.split_inclusive('\n').collect();
    let mappings = || {
        bodies
            .iter()
            .enumerate()
            .map(|(i, body)| original(body, i as u64 + 1, i == 1))
    };
    let capture_position;
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        let carrier_import = engine
            .import_with_options(
                &[carrier],
                &ImportOptions {
                    origin: Some("hook-spool".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(carrier_import.refused.is_empty(), "{carrier_import:?}");
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let writer = engine.writer();
        let bytes = writer.bytes();
        for body in &bodies {
            bytes
                .put(engine.archive.prepare_bytes(body.as_bytes()).unwrap())
                .unwrap();
        }

        // Removing a mapping while retaining its exact blob defeats normal
        // resolution. This fixture starts in that state.
        for original in mappings() {
            assert_eq!(exact_original(&home, &original), None);
        }
        let sender = writer.archive();
        let missing = original("missing bytes\n", 7, false);
        assert!(
            sender
                .restore_hook_originals(vec![mappings().next().unwrap(), missing])
                .is_err()
        );
        assert_eq!(exact_original(&home, &mappings().next().unwrap()), None);

        #[cfg(feature = "faults")]
        if !reverse {
            use polylogue_store::fault::{self, Action};
            fault::arm("write.archive_commit", "", Action::Fail, 0, 1);
            let failed = sender.restore_hook_originals(mappings().collect());
            fault::clear();
            assert!(failed.is_err());
            for original in mappings() {
                assert_eq!(exact_original(&home, &original), None);
            }
        }

        let mut admit: Vec<_> = mappings().collect();
        if reverse {
            admit.reverse();
            for original in &mut admit {
                original.observations.reverse();
            }
        }
        let restored = sender.restore_hook_originals(admit).unwrap();
        assert!(
            restored
                .outcome
                .iter()
                .all(|row| !row.already_stored && row.bytes_written == 0)
        );
        capture_position = restored.position;
        // Close after durable capture and before requesting the parse pass.
    }
    let (mut engine, _lock) = home.engine(64 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    for (body, original) in bodies.iter().zip(mappings()) {
        assert_eq!(
            exact_original(&home, &original).as_deref(),
            Some(body.as_bytes())
        );
    }
    let red = mappings().nth(1).unwrap();
    let id = red.hash.to_string();
    let sightings = observations(&home, &id);
    assert_eq!(sightings.len(), 3);
    for (row, original) in sightings.iter().zip(&red.observations) {
        assert_eq!(row["id"], original.id);
        assert_eq!(
            row["path"],
            std::str::from_utf8(&original.path_bytes).unwrap()
        );
        assert_eq!(row["seen_at"], original.seen_at);
        assert!(row["host"].is_null());
        assert_eq!(
            row["commit_number"],
            capture_position.inputs - u64::from(original.seen_at == 42),
        );
    }
    let captured = &red.observations[1];
    let read_revision = home
        .read(|reader| reader.schema_input(&id, Some(1)))
        .unwrap();
    assert_eq!(read_revision.path, "/historical/capture.json");
    let parsed_from = home.read(|reader| {
        reader.query(
            "SELECT DISTINCT occurrence ->> '$.observation' AS observation,
                             occurrence ->> '$.observed_at' AS seen_at
             FROM field_shape_occurrence o JOIN input_key k ON k.pk=o.input_pk
             WHERE k.id=?1",
            &[polylogue_store::read::SqlValue::Text(id.clone())],
        )
    });
    assert_eq!(
        parsed_from,
        vec![serde_json::json!({"observation":captured.id,"seen_at":captured.seen_at})]
    );
    let sender = engine.writer();
    let repeated = sender
        .archive()
        .restore_hook_originals(mappings().collect())
        .unwrap();
    assert_eq!(repeated.position.inputs, capture_position.inputs);
    assert!(repeated.outcome.iter().all(|row| row.already_stored));
    let mut duplicate = mappings().nth(1).unwrap();
    duplicate.observations[2] = duplicate.observations[0].clone();
    assert!(duplicate.validate().is_err());
    assert!(
        sender
            .archive()
            .restore_hook_originals(vec![duplicate])
            .is_err()
    );
    let mut conflicting = red;
    conflicting.observations[0].path_bytes = b"/historical/mismatch.json".to_vec();
    assert!(
        sender
            .archive()
            .restore_hook_originals(vec![conflicting])
            .is_err()
    );
    assert_eq!(observations(&home, &id), sightings);

    let events: BTreeMap<_, _> = ["blue", "red"]
        .into_iter()
        .map(|session| {
            let id = SessionId::parse(&format!("claude-code:{session}")).unwrap();
            (session.to_string(), home.read(|reader| reader.events(&id)))
        })
        .collect();
    let blue = &events["blue"];
    assert_eq!(blue.len(), 1);
    let red = &events["red"];
    assert_eq!(red.len(), 2);
    let mut ids: Vec<_> = red
        .iter()
        .map(|event| event.data["event_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, ["later", "local"]);
    for event in blue.iter().chain(red) {
        assert_eq!(event.kind, "hook_pre_tool_use");
        assert_eq!(event.at.unwrap().unix_ms(), 1_769_904_000_123);
        assert_eq!(event.data["repo_state"]["branch"], "topic");
    }
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM event_parse p WHERE p.kind='hook_pre_tool_use'
             AND NOT EXISTS (SELECT 1 FROM event e WHERE e.statement_pk=p.pk)"
        ),
        2
    );
    assert_eq!(home.count("SELECT sum(p.unreadable) AS n FROM parse_state p JOIN input_key k ON k.pk=p.input_pk WHERE k.origin='hook-spool'"), 2);
    events
}

#[test]
fn historical_hook_originals_use_normal_byte_reads_and_catch_up() {
    assert_eq!(round_trip(false), round_trip(true));
}

#[test]
fn historical_hook_originals_without_invocation_id_have_distinct_statements() {
    let home = ClaudeHome::new();
    home.append("red.jsonl", &user("u1", "red", "red transcript"));
    let old = concat!(
        r#"{"event_type":"Stop","provider":"claude-code","session_id":"red","timestamp":"2026-02-01T00:00:00.123Z","payload":{"reason":"done"}}"#,
        "\n"
    );
    let normalized = concat!(
        r#"{"at_ns":"1769904000123000000","event":"Stop","provider":"claude-code","session_id":"red","payload":{"reason":"done"}}"#,
        "\n"
    );
    let carrier = home.dir.path().join("derived.ndjson");
    fs::write(&carrier, normalized).unwrap();
    let (mut engine, _lock) = home.engine(64 << 20);
    engine
        .import_with_options(
            &[carrier],
            &ImportOptions {
                origin: Some("hook-spool".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let writer = engine.writer();
    writer
        .bytes()
        .put(engine.archive.prepare_bytes(old.as_bytes()).unwrap())
        .unwrap();
    writer
        .archive()
        .restore_hook_originals(vec![original(old, 1, false)])
        .unwrap();
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let red = SessionId::parse("claude-code:red").unwrap();
    let events = home.read(|reader| reader.events(&red));
    assert_eq!(events.len(), 2);
    assert!(events.iter().all(|event| event.kind == "hook_stop"
        && event.at.unwrap().unix_ms() == 1_769_904_000_123
        && event.data["reason"] == "done"));
    assert_eq!(
        events
            .iter()
            .filter(|event| event.data.get("at_ns").is_some())
            .count(),
        1
    );
}

#[test]
fn historical_hook_compaction_preserves_occurrences_and_unreplaced_carrier_records() {
    use polylogue_store::archive::writer::{HookCarrierSelection, HookCompaction};

    let home = ClaudeHome::new();
    home.append("red.jsonl", &user("u1", "red", "red transcript"));
    home.append("blue.jsonl", &user("u1", "blue", "blue transcript"));

    // Separately recorded equal observations, including an exact repeated
    // line and two observations within one millisecond.
    let stop = |timestamp: &str| {
        format!(
            "{{\"event_type\":\"Stop\",\"provider\":\"claude-code\",\"session_id\":\"red\",\"timestamp\":\"{timestamp}\",\"payload\":{{\"event_id\":\"payload-value\",\"reason\":\"done\"}}}}\n"
        )
    };
    let first = stop("2026-02-01T00:00:00.000100Z");
    let second = stop("2026-02-01T00:00:00.000200Z");
    let repaired = r#"{"event":"PreToolUse","provider":2,"session_id":"red","event_id":"repaired","payload":{"tool_name":"Read"}}"#;
    let red_keyed = r#"{"event_type":"PostToolUse","provider":"claude-code","session_id":"red","event_id":"reused","payload":{"tool_name":"Edit"}}"#;
    let red_alternate = r#"{"event_type":"PostToolUse","provider":"claude-code","session_id":"red","event_id":"reused","payload":{"tool_name":"Write"}}"#;
    let blue_keyed = r#"{"event_type":"PostToolUse","provider":"claude-code","session_id":"blue","event_id":"reused","payload":{"tool_name":"Read"}}"#;
    let original_a = format!("{first}{first}{second}{repaired}\n{red_keyed}\n");
    let original_b = format!("{red_alternate}\n{blue_keyed}\n");

    // This carrier corresponds to first-wins on provider plus ID and on
    // identical normalized unkeyed records. The repaired line still has a
    // carrier-only interpretation, so it sits outside the excluded ranges.
    let converted = |ns: &str| {
        format!(
            "{{\"at_ns\":\"{ns}\",\"event\":\"Stop\",\"provider\":\"claude-code\",\"session_id\":\"red\",\"payload\":{{\"event_id\":\"payload-value\",\"reason\":\"done\"}}}}\n"
        )
    };
    let converted_a = converted("1769904000000100000");
    let converted_b = converted("1769904000000200000");
    let repaired_carrier = concat!(
        r#"{"event_id":"repaired","event":"PreToolUse","provider":"claude-code","session_id":"red","payload":{"tool_name":"Read"}}"#,
        "\n",
    );
    let keyed_carrier = concat!(
        r#"{"event_id":"reused","event":"PostToolUse","provider":"claude-code","session_id":"red","payload":{"tool_name":"Edit"}}"#,
        "\n",
    );
    let prefix = format!("{converted_a}{converted_b}");
    let carrier = format!("{prefix}{repaired_carrier}{keyed_carrier}");
    let path = home.dir.path().join("converted.ndjson");
    fs::write(&path, &carrier).unwrap();
    let hash = BlobHash::of(carrier.as_bytes());
    let discarded = [
        [0, prefix.len() as u64],
        [
            (prefix.len() + repaired_carrier.len()) as u64,
            carrier.len() as u64,
        ],
    ];
    let red = SessionId::parse("claude-code:red").unwrap();
    let blue = SessionId::parse("claude-code:blue").unwrap();
    let cut;
    let proposal = |ranges: Vec<[u64; 2]>| {
        let mut rows = vec![
            original(&original_a, 1, true),
            original(&original_b, 2, false),
        ];
        rows.sort_by_key(|row| row.hash);
        HookCompaction {
            original_count: rows.len(),
            originals: Box::new(rows.into_iter().map(Ok)),
            carriers: vec![HookCarrierSelection {
                input: hash,
                excluded_ranges: ranges,
            }],
        }
    };
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine
            .import_with_options(
                &[path],
                &ImportOptions {
                    origin: Some("hook-spool".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let prior = home.read(|reader| reader.events(&red));
        assert_eq!(
            prior.len(),
            3,
            "the producer's payload ID is not two carrier IDs on the old cut"
        );
        assert!(home.read(|reader| reader.events(&blue)).is_empty());

        let writer = engine.writer();
        for body in [&original_a, &original_b] {
            writer
                .bytes()
                .put(engine.archive.prepare_bytes(body.as_bytes()).unwrap())
                .unwrap();
        }
        let sender = writer.archive();
        let malformed = sender.replace_hook_compaction(proposal(vec![[1, prefix.len() as u64]]));
        assert!(malformed.is_err());
        assert_eq!(home.read(|reader| reader.events(&red)), prior);
        assert_eq!(exact_original(&home, &original(&original_a, 1, true)), None);
        let mut incomplete = proposal(discarded.to_vec());
        incomplete.original_count += 1;
        assert!(sender.replace_hook_compaction(incomplete).is_err());
        assert_eq!(exact_original(&home, &original(&original_a, 1, true)), None);

        #[cfg(feature = "faults")]
        {
            use polylogue_store::fault::{self, Action};
            fault::arm("write.archive_commit", "", Action::Fail, 0, 1);
            let failed = sender.replace_hook_compaction(proposal(discarded.to_vec()));
            fault::clear();
            assert!(failed.is_err());
            assert_eq!(exact_original(&home, &original(&original_a, 1, true)), None);
            assert_eq!(
                home.count("SELECT count(*) AS n FROM inputs.hook_carrier_selection"),
                0
            );
        }

        let receipt = sender
            .replace_hook_compaction(proposal(discarded.to_vec()))
            .unwrap();
        cut = receipt.position.inputs;
        assert_eq!(receipt.outcome.originals_restored, 2);
        assert_eq!(receipt.outcome.originals_selected, 2);
        assert_eq!(receipt.outcome.carriers_selected, 1);
        // Close immediately after committing the capture, before asking
        // catch-up to retract the old carrier statements.
    }

    let after;
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let red_events = home.read(|reader| reader.events(&red));
        let blue_events = home.read(|reader| reader.events(&blue));
        assert_eq!(red_events.len(), 5);
        assert_eq!(blue_events.len(), 1);
        assert_eq!(blue_events[0].data["tool_name"], "Read");
        let mut times: Vec<_> = red_events
            .iter()
            .filter(|e| e.kind == "hook_stop")
            .map(|e| (e.at.unwrap().unix_ns(), e.data.get("at_ns").is_some()))
            .collect();
        times.sort_unstable();
        assert_eq!(
            times,
            [
                (1769904000000100000, false),
                (1769904000000100000, false),
                (1769904000000200000, false)
            ]
        );
        assert_eq!(
            red_events
                .iter()
                .filter(|e| e.data["event_id"] == "repaired")
                .count(),
            1
        );
        assert_eq!(
            red_events
                .iter()
                .filter(|e| e.data["event_id"] == "reused")
                .count(),
            1
        );
        assert_eq!(
            home.count(
                "SELECT count(*) AS n FROM event_parse p WHERE p.kind='hook_post_tool_use'
                 AND NOT EXISTS (SELECT 1 FROM event e WHERE e.statement_pk=p.pk)"
            ),
            1
        );
        for (body, row) in [
            (&original_a, original(&original_a, 1, true)),
            (&original_b, original(&original_b, 2, false)),
        ] {
            assert_eq!(
                exact_original(&home, &row).as_deref(),
                Some(body.as_bytes())
            );
        }
        let blobs = engine.archive.blobs().unwrap();
        assert_eq!(
            home.read(|reader| reader.stored_range(
                &hash.to_string(),
                1,
                0,
                carrier.len() as u64,
                &blobs
            )),
            carrier.as_bytes()
        );
        let replay = engine
            .writer()
            .archive()
            .replace_hook_compaction(proposal(discarded.to_vec()))
            .unwrap();
        assert_eq!(replay.position.inputs, cut);
        assert_eq!(replay.outcome, Default::default());
        assert!(
            engine
                .writer()
                .archive()
                .replace_hook_compaction(proposal(vec![[0, carrier.len() as u64]]))
                .is_err()
        );
        let later = home.dir.path().join("later.json");
        fs::write(&later, &carrier).unwrap();
        let imported = engine
            .import_with_options(
                &[later],
                &ImportOptions {
                    origin: Some("hook-spool".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(imported.readable, polylogue_engine::Readable::Now);
        assert_eq!(home.read(|reader| reader.events(&red)), red_events);
        // Byte ranges and values from the ordinary event reader, including
        // which statement won, must agree with a fresh index.
        after = (red_events, blue_events);
    }
    delete_index(&home.root);
    let (mut engine, _lock) = home.engine(64 << 20);
    let rebuilt = engine.run_until_idle().unwrap();
    assert!(rebuilt.errors.is_empty(), "{rebuilt:?}");
    assert_eq!(
        after,
        (
            home.read(|reader| reader.events(&red)),
            home.read(|reader| reader.events(&blue))
        )
    );
}
