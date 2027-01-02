use super::*;

fn source() -> Vec<u8> {
    let mut newer = conversation("new", 2, &[("new-message", "new body")]);
    newer["current_node"] = json!("new-message");
    let mut older = conversation("old", 1, &[("old-message", "old body")]);
    older["current_node"] = json!("old-message");
    serde_json::to_vec(&vec![newer, older]).unwrap()
}

use crate::parse::Pending;
use polylogue_store::blobs::StoredChain;

/// An export stored and read as due, with its stored chain.
struct Stored {
    due: Pending,
    chain: StoredChain,
}

impl Stored {
    fn path(&self) -> &std::path::Path {
        self.due.path.as_deref().unwrap()
    }
}

fn plan(home: &ClaudeHome, bytes: &[u8]) -> (Engine, polylogue_store::ArchiveLock, Stored) {
    plan_for(home, bytes, "conversations.json", "chatgpt")
}

fn plan_for(
    home: &ClaudeHome,
    bytes: &[u8],
    file: &str,
    origin: &str,
) -> (Engine, polylogue_store::ArchiveLock, Stored) {
    let path = home.dir.path().join(file);
    fs::write(&path, bytes).unwrap();
    let (mut engine, lock) = engine(home, 16);
    let captured = engine
        .archive
        .prepare_bytes(&mut fs::File::open(&path).unwrap())
        .unwrap();
    let origin = polylogue_sources::origin::by_name(origin).unwrap();
    let due = engine
        .import_pending(&path, origin, captured, &mut ImportReport::default())
        .unwrap()
        .unwrap();
    let chain = engine
        .archive
        .stored_chain(&due.input.id, due.chain, due.stored)
        .unwrap();
    (engine, lock, Stored { due, chain })
}

fn parser(plan: &Stored) -> Box<dyn ExportParser> {
    let Some(polylogue_sources::Parse::Export(parser)) =
        plan.due
            .origin
            .open_input(plan.path(), &plan.due.input.id, plan.due.chain, true)
    else {
        panic!("native export parser missing")
    };
    parser
}

fn collect(engine: &Engine, plan: &Stored) -> Vec<ParsePart> {
    let mut steps = Vec::new();
    parse_export(
        &plan.due,
        &plan.chain,
        &mut *parser(plan),
        &engine.blobs,
        |item| {
            steps.push(item.into_parse(&plan.due));
            Ok(())
        },
    )
    .unwrap();
    for (number, step) in steps.iter().enumerate() {
        if step.failure.is_none() {
            assert_eq!(step.delivery, Some(number as u64));
            assert_eq!(step.reset, number == 0);
        }
    }
    steps
}

#[test]
fn deliveries_are_ordered_by_time_and_only_the_last_moves_the_byte_cursor() {
    let home = ClaudeHome::new();
    let raw = source();
    let (engine, _lock, plan) = plan(&home, &raw);
    let steps = collect(&engine, &plan);
    let texts: Vec<_> = steps
        .iter()
        .flat_map(|step| step.output().messages.iter().map(|row| row.message.text()))
        .collect();
    // The file holds the newer conversation first.
    assert_eq!(texts, ["old body", "new body"]);
    let (last, items) = steps.split_last().unwrap();
    for step in items {
        assert_eq!((step.start, step.parsed_upto, step.at_end), (0, 0, false));
    }
    assert_eq!((last.start, last.parsed_upto), (0, raw.len() as u64));
    assert!(last.at_end && last.failure.is_none());
}

#[test]
fn keyed_activity_includes_replaced_candidates_before_observation_clamping() {
    let home = ClaudeHome::new();
    let earlier =
        r#"{"id":"earlier","type":"user","content":"replaced","createdAt":"2026-10-07T10:00:01Z"}"#;
    let winner =
        r#"{"id":"winner","type":"user","content":"winner","createdAt":"2026-10-07T09:59:58Z"}"#;
    let final_item =
        r#"{"id":"final","type":"user","content":"final","createdAt":"2026-10-07T09:59:59Z"}"#;
    let raw = format!(
        "\u{feff} {{\"title\":\"café\",\"messages\":{{\"x\": {earlier},\"x\": {winner},\"y\": {final_item}}}}}\r\n"
    );
    let (engine, _lock, plan) = plan_for(&home, raw.as_bytes(), "room.json", "openrouter");
    let observed = polylogue_model::Timestamp::parse_rfc3339("2026-10-07T10:00:00Z").unwrap();
    let steps = collect(&engine, &plan);
    assert_eq!(steps.len(), 4);
    assert!(
        steps
            .iter()
            .all(|step| step.export_newest_at == Some(observed.unix_ms() + 1_000))
    );
    for (step, expected) in steps[1..3].iter().zip(["winner", "final"]) {
        assert_eq!(step.output().messages[0].message.text(), expected);
    }
    let mut export = parser(&plan);
    fs::remove_file(plan.path()).unwrap();
    assert_eq!(collect(&engine, &plan), steps);
    let input = plan.due.input.id.clone();
    let parsed = engine.execute_export(plan.due, &mut *export, &mut Report::default());
    assert!(
        matches!(parsed.end, crate::parse::End::Done),
        "{:?}",
        parsed.end
    );
    assert!(engine.writer.flush().unwrap().errors.is_empty());
    assert_eq!(
        home.count("SELECT stated_activity_at AS n FROM parse_state"),
        observed.unix_ms()
    );
    assert_eq!(texts(&home, "openrouter:winner"), ["winner", "final"]);
    assert!(engine.pending(&input).unwrap().is_none());
}

#[test]
fn rolled_back_otlp_candidates_still_contribute_to_the_scan_clock() {
    let home = ClaudeHome::new();
    let span = |id, nanos: &str| {
        json!({
            "traceId": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "spanId": id,
            "startTimeUnixNano": nanos,
            "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}]
        })
    };
    let wrap = |span| json!({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]});
    let rejected = wrap(span("aaaaaaaaaaaaaaaa", "9000000000"));
    let accepted = span("bbbbbbbbbbbbbbbb", "5000000000");
    let raw = format!("{rejected} false\n{}\n", wrap(accepted.clone()));
    let (engine, _lock, plan) = plan_for(&home, raw.as_bytes(), "trace.jsonl", "otel-genai");
    let steps = collect(&engine, &plan);
    assert_eq!(steps.len(), 3);
    assert!(
        steps
            .iter()
            .all(|step| step.export_newest_at == Some(9_000))
    );
    assert_eq!(steps[0].counts.unreadable.values().sum::<u64>(), 1);
    let exact = accepted.to_string();
    assert!(raw.contains(&exact));
    assert!(steps[2].at_end);
}

#[test]
fn forced_export_reread_corrects_the_clock_of_the_same_deliveries() {
    use polylogue_store::writer::{Again, Replacement};

    let home = ClaudeHome::new();
    let raw = source();
    let (engine, _lock, plan) = plan(&home, &raw);
    let writer = engine.writer();
    let due = &plan.due;
    let input = &due.input.id;
    // Model a previous scan with an incorrect activity time.
    let (mut staged, committed) =
        Replacement::of(&writer, due.input.clone(), due.chain, due.stored).unwrap();
    parse_export(
        due,
        &plan.chain,
        &mut *parser(&plan),
        &engine.blobs,
        |item| {
            let mut step = item.into_parse(due);
            step.export_newest_at = Some(500);
            staged.push(step)?;
            Ok(())
        },
    )
    .unwrap();
    staged.end().unwrap();
    committed.recv().unwrap().unwrap();
    assert!(engine.writer.flush().unwrap().errors.is_empty());
    fs::remove_file(plan.path()).unwrap();
    let clock = || home.count("SELECT stated_activity_at AS n FROM parse_state");
    let order = || home.count("SELECT observed_at AS n FROM catch_up_order");
    assert_eq!((clock(), order()), (500, 500));
    assert!(engine.pending(input).unwrap().is_none());
    let records = || home.count("SELECT used+skipped+unreadable AS n FROM parse_state");
    assert_eq!(records(), 4);
    let version = due.origin.parse_version();
    let checkpoint = || {
        writer
            .chain_rows(input, due.chain, &version, due.stored)
            .unwrap()
    };
    assert!(checkpoint().is_some());
    assert_eq!(writer.again(Again::Origin("chatgpt".into())).unwrap(), 1);
    assert!(checkpoint().is_none());
    let pending = engine.pending(input).unwrap().unwrap();
    assert!(pending.reparse);
    let parsed = engine.parse_now(pending, None);
    assert!(
        matches!(parsed.end, crate::parse::End::Done),
        "{:?}",
        parsed.end
    );
    assert_eq!((clock(), order()), (2_000, 2_000));
    assert_eq!(
        writer
            .again(Again::OriginWaiting("chatgpt".into()))
            .unwrap(),
        0
    );
    assert!(engine.pending(input).unwrap().is_none());
    assert!(checkpoint().is_some());
    assert_eq!(records(), 4);
    assert_eq!(texts(&home, "chatgpt:old"), ["old body"]);
    assert_eq!(texts(&home, "chatgpt:new"), ["new body"]);
}

#[test]
fn an_element_the_parser_cannot_read_does_not_refuse_its_siblings() {
    let home = ClaudeHome::new();
    let mut readable = conversation("readable", 1, &[("kept-message", "kept body")]);
    readable["current_node"] = json!("kept-message");
    // Nested past what the JSON reader builds into a value: the scanner still
    // splits it out by its bytes, and only this element is unreadable.
    let deep = format!(
        "{{\"id\":\"deep\",\"mapping\":{{}},\"extra\":{}{}}}",
        "[".repeat(300),
        "]".repeat(300)
    );
    let later = conversation("later", 3, &[("later-message", "later body")]);
    let raw = format!("[{},{deep},{}]", readable, later);
    let (engine, _lock, plan) = plan(&home, raw.as_bytes());
    let steps = collect(&engine, &plan);
    let texts: Vec<_> = steps
        .iter()
        .flat_map(|step| {
            step.output()
                .messages
                .iter()
                .map(|row| row.message.text())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(texts, ["kept body", "later body"]);
    let unreadable: u64 = steps
        .iter()
        .map(|step| step.counts.unreadable.values().sum::<u64>())
        .sum();
    assert_eq!(unreadable, 1);
    // The three elements and the export's end.
    assert_eq!(steps.len(), 4);
}

fn assert_refusal(step: &ParsePart) {
    assert!(step.failure.is_some() && step.reset);
    assert_eq!(step.delivery, None);
    assert_eq!((step.start, step.parsed_upto), (0, 0));
    assert!(!step.at_end);
    assert!(step.resume.is_none());
    assert!(step.output().messages.is_empty());
    assert!(step.output().sessions.is_empty());
    assert_eq!(step.counts.records, 1);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
}

#[test]
fn malformed_scan_refuses_once_without_a_checkpoint() {
    for suffix in [",", ",]", "] false"] {
        let home = ClaudeHome::new();
        let raw =
            format!("[{{\"id\":\"valid-prefix\",\"mapping\":{{}},\"current_node\":null}}{suffix}");
        let (mut engine, _lock, plan) = plan(&home, raw.as_bytes());
        let steps = collect(&engine, &plan);
        assert_eq!(steps.len(), 1);
        assert_refusal(&steps[0]);
        let mut pass = Report::default();
        let mut export = parser(&plan);
        let (path, input) = (plan.path().to_path_buf(), plan.due.input.id.clone());
        let parsed = engine.execute_export(plan.due, &mut *export, &mut pass);
        // The refusal is the export's one part: the parse ends with it
        // recorded as the chain's state.
        assert!(
            matches!(parsed.end, crate::parse::End::Done),
            "{:?}",
            parsed.end
        );
        engine.writer.flush().unwrap();
        assert_eq!(
            home.count(
                "SELECT count(*) AS n FROM parse_state WHERE failure_kind='refused' AND failure_detail IS NOT NULL AND state='failed'"
            ),
            1
        );
        assert_eq!(home.count("SELECT count(*) AS n FROM message"), 0);
        assert_eq!(home.count("SELECT parsed_length AS n FROM parse_state"), 0);
        assert_eq!(
            home.count("SELECT sum(unreadable) AS n FROM parse_state"),
            1
        );
        assert_eq!(home.count("SELECT count(*) AS n FROM parser_checkpoint"), 0);
        let reader = engine.reads.reader().unwrap();
        let report = reader.unexpected_fields(None).unwrap();
        drop(reader);
        assert_eq!(report.coverage.len(), 1);
        // The refusal is the chain's parse state (docs/archive.md), which
        // coverage names over the source's unreadable record.
        assert_eq!(
            report.coverage[0].status(),
            polylogue_store::unexpected_fields::ParseStatus::Refused
        );
        fs::remove_file(&path).unwrap();
        let (progress, stored) = {
            let reader = engine.reads.reader().unwrap();
            let progress = reader.latest_chain(&input).unwrap().unwrap();
            let stored = reader
                .stored_chain(&input, progress.chain, progress.stored)
                .unwrap();
            (progress, stored)
        };
        assert_eq!(progress.stored, raw.len() as u64);
        let mut kept = Vec::new();
        std::io::Read::read_to_end(&mut stored.reader(Arc::clone(&engine.blobs)), &mut kept)
            .unwrap();
        assert_eq!(kept, raw.as_bytes());
        let archived_counts = [
            home.count("SELECT count(*) AS n FROM inputs.revision"),
            home.count("SELECT count(*) AS n FROM inputs.blob"),
            home.count("SELECT sum(length) AS n FROM inputs.extent"),
        ];
        // Under another parser version the refusal is read again from the
        // archive's chain, with the source gone, and replaces the state.
        assert_eq!(
            polylogue_store::fixture::older_parse(&engine.archive, "chatgpt")
                .unwrap()
                .0,
            1
        );
        let again = engine.run_until_idle().unwrap();
        assert!(again.errors.is_empty(), "{again:?}");
        assert_eq!(again.bytes_stored, 0);
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(
            [
                home.count("SELECT count(*) AS n FROM inputs.revision"),
                home.count("SELECT count(*) AS n FROM inputs.blob"),
                home.count("SELECT sum(length) AS n FROM inputs.extent"),
            ],
            archived_counts
        );
        assert_eq!(home.count("SELECT parsed_length AS n FROM parse_state"), 0);
        assert_eq!(
            home.count("SELECT sum(unreadable) AS n FROM parse_state"),
            1
        );
        assert_eq!(
            home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
            1
        );
        assert_eq!(home.count("SELECT count(*) AS n FROM parser_checkpoint"), 0);
    }
}

struct ShortSuccess {
    rewind: bool,
}
impl ExportParser for ShortSuccess {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn export::Input,
        sink: &mut dyn export::ItemSink,
    ) -> Result<export::ScanStats, export::ScanError> {
        if self.rewind {
            std::io::copy(&mut *reader, &mut std::io::sink())
                .map_err(|error| export::ScanError::Input(serde_json::Error::io(error)))?;
            reader
                .rewind()
                .map_err(|error| export::ScanError::Input(serde_json::Error::io(error)))?;
        }
        let mut byte = [0];
        std::io::Read::read_exact(reader, &mut byte)
            .map_err(|error| export::ScanError::Input(serde_json::Error::io(error)))?;
        // A successful callback and staged item cannot vouch for the unscanned suffix.
        sink.push(0..1, Default::default(), b"{}")
            .map_err(export::ScanError::Callback)?;
        Ok(export::ScanStats {
            elements: 1,
            peak_element_bytes: 2,
        })
    }

    fn item(
        &mut self,
        _: &[u8],
        _: &mut polylogue_sources::document::Sink<'_>,
        _: &mut dyn export::ExportState,
    ) -> Result<(), String> {
        panic!("items from an incomplete scan must not be delivered")
    }
}

#[test]
fn successful_short_scans_cannot_complete_even_after_a_full_rewound_pass() {
    for rewind in [false, true] {
        let home = ClaudeHome::new();
        let raw = source();
        let (engine, _lock, plan) = plan(&home, &raw);
        let mut steps = Vec::new();
        let read = parse_export(
            &plan.due,
            &plan.chain,
            &mut ShortSuccess { rewind },
            &engine.blobs,
            |item| {
                steps.push(item.into_parse(&plan.due));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(read, u64::from(rewind) * raw.len() as u64 + 1);
        assert_eq!(steps.len(), 1);
        assert_refusal(&steps[0]);
    }
}

#[test]
fn trailing_whitespace_is_consumed_before_complete() {
    let home = ClaudeHome::new();
    let mut raw = source();
    raw.extend_from_slice(b" \n\t");
    let (engine, _lock, plan) = plan(&home, &raw);
    let steps = collect(&engine, &plan);
    let last = steps.last().unwrap();
    assert_eq!((last.parsed_upto, last.at_end), (raw.len() as u64, true));
}

#[cfg(feature = "faults")]
#[test]
fn changed_executable_extends_the_committed_export_prefix_without_recounting() {
    use polylogue_store::fault::{self, Action};
    let home = ClaudeHome::new();
    let path = home.dir.path().join("conversations.json");
    let raw = source();
    fs::write(&path, &raw).unwrap();
    let old_message = polylogue_model::MessageId::parse("chatgpt:old-message").unwrap();
    let old_commit = {
        let (mut engine, _lock) = engine(&home, 16);
        fault::clear();
        fault::arm("parse", &path.to_string_lossy(), Action::Panic, 1, 1);
        let report = engine.import(std::slice::from_ref(&path)).unwrap();
        fault::clear();
        assert!(report.refused.is_empty(), "{report:?}");
        assert_eq!(report.work.errors.len(), 1, "{report:?}");
        assert!(
            report.work.errors[0]
                .to_string()
                .contains("injected panic at parse"),
            "{report:?}"
        );
        assert_eq!(texts(&home, "chatgpt:old"), ["old body"]);
        assert!(texts(&home, "chatgpt:new").is_empty());
        assert_eq!(
            home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
            2
        );
        assert_eq!(home.count("SELECT parsed_length AS n FROM parse_state"), 0);
        engine
            .reads
            .reader()
            .unwrap()
            .message_commit(&old_message)
            .unwrap()
            .unwrap()
    };
    fs::remove_file(&path).unwrap();
    let (mut engine, _lock) = engine(&home, 16);
    let unchanged = engine.run_until_idle().unwrap();
    assert!(unchanged.errors.is_empty(), "{unchanged:?}");
    assert_eq!(unchanged.bytes_read, 0, "{unchanged:?}");
    assert_eq!(texts(&home, "chatgpt:old"), ["old body"]);
    assert!(texts(&home, "chatgpt:new").is_empty());
    assert_eq!(
        home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
        2
    );
    polylogue_store::fixture::older_parse(&engine.archive, "chatgpt").unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, 0, "{pass:?}");
    assert_eq!(texts(&home, "chatgpt:old"), ["old body"]);
    assert_eq!(texts(&home, "chatgpt:new"), ["new body"]);
    assert_eq!(
        home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
        4
    );
    assert_eq!(
        home.count("SELECT parsed_length AS n FROM parse_state"),
        raw.len() as i64
    );
    assert_eq!(home.count("SELECT count(*) AS n FROM inputs.extent"), 1);
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .message_commit(&old_message)
            .unwrap(),
        Some(old_commit)
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
        4
    );
}

#[test]
fn renamed_transcript_replays_the_same_deliveries_after_each_cut() {
    let home = ClaudeHome::new();
    let mut raw = Vec::new();
    let mut push = |v| {
        serde_json::to_writer(&mut raw, &v).unwrap();
        raw.push(b'\n');
    };
    push(json!({"type":"file-history-snapshot","messageId":"u255","snapshot":{}}));
    push(json!({"type":"ai-title","aiTitle":"Unresolved"}));
    for n in 0..256 {
        push(
            json!({"type":"user","uuid":format!("u{n}"),"sessionId":if n==255 {"b"} else {"a"},"message":{"role":"user","content":"start"}}),
        );
    }
    push(json!({"type":"file-history-snapshot","messageId":"u0","snapshot":{}}));
    push(json!({"type":"ai-title","sessionId":"a","aiTitle":"Explicit"}));
    let (engine, _lock, plan) = plan_for(&home, &raw, "renamed.jsonl", "claude-code");
    fs::remove_file(plan.path()).unwrap();
    let expected = collect(&engine, &plan);
    assert_eq!(
        expected
            .iter()
            .map(|p| p.output().messages.len())
            .sum::<usize>(),
        256
    );
    let mut delivered = Vec::new();
    for cut in [1, 16, 128, 257, expected.len()] {
        let mut reader = parser(&plan);
        let mut scan = ExportScan::of(&plan.due, &plan.chain, &mut *reader, &engine.blobs).unwrap();
        for n in 0..cut {
            let item = scan.next(&mut *reader).unwrap().unwrap();
            if n >= delivered.len() {
                delivered.push(item.into_parse(&plan.due));
            }
        }
        assert_eq!(delivered, &expected[..cut]);
    }
}

#[test]
fn a_new_index_uses_the_migrated_manifest_after_the_source_disappears() {
    let home = ClaudeHome::new();
    let header = json!({"record":"manifest","data":{
        "format":"polylogue-bundle","version":2,
        "query":format!("query:{}", "ab".repeat(32)), "query_text":"annotations",
        "ran_at":"2026-01-02T03:04:05.678Z",
        "read_position":{"index_instance":"archive","index":1,"inputs":2,"authored":3,"queries":4},
        "counts":polylogue_model::bundle::Counts::default(),
        "flags":{"format":"jsonl","with_blobs":false,"read":{}},
        "enabled_alternates":[],"author":"operator"
    }})
    .to_string();
    let (engine, lock, plan) =
        plan_for(&home, header.as_bytes(), "notes.jsonl", "polylogue-bundle");
    assert!(collect(&engine, &plan)[0].failure.is_some());
    fs::remove_file(plan.path()).unwrap();
    let path = engine.archive.paths().inputs_db();
    drop(engine);
    drop(lock);
    rusqlite::Connection::open(path)
        .unwrap()
        .execute_batch("ALTER TABLE chain DROP COLUMN bundle_manifest; PRAGMA user_version=2;")
        .unwrap();
    polylogue_testkit::delete_index(&home.root);
    let (reopened, _lock) = crate::import::tests::engine(&home, 16);
    let steps = collect(&reopened, &plan);
    assert!(steps.iter().all(|step| step.failure.is_none()));
    assert_eq!(steps[0].counts.used["manifest"], 1);
    assert_eq!(steps.last().unwrap().parsed_upto, header.len() as u64);
}
