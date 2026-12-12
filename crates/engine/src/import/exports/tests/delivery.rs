use super::*;
use polylogue_model::batch::{ExportCursor, ExportDelivery, ExportDeliverySource};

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
    let captured =
        StagedImport::stream(&engine.archive, &mut fs::File::open(&path).unwrap()).unwrap();
    let origin = polylogue_sources::origin::by_name(origin).unwrap();
    let due = engine
        .import_pending(&path, origin, captured, None, &mut ImportReport::default())
        .unwrap()
        .unwrap();
    let chain = engine
        .archive
        .stored_chain(&due.input.id, due.chain, due.stored)
        .unwrap();
    (engine, lock, Stored { due, chain })
}

fn parser(plan: &Stored) -> Box<dyn ExportParser> {
    let Some(polylogue_sources::Parse::Export(parser)) = (plan.due.origin.open)(plan.path()) else {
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
            let (mut step, cursor) = item.into_parse(&plan.due)?;
            step.prepare();
            steps.push(step);
            Ok(cursor)
        },
    )
    .unwrap();
    steps
}

#[test]
fn delivery_order_keeps_nonmonotone_physical_item_ranges() {
    let home = ClaudeHome::new();
    let raw = source();
    let (engine, _lock, plan) = plan(&home, &raw);
    let steps = collect(&engine, &plan);
    let mut cursor: Option<ExportCursor> = None;
    let mut positions = Vec::new();
    let mut texts = Vec::new();
    let mut items = 0;
    for (ordinal, step) in steps.iter().enumerate() {
        step.validate_export().unwrap();
        let delivery = step.delivery.unwrap();
        assert_eq!(delivery.ordinal, ordinal as u64);
        cursor = Some(match cursor {
            None => ExportCursor::from_first(&delivery).unwrap(),
            Some(cursor) => cursor.advance(&delivery).unwrap(),
        });
        match delivery.source {
            ExportDeliverySource::ContainerHeader => {
                assert_eq!(ordinal, 0);
                assert_eq!((step.start, step.parsed_upto), (0, 0));
            }
            ExportDeliverySource::Item { start, end } => {
                let value: serde_json::Value =
                    serde_json::from_slice(&raw[start as usize..end as usize]).unwrap();
                assert!(value["mapping"].is_object());
                assert_eq!((step.start, step.parsed_upto), (0, 0));
                positions.push(start);
                texts.extend(
                    step.complete_output()
                        .unwrap()
                        .messages
                        .iter()
                        .map(|row| row.message.text()),
                );
                items += 1;
            }
            ExportDeliverySource::Complete {
                length,
                item_count,
                delivery_count,
            } => {
                assert_eq!(ordinal, steps.len() - 1);
                assert_eq!(length, raw.len() as u64);
                assert_eq!(item_count, items);
                assert_eq!(delivery_count, ordinal as u64);
                assert_eq!(step.parsed_upto, raw.len() as u64);
                assert!(step.at_end);
                assert!(step.failure.is_none());
            }
        }
    }
    assert_eq!(items, 2);
    assert!(positions.windows(2).any(|pair| pair[0] > pair[1]));
    assert_eq!(texts, ["old body", "new body"]);
    assert_ne!(cursor.unwrap().prefix_hash, ExportDelivery::seed());
}

#[test]
fn interrupted_delivery_delivers_the_same_sealed_prefix_again_from_archived_bytes() {
    let home = ClaudeHome::new();
    let raw = source();
    let (engine, _lock, plan) = plan(&home, &raw);
    let mut prefix = Vec::new();
    let mut first_item = true;
    let result = parse_export(
        &plan.due,
        &plan.chain,
        &mut *parser(&plan),
        &engine.blobs,
        |item| {
            let (mut step, cursor) = item.into_parse(&plan.due)?;
            step.prepare();
            let delivery = step.delivery.unwrap();
            if matches!(delivery.source, ExportDeliverySource::Item { .. }) {
                if !first_item {
                    return Err(std::io::Error::other("synthetic interrupted callback").into());
                }
                first_item = false;
            }
            prefix.push(delivery);
            Ok(cursor)
        },
    );
    let Err(error) = result else {
        panic!("the interrupted callback did not stop the parse");
    };
    assert!(
        error.to_string().contains("synthetic interrupted callback"),
        "{error}"
    );
    assert_eq!(
        prefix
            .iter()
            .filter(|delivery| matches!(delivery.source, ExportDeliverySource::Item { .. }))
            .count(),
        1
    );
    assert!(
        prefix
            .iter()
            .all(|delivery| !matches!(delivery.source, ExportDeliverySource::Complete { .. }))
    );
    fs::remove_file(plan.path()).unwrap();
    let again = collect(&engine, &plan);
    let deliveries: Vec<_> = again.iter().map(|step| step.delivery.unwrap()).collect();
    assert_eq!(&deliveries[..prefix.len()], prefix.as_slice());
    assert!(matches!(
        deliveries.last().unwrap().source,
        ExportDeliverySource::Complete { item_count: 2, .. }
    ));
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
    let observed: polylogue_model::Timestamp = "2026-10-07T10:00:00Z".parse().unwrap();
    let steps = collect(&engine, &plan);
    assert_eq!(steps.len(), 4);
    assert!(
        steps
            .iter()
            .all(|step| step.export_newest_at == Some(observed.unix_ms() + 1_000))
    );
    assert_eq!(
        steps.last().unwrap().delivery.unwrap().source,
        ExportDeliverySource::Complete {
            length: raw.len() as u64,
            item_count: 2,
            delivery_count: 3
        }
    );
    for (step, expected) in steps[1..3].iter().zip([winner, final_item]) {
        step.validate_export().unwrap();
        let delivery = step.delivery.unwrap();
        let start = raw.find(expected).unwrap();
        let end = start + expected.len();
        assert_eq!(
            delivery.source,
            ExportDeliverySource::Item {
                start: start as u64,
                end: end as u64
            }
        );
        assert_eq!(
            plan.chain
                .read_range(&engine.blobs, start as u64, end as u64)
                .unwrap(),
            expected.as_bytes()
        );
        let mut shifted = delivery;
        shifted.source = ExportDeliverySource::Item {
            start: start as u64 + 1,
            end: end as u64 + 1,
        };
        assert!(shifted.validate().is_err());
    }
    let mut export = parser(&plan);
    fs::remove_file(plan.path()).unwrap();
    let replayed = collect(&engine, &plan);
    assert_eq!(
        replayed
            .iter()
            .map(|step| step.delivery)
            .collect::<Vec<_>>(),
        steps.iter().map(|step| step.delivery).collect::<Vec<_>>()
    );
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
    let start = raw.find(&exact).unwrap() as u64;
    assert_eq!(
        steps[1].delivery.unwrap().source,
        ExportDeliverySource::Item {
            start,
            end: start + exact.len() as u64
        }
    );
    assert!(matches!(
        steps[2].delivery.unwrap().source,
        ExportDeliverySource::Complete {
            item_count: 1,
            delivery_count: 2,
            ..
        }
    ));
}

#[test]
fn forced_export_reread_corrects_the_clock_with_identical_callbacks() {
    use polylogue_store::writer::{Again, Replacement};

    let home = ClaudeHome::new();
    let raw = source();
    let (engine, _lock, plan) = plan(&home, &raw);
    let writer = engine.writer();
    let due = &plan.due;
    let input = &due.input.id;
    // Model a previous scan with an incorrect activity time. The clock
    // isn't part of the callback seal, so the entire prefix will match.
    let (mut staged, committed) =
        Replacement::of(&writer, due.input.clone(), due.chain, due.stored).unwrap();
    parse_export(
        due,
        &plan.chain,
        &mut *parser(&plan),
        &engine.blobs,
        |item| {
            let (mut step, cursor) = item.into_parse(due)?;
            step.export_newest_at = Some(500);
            staged.part(step)?;
            Ok(cursor)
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
            step.complete_output()
                .unwrap()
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
    assert!(matches!(
        steps.last().unwrap().delivery.unwrap().source,
        ExportDeliverySource::Complete { item_count: 3, .. }
    ));
}

fn assert_refusal(step: &ParsePart) {
    assert!(matches!(
        step.delivery.unwrap().source,
        ExportDeliverySource::ContainerHeader
    ));
    step.validate_export().unwrap();
    assert_eq!((step.start, step.parsed_upto), (0, 0));
    assert!(!step.at_end);
    assert!(step.resume.is_none());
    assert!(step.complete_output().unwrap().messages.is_empty());
    assert!(step.complete_output().unwrap().sessions.is_empty());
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
        assert_eq!(
            home.count("SELECT count(*) AS n FROM parse_state WHERE parser_state IS NOT NULL"),
            0
        );
        assert_eq!(
            home.count("SELECT count(*) AS n FROM field_shape_parse WHERE json_extract(state,'$.refused_export')=1 AND json_extract(state,'$.export_cursor') IS NULL AND json_extract(state,'$.refused')=1 AND json_extract(state,'$.last.covered.source.kind')='container_header'"),
            1
        );
        let wire = engine
            .reads
            .reader()
            .unwrap()
            .wire_shapes(polylogue_store::wire_shapes::Scope::current(None))
            .unwrap();
        assert_eq!(wire.coverage.len(), 1);
        // The refusal is the chain's parse state (docs/archive.md), which
        // coverage names over the source's unreadable record.
        assert_eq!(
            wire.coverage[0].status(),
            polylogue_store::wire_shapes::ParseStatus::Refused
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
        assert_eq!(
            home.count("SELECT count(*) AS n FROM parse_state WHERE parser_state IS NOT NULL"),
            0
        );
        assert_eq!(
            home.count("SELECT count(*) AS n FROM field_shape_parse WHERE json_extract(state,'$.refused_export')=1 AND json_extract(state,'$.export_cursor') IS NULL AND json_extract(state,'$.refused')=1 AND json_extract(state,'$.last.covered.source.kind')='container_header'"),
            1
        );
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
                let (mut step, cursor) = item.into_parse(&plan.due)?;
                step.prepare();
                steps.push(step);
                Ok(cursor)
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
    assert!(matches!(steps.last().unwrap().delivery.unwrap().source,
        ExportDeliverySource::Complete { length, .. } if length == raw.len() as u64));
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
