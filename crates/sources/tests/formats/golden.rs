//! Golden cases: `examples/sources/<origin>/<case>/` holds an input file
//! (`input.jsonl`, `input.json`), the path it would have under the home
//! directory (`path`), and the hand-written facts the parse must give
//! (`facts.json`, checked in `facts.rs`). A parser bug is fixed by adding
//! its input as a case.

use polylogue_sources::origin::{OriginSpec, Support, by_name};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sources")
}

pub(super) fn cases() -> Vec<(String, PathBuf)> {
    let mut cases = Vec::new();
    for origin in fs::read_dir(examples()).expect("examples/sources exists") {
        let origin = origin.unwrap().path();
        let name = origin.file_name().unwrap().to_str().unwrap().to_owned();
        if by_name(&name).is_some_and(|origin| origin.support == Support::Kept) {
            continue;
        }
        for case in fs::read_dir(&origin).unwrap() {
            cases.push((name.clone(), case.unwrap().path()));
        }
    }
    cases.sort();
    cases
}

pub(super) fn parse_case(origin: &str, dir: &Path) -> Result<polylogue_sources::ParseStep, String> {
    let spec = by_name(origin).ok_or_else(|| format!("unknown origin {origin}"))?;
    let path = fs::read_to_string(dir.join("path")).map_err(|e| format!("path: {e}"))?;
    let path = Path::new(path.trim());
    let input = source_bytes(dir)?;
    let head = polylogue_sources::document::Head::new(&input[..input.len().min(64)]);
    let mut probe = std::io::Cursor::new(input.as_slice());
    let recognized = spec
        .recognizes_input(path, &head, &mut probe)
        .map_err(|error| format!("recognition: {error}"))?;
    if let Some(files) = &spec.described_files {
        use polylogue_sources::origin::Claim;
        if recognized {
            return Err("a described file must not be recognized alone".into());
        }
        let check_pair = || -> std::io::Result<()> {
            let root = tempfile::tempdir()?;
            let description = root.path().join(path);
            let record = (files.described)(&description).expect("fixture path names a description");
            fs::create_dir_all(description.parent().unwrap())?;
            fs::write(&description, &input)?;
            assert!(matches!(spec.claims(&description)?, Claim::Withheld(_)));
            fs::copy(dir.join(record.file_name().unwrap()), &record)?;
            assert_eq!(spec.claims(&description)?, Claim::Taken);
            assert_eq!(spec.claims(&record)?, Claim::Taken);
            Ok(())
        };
        check_pair().map_err(|error| format!("description: {error}"))?;
    } else if spec.arrival == polylogue_sources::Arrival::Receiver {
        // An in-process receiver has no file discovery rule.
        if recognized {
            return Err(format!(
                "{origin} unexpectedly recognizes {}",
                path.display()
            ));
        }
    } else if !recognized {
        return Err(format!("{} does not recognize {}", origin, path.display()));
    }
    let mut parser = (spec.open)(path).ok_or("origin does not open this path")?;
    let step = super::support::array_fixture::parse(&mut parser, &input)?;
    if step.consumed != input.len() as u64 {
        return Err(format!(
            "consumed {} of {} bytes",
            step.consumed,
            input.len()
        ));
    }
    Ok(step)
}

pub(super) fn source_bytes(dir: &Path) -> Result<Vec<u8>, String> {
    let input_file = fs::read_dir(dir)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.file_stem().is_some_and(|stem| stem == "input"))
        .ok_or("no input.* file")?;
    fs::read(input_file).map_err(|error| format!("input: {error}"))
}

#[test]
fn tool_results_without_a_status_keep_the_body_and_an_unknown_outcome() {
    use super::support::{blocks, jsonl, parse};
    use serde_json::json;

    let grok = jsonl(&[
        json!({"type":"user","content":"Read a file."}),
        json!({"type":"tool_result","tool_call_id":"grok-call","content":"Grok result."}),
    ]);
    let openai = serde_json::to_vec(&json!([
        {"role":"user","content":"Read a file."},
        {"role":"tool","tool_call_id":"openai-call","content":"OpenAI result."}
    ]))
    .unwrap();
    let tool_message = json!([
        {"role":"tool","parts":[{
            "type":"tool_call_response","id":"otel-call","response":"OTel result."
        }]}
    ]);
    let otel = serde_json::to_vec(&json!({
        "resourceSpans":[{"scopeSpans":[{"spans":[{
            "traceId":"4bf92f3577b34da6a3ce929d0e0e4736",
            "spanId":"b7ad6b7169203331",
            "name":"chat synthetic",
            "startTimeUnixNano":"1735689601000000000",
            "attributes":[
                {"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
                {"key":"gen_ai.conversation.id","value":{"stringValue":"synthetic"}},
                {"key":"gen_ai.input.messages","value":{"stringValue":tool_message.to_string()}}
            ]
        }]}]}]
    }))
    .unwrap();
    for (origin, path, bytes, call, output) in [
        (
            "grok-cli",
            ".grok/sessions/%2Fwork%2Fproject/synthetic/chat_history.jsonl",
            grok,
            "grok-call",
            "Grok result.",
        ),
        (
            "openai-chat",
            "chat.json",
            openai,
            "openai-call",
            "OpenAI result.",
        ),
        (
            "otel-genai",
            "Downloads/otel/trace.json",
            otel,
            "otel-call",
            "OTel result.",
        ),
    ] {
        let parsed = parse(origin, path, &bytes);
        let results = blocks(&parsed)
            .into_iter()
            .filter(|block| block["type"] == "tool_result")
            .collect::<Vec<_>>();
        let mut expected = json!({
            "type":"tool_result",
            "call_id":call,
            "outcome":{"kind":"unknown","reason":"status_field_unreadable"},
            "output":output,
        });
        if origin == "grok-cli" {
            // Its terminal log, if it has one, is named by the call.
            expected["output_file"] =
                json!({"session":"grok-cli:synthetic","name":"grok-call.log"});
        }
        assert_eq!(results, [&expected], "{origin}");
    }
}

#[test]
fn gemini_cli_reads_string_and_structured_content_parts_in_order() {
    use super::support::{message, parse};
    use serde_json::json;

    let input = serde_json::to_vec(&json!({
        "sessionId":"synthetic-gemini",
        "messages":[
            {"id":"plain","type":"user","content":["first", "second"]},
            {"id":"parts","type":"gemini","content":[{"text":"structured"}, "then plain",
                {"text":"structured again"}]}
        ]
    }))
    .unwrap();
    let parsed = parse(
        "gemini-cli",
        ".gemini/tmp/synthetic/chats/session-test.json",
        &input,
    );
    assert_eq!(
        message(&parsed, ":plain")["blocks"],
        json!([
            {"type":"text","text":"first\nsecond"}
        ])
    );
    assert_eq!(
        message(&parsed, ":parts")["blocks"],
        json!([
            {"type":"text","text":"structured\nthen plain\nstructured again"}
        ])
    );
    assert_eq!(parsed["counts"]["unread_fields"], json!({}));
}

/// Objects with their keys in sorted order, however serde_json is built.
fn sorted(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            serde_json::Value::Object(entries.into_iter().map(|(k, v)| (k, sorted(v))).collect())
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sorted).collect())
        }
        other => other,
    }
}

fn browser_file_outcome(origin: &OriginSpec, case: &Path) -> Value {
    use polylogue_sources::{browser_file, document::Head};

    assert_eq!(origin.name, browser_file::ORIGIN);
    let path = fs::read_to_string(case.join("path")).unwrap();
    let path = Path::new(path.trim());
    let bytes = source_bytes(case).unwrap();
    let head = Head::new(&bytes[..bytes.len().min(64)]);
    assert!(
        origin
            .recognizes_input(path, &head, &mut std::io::Cursor::new(&bytes))
            .unwrap(),
        "{} does not recognize {}",
        origin.name,
        path.display()
    );
    let verified = browser_file::verify(bytes.as_slice()).unwrap();
    let available =
        browser_file::has_body(bytes.as_slice(), verified.body_offset, &verified.body).unwrap();
    let output = json!({
        "result": verified.result,
        "body_offset": verified.body_offset,
        "body_length": verified.body.length,
        "body_digest": verified.body.digest,
        "attachment_hex": available.then(|| hex::encode(&bytes[verified.body_offset as usize..])),
    });
    let expected: Value =
        serde_json::from_slice(&fs::read(case.join("facts.json")).unwrap()).unwrap();
    assert_eq!(output, expected, "{}", case.display());
    output
}

#[test]
fn browser_file_receipts_name_the_observation_and_native_slot() {
    use polylogue_model::capture_log::Slot;
    use polylogue_sources::{browser_capture, browser_file};

    let observation = examples().join("browser-capture/observation");
    let input = source_bytes(&observation).unwrap();
    let step = parse_case(browser_capture::ORIGIN, &observation).unwrap();
    let event = &step
        .output
        .events
        .iter()
        .find(|row| row.event.kind == "browser_capture")
        .unwrap()
        .event;
    let (start, end) = event.range.unwrap();
    let listed = browser_capture::files(&input[start as usize..end as usize]).unwrap();
    let slot: Slot = serde_json::from_value(listed["files"][0]["slot"].clone()).unwrap();
    assert_eq!(event.data["slots"].as_array().unwrap().len(), 1);
    assert_eq!(event.data["slots"][0]["slot"], listed["files"][0]["slot"]);
    assert!(step.output.blobs.is_empty());

    for name in ["held", "empty", "refused"] {
        let bytes = source_bytes(&examples().join("browser-file").join(name)).unwrap();
        let outcome = browser_file::verify(bytes.as_slice()).unwrap().result;
        let receipt = outcome.receipt;
        assert_eq!(event.data["provider"], receipt.provider);
        assert_eq!(event.data["conversation"], receipt.conversation);
        assert_eq!(event.data["observation_id"], receipt.observation_id);
        assert_eq!(event.data["digest"], receipt.digest);
        assert_eq!(event.data["provenance"]["scope"], json!(outcome.scope));
        assert_eq!((start, end), (receipt.start, receipt.end));
        assert_eq!(
            browser_capture::capture_log_path(&receipt.provider, &receipt.conversation),
            receipt.input
        );
        assert_eq!(slot, outcome.slot);
    }
}

/// No items is a real scan outcome. It must not be confused with trying
/// to start without a scan, or with an input that lacks a required field.
#[test]
fn empty_exports_account_for_their_header_once() {
    for (origin, path, input, missing, sessions, skipped, unreadable) in [
        (
            "openai-chat",
            "chat.json",
            "[]",
            "chat metadata not scanned",
            1,
            0,
            0,
        ),
        (
            "openrouter",
            "OpenRouter Chat 2026-10-27.json",
            r#"{"version":"orpg.2.0","messages":{}}"#,
            "room metadata not scanned",
            0,
            1,
            0,
        ),
        (
            "gemini-cli",
            ".gemini/tmp/h/chats/session-2026-03-01.json",
            r#"{"messages":[]}"#,
            "session metadata not scanned",
            0,
            0,
            1,
        ),
    ] {
        let spec = by_name(origin).unwrap();
        let polylogue_sources::Parse::Export(mut parser) = (spec.open)(Path::new(path)).unwrap()
        else {
            panic!("expected an item reader for {origin}")
        };
        assert_eq!(
            polylogue_sources::export::parse_header(&mut *parser, 0, None)
                .err()
                .as_deref(),
            Some(missing)
        );
        let mut sink = super::support::array_fixture::Counter::default();
        let stats = parser
            .scan(
                "fixture",
                &mut std::io::Cursor::new(input.as_bytes()),
                &mut sink,
            )
            .unwrap();
        assert_eq!((stats.elements, sink.accepted), (0, 0));
        let step = polylogue_sources::export::parse_header(&mut *parser, input.len() as u64, None)
            .unwrap()
            .unwrap();
        assert_eq!((step.start, step.consumed), (0, input.len() as u64));
        assert_eq!(step.output.sessions.len(), sessions);
        assert!(step.output.messages.is_empty());
        assert_eq!(step.counts.skipped.values().sum::<u64>(), skipped);
        assert_eq!(step.counts.unreadable.values().sum::<u64>(), unreadable);

        // An empty staged item is different from an export with no items.
        let mut state = polylogue_sources::export::MemoryState::default();
        let error =
            polylogue_sources::export::parse_item(&mut *parser, b"", 7..7, &mut state).unwrap_err();
        assert_eq!(
            error, "EOF while parsing a value at line 1 column 0",
            "{origin}"
        );
        let refused = polylogue_sources::export::unreadable_item(error, 7..7);
        assert_eq!((refused.start, refused.consumed), (7, 7));
        assert_eq!(refused.output, polylogue_sources::Output::default());
        assert_eq!(refused.counts.unreadable.values().sum::<u64>(), 1);
        assert_eq!(
            polylogue_sources::export::parse_header(&mut *parser, 0, None)
                .err()
                .as_deref(),
            Some(missing)
        );
    }
}

/// A dump can have no header rows and still declare how later records
/// compose. Hermes waits for a source row before enabling replacements.
#[test]
fn empty_dumps_keep_their_own_replacement_rules() {
    for (origin, path, repeats) in [
        ("llm", "logs.db", true),
        ("hermes", "state.db.jsonl", false),
    ] {
        let spec = by_name(origin).unwrap();
        let polylogue_sources::Parse::Export(mut parser) = (spec.open)(Path::new(path)).unwrap()
        else {
            panic!("expected an item reader for {origin}")
        };
        let mut sink = super::support::array_fixture::Counter::default();
        parser
            .scan(
                "fixture",
                &mut std::io::Cursor::new(b"" as &[u8]),
                &mut sink,
            )
            .unwrap();
        let header = polylogue_sources::export::parse_header(&mut *parser, 0, None)
            .unwrap()
            .unwrap();
        assert_eq!((header.start, header.consumed, sink.accepted), (0, 0, 0));
        assert_eq!(header.output, polylogue_sources::Output::default());
        assert_eq!(header.counts, polylogue_sources::RecordCounts::default());
        assert_eq!(header.repeats_whole_conversations, repeats, "{origin}");
    }
}

#[test]
fn every_declaration_checks_its_parse_version() {
    use std::collections::BTreeMap;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/formats/parse_versions.json");
    let saved: BTreeMap<String, (String, String)> =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut current = BTreeMap::new();
    for origin in polylogue_sources::ORIGINS.iter().filter(|o| {
        o.support == Support::Parsed || (o.support == Support::Kept && !o.parts.is_empty())
    }) {
        assert!(
            !origin.parts.is_empty(),
            "{} declares no parser parts",
            origin.name
        );
        let dir = examples().join(origin.name);
        let mut cases: Vec<_> = fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("{} needs synthetic fixtures: {e}", origin.name))
            .map(|e| e.unwrap().path())
            .collect();
        cases.sort();
        assert!(
            !cases.is_empty(),
            "{} has no synthetic fixtures",
            origin.name
        );
        let mut hash = blake3::Hasher::new();
        let mut witnessed = 0;
        for case in cases {
            let output = if origin.support == Support::Kept {
                witnessed += 1;
                browser_file_outcome(origin, &case)
            } else {
                let recorded = fs::read_to_string(case.join("path")).unwrap();
                let bytes = source_bytes(&case).unwrap();
                let mut parser = (origin.open)(Path::new(recorded.trim())).unwrap();
                let step = super::support::array_fixture::parse(&mut parser, &bytes).unwrap();
                witnessed += step.output.sessions.len()
                    + step.output.messages.len()
                    + step.output.documents.len()
                    + step.output.events.len()
                    + step.output.links.len()
                    + step.output.copies.len()
                    + step.output.directories.len();
                serde_json::to_value(step).unwrap()
            };
            let output = serde_json::to_vec(&sorted(output)).unwrap();
            hash.update(&(output.len() as u64).to_le_bytes());
            hash.update(&output);
        }
        assert!(
            witnessed > 0,
            "{} fixtures produce no evidence",
            origin.name
        );
        let tuple = (origin.parse_version(), hash.finalize().to_hex().to_string());
        if let Some(previous) = saved.get(origin.name) {
            assert!(
                previous.1 == tuple.1 || previous.0 != tuple.0,
                "{} output changed without a parser part version raise: raise the part \
                 whose code changed, and list that part on the origin if it does not",
                origin.name
            );
        }
        current.insert(origin.name.to_owned(), tuple);
    }
    assert_eq!(
        current, saved,
        "review changed output against the input format, raise its parser part's version, and update parse_versions.json"
    );
}
