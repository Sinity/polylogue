//! Golden cases: `examples/sources/<origin>/<case>/` holds an input file
//! (`input.jsonl`, `input.json`),
//! the path it would have under the home directory (`path`), and the
//! expected rows and accounting (`expected.json`). A parser bug is fixed by
//! adding its input as a case. Expectations are edited from format knowledge;
//! this harness only reads them.

use polylogue_sources::origin::by_name;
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
        for case in fs::read_dir(&origin).unwrap() {
            cases.push((name.clone(), case.unwrap().path()));
        }
    }
    cases.sort();
    cases
}

pub(super) fn parse_case(origin: &str, dir: &Path) -> Result<polylogue_sources::Step, String> {
    let spec = by_name(origin).ok_or_else(|| format!("unknown origin {origin}"))?;
    let path = fs::read_to_string(dir.join("path")).map_err(|e| format!("path: {e}"))?;
    let path = Path::new(path.trim());
    let input = source_bytes(dir)?;
    let head = polylogue_sources::document::Head::new(&input[..input.len().min(64)]);
    if !(spec.recognize)(path, &head) {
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

fn run_case(origin: &str, dir: &Path) -> Result<(), String> {
    let step = parse_case(origin, dir)?;
    // Wire observations have their own independent shape/count tests. Historical
    // conversation goldens keep their public record-accounting view.
    let mut counts = serde_json::to_value(step.counts).map_err(|error| error.to_string())?;
    counts
        .as_object_mut()
        .expect("counts object")
        .remove("wire_shapes");
    let value = sorted(serde_json::json!({"output": step.output, "counts": counts}));
    let got = serde_json::to_string_pretty(&value).map_err(|e| e.to_string())? + "\n";
    let expected_path = dir.join("expected.json");
    compare_expected(&expected_path, &value, &got)
}

fn compare_expected(
    expected_path: &Path,
    value: &serde_json::Value,
    got: &str,
) -> Result<(), String> {
    match fs::read_to_string(expected_path) {
        Ok(expected) => {
            // Compared as values: a workspace build can turn on serde_json's
            // preserve_order (through the Sinex crates), which changes key
            // order but not content.
            let expected: serde_json::Value =
                serde_json::from_str(&expected).map_err(|e| e.to_string())?;
            if &expected == value {
                Ok(())
            } else {
                Err(format!(
                    "output differs from {}; review the input and hand-written expectation\n{got}",
                    expected_path.display()
                ))
            }
        }
        Err(error) => Err(format!("read {}: {error}", expected_path.display())),
    }
}

#[test]
fn missing_expectation_fails_without_creating_it() {
    let dir = tempfile::tempdir().unwrap();
    let expected = dir.path().join("expected.json");
    let value = serde_json::json!({"output": []});
    assert!(compare_expected(&expected, &value, "{}\n").is_err());
    assert!(!expected.exists());
}

#[test]
fn goldens_hand_written_invalid_expectation_is_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let expected = dir.path().join("expected.json");
    fs::write(&expected, "invalid JSON").unwrap();
    let value = serde_json::json!({});
    assert!(compare_expected(&expected, &value, "{}\n").is_err());
    assert_eq!(fs::read_to_string(&expected).unwrap(), "invalid JSON");
}

#[test]
fn golden_cases() {
    let mut failures = Vec::new();
    let cases = cases();
    assert!(!cases.is_empty(), "no golden cases found");
    for (origin, case) in cases {
        if let Err(e) = run_case(&origin, &case) {
            failures.push(format!("{}: {e}", case.display()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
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
        assert_eq!(
            results,
            [&json!({
                "type":"tool_result",
                "call_id":call,
                "outcome":{"kind":"unknown","reason":"status_field_unreadable"},
                "output":output,
            })],
            "{origin}"
        );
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

#[test]
fn every_declaration_checks_its_parse_version() {
    use std::collections::BTreeMap;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/formats/parse_versions.json");
    let saved: BTreeMap<String, (String, String)> =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut current = BTreeMap::new();
    for origin in polylogue_sources::ORIGINS
        .iter()
        .filter(|o| o.support == polylogue_sources::Support::Parsed)
    {
        assert!(
            !origin.modules.is_empty(),
            "{} declares no modules",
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
        let mut parsed_rows = 0;
        for case in cases {
            let recorded = fs::read_to_string(case.join("path")).unwrap();
            let input = fs::read_dir(&case)
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| p.file_stem().is_some_and(|s| s == "input"))
                .unwrap();
            let bytes = fs::read(input).unwrap();
            let mut parser = (origin.open)(Path::new(recorded.trim())).unwrap();
            let step = super::support::array_fixture::parse(&mut parser, &bytes).unwrap();
            parsed_rows += step.output.sessions.len()
                + step.output.messages.len()
                + step.output.documents.len()
                + step.output.events.len()
                + step.output.links.len()
                + step.output.prefix_copies.len()
                + step.output.prefix_members.len()
                + step.output.repo_lookups.len();
            let output = serde_json::to_vec(&sorted(serde_json::to_value(step).unwrap())).unwrap();
            hash.update(&(output.len() as u64).to_le_bytes());
            hash.update(&output);
        }
        assert!(parsed_rows > 0, "{} fixtures produce no rows", origin.name);
        let tuple = (origin.parse_version(), hash.finalize().to_hex().to_string());
        if let Some(previous) = saved.get(origin.name) {
            assert!(
                previous.1 == tuple.1 || previous.0 != tuple.0,
                "{} output changed without a parser module version bump",
                origin.name
            );
        }
        current.insert(origin.name.to_owned(), tuple);
    }
    assert_eq!(
        current, saved,
        "review changed output against the input format, bump its parser module version, and update parse_versions.json"
    );
}
