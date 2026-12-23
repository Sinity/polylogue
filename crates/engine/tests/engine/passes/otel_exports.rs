use super::*;
use serde_json::json;

fn span(id: usize, text: &str) -> serde_json::Value {
    json!({"traceId":"synthetic", "spanId":format!("span-{id}"),
    "startTimeUnixNano":(1_700_000_000_000_000_000u64 + id as u64).to_string(),
    "attributes":[
        {"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
        {"key":"gen_ai.conversation.id","value":{"stringValue":format!("case-{id}")}},
        {"key":"gen_ai.input.messages","value":{"stringValue":json!([
            {"role":"user","parts":[{"type":"text","content":text}]}
        ]).to_string()}}
    ]})
}
fn wrap(spans: Vec<serde_json::Value>) -> serde_json::Value {
    json!({"resourceSpans":[{"scopeSpans":[{"spans":spans}]}]})
}

/// A tool call names its conversation through its parent span. When the
/// parent arrives only in a later version of the file, the call moves from
/// the session named by its trace to the parent's conversation.
#[test]
fn a_parent_span_in_a_later_version_of_the_file_places_its_tool_call() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("traces.json");
    let tool = json!({"traceId":"synthetic", "spanId":"tool", "parentSpanId":"span-1",
    "startTimeUnixNano":"1700000000000000005",
    "attributes":[
        {"key":"gen_ai.operation.name","value":{"stringValue":"execute_tool"}},
        {"key":"gen_ai.tool.name","value":{"stringValue":"search"}},
        {"key":"gen_ai.tool.call.result","value":{"stringValue":"Rain"}},
    ]});
    let (mut e, _lock) = w.engine(64);
    let mut import = |spans| {
        fs::write(&path, wrap(spans).to_string()).unwrap();
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(e.run_until_idle().unwrap().errors.is_empty());
    };
    import(vec![tool.clone()]);
    assert_eq!(messages_of(&w.root, "otel-genai:synthetic").len(), 2);
    // The later version also holds a newer call, so it is the newer export.
    import(vec![tool, span(1, "ask"), span(2_000_000_000, "next")]);
    assert_eq!(messages_of(&w.root, "otel-genai:case-1").len(), 3);
    assert!(messages_of(&w.root, "otel-genai:synthetic").is_empty());
}

/// Two files of one newest time place the same call in different sessions:
/// the call and its result stay together, wherever they are, and in the same
/// session whichever file came first.
#[test]
fn tied_files_leave_a_call_and_its_result_in_one_session() {
    let tool = json!({"traceId":"synthetic", "spanId":"tool", "parentSpanId":"span-1",
    "startTimeUnixNano":"1700000000000000005",
    "attributes":[
        {"key":"gen_ai.operation.name","value":{"stringValue":"execute_tool"}},
        {"key":"gen_ai.tool.name","value":{"stringValue":"search"}},
        {"key":"gen_ai.tool.call.result","value":{"stringValue":"Rain"}},
    ]});
    let files = [wrap(vec![tool.clone()]), wrap(vec![tool, span(1, "ask")])];
    let placed = [[0, 1], [1, 0]].map(|order| {
        let w = ClaudeHome::new();
        let (mut e, _lock) = w.engine(64);
        for n in order {
            let path = w.dir.path().join(format!("traces-{n}.json"));
            fs::write(&path, files[n].to_string()).unwrap();
            let report = e.import(&[path]).unwrap();
            assert!(report.refused.is_empty(), "{report:?}");
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        let trace = messages_of(&w.root, "otel-genai:synthetic").len();
        // The question is in the conversation in either case.
        let conversation = messages_of(&w.root, "otel-genai:case-1").len() - 1;
        assert!(
            [(2, 0), (0, 2)].contains(&(trace, conversation)),
            "{trace} in the trace's session, {conversation} in the conversation"
        );
        trace
    });
    assert_eq!(placed[0], placed[1]);
}
