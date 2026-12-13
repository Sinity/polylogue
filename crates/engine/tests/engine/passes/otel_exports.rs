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

#[test]
fn otlp_disk_ordering_and_refused_prefix_stays_out_after_index_deletion() {
    let w = ClaudeHome::new();
    let original = w.dir.path().join("traces.jsonl");
    let good = wrap(
        (0..40)
            .rev()
            .map(|i| span(i, &format!("message {i}")))
            .collect(),
    );
    let bad = wrap(vec![span(999, "refused prefix")]);
    let repeated = wrap(vec![span(0, "message 0")]);
    fs::write(&original, format!("{good}\n{bad}!\n{repeated}\n")).unwrap();
    let expected;
    {
        // The import's reply waits for its parse for at most `live_every`;
        // make that bound unreachable, so the reply comes when the parse is
        // read whatever the host's load, and counts every message.
        let mut config = w.config(64);
        config.live_every = std::time::Duration::from_secs(3600);
        let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
        let mut e = Engine::new(config, archive).unwrap();
        polylogue_testkit::install_empty_index(&mut e);
        let imported = e.import(std::slice::from_ref(&original)).unwrap();
        assert!(imported.refused.is_empty(), "{imported:?}");
        assert!(imported.work.errors.is_empty(), "{imported:?}");
        assert!(imported.work.bytes_read >= fs::metadata(&original).unwrap().len());
        assert_eq!(imported.work.messages_written, 40, "{imported:?}");
        for i in 0..40 {
            let messages = messages_of(&w.root, &format!("otel-genai:case-{i}"));
            assert_eq!(messages.len(), 1, "case {i}; import {imported:?}");
            assert_eq!(messages[0].text(), format!("message {i}"));
        }
        assert!(messages_of(&w.root, "otel-genai:case-999").is_empty());
        expected = (0..40)
            .map(|i| w.export(&format!("otel-genai:case-{i}")))
            .collect::<Vec<_>>();
        let repeated = e.import(std::slice::from_ref(&original)).unwrap();
        assert!(repeated.imported.is_empty());
        assert!(repeated.work.errors.is_empty());
    }
    fs::remove_file(original).unwrap();
    delete_index(&w.root);
    let (mut e, _lock) = w.engine(64);
    let rebuilt = e.run_until_idle().unwrap();
    assert!(rebuilt.errors.is_empty(), "{:?}", rebuilt.errors);
    let actual = (0..40)
        .map(|i| w.export(&format!("otel-genai:case-{i}")))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    assert!(messages_of(&w.root, "otel-genai:case-999").is_empty());
    assert_eq!(e.run_until_idle().unwrap().bytes_read, 0);
}
