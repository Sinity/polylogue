use super::*;

#[test]
fn missing_tool_definitions_differ_from_an_empty_list() {
    use polylogue_model::bundle::{ImportedEventIdentity, InputEventRecord};
    use serde_json::json;
    let shown = |shape| {
        let record = InputEventRecord {
            reference: "event:test:shape".into(),
            commit: 1,
            identity: ImportedEventIdentity {
                id: "test:shape".into(),
                sources: vec![],
            },
            event: polylogue_model::Event::new(None, "api_request", None, json!({"shape":shape})),
        };
        let [_, tools] = shape_items(&record);
        let ItemKind::Text { text } = tools.kind else {
            panic!("expected tool text")
        };
        text
    };
    assert!(shown(json!({"tools":[]})).contains("none"));
    assert!(shown(json!({})).contains("not recorded"));
    assert!(shown(json!({"tools":1})).contains("unreadable"));
}
