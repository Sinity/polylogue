use super::*;

/// A write's undo is the call its caller's surface runs: one selected
/// revision on the command line, the same request as a tool call over MCP.
#[test]
fn an_undo_is_written_for_the_callers_surface() {
    let undo_line = |id, refs: &[Reference], via| -> Result<Option<String>, Failure> {
        Ok(undo_request(id, refs)?.map(|request| match via {
            command_surface::Via::Mcp => crate::actions::Target::Mcp.render(&request),
            _ => crate::actions::Target::Archive("/demo data").render(&request),
        }))
    };
    let one = [Reference::parse("annotation:n1@n1").unwrap()];
    assert_eq!(
        undo_line("w1", &one, command_surface::Via::Cli).unwrap(),
        Some(
            "polylogue --archive '/demo data' --request-id w1-undo -- 'annotation:n1@n1' withdraw"
                .into()
        )
    );
    let mcp = undo_line("w1", &one, command_surface::Via::Mcp)
        .unwrap()
        .unwrap();
    let call: serde_json::Value =
        serde_json::from_str(mcp.strip_prefix("polylogue_write ").unwrap()).unwrap();
    assert_eq!(
        call["arguments"],
        serde_json::json!({"selection": "annotation:n1@n1", "steps": [{"verb": "withdraw"}]})
    );
    assert_eq!(call["request_id"], "w1-undo");
    let two = [
        Reference::parse("annotation:n1@n1").unwrap(),
        Reference::parse("annotation:n2@n2").unwrap(),
    ];
    let piped = undo_line("w2", &two, command_surface::Via::Cli)
        .unwrap()
        .unwrap();
    assert!(
        piped.contains("| polylogue --archive '/demo data' ") && piped.contains("--all"),
        "{piped}"
    );
    let both = undo_line("w2", &two, command_surface::Via::Mcp)
        .unwrap()
        .unwrap();
    let call: serde_json::Value =
        serde_json::from_str(both.strip_prefix("polylogue_write ").unwrap()).unwrap();
    assert_eq!(call["arguments"]["all"], true);
    assert_eq!(
        call["arguments"]["references"],
        serde_json::json!(["annotation:n1@n1", "annotation:n2@n2"])
    );
}
