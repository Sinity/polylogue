use super::*;

fn request(id: &str) -> command_surface::RunnableRequest {
    command_surface::RunnableRequest {
        operation: "status".into(),
        arguments: serde_json::json!({}),
        request_id: id.into(),
        deadline: command_surface::Deadline::None,
        budget_tokens: Default::default(),
        cursor: None,
        fresh: false,
        format: Default::default(),
    }
}

/// `request` as a line naming `protocol` and `revision`, or no protocol.
fn line(
    request: &command_surface::RunnableRequest,
    protocol: Option<&str>,
    revision: Option<&str>,
) -> String {
    let mut value = serde_json::to_value(request).unwrap();
    if let Some(protocol) = protocol {
        value["protocol"] = protocol.into();
    }
    if let Some(revision) = revision {
        value["revision"] = revision.into();
    }
    value.to_string()
}

#[test]
fn parent_deadline_surrounds_the_unchanged_request() {
    let request: command_surface::RunnableRequest = serde_json::from_value(serde_json::json!({
        "operation":"brief", "arguments":{"cwd":"/synthetic"}, "request_id":"bounded-prepare", "deadline":null, "budget_tokens":200
    })).unwrap();
    let wire = serde_json::to_string(&OutgoingRequest::new(
        &request,
        CallerEvidence::default(),
        Some(123),
    ))
    .unwrap();
    let IncomingRequest {
        request: accepted,
        parent_deadline_ms: parent,
        ..
    } = incoming(&wire).unwrap();
    assert_eq!(accepted, request);
    assert_eq!(parent, Some(123));
}

#[test]
fn bare_request_needs_no_caller_details() {
    let request = request("bare-shared-envelope");
    let IncomingRequest {
        request: accepted,
        caller,
        parent_deadline_ms,
    } = incoming(&line(&request, Some(identity()), None)).unwrap();
    assert_eq!(accepted, request);
    assert_eq!(parent_deadline_ms, None);
    assert_eq!(caller, CallerEvidence::default());
}

/// A request of another protocol is refused by the protocol alone, whatever
/// else it holds, naming both revisions; a line without one is from a build
/// older than protocol identities; a client that ignores unknown fields is
/// served (docs/interfaces.md, the socket protocol).
#[test]
fn a_request_of_another_protocol_is_refused_before_it_is_decoded() {
    let reason = |text: &str| match incoming(text) {
        Err(Rejected::OtherProtocol(reason)) => reason,
        Err(Rejected::Malformed(error)) => panic!("malformed: {error}"),
        Ok(_) => panic!("served"),
    };
    let request = request("other-protocol");
    assert_eq!(
        reason(&line(&request, None, None)),
        Reason::ClientOlderThanDaemon {}
    );
    // Another build's request need not decode as this build's.
    assert_eq!(
        reason(
            r#"{"protocol":"0123456789abcdef","revision":"a1b2c3d","operation":{"another shape":true}}"#
        ),
        Reason::OtherBuild {
            client: "a1b2c3d".into(),
            daemon: revision().unwrap_or("not recorded").into(),
        }
    );
    assert_eq!(
        reason(&line(&request, Some("0123456789abcdef"), None)),
        Reason::OtherBuild {
            client: "not recorded".into(),
            daemon: revision().unwrap_or("not recorded").into(),
        }
    );
    assert!(incoming(&line(&request, Some(IGNORES_UNKNOWN_FIELDS), None)).is_ok());
    let refusal = Rejected::OtherProtocol(Reason::ClientOlderThanDaemon {}).failure();
    assert_eq!(refusal.code.as_deref(), Some("daemon_protocol_mismatch"));
}

/// This program names its own protocol, never the value only clients that
/// ignore unknown fields may send.
#[test]
fn this_program_sends_its_protocol_identity() {
    let request = request("own-identity");
    let wire = serde_json::to_value(OutgoingRequest::new(
        &request,
        CallerEvidence::default(),
        None,
    ))
    .unwrap();
    assert_eq!(wire["protocol"], identity());
    assert_ne!(identity(), IGNORES_UNKNOWN_FIELDS);
    assert_eq!(identity().len(), 16);
}

/// The identity follows the shape of a schema, and not its descriptions,
/// titles or examples.
#[test]
fn the_identity_follows_the_shapes_not_their_descriptions() {
    let hash = |schema: serde_json::Value| {
        let mut hasher = blake3::Hasher::new();
        hash_shape(&mut hasher, &schema);
        hasher.finalize()
    };
    let reply = serde_json::json!({
        "type": "object",
        "properties": {"count": {"type": "integer", "description": "How many"}},
        "required": ["count"],
    });
    let described = serde_json::json!({
        "type": "object",
        "title": "Reply",
        "properties": {"count": {"type": "integer", "description": "The count", "examples": [3]}},
        "required": ["count"],
    });
    let renamed = serde_json::json!({
        "type": "object",
        "properties": {"total": {"type": "integer", "description": "How many"}},
        "required": ["total"],
    });
    let added = serde_json::json!({
        "type": "object",
        "properties": {"count": {"type": "integer"}, "more": {"type": "boolean"}},
        "required": ["count"],
    });
    assert_eq!(hash(reply.clone()), hash(described));
    assert_ne!(hash(reply.clone()), hash(renamed));
    assert_ne!(hash(reply), hash(added));
}

#[test]
fn a_malformed_request_line_says_what_is_wrong() {
    let malformed = |text: &str| match incoming(text) {
        Err(Rejected::Malformed(error)) => error.to_string(),
        Err(Rejected::OtherProtocol(reason)) => panic!("refused: {reason}"),
        Ok(_) => panic!("served"),
    };
    assert_eq!(
        malformed("{\"operation\":"),
        "EOF while parsing a value at line 1 column 13"
    );
    let no_operation = malformed(&format!(
        "{{\"protocol\":\"{}\",\"arguments\":{{}}}}",
        identity()
    ));
    assert!(no_operation.contains("operation"), "{no_operation}");
    assert_eq!(malformed("[1]"), "a request is a JSON object");
}
