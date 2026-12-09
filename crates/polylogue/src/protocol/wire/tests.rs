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

/// `request` as a line of the socket protocol `protocol`, or of a build
/// older than versions when `None`.
fn line(request: &command_surface::RunnableRequest, protocol: Option<u32>) -> String {
    let mut value = serde_json::to_value(request).unwrap();
    if let Some(protocol) = protocol {
        value["protocol"] = protocol.into();
    }
    value.to_string()
}

#[test]
fn parent_deadline_surrounds_the_unchanged_request() {
    let request: command_surface::RunnableRequest = serde_json::from_value(serde_json::json!({
        "operation":"brief", "arguments":{"cwd":"/synthetic"}, "request_id":"bounded-prepare", "deadline":null, "budget_tokens":200
    })).unwrap();
    let wire = serde_json::to_string(&OutgoingRequest {
        request: &request,
        caller: CallerEvidence::default(),
        parent_deadline_ms: Some(123),
        protocol: SOCKET_PROTOCOL,
    })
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
    } = incoming(&line(&request, Some(SOCKET_PROTOCOL))).unwrap();
    assert_eq!(accepted, request);
    assert_eq!(parent_deadline_ms, None);
    assert_eq!(caller, CallerEvidence::default());
}

/// A request of another protocol version is refused by the version alone,
/// whatever else it holds; a line without one is from a build older than
/// versions (docs/interfaces.md, the socket protocol).
#[test]
fn a_request_of_another_protocol_is_refused_before_it_is_decoded() {
    let reason = |text: &str| match incoming(text) {
        Err(Rejected::OtherProtocol(reason)) => reason,
        Err(Rejected::Malformed(error)) => panic!("malformed: {error}"),
        Ok(_) => panic!("served"),
    };
    let request = request("other-protocol");
    assert_eq!(
        reason(&line(&request, None)),
        Reason::ClientOlderThanDaemon {
            client: 0,
            daemon: SOCKET_PROTOCOL
        }
    );
    assert_eq!(
        reason(&line(&request, Some(SOCKET_PROTOCOL - 1))),
        Reason::ClientOlderThanDaemon {
            client: SOCKET_PROTOCOL - 1,
            daemon: SOCKET_PROTOCOL
        }
    );
    // A later request need not decode as this build's.
    assert_eq!(
        reason(&format!(
            r#"{{"protocol":{},"operation":{{"a later shape":true}}}}"#,
            SOCKET_PROTOCOL + 1
        )),
        Reason::DaemonOlderThanClient {
            client: SOCKET_PROTOCOL + 1,
            daemon: SOCKET_PROTOCOL
        }
    );
    let refusal = Rejected::OtherProtocol(reason(&line(&request, None))).failure();
    assert_eq!(refusal.code.as_deref(), Some("daemon_protocol_mismatch"));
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
        "{{\"protocol\":{SOCKET_PROTOCOL},\"arguments\":{{}}}}"
    ));
    assert!(no_operation.contains("operation"), "{no_operation}");
    assert_eq!(malformed("[1]"), "a request is a JSON object");
}

/// The replies and events a client decodes, by operation, with the answer
/// around them, as their schemas give their shape; descriptions and titles
/// are left out, being no part of it.
fn reply_shapes() -> serde_json::Value {
    fn shape(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(object) => {
                object.remove("description");
                object.remove("title");
                object.remove("examples");
                object.values_mut().for_each(shape);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(shape),
            _ => {}
        }
    }
    let mut operations: Vec<_> = crate::commands::declarations()
        .descriptions()
        .iter()
        .map(|description| {
            serde_json::json!([
                description.spec.name,
                description.output_schema,
                description.event_schema,
            ])
        })
        .collect();
    operations.sort_by_key(|operation| operation[0].to_string());
    let mut shapes = serde_json::json!({
        "answer": schemars::schema_for!(command_surface::Answer<serde_json::Value>).to_value(),
        "operations": operations,
    });
    shape(&mut shapes);
    shapes
}

/// The shape of every reply a client decodes under the current protocol
/// version. When this fails, the reply shapes changed: if a client of this
/// version can no longer decode one (a field removed, renamed or retyped,
/// a variant removed), raise `SOCKET_PROTOCOL` and record the new hash with
/// it; if every earlier reply still decodes (an optional field or a variant
/// added), record the new hash alone.
#[test]
fn the_reply_shapes_belong_to_the_protocol_version() {
    let hash = blake3::hash(reply_shapes().to_string().as_bytes()).to_hex();
    assert_eq!(
        (SOCKET_PROTOCOL, &hash[..16]),
        (1, "76d515e7ce35179e"),
        "the reply shapes changed; see this test's documentation"
    );
}
