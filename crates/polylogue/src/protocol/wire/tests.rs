use super::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[test]
fn socket_identity_matches_the_declared_protocol() {
    let expected = fingerprint(
        crate::commands::declarations().descriptions(),
        schemars::schema_for!(OutgoingRequest<'static>).to_value(),
        native_events(),
        accepted_options(),
    );
    assert_eq!(
        identity(),
        expected,
        "update protocol::wire::identity() to {expected} for this socket schema"
    );
}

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
/// older than protocol identities; the previous wildcard is also refused.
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
    assert!(matches!(
        reason(r#"{"protocol":"ignores_unknown_fields","operation":false}"#),
        Reason::OtherBuild { .. }
    ));
    let refusal = Rejected::OtherProtocol(Reason::ClientOlderThanDaemon {}).failure();
    assert_eq!(refusal.code.as_deref(), Some("daemon_protocol_mismatch"));
}

/// This program names its own protocol.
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
    assert_eq!(identity().len(), 16);
}

/// The identity follows the shape of a schema, and not its descriptions,
/// titles or examples.
#[test]
fn the_identity_follows_the_shapes_not_their_descriptions() {
    let hash = |schema: Value| canonical_json::canonical_json(&shape(schema)).unwrap();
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
fn property_and_definition_names_are_part_of_the_socket_shape() {
    // All three names are also annotation keywords in a schema object.
    let schema = json!({
        "properties": {
            "title": {"$ref": "#/$defs/description", "description": "A title"},
            "examples": {"type": "array"},
        },
        "$defs": {
            "description": {"type": "string", "title": "Description"},
        },
    });
    let mut changed = schema.clone();
    changed["$defs"]["description"]["type"] = "integer".into();
    assert_ne!(shape(schema.clone()), shape(changed));
    let mut changed = schema.clone();
    changed["properties"]["title"] = json!({"type": "integer"});
    assert_ne!(shape(schema.clone()), shape(changed));
    let mut edited = schema.clone();
    edited["properties"]["title"]["description"] = "Help for the title".into();
    edited["$defs"]["description"]["title"] = "Edited help".into();
    assert_eq!(shape(schema), shape(edited));
}

#[test]
fn literal_defaults_and_branch_shapes_are_part_of_the_socket_shape() {
    let schema = json!({
        "oneOf": [
            {"properties": {"direction": {"default": {"title": "input"}}}},
            {"properties": {"direction": {"enum": [{"examples": ["output"]}]}}},
        ],
        "items": {"const": {"description": "request"}},
    });
    for (pointer, replacement) in [
        (
            "/oneOf/0/properties/direction/default/title",
            json!("answer"),
        ),
        (
            "/oneOf/1/properties/direction/enum/0/examples/0",
            json!("reply"),
        ),
        ("/items/const/description", json!("changed")),
    ] {
        let mut changed = schema.clone();
        *changed.pointer_mut(pointer).unwrap() = replacement;
        assert_ne!(shape(schema.clone()), shape(changed), "{pointer}");
    }
}

#[test]
fn only_daemon_operations_contribute_their_shapes() {
    let descriptions = crate::commands::declarations().descriptions();
    let fingerprint = |descriptions: &[command_surface::OperationDescription]| {
        fingerprint(
            descriptions,
            schemars::schema_for!(OutgoingRequest<'static>).to_value(),
            native_events(),
            accepted_options(),
        )
    };
    let expected = fingerprint(descriptions);
    let mut changed = descriptions.to_vec();
    changed.reverse();
    let local = changed
        .iter_mut()
        .find(|row| row.spec.name == "dev schema diff")
        .unwrap();
    local.input_schema = json!({"type": "number"});
    assert_eq!(expected, fingerprint(&changed));

    // The CLI can answer help itself, but the socket also accepts this operation.
    let remote = changed
        .iter_mut()
        .find(|row| row.spec.name == "help")
        .unwrap();
    remote.input_schema = json!({"type": "number"});
    assert_ne!(expected, fingerprint(&changed));
}

#[test]
fn the_envelope_and_native_event_frames_are_fingerprinted() {
    let request = schemars::schema_for!(OutgoingRequest<'static>).to_value();
    let event_frames = native_events();
    for field in [
        "operation",
        "arguments",
        "deadline",
        "caller",
        "protocol",
        "revision",
        "parent_deadline_ms",
    ] {
        assert!(request["properties"].get(field).is_some(), "{field}");
    }
    let fingerprint = |request, events| {
        fingerprint(
            crate::commands::declarations().descriptions(),
            request,
            events,
            accepted_options(),
        )
    };
    let expected = fingerprint(request.clone(), event_frames.clone());
    let mut changed_request = request.clone();
    changed_request["properties"]["parent_deadline_ms"] = json!({"type": "string"});
    assert_ne!(expected, fingerprint(changed_request, event_frames.clone()));

    let mut changed_event = event_frames;
    let blob = &mut changed_event["rows"]["read"]["blob"];
    assert_eq!(blob["properties"]["base64"]["type"], "string");
    blob["properties"]["base64"]["type"] = "array".into();
    assert_ne!(expected, fingerprint(request, changed_event));
}

#[test]
fn changing_a_feed_shape_or_event_label_changes_compatibility() {
    let fingerprint = |events| {
        fingerprint(
            crate::commands::declarations().descriptions(),
            schemars::schema_for!(OutgoingRequest<'static>).to_value(),
            events,
            accepted_options(),
        )
    };
    let events = native_events();
    assert_eq!(events["dev feed"]["change"], "record");
    assert_eq!(events["final"]["event"], "answer");

    let change = &events["dev feed"]["payload"]["$defs"]["Change"]["properties"];
    assert_eq!(change["seq"]["type"], "integer");
    assert_eq!(change["ref"]["type"], "string");
    assert!(change["kind"]["$ref"].is_string());

    for (pointer, replacement) in [
        ("/dev feed/change", json!("changed")),
        ("/final/event", json!("reply")),
        (
            "/dev feed/payload/$defs/Change/properties/seq/type",
            json!("string"),
        ),
    ] {
        let mut modified = events.clone();
        *modified.pointer_mut(pointer).unwrap() = replacement;
        let other = fingerprint(modified);
        assert_ne!(identity(), other, "{pointer}");
        assert!(matches!(
            incoming(&line(&request("wire-change"), Some(&other), None)),
            Err(Rejected::OtherProtocol(Reason::OtherBuild { .. }))
        ));
    }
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

fn accepted_options() -> Vec<&'static str> {
    let declarations = crate::commands::declarations();
    command_surface::RequestOption::ALL
        .into_iter()
        .filter(|option| declarations.accepts(*option))
        .map(command_surface::RequestOption::name)
        .collect()
}

fn fingerprint(
    descriptions: &[command_surface::OperationDescription],
    request: Value,
    events: Value,
    options: Vec<&str>,
) -> String {
    let operations: BTreeMap<_, _> = descriptions
        .iter()
        .filter(|description| {
            crate::commands::command(&description.spec.name)
                .and_then(crate::commands::Command::operation)
                .is_some()
        })
        .map(|description| {
            let operation = json!({
                "arguments": shape(description.input_schema.clone()),
                "reply": shape(description.output_schema.clone()),
                "event": description.event_schema.clone().map(shape),
            });
            (description.spec.name.as_str(), operation)
        })
        .collect();
    let protocol = json!({
        "request": shape(request),
        "operations": operations,
        "options": options,
        "events": events,
    });
    canonical_json::canonical_hash("polylogue-socket", &protocol)
        .expect("the socket schemas have a canonical representation")
        .to_hex()[..16]
        .to_owned()
}

/// The final answer and native frames that are sent before it.
fn native_events() -> Value {
    use crate::protocol::{feed, stream};
    use polylogue_model::read::{ReadBlobChunk, ReadFooter, ReadHeader, ReadRecord};
    use schemars::schema_for;

    json!({
        "display": shape(schema_for!(Display).to_value()),
        "final": {
            "event": stream::ANSWER_EVENT,
            "payload": shape(schema_for!(command_surface::Answer<Value>).to_value()),
        },
        "rows": {
            "read": {
                "begin": shape(schema_for!(ReadHeader).to_value()),
                "record": shape(schema_for!(ReadRecord).to_value()),
                "blob": shape(schema_for!(ReadBlobChunk).to_value()),
                "complete": shape(schema_for!(ReadFooter).to_value()),
            },
            "follow": { "record": shape(schema_for!(crate::protocol::follow::Line).to_value()) },
            "steps": shape(schema_for!(command_surface::Answer<crate::protocol::line::LineAnswer>).to_value()),
        },
        "dev feed": {
            "begin": feed::BEGIN_EVENT,
            "change": feed::CHANGE_EVENT,
            "complete": feed::COMPLETE_EVENT,
            "payload": shape(schema_for!(feed::Line).to_value()),
        },
    })
}

fn shape(mut schema: Value) -> Value {
    remove_annotations(&mut schema);
    schema
}

/// Follow only schema-bearing keywords. Names under `properties` or
/// `$defs` are data, as are the values under `default`, `const` and `enum`.
fn remove_annotations(schema: &mut Value) {
    let Some(schema) = schema.as_object_mut() else {
        return;
    };
    for annotation in ["description", "title", "examples", "$comment"] {
        schema.remove(annotation);
    }
    for (keyword, value) in schema {
        match keyword.as_str() {
            "$defs" | "definitions" | "properties" | "patternProperties" | "dependentSchemas"
            | "dependencies" => {
                if let Some(members) = value.as_object_mut() {
                    for schema in members.values_mut() {
                        remove_annotations(schema);
                    }
                }
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" | "items" if value.is_array() => {
                for schema in value.as_array_mut().expect("a schema array") {
                    remove_annotations(schema);
                }
            }
            "items"
            | "additionalItems"
            | "contains"
            | "unevaluatedItems"
            | "propertyNames"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contentSchema" => remove_annotations(value),
            _ => {}
        }
    }
}
