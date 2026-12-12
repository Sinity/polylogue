//! Caller details from the transport surround the shared request without
//! entering operation arguments, and so does the identity of the socket
//! protocol the client speaks (docs/interfaces.md, the socket protocol).
use command_surface::CallerEvidence;
use polylogue_model::Reason;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The `protocol` a client sends when it reads replies by the fields it
/// knows and ignores the rest, so a reply that gains a field does not stop
/// it; only such clients send it (the Python client), never this program.
pub const IGNORES_UNKNOWN_FIELDS: &str = "ignores_unknown_fields";

/// A display belongs to one reply, even on a persistent connection that
/// sends the same request twice. The reply id is the socket's SSE id.
#[derive(Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Display {
    pub reply: String,
    pub displayed: Displayed,
}

/// A terminal can display individual steps. JSON and MCP hand over a whole answer.
#[derive(Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Displayed {
    Answer,
    Step(usize),
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct OutgoingRequest<'a> {
    #[serde(flatten)]
    pub request: &'a command_surface::RunnableRequest,
    pub caller: CallerEvidence,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_deadline_ms: Option<i64>,
    /// The socket protocol this build speaks: [`identity`].
    pub protocol: &'static str,
    /// This build's source revision, when the build recorded one, so a
    /// refusal can name both builds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<&'static str>,
}

impl<'a> OutgoingRequest<'a> {
    pub fn new(
        request: &'a command_surface::RunnableRequest,
        caller: CallerEvidence,
        parent_deadline_ms: Option<i64>,
    ) -> Self {
        Self {
            request,
            caller,
            parent_deadline_ms,
            protocol: identity(),
            revision: revision(),
        }
    }
}

pub struct IncomingRequest {
    pub request: command_surface::RunnableRequest,
    pub caller: CallerEvidence,
    pub parent_deadline_ms: Option<i64>,
}

/// Why a request line is not served.
#[derive(Debug)]
pub enum Rejected {
    /// The line is not a request; the error names what is wrong with it.
    Malformed(serde_json::Error),
    /// The client speaks another socket protocol.
    OtherProtocol(Reason),
}

impl Rejected {
    /// The failure the daemon answers with.
    pub fn failure(&self) -> command_surface::Failure {
        match self {
            Self::Malformed(error) => {
                super::failure(polylogue_model::Code::BadRequest, error.to_string())
            }
            Self::OtherProtocol(reason) => super::refusal(reason),
        }
    }
}

impl From<serde_json::Error> for Rejected {
    fn from(error: serde_json::Error) -> Self {
        Self::Malformed(error)
    }
}

/// This build's source revision, when the build recorded one.
pub fn revision() -> Option<&'static str> {
    option_env!("POLYLOGUE_REVISION").filter(|revision| *revision != "unavailable")
}

/// The socket compatibility identity of daemon operations, their envelopes
/// and emitted events. Command-line-only schemas and schema annotations are
/// outside this contract.
pub fn identity() -> &'static str {
    static IDENTITY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    IDENTITY.get_or_init(|| {
        fingerprint(
            crate::commands::declarations().descriptions(),
            schemars::schema_for!(OutgoingRequest<'static>).to_value(),
            native_events(),
            accepted_options(),
        )
    })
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
    use super::{feed, stream};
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

/// Reads one request line. The protocol is compared before the rest is
/// decoded, since the request of another build may not decode at all; a
/// line without one comes from a build older than protocol identities.
pub fn incoming(text: &str) -> Result<IncomingRequest, Rejected> {
    use serde::de::Error as _;
    let mut value: serde_json::Value = serde_json::from_str(text)?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| serde_json::Error::custom("a request is a JSON object"))?;
    let protocol: Option<String> = object
        .remove("protocol")
        .map(serde_json::from_value)
        .transpose()?;
    let client_revision: Option<String> = object
        .remove("revision")
        .map(serde_json::from_value)
        .transpose()?;
    match protocol.as_deref() {
        None => return Err(Rejected::OtherProtocol(Reason::ClientOlderThanDaemon {})),
        Some(protocol) if protocol == identity() || protocol == IGNORES_UNKNOWN_FIELDS => {}
        Some(_) => {
            let named = |revision: Option<&str>| revision.unwrap_or("not recorded").to_owned();
            return Err(Rejected::OtherProtocol(Reason::OtherBuild {
                client: named(client_revision.as_deref()),
                daemon: named(revision()),
            }));
        }
    }
    let caller = match object.remove("caller") {
        Some(caller) => serde_json::from_value(caller)?,
        None => CallerEvidence::default(),
    };
    let parent_deadline_ms = object
        .remove("parent_deadline_ms")
        .map(serde_json::from_value)
        .transpose()?;
    let request = serde_json::from_value(value)?;
    Ok(IncomingRequest {
        request,
        caller,
        parent_deadline_ms,
    })
}

#[cfg(test)]
mod tests;
