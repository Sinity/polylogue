//! Caller details from the transport surround the shared request without
//! entering operation arguments, and so does the identity of the socket
//! protocol the client speaks (docs/interfaces.md, the socket protocol).
use command_surface::CallerEvidence;
use polylogue_model::Reason;
use serde::Serialize;

/// The `protocol` a client sends when it reads replies by the fields it
/// knows and ignores the rest, so a reply that gains a field does not stop
/// it; only such clients send it (the Python client), never this program.
pub const IGNORES_UNKNOWN_FIELDS: &str = "ignores_unknown_fields";

#[derive(Serialize)]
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

/// The identity of the requests and replies this build speaks on the
/// socket: a hash of the schema of every operation's arguments (the steps'
/// among them), answer and events, of the caller details and of the answer
/// envelope, without their descriptions. Two builds whose identities differ
/// may not read each other's requests or replies, since both sides refuse
/// fields they do not know; equal identities read each other whatever else
/// differs. Computed once per process, when first needed, from the
/// declarations every client builds anyway.
pub fn identity() -> &'static str {
    static IDENTITY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    IDENTITY.get_or_init(|| {
        let mut hasher = blake3::Hasher::new();
        for description in crate::commands::declarations().descriptions() {
            hasher.update(description.spec.name.as_bytes());
            hash_shape(&mut hasher, &description.input_schema);
            hash_shape(&mut hasher, &description.output_schema);
            if let Some(events) = &description.event_schema {
                hash_shape(&mut hasher, events);
            }
        }
        for schema in [
            schemars::schema_for!(command_surface::Answer<serde_json::Value>),
            schemars::schema_for!(CallerEvidence),
        ] {
            hash_shape(&mut hasher, schema.as_value());
        }
        hasher.finalize().to_hex()[..16].to_owned()
    })
}

/// Feeds the shape of a schema to `hasher`: every key and value, each
/// framed by its kind and length, without descriptions, titles and
/// examples. Object keys come sorted.
pub(crate) fn hash_shape(hasher: &mut blake3::Hasher, schema: &serde_json::Value) {
    use serde_json::Value;
    let text = |hasher: &mut blake3::Hasher, text: &str| {
        hasher.update(&(text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
    };
    match schema {
        Value::Null => {
            hasher.update(b"n");
        }
        Value::Bool(value) => {
            hasher.update(if *value { b"t" } else { b"f" });
        }
        Value::Number(number) => {
            hasher.update(b"#");
            text(hasher, &number.to_string());
        }
        Value::String(value) => {
            hasher.update(b"s");
            text(hasher, value);
        }
        Value::Array(items) => {
            hasher.update(b"[");
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                hash_shape(hasher, item);
            }
        }
        Value::Object(object) => {
            hasher.update(b"{");
            for (key, value) in object {
                if matches!(key.as_str(), "description" | "title" | "examples") {
                    continue;
                }
                text(hasher, key);
                hash_shape(hasher, value);
            }
            hasher.update(b"}");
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
