//! Caller details from the transport surround the shared request without
//! entering operation arguments, and so does the identity of the socket
//! protocol the client speaks (docs/interfaces.md, the socket protocol).
use command_surface::CallerEvidence;
use polylogue_model::Reason;
use serde::Serialize;

mod identity;
pub use identity::cache_in as cache_identity_in;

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

/// The fingerprint of daemon operations, socket envelopes and native events
/// ([`identity`](mod@identity)).
pub fn identity() -> &'static str {
    identity::computed()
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
        Some(protocol) if protocol == identity() => {}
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
