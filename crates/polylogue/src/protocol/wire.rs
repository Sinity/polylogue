//! Caller details from the transport surround the shared request without entering operation arguments.
use command_surface::CallerEvidence;
use polylogue_model::{Reason, SOCKET_PROTOCOL};
use serde::Serialize;

#[derive(Serialize)]
pub struct OutgoingRequest<'a> {
    #[serde(flatten)]
    pub request: &'a command_surface::RunnableRequest,
    pub caller: CallerEvidence,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_deadline_ms: Option<i64>,
    /// The socket protocol the client speaks: [`SOCKET_PROTOCOL`].
    pub protocol: u32,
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
    /// The client speaks another socket protocol version.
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

/// Reads one request line. The protocol version is compared before the
/// rest is decoded, since the request of another version may not decode
/// at all; a line without one comes from a build older than versions.
pub fn incoming(text: &str) -> Result<IncomingRequest, Rejected> {
    use serde::de::Error as _;
    let mut value: serde_json::Value = serde_json::from_str(text)?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| serde_json::Error::custom("a request is a JSON object"))?;
    let client: u32 = object
        .remove("protocol")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(0);
    let daemon = SOCKET_PROTOCOL;
    if client < daemon {
        return Err(Rejected::OtherProtocol(Reason::ClientOlderThanDaemon {
            client,
            daemon,
        }));
    }
    if client > daemon {
        return Err(Rejected::OtherProtocol(Reason::DaemonOlderThanClient {
            client,
            daemon,
        }));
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
