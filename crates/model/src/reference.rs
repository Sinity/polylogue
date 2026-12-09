//! Natural archive addresses. Parsing does not read an archive or resolve a
//! shorthand; an address may name a target that has not arrived yet.
pub mod annotation_revisions;
mod escape;
mod span;
pub use span::{
    SpanBounds, SpanError, TEXT_BODY_SEPARATOR, TextBodyError, TextBodyOffsets, TextSpanPiece,
    span_bodies, text_body,
};

use crate::{DocumentId, IdError, MessageId, RunId, SessionId};
use escape::Part;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum SpanUnit {
        Bytes => "b",
        CodePoints => "c",
        Utf16 => "u16",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RevisionReference {
    pub root: String,
    pub revision: Option<String>,
}
impl RevisionReference {
    pub fn exact(root: String, revision: String) -> Self {
        Self {
            root,
            revision: Some(revision),
        }
    }
}
impl fmt::Display for RevisionReference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        escape::write(f, &self.root, Part::Root)?;
        if let Some(revision) = &self.revision {
            f.write_str("@")?;
            escape::write(f, revision, Part::Revision)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reference {
    Session(SessionId),
    Message(MessageId),
    MessageRange {
        first: MessageId,
        last: MessageId,
    },
    Block {
        message: MessageId,
        n: u64,
    },
    ToolCall(SessionId, String),
    Document(DocumentId),
    Event(String),
    Run(RunId),
    Request(String),
    /// The `attachment`-th attachment of a message's `block`-th stored
    /// block: the first of an image or file block, or one of a tool
    /// result's.
    Attachment {
        message: MessageId,
        block: u64,
        attachment: u64,
    },
    Annotation(RevisionReference),
    Alternate {
        revision: RevisionReference,
        part: Option<u64>,
    },
    Page(RevisionReference),
    Role(RevisionReference),
    Query {
        key: String,
        parameters: Vec<(String, String)>,
    },
    Result {
        id: String,
        row: Option<u64>,
    },
    Delivery(String),
    File {
        path: String,
        commit: String,
    },
    Repo(String),
    Cwd(String),
    Url(String),
    /// A whole Sinex object; Sinex owns its kinds and identities.
    Sinex(references::Object),
    Span {
        container: Box<Reference>,
        unit: SpanUnit,
        start: u64,
        end: u64,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReferenceError {
    #[error("reference {0:?} has no kind prefix")]
    NoKind(String),
    #[error("{text} is a Sinex reference; write {global}")]
    SinexLocal { text: String, global: String },
    #[error("reference {0:?} has an unknown kind")]
    UnknownKind(String),
    #[error("reference {0:?}: {1}")]
    Id(String, IdError),
    #[error("reference {0:?} is incomplete")]
    Incomplete(String),
    #[error("reference {0:?}: {1}")]
    Invalid(String, &'static str),
}
/// Whether `text` can name a saved question by its hash: 8 to 64 lowercase
/// hexadecimal digits, all 64 for the exact hash and fewer for a unique
/// prefix of it.
pub fn is_query_hash(text: &str) -> bool {
    (8..=64).contains(&text.len())
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Sinex citation kinds whose local forms need a global correction in Polylogue.
pub const SINEX_LOCAL_KINDS: [&str; 5] = ["ev", "record", "key", "at", "window"];

impl Reference {
    /// An exact query identity has canonical lowercase hexadecimal spelling
    /// and no parameters. Named queries remain names until Store resolves them.
    pub fn query_id(&self) -> Option<query_language::identity::QueryId> {
        let Self::Query { key, parameters } = self else {
            return None;
        };
        if !parameters.is_empty() || key.len() != 64 || !is_query_hash(key) {
            return None;
        }
        crate::BlobHash::parse(key)
            .ok()
            .map(|hash| query_language::identity::QueryId(hash.0))
    }
    /// Parse a reference, as written by a person or an agent or as stored.
    ///
    /// A part followed by a separator escapes it (docs/references.md#escapes), so a form
    /// splits at its first literal separator. `block:`, `attachment:` and
    /// `span:` end in numbers after their last `#` and split there, so what
    /// comes before needs no escape.
    pub fn parse(text: &str) -> Result<Self, ReferenceError> {
        let (kind, rest) = text
            .split_once(':')
            .ok_or_else(|| ReferenceError::NoKind(text.into()))?;
        let invalid = |why| ReferenceError::Invalid(text.into(), why);
        let nonempty = |value: &str| {
            if value.is_empty() {
                Err(ReferenceError::Incomplete(text.into()))
            } else {
                Ok(value.to_owned())
            }
        };
        let id = |error| ReferenceError::Id(text.into(), error);
        let number = |value: &str| -> Result<u64, ReferenceError> {
            if value.is_empty()
                || !value.bytes().all(|v| v.is_ascii_digit())
                || (value.len() > 1 && value.starts_with('0'))
            {
                return Err(invalid("expected a nonnegative integer"));
            }
            value
                .parse()
                .map_err(|_| invalid("integer is out of range"))
        };
        // An escaped part, read; nonempty as written.
        let part = |value: &str| -> Result<String, ReferenceError> {
            nonempty(value)?;
            escape::read(value)
                .map(|value| value.into_owned())
                .map_err(|_| invalid("escapes do not decode to UTF-8 text"))
        };
        let message = |value: &str| -> Result<MessageId, ReferenceError> {
            MessageId::parse(&part(value)?).map_err(id)
        };
        let revision = |value: &str| -> Result<RevisionReference, ReferenceError> {
            let (root, revision) = match value.split_once('@') {
                Some((root, revision)) => (part(root)?, Some(part(revision)?)),
                None => (part(value)?, None),
            };
            Ok(RevisionReference { root, revision })
        };
        Ok(match kind {
            "session" => Self::Session(SessionId::parse(rest).map_err(id)?),
            "message" => {
                if let Some((first, last)) = rest.split_once("..") {
                    Self::MessageRange {
                        first: message(first)?,
                        last: message(last)?,
                    }
                } else {
                    Self::Message(message(rest)?)
                }
            }
            "block" => {
                let (message, n) = rest
                    .rsplit_once('#')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                Self::Block {
                    message: MessageId::parse(message).map_err(id)?,
                    n: number(n)?,
                }
            }
            "tool" => {
                let (session, call) = rest
                    .split_once('#')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                Self::ToolCall(
                    SessionId::parse(&part(session)?).map_err(id)?,
                    nonempty(call)?,
                )
            }
            "document" => Self::Document(DocumentId::parse(rest).map_err(id)?),
            "event" => Self::Event(nonempty(rest)?),
            "run" => Self::Run(RunId::parse(rest).map_err(id)?),
            "request" => Self::Request(nonempty(rest)?),
            "attachment" => {
                let (message, place) = rest
                    .rsplit_once('#')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                let (block, attachment) = match place.split_once('.') {
                    Some((block, attachment)) => (number(block)?, number(attachment)?),
                    None => (number(place)?, 0),
                };
                Self::Attachment {
                    message: MessageId::parse(message).map_err(id)?,
                    block,
                    attachment,
                }
            }
            "annotation" => Self::Annotation(revision(rest)?),
            "alternate" => {
                let (reference, n) = match rest.split_once('#') {
                    Some((reference, n)) => (reference, Some(number(n)?)),
                    None => (rest, None),
                };
                Self::Alternate {
                    revision: revision(reference)?,
                    part: n,
                }
            }
            "page" => Self::Page(revision(rest)?),
            "role" => Self::Role(revision(rest)?),
            "query" => {
                let mut parameters = Vec::new();
                let key = if let Some((key, args)) = rest.split_once('(') {
                    let args = args
                        .strip_suffix(')')
                        .ok_or_else(|| invalid("query parameters need a closing parenthesis"))?;
                    if args.is_empty() {
                        return Err(invalid("query parameter list is empty"));
                    }
                    for arg in args.split(',') {
                        let (name, value) = arg
                            .split_once('=')
                            .ok_or_else(|| invalid("query parameter needs a name and value"))?;
                        let name = part(name)?;
                        if parameters.iter().any(|(existing, _)| existing == &name) {
                            return Err(invalid("query parameter is repeated"));
                        }
                        parameters.push((name, part(value)?));
                    }
                    part(key)?
                } else {
                    part(rest)?
                };
                Self::Query { key, parameters }
            }
            "result" => {
                let (value, row) = match rest.split_once('#') {
                    Some((value, row)) => (value, Some(number(row)?)),
                    None => (rest, None),
                };
                Self::Result {
                    id: part(value)?,
                    row,
                }
            }
            "delivery" => Self::Delivery(nonempty(rest)?),
            "file" => {
                let (path, commit) = rest
                    .split_once('@')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                Self::File {
                    path: part(path)?,
                    commit: nonempty(commit)?,
                }
            }
            "repo" => Self::Repo(nonempty(rest)?),
            "cwd" => Self::Cwd(nonempty(rest)?),
            "url" => {
                let (scheme, _) = rest
                    .split_once(':')
                    .ok_or_else(|| invalid("URL must be absolute"))?;
                if !scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                    || !scheme
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                {
                    return Err(invalid("URL scheme is invalid"));
                }
                Self::Url(rest.to_owned())
            }
            "sinex" => sinex_reference(text)?,
            kind if SINEX_LOCAL_KINDS.contains(&kind) => {
                return Err(ReferenceError::SinexLocal {
                    text: text.into(),
                    global: format!("sinex:{kind}/{rest}"),
                });
            }
            "span" => {
                let (container, range) = rest
                    .rsplit_once('#')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                let (unit, range) = range
                    .split_once('=')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                let unit = SpanUnit::from_name(unit).ok_or_else(|| invalid("unknown span unit"))?;
                let (start, end) = range
                    .split_once('-')
                    .ok_or_else(|| ReferenceError::Incomplete(text.into()))?;
                let (start, end) = (number(start)?, number(end)?);
                if start > end {
                    return Err(invalid("span end precedes its start"));
                }
                let container = Box::new(Self::parse(container)?);
                if !matches!(
                    container.as_ref(),
                    Self::Message(_)
                        | Self::Document(_)
                        | Self::Block { .. }
                        | Self::ToolCall(..)
                        | Self::Annotation(RevisionReference {
                            revision: Some(_),
                            ..
                        })
                        | Self::Alternate {
                            revision: RevisionReference {
                                revision: Some(_),
                                ..
                            },
                            part: Some(_),
                            ..
                        }
                ) {
                    return Err(invalid(
                        "span container must be a message, document, block, tool call, exact annotation or exact alternate part",
                    ));
                }
                Self::Span {
                    container,
                    unit,
                    start,
                    end,
                }
            }
            _ => return Err(ReferenceError::UnknownKind(text.into())),
        })
    }
    /// Parse a reference as written, including session shorthand for a declared origin.
    pub fn parse_with_origins(
        text: &str,
        declared_origin: impl FnOnce(&str) -> bool,
    ) -> Result<Self, ReferenceError> {
        Self::parse(text).or_else(|error| {
            if matches!(&error, ReferenceError::UnknownKind(_))
                && text
                    .split_once(':')
                    .is_some_and(|(origin, _)| declared_origin(origin))
            {
                SessionId::parse(text)
                    .map(Self::Session)
                    .map_err(|error| ReferenceError::Id(text.into(), error))
            } else {
                Err(error)
            }
        })
    }

    /// The direct container named by this address. Message/session membership
    /// and relationships requiring stored data are resolved by the store.
    pub fn container(&self) -> Option<Self> {
        match self {
            Self::Span { container, .. } => Some((**container).clone()),
            Self::Block { message, .. } => Some(Self::Message(message.clone())),
            Self::ToolCall(session, _) => Some(Self::Session(session.clone())),
            Self::Alternate {
                revision,
                part: Some(_),
            } => Some(Self::Alternate {
                revision: revision.clone(),
                part: None,
            }),
            Self::Result { id, row: Some(_) } => Some(Self::Result {
                id: id.clone(),
                row: None,
            }),
            _ => None,
        }
    }
    /// The session this names, or holds the tool call it names or spans.
    pub fn session(&self) -> Option<&SessionId> {
        match self {
            Self::Session(session) | Self::ToolCall(session, _) => Some(session),
            Self::Span { container, .. } => container.session(),
            _ => None,
        }
    }
    /// The message this names, or holds the block, attachment or span it names.
    pub fn message(&self) -> Option<&MessageId> {
        match self {
            Self::Message(message)
            | Self::Block { message, .. }
            | Self::Attachment { message, .. } => Some(message),
            Self::Span { container, .. } => container.message(),
            _ => None,
        }
    }
}
impl fmt::Display for Reference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(id) => write!(f, "session:{id}"),
            Self::Message(id) => f.write_str(&message_reference(&id.to_string())),
            Self::MessageRange { first, last } => {
                f.write_str("message:")?;
                escape::write(f, &first.to_string(), Part::Message)?;
                f.write_str("..")?;
                escape::write(f, &last.to_string(), Part::Message)
            }
            Self::Block { message, n } => write!(f, "block:{message}#{n}"),
            Self::ToolCall(session, call) => {
                f.write_str("tool:")?;
                escape::write(f, &session.to_string(), Part::ToolSession)?;
                write!(f, "#{call}")
            }
            Self::Document(id) => write!(f, "document:{id}"),
            Self::Event(id) => write!(f, "event:{id}"),
            Self::Run(id) => write!(f, "run:{id}"),
            Self::Request(id) => write!(f, "request:{id}"),
            Self::Attachment {
                message,
                block,
                attachment: 0,
            } => write!(f, "attachment:{message}#{block}"),
            Self::Attachment {
                message,
                block,
                attachment,
            } => write!(f, "attachment:{message}#{block}.{attachment}"),
            Self::Annotation(revision) => write!(f, "annotation:{revision}"),
            Self::Alternate { revision, part } => {
                write!(f, "alternate:{revision}")?;
                if let Some(n) = part {
                    write!(f, "#{n}")?;
                }
                Ok(())
            }
            Self::Page(revision) => write!(f, "page:{revision}"),
            Self::Role(revision) => write!(f, "role:{revision}"),
            Self::Query { key, parameters } => {
                f.write_str("query:")?;
                escape::write(f, key, Part::QueryKey)?;
                if !parameters.is_empty() {
                    f.write_str("(")?;
                    for (n, (name, value)) in parameters.iter().enumerate() {
                        if n > 0 {
                            f.write_str(",")?;
                        }
                        escape::write(f, name, Part::ParameterName)?;
                        f.write_str("=")?;
                        escape::write(f, value, Part::ParameterValue)?;
                    }
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::Result { id, row } => {
                f.write_str("result:")?;
                escape::write(f, id, Part::Result)?;
                if let Some(n) = row {
                    write!(f, "#{n}")?;
                }
                Ok(())
            }
            Self::Delivery(id) => write!(f, "delivery:{id}"),
            Self::File { path, commit } => {
                f.write_str("file:")?;
                escape::write(f, path, Part::FilePath)?;
                write!(f, "@{commit}")
            }
            Self::Repo(value) => write!(f, "repo:{value}"),
            Self::Cwd(value) => write!(f, "cwd:{value}"),
            Self::Url(value) => write!(f, "url:{value}"),
            Self::Sinex(object) => references::Reference::object(object.clone()).fmt(f),
            Self::Span {
                container,
                unit,
                start,
                end,
            } => write!(f, "span:{container}#{}={start}-{end}", unit.as_str()),
        }
    }
}
/// `message:<id>` for a stored message ID, as [`Reference::Message`] prints it.
pub fn message_reference(id: &str) -> String {
    let mut text = String::from("message:");
    escape::write(&mut text, id, Part::Message).expect("writing to a String does not fail");
    text
}
/// Whole objects leave revisions and positions for the Sinex reader to resolve.
fn sinex_reference(text: &str) -> Result<Reference, ReferenceError> {
    let parsed = references::Reference::parse(text)
        .map_err(|_| ReferenceError::Invalid(text.into(), "not a shared Sinex reference"))?;
    let references::Target::Object(object) = parsed.target() else {
        return Err(ReferenceError::Invalid(
            text.into(),
            "a Sinex reference names an object",
        ));
    };
    if object.product() != references::Product::Sinex {
        return Err(ReferenceError::UnknownKind(text.into()));
    }
    if object.revision().is_some() || parsed.selector().is_some() {
        return Err(ReferenceError::Invalid(
            text.into(),
            "a Sinex reference names a whole object; cite its text with a quote",
        ));
    }
    Ok(Reference::Sinex(object.clone()))
}

impl std::str::FromStr for Reference {
    type Err = ReferenceError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse(text)
    }
}
impl Serialize for Reference {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_newtype_struct("polylogue_reference", &self.to_string())
    }
}
impl<'de> Deserialize<'de> for Reference {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::parse(&String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}
#[cfg(test)]
mod tests;
