//! Natural archive addresses. Parsing does not read an archive or resolve a
//! shorthand; an address may name a target that has not arrived yet.
pub mod annotation_revisions;
mod span;
pub use span::{
    SpanBounds, SpanError, TEXT_BODY_SEPARATOR, TextBodyError, TextBodyOffsets, text_body,
};

use crate::{DocumentId, IdError, MessageId, RunId, SessionId};
pub use references::local::TextUnit as SpanUnit;
use references::local::{self, Body, Form, KeySeparator};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use std::fmt;

stored_names! {
    /// Polylogue's reference vocabulary and the kinds visible to callers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ReferenceKind {
        Session => "session",
        Message => "message",
        Block => "block",
        Tool => "tool",
        Document => "document",
        Event => "event",
        Run => "run",
        Request => "request",
        Attachment => "attachment",
        Annotation => "annotation",
        Alternate => "alternate",
        Page => "page",
        Role => "role",
        Study => "study",
        Query => "query",
        Result => "result",
        Delivery => "delivery",
        File => "file",
        Repo => "repo",
        Cwd => "cwd",
        Url => "url",
        Sinex => "sinex",
        Span => "span",
    }
}

impl ReferenceKind {
    fn local_form(self) -> Option<Form> {
        Some(match self {
            Self::Session
            | Self::Document
            | Self::Event
            | Self::Run
            | Self::Request
            | Self::Delivery
            | Self::Repo
            | Self::Cwd => Form::Literal,
            Self::Message => Form::Range,
            Self::Block => Form::Ordinal,
            Self::Tool => Form::Key(KeySeparator::Hash),
            Self::Attachment => Form::OrdinalPair,
            Self::Annotation | Self::Page | Self::Role | Self::Study => Form::Revision,
            Self::Alternate => Form::RevisionPart,
            Self::Query => Form::Invocation,
            Self::Result => Form::ResultRow,
            Self::File => Form::Key(KeySeparator::At),
            Self::Url => Form::AbsoluteUrl,
            Self::Span => Form::Span,
            Self::Sinex => return None,
        })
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
        self.body(None).fmt(f)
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
    Study(RevisionReference),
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
    /// Classify a written prefix without resolving its body. Query fields
    /// with the same name are disambiguated by the query catalog and row unit.
    pub fn written_kind(
        text: &str,
        declared_origin: impl FnOnce(&str) -> bool,
    ) -> Option<ReferenceKind> {
        let (prefix, _) = local::split(text)?;
        ReferenceKind::from_name(prefix)
            .or_else(|| declared_origin(prefix).then_some(ReferenceKind::Session))
    }

    /// Parse a natural archive address without looking it up.
    pub fn parse(text: &str) -> Result<Self, ReferenceError> {
        Self::parse_with_origins(text, |_| false)
    }

    /// In selection contexts a declared origin also supplies a short session
    /// form. An origin's native ID remains literal, including percent escapes.
    pub fn parse_with_origins(
        text: &str,
        declared_origin: impl FnOnce(&str) -> bool,
    ) -> Result<Self, ReferenceError> {
        let (prefix, tail) =
            local::split(text).ok_or_else(|| ReferenceError::NoKind(text.into()))?;
        if let Some(kind) = ReferenceKind::from_name(prefix) {
            return Self::from_local(text, kind, tail);
        }
        if SINEX_LOCAL_KINDS.contains(&prefix) {
            return Err(ReferenceError::SinexLocal {
                text: text.into(),
                global: format!("sinex:{prefix}/{tail}"),
            });
        }
        if declared_origin(prefix) {
            return SessionId::parse(text)
                .map(Self::Session)
                .map_err(|error| ReferenceError::Id(text.into(), error));
        }
        Err(ReferenceError::UnknownKind(text.into()))
    }

    fn from_local(text: &str, kind: ReferenceKind, tail: &str) -> Result<Self, ReferenceError> {
        use ReferenceKind as Kind;
        let Some(form) = kind.local_form() else {
            return sinex_reference(text);
        };
        let syntax = |error| match error {
            local::Error::Incomplete => ReferenceError::Incomplete(text.into()),
            local::Error::Invalid(why) => ReferenceError::Invalid(text.into(), why),
        };
        let id_error = |error| ReferenceError::Id(text.into(), error);
        let message = |id: &str| MessageId::parse(id).map_err(id_error);
        let revision = |root: Cow<'_, str>, revision: Option<Cow<'_, str>>| RevisionReference {
            root: root.into_owned(),
            revision: revision.map(Cow::into_owned),
        };
        Ok(match (kind, form.parse(tail).map_err(syntax)?) {
            (Kind::Session, Body::Literal(id)) => {
                Self::Session(SessionId::parse(&id).map_err(id_error)?)
            }
            (Kind::Message, Body::Range { first, last: None }) => Self::Message(message(&first)?),
            (
                Kind::Message,
                Body::Range {
                    first,
                    last: Some(last),
                },
            ) => Self::MessageRange {
                first: message(&first)?,
                last: message(&last)?,
            },
            (Kind::Block, Body::Ordinal { id, n }) => Self::Block {
                message: message(&id)?,
                n,
            },
            (Kind::Tool, Body::Key { id, key, .. }) => {
                Self::ToolCall(SessionId::parse(&id).map_err(id_error)?, key.into_owned())
            }
            (Kind::Document, Body::Literal(id)) => {
                Self::Document(DocumentId::parse(&id).map_err(id_error)?)
            }
            (Kind::Run, Body::Literal(id)) => Self::Run(RunId::parse(&id).map_err(id_error)?),
            (
                Kind::Event | Kind::Request | Kind::Delivery | Kind::Repo | Kind::Cwd,
                Body::Literal(id),
            ) => {
                local::nonempty(&id).map_err(syntax)?;
                let id = id.into_owned();
                match kind {
                    Kind::Event => Self::Event(id),
                    Kind::Request => Self::Request(id),
                    Kind::Delivery => Self::Delivery(id),
                    Kind::Repo => Self::Repo(id),
                    Kind::Cwd => Self::Cwd(id),
                    _ => unreachable!(),
                }
            }
            (Kind::Attachment, Body::OrdinalPair { id, first, second }) => Self::Attachment {
                message: message(&id)?,
                block: first,
                attachment: second,
            },
            (
                Kind::Annotation,
                Body::Revision {
                    root,
                    revision: version,
                    ..
                },
            ) => Self::Annotation(revision(root, version)),
            (
                Kind::Alternate,
                Body::Revision {
                    root,
                    revision: version,
                    part,
                },
            ) => Self::Alternate {
                revision: revision(root, version),
                part,
            },
            (
                Kind::Page,
                Body::Revision {
                    root,
                    revision: version,
                    ..
                },
            ) => Self::Page(revision(root, version)),
            (
                Kind::Role,
                Body::Revision {
                    root,
                    revision: version,
                    ..
                },
            ) => Self::Role(revision(root, version)),
            (
                Kind::Study,
                Body::Revision {
                    root,
                    revision: version,
                    ..
                },
            ) => Self::Study(revision(root, version)),
            (Kind::Query, Body::Invocation { key, parameters }) => Self::Query {
                key: key.into_owned(),
                parameters: parameters
                    .into_iter()
                    .map(|(name, value)| (name.into_owned(), value.into_owned()))
                    .collect(),
            },
            (Kind::Result, Body::ResultRow { id, row }) => Self::Result {
                id: id.into_owned(),
                row,
            },
            (Kind::File, Body::Key { id, key, .. }) => Self::File {
                path: id.into_owned(),
                commit: key.into_owned(),
            },
            (Kind::Url, Body::Literal(url)) => Self::Url(url.into_owned()),
            (
                Kind::Span,
                Body::Span {
                    container,
                    unit,
                    start,
                    end,
                },
            ) => Self::Span {
                container: Box::new(Self::span_container(text, &container)?),
                unit,
                start,
                end,
            },
            _ => unreachable!("local form for {}", kind.as_str()),
        })
    }

    fn span_container(text: &str, container: &str) -> Result<Self, ReferenceError> {
        let invalid = || {
            ReferenceError::Invalid(
                text.into(),
                "span container must be a message, document, block, tool call, exact annotation or exact alternate part",
            )
        };
        let (prefix, tail) = local::split(container).ok_or_else(invalid)?;
        // Decide which kinds can supply text before parsing the inner address.
        let kind = ReferenceKind::from_name(prefix).ok_or_else(invalid)?;
        if !matches!(
            kind,
            ReferenceKind::Message
                | ReferenceKind::Document
                | ReferenceKind::Block
                | ReferenceKind::Tool
                | ReferenceKind::Annotation
                | ReferenceKind::Alternate
        ) {
            return Err(invalid());
        }
        let reference = Self::from_local(container, kind, tail)?;
        match reference {
            Self::Message(_)
            | Self::Document(_)
            | Self::Block { .. }
            | Self::ToolCall(..)
            | Self::Annotation(RevisionReference {
                revision: Some(_), ..
            })
            | Self::Alternate {
                revision:
                    RevisionReference {
                        revision: Some(_), ..
                    },
                part: Some(_),
            } => Ok(reference),
            _ => Err(invalid()),
        }
    }

    pub fn kind(&self) -> ReferenceKind {
        use ReferenceKind as Kind;
        match self {
            Self::Session(_) => Kind::Session,
            Self::Message(_) | Self::MessageRange { .. } => Kind::Message,
            Self::Block { .. } => Kind::Block,
            Self::ToolCall(..) => Kind::Tool,
            Self::Document(_) => Kind::Document,
            Self::Event(_) => Kind::Event,
            Self::Run(_) => Kind::Run,
            Self::Request(_) => Kind::Request,
            Self::Attachment { .. } => Kind::Attachment,
            Self::Annotation(_) => Kind::Annotation,
            Self::Alternate { .. } => Kind::Alternate,
            Self::Page(_) => Kind::Page,
            Self::Role(_) => Kind::Role,
            Self::Study(_) => Kind::Study,
            Self::Query { .. } => Kind::Query,
            Self::Result { .. } => Kind::Result,
            Self::Delivery(_) => Kind::Delivery,
            Self::File { .. } => Kind::File,
            Self::Repo(_) => Kind::Repo,
            Self::Cwd(_) => Kind::Cwd,
            Self::Url(_) => Kind::Url,
            Self::Sinex(_) => Kind::Sinex,
            Self::Span { .. } => Kind::Span,
        }
    }

    /// Kept result selections use the query language's literal identity and
    /// the immutable stored row order.
    pub fn selection_text(&self) -> String {
        if let Self::Result { id, row } = self {
            let source =
                query_language::format::result_source(id, query_language::ast::ResultPart::Rows);
            return match row {
                Some(row) => format!("{source} | offset {row} | limit 1"),
                None => source,
            };
        }
        self.to_string()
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
    /// Whether the archive holds text for this reference, so a link to it
    /// records the text's hash and its state is checked at read. Any other
    /// reference is outside: never checked.
    pub fn holds_text(&self) -> bool {
        matches!(
            self,
            Self::Session(_)
                | Self::Message(_)
                | Self::Block { .. }
                | Self::Document(_)
                | Self::MessageRange { .. }
                | Self::Span { .. }
                | Self::Annotation(_)
                | Self::Alternate { .. }
        )
    }
    /// Whether it names something by its identity alone, whose text can be
    /// partly unrecorded without putting in doubt what is named.
    pub fn names_whole(&self) -> bool {
        matches!(
            self,
            Self::Session(_) | Self::Message(_) | Self::MessageRange { .. } | Self::Document(_)
        )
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
impl RevisionReference {
    fn body(&self, part: Option<u64>) -> Body<'_> {
        Body::Revision {
            root: self.root.as_str().into(),
            revision: self.revision.as_deref().map(Cow::Borrowed),
            part,
        }
    }
}

impl fmt::Display for Reference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let body = match self {
            Self::Session(id) => Body::Literal(id.to_string().into()),
            Self::Message(id) => Body::Range {
                first: id.to_string().into(),
                last: None,
            },
            Self::MessageRange { first, last } => Body::Range {
                first: first.to_string().into(),
                last: Some(last.to_string().into()),
            },
            Self::Block { message, n } => Body::Ordinal {
                id: message.to_string().into(),
                n: *n,
            },
            Self::ToolCall(session, call) => Body::Key {
                id: session.to_string().into(),
                key: call.as_str().into(),
                separator: KeySeparator::Hash,
            },
            Self::Document(id) => Body::Literal(id.to_string().into()),
            Self::Run(id) => Body::Literal(id.as_str().into()),
            Self::Event(id)
            | Self::Request(id)
            | Self::Delivery(id)
            | Self::Repo(id)
            | Self::Cwd(id)
            | Self::Url(id) => Body::Literal(id.as_str().into()),
            Self::Attachment {
                message,
                block,
                attachment,
            } => Body::OrdinalPair {
                id: message.to_string().into(),
                first: *block,
                second: *attachment,
            },
            Self::Annotation(revision)
            | Self::Page(revision)
            | Self::Role(revision)
            | Self::Study(revision) => revision.body(None),
            Self::Alternate { revision, part } => revision.body(*part),
            Self::Query { key, parameters } => Body::Invocation {
                key: key.as_str().into(),
                parameters: parameters
                    .iter()
                    .map(|(name, value)| (name.as_str().into(), value.as_str().into()))
                    .collect(),
            },
            Self::Result { id, row } => Body::ResultRow {
                id: id.as_str().into(),
                row: *row,
            },
            Self::File { path, commit } => Body::Key {
                id: path.as_str().into(),
                key: commit.as_str().into(),
                separator: KeySeparator::At,
            },
            Self::Sinex(object) => return object.fmt(f),
            Self::Span {
                container,
                unit,
                start,
                end,
            } => Body::Span {
                container: container.to_string().into(),
                unit: *unit,
                start: *start,
                end: *end,
            },
        };
        local::written(self.kind().as_str(), body).fmt(f)
    }
}

/// Format a stored message ID from a raw column without resolving it.
pub fn message_reference(id: &str) -> String {
    local::written(
        ReferenceKind::Message.as_str(),
        Body::Range {
            first: id.into(),
            last: None,
        },
    )
    .to_string()
}

/// Whole objects leave revisions and positions for the Sinex reader to resolve.
fn sinex_reference(text: &str) -> Result<Reference, ReferenceError> {
    use references::{Object, ObjectError, Product};
    match Object::parse(text) {
        Ok(object) if object.product() == Product::Sinex => Ok(Reference::Sinex(object)),
        Ok(_) => Err(ReferenceError::UnknownKind(text.into())),
        Err(ObjectError::NotWhole(_)) => Err(ReferenceError::Invalid(
            text.into(),
            "a Sinex reference names a whole object; cite its text with a quote",
        )),
        Err(_) => Err(ReferenceError::Invalid(
            text.into(),
            "not a shared Sinex reference",
        )),
    }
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
