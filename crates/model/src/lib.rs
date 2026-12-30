//! Types every Polylogue crate shares, their rules and
//! crash-safe file replacement.

#[macro_use]
mod stored_names;
#[macro_use]
mod time;
pub use stored_names::StoredName;

mod helpers;
pub use helpers::{JsonExt, LockExt, observe_threads, spawn_named, unpoisoned};
pub mod cause;
pub use cause::{
    CaughtPanic, Cause, ChainFailure, ChainFailureKind, Failure, HasCause, caught,
    install_panic_hook,
};
pub mod failure;
pub use failure::{Code, Names, Reason};

pub mod annotation;
pub mod attachment_binding;
pub mod authored;
pub mod authorship;
pub mod batch;
mod block;
pub mod bundle;
pub mod capture;
pub mod capture_log;
pub mod chain;
pub mod chat;
pub mod clock;
pub mod cloud;
pub mod missing;
mod read_position;
pub use clock::WallClock;
pub mod command;
pub mod context;
pub mod delivery;
mod document;
mod event;
mod id;
pub mod injection;
pub mod live;
pub mod markdown;
pub mod markup;
pub mod saved_result;
pub use injection::{HookContextEmission, ParsedHookField};
mod message;
pub mod money;
pub mod place;
pub mod price;
pub mod quotation;
pub use place::{DirectoryStatement, DirectoryWas, RepositoryIdentity};
pub mod query_objects;
mod quota;
mod reference;
pub mod saved_queries;
pub use reference::{
    Reference, ReferenceError, ReferenceKind, RevisionReference, SINEX_LOCAL_KINDS, SpanBounds,
    SpanError, SpanUnit, TEXT_BODY_SEPARATOR, TextBodyError, TextBodyOffsets, annotation_revisions,
    is_query_hash, message_reference, text_body,
};
pub mod read;
mod route;
pub use route::{FieldGroup, FinishState, Route};
mod alternate;
mod session;
pub mod session_order;
pub mod settings;
pub mod sql_text;
pub mod statement;
mod usage;
pub mod user;
pub use alternate::{
    Alternate, AlternateEffect, AlternateKind, AlternatePart, AlternateRelation, NewAlternate,
    NewAlternatePart,
};

pub use batch::{
    Alias, BackgroundUpdate, CountMismatch, DocumentRow, EventRow, ExtractedBlob, HeldFields,
    IdKind, JsonType, MessageAttributes, MessageRow, OrderKey, Output, RecordCounts, RecordOutcome,
    StoredField, UnexpectedField,
};
pub use block::{
    Attachment, AttachmentDirection, AttachmentFailure, Block, BlockKind, CallOutcome, ErrorReason,
    OMITTED_TEXT, OutputFile, ToolAction, ToolOutcome, UnknownReason,
};
pub use delivery::{DELIVERY_STATES, DeliveryEvent, DeliveryOutcome, DeliverySender};
pub use document::{Document, DocumentAuthorship, DocumentPurpose};
pub use event::{
    CompactionBoundary, CopyMode, CopyObservation, CopyRun, Event, KeptRange, LINK_KIND_NAMES,
    LINK_REASON_NAMES, Link, LinkKind, MicrocompactionBoundary, PrefixSource, ReferenceReason,
};
pub use id::{
    BlobHash, DocumentId, IdError, MessageId, NativeId, Origin, RunId, SessionId, is_uuid,
};
pub use read_position::{FeedPosition, ReadPosition};
pub mod reports;
pub use authorship::Author;
pub use message::{
    ApiError, Attribution, Message, Production, PromptKind, Role, ServerToolUse, WrittenBy,
    from_peer, is_harness_message, is_prompt,
};
pub use reports::{QuotaReport, UsageReport};
pub use session::{
    SESSION_URL_EVENT, Session, SessionKind, Title, TitleSource, session_url, session_url_of,
    session_url_reference,
};
pub use time::{
    Precision, SourceTime, TimeAccuracy, TimeAccuracyError, TimeQuality, Timestamp, local_clock,
    local_day, local_minute, rfc3339_in,
};
pub mod text;
pub use price::{Catalog, Price, Rate};
pub use quota::{FIVE_HOUR_MINUTES, QuotaLimit, QuotaSample, QuotaWindow, WEEK_MINUTES};
pub use usage::Usage;

/// Opaque JSON kept exactly as the source wrote it. Numbers are lossless
/// (`serde_json` with `arbitrary_precision`).
pub type Json = serde_json::Value;

pub mod derived;

macro_rules! string_schema {
    ($($type:ty),* $(,)?) => { $(
        impl schemars::JsonSchema for $type {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                stringify!($type).into()
            }
            fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
                <String as schemars::JsonSchema>::json_schema(generator)
            }
        }
    )* };
}
string_schema!(
    Origin, SessionId, MessageId, DocumentId, BlobHash, RunId, Reference, Author
);

pub mod notice;
pub mod page;
