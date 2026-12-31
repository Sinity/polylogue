//! References in SQL, through the one parser and printer
//! ([`polylogue_model::Reference`]), so no statement takes reference text
//! apart or escapes an ID itself (docs/references.md#escapes):
//!
//! - `pl_reference(kind, id[, revision])`: the printed reference of a
//!   `message`, `document` or `delivery` ID, of an `annotation`,
//!   `alternate` or `page` root and optional revision, of a `tool` call in a
//!   session by its call ID, or of a `block` in a message by its number
//!   (NULL without the call ID or number);
//! - `pl_reference_page(reference)`: the root or name a `page:` reference
//!   without a revision holds; NULL otherwise;
//! - `pl_reference_message(reference)`: the message a reference names or
//!   holds the block, attachment or span it names; NULL otherwise;
//! - `pl_reference_kind(reference)`: the kind of a valid reference;
//! - `pl_reference_session(reference)`: the session a reference names or
//!   holds the tool call it names or spans; NULL otherwise.
//!
//! Text that has no valid reference reads as NULL in the extractors.

use super::FLAGS;
use polylogue_model::{MessageId, Reference, ReferenceKind, RevisionReference, SessionId};
use rusqlite::Connection;
use rusqlite::functions::Context;

pub(super) fn register(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_scalar_function("pl_reference", -1, FLAGS, |ctx| {
        let kind: String = ctx.get(0)?;
        let Some(id) = ctx.get::<Option<String>>(1)? else {
            return Ok(None);
        };
        let kind_named = ReferenceKind::from_name(&kind);
        // Within a session or message: the call's or block's own part.
        match kind_named {
            Some(ReferenceKind::Tool) => {
                let Some(call) = ctx.get::<Option<String>>(2)? else {
                    return Ok(None);
                };
                let session = SessionId::parse(&id).map_err(|error| {
                    rusqlite::Error::UserFunctionError(error.to_string().into())
                })?;
                return Ok(Some(Reference::ToolCall(session, call).to_string()));
            }
            Some(ReferenceKind::Block) => {
                // Sparse exports retain the original unsigned ordinal as
                // decimal text, including values above SQLite's i64 range.
                if ctx.len() < 3 {
                    return Ok(None);
                }
                let n = match ctx.get_raw(2) {
                    rusqlite::types::ValueRef::Null => return Ok(None),
                    rusqlite::types::ValueRef::Text(_) => {
                        crate::encoding::source_ordinal(&ctx.get::<String>(2)?).map_err(
                            |error| rusqlite::Error::UserFunctionError(error.to_string().into()),
                        )?
                    }
                    _ => ctx.get::<u64>(2)?,
                };
                let message = MessageId::parse(&id).map_err(|error| {
                    rusqlite::Error::UserFunctionError(error.to_string().into())
                })?;
                return Ok(Some(Reference::Block { message, n }.to_string()));
            }
            _ => {}
        }
        let revision = if ctx.len() > 2 { ctx.get(2)? } else { None };
        let reference = match kind_named {
            Some(ReferenceKind::Document) => Reference::Document(
                polylogue_model::DocumentId::parse(&id)
                    .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))?,
            ),
            Some(ReferenceKind::Delivery) => Reference::Delivery(id),
            Some(ReferenceKind::Message) => {
                return Ok(Some(polylogue_model::message_reference(&id)));
            }
            Some(ReferenceKind::Annotation) => {
                Reference::Annotation(RevisionReference { root: id, revision })
            }
            Some(ReferenceKind::Page) => Reference::Page(RevisionReference { root: id, revision }),
            Some(ReferenceKind::Study) => {
                Reference::Study(RevisionReference { root: id, revision })
            }
            Some(ReferenceKind::Alternate) => Reference::Alternate {
                revision: RevisionReference { root: id, revision },
                part: None,
            },
            _ => {
                return Err(rusqlite::Error::UserFunctionError(
                    format!("pl_reference has no kind {kind:?}").into(),
                ));
            }
        };
        Ok(Some(reference.to_string()))
    })?;
    conn.create_scalar_function("pl_reference_kind", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.map(|reference| reference.kind().as_str()))
    })?;
    conn.create_scalar_function("pl_reference_message", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| reference.message().map(ToString::to_string)))
    })?;
    conn.create_scalar_function("pl_reference_page", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::Page(RevisionReference {
                root,
                revision: None,
            }) => Some(root),
            _ => None,
        }))
    })?;
    conn.create_scalar_function("pl_reference_revision", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::Annotation(RevisionReference { revision, .. }) => revision,
            _ => None,
        }))
    })?;
    // Only a reference that names the record and no revision of it.
    conn.create_scalar_function("pl_reference_root", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::Annotation(RevisionReference {
                root,
                revision: None,
            }) => Some(root),
            _ => None,
        }))
    })?;
    conn.create_scalar_function("pl_reference_session", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| reference.session().map(ToString::to_string)))
    })?;
    Ok(())
}

fn parsed(ctx: &Context<'_>) -> rusqlite::Result<Option<Reference>> {
    Ok(ctx
        .get::<Option<String>>(0)?
        .and_then(|text| Reference::parse(&text).ok()))
}
