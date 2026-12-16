//! References in SQL, through the one parser and printer
//! ([`polylogue_model::Reference`]), so no statement takes reference text
//! apart or escapes an ID itself (docs/references.md#escapes):
//!
//! - `pl_reference(kind, id[, revision])`: the printed reference of a
//!   `message` ID, or of an `annotation`, `alternate` or `page` root and
//!   optional revision;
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
use polylogue_model::{Reference, ReferenceKind, RevisionReference};
use rusqlite::Connection;
use rusqlite::functions::Context;

pub(super) fn register(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_scalar_function("pl_reference", -1, FLAGS, |ctx| {
        let kind: String = ctx.get(0)?;
        let Some(id) = ctx.get::<Option<String>>(1)? else {
            return Ok(None);
        };
        let revision = if ctx.len() > 2 { ctx.get(2)? } else { None };
        let reference = match ReferenceKind::from_name(&kind) {
            Some(ReferenceKind::Message) => {
                return Ok(Some(polylogue_model::message_reference(&id)));
            }
            Some(ReferenceKind::Annotation) => {
                Reference::Annotation(RevisionReference { root: id, revision })
            }
            Some(ReferenceKind::Page) => Reference::Page(RevisionReference { root: id, revision }),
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
    conn.create_scalar_function("pl_range_endpoint", 2, FLAGS, |ctx| {
        let last: bool = ctx.get(1)?;
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::MessageRange { first, last: end } => {
                Some(if last { end } else { first }.to_string())
            }
            _ => None,
        }))
    })?;
    conn.create_scalar_function("pl_reference_block", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::Block { n, .. } => Some(n.to_string()),
            Reference::Span { container, .. } => match *container {
                Reference::Block { n, .. } => Some(n.to_string()),
                _ => None,
            },
            _ => None,
        }))
    })?;
    conn.create_scalar_function("pl_reference_call", 1, FLAGS, |ctx| {
        Ok(parsed(ctx)?.and_then(|reference| match reference {
            Reference::ToolCall(_, id) => Some(id),
            _ => None,
        }))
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
