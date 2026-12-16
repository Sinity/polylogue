//! Read authored effects as their unchanged whole immutable request.
use crate::Error;
use polylogue_model::{
    Reference, RevisionReference,
    bundle::Record,
    read::{AuthoredSelection, LayoutFacts},
};
use polylogue_store::{
    Reader,
    read::authored_read::{AuthoredRead, AuthoredReadIssue},
};

type VisitRecord<'a> = dyn FnMut(Record, LayoutFacts) -> Result<bool, Error> + 'a;

pub(super) fn reference(
    reader: &Reader<'_>,
    reference: &Reference,
    visit: &mut VisitRecord<'_>,
) -> Result<bool, Error> {
    match reader.authored_record(reference)? {
        Some(AuthoredRead::Local { selected, record }) => visit(
            Record::Authored(record),
            LayoutFacts {
                authored: Some(AuthoredSelection { selected }),
                ..Default::default()
            },
        ),
        Some(AuthoredRead::Incomplete { issue }) => match (issue, reference) {
            (
                AuthoredReadIssue::MissingAssociation | AuthoredReadIssue::UnresolvedRevision,
                Reference::Annotation(revision),
            ) => direct_annotation(reader, revision, visit),
            (issue, _) => Err(Error::not_yet_available(issue)),
        },
        None => Err(Error::not_found(format!(
            "no authored record for {reference}"
        ))),
    }
}

fn direct_annotation(
    reader: &Reader<'_>,
    revision: &RevisionReference,
    visit: &mut VisitRecord<'_>,
) -> Result<bool, Error> {
    let row = reader
        .annotation(revision)?
        .ok_or_else(|| Error::not_found(format!("no annotation:{revision}")))?;
    let record = Record::Annotation(Box::new(polylogue_model::annotation::AnnotationRecord {
        reference: row.fact.reference().to_string(),
        annotation: row.fact,
    }));
    visit(record, LayoutFacts::default())
}

/// Expand only sources present in the exported reading. In particular a
/// single-block export must not disclose notes on other blocks.
pub(super) fn related(
    reader: &Reader<'_>,
    record: &Record,
    options: &polylogue_model::read::ReadOptions,
    mut send: impl FnMut(Record) -> Result<(), Error>,
) -> Result<(), Error> {
    use std::ops::ControlFlow;
    if !options.annotations() {
        return Ok(());
    }
    let mut export = |source: Reference| {
        let mut result = Ok(());
        let flow = reader.visit_bundle_revisions(&source, options.annotation_at(), |revision| {
            match reference(reader, &revision, &mut |record, _facts| {
                send(record)?;
                Ok(true)
            }) {
                Ok(_) => Ok(ControlFlow::Continue(())),
                Err(error) => {
                    result = Err(error);
                    Ok(ControlFlow::Break(()))
                }
            }
        })?;
        debug_assert_eq!(flow.is_break(), result.is_err());
        result
    };
    let mut annotation = |fact: &polylogue_model::annotation::AnnotationFact| {
        export(fact.reference())?;
        if fact.kind == polylogue_model::annotation::AnnotationKind::Page {
            export(polylogue_model::page::page_reference(&fact.root))?;
        }
        Ok::<_, Error>(())
    };
    match record {
        Record::Session(row) => export(Reference::Session(row.session.id.clone()))?,
        Record::Message(row) => {
            export(Reference::Message(row.message.id.clone()))?;
            for (n, block) in row.block_ordinals.iter().zip(&row.message.blocks) {
                export(Reference::Block {
                    message: row.message.id.clone(),
                    n: *n,
                })?;
                if let polylogue_model::Block::ToolCall {
                    call_id: Some(id), ..
                } = block
                {
                    export(Reference::ToolCall(row.owner.clone(), id.clone()))?;
                }
            }
        }
        Record::Annotation(row) => annotation(&row.annotation)?,
        Record::Authored(row) => {
            for fact in &row.prepared.effect.annotations {
                annotation(fact)?;
            }
        }
        _ => {}
    }
    Ok(())
}
