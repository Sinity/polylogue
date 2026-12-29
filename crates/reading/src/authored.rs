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

pub(super) fn observations(
    reader: &Reader<'_>,
    at: polylogue_model::Timestamp,
    record: &Record,
    facts: &mut LayoutFacts,
    rendering: &super::Rendering<'_>,
) -> Result<(), Error> {
    use polylogue_model::{annotation::AnnotationKind, read::ClaimCheck};
    let annotations = match record {
        Record::Authored(row) => row.prepared.effect.annotations.as_slice(),
        Record::Annotation(row) => std::slice::from_ref(&row.annotation),
        _ => return Ok(()),
    };
    for note in annotations {
        if reader.is_concurrent_head_at(
            &note.root,
            &note.id,
            rendering.request.options.annotation_at(),
        )? {
            facts
                .concurrent_roots
                .insert(note.id.clone(), note.root.clone());
        }
        if note.kind == AnnotationKind::Method {
            let method = serde_json::from_value(note.value.clone().unwrap_or_default())
                .map_err(|error| Error::BadValue(error.to_string()))?;
            facts
                .methods
                .insert(note.id.clone(), (rendering.assess_method)(&method)?);
            continue;
        }
        if note.kind == AnnotationKind::Forecast {
            facts
                .resolutions
                .insert(note.id.clone(), reader.forecast_resolution(note)?);
        }
        let question = note
            .value
            .as_ref()
            .and_then(|v| match note.kind {
                AnnotationKind::Forecast | AnnotationKind::Finding | AnnotationKind::Claim => {
                    v.pointer("/check/query")
                }
                _ => None,
            })
            .and_then(|v| v.as_str())
            .and_then(|s| Reference::parse(s).ok())
            .and_then(|r| r.query_id());
        if let Some(id) = question {
            facts
                .registrations
                .insert(note.id.clone(), reader.registration(id, at)?);
        }
        if !matches!(note.kind, AnnotationKind::Claim | AnnotationKind::Finding) {
            continue;
        }
        let result = match note
            .value
            .as_ref()
            .and_then(|value| value.get("check"))
            .filter(|v| !v.is_null())
        {
            None => ClaimCheck::Unchecked,
            Some(value) => serde_json::from_value(value.clone()).map_or(
                ClaimCheck::Unknown {
                    reason: "malformed check".into(),
                },
                |check| (rendering.check_claim)(&check),
            ),
        };
        facts.checks.insert(note.id.clone(), result);
    }
    Ok(())
}
