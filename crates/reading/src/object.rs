//! Accepted object reads share the stored begin and outcome records and the output codecs.
use super::ReadRequest;
use super::*;
use polylogue_model::Reason;
use polylogue_model::{Reference, query_objects::*};

pub(super) fn target(request: &ReadRequest) -> Option<Result<Reference, Error>> {
    let target = &request.target;
    use polylogue_model::ReferenceKind as Kind;
    matches!(
        Reference::written_kind(target, |_| false),
        Some(Kind::Request | Kind::Run | Kind::Alternate)
    )
    .then(|| {
        Reference::parse(target).map_err(|error| {
            Error::from(Reason::BadReference {
                text: target.clone(),
                problem: error.to_string(),
            })
        })
    })
}

pub(super) fn run_view(view: View, reference: &Reference) -> Result<(), ReadError> {
    if matches!(view, View::Transcript | View::Raw) {
        return Ok(());
    }
    Err(ReadError::UnsupportedTarget {
        view,
        target: reference.to_string(),
        accepted_views: vec![View::Transcript, View::Raw],
    })
}

fn execute<T>(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<crate::operation::Context>,
    reference: Reference,
    run: impl FnOnce(
        ReadRecord,
        ReadSnapshot,
        ReadHeader,
        ReadFooter,
        &LayoutFacts,
        polylogue_model::BlobHash,
    ) -> Result<(T, Option<ReadyCall>), Error>,
) -> Result<T, Error> {
    let (reading, _) = reading(request)?;
    let options = &reading.options;
    let format = reading.format;
    let budget = reading.budget;
    let delivery = request.delivery;
    if matches!(&reference, Reference::Run(_)) {
        run_view(options.view, &reference)?;
    }
    let prepared = reader.prepare_object_read(&reference)?;
    let content_hash = prepared.content_hash();
    let record = prepared.into_record()?;
    let is_run = matches!(&record, polylogue_store::read::ObjectRecord::Run(_));
    let scope = reader.scope_token();
    let positions = reader.read_position()?;
    let binding = ObjectExecutionBinding {
        reference: reference.clone(),
        content_hash,
        access_fingerprint: None,
        versions: operation.cursor_versions(),
        presentation: ExecutionPresentation::Read {
            options: Box::new(options.clone()),
            delivery,
            format,
            page_budget: budget,
        },
        accepted_request: operation
            .invocation()
            .accepted_value()
            .map_err(Error::internal)?,
    };
    binding.validate().map_err(Error::internal)?;
    let id = crate::operation::new_run_id();
    let hash = binding.hash().map_err(Error::internal)?;
    let begin = operation.invocation().begin_run(
        id.clone(),
        None,
        positions.clone(),
        RunBinding::OriginalObject {
            execution: Box::new(binding),
        },
    );
    let writer = services
        .writer()
        .ok_or_else(|| Error::not_yet_available("the read's run record is unavailable"))?;
    reader.check()?;
    scope.check()?;
    crate::execution::record(
        &writer,
        operation.invocation().parent_lifetime(),
        vec![],
        begin,
        hash,
        || services.requests().now(),
        || {
            reader.check()?;
            scope.check()?;
            let run_reference = Reference::Run(id.clone()).to_string();
            let snapshot = ReadSnapshot {
                selection: BundleSelection::fixed(vec![reference.clone()])
                    .map_err(Error::internal)?,
                selector: request.target.clone(),
                execution: Some(id.clone()),
                ran_at: operation.invocation().at,
                read_position: positions,
                missing: services.missing(reader)?,
                enabled_alternates: vec![],
                author: operation.invocation().authorship.author.clone(),
                notes: vec![],
                incomplete: vec![],
            };
            let header = ReadHeader {
                target: if is_run {
                    reference.to_string()
                } else {
                    run_reference
                },
                view: options.view,
                title: ValueState::NotApplicable,
                kind: HeaderKind::Record {
                    record_type: if is_run { "run" } else { "accepted_request" }.into(),
                },
                figures: vec![],
                zone: Some(operation.clock.day.zone_name().to_owned()),
                snapshot: None,
                options: None,
            };
            let facts = LayoutFacts {
                authored: if !is_run {
                    Some(AuthoredSelection {
                        selected: reference.clone(),
                    })
                } else {
                    None
                },
                ..Default::default()
            };
            let mut footer = ReadFooter::default();
            // A request the view hides (annotations off) counts as no record.
            let mut hidden = false;
            let projected = match record {
                polylogue_store::read::ObjectRecord::Request(record) => {
                    let shown = output::project(
                        records::SelectedRecord::from(*record),
                        options,
                        &facts,
                        false,
                        &mut footer,
                    )?;
                    hidden = shown.is_none();
                    shown.unwrap_or(ReadRecord::Presentation { parts: vec![] })
                }
                polylogue_store::read::ObjectRecord::Run(record) => {
                    let kind = if options.view == View::Raw {
                        ItemKind::Other {
                            type_name: "run".into(),
                            data: serde_json::to_value(&record).map_err(Error::internal)?,
                        }
                    } else {
                        if let Some(query_id) = record.run.query_id
                            && question_is_readable(reader, query_id)?
                        {
                            let query = Reference::Query {
                                key: query_id.to_string(),
                                parameters: vec![],
                            };
                            footer.next = Some(ReadyCall {
                                request: command_surface::RunnableRequest::new(
                                    "rows",
                                    serde_json::json!({"selection":query.to_string()}),
                                    format!("{id}-question"),
                                ),
                            });
                        }
                        ItemKind::Card {
                            card: Box::new(Card::Run {
                                query_id: record.run.query_id.map(|query_id| Reference::Query {
                                    key: query_id.to_string(),
                                    parameters: vec![],
                                }),
                                read_position: record.run.read_position.clone(),
                                author: record.run.authorship.author.clone(),
                                count: record.outcome.as_ref().and_then(|outcome| outcome.count),
                                exact: record.outcome.as_ref().map(|outcome| outcome.exact),
                                outcome: record
                                    .outcome
                                    .as_ref()
                                    .map(|outcome| outcome.outcome.clone()),
                            }),
                        }
                    };
                    ReadRecord::Presentation {
                        parts: vec![ReadPart::Item(ReadItem {
                            source: Source::record(reference.to_string()),
                            kind,
                        })],
                    }
                }
            };
            let (value, next) = run(projected, snapshot, header, footer, &facts, content_hash)?;
            reader.check()?;
            scope.check()?;
            Ok(crate::execution::InvocationResult {
                value,
                count: Some(if hidden { 0 } else { 1 }),
                exact: true,
                next: if is_run { next } else { None },
            })
        },
    )
}

fn record_kind(reference: &Reference) -> ReadRecordKind {
    if matches!(reference, Reference::Run(_)) {
        ReadRecordKind::Run
    } else {
        ReadRecordKind::Authored
    }
}

pub(super) fn page(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    reference: Reference,
) -> Result<ReadPage, Error> {
    let kind = record_kind(&reference);
    execute(
        reader,
        services,
        request,
        operation,
        reference,
        |record, snapshot, header, footer, facts, content_hash| {
            let (reading, _) = reading(request)?;
            crate::require_page_delivery(&reading)?;
            let page = rows_page(
                reader,
                services,
                request,
                operation,
                &reading,
                &rows::Rows::Object(&record, kind),
                snapshot,
                header,
                content_hash,
                Some(facts),
                footer,
            )?;
            let next = page.document.footer.next.clone();
            Ok((page, next))
        },
    )
}

pub(super) fn stream(
    reader: &Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    operation: &Arc<Context>,
    reference: Reference,
    output: &mut dyn Write,
) -> Result<ReadFooter, Error> {
    let kind = record_kind(&reference);
    execute(
        reader,
        services,
        request,
        operation,
        reference,
        |record, snapshot, header, footer, facts, _| {
            let (reading, _) = reading(request)?;
            let footer = rows_stream(
                operation,
                reader,
                services,
                request,
                &reading,
                &rows::Rows::Object(&record, kind),
                snapshot,
                header,
                Some(facts),
                footer,
                output,
                true,
            )?;
            let next = footer.next.clone();
            Ok((footer, next))
        },
    )
}

/// Whether the question of a run can be asked again. The run is shown either
/// way.
fn question_is_readable(
    reader: &Reader<'_>,
    id: query_language::identity::QueryId,
) -> Result<bool, Error> {
    match reader.query_object(&id.to_string()) {
        Ok(found) => Ok(found.is_some()),
        Err(polylogue_store::StoreError::ReferenceUnavailable { .. }) => Ok(false),
        Err(error) => Err(error.into()),
    }
}
