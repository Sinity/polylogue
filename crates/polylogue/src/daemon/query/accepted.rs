//! The rows a line accepted: chosen once, then saved, picked from or acted on
//! by their references without asking the question again.

use super::super::Failure;
use super::*;

/// Runs a query in full for keeping: its rows, and, when it has one
/// top-level exists or seq and no stages, its match rows too. The values
/// are what was shown; a saved result is read back, never re-run.
pub(crate) fn save_selected(
    reader: &Reader<'_>,
    text: &str,
    context: &polylogue_reading::operation::Context,
    retained: &polylogue_model::user::LineSelection,
    references: Option<&[polylogue_model::Reference]>,
) -> Result<Value, Failure> {
    serde_json::to_value(saved_rows(reader, text, context, retained, references)?)
        .map_err(Failure::internal)
}

fn hydration_options(
    retained: &polylogue_model::user::LineSelection,
    context: &polylogue_reading::operation::Context,
) -> Result<Options, Failure> {
    let binding = &retained.binding;
    let clock = binding
        .replay
        .context
        .clock
        .clone()
        .resolve(context.clock.day.zone().clone())
        .map_err(Failure::bad_value)?;
    Ok(polylogue_store::query::execute::options_from_snapshot(
        &binding.query_options,
        clock,
        binding.replay.context.random_seed,
        None,
    ))
}

fn saved_rows<'a>(
    reader: &Reader<'_>,
    text: &str,
    context: &polylogue_reading::operation::Context,
    retained: &'a polylogue_model::user::LineSelection,
    references: Option<&[polylogue_model::Reference]>,
) -> Result<std::borrow::Cow<'a, LineRelation>, Failure> {
    use std::borrow::Cow;
    reader.check()?;
    let relation = retained.relation.as_ref().ok_or_else(|| {
        Failure::not_yet_available("this accepted line has no saved output declaration")
    })?;
    if retained.matches.is_none() && retained.current_fields.is_none() {
        return Ok(Cow::Borrowed(relation));
    }
    let mut saved = relation.clone();
    if let Some(matches) = &retained.matches {
        saved.match_columns = Some(matches.columns.clone());
        saved.matches = Some(matches.rows.clone());
        saved.output_metadata.matches = matches.schema.clone();
    }
    if retained.current_fields.is_none() {
        return Ok(Cow::Owned(saved));
    }
    let references =
        references.ok_or_else(|| Failure::internal("native cells need accepted references"))?;
    if references.is_empty() {
        saved.identities = Some(Vec::new());
        return Ok(Cow::Owned(saved));
    }
    let mut identities = Vec::with_capacity(references.len());
    let mut rows = Vec::with_capacity(references.len());
    visit_retained(reader, retained, context, references, |_, row, key| {
        identities.push(key);
        rows.push(row);
        Ok(())
    })?;
    saved.rows = rows;
    saved.identities = Some(identities);
    saved.query = text.to_owned();
    saved.read_position = json!(read_position(reader)?);
    Ok(Cow::Owned(saved))
}

/// Visit the current native cells of accepted occurrences in accepted order,
/// each joined with the evidence captured beside it. Save, fixed reads and
/// the picker read occurrences here by their addresses; none of them
/// compiles the question again, so a repeated address stays a separate
/// occurrence and a changed definition cannot change what was accepted.
#[allow(clippy::too_many_arguments)]
pub(super) fn visit_occurrences(
    reader: &Reader<'_>,
    unit: polylogue_query::ast::Unit,
    paths: &[String],
    columns: &[polylogue_query::Column],
    options: &Options,
    references: &[polylogue_model::Reference],
    evidence: &[Value],
    mut visit: impl FnMut(usize, Value, Vec<Value>) -> Result<(), Failure>,
) -> Result<(), Failure> {
    if !evidence.is_empty() && evidence.len() != references.len() {
        return Err(Failure::internal(
            "accepted cells and references have different lengths",
        ));
    }
    reader.visit_current_rows(
        unit,
        paths,
        columns,
        options,
        references,
        |ordinal, mut row, key| {
            if let (Some(Value::Object(evidence)), Value::Object(cells)) =
                (evidence.get(ordinal), &mut row)
            {
                cells.extend(evidence.clone());
            }
            visit(ordinal, row, key)?;
            Ok::<_, Failure>(std::ops::ControlFlow::Continue(()))
        },
    )
}

/// [`visit_occurrences`] of a retained selection read by key, under the
/// options it was accepted with.
fn visit_retained(
    reader: &Reader<'_>,
    retained: &polylogue_model::user::LineSelection,
    context: &polylogue_reading::operation::Context,
    references: &[polylogue_model::Reference],
    visit: impl FnMut(usize, Value, Vec<Value>) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let (Some(relation), Some(paths)) = (&retained.relation, &retained.current_fields) else {
        return Err(Failure::internal("accepted rows have no native projection"));
    };
    let unit = polylogue_query::ast::Unit::from_name(&relation.unit)
        .ok_or_else(|| Failure::internal("unknown accepted unit"))?;
    let columns: Vec<polylogue_query::Column> =
        Deserialize::deserialize(&relation.columns).map_err(Failure::internal)?;
    let options = hydration_options(retained, context)?;
    visit_occurrences(
        reader,
        unit,
        paths,
        &columns,
        &options,
        references,
        &relation.rows,
        visit,
    )
}

pub(super) fn capture_matches(
    reader: &Reader<'_>,
    near: Option<&NearFn<'_>>,
    prepared: &polylogue_store::selection::PreparedSelection<'_>,
) -> Result<Option<LineMatches>, Failure> {
    let mut rows = Vec::new();
    let program = reader.visit_selection_matches(prepared, near, |value| {
        rows.push(serde_json::from_value(value).map_err(Failure::internal)?);
        Ok::<_, Failure>(std::ops::ControlFlow::Continue(()))
    })?;
    Ok(program.map(|program| LineMatches {
        rows,
        schema: Some(program.output_schema().clone()),
        columns: json!(program.columns),
    }))
}

/// The output names of the columns that name a group.
fn group_keys(program: &Program) -> Vec<String> {
    let RowKind::Group { columns } = &program.row_kind else {
        return Vec::new();
    };
    columns
        .iter()
        .filter_map(|slot| {
            program
                .column_slots
                .iter()
                .find(|(_, column)| *column == slot)
                .map(|(name, _)| name.clone())
        })
        .collect()
}

pub(super) fn describe_saved(
    reader: &Reader<'_>,
    text: &str,
    program: &Program,
    rows: Vec<Value>,
    identities: Option<Vec<Vec<Value>>>,
    matches: Option<&LineMatches>,
) -> Result<LineRelation, Failure> {
    let unit = if program.shape == Shape::Matches {
        "matches"
    } else {
        program.unit.name()
    };
    // The SQL result declares the ordinary cells. Listing adds these JSON
    // values later, before presentation, so keep their declarations as well.
    let mut columns = program.columns.clone();
    let mut schema = program.output_schema().clone();
    let snippet = program.shape == Shape::Rows
        && !program.snippet_terms.is_empty()
        && matches!(
            program.unit,
            polylogue_query::ast::Unit::Sessions | polylogue_query::ast::Unit::Messages
        );
    for name in program
        .attach
        .iter()
        .map(|attachment| attachment.name.as_str())
        .chain(snippet.then_some("snippet"))
    {
        if columns.iter().any(|column| column.name == name) {
            continue;
        }
        schema.fields.push(query_language::catalog::Field {
            name: name.to_owned(),
            kind: query_language::catalog::FieldKind::Json,
            ..Default::default()
        });
        columns.push(polylogue_query::Column {
            name: name.to_owned(),
            kind: polylogue_query::ColKind::Json,
            reference: None,
        });
    }
    let mut output_metadata = polylogue_model::saved_result::OutputMetadata::captured(schema, None);
    output_metadata.basis = reader.basis(program)?;
    output_metadata.keys = group_keys(program);
    polylogue_query::SavedResultSource {
        output_metadata: polylogue_model::saved_result::OutputMetadata {
            matches: matches.and_then(|part| part.schema.clone()),
            ..output_metadata.clone()
        },
        shape: Some(program.shape),
        row_identity: program.shape == Shape::Rows
            && matches!(&program.row_kind, RowKind::UnitRows { .. }),
        unit: unit.into(),
        columns: columns.clone(),
        match_columns: matches
            .map(|part| Deserialize::deserialize(&part.columns))
            .transpose()
            .map_err(Failure::internal)?
            .unwrap_or_default(),
    }
    .validate_output_metadata()?;
    Ok(LineRelation {
        unit: unit.into(),
        shape: json!(program.shape)
            .as_str()
            .expect("shape is a word")
            .into(),
        columns: json!(columns),
        rows,
        query: text.into(),
        now: program.clock.now.into(),
        read_position: json!(read_position(reader)?),
        definitions: json!(program.definitions),
        hits: Default::default(),
        ranked: Some(program.ranked),
        notes: Some(program.notes.clone()),
        incomplete: Some(program.incomplete.clone()),
        identities,
        match_columns: None,
        matches: None,
        output_metadata,
    })
}

/// Hydrate just the already bound keys. Do not compile the question again
/// after a prefix may have changed what it matches.
pub(in crate::daemon) fn picked_rows(
    reader: &Reader<'_>,
    context: &polylogue_reading::operation::Context,
    selected: &crate::daemon::verbs::Selection,
    mut send: impl FnMut(Candidate) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let references = selected.references()?;
    let Some(retained) = selected.retained.as_deref() else {
        return Err(Failure::internal("missing picker input"));
    };
    let relation = retained
        .relation
        .as_ref()
        .ok_or_else(|| Failure::internal("missing picker rows"))?;
    let mut present = |ordinal: usize, cells: &Value| {
        let fields = cells
            .as_object()
            .ok_or_else(|| Failure::internal("expected native cells"))?;
        send(Candidate::from_row(
            ordinal,
            &references[ordinal],
            relation.hits.get(&ordinal),
            fields,
        ))
    };
    if retained.current_fields.is_some() {
        visit_retained(reader, retained, context, references, |ordinal, row, _| {
            present(ordinal, &row)
        })?;
    } else {
        if relation.rows.len() != references.len() {
            return Err(Failure::internal(
                "picker cells do not cover the accepted references",
            ));
        }
        for (ordinal, row) in relation.rows.iter().enumerate() {
            reader.check()?;
            present(ordinal, row)?;
        }
    }
    Ok(())
}

/// A fixed input supplies ordered positions, even when the reusable question
/// naming it is a disjunction. A browser action requires one occurrence.
pub(in crate::daemon) enum SelectionUse<'a> {
    Capture(Option<&'a [polylogue_model::Reference]>),
    Pick(Option<&'a [polylogue_model::Reference]>),
    Gather(&'a mut dyn FnMut(Candidate) -> Result<(), Failure>),
    Targets,
    Browser(&'a polylogue_model::Reference),
}

pub(in crate::daemon) struct Accepted {
    pub references: Option<Vec<polylogue_model::Reference>>,
    pub retained: Option<Box<polylogue_model::user::LineSelection>>,
}

/// One preparation, binding and history boundary for line resolution, Save
/// and target-only operations. Decisions about a row use its emitted identity.
pub(in crate::daemon) fn accept_selection(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    history: Option<&super::super::service::Daemon>,
    mut usage: SelectionUse<'_>,
) -> Result<Accepted, Failure> {
    use polylogue_model::query_objects::ExecutionPresentation;
    use std::ops::ControlFlow;
    let mut options = execution_options(reader, ask, uuid::Uuid::now_v7().as_u128() as u64)?;
    options.page_size = None;
    let mut prepared = reader.prepare_query_selection(ask.text, &options)?;
    let picking = matches!(usage, SelectionUse::Pick(_) | SelectionUse::Gather(_));
    let capture = matches!(usage, SelectionUse::Capture(_) | SelectionUse::Pick(_));
    let native = prepared.program().shape == Shape::Rows && prepared.program().measure.is_none();
    if picking && !native {
        return Err(Failure::bad_request("pick needs native rows"));
    }
    if !capture && !native {
        return match usage {
            SelectionUse::Browser(_) => Err(Failure::bad_request(
                "annotations require identifiable rows, not a grouped or aggregate population",
            )),
            _ => Ok(Accepted {
                references: None,
                retained: None,
            }),
        };
    }
    let accepted = ask
        .context
        .invocation()
        .accepted_request()
        .map(serde_json::to_value)
        .transpose()
        .map_err(Failure::internal)?;
    let mut binding = prepared.execution_binding(
        polylogue_store::query::execute::options_snapshot(
            &options,
            false,
            ask.ranking_identity.clone(),
        )?,
        ExecutionPresentation::Query,
        accepted,
    )?;
    if prepared.program().uses_search_postings() {
        page::bind_search_position(&mut binding.replay.context, reader, false, false)?;
    }
    let current = history
        .map(|daemon| daemon.missing(reader))
        .transpose()?
        .is_none_or(|missing| !polylogue_model::missing::degrades(&missing));
    binding
        .replay
        .context
        .versions
        .extend(ask.context.cursor_versions());
    let history = history
        .map(|daemon| {
            Ok::<_, Failure>(history::RecordedQuery::from_binding(
                daemon,
                ask,
                prepared.query_object()?,
                binding.clone(),
                reader.read_position()?,
            ))
        })
        .transpose()?;
    let run = history.as_ref().map(|history| history.id().clone());
    let execute = || {
        let similarity = prepared.ranking(reader, ask.near)?;
        let ready = |_: &str| {
            similarity.clone().ok_or_else(|| {
                polylogue_store::StoreError::from(polylogue_model::Reason::EmbeddingsOff {})
            })
        };
        let near = ask.near.map(|_| &ready as &NearFn<'_>);
        let program = prepared.program();
        if picking && (!current || !program.incomplete.is_empty()) {
            return Err(Failure::not_yet_available(
                "the picker needs a complete population",
            ));
        }
        if !capture && !program.incomplete.is_empty() {
            return Err(Failure::not_yet_available(
                "the query population is incomplete; no annotation was written",
            ));
        }
        let measure = program.measure.is_some();
        let mut references = native.then(Vec::new);
        // A readable native row can be fetched by its accepted address.
        // Closed outputs and units without such a key keep their cells.
        let current_fields = program
            .current_fields
            .as_ref()
            .filter(|_| capture && native);
        let mut identities = (capture
            && current_fields.is_none()
            && matches!(program.row_kind, RowKind::UnitRows { .. }))
        .then(Vec::new);
        let mut rows = Vec::new();
        let mut seen = 0;
        let mut hits = std::collections::BTreeMap::new();
        if let SelectionUse::Capture(Some(fixed)) | SelectionUse::Pick(Some(fixed)) = usage {
            references = Some(fixed.to_vec());
            seen = fixed.len();
        } else if !measure {
            reader.visit_occurrences(&prepared, near, capture || picking, |ordinal, row| {
                seen = ordinal + 1;
                if let SelectionUse::Gather(send) = &mut usage {
                    let target = row
                        .target
                        .ok_or_else(|| Failure::bad_request("pick needs native targets"))?;
                    let cells = row
                        .values
                        .as_object()
                        .ok_or_else(|| Failure::internal("expected native cells"))?;
                    send(Candidate::from_row(
                        ordinal,
                        &target.reference(),
                        row.hit.as_ref(),
                        cells,
                    ))?;
                    return Ok(ControlFlow::Continue(()));
                }
                if picking && let Some(hit) = row.hit {
                    hits.insert(ordinal, hit);
                }
                match (&mut references, row.target) {
                    (Some(references), Some(target)) => references.push(target.reference()),
                    _ if picking || !capture || current_fields.is_some() => {
                        return Err(Failure::not_yet_available(
                            "the selected row has no source reference",
                        ));
                    }
                    _ => references = None,
                }
                if matches!(usage, SelectionUse::Browser(_)) && seen > 1 {
                    return Ok(ControlFlow::Break(()));
                }
                if capture {
                    if let Some(identities) = &mut identities {
                        let Some(polylogue_store::selection::RowIdentity::Entity { key, .. }) =
                            row.identity
                        else {
                            return Err(Failure::internal("a native result has no identity"));
                        };
                        identities.push(key);
                    }
                    let mut cells = row.values;
                    if let Some(fields) = current_fields {
                        if let Value::Object(values) = &mut cells {
                            for column in program.columns.iter().take(fields.len()) {
                                values.remove(&column.name);
                            }
                        }
                        // A plain native population keeps no parallel array of
                        // empty records. Start it only at the first piece of evidence.
                        if rows.is_empty()
                            && cells.as_object().is_some_and(serde_json::Map::is_empty)
                        {
                            return Ok(ControlFlow::Continue(()));
                        }
                        rows.resize_with(ordinal, || json!({}));
                    }
                    rows.push(cells);
                }
                Ok(ControlFlow::Continue(()))
            })?;
        }
        if let SelectionUse::Browser(container) = usage {
            check_browser_target(reader, references.as_deref().unwrap_or_default(), container)?;
        }
        let count = (!measure).then_some(seen as u64);
        let exact = count.is_some() && current && program.incomplete.is_empty();
        let retained = if capture || (!picking && references.as_ref().is_some_and(Vec::is_empty)) {
            let current_fields = current_fields.cloned();
            let matches = if capture && !measure {
                capture_matches(reader, near, &prepared)?
            } else {
                None
            };
            let relation = if !capture {
                None
            } else {
                let mut saved = if measure {
                    reader.with_selection(&prepared, near, |program| {
                        save_measure(reader, ask, program)
                    })?
                } else {
                    describe_saved(
                        reader,
                        ask.text,
                        program,
                        rows,
                        identities,
                        matches.as_ref(),
                    )?
                };
                saved.hits = hits;
                Some(saved)
            };
            Some(Box::new(polylogue_model::user::LineSelection {
                run,
                binding,
                current_fields,
                relation,
                matches,
            }))
        } else {
            None
        };
        Ok(polylogue_reading::execution::InvocationResult {
            value: Accepted {
                retained,
                references,
            },
            count,
            exact,
            next: None,
        })
    };
    match history {
        Some(history) => history.record(execute),
        None => execute().map(|completed| completed.value),
    }
}

pub(super) fn check_browser_target(
    reader: &Reader<'_>,
    targets: &[polylogue_model::Reference],
    container: &polylogue_model::Reference,
) -> Result<(), Failure> {
    use polylogue_model::Reference;
    let [only] = targets else {
        return Err(Failure::conflict(
            "the supplied message is missing or ambiguous; capture the conversation and retry",
        ));
    };
    let Reference::Session(expected) = container else {
        return Ok(());
    };
    let Reference::Message(message) = only else {
        return Err(Failure::conflict(format!(
            "the supplied source is not a recorded message; the query selected 1 rows, first {only}"
        )));
    };
    let mut memberships = 0;
    let mut matches = false;
    reader.visit_message_sessions(message, |session| {
        memberships += 1;
        matches = &session == expected;
        Ok(if memberships == 2 {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        })
    })?;
    if memberships != 1 || !matches {
        return Err(Failure::conflict(
            "the message has missing, ambiguous or mismatching recorded conversation membership",
        ));
    }
    Ok(())
}

/// A saved measurement is a single summary row, with the complete
/// projection from the same accepted relation as an interactive page.
pub(super) fn save_measure(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    program: &Program,
) -> Result<LineRelation, Failure> {
    let what = &program.measure.as_ref().expect("measurement program").what;
    let data = super::super::measure::run(reader, program, MeasurePage::default())?.data;
    let columns = vec![
        polylogue_query::Column {
            name: "measure".into(),
            kind: polylogue_query::ColKind::Text,
            reference: None,
        },
        polylogue_query::Column {
            name: "data".into(),
            kind: polylogue_query::ColKind::Json,
            reference: None,
        },
    ];
    let mut output_metadata = polylogue_model::saved_result::OutputMetadata::captured(
        polylogue_query::SavedResultSource::summary_output(&columns),
        None,
    );
    output_metadata.basis = reader.basis(program)?;
    polylogue_query::SavedResultSource {
        output_metadata: output_metadata.clone(),
        shape: Some(Shape::Summary),
        row_identity: false,
        unit: program.unit.name().into(),
        columns: columns.clone(),
        match_columns: vec![],
    }
    .validate_output_metadata()?;
    Ok(LineRelation {
        unit: program.unit.name().into(),
        shape: "summary".into(),
        columns: json!(columns),
        rows: vec![json!({"measure": what, "data": data})],
        query: ask.text.into(),
        now: program.clock.now.into(),
        read_position: json!(read_position(reader)?),
        definitions: json!(program.definitions),
        hits: Default::default(),
        ranked: None,
        notes: None,
        incomplete: None,
        identities: None,
        match_columns: None,
        matches: None,
        output_metadata,
    })
}
