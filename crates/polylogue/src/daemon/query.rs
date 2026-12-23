//! Prepare a query's page, snippets, attachments and requested explanations,
//! then count its population within the same read transaction. A slow optional
//! count leaves the completed rows available.

use crate::protocol::ProductCode as _;
use polylogue_model::user::{LineMatches, LineRelation};
use polylogue_store::Reader;
use polylogue_store::measure::Page as MeasurePage;
use polylogue_store::query::{Explanations, Options, Program, RowKind, Shape};

use serde::Deserialize;
use serde_json::{Value, json};

use super::Failure;
use crate::protocol::line::Candidate;

pub(crate) mod annotations;
pub(crate) mod feed;
pub(super) mod history;
mod page;
use query_language::cursor::CursorSeal;
#[cfg(test)]
use query_language::time::DaySetting;

/// What a request asks besides the text.
#[derive(Clone)]
pub struct QueryRequest<'a> {
    pub text: &'a str,
    pub cursor: Option<&'a str>,
    pub page_size: Option<u64>,
    pub why: bool,
    pub session: Option<String>,
    /// One captured invocation and its policy for the complete operation.
    pub context: std::sync::Arc<polylogue_reading::operation::Context>,
    pub embeddings: bool,
    /// Captured provider and vector identity; never inferred from availability.
    pub ranking_identity: Option<String>,
    /// For `similar:`: texts' similarity to a text.
    pub near: Option<&'a NearFn<'a>>,
    /// The columns to show instead of the unit's defaults.
    pub fields: &'a [String],
}

impl<'a> QueryRequest<'a> {
    /// `text` under `context`, from its first page, unranked, without an
    /// explanation and with the unit's default columns.
    pub fn new(
        text: &'a str,
        context: std::sync::Arc<polylogue_reading::operation::Context>,
    ) -> Self {
        Self {
            text,
            cursor: None,
            page_size: None,
            why: false,
            session: None,
            context,
            embeddings: false,
            ranking_identity: None,
            near: None,
            fields: &[],
        }
    }

    /// The same query ranked for `similar:` by the provider whose identity
    /// is `ranking_identity`.
    pub fn ranked(self, ranking_identity: Option<String>, near: &'a NearFn<'a>) -> Self {
        Self {
            embeddings: true,
            ranking_identity,
            near: Some(near),
            ..self
        }
    }
}

/// Texts' similarity to a text, for `similar:`.
pub use polylogue_store::selection::NearFn;

/// Uses the configured provider and warm vectors for every query client.
pub(crate) fn with_ranking<T>(
    reader: &Reader<'_>,
    warm: &super::daemon_cache::DaemonCache,
    config: &crate::config::Config,
    allows_model_calls: bool,
    run: impl FnOnce(Option<String>, &NearFn<'_>) -> T,
) -> T {
    // A settings error stays the reason a `similar:` query cannot rank.
    let provider = reader
        .settings_snapshot(config.requests.machine())
        .map_err(|error| error.to_string())
        .and_then(|settings| ranking_provider(&settings, config, allows_model_calls));
    let identity =
        crate::embeddings::ranking_key(reader, provider.as_ref().ok().and_then(Option::as_ref));
    let near = |text: &str| ranking_similarity(reader, warm, &provider, text);
    run(identity, &near)
}

pub(crate) fn ranking_provider(
    settings: &polylogue_model::settings::Snapshot,
    config: &crate::config::Config,
    allows_model_calls: bool,
) -> Result<Option<crate::embeddings::Provider>, String> {
    let mut provider =
        crate::embeddings::Provider::from_settings(settings, &config.embedding_credentials)?;
    if let Some(provider) = &mut provider {
        provider.calls &= allows_model_calls;
    }
    Ok(provider)
}

/// Classify unavailable semantic rankings without losing read control failures.
pub(crate) fn ranking_similarity(
    reader: &Reader<'_>,
    warm: &super::daemon_cache::DaemonCache,
    provider: &Result<Option<crate::embeddings::Provider>, String>,
    text: &str,
) -> polylogue_store::Result<std::sync::Arc<polylogue_store::vectors::Similarity>> {
    use polylogue_model::Reason;
    reader.check()?;
    let provider = match provider {
        Ok(Some(provider)) => provider,
        Ok(None) => return Err(Reason::EmbeddingsOff {}.into()),
        Err(problem) => {
            return Err(Reason::EmbeddingConfiguration {
                problem: problem.clone(),
            }
            .into());
        }
    };
    warm.similarity(reader, provider, text)
}

/// Asks the provider for the query vector the validated `query` ranks by,
/// before the request holds a reader for its run, so the provider wait
/// holds neither a reader slot nor the request's reader; the ranking then
/// finds the vector kept. The query is prepared and validated first, as its
/// run prepares it, so a query that is refused, or that ranks by nothing,
/// asks for nothing. Failures are left to the run, which reports them.
pub(crate) fn prefetch_ranking(call: &super::handler::Call<'_>, query: &str) {
    if !call.invocation.allows_model_calls() {
        return;
    }
    let daemon = call.daemon;
    let wanted = (|| {
        let reader = call.reader().ok()?;
        let context = call.context().ok()?;
        let settings = reader
            .settings_snapshot(daemon.config.requests.machine())
            .ok()?;
        let provider = crate::embeddings::Provider::from_settings(
            &settings,
            &daemon.config.embedding_credentials,
        )
        .ok()
        .flatten()?;
        let ranking_identity = Some(crate::embeddings::ranking_key(&reader, Some(&provider))?);
        let ask = QueryRequest {
            embeddings: true,
            ranking_identity,
            ..QueryRequest::new(query, context)
        };
        let text = ranking_text(&reader, &ask).ok().flatten()?;
        Some((provider, text))
    })();
    if let Some((provider, text)) = wanted {
        daemon.warm.query_vector(&provider, &text).ok();
    }
}

/// The text a query's semantic ranking asks a vector for, once the query
/// is prepared and validated as its run prepares it.
fn ranking_text(reader: &Reader<'_>, ask: &QueryRequest<'_>) -> Result<Option<String>, Failure> {
    let opts = execution_options(reader, ask, 0)?;
    let prepared = reader.prepare_query_selection(ask.text, &opts)?;
    Ok(prepared
        .program()
        .near
        .as_ref()
        .map(|near| near.text.clone()))
}

/// Options for the compiler entry points that take text and definitions
/// separately. Prepared Store queries load their own definitions.
pub(crate) fn options(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    seed: u64,
) -> Result<Options, Failure> {
    let mut options = execution_options(reader, ask, seed)?;
    let named = reader.selection_definitions(ask.text, &options.origins)?;
    options.saved = named.saved;
    options.saved_results = named.saved_results;
    Ok(options)
}

/// Invocation settings for a query whose names are bound by the Store.
pub(crate) fn execution_options(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    seed: u64,
) -> Result<Options, Failure> {
    Ok(Options {
        clock: ask.context.clock.clone(),
        origins: polylogue_sources::origin::ORIGINS
            .iter()
            .map(|o| o.name.to_owned())
            .collect(),
        page_size: ask.page_size,
        random_seed: Some(seed),
        embeddings: ask.embeddings,
        self_session: ask.session.clone().or_else(|| {
            ask.context
                .invocation()
                .calling_session()
                .map(str::to_owned)
        }),
        here: ask
            .context
            .invocation()
            .working_directory()
            .map(|cwd| super::here::scope(cwd, reader))
            .transpose()?,
        seen_marks_of: Some(ask.context.invocation().authorship.author.to_string()),
        saved: Default::default(),
        saved_results: Default::default(),
        fields: ask.fields.to_vec(),
        conversation_session: Some(polylogue_sources::origin::conversation_query_session),
    })
}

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
fn visit_occurrences(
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

fn capture_matches(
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

fn describe_saved(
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
    let output_metadata = polylogue_model::saved_result::OutputMetadata::captured(schema, None);
    polylogue_query::SavedResultSource {
        output_metadata: polylogue_model::saved_result::OutputMetadata {
            question: None,
            rows: output_metadata.rows.clone(),
            matches: matches.and_then(|part| part.schema.clone()),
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
pub(super) fn picked_rows(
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
pub(super) enum SelectionUse<'a> {
    Capture(Option<&'a [polylogue_model::Reference]>),
    Pick(Option<&'a [polylogue_model::Reference]>),
    Gather(&'a mut dyn FnMut(Candidate) -> Result<(), Failure>),
    Targets,
    Browser(&'a polylogue_model::Reference),
}

pub(super) struct Accepted {
    pub references: Option<Vec<polylogue_model::Reference>>,
    pub retained: Option<Box<polylogue_model::user::LineSelection>>,
}

/// One preparation, binding and history boundary for line resolution, Save
/// and target-only operations. Decisions about a row use its emitted identity.
pub(super) fn accept_selection(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    history: Option<&super::service::Daemon>,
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

fn check_browser_target(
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
fn save_measure(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    program: &Program,
) -> Result<LineRelation, Failure> {
    let what = &program.measure.as_ref().expect("measurement program").what;
    let data = super::measure::run(reader, program, MeasurePage::default())?.data;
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
    let output_metadata = polylogue_model::saved_result::OutputMetadata::captured(
        polylogue_query::SavedResultSource::summary_output(&columns),
        None,
    );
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

/// How a query answered, decided where the answer is assembled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Rows,
    Empty,
    /// Assembled from parts of which at least one failed.
    Incomplete,
    Measure,
}

/// A query's answer with its outcome and the notes that explain it.
#[derive(Debug)]
pub struct QueryAnswer {
    pub value: crate::protocol::query::Answer,
    pub logical_sessions: Vec<bool>,
    pub outcome: Outcome,
    pub notes: Vec<String>,
}

impl QueryAnswer {
    fn measure(value: crate::protocol::query::Answer) -> Self {
        Self {
            value,
            logical_sessions: Vec::new(),
            outcome: Outcome::Measure,
            notes: Vec::new(),
        }
    }

    fn count_note(&mut self, note: String) {
        if let crate::protocol::query::Answer::Rows(rows) = &mut self.value {
            rows.notes.push(note.clone());
        }
        self.notes.push(note);
    }
}

/// What a listing's count always gets after its page, however late the page.
const COUNT_MOMENT: std::time::Duration = std::time::Duration::from_millis(25);

/// An answer whose rows are ready before its optional explanation counts
/// and exact count run.
pub struct PreparedQuery<'read, 'pool> {
    reader: &'read Reader<'pool>,
    answer: QueryAnswer,
    query_id: query_language::identity::QueryId,
    here: Option<polylogue_model::query_objects::HereScope>,
    count_program: Option<Program>,
    /// The counts that explain the answer, when `--why` or an empty first
    /// page asks for them.
    explanations: Option<Explanations>,
    /// Whether `--why` asked for each condition's count.
    why: bool,
    /// Whether the first page is empty: each condition is tried alone for
    /// the one that emptied it.
    empty: bool,
    similarity: Option<std::sync::Arc<polylogue_store::vectors::Similarity>>,
}
impl PreparedQuery<'_, '_> {
    pub(super) fn is_empty(&self) -> bool {
        self.answer.outcome == Outcome::Empty
    }

    pub(super) fn without_exact_count(mut self) -> Result<QueryAnswer, Failure> {
        self.explain_answer()?;
        Ok(self.answer)
    }

    fn explain_answer(&mut self) -> Result<(), Failure> {
        let Some(explanations) = &self.explanations else {
            return Ok(());
        };
        let similarity = self.similarity.as_ref();
        if self.why {
            explain_counts(self.reader, explanations, similarity, &mut self.answer)?;
        }
        if self.empty {
            name_emptying(self.reader, explanations, similarity, &mut self.answer)?;
        }
        Ok(())
    }

    /// Completes a listing's page with its optional exact count, run on this
    /// reader after the page: under the default deadline until the page's
    /// class budget is spent, so a ready page is never held for its count;
    /// under a deadline the caller chose, or beside explanation counts,
    /// until the deadline less the time the reply needs. A count that runs out answers "count deferred" with
    /// the command that runs it without a deadline.
    pub(super) fn complete_within(
        self,
        limit: &polylogue_store::read::limit::ReadLimit,
    ) -> Result<QueryAnswer, Failure> {
        if let (Some(deadline), Some(left)) = (limit.deadline(), limit.remaining()) {
            let reply = deadline - super::service::answer_reserve(left);
            // Explanation counts were asked for: they keep the whole deadline.
            // A page that used up its budget still leaves the count a moment,
            // which a cached or cheap count needs and a costly one wastes.
            let optional = limit
                .optional_until()
                .filter(|_| !self.why)
                .map(|at| at.max(std::time::Instant::now() + COUNT_MOMENT));
            limit.stop_by(optional.map_or(reply, |at| at.min(reply)));
        }
        self.complete()
    }

    pub fn complete(mut self) -> Result<QueryAnswer, Failure> {
        self.explain_answer()?;
        let Self {
            reader,
            mut answer,
            count_program,
            similarity,
            ..
        } = self;
        let Some(program) = count_program else {
            return Ok(answer);
        };
        let query_count = || reader.query_count(&program);
        let counts = match similarity {
            Some(similarity) => reader.with_similarity(similarity, query_count),
            None => query_count(),
        }?;
        if let Some((count, without)) = counts {
            match &mut answer.value {
                crate::protocol::query::Answer::Rows(rows) => {
                    rows.count = Some(count);
                    if program.counts_near {
                        rows.unknown.insert("similar".into(), without);
                        if without > 0 {
                            let note = format!(
                                "{without} of {count} rows have no vector; their semantic ranking is unknown"
                            );
                            rows.notes.push(note.clone());
                            answer.notes.push(note);
                        }
                    }
                }
                _ => unreachable!("measures supply their own population"),
            }
        } else {
            answer.count_note(format!(
                "count deferred; run the exact count without a deadline: polylogue {} --deadline none",
                polylogue_render::shell_quote(&format!("{} | count", program.query))
            ));
        }
        Ok(answer)
    }
}

/// The explanation counts `--why` asked for, run after the page so that
/// counts the deadline stops are unknown and the page is kept.
fn explain_counts(
    reader: &Reader<'_>,
    explanations: &Explanations,
    similarity: Option<&std::sync::Arc<polylogue_store::vectors::Similarity>>,
    answer: &mut QueryAnswer,
) -> Result<(), Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("explanation counts");
    let count = || why(reader, explanations);
    let counted = match similarity {
        Some(similarity) => reader.with_similarity(std::sync::Arc::clone(similarity), count),
        None => count(),
    }?;
    let stopped = counted
        .iter()
        .any(|explanation| explanation.matches.is_none() || explanation.of.is_none());
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.why = Some(counted);
        if stopped {
            note_unfinished_counts(answer, &explanations.query);
        }
    }
    Ok(())
}

fn note_unfinished_counts(answer: &mut QueryAnswer, query: &str) {
    let note = format!(
        "some explanation counts did not finish within the deadline and are unknown; run them without one: polylogue {} --why --deadline none",
        polylogue_render::shell_quote(query)
    );
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.notes.push(note.clone());
    }
    answer.notes.push(note);
}

/// An empty first page names each top-level condition whose removal alone
/// gives rows, and for a time bound the nearest bound that matches
/// (docs/query.md: Replies).
fn name_emptying(
    reader: &Reader<'_>,
    explanations: &Explanations,
    similarity: Option<&std::sync::Arc<polylogue_store::vectors::Similarity>>,
    answer: &mut QueryAnswer,
) -> Result<(), Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("emptying conditions");
    let relax = || polylogue_store::query::execute::relaxations(reader, explanations);
    let emptied_by = match similarity {
        Some(similarity) => reader.with_similarity(std::sync::Arc::clone(similarity), relax),
        None => relax(),
    }?;
    for relaxation in &emptied_by {
        let mut note = format!(
            "{} emptied the answer: without it {} rows match",
            relaxation.clause, relaxation.matches
        );
        if let Some(nearest) = &relaxation.nearest {
            note.push_str(&format!("; the nearest bound that matches is {nearest}"));
        }
        answer.notes.push(note.clone());
        if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
            rows.notes.push(note);
        }
    }
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.emptied_by = emptied_by;
    }
    Ok(())
}

/// Internal query consumers keep their enclosing operation's read phase.
pub fn run(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<QueryAnswer, Failure> {
    prepare(reader, ask)?.complete()
}

/// One page of a query without the exact count of all its rows, for a
/// caller that reads only the page: the count can cost far more than it.
pub fn page(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<QueryAnswer, Failure> {
    prepare(reader, ask)?.without_exact_count()
}

/// Preview identity is the resolved question and binding. It has no recorded
/// run and exposes no listing continuation.
pub(crate) struct QueryPreview {
    pub answer: QueryAnswer,
    pub query_id: query_language::identity::QueryId,
    pub here: Option<polylogue_model::query_objects::HereScope>,
}

pub(crate) fn preview(
    reader: &Reader<'_>,
    ask: QueryRequest<'_>,
    seed: u64,
) -> Result<QueryPreview, Failure> {
    let prepared = prepare_internal(reader, ask, Some(seed))?;
    Ok(QueryPreview {
        query_id: prepared.query_id,
        here: prepared.here.clone(),
        answer: prepared.without_exact_count()?,
    })
}

/// The handler builds the restart from the entire admitted operation.
fn cursor_failure(mut failure: Failure) -> Failure {
    const AGAIN: &str = "; run the query again without its cursor";
    if failure.is(polylogue_model::Code::StaleCursor) && !failure.message.ends_with(AGAIN) {
        failure.error.message.push_str(AGAIN);
    }
    failure
}

fn prepare<'read, 'pool>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
) -> Result<PreparedQuery<'read, 'pool>, Failure> {
    prepare_internal(reader, ask, None)
}

fn prepare_internal<'read, 'pool>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    preview_seed: Option<u64>,
) -> Result<PreparedQuery<'read, 'pool>, Failure> {
    prepare_with(reader, ask, None, None, None, preview_seed, |page| {
        Ok(polylogue_reading::execution::InvocationResult {
            value: page,
            count: None,
            exact: false,
            next: None,
        })
    })
    .map(|completed| completed.value)
}

/// Execute a public listing; continuations carry its initial execution identity.
pub(super) fn listing<'read, 'pool, 'daemon, T>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    call: &super::handler::Call<'daemon>,
    fixed: Option<&[polylogue_model::Reference]>,
    waiting: Option<&mut Option<history::StartedQuery<'daemon>>>,
    finish: impl FnOnce(
        PreparedQuery<'read, 'pool>,
    ) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure>,
) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure> {
    prepare_with(
        reader,
        ask,
        fixed.is_none().then_some(call),
        fixed,
        waiting,
        None,
        finish,
    )
}

fn prepare_with<'read, 'pool, 'daemon, T>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    call: Option<&super::handler::Call<'daemon>>,
    fixed: Option<&[polylogue_model::Reference]>,
    waiting: Option<&mut Option<history::StartedQuery<'daemon>>>,
    preview_seed: Option<u64>,
    finish: impl FnOnce(
        PreparedQuery<'read, 'pool>,
    ) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure>,
) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("query preparation");
    let seal = CursorSeal::new(reader.cursor_key()?);
    let position = reader.read_position()?;
    let index_file = reader.index_identity()?;
    let mut opts = execution_options(reader, &ask, 0)?;
    let mut original_count = None;
    // A waiting listing has shown nothing yet, so when the index was replaced
    // while it waited it starts again over the new index as a new run; only a
    // cursor holds a position that must not move (query.md, Refusals).
    let mut waiting = waiting;
    if let Some(started) = waiting.as_deref_mut()
        && started.as_ref().is_some_and(|started| {
            let binding = started
                .run()
                .binding
                .original()
                .expect("a listing begins an original run");
            !page::read_positions_unchanged(&binding.replay.context, &position, index_file)
        })
    {
        *started = None;
    }
    let waiting_run = waiting
        .as_deref()
        .and_then(Option::as_ref)
        .map(history::StartedQuery::run);
    let authenticated = ask
        .cursor
        .map(|cursor| {
            polylogue_store::read::authenticate_cursor(
                &seal,
                &position.index_instance,
                &query_language::cursor::SealedCursor::from_wire(cursor),
            )
            .map_err(|failure| cursor_failure(failure.into()))
        })
        .transpose()?;
    let plan = if let Some(cursor) = authenticated.as_ref().filter(|_| call.is_some()) {
        let history::ResumedQuery {
            plan,
            options,
            count,
        } = history::rerun(reader, cursor, &ask, &opts).map_err(cursor_failure)?;
        original_count = count;
        opts = options;
        plan
    } else if let Some(run) = waiting_run {
        let (plan, options) = history::rerun_inputs(run, &ask, &opts)?;
        opts = options;
        plan
    } else {
        reader.prepare_query_plan(ask.text, &opts)?
    };
    let query_id = match fixed {
        Some(references) => {
            polylogue_model::query_objects::FixedReadPopulation::identity(references)
                .map_err(Failure::internal)?
        }
        None => plan.query_id(),
    };
    let cursor = authenticated
        .map(|cursor| {
            page::bind(cursor, query_id, &position, index_file, &opts).map_err(cursor_failure)
        })
        .transpose()?;
    let operation_versions =
        page::operation_versions(&ask.context, ask.ranking_identity.as_deref());
    let previous = if let Some(cursor) = &cursor {
        Some(&cursor.context.versions)
    } else if let Some(run) = waiting_run {
        let binding = run
            .binding
            .original()
            .expect("a listing begins an original run");
        Some(&binding.replay.context.versions)
    } else {
        None
    };
    if let Some(previous) = previous {
        page::same_operation(previous, &operation_versions).map_err(cursor_failure)?;
    }
    let seed = cursor.as_ref().map_or_else(
        || {
            opts.random_seed
                .filter(|_| waiting_run.is_some())
                .or(preview_seed)
                .unwrap_or_else(|| uuid::Uuid::now_v7().as_u128() as u64)
        },
        |cursor| cursor.context.random_seed,
    );
    if let Some(cursor) = &cursor {
        opts.clock = cursor.context.clock.clone();
    }
    opts.random_seed = Some(seed);
    let (plan, mut program, mut prepared_context) =
        reader.prepare_plan_selection(plan, &opts)?.into_execution();
    if fixed.is_some() {
        prepared_context.query = query_id;
        prepared_context
            .versions
            .insert("fixed".into(), "ordinal".into());
    }
    let began_under = cursor
        .as_ref()
        .map(|cursor| &cursor.context.versions)
        .or_else(|| {
            waiting_run
                .and_then(|run| run.binding.original())
                .map(|binding| &binding.replay.context.versions)
        });
    if let Some(changed) =
        began_under.and_then(|began| pricing_changed(began, &prepared_context.versions))
    {
        return Err(cursor_failure(Failure::stale_cursor(changed)));
    }
    if program.measure.is_some()
        && let Some(previous) = &cursor
    {
        // A page also states a full-population summary. Never join pages
        // whose supplying evidence changed under the same query.
        if ["index", "inputs", "authored"].iter().any(|key| {
            previous.context.read_positions.get(*key) != prepared_context.read_positions.get(*key)
        }) {
            return Err(cursor_failure(Failure::stale_cursor(
                "the measurement population changed",
            )));
        }
    }
    if let Some(measure) = &program.measure {
        let (definition, _) = super::measure::find_checked(&measure.what)?;
        if ask.page_size.is_none() {
            match definition.paging() {
                Some(super::measure::Paging::Facets) => program.page_size = 100,
                Some(super::measure::Paging::Responses) => program.page_size = 50,
                _ => {}
            }
        }
    }
    let place = cursor
        .as_ref()
        .map(|cursor| page::check(cursor, &program, &opts, ask.why).map_err(cursor_failure))
        .transpose()?
        .unwrap_or_default();
    let continuing = cursor.is_some();
    let mut context = match cursor {
        Some(cursor) => cursor.context,
        None => page::listing_context(prepared_context, &opts, &program, ask.why)?,
    };
    if program.uses_search_postings() {
        page::bind_search_position(
            &mut context,
            reader,
            continuing,
            program.measure.is_some() || program.cursor_depends_on_search_rank(),
        )
        .map_err(cursor_failure)?;
    }
    context.versions.extend(operation_versions);
    let evaluation = ask.context.rerun_clock(program.clock.clone())?;
    let history = call
        .filter(|_| ask.cursor.is_none() && waiting_run.is_none())
        .map(|call| {
            history::RecordedQuery::new(call, &ask, &opts, &plan, &program, &context, position)
        })
        .transpose()?;
    if let Some(id) = waiting_run
        .map(|run| &run.id)
        .or_else(|| history.as_ref().map(history::RecordedQuery::id))
    {
        context.versions.insert("run".into(), id.to_string());
    }
    let run = context
        .versions
        .get("run")
        .map(|id| polylogue_model::RunId::parse(id).map(polylogue_model::Reference::Run))
        .transpose()
        .map_err(Failure::internal)?;
    let execute = || {
        let mut context = context;
        let similarity = page::pin_ranking(&mut context, program.ranking(reader, ask.near)?)
            .map_err(cursor_failure)?;
        let paging = page::Paging {
            seal: &seal,
            context,
        };
        let resolved = crate::protocol::query::ResolvedQuery {
            registration: run
                .as_ref()
                .map(|_| reader.registration(query_id, evaluation.clock.now.into()))
                .transpose()?,
            context: evaluation.run_context(),
            times: program.resolved_times.clone(),
            query: run.as_ref().map(|_| polylogue_model::Reference::Query {
                key: query_id.to_string(),
                parameters: Vec::new(),
            }),
            run,
        };
        let ready = |_: &str| {
            similarity.clone().ok_or_else(|| {
                polylogue_store::StoreError::from(polylogue_model::Reason::EmbeddingsOff {})
            })
        };
        let mut answer =
            reader.with_query_context(&program, ask.near.map(|_| &ready as &NearFn<'_>), || {
                answer(
                    reader,
                    &program,
                    &place,
                    &paging,
                    resolved,
                    fixed.map(|references| (references, &opts)),
                )
            })?;
        if ask.cursor.is_some() && call.is_some() {
            answer.value.restore_first_page_count(original_count);
            if original_count.is_some() {
                answer.count_note("count observed on the first page".into());
            }
        }
        let listed =
            fixed.is_none() && matches!(answer.value, crate::protocol::query::Answer::Rows(_));
        let why = listed && ask.why;
        let empty = listed && ask.cursor.is_none() && answer.outcome == Outcome::Empty;
        let explanations = (why || empty)
            .then(|| reader.explanations(&plan, &opts))
            .transpose()?
            .flatten();
        if why && explanations.is_none() {
            note_unfinished_counts(&mut answer, plan.text());
        }
        // An answer cut to a number of rows is counted by the page that
        // holds them all: its count statement would read the cut again.
        let counted = match &mut answer.value {
            crate::protocol::query::Answer::Rows(rows)
                if program.window.is_some_and(|window| window.count.is_some())
                    && !program.counts_near
                    && ask.cursor.is_none()
                    && rows.next.is_none() =>
            {
                rows.count = Some(rows.rows.len() as u64);
                true
            }
            _ => false,
        };
        let count_program = if fixed.is_some()
            || (call.is_some() && ask.cursor.is_some())
            || counted
            || program.measure.is_some()
        {
            None
        } else {
            Some(program)
        };
        finish(PreparedQuery {
            reader,
            answer,
            query_id,
            here: preview_seed.and_then(|_| opts.here.clone()),
            count_program,
            explanations,
            why,
            empty,
            similarity,
        })
    };
    if let Some(history) = history {
        let started = history.start()?;
        if let Some(waiting) = waiting {
            *waiting = Some(started);
        } else {
            return started.finish(execute());
        }
    }
    execute()
}

/// Prepare the page at `place`, before its optional population count.
fn answer(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
    resolved: crate::protocol::query::ResolvedQuery,
    fixed: Option<(&[polylogue_model::Reference], &Options)>,
) -> Result<QueryAnswer, Failure> {
    use crate::protocol::query::{Answer, Measure, PagedMeasure, Rows};
    let read_position = read_position(reader)?;
    if let Some(measure) = &program.measure {
        let size = program.page_size;
        let page = MeasurePage {
            after: place.position.as_deref(),
            offset: place.offset,
            size: Some(size),
        };
        let super::measure::Output { data, count, next } =
            super::measure::run(reader, program, page)?;
        let measure = measure.what.clone();
        return Ok(QueryAnswer::measure(if let Some(count) = count {
            let next = next
                .map(|values| {
                    page::beside(values, paging, false, place.offset.saturating_add(size))
                })
                .transpose()?;
            Answer::PagedMeasure(PagedMeasure {
                offset: place.offset,
                measure,
                data,
                read_position,
                resolved,
                count: Some(count),
                count_exact: None,
                next,
            })
        } else {
            Answer::Measure(Measure {
                measure,
                data,
                read_position,
                resolved,
            })
        }));
    }
    let mut moved_note = None;
    let (
        PageRows {
            mut rows,
            offset,
            previous,
            next,
        },
        references,
        hits,
        count,
    ) = if let Some((references, options)) = fixed {
        let count = references.len() as u64;
        let (start, end) = if place.before {
            (place.offset.saturating_sub(program.page_size), place.offset)
        } else {
            (
                place.offset,
                count.min(place.offset.saturating_add(program.page_size)),
            )
        };
        let selected = references
            .get(start as usize..end as usize)
            .ok_or_else(|| Failure::stale_cursor("the requested occurrence is unavailable"))?;
        let paths = program
            .current_fields
            .as_deref()
            .ok_or_else(|| Failure::bad_request("the selected unit has no native projection"))?;
        let mut rows = Vec::with_capacity(selected.len());
        visit_occurrences(
            reader,
            program.unit,
            paths,
            &program.columns,
            options,
            selected,
            &[],
            |_, row, _| {
                rows.push(row);
                Ok(())
            },
        )?;
        let previous = (start > 0)
            .then(|| page::beside(vec![json!(start)], paging, true, start))
            .transpose()?;
        let next = (end < count)
            .then(|| page::beside(vec![json!(end)], paging, false, end))
            .transpose()?;
        (
            PageRows {
                rows,
                offset: start,
                previous,
                next,
            },
            Some(selected.to_vec()),
            Default::default(),
            Some(count),
        )
    } else {
        let mut page = read_page(reader, program, place, paging)?;
        moved_note = moved_before(reader, program, place, paging, &read_position);
        polylogue_store::read::limit::ReadLimit::set_stage("attached rows");
        let hits = enrich(reader, program, &mut page.rows)?;
        let references = if matches!(program.row_kind, RowKind::UnitRows { .. }) {
            page.rows
                .iter()
                .map(|row| polylogue_store::selection::row_reference(program, row))
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };
        (page, references, hits, None)
    };
    let short_references = references
        .as_deref()
        .map(|references| short_references(reader, references))
        .transpose()?;
    let logical_sessions = if fixed.is_none()
        && program.unit == polylogue_query::ast::Unit::Sessions
        && program.shape == Shape::Rows
    {
        rows.iter()
            .map(|row| {
                program.session_rows.logical(row).ok_or_else(|| {
                    Failure::new(
                        polylogue_model::Code::Internal,
                        "a selected session has no physical/logical coordinate",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    if fixed.is_none() {
        for row in &mut rows {
            present(program, row)?;
        }
    }
    let rows: Vec<_> = rows
        .into_iter()
        .map(|row| match row {
            Value::Object(fields) => Ok(fields),
            _ => Err(Failure::new(
                polylogue_model::Code::Internal,
                "a query row is not a record",
            )),
        })
        .collect::<Result<_, _>>()?;
    let mut notes = program.notes.clone();
    notes.extend(moved_note);
    let unknown = std::collections::BTreeMap::new();
    let outcome = if !program.incomplete.is_empty() {
        Outcome::Incomplete
    } else if rows.is_empty() && next.is_none() {
        Outcome::Empty
    } else {
        Outcome::Rows
    };
    let mut answer_notes = notes.clone();
    answer_notes.extend(program.incomplete.iter().cloned());
    Ok(QueryAnswer {
        logical_sessions,
        value: Answer::Rows(Box::new(Rows {
            read_position,
            unit: if program.shape == Shape::Matches {
                "matches".to_owned()
            } else {
                program.unit.name().to_owned()
            },
            shape: program.shape,
            columns: program.columns.clone(),
            rows,
            references,
            short_references,
            hits: hits
                .into_iter()
                .map(|(index, hit)| (index.to_string(), hit))
                .collect(),
            count,
            count_exact: None,
            offset,
            previous,
            next,
            ranked: program.ranked,
            notes,
            incomplete: program.incomplete.clone(),
            resolved,
            definitions: program.definitions.clone(),
            unknown,
            why: None,
            emptied_by: Vec::new(),
        })),
        outcome,
        notes: answer_notes,
    })
}

/// A page read on from a cursor after the archive changed says so. Keys
/// continue the listing, so no row whose order values stayed is skipped or
/// repeated; a row whose values changed may have moved before the cursor,
/// where reading on cannot show it. A session listing names those rows:
/// the sessions whose rows or authored annotations changed since the first
/// page and now sort before it. A listing whose order values cannot change
/// says nothing. The note never fails the page: when the moved rows cannot
/// be read, it says only that rows may have moved.
fn moved_before(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
    current: &crate::protocol::query::Position,
) -> Option<String> {
    let position = place.position.as_deref().filter(|_| !place.before)?;
    if program.order_fixed {
        return None;
    }
    let first = |key: &str| {
        paging
            .context
            .read_positions
            .get(key)
            .and_then(|value| value.parse::<i64>().ok())
    };
    let (index, authored) = (first("index")?, first("authored")?);
    let reached = |first: i64, now: u64| u64::try_from(first).is_ok_and(|first| first >= now);
    if reached(index, current.index) && reached(authored, current.authored) {
        return None;
    }
    let changed = "the archive changed since the first page";
    let unnamed = || {
        format!(
            "{changed}; a row whose order values changed since may have moved before this page, \
             where reading on does not show it"
        )
    };
    Some(
        match reader.moved_before(program, position, index, authored) {
            Ok(None) | Err(_) => unnamed(),
            Ok(Some(moved)) if moved.is_empty() => return None,
            Ok(Some(moved)) => {
                let ids: Vec<&str> = moved
                    .iter()
                    .filter_map(|row| row.get("id").and_then(Value::as_str))
                    .collect();
                format!(
                    "{changed}; {} {} changed since and now sort before this page, \
                 where reading on does not show {}: {}",
                    ids.len(),
                    if ids.len() == 1 {
                        "session"
                    } else {
                        "sessions"
                    },
                    if ids.len() == 1 { "it" } else { "them" },
                    ids.join(", ")
                )
            }
        },
    )
}

/// One page of rows with its place in the listing and the cursors of the
/// pages on either side.
struct PageRows {
    rows: Vec<Value>,
    /// The rows the listing showed before this page.
    offset: u64,
    previous: Option<String>,
    next: Option<String>,
}

/// Each row's reference as a person reads and types it: a session's short
/// reference, read for the page's sessions together, and any other row's
/// reference whole.
fn short_references(
    reader: &Reader<'_>,
    references: &[polylogue_model::Reference],
) -> Result<Vec<String>, Failure> {
    let sessions: Vec<polylogue_model::SessionId> = references
        .iter()
        .filter_map(|reference| match reference {
            polylogue_model::Reference::Session(session) => Some(session.clone()),
            _ => None,
        })
        .collect();
    let mut short = reader.short_session_references(&sessions)?.into_iter();
    Ok(references
        .iter()
        .map(|reference| match reference {
            polylogue_model::Reference::Session(_) => short
                .next()
                .expect("one short reference for each session asked"),
            other => other.to_string(),
        })
        .collect())
}

/// A page read back from a later one ends where that page began, so paging
/// back and forth shows the same pages while the archive stands still; no
/// caller keeps the cursors it has passed.
fn read_page(
    reader: &Reader<'_>,
    program: &Program,
    place: &page::Place,
    paging: &page::Paging<'_>,
) -> Result<PageRows, Failure> {
    let (page, offset, more_before) = match (&place.position, place.before) {
        (Some(position), true) => {
            let page = reader.query_page_before(program, position)?;
            let offset = if page.more {
                place.offset.saturating_sub(page.rows.len() as u64)
            } else {
                0
            };
            let more_before = page.more;
            // The row this page was read back from follows it.
            (
                polylogue_store::query::execute::QueryPage { more: true, ..page },
                offset,
                more_before,
            )
        }
        (position, _) => (
            reader.query_page_at(program, position.as_deref(), Some(place.offset))?,
            place.offset,
            position.is_some(),
        ),
    };
    let shown = page.rows.len() as u64;
    let previous = match page.rows.first() {
        Some(first) if more_before => Some(page::beside_row(program, first, paging, true, offset)?),
        _ => None,
    };
    let next = match page.rows.last() {
        Some(last) if page.more => Some(page::beside_row(
            program,
            last,
            paging,
            false,
            offset + shown,
        )?),
        _ => None,
    };
    Ok(PageRows {
        rows: page.rows,
        offset,
        previous,
        next,
    })
}

/// What one read transaction read: the index instance and the
/// counters, scoped to the current index.
fn read_position(reader: &Reader<'_>) -> Result<crate::protocol::query::Position, Failure> {
    let position = reader.read_position()?;
    let counter = |value: i64| {
        u64::try_from(value).map_err(|error| {
            Failure::new(
                polylogue_model::Code::Store,
                format!("negative change counter {value}: {error}"),
            )
        })
    };
    Ok(crate::protocol::query::Position {
        cursor: position.to_string(),
        index: counter(position.index)?,
        inputs: counter(position.inputs)?,
        authored: counter(position.authored)?,
        queries: counter(position.queries)?,
        search: reader.search_position()?,
        index_instance: position.index_instance,
    })
}

use polylogue_store::query::execute::{enrich, present, why};

/// Why a continuation that began under the versions `began` cannot go on
/// under `now`: costs, their totals and their order are priced on read, so
/// a page or count continues only under the catalog it began with. A
/// continuation that names no catalog was issued by an earlier index
/// generation, which priced costs when they were stored.
fn pricing_changed(
    began: &std::collections::BTreeMap<String, String>,
    now: &std::collections::BTreeMap<String, String>,
) -> Option<&'static str> {
    let prices = polylogue_store::selection::PRICES_VERSION;
    match began.get(prices) {
        None => Some("the index generation changed"),
        Some(began) if Some(began) != now.get(prices) => Some("the price catalog changed"),
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests;

/// Compile with the same archive settings and calling session as execution.
pub fn explain(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<Value, Failure> {
    let options = options(reader, &ask, uuid::Uuid::now_v7().as_u128() as u64)?;
    Ok(
        json!({"subject": "query", "explanation": polylogue_store::query::explain::query(ask.text, &options)?}),
    )
}
