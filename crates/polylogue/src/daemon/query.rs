//! Prepare a query's page, snippets, attachments and requested explanations,
//! then count its population within the same read transaction. A slow optional
//! count leaves the completed rows available.

use polylogue_store::Reader;
use polylogue_store::query::{Options, Program, RowKind, Shape};
use query_language::time::DaySetting;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::Failure;

pub(crate) mod annotations;
pub(crate) mod feed;
pub(super) mod history;
mod page;
use query_language::cursor::CursorSeal;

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
        let _ = daemon.warm.query_vector(&provider, &text);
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

/// A query's rows as a save keeps them: what was shown, read back later and
/// never run again. This is the stored `rows_json`, in its stored key order.
#[derive(Serialize, Deserialize)]
struct SavedRows {
    unit: String,
    shape: Shape,
    columns: Vec<polylogue_query::Column>,
    rows: Vec<Value>,
    query: String,
    now: jiff::Timestamp,
    read_position: crate::protocol::query::Position,
    definitions: Vec<polylogue_query::Definition>,
    /// Absent for a measurement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ranked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    notes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    incomplete: Option<Vec<String>>,
    /// Each row's native identity, for rows of a unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    identities: Option<Vec<Vec<Value>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    match_columns: Option<Vec<polylogue_query::Column>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    matches: Option<Vec<Value>>,
    output_metadata: polylogue_model::saved_result::OutputMetadata,
}

/// Rows a caller already visited, kept as they were shown.
struct CapturedRows {
    rows: Vec<Value>,
    identities: Option<Vec<Vec<Value>>>,
}

/// Match rows retain their own column declaration and exact accepted values.
#[derive(Serialize, Deserialize)]
struct CapturedMatches {
    rows: Vec<Value>,
    columns: Vec<polylogue_query::Column>,
    schema: Option<query_language::catalog::OutputSchema>,
}

fn saved_rows(
    reader: &Reader<'_>,
    text: &str,
    context: &polylogue_reading::operation::Context,
    retained: &polylogue_model::user::LineSelection,
    references: Option<&[polylogue_model::Reference]>,
) -> Result<SavedRows, Failure> {
    reader.check()?;
    let relation = retained.relation.as_ref().ok_or_else(|| {
        Failure::not_yet_available("this accepted line has no retained output declaration")
    })?;
    let mut saved: SavedRows =
        serde_json::from_value(relation.clone()).map_err(Failure::internal)?;
    if let Some(matches) = &retained.matches {
        let matches: CapturedMatches =
            serde_json::from_value(matches.clone()).map_err(Failure::internal)?;
        saved.match_columns = Some(matches.columns);
        saved.matches = Some(matches.rows);
        saved.output_metadata.matches = matches.schema;
    }
    let Some(paths) = &retained.current_fields else {
        return Ok(saved);
    };
    let references =
        references.ok_or_else(|| Failure::internal("native cells need accepted references"))?;
    if references.is_empty() {
        saved.identities = Some(Vec::new());
        return Ok(saved);
    }
    let unit = polylogue_query::ast::Unit::from_name(&saved.unit)
        .ok_or_else(|| Failure::internal("unknown accepted unit"))?;
    if !saved.rows.is_empty() && references.len() != saved.rows.len() {
        return Err(Failure::internal(
            "accepted values and references have different lengths",
        ));
    }
    let binding = &retained.binding;
    let clock = binding
        .replay
        .context
        .clock
        .clone()
        .resolve(context.clock.day.zone().clone())
        .map_err(Failure::bad_value)?;
    let opts = polylogue_store::query::execute::options_from_snapshot(
        &binding.query_options,
        clock,
        binding.replay.context.random_seed,
        None,
    );
    let mut identities = Vec::with_capacity(references.len());
    let mut rows = Vec::with_capacity(references.len());
    reader.visit_current_rows(
        unit,
        paths,
        &saved.columns,
        &opts,
        references,
        |ordinal, mut row, key| {
            if let Some(Value::Object(evidence)) = saved.rows.get_mut(ordinal) {
                row.as_object_mut()
                    .expect("native projection produces an object")
                    .append(evidence);
            }
            identities.push(key);
            rows.push(row);
            Ok::<_, Failure>(std::ops::ControlFlow::Continue(()))
        },
    )?;
    saved.rows = rows;
    saved.identities = Some(identities);
    saved.query = text.to_owned();
    saved.read_position = read_position(reader)?;
    Ok(saved)
}

fn capture_matches(
    reader: &Reader<'_>,
    near: Option<&NearFn<'_>>,
    plan: &polylogue_query::plan::Plan,
    opts: &Options,
) -> Result<Option<CapturedMatches>, Failure> {
    let Some(bound) = plan.match_rows(opts)? else {
        return Ok(None);
    };
    let mut opts = opts.clone();
    opts.saved_results = plan.bindings().saved_results.clone();
    let program = polylogue_store::query::lower_bound(plan, Some(&bound), &opts)?;
    let mut rows = Vec::new();
    reader.visit_query_values(&program, near, |value| {
        rows.push(value);
        Ok::<_, Failure>(std::ops::ControlFlow::Continue(()))
    })?;
    Ok(Some(CapturedMatches {
        rows,
        schema: Some(program.output_schema().clone()),
        columns: program.columns,
    }))
}

fn describe_saved(
    reader: &Reader<'_>,
    text: &str,
    program: &Program,
    CapturedRows { rows, identities }: CapturedRows,
    matches: Option<&CapturedMatches>,
) -> Result<SavedRows, Failure> {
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
            rows: output_metadata.rows.clone(),
            matches: matches.and_then(|part| part.schema.clone()),
        },
        shape: Some(program.shape),
        row_identity: program.shape == Shape::Rows
            && matches!(&program.row_kind, RowKind::UnitRows { .. }),
        unit: unit.into(),
        columns: columns.clone(),
        match_columns: matches.map(|part| part.columns.clone()).unwrap_or_default(),
    }
    .validate_output_metadata()?;
    Ok(SavedRows {
        unit: unit.into(),
        shape: program.shape,
        columns,
        rows,
        query: text.into(),
        now: program.clock.now,
        read_position: read_position(reader)?,
        definitions: program.definitions.clone(),
        ranked: Some(program.ranked),
        notes: Some(program.notes.clone()),
        incomplete: Some(program.incomplete.clone()),
        identities,
        match_columns: None,
        matches: None,
        output_metadata,
    })
}

/// A fixed input supplies ordered positions, even when the reusable question
/// naming it is a disjunction. A browser action requires one occurrence.
#[derive(Clone, Copy)]
pub(super) enum SelectionUse<'a> {
    Capture(Option<&'a [polylogue_model::Reference]>),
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
    usage: SelectionUse<'_>,
) -> Result<Accepted, Failure> {
    use polylogue_model::query_objects::ExecutionPresentation;
    use std::ops::ControlFlow;
    let mut options = execution_options(reader, ask, uuid::Uuid::now_v7().as_u128() as u64)?;
    options.page_size = None;
    let mut prepared = reader.prepare_query_selection(ask.text, &options)?;
    let capture = matches!(usage, SelectionUse::Capture(_));
    let native = prepared.program().shape == Shape::Rows && prepared.program().measure.is_none();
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
        let plan = prepared.plan();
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
        if let SelectionUse::Capture(Some(fixed)) = usage {
            references = Some(fixed.to_vec());
            seen = fixed.len();
        } else if !measure {
            reader.visit_occurrences(&prepared, near, capture, |ordinal, row| {
                seen = ordinal + 1;
                match (&mut references, row.target) {
                    (Some(references), Some(target)) => references.push(target.reference()),
                    _ if !capture || current_fields.is_some() => {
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
        let retained = if capture || references.as_ref().is_some_and(Vec::is_empty) {
            let current_fields = current_fields.cloned();
            let matches = if capture && !measure {
                capture_matches(reader, near, plan, &options)?
            } else {
                None
            };
            let relation = if !capture {
                None
            } else {
                let saved = if measure {
                    save_measure(reader, ask, &options, plan, program)?
                } else {
                    describe_saved(
                        reader,
                        ask.text,
                        program,
                        CapturedRows { rows, identities },
                        matches.as_ref(),
                    )?
                };
                Some(serde_json::to_value(saved).map_err(Failure::internal)?)
            };
            Some(Box::new(polylogue_model::user::LineSelection {
                run,
                binding,
                current_fields,
                relation,
                matches: matches
                    .map(serde_json::to_value)
                    .transpose()
                    .map_err(Failure::internal)?,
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

/// The accepted population uses the same current hydration or retained
/// relation values as Save, with native identities carried outside its columns.
pub(crate) fn accepted_population(
    reader: &Reader<'_>,
    text: &str,
    context: &polylogue_reading::operation::Context,
    selected: &crate::daemon::verbs::Selection,
) -> Result<command_surface::Answer<crate::protocol::query::Answer>, Failure> {
    let retained = selected
        .retained
        .as_deref()
        .ok_or_else(|| Failure::internal("the accepted selection has no binding"))?;
    let saved = saved_rows(
        reader,
        text,
        context,
        retained,
        selected.resolved.as_deref(),
    )?;
    let rows: Vec<serde_json::Map<String, Value>> = saved
        .rows
        .into_iter()
        .map(|row| match row {
            Value::Object(fields) => Ok(fields),
            _ => Err(Failure::internal("a saved row is not a record")),
        })
        .collect::<Result<_, _>>()?;
    let empty = rows.is_empty();
    let incomplete = saved.incomplete.unwrap_or_default();
    let answer = crate::protocol::query::Answer::Rows(Box::new(crate::protocol::query::Rows {
        read_position: saved.read_position,
        unit: saved.unit,
        shape: saved.shape,
        columns: saved.columns,
        count: Some(rows.len() as u64),
        count_exact: None,
        rows,
        references: selected.resolved.clone(),
        short_references: None,
        offset: 0,
        previous: None,
        next: None,
        ranked: saved.ranked.unwrap_or(false),
        notes: saved.notes.unwrap_or_default(),
        incomplete: incomplete.clone(),
        resolved: crate::protocol::query::ResolvedQuery {
            context: context.run_context(),
            times: retained.binding.replay.context.resolved_times.clone(),
            run: retained.run.clone().map(polylogue_model::Reference::Run),
            query: retained
                .run
                .as_ref()
                .map(|_| polylogue_model::Reference::Query {
                    key: retained.binding.replay.context.query.to_string(),
                    parameters: Vec::new(),
                }),
        },
        definitions: saved.definitions,
        unknown: Default::default(),
        why: None,
    }));
    Ok(command_surface::Answer {
        outcome: if !incomplete.is_empty() {
            command_surface::Outcome::Degraded {
                value: answer,
                missing: incomplete,
            }
        } else if empty {
            command_surface::Outcome::Empty(answer)
        } else {
            command_surface::Outcome::Ok(answer)
        },
        envelope: Default::default(),
    })
}

/// Keep the actual measurement answer, following the normal authenticated
/// cursor until its declared paging owner has returned every page.
fn save_measure(
    reader: &Reader<'_>,
    ask: &QueryRequest<'_>,
    options: &Options,
    plan: &polylogue_query::plan::Plan,
    program: &Program,
) -> Result<SavedRows, Failure> {
    use crate::protocol::query::Answer;
    let mut program = program.clone();
    prepare_measure(&mut program, options.page_size)?;
    let what = program
        .measure
        .as_ref()
        .expect("measurement program")
        .what
        .clone();
    let (definition, _) = super::measure::find_checked(&what)?;
    let position = reader.read_position()?;
    let index = reader.index_identity()?;
    let seal = CursorSeal::new(reader.cursor_key()?);
    let context = page::context(
        plan.query_id(),
        &position,
        index,
        options,
        &program,
        options.random_seed.unwrap_or(0),
        false,
    )?;
    let paging = page::Paging {
        seal: &seal,
        context,
    };
    let resolved = crate::protocol::query::ResolvedQuery {
        context: ask
            .context
            .rerun_clock(program.clock.clone())?
            .run_context(),
        times: program.resolved_times.clone(),
        run: None,
        query: None,
    };
    let mut place = page::Place::default();
    let mut data = None;
    loop {
        let page = reader.with_query_context(&program, ask.near, || {
            answer(
                reader,
                &program,
                &program.clock.day,
                &place,
                &paging,
                resolved.clone(),
            )
        })?;
        let (value, next) = match page.value {
            Answer::Measure(value) => (value.data, None),
            Answer::PagedMeasure(value) => (value.data, value.next),
            Answer::Rows(_) => return Err(Failure::internal("a measurement returned entity rows")),
        };
        match &mut data {
            Some(data) => super::measure::append_page(
                definition.paging().ok_or_else(|| {
                    Failure::internal("an unpaged measure returned a continuation")
                })?,
                data,
                value,
            )?,
            None => data = Some(value),
        }
        let Some(next) = next else {
            break;
        };
        let cursor = page::open(&next, &seal, plan.query_id(), &position, index, options)?;
        place = page::check(&cursor, &program, options, false)?;
    }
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
    Ok(SavedRows {
        unit: program.unit.name().into(),
        shape: Shape::Summary,
        columns,
        rows: vec![
            json!({"measure": what, "data": data.expect("a measure returns at least one page")}),
        ],
        query: ask.text.into(),
        now: program.clock.now,
        read_position: read_position(reader)?,
        definitions: program.definitions.clone(),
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
    /// The program whose explanation counts `--why` asked for.
    why_program: Option<Program>,
    similarity: Option<std::sync::Arc<polylogue_store::vectors::Similarity>>,
}
impl PreparedQuery<'_, '_> {
    pub(super) fn is_empty(&self) -> bool {
        self.answer.outcome == Outcome::Empty
    }

    pub(super) fn without_exact_count(self) -> Result<QueryAnswer, Failure> {
        let mut answer = self.answer;
        if let Some(program) = &self.why_program {
            explain_counts(self.reader, program, self.similarity.as_ref(), &mut answer)?;
        }
        Ok(answer)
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
                .filter(|_| self.why_program.is_none())
                .map(|at| at.max(std::time::Instant::now() + COUNT_MOMENT));
            limit.stop_by(optional.map_or(reply, |at| at.min(reply)));
        }
        self.complete()
    }

    pub fn complete(self) -> Result<QueryAnswer, Failure> {
        let Self {
            reader,
            mut answer,
            count_program,
            why_program,
            similarity,
            ..
        } = self;
        if let Some(program) = &why_program {
            explain_counts(reader, program, similarity.as_ref(), &mut answer)?;
        }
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
                crate::protocol::query::Answer::PagedMeasure(measure) => {
                    measure.count = Some(count)
                }
                crate::protocol::query::Answer::Measure(_) => {}
            }
        } else {
            answer.count_note(format!(
                "count deferred; run the exact count without a deadline: polylogue {} --deadline none",
                polylogue_render::shell_quote(&if program.measure.is_some() {
                    program.query.clone()
                } else {
                    format!("{} | count", program.query)
                })
            ));
        }
        Ok(answer)
    }
}

/// The explanation counts `--why` asked for, run after the page so that
/// counts the deadline stops are unknown and the page is kept.
fn explain_counts(
    reader: &Reader<'_>,
    program: &Program,
    similarity: Option<&std::sync::Arc<polylogue_store::vectors::Similarity>>,
    answer: &mut QueryAnswer,
) -> Result<(), Failure> {
    polylogue_store::read::limit::ReadLimit::set_stage("explanation counts");
    let params = values(&program.params);
    let count = || why(reader, program, &params);
    let explanations = match similarity {
        Some(similarity) => reader.with_similarity(std::sync::Arc::clone(similarity), count),
        None => count(),
    }?;
    let stopped = explanations
        .iter()
        .any(|explanation| explanation.matches.is_none() || explanation.of.is_none());
    if let crate::protocol::query::Answer::Rows(rows) = &mut answer.value {
        rows.why = Some(explanations);
        if stopped {
            let note = format!(
                "some explanation counts did not finish within the deadline and are unknown; run them without one: polylogue {} --why --deadline none",
                polylogue_render::shell_quote(&program.query)
            );
            rows.notes.push(note.clone());
            answer.notes.push(note);
        }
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

/// A stale cursor names the query to run again from its first page, in
/// words and as a ready query; this is the one place that says so.
fn cursor_failure(mut failure: Failure, text: &str) -> Failure {
    const AGAIN: &str = "; run the query again without its cursor";
    if failure.code() == polylogue_model::Code::StaleCursor.as_str() {
        if !failure.message.ends_with(AGAIN) {
            failure.error.message.push_str(AGAIN);
        }
        failure.error = failure
            .error
            .with_suggestion(command_surface::Suggestion::Query(text.to_owned()));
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
    prepare_with(reader, ask, None, None, preview_seed, |page| {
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
    waiting: Option<&mut Option<history::StartedQuery<'daemon>>>,
    finish: impl FnOnce(
        PreparedQuery<'read, 'pool>,
    ) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure>,
) -> Result<polylogue_reading::execution::InvocationResult<T>, Failure> {
    prepare_with(reader, ask, Some(call), waiting, None, finish)
}

fn prepare_with<'read, 'pool, 'daemon, T>(
    reader: &'read Reader<'pool>,
    ask: QueryRequest<'_>,
    call: Option<&super::handler::Call<'daemon>>,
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
            .map_err(|failure| cursor_failure(failure.into(), ask.text))
        })
        .transpose()?;
    let plan = if let Some(cursor) = authenticated.as_ref().filter(|_| call.is_some()) {
        let history::ResumedQuery {
            plan,
            options,
            count,
        } = history::rerun(reader, cursor, &ask, &opts)
            .map_err(|failure| cursor_failure(failure, ask.text))?;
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
    let query_id = plan.query_id();
    let cursor = authenticated
        .map(|cursor| {
            page::bind(cursor, query_id, &position, index_file, &opts)
                .map_err(|failure| cursor_failure(failure, ask.text))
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
        if !page::read_positions_unchanged(&binding.replay.context, &position, index_file) {
            return Err(Failure::stale_cursor(
                "the index changed while this listing was waiting",
            ));
        }
        Some(&binding.replay.context.versions)
    } else {
        None
    };
    if let Some(previous) = previous {
        page::same_operation(previous, &operation_versions)
            .map_err(|failure| cursor_failure(failure, ask.text))?;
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
    let (plan, mut program, prepared_context) =
        reader.prepare_plan_selection(plan, &opts)?.into_execution();
    prepare_measure(&mut program, ask.page_size)?;
    let place = cursor
        .as_ref()
        .map(|cursor| {
            page::check(cursor, &program, &opts, ask.why)
                .map_err(|failure| cursor_failure(failure, ask.text))
        })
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
            program.cursor_depends_on_search_rank(),
        )
        .map_err(|failure| cursor_failure(failure, ask.text))?;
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
        let similarity = page::ranking_state(
            &mut context,
            program.near.is_some(),
            program.ranking(reader, ask.near)?,
        )
        .map_err(|failure| cursor_failure(failure, ask.text))?;
        let paging = page::Paging {
            seal: &seal,
            context,
        };
        let resolved = crate::protocol::query::ResolvedQuery {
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
                    &program.clock.day,
                    &place,
                    &paging,
                    resolved,
                )
            })?;
        if ask.cursor.is_some() && call.is_some() {
            answer.value.restore_first_page_count(original_count);
            if original_count.is_some() {
                answer.count_note("count observed on the first page".into());
            }
        }
        let why_program = (ask.why
            && matches!(answer.value, crate::protocol::query::Answer::Rows(_)))
        .then(|| program.clone());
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
        let count_program = if (call.is_some() && ask.cursor.is_some())
            || counted
            || matches!(answer.value, crate::protocol::query::Answer::Measure(_))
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
            why_program,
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
/// `day` is the logical day its times resolved in.
fn answer(
    reader: &Reader<'_>,
    program: &Program,
    day: &DaySetting,
    place: &page::Place,
    paging: &page::Paging<'_>,
    resolved: crate::protocol::query::ResolvedQuery,
) -> Result<QueryAnswer, Failure> {
    use crate::protocol::query::{Answer, Measure, PagedMeasure, Rows};
    let read_position = read_position(reader)?;
    if let Some(measure) = &program.measure {
        polylogue_store::read::limit::ReadLimit::set_stage("measure");
        let (definition, _) = super::measure::find_checked(&measure.what)?;
        let window = (measure.since, measure.until);
        if definition.paging().is_some() {
            // A paged measure is read forward only: its pages append.
            let PageRows { rows, next, .. } = read_page(reader, program, place, paging)?;
            let data = super::measure::page(reader, &measure.what, program, rows, window, day)?;
            return Ok(QueryAnswer::measure(Answer::PagedMeasure(PagedMeasure {
                measure: measure.what.clone(),
                data,
                read_position,
                resolved,
                count: None,
                count_exact: None,
                next,
            })));
        }
        let sessions = if measure.everything {
            None
        } else {
            Some(reader.query_keys(
                program,
                polylogue_store::query::execute::QueryPopulation::Answer,
            )?)
        };
        let data = super::measure::run(
            reader,
            &measure.what,
            sessions,
            window,
            program.clock.now.as_millisecond(),
            day,
        )?;
        return Ok(QueryAnswer::measure(Answer::Measure(Measure {
            measure: measure.what.clone(),
            data,
            read_position,
            resolved,
        })));
    }
    let PageRows {
        mut rows,
        offset,
        previous,
        next,
    } = read_page(reader, program, place, paging)?;

    polylogue_store::read::limit::ReadLimit::set_stage("attached rows");
    enrich(reader, program, &mut rows)?;
    let references = if matches!(program.row_kind, RowKind::UnitRows { .. }) {
        rows.iter()
            .map(|row| polylogue_store::selection::row_reference(program, row))
            .collect::<Option<Vec<_>>>()
    } else {
        None
    };
    let short_references = references
        .as_deref()
        .map(|references| short_references(reader, references))
        .transpose()?;
    let logical_sessions =
        if program.unit == polylogue_query::ast::Unit::Sessions && program.shape == Shape::Rows {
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
    for row in &mut rows {
        present(program, row)?;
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
    let notes = program.notes.clone();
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
            count: None,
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
        })),
        outcome,
        notes: answer_notes,
    })
}

fn prepare_measure(program: &mut Program, page_size: Option<u64>) -> Result<(), Failure> {
    let Some(measure) = program.measure.clone() else {
        return Ok(());
    };
    let (definition, options) = super::measure::find_checked(&measure.what)?;
    polylogue_store::query::execute::prepare_measure(
        program,
        definition.paging(),
        options,
        page_size,
    )?;
    Ok(())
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

/// Row selection for queries and paged measures uses the same SQL and cursor.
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
        u64::try_from(value)
            .map_err(|_| Failure::new(polylogue_model::Code::Store, "a change counter is negative"))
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

use polylogue_store::selection::values;

use polylogue_store::query::execute::{enrich, present, why};

#[cfg(test)]
mod tests;

/// Compile with the same archive settings and calling session as execution.
pub fn explain(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<Value, Failure> {
    let options = options(reader, &ask, uuid::Uuid::now_v7().as_u128() as u64)?;
    Ok(
        json!({"subject": "query", "explanation": polylogue_store::query::explain::query(ask.text, &options)?}),
    )
}
