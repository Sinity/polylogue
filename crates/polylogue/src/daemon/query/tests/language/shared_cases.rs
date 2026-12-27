//! Shared independent cases through the product compiler, fixture store and
//! keyset pages.
use super::{QueryRequest, clock, fixture_context, run};
use crate::test_daemon::archives::{WriterArchive, checkout_of, message_in, result_block};
use polylogue_model::{Precision, SessionId, TimeAccuracy, TimeQuality, Timestamp, Usage};
use polylogue_store::query::{Options, Shape};
use query_language::cursor::{PageRequest, SealedCursor};
use query_language::{
    Error, ErrorKind,
    ast::*,
    compiler_cases,
    conformance::{Answer, Dataset, Extent, Row, Scalar},
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const OUTER_FIELDS: &[&str] = &[
    "id",
    "input_tokens",
    "output_tokens",
    "repo",
    "title",
    "cwd",
];
const CHILD_FIELDS: &[&str] = &["message", "session", "exit_code", "at"];
struct Product;
struct Plan {
    text: String,
    unit: String,
    shape: Shape,
    fields: BTreeSet<String>,
    paired: bool,
    /// Columns asked for beside the query (`--fields`), instead of a stage.
    display: Vec<String>,
}
fn error(message: impl ToString) -> Error {
    Error::new(ErrorKind::InvalidQuery, message.to_string(), 0)
}
fn options(fields: Vec<String>) -> Options {
    Options {
        clock: clock(0, "UTC", 240),
        origins: vec!["claude-code".into()],
        page_size: None,
        random_seed: Some(7),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields,
        conversation_session: None,
    }
}
impl compiler_cases::Compiler for Product {
    type Plan = Plan;
    fn compile(&self, value: &Query) -> Result<Plan, Error> {
        let catalog = polylogue_query::catalog::catalog(&options(vec![]).origins);
        let mut value = value.clone();
        project_fixture_sources(&mut value, &catalog)?;
        compile_case(&value, vec![])
    }
}
/// The fixture's columns asked for as `--fields`, so the rows stay
/// the unit's own and page key first.
struct PolylogueCompiler;
impl compiler_cases::Compiler for PolylogueCompiler {
    type Plan = Plan;
    fn compile(&self, value: &Query) -> Result<Plan, Error> {
        compile_case(
            value,
            OUTER_FIELDS.iter().map(|f| (*f).to_owned()).collect(),
        )
    }
}
fn compile_case(value: &Query, display: Vec<String>) -> Result<Plan, Error> {
    let Source::Unit { unit, .. } = &value.source else {
        return Err(error("case fixture has no source unit"));
    };
    let options = options(display.clone());
    let catalog = polylogue_query::catalog::catalog(&options.origins);
    let text = query_language::format::format_query(value, &catalog)?;
    let prepared = polylogue_query::compile(&text, &options).map_err(error)?;
    let bound = prepared.expanded_query();
    let typing = bound
        .typing()
        .query(&query_language::scope::NodePath::default())
        .unwrap();
    let output = typing
        .transforms
        .last()
        .map_or(&typing.source, |stage| &stage.after);
    let mut fields: BTreeSet<_> = output
        .fields
        .iter()
        .map(|info| info.field.name.clone())
        .collect();
    let program = polylogue_store::query::lower(&prepared, &options).map_err(error)?;
    fields.extend(
        program
            .columns
            .iter()
            .filter(|column| column.name.starts_with("unknown_"))
            .map(|column| column.name.clone()),
    );
    Ok(Plan {
        text,
        unit: unit.clone(),
        shape: program.shape,
        fields,
        paired: value
            .transforms
            .iter()
            .any(|stage| matches!(stage.kind, TransformKind::Join { .. })),
        display,
    })
}
/// Give each source unit the fixture's declared columns through the real
/// field-selection stage. Display options belong to the final answer and cannot
/// request generated matched-row/diff columns from an earlier source unit.
fn project_fixture_sources(
    query: &mut Query,
    catalog: &query_language::catalog::Catalog,
) -> Result<(), Error> {
    fn condition(
        value: &mut Condition,
        catalog: &query_language::catalog::Catalog,
    ) -> Result<(), Error> {
        match &mut value.kind {
            ConditionKind::And { conditions } | ConditionKind::Or { conditions } => {
                for value in conditions {
                    condition(value, catalog)?;
                }
            }
            ConditionKind::Not { condition: value } => condition(value, catalog)?,
            ConditionKind::Exists {
                condition: Some(value),
                ..
            }
            | ConditionKind::Count {
                condition: Some(value),
                ..
            } => condition(value, catalog)?,
            ConditionKind::Sequence { steps, .. } => {
                for value in steps {
                    condition(value, catalog)?;
                }
            }
            ConditionKind::In { query, .. } | ConditionKind::Order { query, .. } => {
                project_fixture_sources(query, catalog)?;
            }
            _ => {}
        }
        Ok(())
    }
    let Source::Unit {
        unit,
        condition: source_condition,
        ..
    } = &mut query.source
    else {
        return Err(error("case fixture has no source unit"));
    };
    let requested = if unit == "tool_calls" {
        CHILD_FIELDS
    } else {
        OUTER_FIELDS
    };
    if unit == "sessions" {
        // The abstract outer relation contains the installed main rows;
        // subagent carriers exist only to store parentless abstract calls.
        // Declare that population instead of relying on a product default.
        let population = Condition {
            span: Span::default(),
            kind: ConditionKind::Match {
                field: "kind".into(),
                value: query_language::ast::Value::scalar("main"),
            },
        };
        *source_condition = Some(match source_condition.take() {
            Some(condition) => Condition {
                span: condition.span,
                kind: ConditionKind::And {
                    conditions: vec![population, condition],
                },
            },
            None => population,
        });
    }
    if let Some(value) = source_condition {
        condition(value, catalog)?;
    }
    for stage in &mut query.transforms {
        match &mut stage.kind {
            TransformKind::Where { condition: value }
            | TransformKind::Scope {
                condition: Some(value),
                ..
            } => condition(value, catalog)?,
            TransformKind::Combine { query, .. }
            | TransformKind::Join { query, .. }
            | TransformKind::Diff { query } => project_fixture_sources(query, catalog)?,
            _ => {}
        }
    }
    let source_query = Query {
        source: query.source.clone(),
        transforms: vec![],
        attach: vec![],
    };
    let bound = query_language::bind::bind(&source_query, catalog)?;
    let source = &bound
        .typing()
        .query(&Default::default())
        .ok_or_else(|| error("case fixture source has no typed scope"))?
        .source;
    let mut columns = requested
        .iter()
        .map(|name| query_language::ast::Column::field(*name))
        .collect::<Vec<_>>();
    columns.extend(
        ["match.message", "match.exit_code", "match.distance"]
            .into_iter()
            .filter(|name| source.fields.iter().any(|info| info.field.name == *name))
            .map(query_language::ast::Column::field),
    );
    query.transforms.insert(
        0,
        Transform {
            span: Span::default(),
            kind: TransformKind::Fields { columns },
        },
    );
    Ok(())
}

/// Presence belongs to the fixture schema. Values below always come from the
/// real query page; time accuracy and order come back through the fixture store.
struct Metadata {
    fields: BTreeSet<String>,
    order: i64,
    time: Option<Extent>,
}
struct Loaded {
    reads: polylogue_store::ReadPool,
    _fixture: WriterArchive,
    /// The installed rows in identity order ([`rows_of`]).
    rows: Dataset,
    metadata: BTreeMap<(String, String), Metadata>,
    parents: BTreeSet<String>,
}
/// The installations made so far, newest last. Cases share fixtures, and
/// each case runs every rotation and reversal of its fixture: those hold
/// the same rows, so they read one installation, made in the order of the
/// first enumeration seen. That the index does not depend on the order
/// its inputs arrive in is the archive's own guarantee, tested there.
#[derive(Default)]
struct Execution {
    loaded: Vec<Loaded>,
}
/// Installations kept at once: later cases over a recent fixture install
/// nothing.
const KEPT_INSTALLATIONS: usize = 16;
/// A dataset's rows whatever their enumeration order.
fn rows_of(dataset: &Dataset) -> Dataset {
    let mut rows = dataset.clone();
    for unit in rows.values_mut() {
        unit.sort_by(|a, b| a.id.cmp(&b.id));
    }
    rows
}
fn tokens(value: Option<&Scalar>) -> Result<Option<u64>, Error> {
    match value {
        None | Some(Scalar::Unknown) => Ok(None),
        Some(Scalar::Number(value))
            if value.is_finite()
                && *value >= 0.0
                && value.fract() == 0.0
                && *value < u64::MAX as f64 =>
        {
            Ok(Some(*value as u64))
        }
        _ => Err(error(
            "fixture token counts must be representable whole nonnegative counts",
        )),
    }
}
fn exit_code(value: Option<&Scalar>) -> Result<Option<i64>, Error> {
    match value {
        None | Some(Scalar::Unknown) => Ok(None),
        Some(Scalar::Number(value))
            if value.is_finite()
                && value.fract() == 0.0
                && *value >= i64::MIN as f64
                && *value < i64::MAX as f64 =>
        {
            Ok(Some(*value as i64))
        }
        _ => Err(error(
            "fixture exit codes must be representable whole signed numbers",
        )),
    }
}
fn string(value: Option<&Scalar>) -> Option<&str> {
    match value {
        Some(Scalar::Text(value)) => Some(value),
        _ => None,
    }
}
fn scalar(value: &Value) -> Result<Scalar, Error> {
    if let Some(value) = value.as_f64() {
        Ok(Scalar::Number(value))
    } else if let Some(value) = value.as_str() {
        Ok(Scalar::Text(value.into()))
    } else if let Some(value) = value.as_bool() {
        Ok(Scalar::Bool(value))
    } else if value.is_null() {
        Ok(Scalar::Unknown)
    } else {
        Err(error("fixture store column is not a scalar"))
    }
}

fn native_id(value: &Value) -> Result<String, Error> {
    let text = value.as_str().ok_or_else(|| error("row has no identity"))?;
    let id = match polylogue_model::Reference::parse(text) {
        Ok(polylogue_model::Reference::Session(session)) => session.to_string(),
        Ok(polylogue_model::Reference::Message(message))
        | Ok(polylogue_model::Reference::Block { message, .. }) => message.to_string(),
        _ => text.to_owned(),
    };
    id.strip_prefix("claude-code:")
        .map(str::to_owned)
        .ok_or_else(|| error(format!("unexpected fixture identity {text}")))
}
/// One reference tick is one second. The fixture store's clock uses milliseconds.
fn timestamp(tick: i64) -> Result<Timestamp, Error> {
    tick.checked_mul(1000)
        .and_then(Timestamp::from_unix_ms)
        .ok_or_else(|| error("fixture time is outside the stored timestamp range"))
}
fn time(extent: Option<Extent>) -> Result<(Option<Timestamp>, TimeAccuracy), Error> {
    let Some(extent) = extent else {
        return Ok((None, TimeAccuracy::UNKNOWN));
    };
    Ok((
        Some(timestamp(extent.start)?),
        TimeAccuracy {
            quality: TimeQuality::Intrinsic,
            precision: Some(if extent.coarse {
                Precision::Bounded
            } else {
                Precision::Instant
            }),
            until: extent.coarse.then(|| timestamp(extent.end)).transpose()?,
        },
    ))
}
fn extent(at: Option<Timestamp>, accuracy: TimeAccuracy) -> Option<Extent> {
    at.map(|at| Extent {
        start: at.unix_ms() / 1000,
        end: accuracy.until.unwrap_or(at).unix_ms() / 1000,
        coarse: accuracy.precision != Some(Precision::Instant),
    })
}
/// A message of `session` with no blocks yet, at `at` with `accuracy`.
fn timed_message(
    session: &str,
    id: &str,
    at: Option<Timestamp>,
    accuracy: TimeAccuracy,
) -> polylogue_model::Message {
    let mut message = message_in(session, id, polylogue_model::Role::Assistant, 0, vec![]);
    message.at = at;
    message.at_quality = accuracy.quality;
    message.at_precision = accuracy.precision;
    message.at_until = accuracy.until;
    message
}
impl Execution {
    fn load(&mut self, dataset: &Dataset) -> Result<(), Error> {
        let mut fixture = WriterArchive::new();
        // Each session's facts and messages, written once each: its usage
        // response first, then its tool calls in the dataset's order.
        let mut written: BTreeMap<String, (polylogue_model::Session, Vec<_>)> = BTreeMap::new();
        for row in &dataset["sessions"] {
            let name = format!("claude-code:{}", row.id);
            let (at, accuracy) = time(row.time)?;
            let mut session = polylogue_model::Session::new(
                SessionId::parse(&name).map_err(error)?,
                polylogue_model::SessionKind::Main,
            );
            // A repository is that of a directory.
            let repo = string(row.fields.get("repo"));
            let cwd = string(row.fields.get("cwd"));
            if let (Some(repo), Some(cwd)) = (repo, cwd) {
                fixture
                    .directories
                    .push(polylogue_model::DirectoryStatement::inside(
                        cwd,
                        at,
                        polylogue_model::RepositoryIdentity::of_remote(repo),
                    ));
            }
            session.cwd = cwd
                .map(str::to_owned)
                .or_else(|| repo.map(checkout_of))
                .into_iter()
                .collect();
            session.title = string(row.fields.get("title")).map(|text| polylogue_model::Title {
                text: text.into(),
                source: polylogue_model::TitleSource::Generated,
            });
            session.started = at;
            session.started_quality = accuracy.quality;
            session.started_precision = accuracy.precision;
            session.started_until = accuracy.until;
            let mut usage = timed_message(
                &name,
                &format!("claude-code:usage-{}", row.id),
                at,
                accuracy,
            );
            usage.usage = Usage {
                input: tokens(row.fields.get("input_tokens"))?,
                output: tokens(row.fields.get("output_tokens"))?,
                ..Default::default()
            };
            written.insert(row.id.clone(), (session, vec![(i64::MIN, usage)]));
        }
        for row in dataset.get("tool_calls").into_iter().flatten() {
            let (at, accuracy) = time(row.time)?;
            let key = match &row.parent {
                Some(parent) => parent.clone(),
                None => {
                    // Tool calls still belong to a session when the abstract relation
                    // has no parent. Separate subagents cannot become order neighbours
                    // or extra rows of the outer main-session relation.
                    let carrier = format!("carrier-{}", row.id);
                    let session = polylogue_model::Session::new(
                        SessionId::parse(&format!("claude-code:{carrier}")).map_err(error)?,
                        polylogue_model::SessionKind::Subagent,
                    );
                    written.insert(carrier.clone(), (session, vec![]));
                    carrier
                }
            };
            let session_id = format!("claude-code:{key}");
            let id = format!("claude-code:{}", row.id);
            let mut message = timed_message(&session_id, &id, at, accuracy);
            if let Some(parent) = row
                .parent
                .as_ref()
                .and_then(|parent| dataset["sessions"].iter().find(|row| &row.id == parent))
            {
                // Known zero child usage leaves an explicitly known parent total
                // exact; a wholly unknown parent total remains wholly unknown.
                message.usage = Usage {
                    input: tokens(parent.fields.get("input_tokens"))?.map(|_| 0),
                    output: tokens(parent.fields.get("output_tokens"))?.map(|_| 0),
                    ..Default::default()
                };
            }
            // A failed shell call and its result, in the one message.
            let call_id = format!("{id}-call");
            message.blocks = vec![
                polylogue_model::Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some(call_id.clone()),
                    tool: Some("Bash".into()),
                    action: polylogue_model::ToolAction::Shell,
                    input: Value::Null,
                    command: Some(row.id.clone()),
                    path: None,
                },
                result_block(
                    &call_id,
                    polylogue_model::ToolOutcome::Error {
                        reason: exit_code(row.fields.get("exit_code"))?
                            .map(polylogue_model::ErrorReason::ExitCode),
                    },
                    "",
                ),
            ];
            written
                .get_mut(&key)
                .ok_or_else(|| error("a tool call names an uninstalled session"))?
                .1
                .push((row.order, message));
        }
        let mut sessions = BTreeSet::new();
        for (key, (session, mut messages)) in written {
            if !key.starts_with("carrier-") {
                sessions.insert(key);
            }
            messages.sort_by_key(|(order, _)| *order);
            fixture.write_session(session, messages.into_iter().map(|(_, m)| m).collect());
        }
        let mut metadata = BTreeMap::new();
        {
            let reads = fixture.reads().map_err(error)?;
            let reader = reads.reader().map_err(error)?;
            for (unit, rows) in dataset {
                for row in rows {
                    let (order, recorded_time) = if unit == "sessions" {
                        let id =
                            SessionId::parse(&format!("claude-code:{}", row.id)).map_err(error)?;
                        let session = reader
                            .session(&id)
                            .map_err(error)?
                            .ok_or_else(|| error("fixture session missing"))?;
                        (0, extent(session.started, session.time_accuracy()))
                    } else {
                        let parent = row
                            .parent
                            .as_ref()
                            .map(|p| format!("claude-code:{p}"))
                            .unwrap_or_else(|| format!("claude-code:carrier-{}", row.id));
                        let session = SessionId::parse(&parent).map_err(error)?;
                        let message = reader
                            .messages(&session, false)
                            .map_err(error)?
                            .into_iter()
                            .find(|message| {
                                message.id.to_string() == format!("claude-code:{}", row.id)
                            })
                            .ok_or_else(|| error("fixture message missing"))?;
                        // The message holds the place the dataset's order gave it.
                        (row.order, extent(message.at, message.time_accuracy()))
                    };
                    metadata.insert(
                        (unit.clone(), row.id.clone()),
                        Metadata {
                            fields: row.fields.keys().cloned().collect(),
                            order,
                            // No declared clock means no clock in this fixture's
                            // abstract rows, even if Polylogue's derivations know more.
                            time: row.time.and(recorded_time),
                        },
                    );
                }
            }
        }
        if self.loaded.len() == KEPT_INSTALLATIONS {
            self.loaded.remove(0);
        }
        self.loaded.push(Loaded {
            reads: fixture.reads().map_err(error)?,
            _fixture: fixture,
            rows: rows_of(dataset),
            metadata,
            parents: sessions,
        });
        Ok(())
    }
}
impl Loaded {
    fn row(&self, plan: &Plan, value: &Value) -> Result<Row, Error> {
        let source = native_id(
            &value[if plan.unit == "tool_calls" {
                "message"
            } else {
                "id"
            }],
        )?;
        let metadata = self
            .metadata
            .get(&(plan.unit.clone(), source.clone()))
            .ok_or_else(|| error(format!("query returned an uninstalled row {source}")))?;
        let mut row = Row::new(&source);
        // A projection leaves out what its typed output does not name.
        row.fields = metadata
            .fields
            .intersection(&plan.fields)
            .map(|name| {
                let value = value
                    .get(name)
                    .ok_or_else(|| error(format!("query omitted fixture field {name}")))?;
                Ok((name.clone(), scalar(value)?))
            })
            .collect::<Result<_, Error>>()?;
        row.order = metadata.order;
        row.time = metadata.time;
        if plan.unit == "tool_calls" {
            let parent = native_id(&value["session"])?;
            row.parent = self.parents.contains(&parent).then_some(parent);
        }
        if let Some(matched) = value.get("match.message").filter(|value| !value.is_null()) {
            let matched = native_id(matched)?;
            let other = self
                .metadata
                .get(&("tool_calls".into(), matched.clone()))
                .ok_or_else(|| error("query returned an uninstalled match"))?;
            row.fields
                .insert("match.id".into(), Scalar::Text(matched.clone()));
            for field in &other.fields {
                let name = format!("match.{field}");
                let value = value
                    .get(&name)
                    .ok_or_else(|| error(format!("query omitted {name}")))?;
                row.fields.insert(name, scalar(value)?);
            }
            if plan.paired {
                row.id = format!("{source}:{matched}");
                row.matches = vec![matched];
            }
        }
        for name in [
            "match.distance",
            "change",
            "changed_fields",
            "old_rank",
            "new_rank",
        ] {
            if plan.fields.contains(name) {
                let value = value
                    .get(name)
                    .ok_or_else(|| error(format!("query omitted {name}")))?;
                // A negated order relation has no exposed match.
                if name != "match.distance" || row.fields.contains_key("match.id") {
                    row.fields.insert(name.into(), scalar(value)?);
                }
            }
        }
        Ok(row)
    }
}
impl compiler_cases::Executor<Plan> for Execution {
    fn execute(
        &mut self,
        plan: &Plan,
        fixture: &Dataset,
        request: &PageRequest,
    ) -> Result<compiler_cases::Page, Error> {
        // Each set of rows is installed once through the fixture store.
        // Every enumeration, page size and later case over the same rows
        // reads that same immutable installation.
        let rows = rows_of(fixture);
        let index = match self.loaded.iter().position(|loaded| loaded.rows == rows) {
            Some(index) => index,
            None => {
                self.load(fixture)?;
                self.loaded.len() - 1
            }
        };
        let loaded = &self.loaded[index];
        let answer = run(
            &loaded.reads.reader().map_err(error)?,
            QueryRequest {
                page_size: Some(request.page_size.get() as u64),
                cursor: request.cursor.as_ref().map(SealedCursor::as_str),
                context: fixture_context(0, "UTC", 240),
                fields: &plan.display,
                ..super::ask(&plan.text)
            },
        )
        .map_err(|failure| error(failure.message.clone()))?;
        let rows = answer["rows"]
            .as_array()
            .ok_or_else(|| error("query omitted rows"))?
            .iter()
            .enumerate()
            .map(|(at, value)| match plan.shape {
                // A projection without `id` leaves the identity to the
                // row's reference.
                Shape::Rows if value.get("id").is_none() && plan.unit == "sessions" => {
                    let mut value = value.clone();
                    value["id"] = answer["references"][at].clone();
                    loaded.row(plan, &value)
                }
                Shape::Rows => loaded.row(plan, value),
                Shape::Summary | Shape::Groups => {
                    let mut row = if plan.shape == Shape::Summary {
                        Row::new("aggregate")
                    } else {
                        Row::new(format!(
                            "group:[Text({:?})]",
                            value["repo"]
                                .as_str()
                                .ok_or_else(|| error("group omitted repo"))?
                        ))
                    };
                    row.fields = plan
                        .fields
                        .iter()
                        .map(|field| {
                            let value = value
                                .get(field)
                                .ok_or_else(|| error(format!("query omitted column {field}")))?;
                            Ok((field.clone(), scalar(value)?))
                        })
                        .collect::<Result<_, Error>>()?;
                    Ok(row)
                }
                Shape::Matches => {
                    let parent = native_id(&value["parent"])?;
                    let step = native_id(&value["step"])?;
                    let n = value["match"]
                        .as_u64()
                        .ok_or_else(|| error("match omitted ordinal"))?;
                    let position = value["position"]
                        .as_u64()
                        .ok_or_else(|| error("match omitted position"))?;
                    let mut row = Row::new(format!("{parent}:match:{n}:{position}"))
                        .with("parent", parent.as_str())
                        .with("match", n as f64)
                        .with("position", position as f64)
                        .with("step", step.as_str());
                    if let Some(number) = value.get("step.exit_code") {
                        row = row.with("step.exit_code", scalar(number)?);
                    }
                    let metadata = loaded
                        .metadata
                        .get(&(plan.unit.clone(), parent.clone()))
                        .ok_or_else(|| error("match returned an uninstalled parent"))?;
                    for field in &metadata.fields {
                        let name = format!("parent.{field}");
                        let value = value
                            .get(&name)
                            .ok_or_else(|| error(format!("match omitted {name}")))?;
                        row = row.with(name, scalar(value)?);
                    }
                    row.parent = Some(parent);
                    row.matches = vec![step];
                    Ok(row)
                }
            })
            .collect::<Result<_, Error>>()?;
        Ok(compiler_cases::Page {
            answer: Answer {
                rows,
                total: answer["count"]
                    .as_u64()
                    .ok_or_else(|| error("query omitted total"))? as usize,
            },
            next: answer["next"].as_str().map(SealedCursor::from_wire),
        })
    }
}
/// The kept installations hold more files open than a soft limit of 1,024
/// allows; the daemon raises its soft limit to the hard one, as here.
fn raise_open_file_limit() {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
    let limit = getrlimit(Resource::Nofile);
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: limit.maximum,
            maximum: limit.maximum,
        },
    )
    .unwrap();
}

#[test]
fn shared_language_laws_run_through_product_compilation_and_keyset_pages() {
    raise_open_file_limit();
    let vocabulary = compiler_cases::Vocabulary {
        outer: "sessions".into(),
        children: "tool_calls".into(),
        number: "input_tokens".into(),
        child_number: "exit_code".into(),
        category: "repo".into(),
        text: "title".into(),
        end: "output_tokens".into(),
    };
    let mut cases = compiler_cases::cases(&vocabulary);
    cases.extend(compiler_cases::prefix_cases(&vocabulary));
    cases.extend(compiler_cases::path_prefix_cases(&vocabulary, "cwd"));
    cases.extend(compiler_cases::literal_cases(&vocabulary));
    let mut failures = compiler_cases::check(&Product, &mut Execution::default(), &cases);
    failures.extend(compiler_cases::check_refusals(
        &compiler_cases::refusals(&vocabulary),
        accept,
    ));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Compiles and lowers `text`; a refusal keeps its kind.
fn accept(text: &str) -> Result<(), Error> {
    use polylogue_store::query::QueryError;
    let options = options(vec![]);
    let prepared = polylogue_query::compile(text, &options).map_err(|refusal| match refusal {
        QueryError::Language { error, .. } => *error,
        QueryError::UnknownField { .. } => {
            Error::new(ErrorKind::UnknownField, refusal.to_string(), 0)
        }
        QueryError::BadValue { .. } => Error::new(ErrorKind::BadValue, refusal.to_string(), 0),
        other => error(other),
    })?;
    polylogue_store::query::lower(&prepared, &options)
        .map(drop)
        .map_err(error)
}

/// Generated queries answer through the product's lowering, store and
/// keyset pages as common's reference evaluator answers them over the same
/// rows, at every page size the shared runner pages with.
#[test]
fn lowering_equals_reference() {
    use query_language::conformance::ReferenceEvaluator;
    raise_open_file_limit();
    let dataset = reference_dataset();
    let catalog = polylogue_query::catalog::catalog(&options(vec![]).origins);
    let reference = ReferenceEvaluator::new(&dataset).with_catalog(&catalog);
    let mut cases = vec![];
    let mut seed = 0x5eed_u64;
    for n in 0..24 {
        let query = generated_query(&mut seed);
        let expected = reference
            .execute(&query)
            .unwrap_or_else(|e| panic!("reference refused generated query {n}: {e}"));
        cases.push(compiler_cases::Case {
            name: format!(
                "generated {n}: {}",
                query_language::format::format_query(&query, &catalog).unwrap()
            ),
            query,
            fixture: dataset.clone(),
            expected,
        });
    }
    let mut failures = compiler_cases::check(&Product, &mut Execution::default(), &cases);
    failures.extend(compiler_cases::check(
        &PolylogueCompiler,
        &mut Execution::default(),
        &cases,
    ));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Sessions newest first in identity order, so the unit's default order
/// and the reference's identity order agree; one unknown number.
fn reference_dataset() -> Dataset {
    let session = |id: &str, tick: i64, tokens: Scalar, repo: &str, title: &str| {
        let mut row = Row::new(id)
            .with("input_tokens", tokens)
            .with("output_tokens", 2.)
            .with("repo", repo)
            .with("title", title);
        row.time = Some(Extent {
            start: tick,
            end: tick,
            coarse: false,
        });
        row
    };
    let sessions = vec![
        session("a", 40, Scalar::from(1.), "east", "Alpha retry"),
        session("b", 30, Scalar::from(3.), "east", "Beta deploy"),
        session("c", 20, Scalar::from(5.), "west", "Gamma retry"),
        session("d", 10, Scalar::Unknown, "west", "Delta notes"),
    ];
    let mut calls = vec![];
    for (id, parent, code, order) in [("x", "a", 1., 0), ("y", "a", 3., 1), ("z", "c", 2., 0)] {
        let mut row = Row::new(id).with("exit_code", code);
        row.parent = Some(parent.into());
        row.order = order;
        calls.push(row);
    }
    BTreeMap::from([("sessions".into(), sessions), ("tool_calls".into(), calls)])
}

/// One step of a fixed linear congruential sequence: generated queries are
/// the same on every run.
fn next(seed: &mut u64, below: u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) % below
}

/// A condition over the sessions; `exists` only where the rows are still
/// the unit's own, since a related-row condition on a derived relation is
/// not built.
fn generated_condition(seed: &mut u64, depth: u32, exists: bool) -> Condition {
    let c = |kind| Condition {
        span: Span::default(),
        kind,
    };
    let compare = |field: &str, op, value: &str| {
        c(ConditionKind::Compare {
            left: Expression::field(field),
            op,
            right: Expression::value(query_language::ast::Value::scalar(value)),
        })
    };
    let ops = [Op::Eq, Op::Ne, Op::Gt, Op::Ge, Op::Lt, Op::Le];
    let pick = match next(seed, if depth == 0 { 4 } else { 7 }) {
        3 if !exists => 0,
        pick => pick,
    };
    match pick {
        0 => compare(
            "input_tokens",
            ops[next(seed, 6) as usize],
            ["1", "3", "5"][next(seed, 3) as usize],
        ),
        1 => c(ConditionKind::Match {
            field: "repo".into(),
            value: query_language::ast::Value::scalar(["east", "west"][next(seed, 2) as usize]),
        }),
        2 => c(ConditionKind::Match {
            field: "title".into(),
            value: query_language::ast::Value::scalar(
                ["retry", "ta", "zz"][next(seed, 3) as usize],
            ),
        }),
        3 => c(ConditionKind::Exists {
            unit: "tool_calls".into(),
            condition: Some(Box::new(compare(
                "exit_code",
                ops[next(seed, 6) as usize],
                ["1", "2"][next(seed, 2) as usize],
            ))),
        }),
        4 => c(ConditionKind::Not {
            condition: Box::new(generated_condition(seed, depth - 1, exists)),
        }),
        5 => c(ConditionKind::And {
            conditions: vec![
                generated_condition(seed, depth - 1, exists),
                generated_condition(seed, depth - 1, exists),
            ],
        }),
        _ => c(ConditionKind::Or {
            conditions: vec![
                generated_condition(seed, depth - 1, exists),
                generated_condition(seed, depth - 1, exists),
            ],
        }),
    }
}

/// A condition, optionally followed by a where stage, a sort and a limit;
/// without a sort the unit's default order holds.
fn generated_query(seed: &mut u64) -> Query {
    let stage = |kind| Transform {
        span: Span::default(),
        kind,
    };
    let condition = (next(seed, 5) != 0).then(|| generated_condition(seed, 2, true));
    let mut transforms = vec![];
    if next(seed, 3) == 0 {
        transforms.push(stage(TransformKind::Where {
            condition: generated_condition(seed, 1, false),
        }));
    }
    if next(seed, 3) == 0 {
        transforms.push(stage(TransformKind::Sort {
            keys: vec![SortKey {
                expression: Expression::field("input_tokens"),
                descending: next(seed, 2) == 0,
            }],
        }));
    }
    if next(seed, 4) == 0 {
        transforms.push(stage(TransformKind::Limit {
            count: 1 + next(seed, 3),
        }));
    }
    Query {
        source: Source::Unit {
            unit: "sessions".into(),
            implicit: false,
            condition,
        },
        attach: vec![],
        transforms,
    }
}

/// Polylogue's own cases over spanning times and larger aggregates. The
/// reference evaluator has no product adapter for `since:`/`until:`, so a
/// time case is answered by the reference over a time-free query naming the
/// rows independently known to overlap: an empty window holds nothing, even
/// a session that spans it. A nearest rank is the reference's exact integer
/// rank: p28 of 25 rows is rank 7, where the float product 0.28 * 25 rounds
/// up to 8.
#[test]
fn spanning_times_and_larger_aggregates_equal_reference() {
    use query_language::conformance::ReferenceEvaluator;
    raise_open_file_limit();
    // Identities follow the unit's order (newest start first), so the
    // reference's identity order agrees with it.
    let span = |id: &str, start: i64, end: i64, tokens: f64| {
        let mut row = Row::new(id)
            .with("input_tokens", tokens)
            .with("output_tokens", 1.)
            .with("repo", "east")
            .with("title", id);
        row.time = Some(Extent {
            start,
            end,
            coarse: end != start,
        });
        row
    };
    let spanning = BTreeMap::from([(
        "sessions".to_owned(),
        vec![
            span("a-late", 35, 35, 3.),
            span("b-early", 12, 12, 2.),
            span("c-long", 10, 40, 1.),
        ],
    )]);
    let ranked = BTreeMap::from([(
        "sessions".to_owned(),
        (1..=25)
            .map(|n| span(&format!("s{n:03}"), 1_000 - n, 1_000 - n, n as f64))
            .collect::<Vec<_>>(),
    )]);
    let catalog = polylogue_query::catalog::catalog(&options(vec![]).origins);
    let at = |tick: i64| {
        jiff::Timestamp::from_second(tick)
            .unwrap()
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_string()
    };
    let window = |since: i64, until: i64| format!("since:{} until:{}", at(since), at(until));
    let mut cases = vec![];
    for (text, answered_as, fixture) in [
        (
            format!("sessions where {}", window(30, 20)),
            "sessions where title:nothing".to_owned(),
            &spanning,
        ),
        (
            format!("sessions where NOT ({})", window(30, 20)),
            "sessions".to_owned(),
            &spanning,
        ),
        (
            format!("sessions where {}", window(13, 30)),
            "sessions where title:long".to_owned(),
            &spanning,
        ),
        (
            "sessions | agg p28(input_tokens), p50(input_tokens), p99(input_tokens)".to_owned(),
            "sessions | agg p28(input_tokens), p50(input_tokens), p99(input_tokens)".to_owned(),
            &ranked,
        ),
    ] {
        let parse = |text: &str| {
            query_language::parse::parse(text, &catalog).unwrap_or_else(|e| panic!("{text}: {e}"))
        };
        let expected = ReferenceEvaluator::new(fixture)
            .with_catalog(&catalog)
            .execute(&parse(&answered_as))
            .unwrap_or_else(|e| panic!("reference refused {answered_as}: {e}"));
        cases.push(compiler_cases::Case {
            query: parse(&text),
            name: text,
            fixture: fixture.clone(),
            expected,
        });
    }
    let failures = compiler_cases::check(&Product, &mut Execution::default(), &cases);
    assert!(failures.is_empty(), "{failures:#?}");
}
