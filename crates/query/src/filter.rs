//! The conditions that select a unit's rows, bound to the catalog: each
//! field condition names its declared field ([`FieldId`]) and holds its
//! value in the form the store keeps (nano-dollars, milliseconds, times
//! resolved against the query's clock, closed sets in their declared
//! spelling), so lowering is a match on the field and never reads the
//! value's spelling again (docs/query.md: Units and fields, Times). A saved
//! query where a condition stands binds to the relation its frozen body
//! selects. A condition over other rows holds those rows bound to their own
//! unit, and a query inside a condition is bound whole ([`QueryBinding`]), so the
//! store lowers one bound tree and binds nothing itself. A computed
//! comparison keeps its expressions, whose operand types the shared binder
//! already fixed.
use crate::{
    QueryError,
    ast::*,
    bound::{QueryBinding, TypingAt},
    defaults::Defaults,
    fields::{self, Field, FieldId, Kind},
    nested::Nested,
    predicate::ScalarPredicate,
    selection::top_level_refs,
    time::{Clock, ResolvedTime},
};
use query_language::scope::NodePath;

/// What binding needs from the query: its text (for diagnostics), the
/// origin names a reference may start with, the clock times resolve
/// against, the saved queries it may name, the columns every selection
/// shows, and the saved results a source may read.
#[derive(Clone, Copy)]
pub struct Binder<'a> {
    pub text: &'a str,
    pub origins: &'a [String],
    pub clock: &'a Clock,
    pub conversation_session: Option<fn(&str) -> Option<polylogue_model::SessionId>>,
    /// The saved definitions this query resolved, by name and by hash.
    pub saved: &'a std::collections::BTreeMap<String, Vec<crate::SavedQuery>>,
    pub asked: &'a crate::asked::AskedFields,
    pub catalog: &'a query_language::catalog::Catalog,
    /// The saved queries whose bodies are being bound around this
    /// binding, outermost first.
    pub expanding: &'a [String],
    /// The columns asked for (`--fields`), which every selection of the
    /// query shows.
    pub fields: &'a [String],
    /// Saved results by ID: the unit a saved result's rows are.
    pub saved_results: &'a std::collections::BTreeMap<String, crate::SavedResultSource>,
}

/// How a condition names the rows of a saved result.
pub(crate) const IN_RESULT: &str = "in:result:";

#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    /// Every condition holds. Search words directly inside one `All`
    /// occur in the same prose block.
    All(Nested<Vec<Filter>>),
    Any(Nested<Vec<Filter>>),
    Not(Nested<Box<Filter>>),
    /// A search word, a quoted phrase or a prefix (`retr*`).
    Word(Word),
    /// A word naming the caller repository, `latest`, `self`, or a pasted ID.
    SessionWord {
        word: String,
        span: Span,
    },
    /// `origin:native` or `session:ID`: one session, or the unique one
    /// whose ID starts with it.
    Session {
        id: String,
        span: Span,
    },
    /// A page a session says it has: the one session whose transcript does.
    SessionUrl {
        url: String,
        span: Span,
    },
    /// A reference to rows by their natural key (`block:…`, `message:a..b`).
    Rows {
        reference: Box<polylogue_model::Reference>,
        span: Span,
    },
    /// `in:result:ID`: the rows a saved result kept, by their identity.
    Kept {
        result: String,
        span: Span,
    },
    /// A condition on a field of a related unit (`session.repo:x`).
    Related {
        prefix: String,
        target: Unit,
        filter: Nested<Box<Filter>>,
        span: Span,
    },
    Field(FieldTest),
    /// `query:NAME` where a condition stands: the saved relation over the
    /// same unit, from the body its identity hashed, its parameters bound.
    /// It binds the unit's defaults by its own top-level conditions.
    Saved(Box<SavedRelation>),
    /// `exists UNIT(…)`: some related row matches.
    Exists {
        rows: ChildRows,
        span: Span,
    },
    /// `count(UNIT where …) OP N`: how many related rows match.
    Count {
        rows: ChildRows,
        op: Op,
        count: u64,
        span: Span,
    },
    /// `seq(a -> b)`: tool calls of one session in session order, each step
    /// bound to tool calls.
    Sequence {
        steps: Nested<Vec<Filter>>,
        gaps: Vec<Gap>,
        span: Span,
    },
    /// `FIELD in (QUERY)`: the field's value is one the query groups by.
    /// Shared, so copying a filter (a `--why` clause is one) never copies
    /// the query.
    In {
        field: String,
        query: std::sync::Arc<QueryBinding>,
        span: Span,
    },
    /// A comparison of expressions without a field-specific condition.
    Scalar {
        predicate: ScalarPredicate,
        span: Span,
    },
}

/// The rows of another unit a condition reads: the unit, the condition on
/// its rows bound to it, and the defaults the condition's own top-level
/// conditions leave in place.
#[derive(Debug, Clone, PartialEq)]
pub struct ChildRows {
    pub unit: Unit,
    pub filter: Option<Nested<Box<Filter>>>,
    pub defaults: Defaults,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SavedRelation {
    pub name: String,
    /// The saved annotation revision the name resolved to.
    pub revision: String,
    /// Source text addressed by the spans of this relation's local conditions.
    pub text: String,
    pub selection: crate::selection::Selection,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    /// The searched text: a prefix keeps its trailing `*`.
    pub text: String,
    pub phrase: bool,
    pub span: Span,
}

/// One condition on one declared field.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldTest {
    pub field: FieldId,
    pub test: Test,
    pub span: Span,
}

/// What a field condition asks of the field's value, in stored form.
#[derive(Debug, Clone, PartialEq)]
pub enum Test {
    /// `F:*`: names the field without restricting it.
    Any,
    Unknown,
    Known,
    /// One of these whole values: a closed set's in its declared spelling,
    /// others in lowercase. `unknown` also matches an unknown value, for a
    /// field that stores a word for it.
    OneOf {
        values: Vec<String>,
        unknown: bool,
    },
    /// Text compared in lowercase.
    TextCompare(Op, String),
    /// Each an ID or a unique prefix of one.
    Prefix(Vec<String>),
    /// An ID equal or not equal to this one.
    PrefixCompare(Op, String),
    Substring(Vec<String>),
    /// Each a path and the directories below it.
    Subtree(Vec<String>),
    Bool(bool),
    /// A number in stored form: nano-dollars for amounts, milliseconds for
    /// durations.
    NumberEquals(String),
    NumberCompare(Op, String),
    NumberBetween(String, String),
    Time(TimeTest),
    /// A field with its own rule, which reads this value.
    Special(SpecialCondition),
}

impl Test {
    /// Written as a comparison (`>`, `between`) rather than `F:VALUE`.
    pub fn is_comparison(&self) -> bool {
        matches!(
            self,
            Test::TextCompare(..)
                | Test::PrefixCompare(..)
                | Test::NumberCompare(..)
                | Test::NumberBetween(..)
                | Test::Time(TimeTest::Compare(..) | TimeTest::Between(..))
                | Test::Special(SpecialCondition::Compare(..) | SpecialCondition::Between(..))
        )
    }
}

/// The value of a condition on a special field, in the form its rule reads:
/// values flattened from sets, a comparison's operator and operand, or the
/// condition a session's tool-call field puts on its tool calls.
#[derive(Debug, Clone, PartialEq)]
pub enum SpecialCondition {
    /// `F:VALUE`, and whether the value was quoted.
    One {
        text: String,
        quoted: bool,
    },
    /// `F:(A, B)`: the set's members, `unknown`, `known` and parameters by
    /// name.
    Set(Vec<String>),
    /// A parameter the caller has not supplied, by name.
    Parameter(String),
    Unknown,
    Known,
    Compare(Op, String),
    Between(String, String),
    /// `since:seen`: what changed since the caller last marked it seen.
    SinceSeen,
    /// `path:`, `tool:` or `action:` on sessions: the session made a tool
    /// call matching this condition, bound to tool calls.
    ToolCalls(Box<Filter>),
}

impl SpecialCondition {
    /// The values a match lists, as [`alternatives`] gives them; none for
    /// a comparison.
    pub fn listed(&self) -> Vec<String> {
        match self {
            SpecialCondition::One { text, .. } => vec![text.clone()],
            SpecialCondition::Set(values) => values.clone(),
            SpecialCondition::Parameter(name) => vec![format!("${name}")],
            SpecialCondition::Unknown => vec!["unknown".into()],
            SpecialCondition::Known => vec!["known".into()],
            SpecialCondition::Compare(..)
            | SpecialCondition::Between(..)
            | SpecialCondition::SinceSeen
            | SpecialCondition::ToolCalls(_) => vec![],
        }
    }

    /// The one value a match names, as [`value_text`] reads it.
    pub fn text(&self) -> Option<&str> {
        match self {
            SpecialCondition::One { text, .. } => Some(text),
            SpecialCondition::Unknown => Some("unknown"),
            SpecialCondition::Parameter(name) => Some(name),
            _ => None,
        }
    }
}

/// A time condition, its times resolved against the query's clock.
#[derive(Debug, Clone, PartialEq)]
pub enum TimeTest {
    /// `F:T`: within T.
    Within(ResolvedTime),
    Compare(Op, ResolvedTime),
    Between(ResolvedTime, ResolvedTime),
}

/// How a condition compares a field with its value, as written.
#[derive(Debug, Clone, PartialEq)]
pub enum Comparison {
    Match(Value),
    /// `F in RANGE`: a time within a period.
    Within(Value),
    Compare(Op, String),
    Between(String, String),
}

impl Binder<'_> {
    /// `condition` over the rows of `unit`.
    pub(crate) fn bind(
        &self,
        c: &Condition,
        unit: Unit,
        typing: Option<TypingAt<'_>>,
    ) -> Result<Filter, QueryError> {
        query_language::depth::deeper(|| {
            let kind = NodePath::default().field("kind");
            let child = |path: NodePath| typing.as_ref().map(|typing| typing.at(&path));
            Ok(match &c.kind {
                ConditionKind::And { conditions } => Filter::All(
                    conditions
                        .iter()
                        .enumerate()
                        .map(|(index, c)| {
                            self.bind(c, unit, child(kind.field("conditions").index(index)))
                        })
                        .collect::<Result<_, _>>()?,
                ),
                ConditionKind::Or { conditions } => Filter::Any(
                    conditions
                        .iter()
                        .enumerate()
                        .map(|(index, c)| {
                            self.bind(c, unit, child(kind.field("conditions").index(index)))
                        })
                        .collect::<Result<_, _>>()?,
                ),
                ConditionKind::Not { condition } => Filter::Not(
                    Box::new(self.bind(condition, unit, child(kind.field("condition")))?).into(),
                ),
                ConditionKind::Text { text, mode } => {
                    if crate::defaults::is_reference(c, unit, self.origins) {
                        self.reference(text, unit, c.span)?
                    } else {
                        Filter::Word(Word {
                            text: search_word(text, *mode)?,
                            phrase: *mode == TextMode::Phrase,
                            span: c.span,
                        })
                    }
                }
                ConditionKind::Reference { reference } => {
                    self.reference(reference, unit, c.span)?
                }
                ConditionKind::Match { field, value } => {
                    self.field(unit, field, Comparison::Match(value.clone()), c.span)?
                }
                ConditionKind::Since { value, .. } => {
                    self.field(unit, "since", Comparison::Match(value.clone()), c.span)?
                }
                ConditionKind::Until { value, .. } => {
                    self.field(unit, "until", Comparison::Match(value.clone()), c.span)?
                }
                ConditionKind::Rank {
                    list: RankList::Related,
                    ..
                } => {
                    return Err(not_built(
                        "related: ranking (held-out recall at 10 for continuation and same-task pairs is unmeasured)",
                    ));
                }
                ConditionKind::Rank {
                    list: RankList::Similar,
                    value,
                } => self.field(unit, "similar", Comparison::Match(value.clone()), c.span)?,
                ConditionKind::Sequence {
                    unit: rows,
                    all: false,
                    ..
                } if bind_unit(rows)? != Unit::ToolCalls => {
                    return Err(not_built("this shared condition"));
                }
                ConditionKind::Saved { name, arguments } => {
                    self.saved_relation(name, arguments, unit, c.span)?
                }
                ConditionKind::Exists {
                    unit: rows,
                    condition,
                } => Filter::Exists {
                    rows: self.child_rows(
                        rows,
                        condition.as_deref(),
                        child(kind.field("condition")),
                    )?,
                    span: c.span,
                },
                ConditionKind::Count {
                    unit: rows,
                    condition,
                    op,
                    count,
                } => Filter::Count {
                    rows: self.child_rows(
                        rows,
                        condition.as_deref(),
                        child(kind.field("condition")),
                    )?,
                    op: *op,
                    count: *count,
                    span: c.span,
                },
                ConditionKind::Sequence {
                    steps,
                    gaps,
                    all: false,
                    ..
                } => Filter::Sequence {
                    steps: steps
                        .iter()
                        .enumerate()
                        .map(|(index, step)| {
                            self.bind(
                                step,
                                Unit::ToolCalls,
                                child(kind.field("steps").index(index)),
                            )
                        })
                        .collect::<Result<_, _>>()?,
                    gaps: gaps.clone(),
                    span: c.span,
                },
                ConditionKind::In { left, query } => {
                    self.membership(left, query, c.span, child(kind.field("query")))?
                }
                // `F in RANGE` is the time field within the range, `F:RANGE`.
                ConditionKind::TimeRange {
                    left: Expression::Field { name },
                    value,
                } => self.field(unit, name, Comparison::Within(value.clone()), c.span)?,
                ConditionKind::Compare { .. } | ConditionKind::Between { .. } => {
                    match self.bind_native_scalar(c, unit)? {
                        Some(filter) => filter,
                        None => Filter::Scalar {
                            predicate: ScalarPredicate::bind(&c.kind, typing.as_ref())?
                                .expect("a scalar comparison"),
                            span: c.span,
                        },
                    }
                }
                // An order condition's matching row is read by the relation
                // holding it, never inside one unit's rows.
                _ => return Err(not_built("this shared condition")),
            })
        })
    }

    /// The declared field's condition when it supplies more than scalar SQL
    /// semantics, for example a period comparison or an indexed numeric test.
    pub(crate) fn bind_native_scalar(
        &self,
        condition: &Condition,
        unit: Unit,
    ) -> Result<Option<Filter>, QueryError> {
        let (name, comparison) = match &condition.kind {
            ConditionKind::Compare {
                left: Expression::Field { name },
                op,
                right:
                    Expression::Value {
                        value: Value::Scalar { text, .. },
                    },
            } if !matches!(op, Op::Contains | Op::Prefix) && self.compares_as_field(unit, name) => {
                (name, Comparison::Compare(*op, text.clone()))
            }
            // The field's own condition is this comparison, and has an index.
            ConditionKind::Compare {
                left: Expression::Field { name },
                op: Op::Contains,
                right:
                    Expression::Value {
                        value: Value::Scalar { text, .. },
                    },
            } if matches!(
                fields::lookup_with_session(unit, &name.to_ascii_lowercase()),
                Some(FieldId::ToolCallsCommand | FieldId::ToolCallsPath)
            ) =>
            {
                let literal = Value::Scalar {
                    text: text.clone(),
                    quoted: true,
                };
                (name, Comparison::Match(literal))
            }
            ConditionKind::Between {
                left: Expression::Field { name },
                from,
                to,
            } => (
                name,
                Comparison::Between(value_text(from)?.into(), value_text(to)?.into()),
            ),
            _ => return Ok(None),
        };
        self.field(unit, name, comparison, condition.span).map(Some)
    }

    /// The rows of `unit_name` a condition reads, `condition` bound to them.
    fn child_rows(
        &self,
        unit_name: &str,
        condition: Option<&Condition>,
        typing: Option<TypingAt<'_>>,
    ) -> Result<ChildRows, QueryError> {
        let unit = bind_unit(unit_name)?;
        let filter = condition
            .map(|condition| {
                self.bind(condition, unit, typing)
                    .map(|filter| Box::new(filter).into())
            })
            .transpose()?;
        let top = condition.map(top_level_refs).unwrap_or_default();
        Ok(ChildRows {
            unit,
            filter,
            defaults: Defaults::bind(unit, &top, self.origins),
        })
    }

    /// `FIELD in (QUERY)`: the query must group by one field, whose values
    /// the field is compared with.
    fn membership(
        &self,
        left: &Expression,
        query: &Query,
        span: Span,
        typing: Option<TypingAt<'_>>,
    ) -> Result<Filter, QueryError> {
        let Expression::Field { name: field } = left else {
            return Err(not_built("this computed field"));
        };
        let grouped_by_one = query.transforms.iter().rev().find_map(|s| match &s.kind {
            TransformKind::Group { keys } => Some(keys.len() == 1),
            _ => None,
        });
        if grouped_by_one != Some(true) {
            return Err(QueryError::Invalid {
                message: format!(
                    "`{field} in (…)` compares {field} with the values a query groups by: \
                     end it with `| group by FIELD` (one field)"
                ),
                position: span.start,
            });
        }
        Ok(Filter::In {
            field: field.clone(),
            query: std::sync::Arc::new(self.nested_query(query, typing)?),
            span,
        })
    }

    /// A query inside this one, standing at `at`, after its inherited unit
    /// was bound. The query's typing types it; a query outside that
    /// typing (in a saved body) is bound on its own, and so are the
    /// queries inside it.
    pub fn nested_query(
        &self,
        query: &Query,
        typing: Option<TypingAt<'_>>,
    ) -> Result<QueryBinding, QueryError> {
        let mut query = query.clone();
        if let Source::Unit { implicit, .. } = &mut query.source {
            *implicit = false;
        }
        if let Some(typing) = typing {
            return QueryBinding::of(query, typing, self);
        }
        let bound = crate::reads::bind(&query, self.catalog)
            .map_err(|error| QueryError::language(error, self.text))?;
        let (query, typing) = bound.into_parts();
        let typing = crate::bound::TypingAt {
            typing: &typing,
            base: Default::default(),
        };
        QueryBinding::of(query, typing, self)
    }

    /// `query:NAME` over `unit`'s rows: a relation (a unit and conditions,
    /// no transforms) over the same unit. A saved relation over another
    /// stays a reference to it, so the inner one keeps the defaults it
    /// bound.
    fn saved_relation(
        &self,
        name: &str,
        arguments: &[Argument],
        unit: Unit,
        span: Span,
    ) -> Result<Filter, QueryError> {
        let (body, definition) = crate::compile::source::saved_body(
            name,
            arguments,
            span.start,
            self.saved,
            self.catalog,
            self.expanding,
        )?;
        let shaped = || QueryError::Invalid {
            message: format!(
                "query:{name} is a shaped result (it has stages), so it cannot be a condition; \
                 read it as `query:{name} | where …`"
            ),
            position: span.start,
        };
        if !body.transforms.is_empty() || !body.attach.is_empty() {
            return Err(shaped());
        }
        let mut expanding = self.expanding.to_vec();
        expanding.push(name.to_owned());
        // The body's spans are positions in its written-out syntax.
        let syntax = definition.executable_text()?;
        let inner = Binder {
            text: syntax,
            expanding: &expanding,
            fields: &[],
            ..*self
        };
        let (selected, condition) = match body.source {
            Source::Unit {
                unit, condition, ..
            } => (bind_unit(&unit)?, condition),
            Source::Saved {
                name: nested,
                arguments,
                condition,
                ..
            } => {
                let selected = inner.relation_unit(&nested, &arguments)?;
                let reference = Condition {
                    span: Span::default(),
                    kind: ConditionKind::Saved {
                        name: nested,
                        arguments,
                    },
                };
                let condition = match condition {
                    Some(condition) => Condition {
                        span: condition.span,
                        kind: ConditionKind::And {
                            conditions: vec![reference, condition],
                        },
                    },
                    None => reference,
                };
                (selected, Some(condition))
            }
            Source::Result { .. } => {
                return Err(not_built("a saved source of this kind as a condition"));
            }
        };
        if selected != unit {
            return Err(QueryError::Invalid {
                message: format!(
                    "query:{name} selects {}, not {}",
                    selected.name(),
                    unit.name()
                ),
                position: span.start,
            });
        }
        let query = Query {
            source: Source::Unit {
                unit: selected.name().into(),
                implicit: false,
                condition,
            },
            transforms: vec![],
            attach: vec![],
        };
        let selection = crate::selection::Selection::bind(&query, &inner, false, None)
            .map_err(|error| error.inside_saved(name, syntax, span.start))?
            .expect("a unit source");
        if selection.semantic.is_some() {
            return Err(shaped());
        }
        Ok(Filter::Saved(Box::new(SavedRelation {
            name: name.to_owned(),
            revision: definition.revision.clone(),
            text: syntax.to_owned(),
            selection,
            span,
        })))
    }

    /// The unit a saved relation selects, through the saved relations it
    /// is defined over.
    fn relation_unit(&self, name: &str, arguments: &[Argument]) -> Result<Unit, QueryError> {
        let (body, _) = crate::compile::source::saved_body(
            name,
            arguments,
            0,
            self.saved,
            self.catalog,
            self.expanding,
        )?;
        match &body.source {
            Source::Unit { unit, .. } => bind_unit(unit),
            Source::Saved {
                name: nested,
                arguments,
                ..
            } => {
                let mut expanding = self.expanding.to_vec();
                expanding.push(name.to_owned());
                Binder {
                    expanding: &expanding,
                    ..*self
                }
                .relation_unit(nested, arguments)
            }
            Source::Result { .. } => Err(not_built("a saved source of this kind as a condition")),
        }
    }

    /// The rows a saved result kept, when they are rows of this unit.
    fn kept(&self, result: &str, unit: Unit, span: Span) -> Result<Filter, QueryError> {
        let source = self
            .saved_results
            .get(result)
            .ok_or_else(|| QueryError::Unavailable {
                reason: format!("saved result {result:?} is unavailable"),
            })?;
        let rows = matches!(source.shape, None | Some(crate::Shape::Rows));
        if !rows || !source.row_identity || source.unit != unit.name() {
            let holds = if rows && source.row_identity {
                source.unit.as_str()
            } else {
                "values that are no rows of a unit"
            };
            return Err(QueryError::Invalid {
                message: format!("result:{result} holds {holds}, not {}", unit.name()),
                position: span.start,
            });
        }
        Ok(Filter::Kept {
            result: result.to_owned(),
            span,
        })
    }

    /// Bind a lexer-classified reference without treating its kind as a field.
    fn reference(&self, text: &str, unit: Unit, span: Span) -> Result<Filter, QueryError> {
        if let Some(result) = text.strip_prefix(IN_RESULT) {
            return self.kept(result, unit, span);
        }
        if text.starts_with('@') {
            return Err(QueryError::Invalid {
                message: "@N requires an interactive listing context".into(),
                position: span.start,
            });
        }
        if let Some(url) = polylogue_model::session_url_reference(text) {
            return Ok(Filter::SessionUrl { url, span });
        }
        if text.starts_with("http://") || text.starts_with("https://") {
            let invalid = || QueryError::Invalid {
                message: format!("{text} is not a conversation URL Polylogue recognizes"),
                position: span.start,
            };
            let session = self
                .conversation_session
                .and_then(|resolve| resolve(text))
                .ok_or_else(invalid)?;
            return Ok(Filter::Session {
                id: session.to_string(),
                span,
            });
        }
        let Some((prefix, body)) = references::local::split(text) else {
            return Ok(Filter::SessionWord {
                word: text.into(),
                span,
            });
        };
        if (prefix == "event" && unit == Unit::Deliveries)
            || (prefix == "page" && fields::lookup(unit, prefix).is_some())
        {
            return self.field(unit, prefix, Comparison::Match(Value::scalar(body)), span);
        }
        let reference = polylogue_model::Reference::parse_with_origins(text, |prefix| {
            self.origins.iter().any(|origin| origin == prefix)
        })
        .map_err(|error| QueryError::Invalid {
            message: error.to_string(),
            position: span.start,
        })?;
        self.address(reference, span)
    }

    fn address(
        &self,
        reference: polylogue_model::Reference,
        span: Span,
    ) -> Result<Filter, QueryError> {
        use polylogue_model::Reference;
        match reference {
            Reference::Session(id) => Ok(Filter::Session { id: id.to_string(), span }),
            Reference::Message(_) | Reference::MessageRange { .. } | Reference::Block { .. }
            | Reference::Document(_) | Reference::Event(_) | Reference::Span { .. }
            | Reference::Annotation(_) | Reference::Delivery(_) | Reference::ToolCall(..)
            | Reference::Alternate { .. } => Ok(Filter::Rows { reference: Box::new(reference), span }),
            Reference::Request(_) => Err(not_built("accepted request objects have no query row-domain producer")),
            Reference::Run(_) => Err(not_built("run references require their acknowledged execution binding")),
            Reference::Page(_) => Err(not_built(
                "a page: reference as a condition (read the page with `page:NAME read`, or list it with `pages where name:NAME`)",
            )),
            Reference::File { .. } => Err(not_built("file:<path>@<commit> references (commits are not a unit yet)")),
            Reference::Result { .. } => Err(QueryError::Invalid {
                message: "result:<id> is a source: start the query with it (`result:<id> | count`); it cannot be a condition".into(),
                position: span.start,
            }),
            _ => Err(not_built("this reference as a query condition")),
        }
    }

    /// A condition on a field: plain, related (`session.repo`), a field of
    /// the row's session, or a reference written as `kind:value`.
    pub fn field(
        &self,
        unit: Unit,
        field: &str,
        comparison: Comparison,
        span: Span,
    ) -> Result<Filter, QueryError> {
        let lower = field.to_ascii_lowercase();
        if let Comparison::Match(Value::Scalar { text, .. }) = &comparison {
            use polylogue_model::ReferenceKind as Kind;
            let kind = Kind::from_name(&lower);
            if self.origins.contains(&lower) {
                return self.reference(&format!("{lower}:{text}"), unit, span);
            }
            match kind {
                // A session field can hold an unqualified ID or prefix.
                Some(Kind::Session) => {
                    return Ok(Filter::Session {
                        id: text.clone(),
                        span,
                    });
                }
                Some(Kind::Event) if unit == Unit::Deliveries => {}
                Some(Kind::Alternate | Kind::Request | Kind::Page)
                    if fields::lookup(unit, &lower).is_some() => {}
                // Tool names are ordinary field values. A full call reference
                // has a key after its session address.
                Some(Kind::Tool) if !text.contains('#') => {}
                Some(Kind::File) if !text.contains('@') => {
                    return Err(not_built(
                        "file:<path>@<commit> references (commits are not a unit yet)",
                    ));
                }
                Some(
                    Kind::Message
                    | Kind::Block
                    | Kind::Document
                    | Kind::Event
                    | Kind::Span
                    | Kind::Annotation
                    | Kind::Alternate
                    | Kind::Delivery
                    | Kind::Request
                    | Kind::Run
                    | Kind::Result
                    | Kind::Page
                    | Kind::File
                    | Kind::Tool,
                ) => {
                    return self.reference(&format!("{lower}:{text}"), unit, span);
                }
                _ => {}
            }
        }
        if let Some((prefix, rest)) = lower.split_once('.')
            && let Some(target) = fields::relation(unit, prefix)
        {
            let inner = Span {
                start: span.start + prefix.len() + 1,
                end: span.end,
            };
            return Ok(Filter::Related {
                prefix: prefix.into(),
                target,
                filter: Box::new(self.field(target, rest, comparison, inner)?).into(),
                span,
            });
        }
        let Some(id) = crate::asked::field_with_session(self.asked, unit, &lower) else {
            return Err(unknown_field(self.text, field, unit, span));
        };
        let def = id.declaration();
        // A set on a field compared by value matches any one of its values.
        if let Comparison::Match(Value::Set { values }) = &comparison
            && matches!(
                def.kind,
                Kind::Number | Kind::Money | Kind::Duration | Kind::Time | Kind::Bool
            )
        {
            return values
                .iter()
                .map(|value| self.field(unit, field, Comparison::Match(value.clone()), span))
                .collect::<Result<_, _>>()
                .map(Filter::Any);
        }
        let test = match comparison {
            Comparison::Match(Value::Any) => Test::Any,
            comparison if def.kind != Kind::Special => {
                self.test(def, def.kind, &comparison, span)?
            }
            comparison
                if def.name == "since"
                    && matches!(&comparison, Comparison::Match(Value::Scalar {text,..}) if text == "seen") =>
            {
                if !matches!(unit, Unit::Sessions | Unit::Annotations | Unit::Feed) {
                    return Err(QueryError::BadValue {
                        field: "since".into(),
                        value: "seen".into(),
                        position: span.start,
                        message: "since:seen applies to sessions, annotations and the feed".into(),
                    });
                }
                Test::Special(SpecialCondition::SinceSeen)
            }
            _ if id == FieldId::FeedSince => {
                return Err(QueryError::Invalid {
                    message: "feed takes since:seen or after:POSITION".into(),
                    position: span.start,
                });
            }
            comparison if matches!(def.name, "since" | "until" | "seen_by") => {
                let Comparison::Match(Value::Scalar { text, .. }) = &comparison else {
                    return Err(QueryError::Invalid {
                        message: format!("{0} takes {0}:VALUE", def.name),
                        position: span.start,
                    });
                };
                Test::Time(TimeTest::Within(self.time(text, span)?))
            }
            comparison
                if matches!(
                    id,
                    FieldId::SessionsPath | FieldId::SessionsTool | FieldId::SessionsAction
                ) =>
            {
                Test::Special(SpecialCondition::ToolCalls(Box::new(self.field(
                    Unit::ToolCalls,
                    def.name,
                    comparison,
                    span,
                )?)))
            }
            Comparison::Match(value) => Test::Special(match value {
                Value::Scalar { text, quoted } => SpecialCondition::One { text, quoted },
                Value::Unknown => SpecialCondition::Unknown,
                Value::Known => SpecialCondition::Known,
                Value::Parameter { name } => SpecialCondition::Parameter(name),
                set => SpecialCondition::Set(alternatives(&set)),
            }),
            Comparison::Within(_) => return Err(not_a_time(def.name, span)),
            Comparison::Compare(op, value) => Test::Special(SpecialCondition::Compare(op, value)),
            Comparison::Between(from, to) => Test::Special(SpecialCondition::Between(from, to)),
        };
        Ok(Filter::Field(FieldTest {
            field: id,
            test,
            span,
        }))
    }

    /// `comparison` on a value of `def` that compares as `kind`.
    pub fn test(
        &self,
        def: &Field,
        kind: Kind,
        comparison: &Comparison,
        span: Span,
    ) -> Result<Test, QueryError> {
        let name = def.name;
        let bad = |value: &str, message: String| QueryError::BadValue {
            field: name.to_owned(),
            value: value.to_owned(),
            position: span.start,
            message,
        };
        let scalar = |text: &str| {
            def.kind
                .scalar(name, text)
                .map_err(|message| bad(text, message))
        };
        use Comparison::{Between, Compare, Match, Within};
        // A duration alone is an instant that far back, which no stored
        // time equals: the range it means is written `F in last D`.
        let bare_duration = |text: &str| match query_language::time::duration(text) {
            Some(_) => Err(bad(
                text,
                format!("a bare duration is not a time instant; write `{name} in last {text}`"),
            )),
            None => Ok(()),
        };
        Ok(match (kind, comparison) {
            (_, Match(Value::Any)) => Test::Any,
            (_, Match(Value::Unknown)) => Test::Unknown,
            (_, Match(Value::Known)) => Test::Known,
            (Kind::Match, Match(value)) => {
                let mut values = alternatives(value);
                if let Some(set) = def.values {
                    for value in &mut values {
                        let Some(declared) = set.iter().find(|s| s.eq_ignore_ascii_case(value))
                        else {
                            return Err(bad(value, closed_set_message(def, value)));
                        };
                        *value = (*declared).to_owned();
                    }
                } else {
                    for value in &mut values {
                        *value = value.to_lowercase();
                    }
                }
                // A field that stores its own unknown word answers both that
                // word and `unknown` with a missing-value test.
                let stored_unknown = def.stored_unknown;
                let before = values.len();
                values.retain(|value| {
                    !stored_unknown.is_some_and(|word| {
                        value.eq_ignore_ascii_case("unknown") || value.eq_ignore_ascii_case(word)
                    })
                });
                Test::OneOf {
                    unknown: values.len() != before,
                    values,
                }
            }
            (Kind::Match, Compare(op, value)) => Test::TextCompare(*op, value.to_lowercase()),
            (Kind::Prefix, Compare(op @ (Op::Eq | Op::Ne), value)) => {
                Test::PrefixCompare(*op, value.clone())
            }
            (Kind::Prefix, Match(value)) => Test::Prefix(alternatives(value)),
            (Kind::Substring, Match(value)) => Test::Substring(alternatives(value)),
            (Kind::Subtree, Match(value)) => Test::Subtree(alternatives(value)),
            (Kind::Bool, Match(Value::Scalar { text, .. })) => {
                Test::Bool(match text.to_ascii_lowercase().as_str() {
                    "true" | "yes" | "1" => true,
                    "false" | "no" | "0" => false,
                    _ => return Err(bad(text, format!("{name} is true or false"))),
                })
            }
            (Kind::Number | Kind::Money | Kind::Duration, Match(Value::Scalar { text, .. })) => {
                Test::NumberEquals(scalar(text)?)
            }
            (Kind::Number | Kind::Money | Kind::Duration, Compare(op, value)) => {
                Test::NumberCompare(*op, scalar(value)?)
            }
            (Kind::Number | Kind::Money | Kind::Duration, Between(from, to)) => {
                Test::NumberBetween(scalar(from)?, scalar(to)?)
            }
            (
                Kind::Time,
                Match(Value::Scalar { text, .. }) | Within(Value::Scalar { text, .. }),
            ) => {
                if matches!(comparison, Match(_)) {
                    bare_duration(text)?;
                }
                Test::Time(TimeTest::Within(self.time(text, span)?))
            }
            (Kind::Time, Compare(op, value)) => {
                if matches!(op, Op::Eq | Op::Ne) {
                    bare_duration(value)?;
                }
                let at = self.time(value, span)?;
                if matches!(op, Op::Contains | Op::Prefix) {
                    return Err(not_built("this time comparison operator"));
                }
                Test::Time(TimeTest::Compare(*op, at))
            }
            (Kind::Time, Between(from, to)) => Test::Time(TimeTest::Between(
                self.time(from, span)?,
                self.time(to, span)?,
            )),
            (_, Within(_)) => return Err(not_a_time(name, span)),
            (kind, comparison) => {
                return Err(QueryError::Invalid {
                    message: format!(
                        "{name} is a {} field; {}",
                        kind_name(kind),
                        match comparison {
                            Match(_) => "it takes a comparison such as `>`".to_owned(),
                            _ => format!("write {name}:VALUE"),
                        }
                    ),
                    position: span.start,
                });
            }
        })
    }

    /// A time expression resolved against the query's clock.
    pub fn time(&self, text: &str, span: Span) -> Result<ResolvedTime, QueryError> {
        crate::time::resolve(text, self.clock).map_err(|mut error| {
            error.position = span.start;
            QueryError::language(error, self.text)
        })
    }
}

impl Binder<'_> {
    /// A comparison of a field with a literal compares as that field when the
    /// field is a number, amount, duration or time, or names a time through a
    /// relation; otherwise it is a computed comparison.
    fn compares_as_field(&self, unit: Unit, name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        let numeric =
            crate::asked::field_with_session(self.asked, unit, &lower).is_some_and(|id| {
                matches!(
                    id.declaration().kind,
                    Kind::Number | Kind::Money | Kind::Duration | Kind::Time
                )
            });
        numeric || self.names_time(unit, &lower)
    }

    /// The field `name` reaches from `unit` is a time column.
    fn names_time(&self, unit: Unit, name: &str) -> bool {
        if name == "session" && fields::has_session(unit) {
            return false;
        }
        if let Some((prefix, rest)) = name.split_once('.')
            && let Some(target) = fields::relation(unit, prefix)
        {
            return self.names_time(target, rest);
        }
        crate::asked::field_with_session(self.asked, unit, name).is_some_and(|id| {
            let def = id.declaration();
            def.kind != Kind::Special && def.column_kind() == crate::ColKind::Time
        })
    }
}

fn search_word(text: &str, mode: TextMode) -> Result<String, QueryError> {
    match mode {
        TextMode::Prefix => Ok(format!("{text}*")),
        TextMode::Word | TextMode::Phrase => Ok(text.to_owned()),
        TextMode::Approximate => Err(not_built("approximate text search")),
    }
}

/// The values a condition lists: a set's members, the shared language's
/// `unknown` and `known` by name, a parameter by its `$name`.
pub fn alternatives(v: &Value) -> Vec<String> {
    match v {
        Value::Scalar { text, .. } => vec![text.clone()],
        Value::Set { values } => values.iter().flat_map(alternatives).collect(),
        Value::Unknown => vec!["unknown".into()],
        Value::Known => vec!["known".into()],
        Value::Parameter { name } => vec![format!("${name}")],
        Value::Any => vec![],
    }
}

/// `F in RANGE` on a field that holds no time.
fn not_a_time(name: &str, span: Span) -> QueryError {
    QueryError::Invalid {
        message: format!("{name} holds no time; `in` takes a time field and a period"),
        position: span.start,
    }
}

/// The one value in a scalar position.
pub fn value_text(value: &Value) -> Result<&str, QueryError> {
    match value {
        Value::Scalar { text, .. } => Ok(text),
        Value::Unknown => Ok("unknown"),
        Value::Parameter { name } => Ok(name),
        _ => Err(not_built("a set in this scalar position")),
    }
}

pub fn bind_unit(name: &str) -> Result<Unit, QueryError> {
    Unit::from_name(name.strip_prefix("pl.").unwrap_or(name))
        .ok_or_else(|| not_built(&format!("unit {name}")))
}

pub(crate) fn not_built(what: &str) -> QueryError {
    QueryError::NotBuilt {
        what: what.to_owned(),
    }
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Match | Kind::Prefix => "match",
        Kind::Substring => "substring",
        Kind::Subtree => "path",
        Kind::Number => "number",
        Kind::Money => "money",
        Kind::Duration => "duration",
        Kind::Time => "time",
        Kind::Bool => "true/false",
        Kind::Special => "special",
    }
}

/// The message refused for a value outside a closed set: the set, and the
/// units where the value does exist (`"error" is an outcome of tool_calls`).
pub fn closed_set_message(def: &Field, value: &str) -> String {
    let set = def.values.unwrap_or(&[]).join(", ");
    let elsewhere: Vec<&str> = fields::FIELDS
        .iter()
        .filter(|f| f.name == def.name && f.unit != def.unit)
        .filter(|f| {
            f.values
                .is_some_and(|vs| vs.iter().any(|v| v.eq_ignore_ascii_case(value)))
        })
        .map(|f| f.unit.name())
        .collect();
    let mut m = format!("{} on {} is one of {set}", def.name, def.unit.name());
    if let Some(u) = elsewhere.first() {
        let article = if def.name.starts_with(['a', 'e', 'i', 'o', 'u']) {
            "an"
        } else {
            "a"
        };
        m.push_str(&format!("; \"{value}\" is {article} {} of {u}", def.name));
    }
    m
}

/// A field `unit` does not have, with the nearest names it does.
pub fn unknown_field(text: &str, field: &str, unit: Unit, span: Span) -> QueryError {
    let mut pool: Vec<&str> = fields::names(unit).collect();
    if fields::has_session(unit) {
        pool.extend(fields::names(Unit::Sessions));
    }
    let mut similar = query_language::parse::closest(field, pool.into_iter());
    similar.truncate(3);
    let suggestion = match similar.as_slice() {
        [one] => text.get(span.start..).and_then(|source| {
            let spelling = source.get(..field.len())?;
            if !spelling.eq_ignore_ascii_case(field) {
                return None;
            }
            Some(format!(
                "{}{}{}",
                &text[..span.start],
                one,
                &source[field.len()..]
            ))
        }),
        _ => None,
    };
    QueryError::UnknownField {
        field: field.to_owned(),
        unit: unit.name().to_owned(),
        position: span.start,
        similar,
        suggestion,
    }
}

#[cfg(test)]
mod tests;
