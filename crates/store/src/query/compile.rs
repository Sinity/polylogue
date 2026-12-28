//! Compiling a parsed query to the statements that read its answer, with
//! bound parameters ([`Statements`]). The answer has a total order; the
//! caller pages it by key and counts it without that order. There is no
//! row cap: a page is how much travels now, never how much is answered.

use crate::query::ast::*;
use crate::query::fields::{self, Aliases, Kind};
use crate::query::time::{self, Milliseconds, Time};
use crate::query::units::{self, Index, Search, Via};
use combine::join;
use polylogue_query::QueryError;
use polylogue_query::bound::QueryBinding;
pub use polylogue_query::search::SnippetTerms;
use polylogue_query::selection::{FieldSelection, Order, Selection, contains_order};
pub use polylogue_query::{
    Bindings, ColKind, Column, ColumnReference, Definition, Options, SavedQuery, SavedResultSource,
    Shape,
};
use serde::Serialize;

/// Moves what one part of a query recorded beside its SQL into another,
/// each item kept once: notes, parts that could not run, the ID checks and
/// index-generation and annotation-history requirements verified before
/// reading, and the definitions used. Compilers and programs hold these
/// lists under the same names; resolved times and snippet terms are merged
/// where a part's own rules say.
macro_rules! merge_recorded {
    ($into:expr, $from:expr) => {{
        use $crate::query::compile::combine::join;
        let (into, from) = (&mut $into, &mut $from);
        join(&mut into.notes, &mut from.notes);
        join(&mut into.incomplete, &mut from.incomplete);
        join(&mut into.id_checks, &mut from.id_checks);
        join(&mut into.annotation_cutoffs, &mut from.annotation_cutoffs);
        join(&mut into.definitions, &mut from.definitions);
    }};
}

mod combine;
mod conditions;
pub(crate) mod custom_fields;
mod expression;
mod program;
pub(crate) use program::native_projection;
mod ranking;
mod relations;
mod saved;
mod search;
mod sequences;
mod stages;
mod statements;
use conditions::unknown_field;
use polylogue_query::filter::{bind_unit, value_text};
use ranking::{LoweringContext, Ranking, RowPurpose};
use relations::{Relation, RelationColumn, RowSql};
pub use statements::{
    Candidates, PageColumns, RecentSearch, ScopedSearch, SimilarSearch, Statements, TextSearch,
    page_of,
};

/// Reciprocal rank fusion gives a row `1 / (FUSION_K + place)` in each ranked
/// list it is in, with the shared query language's constant.
use query_language::fusion::K as FUSION_K;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Param {
    Int(i64),
    Real(f64),
    Text(String),
}

/// An ID-shaped word or a field condition on a session ID: it names at
/// most one session, and a reference names exactly one. The caller checks
/// that before running the query.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IdCheck {
    pub word: String,
    /// A reference that names no session is `not_found`; a field condition
    /// on an ID no session has matches no row.
    pub reference: bool,
    /// Returns the session IDs the word may name (at most a few).
    pub sql: String,
    pub params: Vec<Param>,
}

/// Rows attached to each result row (`with messages(id, role)[last:1]`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AttachedRowsPlan {
    pub name: String,
    /// The child rows of a page's parents, whose `_pk`s bind as one JSON
    /// array to the parameter after `params`: each row's parent key as
    /// `_parent`, then its columns, in each parent's order and inside the
    /// attachment's windows.
    pub sql: String,
    pub params: Vec<Param>,
    pub columns: Vec<Column>,
}

/// One top-level condition counted alone, for `--why`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WhyClause {
    /// A population-changing default can have its own kept-row count.
    pub matches_sql: Option<String>,
    pub clause: String,
    pub sql: String,
    /// The rows every other top-level condition keeps, without this one:
    /// what an empty answer reads to name the condition that emptied it.
    pub without_sql: Option<String>,
    /// For a top-level `since:` (`until:`), the latest (earliest) stored
    /// time, in milliseconds, among the rows the other conditions keep: the
    /// nearest bound that would match.
    pub nearest_sql: Option<String>,
}

/// The counts that explain a query's answer, compiled from its plan when
/// `--why` or an empty answer asks for them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Explanations {
    /// The query as written.
    pub query: String,
    /// Each top-level condition counted alone.
    pub clauses: Vec<WhyClause>,
    /// The rows the defaults alone keep.
    pub of: String,
    /// Each default the unit applied, with the count of rows without that
    /// one default, so an answer names what its defaults hid.
    pub defaults: Vec<WhyClause>,
    pub params: Vec<Param>,
    pub clock: query_language::time::Clock,
}

/// A `similar:` term to rank by: the text whose similarity to each stored
/// text the caller computes and supplies while the query runs
/// (`pl_similarity`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SemanticMatch {
    pub text: String,
    /// Every semantic selection also has a text relevance ranking.
    pub text_ranked: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RowKind {
    UnitRows { unit: Unit, columns: Vec<String> },
    Group { columns: Vec<String> },
    Summary,
    Distinct { columns: Vec<String> },
}

#[derive(Debug, Clone, Serialize)]
pub struct Program {
    pub read_as: String,
    pub query: String,
    pub row_kind: RowKind,
    pub unit: Unit,
    pub shape: Shape,
    /// The physical or logical meaning of a session row's native identity.
    #[serde(skip)]
    pub session_rows: SessionRows,
    /// The statements that select, page, count and read the answer's rows.
    pub statements: Statements,
    pub params: Vec<Param>,
    /// Every output column but `_pk` (each row unit's key).
    pub columns: Vec<Column>,
    /// Physical SQL slots for logical output names. Private identity and order
    /// slots never share the namespace of a user alias.
    pub column_slots: std::collections::BTreeMap<String, String>,
    #[serde(skip)]
    output_schema: query_language::catalog::OutputSchema,
    /// Paths of current native cells at the answer boundary. Rank and hit
    /// evidence belong to the occurrence, as do all projected relation cells.
    #[serde(skip)]
    pub current_fields: Option<Vec<String>>,
    /// A relevance score is available, even when another key orders the rows.
    pub ranked: bool,
    /// Relevance participates in the ordering used to select or page rows.
    #[serde(skip)]
    pub order_uses_rank: bool,
    /// What a row's snippet looks for: the positive top-level terms of each
    /// query that this one combines.
    pub snippet_terms: Vec<SnippetTerms>,
    pub id_checks: Vec<IdCheck>,
    pub annotation_cutoffs: Vec<i64>,
    pub attach: Vec<AttachedRowsPlan>,
    pub notes: Vec<String>,
    /// Parts that could not run; the outcome is then `incomplete`.
    pub incomplete: Vec<String>,
    pub page_size: u64,
    /// The part of the selection's ordered rows the answer holds, when
    /// `limit`, `first` or `offset` stages cut it: the keys and count
    /// statements select only those rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<RowWindow>,
    /// `similar:`: the text to embed and rank by.
    pub near: Option<SemanticMatch>,
    /// The similarities to that text, once [`Program::ranking`] resolved them.
    #[serde(skip)]
    pub similarity: Option<std::sync::Arc<crate::vectors::Similarity>>,
    /// The answer rows have their own semantic similarities to count.
    pub counts_near: bool,
    /// Saved-query revisions and result-name IDs resolved for this execution.
    pub definitions: Vec<Definition>,
    /// The fields defined in the archive that the query names.
    #[serde(skip)]
    pub asked: Vec<String>,
    /// The instant and zone the times were resolved against.
    pub clock: query_language::time::Clock,
    /// Shared expression resolutions carried unchanged by every continuation.
    pub resolved_times: Vec<query_language::time::ResolvedTime>,
    /// `| measure WHAT`: the measurement to run over the sessions `sql`
    /// selects, instead of returning its rows.
    pub measure: Option<Measure>,
    /// The answer's total order, as columns of its page statement; a page
    /// continues after the last row's values of these columns. Empty for a
    /// summary, which is one row.
    pub order: Vec<OrderKey>,
    /// No row's order values can change: the order is a unit's own
    /// recorded times and identity, so a row never moves in the listing.
    #[serde(skip)]
    pub order_fixed: bool,
    /// The time in milliseconds none of its rows can come before, when each
    /// row depends only on the file that says it
    /// ([`QueryBinding::rows_since`]).
    #[serde(skip)]
    pub rows_since: Option<i64>,
    /// The files outside the index its rows and count depend on.
    #[serde(skip)]
    pub(crate) reads: Reads,
}

/// The separately committed files a selection reads, recorded where the
/// compiler writes each reference to them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Reads {
    /// The full-text files.
    pub postings: bool,
    /// The words of tool output.
    pub output: bool,
    /// Their relevance scores, which any change to the files can move.
    pub ranks: bool,
    /// The query archive (queries.db).
    pub queries: bool,
}

impl Program {
    /// Whether changes to the full-text files can change this population.
    pub fn uses_search_postings(&self) -> bool {
        self.reads.postings
    }

    /// Whether it looks for words in tool output.
    pub fn searches_output(&self) -> bool {
        self.reads.output
    }

    /// Whether a cursor must keep the original full-text publication.
    pub fn cursor_depends_on_search_rank(&self) -> bool {
        self.order_uses_rank
            // A relation can consume rank through an earlier cut, a renamed
            // column, a predicate or a nested operand. The final output order
            // alone cannot establish independence.
            || (self.statements.hydration.is_none() && self.reads.ranks)
    }
}

/// A cut of ordered rows: `count` rows (all when `None`) after the first
/// `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RowWindow {
    pub offset: i64,
    pub count: Option<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SessionRows {
    Physical,
    Logical,
    /// A private SQL coordinate, selected with the selected operand's values.
    PerRow(String),
}

impl SessionRows {
    pub fn logical(&self, row: &serde_json::Value) -> Option<bool> {
        match self {
            Self::Physical => Some(false),
            Self::Logical => Some(true),
            Self::PerRow(column) => row.get(column)?.as_i64().map(|value| value != 0),
        }
    }

    fn sql(&self, alias: &str) -> String {
        match self {
            Self::Physical => "0".into(),
            Self::Logical => "1".into(),
            Self::PerRow(column) => format!("{alias}.{}", column_sql(column)),
        }
    }
}

/// One term of an answer's order: a column of the answer and its
/// direction. SQLite sorts NULL first in ascending order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct OrderKey {
    pub column: String,
    pub descending: bool,
    /// The key is `<the next key> IS NULL`: it splits the rows into those
    /// with a value and those without, and a page reads each part in the
    /// order of the keys after it, so one index on the next key serves both.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub partition: bool,
    /// The key's values are bytes, which a page carries as hexadecimal text.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bytes: bool,
    /// The key is never NULL, so a page after a row is a plain range on it
    /// that an index seeks (a saved result's row ordinal).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub not_null: bool,
}

impl OrderKey {
    fn ascending(column: &str) -> Self {
        Self {
            column: column.to_owned(),
            ..Self::default()
        }
    }

    /// The bound parameter `?{n}` as this key's stored value.
    pub(crate) fn bound(&self, n: usize) -> String {
        if self.bytes {
            format!("unhex(?{n})")
        } else {
            format!("?{n}")
        }
    }
}

/// Whether a row with these order `values` is in the second part of a
/// partitioned `order` ([`OrderKey::partition`]): the rows without a value.
pub fn in_second_part(order: &[OrderKey], values: &[serde_json::Value]) -> bool {
    order.first().is_some_and(|key| key.partition)
        && values
            .first()
            .is_some_and(|value| value.as_i64() == Some(1) || value.as_bool() == Some(true))
}

/// One term of the order a selection's rows are read in, before it has a
/// column.
#[derive(Debug, Clone)]
struct OrderTerm {
    sql: String,
    descending: bool,
    role: OrderRole,
}

/// What an order term's value is, where a page reads it by that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrderRole {
    Value,
    /// A comparison across the population, with no index order.
    Comparison,
    /// Whether the next term has no value ([`OrderKey::partition`]).
    Missing,
    /// The ranking, which a ranked row carries as `_rank`.
    Rank,
    /// A message's session order, which is bytes ([`OrderKey::bytes`]).
    SessionOrder,
}

impl OrderTerm {
    fn new(sql: String, descending: bool, role: OrderRole) -> Self {
        Self {
            sql,
            descending,
            role,
        }
    }

    fn value(sql: String, descending: bool) -> Self {
        Self::new(sql, descending, OrderRole::Value)
    }

    /// `value` with the rows that have none after those that do, in either
    /// direction.
    fn missing_last(value: Self) -> [Self; 2] {
        let missing = format!("{} IS NULL", value.sql);
        [Self::new(missing, false, OrderRole::Missing), value]
    }

    fn session_order(message: &str, descending: bool) -> Self {
        let sql = format!("{message}.session_order");
        Self::new(sql, descending, OrderRole::SessionOrder)
    }
}

/// An ORDER BY list over order terms.
fn order_terms(order: &[OrderTerm]) -> String {
    order
        .iter()
        .map(|term| format!("{}{}", term.sql, if term.descending { " DESC" } else { "" }))
        .collect::<Vec<_>>()
        .join(", ")
}

/// One hidden column `{prefix}{i}` per order term, to select beside the
/// row, and the order keys over them.
fn hidden_order(order: &[OrderTerm], prefix: &str) -> (Vec<String>, Vec<OrderKey>) {
    order
        .iter()
        .enumerate()
        .map(|(i, term)| {
            let column = format!("{prefix}{i}");
            (
                format!("{} AS {column}", term.sql),
                OrderKey {
                    column,
                    descending: term.descending,
                    partition: i == 0 && term.role == OrderRole::Missing,
                    bytes: term.role == OrderRole::SessionOrder,
                    not_null: false,
                },
            )
        })
        .unzip()
}

/// An ORDER BY list over order keys.
pub(crate) fn order_by(keys: &[OrderKey]) -> String {
    order_by_in_direction(keys, false)
}

fn order_by_in_direction(keys: &[OrderKey], reverse: bool) -> String {
    keys.iter()
        .map(|k| {
            let dir = if k.descending ^ reverse { " DESC" } else { "" };
            format!("\"{}\"{dir}", k.column)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Measure {
    pub what: String,
    /// The same unit defaults before the query adds its conditions.
    pub population_sql: Option<String>,
    /// The query named no conditions: the measurement covers every session.
    pub everything: bool,
    /// Top-level `since:`/`until:` on the sessions, as Unix ms (`since`
    /// inclusive). A measure over messages counts only the messages inside.
    pub since: Option<i64>,
    pub until: Option<i64>,
}

impl Program {
    pub fn column_slot<'a>(&'a self, name: &'a str) -> &'a str {
        self.column_slots.get(name).map_or(name, String::as_str)
    }

    /// Logical declarations in the order emitted, including empty answers.
    pub fn output_schema(&self) -> &query_language::catalog::OutputSchema {
        &self.output_schema
    }
}

pub fn compile(text: &str, opts: &Options) -> Result<Program, QueryError> {
    query_language::depth::deeper(|| {
        let plan = polylogue_query::compile(text, opts)?;
        lower(&plan, opts)
    })
}
pub fn lower(plan: &polylogue_query::plan::Plan, opts: &Options) -> Result<Program, QueryError> {
    lower_bound(plan, None, opts)
}

/// Lowers `plan`, bound for this execution once: `bound` when the caller
/// already bound it with `opts`.
pub fn lower_bound(
    plan: &polylogue_query::plan::Plan,
    bound: Option<&QueryBinding>,
    opts: &Options,
) -> Result<Program, QueryError> {
    let saved_results = &plan.bindings().saved_results;
    lower_with_methods(plan, bound, opts, saved_results, Methods::Unavailable)
}

/// Saved results by ID.
pub(crate) type SavedResults = std::collections::BTreeMap<String, SavedResultSource>;

#[derive(Clone, Copy)]
pub(crate) enum Methods<'a> {
    Unavailable,
    Read(&'a crate::Reader<'a>),
    Condition(&'a str),
}

/// Lowers `plan` over `saved_results`, the saved results it names as this
/// read holds them.
pub(crate) fn lower_with_methods(
    plan: &polylogue_query::plan::Plan,
    bound: Option<&QueryBinding>,
    opts: &Options,
    saved_results: &SavedResults,
    methods: Methods<'_>,
) -> Result<Program, QueryError> {
    compile_plan(plan, bound, opts, saved_results, methods, false).map(|(program, _)| program)
}

/// The counts that explain the answer `plan` gives under `opts`.
pub(crate) fn explanations(
    plan: &polylogue_query::plan::Plan,
    bound: Option<&QueryBinding>,
    opts: &Options,
    saved_results: &SavedResults,
    methods: Methods<'_>,
) -> Result<Explanations, QueryError> {
    compile_plan(plan, bound, opts, saved_results, methods, true)
        .map(|(_, explanations)| explanations)
}

fn compile_plan(
    plan: &polylogue_query::plan::Plan,
    bound: Option<&QueryBinding>,
    opts: &Options,
    saved_results: &SavedResults,
    methods: Methods<'_>,
    explains: bool,
) -> Result<(Program, Explanations), QueryError> {
    for (id, saved_result) in &plan.bindings().saved_results {
        let current = saved_results
            .get(id)
            .ok_or_else(|| QueryError::Unavailable {
                reason: format!("saved result {id:?} is absent from this read"),
            })?;
        if [ResultPart::Rows, ResultPart::Matches]
            .into_iter()
            .any(|part| saved_result.output_schema(part) != current.output_schema(part))
        {
            return Err(QueryError::Unavailable {
                reason: format!("saved result {id:?} differs from its bound columns"),
            });
        }
    }
    let owned;
    let bound = match bound {
        Some(bound) => bound,
        None => {
            owned = plan.bound(opts)?;
            &owned
        }
    };
    let mut compiler = Compiler::new(plan.diagnostic_text(), opts, plan.bindings());
    compiler.saved_results = saved_results;
    compiler.methods = methods;
    compiler.counts = true;
    compiler.explains = explains;
    let mut relation = compiler
        .lower_relation(bound, RowPurpose::answer())
        .map_err(|error| plan.locate_diagnostic(error))?;
    relation.show_kept(&opts.fields)?;
    let (clauses, of, defaults) = std::mem::take(&mut compiler.why);
    let mut program = compiler.finish_answer(relation, plan.read_as());
    program.asked = plan.bindings().asked.keys().cloned().collect();
    program.rows_since = bound
        .rows_since()
        .map(|since| crate::query::time::floor_ms(since.start()));
    let mut used: Vec<Definition> = plan
        .definitions()
        .iter()
        .map(|definition| Definition {
            name: definition.name.clone(),
            revision: definition.revision.clone(),
        })
        .collect();
    used.extend(
        plan.bindings()
            .saved_result_names
            .iter()
            .map(|(name, id)| Definition {
                name: format!("result:{name}"),
                revision: format!("result:{id}"),
            }),
    );
    join(&mut program.definitions, &mut used);
    // An attached list and a shown column share the output row's names
    // (docs/query.md, attached rows). A field a condition only tests has a
    // slot but is not shown, so it cannot clash with a list.
    if let Some(attached) = program.attach.iter().find(|attached| {
        program
            .columns
            .iter()
            .any(|column| column.name == attached.name)
    }) {
        return Err(QueryError::Invalid {
            message: format!(
                "the column {:?} has the name of the attached {} list; name the column differently",
                attached.name, attached.name
            ),
            position: 0,
        });
    }
    program.query = plan.text().to_owned();
    let explanations = Explanations {
        query: program.query.clone(),
        clauses,
        of,
        defaults,
        params: program.params.clone(),
        clock: program.clock.clone(),
    };
    Ok((program, explanations))
}

/// The unit a query's rows currently are, and the aliases they are read
/// through.
#[derive(Debug, Clone)]
pub(crate) struct RowContext {
    unit: Unit,
    a: Aliases,
}

impl RowContext {
    fn plain(unit: Unit) -> Self {
        Self {
            unit,
            a: Aliases::plain(),
        }
    }
}

/// The rows of `| matches`: an SQL body selecting `_pk` and `columns`,
/// ordered by `order` (columns it also selects), and whether it needs
/// `WITH RECURSIVE`.
struct MatchRel {
    sql: String,
    columns: Vec<RelationColumn>,
    order: Vec<OrderKey>,
    step_unit: Unit,
    recursive: bool,
}

pub(crate) struct Compiler<'a> {
    methods: Methods<'a>,
    resolved_times: std::cell::RefCell<Vec<query_language::time::ResolvedTime>>,
    text: &'a str,
    opts: &'a Options,
    /// The definitions the plan holds.
    bindings: &'a Bindings,
    /// The saved results the plan names, as this read holds them.
    saved_results: &'a SavedResults,
    // A statement and its embedded operands share one positional namespace.
    // Attachments use a separate compiler and parameter list.
    params: std::rc::Rc<std::cell::RefCell<Vec<Param>>>,
    ctes: Vec<String>,
    notes: Vec<String>,
    incomplete: Vec<String>,
    snippet_terms: Vec<SnippetTerms>,
    id_checks: Vec<IdCheck>,
    annotation_cutoffs: Vec<i64>,
    /// The `seen_by:` cutoff of the annotation selection being lowered:
    /// every row alias it reads through stands as of then.
    annotations_as_of: Option<i64>,
    /// Fields shown beside each row because a condition or sort named them.
    shown: Vec<RowColumn>,
    current_fields: Option<Vec<String>>,
    aliases: usize,
    /// The `similar:` text a statement of this query scores against,
    /// which execution embeds before reading.
    similar_text: Option<SemanticMatch>,
    definitions: Vec<Definition>,
    /// Top-level `since:`/`until:` bounds on the sessions, for measures.
    session_window: (Option<i64>, Option<i64>),
    /// Whether a `since:` or `until:` in an enclosing conjunction bounds
    /// the rows being lowered, so a condition below it reads few rows.
    time_windowed: bool,
    /// The top-level conditions whose possible rows an index names.
    candidates: Vec<Candidates>,
    /// Whether this compiler's rows are the answer, which has a count.
    counts: bool,
    /// Whether to compile the counts that explain the answer.
    explains: bool,
    why: (Vec<WhyClause>, String, Vec<WhyClause>),
    attach: Vec<AttachedRowsPlan>,
    /// The last relation slot or step number given out, shared by every
    /// compiler of one query, so no two slots or steps share a name.
    slots: std::rc::Rc<std::cell::Cell<usize>>,
    /// Session aliases whose rows are logical sessions: their time is the
    /// activity of the whole logical session (docs/sessions.md).
    logical_sessions: std::cell::RefCell<Vec<String>>,
    reads: std::cell::Cell<Reads>,
}

impl<'a> Compiler<'a> {
    fn new(text: &'a str, opts: &'a Options, bindings: &'a Bindings) -> Self {
        Self {
            text,
            opts,
            bindings,
            saved_results: &bindings.saved_results,
            methods: Methods::Unavailable,
            params: Default::default(),
            ctes: vec![],
            logical_sessions: Default::default(),
            reads: Default::default(),
            notes: vec![],
            incomplete: vec![],
            snippet_terms: vec![],
            resolved_times: Default::default(),
            id_checks: vec![],
            annotation_cutoffs: vec![],
            annotations_as_of: None,
            shown: vec![],
            current_fields: None,
            aliases: 0,
            similar_text: None,
            definitions: vec![],
            session_window: (None, None),
            time_windowed: false,
            candidates: vec![],
            counts: false,
            explains: false,
            why: Default::default(),
            attach: Vec::new(),
            slots: Default::default(),
        }
    }

    /// A compiler for a query inside this one, naming its slots and steps
    /// apart from this one's.
    fn nested<'b>(&self, text: &'b str) -> Compiler<'b>
    where
        'a: 'b,
    {
        let mut nested = Compiler::new(text, self.opts, self.bindings);
        nested.saved_results = self.saved_results;
        nested.methods = self.methods;
        nested.slots = self.slots.clone();
        nested
    }

    /// Takes over what a compiler of one part of this query recorded:
    /// notes, checks, definitions and resolved times.
    fn absorb(&mut self, mut part: Compiler<'_>) {
        merge_recorded!(*self, part);
        let mut resolved = self.resolved_times.borrow_mut();
        for time in part.resolved_times.into_inner() {
            if !resolved.contains(&time) {
                resolved.push(time);
            }
        }
    }

    /// Takes over a part whose rows this query's rows depend on: what it
    /// recorded, its snippet terms and the files it reads.
    fn absorb_operand(&mut self, mut part: Compiler<'_>) {
        join(&mut self.snippet_terms, &mut part.snippet_terms);
        let theirs = part.reads.get();
        self.record_reads(|reads| {
            reads.postings |= theirs.postings;
            reads.output |= theirs.output;
            reads.ranks |= theirs.ranks;
            reads.queries |= theirs.queries;
        });
        self.absorb(part);
    }

    fn record_reads(&self, record: impl FnOnce(&mut Reads)) {
        let mut reads = self.reads.get();
        record(&mut reads);
        self.reads.set(reads);
    }

    /// The FROM clause of a unit's rows, which this query reads.
    fn base_from(&self, unit: Unit, a: &Aliases) -> String {
        if units::in_query_archive(unit) {
            self.record_reads(|reads| reads.queries = true);
        }
        units::spec(unit).from(a)
    }

    /// A fresh relation column name.
    fn slot(&self) -> String {
        format!("_rel_value{}", self.next_number())
    }

    fn next_number(&self) -> usize {
        self.slots.set(self.slots.get() + 1);
        self.slots.get()
    }

    fn parameter_count(&self) -> usize {
        self.params.borrow().len()
    }

    fn bind(&mut self, p: Param) -> String {
        let mut params = self.params.borrow_mut();
        params.push(p);
        format!("?{}", params.len())
    }

    fn operand(&self) -> Self {
        let mut inner = self.nested(self.text);
        inner.params = self.params.clone();
        inner
    }

    fn text_param(&mut self, s: &str) -> String {
        self.bind(Param::Text(s.to_owned()))
    }

    fn fresh(&mut self) -> Aliases {
        self.aliases += 1;
        Aliases {
            as_of: self.annotations_as_of,
            ..Aliases::suffixed(self.aliases)
        }
    }

    fn lower_relation(
        &mut self,
        bound: &QueryBinding,
        purpose: RowPurpose,
    ) -> Result<Relation, QueryError> {
        let mut relation = if matches!(bound.query().source, Source::Result { .. }) {
            let relation = self.saved_result_relation(bound)?;
            let stages = polylogue_query::transform_spans::stages(&bound.query().transforms, 0)?;
            self.lower_stages(bound, &stages, relation, None)?
        } else {
            self.lower_selection(bound, purpose)?
        };
        for column in &mut relation.columns {
            if !column.native_value
                && let Some(declaration) = bound.output_field(&column.name)
            {
                column.use_declaration(&declaration);
            }
        }
        Ok(relation)
    }

    fn finish_answer(self, relation: Relation, read_as: String) -> Program {
        let output_schema = relation.output_schema();
        let column_slots = relation
            .columns
            .iter()
            .filter(|column| !column.native_value || column.name != column.slot)
            .map(|column| (column.name.clone(), column.slot.clone()))
            .collect();
        let statements = match relation.rows {
            RowSql::Keyed(rows) => *rows,
            RowSql::Derived(rows) => Statements::derived(rows, relation.count, relation.members),
            RowSql::Step(_) => unreachable!("the final relation has a statement"),
        };
        // A keyed answer always counts by its own statement; the drivers
        // that supply page keys exist only where keys are hydrated.
        debug_assert!(
            statements.hydration.is_some()
                || (statements.search.is_none() && statements.similar.is_none()),
            "search and similarity drivers need hydration"
        );
        debug_assert!(
            statements.hydration.is_none() || statements.count.is_some(),
            "a keyed answer has a count"
        );
        Program {
            read_as,
            query: self.text.to_owned(),
            row_kind: relation.row_kind,
            unit: relation.unit,
            shape: relation.shape,
            session_rows: relation.session_rows,
            statements,
            params: self.params.take(),
            columns: relation
                .columns
                .into_iter()
                .map(RelationColumn::public_column)
                .collect(),
            column_slots,
            output_schema,
            current_fields: self.current_fields,
            ranked: relation.ranked,
            order_uses_rank: relation.order_uses_rank,
            snippet_terms: self.snippet_terms,
            id_checks: self.id_checks,
            annotation_cutoffs: self.annotation_cutoffs,
            attach: self.attach,
            notes: self.notes,
            incomplete: self.incomplete,
            page_size: self
                .opts
                .page_size
                .unwrap_or(default_page_size(relation.unit, relation.shape)),
            window: relation.window,
            near: self.similar_text,
            similarity: None,
            counts_near: relation.counts_near,
            definitions: self.definitions,
            asked: Vec::new(),
            clock: self.opts.clock.clone(),
            resolved_times: self.resolved_times.into_inner(),
            measure: relation.measure,
            order_fixed: relation.fixed_order.as_ref() == Some(&relation.order),
            order: relation.order,
            rows_since: None,
            reads: self.reads.get(),
        }
    }
}

/// A column of `| matches` rows, by name.
fn column_sql(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}
fn not_built(what: &str) -> QueryError {
    QueryError::NotBuilt {
        what: what.to_owned(),
    }
}

fn and_all(parts: &[String]) -> String {
    if parts.is_empty() {
        "1".into()
    } else {
        chain(parts, " AND ")
    }
}

/// The most conditions that [`chain`] writes side by side.
const SIDE_BY_SIDE: usize = 8;

/// `parts` joined by `op`, which is `" AND "` or `" OR "`. SQLite nests
/// `a OR b OR c` one level for each condition and refuses an expression of
/// more than 1,000 levels, so a longer chain is written in halves, which
/// nests by the logarithm of its length. The planner takes one chain apart
/// into its conditions again, in this order, however it is nested.
fn chain(parts: &[String], op: &str) -> String {
    if parts.len() <= SIDE_BY_SIDE {
        return parts.join(op);
    }
    let (left, right) = parts.split_at(parts.len() / 2);
    format!("({}){op}({})", chain(left, op), chain(right, op))
}

fn like_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

fn like_prefix(s: &str) -> String {
    format!("{}%", like_escape(s))
}

/// The expression naming a row's session key.
fn child_session_column(unit: Unit, a: &Aliases) -> String {
    a.expand(units::spec(unit).session_pk)
}

/// A column read from a unit's own rows: what it shows, its value's SQL and
/// the field that value is.
struct RowColumn {
    column: Column,
    sql: String,
    field: String,
}

/// The key and default columns of each unit's rows.
fn row_columns(unit: Unit, a: &Aliases, now: i64) -> (String, Vec<RowColumn>) {
    let spec = units::spec(unit);
    let cols = spec
        .columns
        .iter()
        .map(|(name, e, k)| {
            let reference = (*k == ColKind::Text)
                .then(|| polylogue_query::fields::column_reference(unit, name))
                .flatten();
            RowColumn {
                column: Column {
                    name: (*name).to_owned(),
                    kind: *k,
                    reference,
                },
                sql: e.render(a, now),
                field: (*name).to_owned(),
            }
        })
        .collect();
    (a.expand(spec.key), cols)
}

/// A relation's template over the outer aliases `a` and the target's `n`,
/// with the target's FROM clause and the condition `cond` on it.
fn relation_sql(template: &str, a: &Aliases, n: &Aliases, target: Unit, cond: &str) -> String {
    units::expand_pair(template, a, n)
        .replace("{next}", &units::adjacent_call(a, false))
        .replace("{previous}", &units::adjacent_call(a, true))
        .replace("{from}", &units::spec(target).from(n))
        .replace("{cond}", cond)
}

#[cfg(test)]
mod tests;

fn scalar(kind: ColKind, field: &str, at: usize) -> Result<(), QueryError> {
    if matches!(kind, ColKind::Ids | ColKind::Json) {
        return Err(QueryError::Invalid {
            message: format!(
                "{field} is a {}, not a scalar field",
                if kind == ColKind::Ids {
                    "selection array"
                } else {
                    "structured value"
                }
            ),
            position: at,
        });
    }
    Ok(())
}

/// The page size when the caller gives none: sessions rows are heavier
/// than other rows.
fn default_page_size(unit: Unit, shape: Shape) -> u64 {
    if unit == Unit::Sessions && shape == Shape::Rows {
        20
    } else {
        50
    }
}

fn literal_expression(expression: &Expression) -> Result<&Value, QueryError> {
    match expression {
        Expression::Value { value } => Ok(value),
        _ => Err(not_built("a computed value in this position")),
    }
}
fn parse_random_seed(operand: &Expression, at: usize) -> Result<Option<u64>, QueryError> {
    let Expression::Function { name, arguments } = operand else {
        return Ok(None);
    };
    if name != "random" {
        return Err(not_built(&format!("sort key {name}")));
    }
    arguments
        .first()
        .map(|v| {
            let text = literal_expression(v)?
                .text()
                .ok_or_else(|| not_built("this random seed"))?;
            text.parse().map_err(|error| QueryError::BadValue {
                field: "random".into(),
                value: text.to_string(),
                position: at,
                message: format!("random seed {text:?} is not an unsigned integer: {error}"),
            })
        })
        .transpose()
}
