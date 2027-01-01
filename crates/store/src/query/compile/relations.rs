//! Relational stage boundaries. Logical output names are independent of SQL slots.
use super::*;
use polylogue_query::bound::{RelationCondition, RelationLeaf, RelationTest, TransformBinding};
use polylogue_query::filter::{Filter, TimeTest};
use polylogue_query::predicate::{ScalarComparison, ScalarPredicate, expression_reads};
use polylogue_query::transform_spans::{TransformSpan, TransformSpanKind};
use query_language::catalog::NaturalMatch;

mod call_counts;
mod order;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct RowSource {
    pub prefix: String,
    pub unit: Unit,
    pub key: String,
}

/// A public result column and the actual SQL slot that supplies it.
#[derive(Clone)]
pub(super) struct RelationColumn {
    pub declaration: query_language::catalog::Field,
    pub kind: ColKind,
    pub reference: Option<ColumnReference>,
    pub slot: String,
    pub saved_time: bool,
    /// This value also has the unit's native predicate interpretation.
    pub native_value: bool,
    pub evidence: Option<NativeField>,
}

#[derive(Clone)]
pub(super) struct NativeField {
    pub source: RowSource,
    pub field: String,
}

impl NativeField {
    pub(super) fn same_field(&self, other: &Self) -> bool {
        self.source.prefix == other.source.prefix
            && self.source.unit == other.source.unit
            && self.field == other.field
    }
}

impl std::ops::Deref for RelationColumn {
    type Target = query_language::catalog::Field;

    fn deref(&self) -> &Self::Target {
        &self.declaration
    }
}

impl RelationColumn {
    pub(super) fn new(column: Column, slot: String) -> Self {
        use query_language::catalog::{Field, FieldKind};
        let Column {
            name,
            kind,
            reference,
        } = column;
        let (logical_kind, unit) = match reference {
            Some(reference) => (FieldKind::Reference, Some(reference.unit().into())),
            None => (polylogue_query::compile::column_kind(kind), None),
        };
        Self {
            declaration: Field {
                name,
                kind: logical_kind,
                unit,
                ..Field::default()
            },
            kind,
            reference,
            slot,
            saved_time: false,
            native_value: false,
            evidence: None,
        }
    }

    /// A column that names no entity.
    pub(super) fn plain(name: &str, kind: ColKind, slot: impl Into<String>) -> Self {
        let column = Column {
            name: name.into(),
            kind,
            reference: None,
        };
        Self::new(column, slot.into())
    }

    pub(super) fn native(column: Column, unit: Unit, field: &str) -> Self {
        let slot = column.name.clone();
        let mut result = Self::new(column, slot);
        result.native_value = true;
        let catalog = polylogue_query::catalog::catalog(&[]);
        if let Some(declaration) = catalog
            .unit(unit.name())
            .and_then(|unit| unit.fields.iter().find(|known| known.name == field))
        {
            result.use_declaration(declaration);
        }
        if fields::stored_time(unit, field, &Aliases::plain()).is_some()
            || Compiler::has_aggregate_evidence(unit, field)
        {
            result.evidence = Some(NativeField {
                source: RowSource::native(unit),
                field: field.to_owned(),
            });
        }
        result
    }

    pub(super) fn use_declaration(&mut self, declaration: &query_language::catalog::Field) {
        use query_language::catalog::FieldKind;
        let name = self.name.clone();
        let kind = self.declaration.kind.clone();
        let unit = self.declaration.unit.clone();
        let compatible = match self.kind {
            ColKind::Text => matches!(
                declaration.kind,
                FieldKind::Text
                    | FieldKind::Exact
                    | FieldKind::Substring
                    | FieldKind::Words
                    | FieldKind::Subtree
                    | FieldKind::Reference
            ),
            ColKind::Number => matches!(declaration.kind, FieldKind::Integer | FieldKind::Number),
            ColKind::Json => matches!(declaration.kind, FieldKind::Json | FieldKind::List(_)),
            _ => declaration.kind == kind,
        };
        self.declaration = declaration.clone();
        self.declaration.name = name;
        if self.reference.is_some() || !compatible {
            self.declaration.kind = kind;
            self.declaration.unit = unit;
        }
    }

    pub(super) fn public_column(self) -> Column {
        Column {
            name: self.declaration.name,
            kind: self.kind,
            reference: self.reference,
        }
    }
}

impl RowSource {
    pub(super) fn native(unit: Unit) -> Self {
        Self {
            prefix: String::new(),
            unit,
            key: "_pk".into(),
        }
    }
}

#[derive(Clone)]
pub(super) enum RowSql {
    Derived(String),
    Step(String),
    // Only a native executable root lowers its keys and hydration separately.
    Keyed(Box<Statements>),
}

/// What makes two rows the same, and what tells their copies apart.
///
/// ```text
/// Input or stage       Entity columns                 Occurrence       Comparable
/// native / group       unit key / group fields        none             yes
/// saved native / group recorded key / named fields    saved ordinal    yes
/// unnamed saved row    local result and ordinal       none             no
/// summary (also saved) empty (at most one row)        none             yes
/// join by key or time  both entities                  both sets        if both are
/// nearest match        outer entity                   outer copies     as outer
/// diff                 entity compared                change rank¹     yes
/// distinct             input entity                   none             as input
/// ```
///
/// ¹ Only when either input can repeat. A summary contributes no fields
/// to a pair. Its SQL row still has a physical key for cuts and sorting.
#[derive(Clone)]
pub(super) struct Identity {
    pub kind: RowKind,
    occurrences: Vec<String>,
    /// A local address can identify a row within one answer only.
    unnamed: Option<String>,
}

impl Identity {
    fn new(kind: RowKind) -> Self {
        Self {
            kind,
            occurrences: vec![],
            unnamed: None,
        }
    }

    pub(super) fn saved(&mut self, result: &str) {
        match self.kind {
            RowKind::UnitRows { .. } | RowKind::Group { .. } => self.occurrences.push("_pk".into()),
            RowKind::Distinct { .. } => self.unnamed = Some(result.to_owned()),
            RowKind::Summary => {}
        }
    }

    fn join(&mut self, other: &Self, mut project: impl FnMut(&str) -> String) {
        let mut columns = self.entity().to_vec();
        columns.extend(other.entity().iter().map(|name| project(name)));
        self.occurrences
            .extend(other.occurrences.iter().map(|name| project(name)));
        if self.unnamed.is_none() {
            self.unnamed.clone_from(&other.unnamed);
        }
        self.kind = if columns.is_empty() {
            RowKind::Summary
        } else {
            RowKind::Distinct { columns }
        };
    }

    fn entity(&self) -> &[String] {
        match &self.kind {
            RowKind::UnitRows { columns, .. }
            | RowKind::Group { columns }
            | RowKind::Distinct { columns } => columns,
            RowKind::Summary => &[],
        }
    }

    fn comparable(&self, at: usize) -> Result<&[String], QueryError> {
        if let Some(result) = &self.unnamed {
            return Err(QueryError::Invalid {
                message: format!(
                    "the rows of result:{result} have nothing that names them, so they cannot be compared one by one"
                ),
                position: at,
            });
        }
        Ok(self.entity())
    }

    pub(super) fn order(&self) -> Vec<OrderKey> {
        let keys = self.entity();
        if keys.is_empty() {
            return vec![OrderKey::ascending("_pk")];
        }
        keys.iter()
            .chain(&self.occurrences)
            .map(|key| OrderKey::ascending(key))
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct Relation {
    pub rows: RowSql,
    pub identity: Identity,
    pub unit: Unit,
    pub shape: Shape,
    pub session_rows: SessionRows,
    pub columns: Vec<RelationColumn>,
    pub sources: Vec<RowSource>,
    pub open_fields: bool,
    pub main_time: Option<String>,
    pub count: Option<String>,
    pub members: Option<String>,
    pub ranked: bool,
    pub order_uses_rank: bool,
    pub counts_near: bool,
    /// The rows without a similarity come after every ranked row: the
    /// order is the similarity alone.
    pub near_last: bool,
    pub measure: Option<Measure>,
    pub order: Vec<OrderKey>,
    /// The order when it is one no row's values can change; it applies
    /// while the relation keeps exactly that order.
    pub fixed_order: Option<Vec<OrderKey>>,
    pub window: Option<RowWindow>,
    /// The saved result whose rows these are.
    pub kept: Option<KeptRows>,
}

/// A saved result as one side of a `diff`.
#[derive(Clone)]
pub(super) struct KeptRows {
    pub result: String,
    pub basis: std::collections::BTreeMap<String, String>,
}

use query_language::diff::CHANGED_FIELDS;

/// What two saved results were computed under differently, in words.
fn basis_note(after: &Relation, before: &Relation) -> Option<String> {
    let (after, before) = match (&after.kept, &before.kept) {
        (Some(after), Some(before)) => (after, before),
        (None, None) => return None,
        _ => {
            return Some(
                "only one side is a saved result: save both to see whether prices, wordings or derivations differ".into(),
            );
        }
    };
    if let Some(unrecorded) = [after, before]
        .into_iter()
        .find(|kept| kept.basis.is_empty())
    {
        return Some(format!(
            "result:{} does not record what it was computed under",
            unrecorded.result
        ));
    }
    let names: std::collections::BTreeSet<&String> =
        after.basis.keys().chain(before.basis.keys()).collect();
    let differ: Vec<&str> = names
        .into_iter()
        .filter(|name| after.basis.get(*name) != before.basis.get(*name))
        .map(String::as_str)
        .collect();
    Some(if differ.is_empty() {
        "both results were computed under the same prices, wordings and derivations".into()
    } else {
        format!(
            "the results were computed under different: {}",
            differ.join(", ")
        )
    })
}

impl Relation {
    /// Shows the columns `fields` names of a saved result. One that only
    /// adds columns (`+NAME`) finds them all here already.
    pub(super) fn show_kept(&mut self, fields: &[String]) -> Result<(), QueryError> {
        let Some(kept) = &self.kept else {
            return Ok(());
        };
        if fields.first().is_none_or(|field| field.starts_with('+')) {
            return Ok(());
        }
        self.columns = fields
            .iter()
            .map(|name| {
                self.column(name)
                    .cloned()
                    .ok_or_else(|| QueryError::Invalid {
                        message: format!(
                            "result:{} has no column {name}; it has {}",
                            kept.result,
                            self.columns
                                .iter()
                                .map(|column| column.name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        position: 0,
                    })
            })
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    pub(super) fn new(rows: RowSql, unit: Unit, shape: Shape, row_kind: RowKind) -> Self {
        Self {
            rows,
            unit,
            shape,
            identity: Identity::new(row_kind),
            session_rows: SessionRows::Physical,
            columns: Vec::new(),
            sources: Vec::new(),
            open_fields: false,
            kept: None,
            main_time: None,
            count: None,
            members: None,
            ranked: false,
            order_uses_rank: false,
            counts_near: false,
            near_last: false,
            measure: None,
            order: Vec::new(),
            fixed_order: None,
            window: None,
        }
    }

    pub(super) fn output_schema(&self) -> query_language::catalog::OutputSchema {
        query_language::catalog::OutputSchema {
            unit: (self.shape == Shape::Rows).then(|| self.unit.name().to_owned()),
            fields: self
                .columns
                .iter()
                .map(|column| column.declaration.clone())
                .collect(),
            main_time: self
                .main_time
                .clone()
                .filter(|name| self.column(name).is_some()),
            match_units: None,
        }
    }

    pub(super) fn sql(&self) -> std::borrow::Cow<'_, str> {
        match &self.rows {
            RowSql::Derived(sql) => sql.as_str().into(),
            RowSql::Step(step) if self.order.is_empty() => format!("SELECT * FROM {step}").into(),
            RowSql::Step(step) => {
                format!("SELECT * FROM {step} ORDER BY {}", order_by(&self.order)).into()
            }
            RowSql::Keyed(_) => unreachable!("only a derived relation supplies another relation"),
        }
    }

    pub(super) fn membership(&self) -> String {
        self.members.clone().unwrap_or_else(|| {
            let near = if self.counts_near { "_near" } else { "1" };
            format!("SELECT _pk, {near} AS _near FROM ({})", self.sql())
        })
    }

    pub(super) fn column(&self, name: &str) -> Option<&RelationColumn> {
        self.columns.iter().find(|column| column.name == name)
    }

    fn reads_output(&self, name: &str) -> bool {
        self.column(name).is_some_and(|column| !column.native_value)
    }

    /// The unit whose own rows answer all of `condition` at once, when this
    /// relation still holds one unit's rows.
    fn unit_rows(&self, condition: &RelationCondition) -> Option<&RowSource> {
        if !self.open_fields
            || condition.has_order
            || condition.reads(&|name| self.reads_output(name))
        {
            return None;
        }
        let mut own = self
            .sources
            .iter()
            .filter(|source| source.prefix.is_empty());
        own.next().filter(|_| own.next().is_none())
    }

    /// The conditions of `parts`, joined as `kind` says, with those of a
    /// group of the same kind among them each on its own. A group that the
    /// unit's own rows answer stays one: its search words must occur
    /// together there.
    fn flatten<'b>(
        &self,
        kind: &RelationTest,
        parts: &'b [RelationCondition],
        output: &mut Vec<&'b RelationCondition>,
    ) {
        query_language::depth::deeper(|| {
            for part in parts {
                match (kind, &part.kind) {
                    (RelationTest::All(_), RelationTest::All(inner))
                    | (RelationTest::Any(_), RelationTest::Any(inner))
                        if self.unit_rows(part).is_none() =>
                    {
                        self.flatten(kind, inner, output);
                    }
                    _ => output.push(part),
                }
            }
        })
    }

    pub(super) fn column_slot<'a>(&'a self, name: &'a str) -> &'a str {
        self.column(name).map_or(name, |column| &column.slot)
    }

    fn evidence(&self, name: &str, supports: impl Fn(Unit, &str) -> bool) -> Option<NativeField> {
        if let Some(column) = self.column(name) {
            let field = column.evidence.as_ref()?;
            return supports(field.source.unit, &field.field).then(|| field.clone());
        }
        self.sources
            .iter()
            .rev()
            .filter(|source| self.open_fields || source.prefix.starts_with("match."))
            .find_map(|source| {
                let field = name.strip_prefix(&source.prefix)?;
                supports(source.unit, field).then(|| NativeField {
                    source: source.clone(),
                    field: field.to_owned(),
                })
            })
    }

    fn time_source(&self, name: &str) -> Option<(RowSource, String)> {
        let field = self.evidence(name, |unit, field| {
            fields::stored_time(unit, field, &Aliases::plain()).is_some()
        })?;
        Some((field.source, field.field))
    }

    fn measure_field<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        let [source] = self.sources.as_slice() else {
            return None;
        };
        if !source.prefix.is_empty() {
            return None;
        }
        if let Some(column) = self.column(name) {
            let field = column.evidence.as_ref()?;
            (&field.source == source && Compiler::has_aggregate_evidence(source.unit, &field.field))
                .then_some(field.field.as_str())
        } else if self.open_fields && Compiler::has_aggregate_evidence(source.unit, name) {
            Some(name)
        } else {
            None
        }
    }

    fn expression_column(
        &self,
        expression: &Expression,
        name: String,
        kind: ColKind,
        slot: String,
    ) -> RelationColumn {
        let public = Column {
            name,
            kind,
            reference: self.reference(expression),
        };
        let Expression::Field { name } = expression else {
            return RelationColumn::new(public, slot);
        };
        if let Some(input) = self.column(name) {
            let mut output = RelationColumn::new(public, slot);
            output.use_declaration(&input.declaration);
            output.evidence = input.evidence.clone();
            return output;
        }
        for source in self
            .sources
            .iter()
            .rev()
            .filter(|source| self.open_fields || source.prefix.starts_with("match."))
        {
            if let Some(field) = name.strip_prefix(&source.prefix) {
                let mut output = RelationColumn::native(public, source.unit, field);
                output.slot = slot;
                output.native_value = false;
                if let Some(evidence) = &mut output.evidence {
                    evidence.source = source.clone();
                }
                return output;
            }
        }
        RelationColumn::new(public, slot)
    }

    pub fn field(
        &self,
        compiler: &mut Compiler<'_>,
        name: &str,
        at: usize,
    ) -> Result<(String, ColKind), QueryError> {
        self.field_on(compiler, name, at, "r")
    }
    pub fn field_on(
        &self,
        compiler: &mut Compiler<'_>,
        name: &str,
        at: usize,
        alias: &str,
    ) -> Result<(String, ColKind), QueryError> {
        if let Some(column) = self.column(name) {
            let sql = format!("{alias}.{}", column_sql(&column.slot));
            return Ok((
                match column.kind {
                    ColKind::DurationSeconds => format!("({sql}) * 1000.0"),
                    ColKind::Time if column.saved_time => {
                        format!("pl_saved_time({sql})")
                    }
                    _ => sql,
                },
                column.kind,
            ));
        }
        {
            for source in self
                .sources
                .iter()
                .rev()
                .filter(|source| self.open_fields || source.prefix.starts_with("match."))
            {
                if let Some(field) = name.strip_prefix(&source.prefix) {
                    let context = RowContext {
                        unit: source.unit,
                        a: compiler.fresh(),
                    };
                    let (value, kind) = compiler.expr(field, &context, at)?;
                    let key = context.a.expand(units::spec(source.unit).key);
                    return Ok((
                        format!(
                            "(SELECT {value} FROM {} WHERE {key} = {alias}.{})",
                            compiler.base_from(source.unit, &context.a),
                            column_sql(&source.key)
                        ),
                        kind,
                    ));
                }
            }
        }
        Err(QueryError::Invalid {
            message: format!("unknown relation column {name:?}"),
            position: at,
        })
    }
    pub(super) fn display_column_on(
        &self,
        compiler: &mut Compiler<'_>,
        column: &RelationColumn,
        output_kind: ColKind,
        at: usize,
        alias: &str,
    ) -> Result<String, QueryError> {
        if column.kind == output_kind && !column.saved_time {
            return Ok(format!("{alias}.{}", column_sql(&column.slot)));
        }
        // The bound declarations already agree. Convert the captured stored
        // representation through the existing expression and display units.
        let (value, _) = self.field_on(compiler, &column.name, at, alias)?;
        Ok(Compiler::display_value(&value, output_kind))
    }

    pub fn reference(&self, value: &Expression) -> Option<ColumnReference> {
        match value {
            Expression::Field { name } => {
                if let Some(column) = self.column(name) {
                    return column.reference;
                }
                self.sources
                    .iter()
                    .rev()
                    .filter(|source| self.open_fields || source.prefix.starts_with("match."))
                    .find_map(|source| {
                        name.strip_prefix(&source.prefix).and_then(|name| {
                            Compiler::field_reference(name, &RowContext::plain(source.unit))
                        })
                    })
            }
            Expression::Function { name, arguments } if name == "case_eq" => {
                arguments.get(2).and_then(|arg| self.reference(arg))
            }
            _ => None,
        }
    }
}

/// A group key: its column, its slot and its expression over the rows
/// entering the grouping.
type GroupKey = (RelationColumn, String);

/// The stages at the head of a pipeline that only reorder or cut the rows
/// entering them: sorts, then `limit`, `first` and `offset` in any number.
/// A sort after a cut orders the cut rows, so it ends them. A `fields`
/// stage among them changes what a row shows, not which rows there are or
/// their order, so the cuts after it are read past it and it runs on the
/// rows they keep.
#[derive(Default)]
struct RowsRead<'q> {
    /// How many stages this covers, the `fields` stages among them included.
    stages: usize,
    /// The `fields` stages among them, as indexes into the pipeline.
    projections: Vec<usize>,
    /// The sort in effect: the last one before the first cut.
    sort: Option<&'q Transform>,
    offset: u64,
    count: Option<u64>,
}

impl<'q> RowsRead<'q> {
    fn of(stages: &'q [Transform], mut sorts: impl FnMut(&Transform) -> bool) -> Self {
        let mut read = Self::default();
        let mut cut = false;
        let mut projections = vec![];
        for (index, stage) in stages.iter().enumerate() {
            match &stage.kind {
                // A sort after a projection may name its columns.
                TransformKind::Sort { .. } if !cut && projections.is_empty() && sorts(stage) => {
                    read.sort = Some(stage);
                }
                TransformKind::Limit { count } | TransformKind::First { count } => {
                    cut = true;
                    read.count = Some(read.count.map_or(*count, |held| held.min(*count)));
                }
                TransformKind::Offset { count } => {
                    cut = true;
                    read.offset = read.offset.saturating_add(*count);
                    if let Some(held) = &mut read.count {
                        *held = held.saturating_sub(*count);
                    }
                }
                TransformKind::Fields { .. } => {
                    projections.push(index);
                    continue;
                }
                _ => break,
            }
            read.stages = index + 1;
        }
        // A projection after the last cut is a stage like any other.
        projections.retain(|index| *index < read.stages);
        read.projections = projections;
        read
    }

    /// The columns of the one `fields` stage of a pipeline that otherwise
    /// only sorts and cuts.
    fn only_projection<'s>(
        &self,
        stages: &'s [Transform],
    ) -> Option<&'s [query_language::ast::Column]> {
        let index = match (self.projections.as_slice(), stages.len() - self.stages) {
            ([index], 0) => *index,
            ([], 1) => self.stages,
            _ => return None,
        };
        match &stages[index].kind {
            TransformKind::Fields { columns } => Some(columns),
            _ => None,
        }
    }

    /// The cut, when a stage makes one.
    fn window(&self) -> Option<RowWindow> {
        let clamp = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
        (self.offset > 0 || self.count.is_some()).then(|| RowWindow {
            offset: clamp(self.offset),
            count: self.count.map(clamp),
        })
    }
}

pub(super) fn as_of_unavailable() -> QueryError {
    QueryError::Unavailable {
        reason: "Polylogue does not retain historical query membership at earlier read positions; use seen_by:TIME to select evidence received by then, read with current parsers and prices".into(),
    }
}

impl<'a> Compiler<'a> {
    /// Whether every key of `sort` is an expression over the unit's own
    /// fields, which the selection can order its keys by. A random order
    /// carries a seed and a key naming a later stage's column is not the
    /// selection's: both stay stages.
    fn sorts_by_unit_fields(&self, unit: Unit, sort: &Transform) -> bool {
        let TransformKind::Sort { keys } = &sort.kind else {
            return false;
        };
        let mut trial = self.nested(self.text);
        let scope = RowContext {
            unit,
            a: trial.fresh(),
        };
        keys.iter().all(|key| {
            !matches!(&key.expression, Expression::Function { name, .. } if name == "random")
                && trial
                    .sql_expression_with(
                        &key.expression,
                        sort.span.start,
                        &mut |compiler, name, at| compiler.expr(name, &scope, at),
                    )
                    .is_ok_and(|(_, kind)| {
                        scalar(kind, &key.expression.column(), sort.span.start).is_ok()
                    })
        })
    }

    /// The names a listing's `fields` would give for `columns`, when each is
    /// a field of the unit under its own name and nothing else chose fields.
    fn shown_fields(
        &self,
        selection: &Selection,
        columns: &[query_language::ast::Column],
    ) -> Option<Vec<String>> {
        if selection.field_selection != FieldSelection::Default {
            return None;
        }
        let mut trial = self.nested(self.text);
        let scope = RowContext {
            unit: selection.unit,
            a: trial.fresh(),
        };
        let mut names: Vec<String> = Vec::with_capacity(columns.len());
        for column in columns {
            let Expression::Field { name } = &column.expression else {
                return None;
            };
            let shown = trial.output_field(&scope, name).ok()?.column.name;
            if column.column() != shown || names.contains(name) {
                return None;
            }
            names.push(name.clone());
        }
        Some(names)
    }

    pub(super) fn lower_selection(
        &mut self,
        bound: &QueryBinding,
        purpose: RowPurpose,
    ) -> Result<Relation, QueryError> {
        let query = bound.query();
        let Some(selection) = &bound.selection else {
            return Err(not_built("this shared query source"));
        };
        let Some(first) = selection.relations_from else {
            let stages = &query.transforms[selection.stages_from..];
            return self.unit_relation(selection, stages, purpose);
        };
        // Stages that only reorder or cut the selection's rows are part of
        // how the selection is read: its keys in that order, in index order
        // where the order has one, and only the rows the cut keeps. They
        // are the answer itself when nothing follows them, and otherwise
        // the rows the stages after them read.
        let whole_rows = bound.source_condition.is_none()
            && selection.stages_from == first
            && !selection.written.iter().any(contains_order);
        let read = if whole_rows {
            RowsRead::of(&query.transforms[first..], |sort| {
                self.sorts_by_unit_fields(selection.unit, sort)
            })
        } else {
            RowsRead::default()
        };
        let read_stages: Vec<Transform> = read.sort.into_iter().cloned().collect();
        // One selection of the unit's own fields beside them is what the
        // listing's `fields` asks for, so its rows are read a page at a time.
        let shown = if purpose.answer && whole_rows {
            read.only_projection(&query.transforms[first..])
                .and_then(|columns| self.shown_fields(selection, columns))
        } else {
            None
        };
        if purpose.answer
            && (shown.is_some()
                || read.stages > 0
                    && read.projections.is_empty()
                    && first + read.stages == query.transforms.len())
        {
            let shown = shown.map(|fields| Selection {
                field_selection: FieldSelection::Fields(fields),
                ..selection.clone()
            });
            let selected = shown.as_ref().unwrap_or(selection);
            let mut relation = self.unit_relation(selected, &read_stages, purpose)?;
            if shown.is_some() {
                // The cells a stage made are kept with a result as they were.
                self.current_fields = None;
            }
            if let Some(window) = read.window() {
                relation.cut(window);
            }
            return Ok(relation);
        }
        let unit_stages = if read.stages > 0 {
            read_stages.as_slice()
        } else {
            &query.transforms[selection.stages_from.min(first)..first]
        };
        let source_end = first;
        let first = first + read.stages;
        // The stages still to run: the projections the read passed over,
        // then everything after it.
        let remaining: Vec<TransformSpan> = selection
            .stages
            .iter()
            .filter(|stage| {
                stage.transforms.start >= first
                    || (stage.transforms.start >= source_end
                        && read
                            .projections
                            .contains(&(stage.transforms.start - source_end)))
            })
            .cloned()
            .collect();
        // Sorting and projecting fields under their own names change
        // neither the calls counted nor the grouping keys.
        let kept = remaining
            .iter()
            .take_while(|stage| {
                read.window().is_none()
                    && keeps_rows_and_names(&query.transforms[stage.transforms.clone()])
            })
            .count();
        let count_stage = if purpose.answer
            && bound.source_condition.is_none()
            && selection.stages_from == source_end
            && read.window().is_none()
            && let Some(stage) = remaining.get(kept)
        {
            Some(&query.transforms[stage.transforms.clone()])
        } else {
            None
        };
        let call_count = count_stage.and_then(|stage| self.call_count(selection, stage));
        let message_group = count_stage
            .filter(|_| {
                kept == 0
                    && unit_stages.is_empty()
                    && purpose.within.is_none()
                    && !matches!(self.methods, Methods::Condition(_))
            })
            .and_then(|stage| message_group(selection, stage))
            .map(|fields| MessageGroup::new(self, selection, fields));
        let weighted = message_group
            .as_ref()
            .is_some_and(|group| group.summary.is_some());
        // The stages read the selection's rows whole.
        let purpose = RowPurpose {
            answer: false,
            message_group,
            ..purpose
        };
        let mut relation = self.unit_relation(selection, unit_stages, purpose)?;
        if let Some(window) = read.window() {
            relation.cut(window);
        }
        let mut stages = remaining.as_slice();
        if let Some(counting) = &call_count {
            self.call_count_rows(&mut relation, counting)?;
            stages = &stages[kept + 1..];
        }
        if weighted {
            let stage = count_stage.expect("an immediate message group");
            let aggregates = stage.get(1).and_then(counts).unwrap_or_default();
            self.relation_aggregate(
                &mut relation,
                group_keys(&stage[0]),
                aggregates,
                &[],
                stage[0].span.start,
                "sum(r._count)",
            )?;
            stages = &stages[1..];
        }
        self.lower_stages(bound, stages, relation, bound.source_condition.as_ref())
    }

    /// Each stage reads the relation produced at the previous boundary.
    pub(super) fn lower_stages(
        &mut self,
        bound: &QueryBinding,
        stages: &[TransformSpan],
        mut relation: Relation,
        source_order: Option<&RelationCondition>,
    ) -> Result<Relation, QueryError> {
        let query = bound.query();
        if let Some(condition) = source_order {
            self.relation_where(&mut relation, condition)?;
        }
        for stage in stages {
            let transforms = &query.transforms[stage.transforms.clone()];
            match (stage.kind, transforms) {
                (TransformSpanKind::Fusion, _) => {
                    let mut pending = combine::PendingFusion::default();
                    for (offset, transform) in transforms.iter().enumerate() {
                        let TransformKind::Combine { how, query: other } = &transform.kind else {
                            unreachable!("a fusion holds unions and fuses");
                        };
                        let TransformBinding::Query(other_bound) =
                            &bound.stages[stage.transforms.start + offset]
                        else {
                            unreachable!("a combination binds its query");
                        };
                        let operand = self.combined_rows(
                            other,
                            other_bound,
                            relation.unit,
                            transform.span.start,
                        )?;
                        match how {
                            Combination::Union => pending.unions.push(operand),
                            _ => pending.fuses.push(operand),
                        }
                    }
                    self.fuse_pending(pending, &mut relation)?;
                }
                (TransformSpanKind::PerGroup, [group, then]) => {
                    let TransformKind::Group { keys } = &group.kind else {
                        unreachable!("a per-group stage starts with its grouping");
                    };
                    match &then.kind {
                        TransformKind::First { count } => self.relation_group_first(
                            &mut relation,
                            keys,
                            *count,
                            group.span.start,
                        )?,
                        TransformKind::Aggregate { aggregates } => self.relation_aggregate(
                            &mut relation,
                            Some(keys),
                            aggregates,
                            shares(&bound.stages[stage.transforms.start + 1]),
                            then.span.start,
                            "count(*)",
                        )?,
                        _ => unreachable!("a per-group stage ends with first or agg"),
                    }
                    relation.count = None;
                    relation.members = None;
                }
                (
                    _,
                    [
                        Transform {
                            kind: TransformKind::Extension { name, arguments },
                            span,
                            ..
                        },
                    ],
                ) if name == polylogue_query::catalog::MEASURE => {
                    let TransformBinding::UnitRows(input) = &bound.stages[stage.transforms.start]
                    else {
                        unreachable!("a measure binds its unit rows");
                    };
                    let input = input.as_ref().map_err(Clone::clone)?;
                    if !matches!(relation.identity.kind, RowKind::UnitRows { .. })
                        || !relation
                            .sources
                            .iter()
                            .any(|source| source.prefix.is_empty())
                    {
                        return Err(not_built("this unit transform after a change of row grain"));
                    }
                    let selection = bound
                        .selection
                        .as_ref()
                        .filter(|selection| selection.unit == input.unit)
                        .unwrap_or(input.as_ref());
                    relation.measure =
                        Some(self.measure_transform_span(selection, arguments, *span, false)?);
                }
                (_, [transform]) => self.relation_transform_span(
                    &mut relation,
                    transform,
                    &bound.stages[stage.transforms.start],
                )?,
                _ => unreachable!("a stage of one transform"),
            }
        }
        if matches!(relation.rows, RowSql::Step(_)) || !self.ctes.is_empty() {
            let rows = relation.sql();
            if self.ctes.is_empty() {
                relation.rows = RowSql::Derived(rows.into_owned());
            } else {
                let prefix = format!("WITH RECURSIVE {}", self.ctes.join(", "));
                let scoped = |sql: &str| format!("{prefix} SELECT * FROM ({sql})");
                relation.rows = RowSql::Derived(scoped(&rows));
                relation.count = relation.count.as_deref().map(scoped);
                relation.members = relation.members.as_deref().map(scoped);
                self.ctes.clear();
            }
        }
        if !self.attach.is_empty() && relation.shape != Shape::Rows {
            return Err(QueryError::Invalid {
                message: "attached rows apply to rows, not to groups or summaries".into(),
                position: query
                    .attach
                    .first()
                    .map_or(0, |attachment| attachment.span.start),
            });
        }
        Ok(relation)
    }

    pub(super) fn input(&mut self, relation: &mut Relation) -> String {
        if let RowSql::Step(step) = &relation.rows {
            return step.clone();
        }
        let RowSql::Derived(sql) = &mut relation.rows else {
            unreachable!("an executable root does not supply another relation");
        };
        let sql = std::mem::take(sql);
        self.set_rows(relation, sql)
    }

    /// A step is inlined where it is read, like the subquery it replaces.
    pub(super) fn step(&mut self, sql: String) -> String {
        let step = format!("_step{}", self.next_number());
        self.ctes
            .push(format!("{step} AS NOT MATERIALIZED ({sql})"));
        step
    }

    pub(super) fn set_rows(&mut self, relation: &mut Relation, sql: String) -> String {
        let step = self.step(sql);
        relation.rows = RowSql::Step(step.clone());
        step
    }

    fn relation_filter(&mut self, relation: &mut Relation, predicate: &str) {
        let input = self.input(relation);
        let sql = format!(
            "SELECT * FROM {input} r WHERE ({predicate}) ORDER BY {}",
            relation_order(&relation.order)
        );
        self.set_rows(relation, sql);
        relation.count = None;
        relation.members = None;
    }

    fn relation_transform_span(
        &mut self,
        relation: &mut Relation,
        stage: &Transform,
        binding: &TransformBinding,
    ) -> Result<(), QueryError> {
        let at = stage.span.start;
        let other = || match binding {
            TransformBinding::Query(bound) => bound.as_ref().map_err(Clone::clone),
            _ => unreachable!("this transform binds its query"),
        };
        match &stage.kind {
            TransformKind::AsOf { .. } => return Err(as_of_unavailable()),
            TransformKind::Fields { columns } => {
                let input = self.input(relation);
                let mut select = relation.private_columns();
                let mut output = vec![];
                for column in columns {
                    let (sql, kind) = self.sql_expression_with(
                        &column.expression,
                        at,
                        &mut |compiler, name, at| relation.field(compiler, name, at),
                    )?;
                    let slot = self.slot();
                    select.push(format!(
                        "{} AS {}",
                        Self::display_value(&sql, kind),
                        column_sql(&slot)
                    ));
                    output.push(relation.expression_column(
                        &column.expression,
                        column.column(),
                        kind,
                        slot,
                    ));
                }
                let sql = format!(
                    "SELECT {} FROM {input} r ORDER BY {}",
                    select.join(", "),
                    relation_order(&relation.order)
                );
                self.set_rows(relation, sql);
                relation.columns = output;
                relation.open_fields = false;
                relation.main_time = relation
                    .main_time
                    .take()
                    .filter(|name| relation.column(name).is_some());
            }
            TransformKind::Where { .. } => {
                let TransformBinding::Where(condition) = binding else {
                    unreachable!("a where stage binds its condition");
                };
                self.relation_where(relation, condition)?;
            }
            TransformKind::Sort { keys } => {
                let input = self.input(relation);
                let mut select = vec!["r.*".into()];
                let mut order = vec![];
                for key in keys {
                    let (sql, kind) = if matches!(&key.expression, Expression::Function { name, .. } if name == "random")
                    {
                        let sql = match parse_random_seed(&key.expression, at)?
                            .or(self.opts.random_seed)
                        {
                            Some(seed) => format!(
                                "pl_random(json_array({}), '{seed}')",
                                relation
                                    .identity
                                    .order()
                                    .iter()
                                    .map(|key| format!("r.{}", column_sql(&key.column)))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                            None => "random()".into(),
                        };
                        (sql, ColKind::Number)
                    } else {
                        self.sql_expression_with(&key.expression, at, &mut |compiler, name, at| {
                            relation.field(compiler, name, at)
                        })?
                    };
                    scalar(kind, &key.expression.column(), at)?;
                    let null = self.slot();
                    let value = self.slot();
                    select.push(format!("({sql}) IS NULL AS {}", column_sql(&null)));
                    select.push(format!("{sql} AS {}", column_sql(&value)));
                    order.push(OrderKey::ascending(&null));
                    order.push(OrderKey {
                        column: value,
                        descending: key.descending,
                        ..Default::default()
                    });
                }
                // A sort by the unit's own time, carried through a projection,
                // goes on in the unit's order forwards or backwards, as the
                // selection's own sort does; any other sort is tied by row
                // identity, never by an earlier time order.
                let native_time = match keys.as_slice() {
                    [key]
                        if matches!(&key.expression, Expression::Field { name }
                        if relation.main_time.as_deref() == Some(name.as_str())) =>
                    {
                        relation
                            .sources
                            .iter()
                            .find(|source| {
                                source.prefix.is_empty()
                                    && !units::spec(source.unit).order_by_identity
                            })
                            .map(|source| (source.clone(), key.descending))
                    }
                    _ => None,
                };
                if let Some((source, descending)) = &native_time
                    && units::spec(source.unit).session_order
                {
                    let context = RowContext {
                        unit: source.unit,
                        a: self.fresh(),
                    };
                    let key = context.a.expand(units::spec(source.unit).key);
                    let slot = self.slot();
                    select.push(format!(
                        "(SELECT {}.session_order FROM {} WHERE {key} = r.{}) AS {}",
                        context.a.m,
                        self.base_from(source.unit, &context.a),
                        column_sql(&source.key),
                        column_sql(&slot)
                    ));
                    order.push(OrderKey {
                        column: slot,
                        descending: *descending,
                        ..Default::default()
                    });
                }
                let descending = native_time.is_some_and(|(_, descending)| descending);
                order.extend(
                    relation
                        .identity
                        .order()
                        .into_iter()
                        .map(|key| OrderKey { descending, ..key }),
                );
                let sql = format!(
                    "SELECT {} FROM {input} r ORDER BY {}",
                    select.join(", "),
                    relation_order(&order)
                );
                self.set_rows(relation, sql);
                relation.order = order;
            }
            TransformKind::Limit { count } | TransformKind::First { count } => {
                self.relation_window(
                    relation,
                    &format!("LIMIT {}", (*count).min(i64::MAX as u64)),
                );
            }
            TransformKind::Offset { count } => {
                self.relation_window(
                    relation,
                    &format!("LIMIT -1 OFFSET {}", (*count).min(i64::MAX as u64)),
                );
            }
            TransformKind::Distinct => self.relation_distinct(relation),
            // `| group by K` alone is one row per group with its count.
            TransformKind::Group { keys } => {
                self.relation_aggregate(relation, Some(keys), &[], &[], at, "count(*)")?
            }
            TransformKind::Aggregate { aggregates } => self.relation_aggregate(
                relation,
                None,
                aggregates,
                shares(binding),
                at,
                "count(*)",
            )?,
            TransformKind::Join { on, .. } => {
                let inner = self.other_query(other()?, at, None)?;
                self.rel_join_pair(relation, inner, on, at)?;
            }
            TransformKind::Diff { .. } => self.relation_diff(relation, other()?, at)?,
            TransformKind::Scope { unit, .. } => {
                let target = bind_unit(unit)?;
                self.relation_scope(relation, target, binding, at)?
            }
            _ => self.relation_unit_rows_group(relation, stage, binding)?,
        }
        if !matches!(
            stage.kind,
            TransformKind::Fields { .. } | TransformKind::Sort { .. }
        ) {
            relation.count = None;
            relation.members = None;
        }
        Ok(())
    }

    fn relation_where(
        &mut self,
        relation: &mut Relation,
        condition: &RelationCondition,
    ) -> Result<(), QueryError> {
        let mut step = self.input(relation);
        let mut exposed = None;
        let predicate = self.relation_condition(relation, &mut step, condition, &mut exposed)?;
        relation.rows = RowSql::Step(step);
        self.relation_filter(relation, &predicate);
        if let Some(columns) = exposed {
            columns.install(relation);
        }
        Ok(())
    }

    fn relation_condition(
        &mut self,
        input: &Relation,
        step: &mut String,
        condition: &RelationCondition,
        exposed: &mut Option<order::MatchColumns>,
    ) -> Result<String, QueryError> {
        query_language::depth::deeper(|| {
            let at = condition.span.start;
            if let Some(source) = input.unit_rows(condition) {
                let context = RowContext {
                    unit: source.unit,
                    a: self.fresh(),
                };
                let predicate = self.lower(
                    &condition.unit_filter()?,
                    &context,
                    LoweringContext::plain(false),
                )?;
                let key = context.a.expand(units::spec(context.unit).key);
                return Ok(format!(
                    "(SELECT ({predicate}) FROM {} WHERE {key} = r.{})",
                    self.base_from(context.unit, &context.a),
                    column_sql(&source.key)
                ));
            }
            Ok(match &condition.kind {
                RelationTest::Order {
                    relation: order,
                    within,
                    at: point,
                    scope,
                    pick,
                    query,
                    exposed: exposes,
                } => {
                    let inner =
                        self.other_query(query.as_ref().map_err(Clone::clone)?, at, None)?;
                    let (selected, predicate, columns) = self.rel_order_pair(
                        input,
                        step,
                        inner,
                        *order,
                        within.as_ref(),
                        *point,
                        scope.as_deref(),
                        pick,
                        at,
                    )?;
                    *step = selected;
                    if *exposes {
                        *exposed = Some(columns);
                    }
                    predicate
                }
                RelationTest::All(parts) | RelationTest::Any(parts) => {
                    let op = if matches!(condition.kind, RelationTest::All(_)) {
                        " AND "
                    } else {
                        " OR "
                    };
                    let mut flat = vec![];
                    input.flatten(&condition.kind, parts, &mut flat);
                    let values = flat
                        .into_iter()
                        .map(|part| self.relation_condition(input, step, part, exposed))
                        .collect::<Result<Vec<_>, _>>()?;
                    format!("({})", chain(&values, op))
                }
                RelationTest::Not(inner) => {
                    format!(
                        "NOT ({})",
                        self.relation_condition(input, step, inner, exposed)?
                    )
                }
                RelationTest::Leaf { leaf, .. } => self.relation_leaf(input, leaf, at)?,
            })
        })
    }

    /// A condition on one value of a derived relation's rows.
    fn relation_leaf(
        &mut self,
        input: &Relation,
        leaf: &RelationLeaf,
        at: usize,
    ) -> Result<String, QueryError> {
        Ok(match leaf {
            RelationLeaf::Scalar(predicate) => {
                if let Some(period) = self.projected_period_test(input, predicate, at)? {
                    period
                } else {
                    self.scalar_predicate(predicate, at, &mut |compiler, name, at| {
                        input.field(compiler, name, at)
                    })?
                }
            }
            RelationLeaf::Presence { field, known } => {
                let (sql, _) = input.field(self, field, at)?;
                format!("({sql}) IS {}NULL", if *known { "NOT " } else { "" })
            }
            RelationLeaf::Match {
                value: Value::Any, ..
            } => "1".into(),
            RelationLeaf::Match { list: true, .. } => {
                return Err(not_built("natural matching on list-valued derived columns"));
            }
            RelationLeaf::Match {
                field,
                value: Value::Scalar { text, .. },
                natural: NaturalMatch::Period,
                ..
            } if let Some((source, field)) = input.time_source(field) => {
                let span = Span { start: at, end: at };
                let test = TimeTest::Within(self.resolve_time_literal(text, span)?);
                let predicate = self.period_predicate(&test, span)?;
                self.relation_time(&source, &field, predicate)
            }
            RelationLeaf::Match {
                field,
                value,
                natural,
                ..
            } => self.natural_comparison(
                &Expression::field(field),
                &Expression::value(value.clone()),
                *natural,
                at,
                &mut |compiler, name, at| input.field(compiler, name, at),
            )?,
            RelationLeaf::Native { .. } => {
                return Err(not_built("this condition on a derived relation"));
            }
        })
    }

    /// A projection of a stored timestamp retains its source period.
    /// Comparisons on a computed timestamp only see its scalar value.
    fn projected_period_test(
        &mut self,
        input: &Relation,
        predicate: &ScalarPredicate,
        at: usize,
    ) -> Result<Option<String>, QueryError> {
        let span = Span { start: at, end: at };
        let (source, field, test) = match predicate {
            ScalarPredicate::Compare {
                left: Expression::Field { name },
                op: ScalarComparison::Value(op),
                right:
                    Expression::Value {
                        value: Value::Scalar { text, .. },
                    },
            } if let Some((source, field)) = input.time_source(name) => {
                let test = TimeTest::Compare(*op, self.resolve_time_literal(text, span)?);
                (source, field, test)
            }
            ScalarPredicate::Between {
                value: Expression::Field { name },
                from: Value::Scalar { text: from, .. },
                to: Value::Scalar { text: to, .. },
            } if let Some((source, field)) = input.time_source(name) => {
                let test = TimeTest::Between(
                    self.resolve_time_literal(from, span)?,
                    self.resolve_time_literal(to, span)?,
                );
                (source, field, test)
            }
            _ => return Ok(None),
        };
        let predicate = self.period_predicate(&test, span)?;
        Ok(Some(self.relation_time(&source, &field, predicate)))
    }

    fn relation_time(
        &mut self,
        source: &RowSource,
        field: &str,
        test: time::TimePredicate,
    ) -> String {
        let context = RowContext {
            unit: source.unit,
            a: self.fresh(),
        };
        let stored = fields::stored_time(source.unit, field, &context.a)
            .expect("a timestamp source names a stored time");
        let predicate = self.time_test(&stored, test, false);
        let key = context.a.expand(units::spec(context.unit).key);
        format!(
            "(SELECT ({predicate}) FROM {} WHERE {key} = r.{})",
            self.base_from(source.unit, &context.a),
            column_sql(&source.key)
        )
    }
}

impl Compiler<'_> {
    /// QueryBinding the selected keys before projecting rows. A LIMIT over answer
    /// expressions would decode every candidate body while finding a page.
    fn relation_window(&mut self, relation: &mut Relation, window: &str) {
        let input = self.input(relation);
        if relation.order.is_empty() {
            self.set_rows(relation, format!("SELECT * FROM {input} {window}"));
            return;
        }
        let identity = relation.identity.order();
        let mut keys = std::collections::BTreeSet::new();
        keys.extend(identity.iter().map(|key| key.column.clone()));
        keys.extend(relation.order.iter().map(|key| key.column.clone()));
        let selected = format!(
            "SELECT {} FROM {input} r ORDER BY {} {window}",
            keys.iter()
                .map(|key| column_sql(key))
                .collect::<Vec<_>>()
                .join(", "),
            relation_order(&relation.order)
        );
        let same = identity
            .iter()
            .map(|key| {
                let key = column_sql(&key.column);
                format!("r.{key} IS selected.{key}")
            })
            .collect::<Vec<_>>()
            .join(" AND ");
        let mut columns = relation
            .private_columns()
            .into_iter()
            .map(|column| {
                column
                    .strip_prefix("r.")
                    .expect("qualified private column")
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>();
        columns.extend(
            relation
                .columns
                .iter()
                .map(|column| column_sql(relation.column_slot(&column.name))),
        );
        let order_columns = relation
            .order
            .iter()
            .map(|key| column_sql(&key.column))
            .collect::<std::collections::BTreeSet<_>>();
        let select_list = columns
            .iter()
            .map(|column| {
                let source = if order_columns.contains(column) {
                    "selected"
                } else {
                    "r"
                };
                format!("{source}.{column} AS {column}")
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT {select_list} FROM ({selected}) selected JOIN {input} r ON {same} ORDER BY {}",
            relation
                .order
                .iter()
                .map(|key| {
                    format!(
                        "selected.{}{}",
                        column_sql(&key.column),
                        if key.descending { " DESC" } else { "" }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        );
        self.set_rows(relation, sql);
    }
}

impl Relation {
    fn private_columns(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        names.insert("_pk".to_owned());
        if self.counts_near {
            names.insert("_near".into());
        }
        if self.ranked {
            names.insert("_rank".into());
        }
        if self.sources.iter().any(|source| source.prefix.is_empty())
            && matches!(self.identity.kind, RowKind::UnitRows { .. })
        {
            names.insert("_near".into());
            names.insert("_recency".into());
        }
        names.extend(self.order.iter().map(|k| k.column.clone()));
        names.extend(self.sources.iter().map(|s| s.key.clone()));
        names.extend(self.columns.iter().filter_map(|column| {
            column
                .evidence
                .as_ref()
                .map(|field| field.source.key.clone())
        }));
        if let SessionRows::PerRow(column) = &self.session_rows {
            names.insert(column.clone());
        }
        names.extend(self.identity.entity().iter().cloned());
        names.extend(self.identity.occurrences.iter().cloned());
        names
            .into_iter()
            .map(|name| format!("r.{}", column_sql(&name)))
            .collect()
    }
}

fn relation_order(order: &[OrderKey]) -> String {
    if order.is_empty() {
        "1".into()
    } else {
        order_by(order)
    }
}

impl Compiler<'_> {
    /// A bare session model key expands each input row to its distinct
    /// recorded models. Keep a NULL key for sessions with no model.
    fn group_keys(
        &mut self,
        input: &Relation,
        keys: &[query_language::ast::Column],
        at: usize,
    ) -> Result<(Vec<GroupKey>, String), QueryError> {
        let model_source = input.sources.iter().find(|source| {
            input.unit == Unit::Sessions
                && input.open_fields
                && source.prefix.is_empty()
                && source.unit == Unit::Sessions
                && !input.columns.iter().any(|column| column.name == "model")
        });
        let mut model_join = String::new();
        let mut groups = Vec::new();
        for key in keys {
            let (expression, kind) = if let Some(source) = model_source
                && matches!(&key.expression, Expression::Field { name } if name == "model")
            {
                if model_join.is_empty() {
                    let pk = column_sql(&source.key);
                    model_join = format!(
                        " LEFT JOIN json_each((SELECT json_group_array(DISTINCT m.model) \
                         FROM message m WHERE m.session_pk = r.{pk} AND m.model IS NOT NULL)) group_models"
                    );
                }
                ("group_models.value".to_owned(), ColKind::Text)
            } else {
                self.sql_expression_with(&key.expression, at, &mut |compiler, name, at| {
                    input.field(compiler, name, at)
                })?
            };
            scalar(kind, &key.column(), at)?;
            let mut column =
                input.expression_column(&key.expression, key.column(), kind, self.slot());
            column.evidence = None;
            groups.push((column, Self::display_value(&expression, kind)));
        }
        Ok((groups, model_join))
    }

    /// `| group by K | first N`: the first `count` rows of each group, in
    /// the order the rows entered the grouping.
    fn relation_group_first(
        &mut self,
        relation: &mut Relation,
        keys: &[query_language::ast::Column],
        count: u64,
        at: usize,
    ) -> Result<(), QueryError> {
        let input = self.input(relation);
        let (keys, join) = self.group_keys(relation, keys, at)?;
        let partitions = keys
            .into_iter()
            .map(|(_, expression)| expression)
            .collect::<Vec<_>>()
            .join(", ");
        let ordinal = self.slot();
        let order = relation_order(&relation.order);
        let ranked = format!(
            "SELECT r.*, row_number() OVER (PARTITION BY {partitions} ORDER BY {order}) AS {ordinal} FROM {input} r{join}"
        );
        let mut selected = format!("SELECT * FROM ({ranked}) WHERE {ordinal} <= {count}");
        if !join.is_empty() {
            // A selected input row can be first in several model groups.
            let identity = relation_order(&relation.identity.order());
            let member = self.slot();
            selected = format!(
                "SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY {identity}) AS {member} \
                 FROM ({selected})) WHERE {member} = 1"
            );
        }
        self.set_rows(relation, format!("{selected} ORDER BY {order}"));
        Ok(())
    }

    /// `| agg …` over the rows entering it, or with `group` (`| group by K
    /// | agg …`, or `| group by K` alone with no aggregates) one row per
    /// group of them, with its count unless an aggregate counts.
    fn relation_aggregate(
        &mut self,
        relation: &mut Relation,
        group: Option<&[query_language::ast::Column]>,
        aggregates: &[Aggregate],
        shares: &[Option<RelationCondition>],
        at: usize,
        rows_count: &str,
    ) -> Result<(), QueryError> {
        let mut step = self.input(relation);
        let input = &*relation;
        // Each condition reads the rows entering the aggregate, aliased `r`
        // there as in a `| where`.
        let mut tests = Vec::with_capacity(aggregates.len());
        for index in 0..aggregates.len() {
            tests.push(match shares.get(index) {
                Some(Some(condition)) => {
                    Some(self.relation_condition(input, &mut step, condition, &mut None)?)
                }
                _ => None,
            });
        }
        // Aggregates with field arguments may need values from the original
        // unit. A row count only needs the relation entering the grouping.
        let unit_rows = if aggregates
            .iter()
            .any(|aggregate| !aggregate.arguments.is_empty())
            && (input.open_fields
                || aggregates.iter().any(|aggregate| {
                    matches!(aggregate.arguments.first(),
                        Some(Expression::Field { name }) if input.measure_field(name).is_some())
                }))
            && input.sources.len() == 1
            && input.sources[0].prefix.is_empty()
        {
            Some(RowContext {
                unit: input.sources[0].unit,
                a: self.fresh(),
            })
        } else {
            None
        };
        let mut input_from = if let Some(context) = &unit_rows {
            let key = context.a.expand(units::spec(context.unit).key);
            format!(
                "{} JOIN {step} r ON {key}=r.{}",
                self.base_from(context.unit, &context.a),
                column_sql(&input.sources[0].key)
            )
        } else {
            format!("{step} r")
        };
        // The same exact total as a page needs neither the displayed
        // columns nor their order. A filter, window or other change to the
        // population invalidates it, leaving the stage to count its rows.
        let rows_count = if group.is_none()
            && let Some(count) = &input.count
            && aggregates
                .iter()
                .all(|a| matches!(a.function, AggregateFunction::Count) && a.arguments.is_empty())
        {
            input_from = format!("(WITH totals(n, missing) AS ({count}) SELECT n FROM totals) r");
            "r.n"
        } else {
            rows_count
        };
        let price = unit_rows
            .as_ref()
            .is_some_and(|rows| rows.unit == Unit::Sessions)
            && aggregates.iter().any(|a| {
                matches!(a.function, AggregateFunction::Sum | AggregateFunction::Avg)
                    && matches!(a.arguments.first(), Some(Expression::Field { name })
                        if matches!(input.measure_field(name), Some("cost" | "tree_cost")))
            });
        let mut rows = stages::AggregateInputs {
            count: rows_count,
            projected: price.then(Vec::new),
        };
        let mut columns: Vec<RelationColumn> = vec![];
        let mut select = vec![];
        let mut keys = vec![];
        let mut expressions = vec![];
        let duplicate = |name: &str| QueryError::Invalid {
            message: format!("duplicate aggregate output column {name:?}"),
            position: at,
        };
        if let Some(group) = group {
            let (group_keys, join) = self.group_keys(input, group, at)?;
            input_from.push_str(&join);
            for (column, expression) in group_keys {
                let expression = rows.value(expression);
                select.push(format!("{expression} AS {}", column_sql(&column.slot)));
                if columns.iter().any(|prior| prior.name == column.name) {
                    return Err(duplicate(&column.name));
                }
                keys.push(column.slot.clone());
                columns.push(column);
                expressions.push(expression);
            }
        }
        let mut values = vec![];
        if group.is_some()
            && !aggregates
                .iter()
                .any(|a| matches!(a.function, AggregateFunction::Count))
        {
            values.push((
                "count".into(),
                rows_count.into(),
                ColKind::Number,
                None,
                false,
            ));
        }
        for (aggregate, test) in aggregates.iter().zip(&tests) {
            if let Some(test) = test {
                values.extend(
                    share_columns(&aggregate.column(), &rows.value(test.clone()))
                        .into_iter()
                        .enumerate()
                        .map(|(index, (name, sql))| (name, sql, ColKind::Number, None, index == 3)),
                );
                continue;
            }
            let lineage = if matches!(
                aggregate.function,
                AggregateFunction::Min | AggregateFunction::Max
            ) {
                aggregate
                    .arguments
                    .first()
                    .and_then(|arg| input.reference(arg))
            } else {
                None
            };
            let evidence =
                unit_rows
                    .as_ref()
                    .zip(
                        aggregate
                            .arguments
                            .first()
                            .and_then(|argument| match argument {
                                Expression::Field { name } => input.measure_field(name),
                                _ => None,
                            }),
                    );
            let native = unit_rows.as_ref().filter(|_| {
                input.open_fields
                    && !aggregate.arguments.iter().any(|argument| {
                        expression_reads(argument, &mut |name| input.reads_output(name))
                    })
            });
            // One response counts once, however many copies of its session
            // hold it. The messages of each copy are rows all the same.
            let once = unit_rows
                .as_ref()
                .filter(|rows| {
                    aggregate.arguments.iter().any(|argument| {
                        expression_reads(argument, &mut |name| {
                            input
                                .measure_field(name)
                                .is_some_and(|field| rows.unit.measures_response(field))
                        })
                    })
                })
                .map(|rows| {
                    let copied = crate::session_sql::counted_in_another_copy(&rows.a.m);
                    format!("NOT {copied}")
                });
            let values_for_aggregate = self.agg_with(
                aggregate,
                at,
                &mut |compiler, name, at| {
                    if let Some(context) = native {
                        compiler.expr(name, context, at)
                    } else {
                        input.field(compiler, name, at)
                    }
                },
                evidence,
                &mut rows,
                once.as_deref(),
            )?;
            for (index, (name, expression, kind)) in values_for_aggregate.into_iter().enumerate() {
                let evidence = index != 0;
                values.push((
                    name,
                    expression,
                    kind,
                    if evidence { None } else { lineage },
                    evidence,
                ));
            }
        }
        if let Some(inputs) = rows.projected {
            let name = self.slot();
            let projection = inputs
                .iter()
                .enumerate()
                .map(|(i, sql)| format!("{sql} AS v{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.ctes.push(format!(
                "{name} AS MATERIALIZED (SELECT {projection} FROM {input_from})"
            ));
            input_from = name;
        }
        let mut seen_evidence = std::collections::BTreeMap::new();
        for (name, expression, kind, reference, evidence) in values {
            if columns.iter().any(|column| column.name == name) {
                if evidence && seen_evidence.get(&name) == Some(&(expression, kind)) {
                    continue;
                }
                return Err(duplicate(&name));
            }
            let slot = self.slot();
            select.push(format!("{expression} AS {}", column_sql(&slot)));
            if evidence {
                seen_evidence.insert(name.clone(), (expression, kind));
            }
            let integer = name == "count" || evidence;
            let mut column = RelationColumn::new(
                Column {
                    name,
                    kind,
                    reference,
                },
                slot,
            );
            if integer && kind == ColKind::Number {
                column.declaration.kind = query_language::catalog::FieldKind::Integer;
            }
            columns.push(column);
        }
        let group_by = if expressions.is_empty() {
            String::new()
        } else {
            format!(" GROUP BY {}", expressions.join(", "))
        };
        select.push(if expressions.is_empty() {
            "1 AS _pk".into()
        } else {
            format!("json_array({}) AS _pk", expressions.join(", "))
        });
        let mut order = vec![];
        if !keys.is_empty() {
            if let Some(count) = columns.iter().find(|column| column.name == "count") {
                order.push(OrderKey {
                    column: count.slot.clone(),
                    descending: true,
                    ..Default::default()
                });
            }
            order.extend(keys.iter().map(|key| OrderKey::ascending(key)));
        }
        let sql = format!(
            "SELECT {} FROM {input_from}{group_by} ORDER BY {}",
            select.join(", "),
            relation_order(&order)
        );
        self.set_rows(relation, sql);
        relation.columns = columns;
        relation.main_time = None;
        relation.order = order;
        // These are groups of the saved result's rows, not its rows.
        relation.kept = None;
        relation.shape = if group.is_some() {
            Shape::Groups
        } else {
            Shape::Summary
        };
        relation.identity = Identity::new(if group.is_some() {
            RowKind::Group { columns: keys }
        } else {
            RowKind::Summary
        });
        relation.session_rows = SessionRows::Physical;
        relation.counts_near = false;
        relation.ranked = false;
        relation.sources.clear();
        relation.open_fields = false;
        Ok(())
    }

    fn relation_distinct(&mut self, relation: &mut Relation) {
        let input = self.input(relation);
        let values = relation
            .identity
            .entity()
            .iter()
            .map(|name| column_sql(name))
            .collect::<Vec<_>>();
        relation.identity.occurrences.clear();
        let ordinal = self.slot();
        let order = relation_order(&relation.order);
        let sql = format!(
            "SELECT * FROM (SELECT r.*, row_number() OVER (PARTITION BY {} ORDER BY {order}) AS {} FROM {input} r) WHERE {} = 1 ORDER BY {order}",
            if values.is_empty() {
                "_pk".into()
            } else {
                values.join(", ")
            },
            column_sql(&ordinal),
            column_sql(&ordinal),
        );
        self.set_rows(relation, sql);
    }
}

impl Compiler<'_> {
    fn relation_unit_rows_group(
        &mut self,
        relation: &mut Relation,
        stage: &Transform,
        binding: &TransformBinding,
    ) -> Result<(), QueryError> {
        if !matches!(relation.identity.kind, RowKind::UnitRows { .. })
            || !relation
                .sources
                .iter()
                .any(|source| source.prefix.is_empty())
        {
            return Err(not_built("this unit transform after a change of row grain"));
        }
        if let (
            TransformKind::Combine {
                how: Combination::Intersect | Combination::Except,
                ..
            },
            TransformBinding::Query(other),
        ) = (&stage.kind, binding)
        {
            let sides = self.snippet_terms.len();
            let other = self.other_query(
                other.as_ref().map_err(Clone::clone)?,
                stage.span.start,
                None,
            )?;
            let yes = matches!(
                stage.kind,
                TransformKind::Combine {
                    how: Combination::Intersect,
                    ..
                }
            );
            if !yes {
                // No row left holds what the other query looked for.
                self.snippet_terms.truncate(sides);
            }
            let predicate = format!(
                "r._pk {} IN (SELECT _pk FROM ({}))",
                if yes { "" } else { "NOT" },
                other.sql()
            );
            self.relation_filter(relation, &predicate);
            return Ok(());
        }
        let TransformBinding::UnitRows(selection) = binding else {
            unreachable!("a unit transform binds its unit rows");
        };
        let mut input = self.input(relation);
        let matched = matches!(stage.kind, TransformKind::Matches);
        if matched {
            let name = self.slot();
            self.ctes
                .push(format!("{name} AS MATERIALIZED (SELECT * FROM {input})"));
            input = name;
        }
        let mut compiler = self.operand();
        compiler.counts = self.counts && matched;
        compiler.explains = self.explains && matched;
        compiler.similar_text = self.similar_text.clone();
        let selection = selection.as_ref().map_err(Clone::clone)?;
        let mut result = compiler.unit_relation(
            selection,
            &std::slice::from_ref(stage)[selection.stages_from..],
            RowPurpose {
                within: Some(format!("SELECT * FROM {input}")),
                ..RowPurpose::whole()
            },
        )?;
        self.similar_text = compiler.similar_text.take();
        if matched {
            sequences::project_match_parent(self, &mut result, relation, &input);
        }
        self.why = std::mem::take(&mut compiler.why);
        self.attach = std::mem::take(&mut compiler.attach);
        *relation = result;
        self.absorb_operand(compiler);
        Ok(())
    }

    fn relation_diff(
        &mut self,
        relation: &mut Relation,
        query: &QueryBinding,
        at: usize,
    ) -> Result<(), QueryError> {
        let mut before = self.other_query(query, at, None)?;
        let after_input = self.input(relation);
        let before_input = self.input(&mut before);
        let after_keys = relation.identity.comparable(at)?;
        let before_keys = before.identity.comparable(at)?;
        if after_keys.len() != before_keys.len() {
            return Err(QueryError::Invalid {
                message: "diff requires the same row identity on both sides".into(),
                position: at,
            });
        }
        self.notes.extend(basis_note(relation, &before));
        let mut matching: Vec<String> = after_keys
            .iter()
            .zip(before_keys)
            .map(|(left, right)| format!("a.{} IS b.{}", column_sql(left), column_sql(right)))
            .collect();
        let ordinal = self.slot();
        let previous = self.slot();
        let change = self.slot();
        let changed_fields = self.slot();
        // Compare the nth appearance of a key to its nth appearance in
        // the other answer. Only the absolute ranks determine movement.
        let repeated =
            !relation.identity.occurrences.is_empty() || !before.identity.occurrences.is_empty();
        let occurrence = self.slot();
        if repeated {
            matching.push(format!("a.{occurrence} = b.{occurrence}"));
        }
        let join = and_all(&matching);
        let ranked = |side: &Relation, input: &str, keys: &[String], rank: &str| {
            let order = relation_order(&side.order);
            let within = if repeated {
                let key = keys
                    .iter()
                    .map(|name| column_sql(name))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(", row_number() OVER (PARTITION BY {key} ORDER BY {order}) AS {occurrence}")
            } else {
                String::new()
            };
            format!(
                "SELECT r.*, row_number() OVER (ORDER BY {order}) AS {rank}{within} FROM {input} r"
            )
        };
        let after_rows = ranked(relation, &after_input, after_keys, &ordinal);
        let before_rows = ranked(&before, &before_input, before_keys, &previous);
        // The public relation carries rows that entered, left, or changed in
        // a value or in rank.
        relation
            .columns
            .retain(|column| !query_language::diff::FIELDS.contains(&column.name.as_str()));
        let mut values = vec![];
        // By name, the order `changed_fields` lists them in.
        let mut differing = std::collections::BTreeMap::new();
        let mut evidence_slots = Vec::new();
        for column in &relation.columns {
            let left = column_sql(&column.slot);
            let right = before.column(&column.name);
            let left_value = relation.display_column_on(self, column, column.kind, at, "a")?;
            let value = match right {
                Some(right) => {
                    let right_value =
                        before.display_column_on(self, right, column.kind, at, "b")?;
                    let differs = format!(
                        "CASE WHEN ({left_value}) IS NOT ({right_value}) THEN ', {}' ELSE '' END",
                        column.name.replace('\'', "''")
                    );
                    differing.insert(column.name.clone(), differs);
                    format!(
                        "CASE WHEN a.{ordinal} IS NULL THEN {right_value} ELSE {left_value} END"
                    )
                }
                None => left_value,
            };
            values.push(format!("{value} AS {left}"));
            let evidence = column
                .evidence
                .as_ref()
                .zip(right.and_then(|field| field.evidence.as_ref()))
                .filter(|(left, right)| left.same_field(right))
                .map(|(left, right)| {
                    let mut evidence = left.clone();
                    let slot = self.slot();
                    values.push(format!(
                        "CASE WHEN a.{ordinal} IS NULL THEN b.{} ELSE a.{} END AS {}",
                        column_sql(&right.source.key),
                        column_sql(&left.source.key),
                        column_sql(&slot)
                    ));
                    evidence.source.key = slot;
                    evidence
                });
            evidence_slots.push(evidence);
        }
        values.push(format!(
            "CASE WHEN a.{ordinal} IS NULL THEN b._pk ELSE a._pk END AS _pk"
        ));
        for (left, right) in after_keys.iter().zip(before_keys) {
            let left = column_sql(left);
            let right = column_sql(right);
            values.push(format!(
                "CASE WHEN a.{ordinal} IS NULL THEN b.{right} ELSE a.{left} END AS {left}"
            ));
        }
        let mut differing: Vec<String> = differing.into_values().collect();
        if differing.is_empty() {
            differing.push("''".into());
        }
        values.push(format!(
            "CASE WHEN a.{ordinal} IS NOT NULL AND b.{previous} IS NOT NULL THEN nullif(substr({}, 3), '') END AS {changed_fields}",
            differing.join(" || ")
        ));
        values.push(format!("a.{ordinal} AS {ordinal}"));
        values.push(format!("b.{previous} AS {previous}"));
        let changes = format!(
            "WITH after_rows AS ({after_rows}), before_rows AS ({before_rows}), \
             compared AS (SELECT {} FROM after_rows a FULL OUTER JOIN before_rows b ON {join}) \
             SELECT c.*, CASE WHEN {ordinal} IS NULL THEN 'left' WHEN {previous} IS NULL THEN 'joined' \
             WHEN {changed_fields} IS NOT NULL THEN 'changed' ELSE 'moved' END AS {change} FROM compared c \
             WHERE {ordinal} IS NULL OR {previous} IS NULL OR {changed_fields} IS NOT NULL OR {ordinal} != {previous} \
             ORDER BY coalesce({ordinal}, {previous})",
            values.join(", ")
        );
        let changes = self.set_rows(relation, changes);
        for (column, evidence) in relation.columns.iter_mut().zip(evidence_slots) {
            column.evidence = evidence;
            column.saved_time = false;
        }
        for (name, slot, kind) in [
            ("change", change, ColKind::Text),
            (CHANGED_FIELDS, changed_fields, ColKind::Text),
            ("new_rank", ordinal.clone(), ColKind::Number),
            ("old_rank", previous, ColKind::Number),
        ] {
            relation
                .columns
                .push(RelationColumn::plain(name, kind, slot));
        }
        let final_order = self.slot();
        let sql = format!(
            "SELECT d.*, row_number() OVER (ORDER BY {ordinal} IS NULL, coalesce({ordinal}, {})) AS {final_order} FROM {changes} d",
            relation.column_slot("old_rank"),
        );
        self.set_rows(relation, sql);
        relation.order = vec![OrderKey::ascending(&final_order)];
        // The two sides can contribute the same saved ordinal to different
        // changes, so page the comparison by its own occurrence.
        relation.identity.occurrences = repeated.then_some(final_order).into_iter().collect();
        relation.session_rows = SessionRows::Physical;
        relation.ranked = false;
        relation.counts_near = false;
        relation.sources.clear();
        relation.open_fields = false;
        Ok(())
    }
}

impl Compiler<'_> {
    fn relation_scope(
        &mut self,
        relation: &mut Relation,
        target: Unit,
        binding: &TransformBinding,
        at: usize,
    ) -> Result<(), QueryError> {
        let Some(source) = relation
            .sources
            .iter()
            .find(|s| s.prefix.is_empty())
            .cloned()
        else {
            return Err(QueryError::Invalid {
                message: "a related unit requires source row identity".into(),
                position: at,
            });
        };
        let source_context = RowContext {
            unit: source.unit,
            a: self.fresh(),
        };
        let target_context = RowContext {
            unit: target,
            a: self.fresh(),
        };
        let source_key = source_context.a.expand(units::spec(source.unit).key);
        let target_key = target_context.a.expand(units::spec(target).key);
        let link = if source.unit == target {
            format!("{source_key}={target_key}")
        } else if target == Unit::Sessions && fields::has_session(source.unit) {
            format!(
                "{}={target_key}",
                child_session_column(source.unit, &source_context.a)
            )
        } else if source.unit == Unit::Sessions && fields::has_session(target) {
            format!(
                "{}={source_key}",
                child_session_column(target, &target_context.a)
            )
        } else if let Some((_, parent)) = units::spec(target)
            .parents
            .iter()
            .find(|(parent, _)| *parent == source.unit)
        {
            format!("{}={source_key}", target_context.a.expand(parent))
        } else if let Some((_, parent)) = units::spec(source.unit)
            .parents
            .iter()
            .find(|(parent, _)| *parent == target)
        {
            format!("{}={target_key}", source_context.a.expand(parent))
        } else if fields::has_session(source.unit) && fields::has_session(target) {
            format!(
                "{}={}",
                child_session_column(source.unit, &source_context.a),
                child_session_column(target, &target_context.a)
            )
        } else {
            return Err(QueryError::Invalid {
                message: format!(
                    "{} has no direct relation to {}; there is no implicit session association",
                    source.unit.name(),
                    target.name()
                ),
                position: at,
            });
        };
        let input = self.input(relation);
        let keys = format!(
            "SELECT DISTINCT {target_key} AS _pk FROM {}, {} WHERE {link} AND {source_key} IN (SELECT {} FROM {input})",
            self.base_from(source.unit, &source_context.a),
            self.base_from(target, &target_context.a),
            column_sql(&source.key),
        );
        let TransformBinding::Query(related) = binding else {
            unreachable!("a scope stage binds the related unit's query");
        };
        let related = related.as_ref().map_err(Clone::clone)?;
        let mut compiler = self.operand();
        compiler.counts = self.counts;
        compiler.explains = self.explains;
        compiler.similar_text = self.similar_text.clone();
        *relation = compiler.lower_relation(
            related,
            RowPurpose {
                answer: false,
                within: Some(keys),
                similar: false,
                message_group: None,
            },
        )?;
        self.similar_text = compiler.similar_text.take();
        self.why = std::mem::take(&mut compiler.why);
        self.attach = std::mem::take(&mut compiler.attach);
        self.absorb_operand(compiler);
        Ok(())
    }
}

fn group_keys(transform: &Transform) -> Option<&[query_language::ast::Column]> {
    match &transform.kind {
        TransformKind::Group { keys } => Some(keys),
        _ => None,
    }
}

/// The aggregates of `transform` when each counts rows.
fn counts(transform: &Transform) -> Option<&[Aggregate]> {
    match &transform.kind {
        TransformKind::Aggregate { aggregates }
            if aggregates.iter().all(|aggregate| {
                matches!(aggregate.function, AggregateFunction::Count)
                    && aggregate.arguments.is_empty()
            }) =>
        {
            Some(aggregates)
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(super) struct MessageGroup {
    pub fields: Vec<String>,
    pub summary: Option<String>,
}

impl MessageGroup {
    fn new(compiler: &Compiler<'_>, selection: &Selection, fields: Vec<String>) -> Self {
        use polylogue_query::{defaults::DefaultId::*, fields::FieldId::*, filter::Test};
        let summary = (|| {
            if !matches!(
                selection.defaults.plain.as_slice(),
                [NotDuplicate, OnActivePath, Visible] | [NotDuplicate, OnActivePath]
            ) || !fields
                .iter()
                .all(|field| matches!(field.as_str(), "role" | "model"))
            {
                return None;
            }
            let mut outside = Vec::new();
            let mut inside = Vec::new();
            for term in selection.conjuncts() {
                let Filter::Field(f) = term else { return None };
                match (&f.field, &f.test) {
                    (MessagesRole | MessagesModel, _) => continue,
                    (MessagesSince, Test::Time(TimeTest::Within(at))) => {
                        let edge = time::ceil_ms(compiler.resolved(at).start());
                        outside.push(format!("hi < {edge}"));
                        inside.push(format!("lo >= {edge}"));
                    }
                    (MessagesUntil, Test::Time(TimeTest::Within(at))) => {
                        let edge = time::ceil_ms(compiler.resolved(at).until_bound());
                        outside.push(format!("lo >= {edge}"));
                        inside.push(format!("hi < {edge}"));
                    }
                    _ => return None,
                }
            }
            let span = if inside.is_empty() {
                "SELECT pk, NULL AS lo FROM session"
            } else {
                "SELECT s.pk,json_extract(b.value,'$[0]') AS lo,json_extract(b.value,'$[1]') AS hi
                 FROM session s LEFT JOIN session_field_count b ON b.session_pk=s.pk AND b.field IN ('own_span','own_window')"
            };
            let shown = if selection.defaults.plain.contains(&Visible) {
                format!(" WHERE {}", fields::visible_session_key("s.pk"))
            } else {
                String::new()
            };
            let current = crate::session_sql::current("s", "values");
            // Only current bounds may exclude a session. A pending
            // append can put the first in-window message in an old session.
            // A current fold without a range has no dated messages.
            let source = if inside.is_empty() {
                format!("CASE WHEN {current} THEN 'groups' ELSE 'rows' END")
            } else {
                format!(
                    "CASE WHEN NOT {current} THEN 'rows'
                          WHEN lo IS NULL OR ({}) THEN 'skip'
                          WHEN {} THEN 'groups' ELSE 'rows' END",
                    chain(&outside, " OR "),
                    and_all(&inside)
                )
            };
            Some(format!(
                "SELECT pk,lo,{source} AS source FROM ({span}) s{shown}"
            ))
        })();
        Self { fields, summary }
    }
}

/// An immediate count by message fields needs neither transcript order
/// nor a session row per message. Leave session conditions, ranking,
/// windows and calculations on the ordinary path.
fn message_group(selection: &Selection, transforms: &[Transform]) -> Option<Vec<String>> {
    use polylogue_query::fields::FieldId;
    if selection.unit != Unit::Messages
        || !matches!(selection.field_selection, FieldSelection::Default)
        || selection.measured
        || selection.semantic.is_some()
        || !selection.attach.is_empty()
    {
        return None;
    }
    let keys = match transforms {
        [group] => group_keys(group)?,
        [group, aggregate] if counts(aggregate).is_some() => group_keys(group)?,
        _ => return None,
    };
    let local = |id| {
        matches!(
            id,
            FieldId::MessagesRole
                | FieldId::MessagesModel
                | FieldId::MessagesWrittenBy
                | FieldId::MessagesPromptKind
                | FieldId::MessagesAt
        )
    };
    if !selection.conjuncts().iter().all(|term| match term {
        Filter::Field(f) => {
            local(f.field) || matches!(f.field, FieldId::MessagesSince | FieldId::MessagesUntil)
        }
        _ => false,
    }) {
        return None;
    }
    let mut names = Vec::new();
    for key in keys {
        let Expression::Field { name } = &key.expression else {
            return None;
        };
        if !local(fields::lookup(Unit::Messages, name)?) {
            return None;
        }
        if !names.contains(name) {
            names.push(name.clone());
        }
    }
    Some(names)
}

/// Whether `transforms` keep every row they read and name each field as
/// itself: sorts, and projections of fields under their own names.
fn keeps_rows_and_names(transforms: &[Transform]) -> bool {
    transforms.iter().all(|transform| match &transform.kind {
        TransformKind::Sort { .. } => true,
        TransformKind::Fields { columns } => columns.iter().all(|column| {
            matches!(&column.expression, query_language::ast::Expression::Field { name }
                if column.name.as_ref().is_none_or(|alias| alias == name))
        }),
        _ => false,
    })
}
/// The conditions of an aggregate stage's shares.
fn shares(binding: &TransformBinding) -> &[Option<RelationCondition>] {
    match binding {
        TransformBinding::Shares(shares) => shares,
        _ => &[],
    }
}

/// `share` as columns: its value over the rows whose `test` is known, its
/// bounds over all rows and the rows whose `test` is unknown
/// (`polylogue_query::compile::SHARE_EVIDENCE`).
fn share_columns(column: &str, test: &str) -> [(String, String); 4] {
    let yes = format!("sum(({test}) IS TRUE)");
    let known = format!("count({test})");
    [
        (column.into(), format!("{yes} * 1.0 / nullif({known}, 0)")),
        (
            format!("{column}_low"),
            format!("{yes} * 1.0 / nullif(count(*), 0)"),
        ),
        (
            format!("{column}_high"),
            format!("({yes} + count(*) - {known}) * 1.0 / nullif(count(*), 0)"),
        ),
        (format!("{column}_unknown"), format!("count(*) - {known}")),
    ]
}
