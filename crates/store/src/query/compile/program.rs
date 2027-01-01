//! Assembling one program from a parsed query: the unit's rows, its
//! conditions, stages and the columns shown, ranked and ordered.

use super::*;
use polylogue_query::filter::{FieldTest, Filter, SpecialCondition, Test};

/// The activity of a logical session, stored on its root (`lineage.rs`).
const LOGICAL_ACTIVITY: &str = "{s}.logical_active_at";

// Keep the outer scan on its covering ID index. Without unary + SQLite
// can drive from the transcript set and seek each wide session by rowid.
const TRANSCRIPT_KEY: &str =
    "+s.pk IN (SELECT pk FROM session INDEXED BY session_origin_activity WHERE has_transcript=1)";

/// A start inside the window proves overlap even when the end is unknown.
/// Only earlier starts need the period end from the session row. On broad
/// ranges test transcript membership from the partial index. An ancestry
/// walk steps only to parents with transcripts and otherwise keeps the
/// starting session, so the resulting root also satisfies NotStub.
fn activity_roots(scope: &RowContext, since: i64) -> Option<String> {
    let longest = fields::time_window(Unit::Sessions, true, &scope.a)?.longest()?;
    let root = fields::logical_root_id("s");
    Some(format!(
        "SELECT r.pk,r.id FROM session s INDEXED BY session_last_active
         CROSS JOIN session r ON r.id={root}
         WHERE s.last_active_at>={since}-{longest}
           AND (s.last_active_at>={since} OR s.last_active_until>{since})
           AND CASE WHEN EXISTS(
             SELECT 1 FROM session INDEXED BY session_last_active
             WHERE last_active_at>={since} LIMIT 1 OFFSET 1024)
           THEN {TRANSCRIPT_KEY}
           ELSE s.has_transcript=1 END"
    ))
}

/// The exact filter is always present. An unranked selection can also
/// start at the keys named by one or more of its top-level conditions.
enum Access {
    Scan,
    Calls(Vec<String>),
    Roots {
        named: String,
        indexed: Vec<String>,
        common_terms: usize,
    },
}

impl SelectionSql<'_> {
    fn whole_condition(&self) -> String {
        match &self.access {
            Access::Scan => and_all(&self.where_sql),
            Access::Calls(postings) => {
                let t = &self.scope.a.t;
                let mut terms = self.where_sql.clone();
                terms.extend(postings.iter().map(|named| format!("{t}.pk IN ({named})")));
                and_all(&terms)
            }
            Access::Roots {
                indexed,
                common_terms,
                ..
            } => {
                let mut terms = indexed.clone();
                terms.extend_from_slice(&self.where_sql[*common_terms..]);
                and_all(&terms)
            }
        }
    }
}

/// One selection's SQL while it is lowered: its rows, conditions and stages.
struct SelectionSql<'s> {
    scope: RowContext,
    /// The top-level `exists` and `seq` conditions, which `| matches` reads.
    patterns: Vec<&'s Filter>,
    origin_only: bool,
    access: Access,
    applied: Vec<(units::DefaultId, String)>,
    defaults_only: Vec<String>,
    where_sql: Vec<String>,
    /// Conditions on the calls the rows group; empty for all of them.
    grouped_calls: String,
    why: Vec<(String, String, Vec<String>, Option<bool>)>,
    matched: Option<MatchRel>,
    measure: Option<Measure>,
    explicit_order: Option<Vec<OrderTerm>>,
    purpose: RowPurpose,
    /// A `| measure` stage reads this selection: its population keeps the
    /// sessions a default would hide.
    measured: bool,
    /// The `similar:` text to rank by and the unit whose texts it scores,
    /// built once the rows are complete.
    similar: Option<(SemanticMatch, Unit)>,
    ranking: Option<Ranking>,
    /// The ranked prose hits alone are the selected messages.
    counted_by_hits: bool,
    /// The scope that can drive the ranked text search.
    search_scope: Option<super::search::SearchScope>,
}

/// The selection's population before ordering or fusion chooses its page.
struct Population {
    ctes: String,
    from: String,
    condition: String,
    similarity: Option<String>,
    /// A count that can omit joins from the general membership query.
    counted_by_hits: Option<String>,
}

/// A plain command or path count needs no message body or session
/// columns. Only a marked session can hide the message owning the call.
/// Stream a single trigram cursor: each rowid occurs at most once.
fn count_call_matches(selection: &Selection, parts: &SelectionSql<'_>) -> Option<String> {
    use polylogue_query::fields::FieldId;
    use units::DefaultId::{CountedCalls, NotDuplicate, OnActivePath, Visible};
    if selection.unit != Unit::ToolCalls || parts.measured {
        return None;
    }
    let Access::Calls(postings) = &parts.access else {
        return None;
    };
    let [named] = postings.as_slice() else {
        return None;
    };
    let filters = selection.conjuncts();
    let [
        Filter::Field(FieldTest {
            field: FieldId::ToolCallsCommand | FieldId::ToolCallsPath,
            test: Test::Special(test),
            ..
        }),
    ] = filters.as_slice()
    else {
        return None;
    };
    let [
        (NotDuplicate, _),
        (OnActivePath, _),
        (CountedCalls, action),
        (Visible, _),
    ] = parts.applied.as_slice()
    else {
        return None;
    };
    // A method restriction, a selection within another set or any
    // further condition needs its own joins.
    let [_, _, _, _, matches] = parts.where_sql.as_slice() else {
        return None;
    };
    let t = &parts.scope.a.t;
    let session = format!("{t}.session_pk");
    let visible = fields::visible_session_key(&session);
    let unmarked = crate::session_sql::unmarked(&session);
    let own = crate::session_sql::own_messages("m", None);
    // A set can name the same call via multiple terms. Keep the
    // membership test for that case, so a call still counts only once.
    let (from, matches) = match test {
        SpecialCondition::One { .. } | SpecialCondition::Parameter(_) => (
            format!("({named}) hit CROSS JOIN tool_call {t} ON {t}.pk=hit.rowid"),
            matches.clone(),
        ),
        _ => (
            format!("tool_call {t}"),
            format!("{t}.pk IN ({named}) AND ({matches})"),
        ),
    };
    Some(format!(
        "SELECT count(*), 0 FROM {from}
         WHERE ({visible}) AND ({action}) AND ({matches})
           AND ({unmarked} OR EXISTS (
             SELECT 1 FROM block b JOIN message m ON m.pk=b.message_pk
             WHERE b.pk={t}.call_block_pk AND {own}))"
    ))
}

impl<'a> Compiler<'a> {
    pub(super) fn unit_relation(
        &mut self,
        selection: &Selection,
        stages: &[Transform],
        purpose: RowPurpose,
    ) -> Result<Relation, QueryError> {
        let mut parts = self.selection_sql(selection, purpose)?;
        let defaults: Vec<_> = parts.applied.iter().map(|(id, _)| *id).collect();
        if defaults.contains(&units::DefaultId::LogicalSessions) {
            // An origin can name a handful of transcripts or most of the
            // archive. Probe the covering index before choosing a direction.
            let by_activity = if parts.purpose.answer
                // Sorting does not change the population. In particular,
                // spelling out the default order must yield the same plan.
                && stages.iter().all(|stage| matches!(stage.kind, TransformKind::Sort { .. }))
                && parts.purpose.within.is_none()
                && defaults.contains(&units::DefaultId::NotStub)
                && self.parameter_count() > 0
                && parts.origin_only
            {
                let roots = roots_by_activity(&parts.scope, &parts.where_sql, &defaults);
                let s = &parts.scope.a.s;
                let origin = parts.where_sql.last_mut().expect("origin condition");
                let named = format!(
                    "SELECT {s}.pk FROM session {s} INDEXED BY session_origin_activity
                     WHERE {s}.has_transcript=1 AND {origin}"
                );
                *origin = format!("{s}.pk IN ({named})");
                Some((roots, named))
            } else {
                None
            };
            let filtered = parts.where_sql.len() > parts.defaults_only.len();
            self.logical_sessions
                .borrow_mut()
                .push(parts.scope.a.s.clone());
            self.merge_into_logical_sessions(
                &parts.scope,
                parts.ranking.as_ref(),
                &defaults,
                &mut parts.where_sql,
                filtered,
            );
            if let Some((roots, named)) = by_activity {
                parts.access = Access::Roots {
                    named,
                    common_terms: roots.len(),
                    indexed: std::mem::replace(&mut parts.where_sql, roots),
                };
            }
        }
        // Exclude the seed at the result grain. Filtering physical rows
        // earlier would let another family member bring the seed back.
        if let Some(seed) = selection
            .semantic
            .as_ref()
            .and_then(|near| polylogue_query::selection::stored_seed(&near.text))
        {
            use polylogue_model::Reference;
            let scope = &parts.scope;
            let a = &scope.a;
            parts.counted_by_hits = false;
            match (scope.unit, seed) {
                (Unit::Sessions, Reference::Session(id)) => {
                    let id = self.bind(SqlValue::Text(id.to_string()));
                    let excluded = if self.is_logical(scope) {
                        format!(
                            "(SELECT {} FROM session seed WHERE seed.id = {id})",
                            fields::logical_root_id("seed")
                        )
                    } else {
                        id
                    };
                    parts
                        .where_sql
                        .push(format!("{}.id IS NOT {excluded}", a.s));
                }
                (Unit::Messages, Reference::Message(id)) => parts.where_sql.push(format!(
                    "{}.id <> {}",
                    a.m,
                    self.bind(SqlValue::Text(id.to_string()))
                )),
                (Unit::Annotations, Reference::Annotation(id)) => {
                    let root = self.bind(SqlValue::Text(id.root));
                    let revision = id.revision.map_or_else(
                        || fields::current_annotation(&a.row),
                        |id| format!("{}.id = {}", a.row, self.bind(SqlValue::Text(id))),
                    );
                    parts
                        .where_sql
                        .push(format!("NOT ({}.root = {root} AND {revision})", a.row));
                }
                _ => {}
            }
        }
        self.apply_transform_spans(selection, stages, &mut parts)?;
        let count_relation = self.finish_conditions(selection, &mut parts)?;
        let recursive = parts.matched.as_ref().is_some_and(|m| m.recursive);
        let ctes = if recursive {
            super::search::with_recursive(&self.ctes)
        } else {
            super::search::with(&self.ctes)
        };
        let mut relation = self.selection_rows(selection, &mut parts, &ctes, count_relation)?;
        if self.explains {
            self.why = self.explanations(&parts);
        }
        if !selection.attach.is_empty() {
            if relation.shape != Shape::Rows {
                return Err(QueryError::Invalid {
                    message: "attached rows apply to rows, not to groups or summaries".into(),
                    position: selection.attach[0].span.start,
                });
            }
            for child in &selection.attach {
                let attach = self.attach(child, &parts.scope, parts.measured)?;
                self.attach.push(attach);
            }
        }
        if let Some(measure) = &mut parts.measure {
            (measure.since, measure.until) = self.session_window;
        }
        relation.measure = parts.measure;
        self.program_notes(&relation.columns);
        self.ctes.clear();
        Ok(relation)
    }

    fn selection_sql<'s>(
        &mut self,
        selection: &'s Selection,
        purpose: RowPurpose,
    ) -> Result<SelectionSql<'s>, QueryError> {
        let measured = selection.measured;
        let alternates = (selection.unit == Unit::Messages)
            .then(|| {
                let mut accepted = false;
                let mut languages = Vec::new();
                for clause in &selection.clauses {
                    if let Filter::Field(field) = &clause.filter {
                        match (field.field.declaration().name, &field.test) {
                            ("alternate", Test::Bool(true)) => accepted = true,
                            (
                                "lang",
                                Test::Special(
                                    value @ (SpecialCondition::One { .. }
                                    | SpecialCondition::Set(_)
                                    | SpecialCondition::Parameter(_)
                                    | SpecialCondition::Unknown
                                    | SpecialCondition::Known),
                                ),
                            ) => {
                                accepted = true;
                                languages.extend(value.listed());
                            }
                            _ => {}
                        }
                    }
                }
                accepted.then_some(languages)
            })
            .flatten();
        let mut scope = RowContext::plain(selection.unit);
        if let Some(cutoff) = self.seen_by_cutoff(selection)? {
            self.annotations_as_of = Some(cutoff);
        }
        scope.a.as_of = self.annotations_as_of;
        let similar = match &selection.semantic {
            Some(semantic) if !purpose.similar => {
                return Err(custom_fields::similar_misplaced(semantic.span));
            }
            Some(semantic) => Some((
                SemanticMatch {
                    text: semantic.text.clone(),
                    text_ranked: false,
                },
                semantic.unit,
            )),
            None => None,
        };
        let conjuncts = selection.conjuncts();
        let patterns = conjuncts
            .iter()
            .copied()
            .filter(|filter| matches!(filter, Filter::Exists { .. } | Filter::Sequence { .. }))
            .collect();
        let applied: Vec<(units::DefaultId, String)> = selection
            .defaults
            .get(measured)
            .iter()
            .map(|&id| {
                let sql = if purpose.message_group.is_some() && id == units::DefaultId::Visible {
                    fields::visible_session_key("m.session_pk")
                } else {
                    units::default_sql(id, &scope.a)
                };
                (id, sql)
            })
            .collect();
        let mut where_sql: Vec<String> = applied.iter().map(|(_, sql)| sql.clone()).collect();
        if let Methods::Condition(target) = self.methods {
            where_sql.push(custom_fields::method_scope(self, &scope, target)?);
        }
        let defaults_only = where_sql.clone();
        if let Some(input) = &purpose.within {
            let key = scope.a.expand(units::spec(scope.unit).key);
            where_sql.push(format!("{key} IN (SELECT _pk FROM ({input}))"));
        }
        let top_level = ranking::TopLevel {
            index: selection.search.rank,
            plans: purpose.answer && !measured && similar.is_none(),
            ranking: Default::default(),
            call_postings: Default::default(),
        };
        let cx = LoweringContext {
            measured,
            site: ranking::FilterSite::Answer(&top_level),
            similar: similar.as_ref().map(|(near, _)| near.text.as_str()),
            alternates: alternates.as_deref(),
        };
        let mut why = vec![];
        // An order condition makes the source a relation boundary, read by
        // the relation that holds it; the selection then has no filter.
        // Source spans distinguish explanations, not predicates. Lower a
        // repeated origin once, retaining the original clauses for why.
        let origin = conjuncts.first().copied().filter(|first| {
            matches!(first, Filter::Field(field) if field.field.declaration().name == "origin"
                && conjuncts.iter().all(|other| matches!(other, Filter::Field(f)
                    if f.field == field.field && f.test == field.test)))
        });
        if let Some(filter) = origin.or(selection.filter.as_ref()) {
            where_sql.push(self.lower(filter, &scope, cx)?);
        }
        let grouped_calls = self.grouped_calls(selection, measured)?;
        self.snippet_terms.extend(selection.search.terms.clone());
        if self.explains {
            for clause in &selection.clauses {
                let saved_ctes = std::mem::take(&mut self.ctes);
                let result = self.lower(&clause.filter, &scope, cx.inner());
                let clause_ctes = std::mem::replace(&mut self.ctes, saved_ctes);
                let alone = result?;
                // Some(true) for a `since:` bound, Some(false) for `until:`.
                let bound = match &clause.filter {
                    Filter::Field(field) => match field.field.declaration().name {
                        "since" => Some(true),
                        "until" => Some(false),
                        _ => None,
                    },
                    _ => None,
                };
                why.push((clause.text.clone(), alone, clause_ctes, bound));
            }
        }
        let postings = top_level.call_postings.into_inner();
        let mut ranking = top_level.ranking.into_inner();
        let counted_by_hits = match &mut ranking {
            Some(text) if alternates.is_none() => {
                let only_these = where_sql.len() == applied.len() + 1;
                self.narrow_prose(
                    selection,
                    text,
                    &applied,
                    only_these,
                    LoweringContext::plain(measured),
                )?
            }
            _ => false,
        };
        let ranking = ranking.map(Ranking::Text);
        Ok(SelectionSql {
            origin_only: origin.is_some(),
            access: if postings.is_empty() {
                Access::Scan
            } else {
                Access::Calls(postings)
            },
            scope,
            patterns,
            applied,
            defaults_only,
            where_sql,
            grouped_calls,
            why,
            matched: None,
            measure: None,
            explicit_order: None,
            purpose,
            measured,
            // A later stage orders the rows; no similarity is computed for them.
            similar: similar.filter(|_| selection.order != Order::Sorted),
            ranking,
            counted_by_hits,
            search_scope: None,
        })
    }

    fn apply_transform_spans(
        &mut self,
        selection: &Selection,
        stages: &[Transform],
        parts: &mut SelectionSql<'_>,
    ) -> Result<(), QueryError> {
        for stage in stages {
            match &stage.kind {
                // The selection's keys in the order the sort asks for:
                // unknowns last in either direction, row identity as the
                // final tie-break (docs/query.md).
                TransformKind::Sort { keys } => {
                    let scope = RowContext {
                        unit: parts.scope.unit,
                        a: parts.scope.a.clone(),
                    };
                    let spec = units::spec(scope.unit);
                    let mut order = vec![];
                    // A sort by the unit's own order key goes on in the
                    // unit's order, forwards or backwards, which is the
                    // order its index holds; any other sort is tied by
                    // identity.
                    let mut unit_order = None;
                    for key in keys {
                        let (sql, kind) = self.sql_expression_with(
                            &key.expression,
                            stage.span.start,
                            &mut |compiler, name, at| {
                                let field = compiler.row_field(&scope, name);
                                compiler.expr(field, &scope, at)
                            },
                        )?;
                        scalar(kind, &key.expression.column(), stage.span.start)?;
                        let by_time = keys.len() == 1
                            && !spec.order_by_identity
                            && sql == self.row_time(&scope);
                        unit_order = by_time.then_some(key.descending);
                        let mut value = OrderTerm::value(format!("({sql})"), key.descending);
                        if scope.unit == Unit::Sessions
                            && polylogue_query::predicate::expression_reads(
                                &key.expression,
                                &mut |name| matches!(name, "triage_score" | "outlier"),
                            )
                        {
                            value.role = OrderRole::Comparison;
                        }
                        order.extend(OrderTerm::missing_last(value));
                    }
                    if let Some(descending) = unit_order
                        && spec.session_order
                    {
                        order.push(OrderTerm::session_order(&scope.a.m, descending));
                    }
                    order.extend(spec.identity.iter().map(|term| {
                        OrderTerm::value(scope.a.expand(term), unit_order.unwrap_or(false))
                    }));
                    parts.explicit_order = Some(order);
                }
                TransformKind::Extension { name, arguments }
                    if name == polylogue_query::catalog::MEASURE =>
                {
                    let mut measure = self.measure_transform_span(
                        selection,
                        arguments,
                        stage.span,
                        selection.written.is_empty(),
                    )?;
                    if parts.purpose.within.is_none()
                        && !matches!(self.methods, Methods::Condition(_))
                        && selection.semantic.is_none()
                        && selection.defaults.get(true)
                            == [units::DefaultId::LogicalSessions, units::DefaultId::NotStub]
                        && matches!(
                            selection.conjuncts().as_slice(),
                            [Filter::Field(FieldTest {
                                field: polylogue_query::fields::FieldId::SessionsSince,
                                test: Test::Time(polylogue_query::filter::TimeTest::Within(_)),
                                ..
                            })]
                        )
                        && let Some(since) = measure.since
                    {
                        measure.activity_roots = activity_roots(&parts.scope, since);
                    }
                    parts.measure = Some(measure);
                }
                TransformKind::Matches => {
                    self.matches_transform_span(stage.span, parts)?;
                }
                TransformKind::AsOf { .. } => return Err(relations::as_of_unavailable()),
                _ => return Err(not_built("this shared query transform")),
            }
        }
        Ok(())
    }

    pub(super) fn measure_transform_span(
        &self,
        selection: &Selection,
        arguments: &[ExtensionArgument],
        span: Span,
        everything: bool,
    ) -> Result<Measure, QueryError> {
        let [ExtensionArgument::Value(what), rest @ ..] = arguments else {
            return Err(not_built("this measure declaration"));
        };
        if rest.iter().any(|argument| !matches!(argument, ExtensionArgument::Optional(values) if values.is_empty())) {
            return Err(not_built("measure by"));
        }
        if !matches!(selection.unit, Unit::Sessions | Unit::Annotations) {
            return Err(QueryError::Invalid {
                message: "`| measure WHAT` follows a session or annotation query and ends it"
                    .into(),
                position: span.start,
            });
        }
        let what = value_text(what)?.to_owned();
        let population_sql = (what.split(':').next() == Some("facets")).then(|| {
            let scope = RowContext::plain(Unit::Sessions);
            // The denominator always covers the entire default population,
            // even for a one-session selection. Read IDs and transcript keys
            // separately so proving both facts needs no session payloads.
            let (defaults, by_key) = match selection.defaults.get(true) {
                [
                    logical @ units::DefaultId::LogicalSessions,
                    units::DefaultId::NotStub,
                ] => (std::slice::from_ref(logical), true),
                defaults => (defaults, false),
            };
            let mut conditions = self.defaults(&scope, defaults);
            self.sessions_within_bounds(&scope, defaults, &mut conditions, false);
            if by_key {
                conditions.push(TRANSCRIPT_KEY.into());
            }
            format!(
                "SELECT s.pk AS _pk FROM session s WHERE {}",
                and_all(&conditions)
            )
        });
        Ok(Measure {
            what,
            population_sql,
            activity_roots: None,
            everything,
            since: self.session_window.0,
            until: self.session_window.1,
        })
    }

    fn matches_transform_span(
        &mut self,
        span: Span,
        parts: &mut SelectionSql<'_>,
    ) -> Result<(), QueryError> {
        let SelectionSql {
            scope,
            patterns,
            where_sql,
            matched,
            measured,
            ranking,
            ..
        } = parts;
        let cx = LoweringContext::plain(*measured);
        let [pattern] = patterns.as_slice() else {
            return Err(QueryError::Invalid {
                message: format!(
                    "`| matches` needs exactly one top-level exists(...) or seq(...); this query has {}",
                    patterns.len()
                ),
                position: span.start,
            });
        };
        let parent_rows = and_all(where_sql);
        *matched = Some(match pattern {
            Filter::Exists { rows, span } => self.exists_matches(
                rows,
                (
                    scope,
                    &parent_rows,
                    self.default_order(scope, ranking.as_ref()),
                ),
                *span,
                cx,
            )?,
            Filter::Sequence { steps, gaps, span } => {
                self.seq_matches(steps, gaps, scope, &parent_rows, *span, cx)?
            }
            _ => unreachable!("patterns are exists and sequence conditions"),
        });
        self.notes.push("one row per step of each match".into());
        Ok(())
    }

    /// The ranking once the rows are complete: words and `similar:` fuse,
    /// and the scope that can drive a ranked text search is built. Returns
    /// the relation that counts the rows, before fusion replaces their
    /// conditions.
    fn finish_conditions(
        &mut self,
        selection: &Selection,
        parts: &mut SelectionSql<'_>,
    ) -> Result<Option<Population>, QueryError> {
        let rows_answer = parts.matched.is_none();
        let population_ctes = self.ctes.len();
        let similarity = match parts.similar.take().filter(|_| rows_answer) {
            Some((mut near, unit)) => {
                near.text_ranked = parts.ranking.is_some();
                Some(self.similarity(&near, unit, &parts.scope, &parts.where_sql))
            }
            None => None,
        };
        let scope = &parts.scope;
        let count_relation = rows_answer.then(|| {
            let ctes = &self.ctes[..population_ctes];
            let ctes = match &parts.ranking {
                Some(Ranking::Text(text)) => {
                    let leg = &text.leg;
                    let mut ctes = ctes.to_vec();
                    ctes.splice(leg.ctes.clone(), leg.matching.iter().cloned());
                    super::search::with(&ctes)
                }
                _ => super::search::with(ctes),
            };
            Population {
                ctes,
                from: self.grouped_from(scope, None, &parts.grouped_calls),
                condition: if parts.ranking.is_none() && similarity.is_none() {
                    parts.whole_condition()
                } else {
                    and_all(&parts.where_sql)
                },
                counted_by_hits: match &parts.ranking {
                    Some(Ranking::Text(text)) if parts.counted_by_hits => Some(format!(
                        "SELECT count(DISTINCT message), 0 FROM ({})",
                        text.leg.hits(&text.leg.shown, false, None)
                    )),
                    None if similarity.is_none() => count_call_matches(selection, parts),
                    _ => None,
                },
                similarity: similarity.as_ref().map(|near| near.member_score.clone()),
            }
        });
        parts.ranking = match (parts.ranking.take(), similarity) {
            (Some(text), Some(similarity)) => Some(self.fuse_text_and_near(
                scope,
                &mut parts.where_sql,
                text.expression(),
                similarity,
            )),
            (None, Some(similarity)) => Some(Ranking::Similar(similarity)),
            (ranking, None) => ranking,
        };
        if parts.purpose.answer {
            parts.search_scope = self.search_scope(
                selection,
                scope,
                parts.ranking.as_ref(),
                &parts.defaults_only,
                parts.explicit_order.as_deref(),
                parts.measured,
            )?;
        }
        Ok(count_relation)
    }

    fn selection_rows(
        &mut self,
        selection: &Selection,
        parts: &mut SelectionSql<'_>,
        ctes: &str,
        count_relation: Option<Population>,
    ) -> Result<Relation, QueryError> {
        let scope = &parts.scope;
        let ranking = parts.ranking.as_ref();
        let from = self.grouped_from(scope, ranking, &parts.grouped_calls);
        let wh = and_all(&parts.where_sql);
        if let Some(rel) = parts.matched.take() {
            let mut result = Relation::new(
                RowSql::Derived(format!("{ctes}{}", rel.sql)),
                scope.unit,
                Shape::Matches,
                RowKind::Group {
                    columns: vec!["parent".into(), "match".into(), "position".into()],
                },
            );
            result.columns = rel.columns;
            result.sources.push(relations::RowSource {
                prefix: "step.".into(),
                ..relations::RowSource::native(rel.step_unit)
            });
            result.sources.push(relations::RowSource {
                prefix: "parent.".into(),
                key: "_match_parent_pk".into(),
                ..relations::RowSource::native(scope.unit)
            });
            result.open_fields = true;
            result.order = rel.order;
            return Ok(result);
        }
        if let Some(group) = &parts.purpose.message_group {
            let mut select = Vec::new();
            let mut columns = vec![];
            for field in &group.fields {
                let row = self.output_field(scope, field)?;
                select.push(format!("{} AS {}", row.sql, column_sql(&row.column.name)));
                columns.push(RelationColumn::native(row.column, scope.unit, field));
            }
            let fields = select.join(", ");
            let sql = if let Some(eligible) = &group.summary {
                // Both arms use the same compiled predicates. Visibility was
                // already checked once per session, and own counts were
                // folded with the default path and duplicate rules.
                let filters = and_all(&parts.where_sql[parts.defaults_only.len()..]);
                let own = fields::own_messages("m", None);
                // Combine raw rows before crossing the union. A single
                // session can straddle the cut by thousands of messages.
                let keys = (2..=select.len() + 1)
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{ctes}SELECT * FROM (
                  WITH eligible AS MATERIALIZED ({eligible})
                  SELECT m._count, {fields} FROM (
                    SELECT json_extract(v.value,'$[0]') AS role,json_extract(v.value,'$[1]') AS model,
                           CASE WHEN v.field='own' THEN s.lo END AS at,NULL AS at_until,'instant' AS at_precision,v.count AS _count
                    FROM eligible s CROSS JOIN session_field_count v ON v.session_pk=s.pk AND v.field IN ('own','own_undated')
                    WHERE s.source='groups'
                  ) m WHERE {filters}
                  UNION ALL
                  SELECT count(*), {fields} FROM eligible s CROSS JOIN message m ON m.session_pk=s.pk
                  WHERE s.source='rows' AND {own} AND {filters} GROUP BY {keys})")
            } else {
                format!("{ctes}SELECT m.pk AS _pk, {fields} FROM message m WHERE {wh}")
            };
            let mut input = Relation::new(
                RowSql::Derived(sql),
                scope.unit,
                Shape::Rows,
                RowKind::UnitRows {
                    unit: scope.unit,
                    columns: vec!["_pk".into()],
                },
            );
            input.columns = columns;
            return Ok(input);
        }
        let order = parts
            .explicit_order
            .clone()
            .unwrap_or_else(|| self.default_order(scope, ranking));
        let row_ctes_start = self.ctes.len();
        let (pk, cols, mut columns) = self.shown_columns(selection, scope, parts.purpose.answer)?;
        // Only these native identities have a lossless address back to
        // the same unit. A slot opens an annotation and a call opens a block.
        if parts.purpose.answer
            && parts.measure.is_none()
            && matches!(
                scope.unit,
                Unit::Sessions
                    | Unit::Messages
                    | Unit::Blocks
                    | Unit::Documents
                    | Unit::Events
                    | Unit::Annotations
                    | Unit::Deliveries
            )
        {
            self.current_fields = Some(cols.iter().map(|row| row.field.clone()).collect());
        }
        // Project expanded rows once. Hydrating each key separately would
        // expand unrelated slots or re-read the entire drift report.
        let keyed = parts.purpose.answer
            && parts.measure.is_none()
            && !matches!(scope.unit, Unit::Attachments | Unit::Pastes | Unit::Drift);
        if ranking.is_some() {
            columns.push(RelationColumn::plain("rank", ColKind::Number, "_rank"));
        }
        let similarity = ranking.and_then(Ranking::similarity);
        let (count_ctes, count_from, count_where) = count_relation
            .as_ref()
            .map(|population| (&*population.ctes, &*population.from, &*population.condition))
            .unwrap_or((ctes, &from, &wh));
        // `similar:` orders and never filters: the count reads the selected
        // rows without their similarity, and the rows without a vector by
        // whether any of their texts has one, so it scores nothing.
        let by_hits = count_relation
            .as_ref()
            .and_then(|population| population.counted_by_hits.as_ref());
        let count = (keyed || self.counts).then(|| match ranking.and_then(Ranking::has_vector) {
            Some(has_vector) if count_relation.is_some() => format!(
                "{count_ctes}SELECT count(*), count(*) FILTER (WHERE NOT {has_vector}) FROM {count_from} WHERE {count_where}"
            ),
            _ if by_hits.is_some() => {
                format!("{ctes}{}", by_hits.expect("just tested"))
            }
            _ => format!(
                "{count_ctes}SELECT count(*), {} FROM {count_from} WHERE {count_where}",
                similarity.map_or_else(
                    || "0".to_owned(),
                    |near| format!("count(*) FILTER (WHERE ({near}) IS NULL)"),
                )
            ),
        });
        let member_score = count_relation
            .as_ref()
            .and_then(|population| population.similarity.as_deref())
            .or(similarity)
            .unwrap_or("1");
        let members = format!(
            "{count_ctes}SELECT {pk} AS _pk,{member_score} AS _near FROM {count_from} WHERE {count_where}"
        );
        let (mut hidden, mut keys) = self.selection_order(&order);
        // A repository comparison must sort all the matching keys. Count
        // them in the same pass, before a cursor or page limit is applied.
        if keyed
            && ranking.is_none()
            && order
                .get(1)
                .is_some_and(|term| term.role == OrderRole::Comparison)
        {
            keys[0].partition = false;
            hidden.push("count(*) OVER () AS _population".into());
        }
        // A unit whose rows are computed (an aggregate, a relation over
        // other rows) is computed whole, so its page is not read as two
        // parts, which would compute it twice.
        if !units::spec(parts.scope.unit).reads_a_table() {
            for key in &mut keys {
                key.partition = false;
            }
        }
        // Only the answer's own rows are read by search plans. The index
        // plan proves a page complete in rank order only, so a sort by
        // anything else needs the scope plans, which read in its order.
        let search = ranking
            .and_then(Ranking::leg)
            .filter(|_| parts.purpose.answer && parts.measure.is_none())
            .filter(|_| parts.explicit_order.is_none() || parts.search_scope.is_some())
            .map(|leg| {
                self.search_plans(
                    scope,
                    leg,
                    ranking
                        .and_then(Ranking::hit)
                        .filter(|_| parts.explicit_order.is_none()),
                    parts.search_scope.as_ref(),
                    |with, batch, extra| {
                        let wh = match batch {
                            Some(batch) => format!("{wh} AND {batch}"),
                            None => wh.clone(),
                        };
                        let mut hidden = hidden.clone();
                        hidden.extend(extra.map(str::to_owned));
                        self.keys_statement(with, (&from, &wh), &pk, &hidden, ranking)
                    },
                )
            });
        // The best texts can drive a page ranked by similarity alone.
        let similar = match ranking {
            Some(Ranking::Similar(similarity))
                if parts.purpose.answer
                    && parts.measure.is_none()
                    && parts.explicit_order.is_none() =>
            {
                similarity.prefix.as_ref().map(|prefix| {
                    let texts = format!("?{}", self.parameter_count() + 1);
                    let next = format!("?{}", self.parameter_count() + 2);
                    let mut listed = self.ctes.clone();
                    if let Some((at, cte)) = &prefix.cte {
                        listed[*at] = cte.replace("{texts}", &texts);
                    }
                    let held = format!("{wh} AND {}", prefix.holds.replace("{texts}", &texts));
                    let mut ranked = hidden.clone();
                    ranked.push(format!("{next} AS _next_rank"));
                    // The rows without a vector, which follow every ranked
                    // row: read by whether a text has a vector, never by
                    // scoring the selection. Their rank is a constant, so
                    // the time index orders them.
                    let unranked = self.ranked_order(scope, "NULL", &self.row_time(scope));
                    let mut unscored: Vec<String> =
                        vec!["NULL AS _rank".into(), "NULL AS _near".into()];
                    unscored.extend(self.selection_order(&unranked).0);
                    let without = format!("{wh} AND NOT {}", similarity.has_vector);
                    let plain_from = self.from(scope, None);
                    // Without the similarity's CTE, which it does not read: a
                    // statement with no CTE list is read as part of its page,
                    // which then walks the time index and stops at the page.
                    let mut ctes = self.ctes.clone();
                    if let Some((at, _)) = &prefix.cte {
                        ctes.remove(*at);
                    }
                    Box::new(SimilarSearch {
                        unranked: format!(
                            "{}SELECT {pk} AS _pk, {} FROM {plain_from} WHERE {without}",
                            super::search::with(&ctes),
                            unscored.join(", ")
                        ),
                        by_texts: self.keys_statement(
                            &super::search::with(&listed),
                            (&from, &held),
                            &pk,
                            &ranked,
                            ranking,
                        ),
                        selected_texts: format!(
                            "{}{}",
                            super::search::with(&self.ctes),
                            prefix.selected_texts.replace("{texts}", &texts)
                        ),
                        selected: format!("{}{}", super::search::with(&self.ctes), prefix.selected),
                    })
                })
            }
            _ => None,
        };
        let mut select = self.selected_columns(scope, &pk, &cols);
        let (rows, count, members) = if keyed {
            let rows = projection_sql(
                &self.ctes[row_ctes_start..],
                &select,
                &units::spec(scope.unit).page_from(&scope.a),
            );
            use statements::CandidateSource;
            // A common single term can stop in time order. Rare pages
            // begin with one small posting set and test every conjunct.
            let mut candidates = Vec::new();
            let mut page_from = from;
            if ranking.is_none() {
                match &parts.access {
                    Access::Scan => {}
                    Access::Calls(postings) => {
                        let source: std::sync::Arc<str> = self
                            .keys_statement(ctes, (&page_from, &wh), &pk, &hidden, None)
                            .into();
                        candidates.extend(postings.iter().map(|named| Candidates {
                            named: named.clone(),
                            source: CandidateSource::Calls(source.clone()),
                        }));
                        if scope.unit == Unit::ToolCalls
                            && parts.explicit_order.is_none()
                            && selection.conjuncts().len() == 1
                            && postings.len() == 1
                        {
                            page_from = units::calls_by_time(&scope.a);
                        }
                    }
                    Access::Roots { named, .. } => candidates.push(Candidates {
                        named: named.clone(),
                        source: CandidateSource::Roots(self.keys_statement(
                            ctes,
                            (&page_from, count_where),
                            &pk,
                            &hidden,
                            None,
                        )),
                    }),
                }
            }
            let keys_sql = self.keys_statement(ctes, (&page_from, &wh), &pk, &hidden, ranking);
            (
                RowSql::Keyed(Box::new(Statements {
                    selected: keys_sql,
                    count: Some(count.expect("an executable keyed answer has a count")),
                    members: Some(members),
                    hydration: Some(rows),
                    search,
                    similar,
                    candidates,
                })),
                None,
                None,
            )
        } else {
            if let Some(ranking) = ranking {
                select.push(format!("{} AS _rank", ranking.expression()));
            }
            select.push(format!("{} AS _near", similarity.unwrap_or("1")));
            select.extend(hidden);
            let wh = if ranking.is_none() {
                parts.whole_condition()
            } else {
                wh
            };
            let sql = format!(
                "{ctes}SELECT {} FROM {from} WHERE {wh} ORDER BY {}",
                select.join(", "),
                order_by(&keys)
            );
            (RowSql::Derived(sql), count, Some(members))
        };
        let unit = scope.unit;
        let row_kind = RowKind::UnitRows {
            unit,
            columns: units::spec(unit)
                .identity
                .iter()
                .enumerate()
                .map(|(i, _)| format!("_identity{i}"))
                .collect(),
        };
        let mut relation = Relation::new(rows, unit, Shape::Rows, row_kind);
        if unit == Unit::Sessions
            && parts
                .applied
                .iter()
                .any(|(id, _)| *id == units::DefaultId::LogicalSessions)
        {
            relation.session_rows = SessionRows::Logical;
        }
        relation.columns = columns;
        relation.sources.push(relations::RowSource::native(unit));
        relation.open_fields = true;
        relation.main_time = polylogue_query::units::spec(unit)
            .main_time
            .map(str::to_owned);
        relation.count = count;
        relation.members = members;
        relation.ranked = ranking.is_some();
        relation.order_uses_rank = relation.ranked && parts.explicit_order.is_none();
        relation.counts_near = similarity.is_some();
        relation.near_last =
            matches!(ranking, Some(Ranking::Similar(_))) && parts.explicit_order.is_none();
        // A message's recorded time, session order and identity never
        // change, so neither does its default order.
        if unit == Unit::Messages && ranking.is_none() && parts.explicit_order.is_none() {
            relation.fixed_order = Some(keys.clone());
        }
        relation.order = keys;
        Ok(relation)
    }

    fn selected_columns(&self, scope: &RowContext, pk: &str, cols: &[RowColumn]) -> Vec<String> {
        [
            format!("{pk} AS _pk"),
            format!("{} AS _recency", self.row_time(scope)),
        ]
        .into_iter()
        .chain(
            cols.iter()
                .map(|row| format!("{} AS {}", row.sql, column_sql(&row.column.name))),
        )
        .chain(
            units::spec(scope.unit)
                .identity
                .iter()
                .enumerate()
                .map(|(index, expression)| {
                    let key = units::identity_value(scope.unit, index, expression, &scope.a);
                    format!("{key} AS _identity{index}")
                }),
        )
        .collect()
    }

    fn selection_order(&self, order: &[OrderTerm]) -> (Vec<String>, Vec<OrderKey>) {
        let (hidden, mut keys) = hidden_order(order, "_o");
        let hidden = hidden
            .into_iter()
            .enumerate()
            .filter_map(|(index, column)| {
                if order[index].role == OrderRole::Rank {
                    keys[index].column = "_rank".into();
                    None
                } else {
                    Some(column)
                }
            })
            .collect::<Vec<_>>();
        (hidden, keys)
    }

    /// Every selected row's key, rank, similarity and order values.
    fn keys_statement(
        &self,
        ctes: &str,
        condition: (&str, &str),
        pk: &str,
        hidden: &[String],
        ranking: Option<&Ranking>,
    ) -> String {
        let (from, wh) = condition;
        let mut key_select = vec![format!("{pk} AS _pk")];
        if let Some(ranking) = ranking {
            key_select.push(format!("{} AS _rank", ranking.expression()));
        }
        if let Some(source) = ranking.and_then(Ranking::hit) {
            key_select.push(format!("{} AS _hit_block", source.block));
        }
        key_select.push(format!(
            "{} AS _near",
            ranking.and_then(Ranking::similarity).unwrap_or("1")
        ));
        key_select.extend(hidden.iter().cloned());
        format!(
            "{ctes}SELECT {} FROM {from} WHERE {wh}",
            key_select.join(", ")
        )
    }

    pub(super) fn output_field(
        &mut self,
        scope: &RowContext,
        field: &str,
    ) -> Result<RowColumn, QueryError> {
        let (expression, kind) = self.expr(field, scope, 0)?;
        Ok(RowColumn {
            column: Column {
                name: column_name(field),
                kind,
                reference: Self::field_reference(field, scope),
            },
            sql: Self::display_value(&expression, kind),
            field: field.to_owned(),
        })
    }

    // A logical root and its physical session have the same address.
    // Order and project the root by the same field, keeping its source
    // path for later reads of accepted rows.
    fn row_field<'f>(&self, scope: &RowContext, name: &'f str) -> &'f str {
        if name.eq_ignore_ascii_case("last_active") && self.is_logical(scope) {
            "logical_last_active"
        } else {
            name
        }
    }

    /// An answer that shows a cost shows how many responses it leaves out:
    /// a partly priced cost is a lower bound and reads as one.
    fn unpriced_beside_costs(
        &mut self,
        scope: &RowContext,
        columns: &mut Vec<RowColumn>,
    ) -> Result<(), QueryError> {
        if !matches!(scope.unit, Unit::Sessions | Unit::Turns | Unit::Orders) {
            return Ok(());
        }
        for (cost, unpriced) in polylogue_model::price::UNPRICED_BESIDE {
            if columns.iter().any(|c| c.field == cost)
                && !columns.iter().any(|c| c.column.name == unpriced)
            {
                columns.push(self.output_field(scope, unpriced)?);
            }
        }
        Ok(())
    }

    fn shown_columns(
        &mut self,
        selection: &Selection,
        scope: &RowContext,
        answer: bool,
    ) -> Result<(String, Vec<RowColumn>, Vec<RelationColumn>), QueryError> {
        let (pk, mut cols) =
            row_columns(scope.unit, &scope.a, self.opts.clock.now.as_millisecond());
        if let FieldSelection::Fields(fields) = &selection.field_selection {
            cols.clear();
            for field in fields {
                cols.push(self.output_field(scope, field)?);
            }
            if answer {
                self.unpriced_beside_costs(scope, &mut cols)?;
            }
            self.shown.clear();
        }
        let declared =
            |row: &RowColumn| RelationColumn::native(row.column.clone(), scope.unit, &row.field);
        let mut columns: Vec<_> = cols.iter().map(declared).collect();
        for row in &mut cols {
            let field = self.row_field(scope, &row.field);
            if field != row.field {
                let source = self.output_field(scope, field)?;
                row.sql = source.sql;
                row.field = source.field;
            }
        }
        // A field a top-level comparison tests is shown beside the row as a
        // convenience; it never takes a name an attached list has, since
        // only a shown column the query asks for is refused for that
        // (docs/query.md, attached rows).
        let attached: Vec<&str> = selection
            .attach
            .iter()
            .filter_map(|child| child.rows.as_ref().ok().map(|rows| rows.unit.name()))
            .collect();
        // Columns added to the unit's own: each where the unit has the
        // field, and not under a name a column or an attached list has, so
        // one request reads the same over whichever unit it turns out to be.
        if let FieldSelection::Added(fields) = &selection.field_selection {
            for field in fields {
                let name = column_name(field);
                if polylogue_query::asked::field(&self.bindings.asked, scope.unit, field).is_none()
                    || columns.iter().any(|c| c.name == name)
                    || attached.contains(&name.as_str())
                {
                    continue;
                }
                let row = self.output_field(scope, field)?;
                columns.push(declared(&row));
                cols.push(row);
            }
        }
        for row in std::mem::take(&mut self.shown) {
            let name = &row.column.name;
            if !columns.iter().any(|c| c.name == *name) && !attached.contains(&name.as_str()) {
                columns.push(declared(&row));
                cols.push(row);
            }
        }
        Ok((pk, cols, columns))
    }

    fn explanations(&self, parts: &SelectionSql<'_>) -> (Vec<WhyClause>, String, Vec<WhyClause>) {
        let SelectionSql {
            defaults_only,
            applied,
            ..
        } = parts;
        let from = self.base_from(parts.scope.unit, &parts.scope.a);
        let why = parts
            .why
            .iter()
            .enumerate()
            .map(|(i, (clause, cond, clause_ctes, bound))| {
                let ctes = super::search::with(clause_ctes);
                let mut others = defaults_only.clone();
                let mut others_ctes = vec![];
                for (j, (_, other, other_ctes, _)) in parts.why.iter().enumerate() {
                    if j != i {
                        others.push(other.clone());
                        others_ctes.extend(other_ctes.iter().cloned());
                    }
                }
                let others_with = super::search::with(&others_ctes);
                let others_where = and_all(&others);
                let nearest_sql = bound.and_then(|since| {
                    let stored = fields::time_window(parts.scope.unit, since, &parts.scope.a)?;
                    let extreme = if since { "max" } else { "min" };
                    let at = &stored.at;
                    Some(format!(
                        "{others_with}SELECT {extreme}({at}) AS nearest FROM {from} WHERE {others_where}"
                    ))
                });
                WhyClause {
                    matches_sql: None,
                    sql: format!(
                        "{ctes}SELECT count(*) FROM {from} WHERE {}",
                        and_all(&[defaults_only.clone(), vec![cond.clone()]].concat())
                    ),
                    clause: clause.clone(),
                    // Counted as the answer counts: physical matches fold
                    // into their logical roots when that default applies.
                    without_sql: Some({
                        let counted = if applied
                            .iter()
                            .any(|(id, _)| *id == units::DefaultId::LogicalSessions)
                        {
                            let ids: Vec<_> = applied.iter().map(|(id, _)| *id).collect();
                            and_all(&merged_sessions(&parts.scope, &from, &others, &ids, true))
                        } else {
                            others_where.clone()
                        };
                        format!("{others_with}SELECT count(*) FROM {from} WHERE {counted}")
                    }),
                    nearest_sql,
                }
            })
            .collect();
        let why_of = format!(
            "SELECT count(*) FROM {from} WHERE {}",
            and_all(defaults_only)
        );
        let why_defaults = applied
            .iter()
            .enumerate()
            .map(|(i, (describe, _))| {
                let others: Vec<String> = defaults_only
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, sql)| sql.clone())
                    .collect();
                WhyClause {
                    matches_sql: (*describe == units::DefaultId::LogicalSessions).then(|| {
                        let ids: Vec<_> = applied.iter().map(|(id, _)| *id).collect();
                        let folded =
                            merged_sessions(&parts.scope, &from, defaults_only, &ids, false);
                        format!("SELECT count(*) FROM {from} WHERE {}", and_all(&folded))
                    }),
                    clause: describe.describe(),
                    sql: format!("SELECT count(*) FROM {from} WHERE {}", and_all(&others)),
                    without_sql: None,
                    nearest_sql: None,
                }
            })
            .collect();
        (why, why_of, why_defaults)
    }

    fn program_notes(&mut self, columns: &[RelationColumn]) {
        if columns.iter().any(|c| c.name.ends_with("clustered_time")) {
            self.notes.push(format!(
                "clustered_time uses a {}-minute gap, extended across paired tools",
                polylogue_model::derived::CLUSTER_GAP_MS / 60_000
            ));
        }
    }

    /// Words and `similar:` together: the conditions and both orders are
    /// evaluated once, over the rows the conditions keep, and each row's
    /// fused rank joins it.
    fn fuse_text_and_near(
        &mut self,
        scope: &RowContext,
        where_sql: &mut Vec<String>,
        text: &str,
        similarity: ranking::Similarity,
    ) -> Ranking {
        let near = &similarity.expression;
        let (pk, _) = row_columns(scope.unit, &scope.a, self.opts.clock.now.as_millisecond());
        let rows = format!("f{}", self.next_number());
        let from = self.from(scope, Some(&Ranking::Similar(similarity.clone())));
        // Each list ties as a ranked answer does: the more recent row,
        // then natural identity, so the archive's insertion order never
        // decides a rank. The physical key only joins.
        let spec = units::spec(scope.unit);
        let mut ties = vec!["o_time IS NULL".to_owned(), "o_time DESC".to_owned()];
        let mut tie_columns = vec![format!("{} AS o_time", scope.a.expand(spec.time))];
        for (index, term) in spec.identity.iter().enumerate() {
            tie_columns.push(format!("{} AS o_id{index}", scope.a.expand(term)));
            ties.push(format!("o_id{index} DESC"));
        }
        let ties = ties.join(", ");
        self.ctes.push(format!(
            "{rows} AS MATERIALIZED (SELECT {pk} AS k, {text} AS t, {near} AS n, {} FROM {from} WHERE {})",
            tie_columns.join(", "),
            and_all(where_sql)
        ));
        let fused = format!("f{}", self.next_number());
        self.ctes.push(format!(
            "{fused} AS MATERIALIZED (SELECT k, CASE WHEN count(n) OVER () = 0 THEN t ELSE \
             -(1.0 / ({FUSION_K} + row_number() OVER (ORDER BY t IS NULL, t, {ties}))) \
             - CASE WHEN n IS NULL THEN 0.0 ELSE 1.0 / ({FUSION_K} + row_number() OVER (ORDER BY n IS NULL, n, {ties})) END END AS r \
             FROM {rows})"
        ));
        // The fused rows are the rows the conditions keep: the join
        // replaces evaluating them again.
        where_sql.clear();
        Ranking::Fused {
            join: format!("JOIN {fused} fused ON fused.k = {pk}"),
            expression: "fused.r".into(),
            similarity,
        }
    }

    /// The conditions of a selection that a file's own key decides, its
    /// session or its path, on the calls the file groups
    /// ([`units::UnitSpec::from_within`]). The calls of one file share both,
    /// so such a condition keeps or drops all of them. It stays on the rows
    /// as well: one left out here changes the cost and never the answer.
    fn grouped_calls(
        &mut self,
        selection: &Selection,
        measured: bool,
    ) -> Result<String, QueryError> {
        let mut condition = String::new();
        if !units::spec(selection.unit).groups_calls() {
            return Ok(condition);
        }
        let cx = LoweringContext::plain(measured);
        let conjuncts = selection.conjuncts();
        let on = |part| {
            conjuncts
                .iter()
                .copied()
                .filter(move |filter| file_key(filter) == Some(part))
        };
        for filter in on(FileKey::Session) {
            // `session.F` asks of the session what `F` asks of one.
            let filter: &Filter = match filter {
                Filter::Related { filter, .. } => filter,
                filter => filter,
            };
            let sessions = RowContext {
                unit: Unit::Sessions,
                a: self.fresh(),
            };
            let holds = self.lower(filter, &sessions, cx)?;
            let s = &sessions.a.s;
            condition.push_str(&format!(
                " AND ft.session_pk IN (SELECT {s}.pk FROM session {s} WHERE {holds})"
            ));
        }
        let in_sessions = !condition.is_empty();
        let mut calls = RowContext::plain(selection.unit);
        calls.a.row = "ft".into();
        for filter in on(FileKey::Path) {
            // The calls of the named sessions are fewer than those the
            // trigram index names in the whole archive.
            if !in_sessions {
                let named = match filter {
                    Filter::Field(FieldTest {
                        test: Test::Substring(values),
                        ..
                    }) => custom_fields::calls_holding(self, values),
                    _ => None,
                };
                // Without either, testing each group once costs less than
                // testing each call.
                let Some(named) = named else { continue };
                condition.push_str(&format!(" AND ft.pk IN ({named})"));
            }
            let holds = self.lower(filter, &calls, cx)?;
            condition.push_str(&format!(" AND ({holds})"));
        }
        Ok(condition)
    }

    /// The FROM clause of a unit, joining the ranking its rows read.
    pub(super) fn from(&self, scope: &RowContext, ranking: Option<&Ranking>) -> String {
        self.grouped_from(scope, ranking, "")
    }

    /// [`Self::from`] with [`Self::grouped_calls`].
    fn grouped_from(&self, scope: &RowContext, ranking: Option<&Ranking>, calls: &str) -> String {
        let mut from = match calls {
            "" => self.base_from(scope.unit, &scope.a),
            calls => units::spec(scope.unit).from_within(&scope.a, calls),
        };
        for join in ranking.map(Ranking::joins).unwrap_or_default() {
            from.push(' ');
            from.push_str(join);
        }
        from
    }

    /// Match physical sessions first, then select each known logical root once.
    fn merge_into_logical_sessions(
        &self,
        scope: &RowContext,
        ranking: Option<&Ranking>,
        defaults: &[units::DefaultId],
        conditions: &mut Vec<String>,
        filtered: bool,
    ) {
        *conditions = merged_sessions(
            scope,
            &self.from(scope, ranking),
            conditions,
            defaults,
            filtered,
        );
    }

    /// Nested sources fold into logical sessions by the defaults they
    /// bound, just like the outer selection.
    pub(super) fn sessions_within_bounds(
        &self,
        scope: &RowContext,
        defaults: &[units::DefaultId],
        conditions: &mut Vec<String>,
        filtered: bool,
    ) {
        if defaults.contains(&units::DefaultId::LogicalSessions) {
            self.logical_sessions.borrow_mut().push(scope.a.s.clone());
            self.merge_into_logical_sessions(scope, None, defaults, conditions, filtered);
        }
    }

    /// The predicates of the defaults a selection bound.
    pub(super) fn defaults(
        &self,
        scope: &RowContext,
        defaults: &[units::DefaultId],
    ) -> Vec<String> {
        defaults
            .iter()
            .map(|&id| units::default_sql(id, &scope.a))
            .collect()
    }

    /// Whether `scope`'s rows are logical sessions.
    fn is_logical(&self, scope: &RowContext) -> bool {
        scope.unit == Unit::Sessions && self.logical_sessions.borrow().contains(&scope.a.s)
    }

    /// The time `scope`'s rows are ordered and shown by: a logical
    /// session's is the latest activity of any of its sessions.
    pub(super) fn row_time(&self, scope: &RowContext) -> String {
        if self.is_logical(scope) {
            scope.a.expand(LOGICAL_ACTIVITY)
        } else {
            scope.a.expand(units::spec(scope.unit).time)
        }
    }

    /// The order of `scope`'s rows: by `ranking`, lower first, ties going
    /// to the more recent row (a text ranking's chosen hit), then identity;
    /// without one, the unit's own order.
    pub(super) fn default_order(
        &self,
        scope: &RowContext,
        ranking: Option<&Ranking>,
    ) -> Vec<OrderTerm> {
        let a = &scope.a;
        let spec = units::spec(scope.unit);
        let time = ranking
            .and_then(Ranking::hit)
            .map_or_else(|| self.row_time(scope), |source| source.at.clone());
        if let Some(ranking) = ranking {
            return self.ranked_order(scope, ranking.expression(), &time);
        }
        let by_identity = |descending| {
            spec.identity
                .iter()
                .map(move |term| OrderTerm::value(a.expand(term), descending))
        };
        if spec.order_by_identity {
            return by_identity(false).collect();
        }
        let mut order = Vec::from(OrderTerm::missing_last(OrderTerm::value(
            time,
            spec.newest_first,
        )));
        if spec.session_order {
            // Rows at the same time keep session order.
            order.push(OrderTerm::session_order(&a.m, false));
        }
        order.extend(by_identity(spec.newest_first));
        order
    }

    /// The order of ranked rows: `rank`, lower first, then `time`, newest
    /// first. Equal ranks at equal times still need one order, or a page
    /// continuing after one of them would skip the others.
    fn ranked_order(&self, scope: &RowContext, rank: &str, time: &str) -> Vec<OrderTerm> {
        let rank = OrderTerm::new(rank.to_owned(), false, OrderRole::Rank);
        let time = OrderTerm::value(time.to_owned(), true);
        let mut order = Vec::from(OrderTerm::missing_last(rank));
        order.extend(OrderTerm::missing_last(time));
        order.extend(
            units::spec(scope.unit)
                .identity
                .iter()
                .map(|term| OrderTerm::value(scope.a.expand(term), true)),
        );
        order
    }
}

/// A short page of a common origin can stop in logical activity order.
/// A root can match through a child of another origin. Structural links
/// give candidates only: an ambiguous ancestry still stands alone.
fn roots_by_activity(
    scope: &RowContext,
    conditions: &[String],
    defaults: &[units::DefaultId],
) -> Vec<String> {
    let s = &scope.a.s;
    let mut roots = merged_sessions(scope, "", &[], defaults, false);
    let physical = and_all(conditions);
    let descendants = fields::descendants("candidate");
    let root = fields::logical_root(s);
    roots.push(format!(
        "(({physical}) OR EXISTS (
           SELECT 1 FROM (SELECT {s}.pk AS pk) candidate
           CROSS JOIN session {s} ON {s}.pk IN ({descendants})
           WHERE {s}.pk<>candidate.pk AND {physical} AND {root}=candidate.pk))"
    ));
    roots
}

/// The inner row is a physical match; outer visibility also applies to its root.
fn merged_sessions(
    scope: &RowContext,
    from: &str,
    conditions: &[String],
    defaults: &[units::DefaultId],
    filtered: bool,
) -> Vec<String> {
    let selection = if filtered {
        // Keep the physical predicate's indexed access path (for example cwd)
        // before mapping its matches to roots.
        format!(
            "{}.pk IN (SELECT {} FROM {from} WHERE {})",
            scope.a.s,
            fields::logical_root(&scope.a.s),
            and_all(conditions)
        )
    } else {
        // With only defaults, every eligible root matches its own physical
        // row. Neither its descendants nor the complete archive need a scan.
        format!("{}.id = {}", scope.a.s, fields::logical_root_id(&scope.a.s))
    };
    let mut folded = vec![selection];
    folded.extend(
        defaults
            .iter()
            .filter(|id| {
                matches!(
                    id,
                    units::DefaultId::NotStub | units::DefaultId::SessionsVisible
                )
            })
            .map(|&id| units::default_sql(id, &scope.a)),
    );
    folded
}

/// What names a file: the parts of the key its calls are grouped by.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FileKey {
    Session,
    Path,
}

/// The one part of a file's key that decides a condition, if one does.
fn file_key(filter: &Filter) -> Option<FileKey> {
    match filter {
        Filter::Related { prefix, filter, .. }
            if prefix == "session" && matches!(***filter, Filter::Field(_)) =>
        {
            Some(FileKey::Session)
        }
        filter => own_file_key(filter),
    }
}

/// [`file_key`] of a condition without a related row in it, so that it reads
/// the same on a session as on its files.
fn own_file_key(filter: &Filter) -> Option<FileKey> {
    match filter {
        Filter::All(parts) | Filter::Any(parts) => {
            let mut keys = parts.iter().map(own_file_key);
            let first = keys.next()??;
            keys.all(|key| key == Some(first)).then_some(first)
        }
        Filter::Not(inner) => own_file_key(inner),
        Filter::Session { .. } | Filter::SessionUrl { .. } => Some(FileKey::Session),
        Filter::SessionWord { word, .. } if matches!(word.as_str(), "latest" | "self") => {
            Some(FileKey::Session)
        }
        Filter::Field(field) => {
            let field = field.field.declaration();
            match (field.unit, field.name) {
                // A period is the file's own, not its session's.
                (Unit::Sessions, "since" | "until") => None,
                (Unit::Sessions, _) => Some(FileKey::Session),
                (Unit::Files, "path") => Some(FileKey::Path),
                _ => None,
            }
        }
        _ => None,
    }
}

fn projection_sql(ctes: &[String], select: &[String], from: &str) -> String {
    format!(
        "{}SELECT {} FROM {}",
        super::search::with(ctes),
        select.join(", "),
        from
    )
}

/// Compile only the fields of an accepted unit row. Its statement owns its
/// parameters and has no dependency on the selection, its names or its rank.
pub(crate) fn native_projection(
    unit: Unit,
    paths: &[String],
    columns: &[Column],
    options: &Options,
    asked: polylogue_query::asked::AskedFields,
) -> Result<(String, Vec<SqlValue>), QueryError> {
    let mut bindings = options.bindings();
    bindings.asked = asked;
    let mut compiler = Compiler::new("", options, &bindings);
    let scope = RowContext::plain(unit);
    let (pk, mut cols) = row_columns(unit, &scope.a, options.clock.now.as_millisecond());
    if options
        .fields
        .first()
        .is_some_and(|field| !field.starts_with('+'))
    {
        cols.clear();
    }
    for field in paths.iter().skip(cols.len()) {
        cols.push(compiler.output_field(&scope, field)?);
    }
    if unit == Unit::Sessions {
        for ((row, path), column) in cols.iter_mut().zip(paths).zip(columns) {
            if path == "logical_last_active" && column.name.eq_ignore_ascii_case("last_active") {
                if row.field == "last_active" {
                    *row = compiler.output_field(&scope, path)?;
                }
                if row.field == *path {
                    row.column.name.clone_from(&column.name);
                }
            }
        }
    }
    if cols.len() != paths.len()
        || columns.len() < cols.len()
        || cols
            .iter()
            .zip(paths)
            .zip(columns)
            .any(|((row, path), column)| row.field != *path || row.column != *column)
    {
        return Err(QueryError::Unavailable {
            reason: "the accepted native fields have changed".into(),
        });
    }
    let select = compiler.selected_columns(&scope, &pk, &cols);
    Ok((
        projection_sql(
            &compiler.ctes,
            &select,
            &units::spec(unit).keyed_from(&scope.a),
        ),
        compiler.params.take(),
    ))
}
