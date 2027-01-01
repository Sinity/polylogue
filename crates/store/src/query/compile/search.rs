//! The plans of a ranked text search (docs/search.md: The search leg):
//! the index drives, the non-text scope drives, or recency drives. Each is
//! its own statement over the same rows; the scope keeps every other
//! predicate of the bound filter and its original defaults.
use super::*;
use crate::query::fields::STRUCTURAL_KINDS;
use polylogue_query::filter::Filter;

/// Keep every predicate except the terms searched by the ranked leg.
fn without_ranked_terms(
    filter: &Filter,
    unit: Unit,
    ranked: polylogue_query::search::SnippetIndex,
) -> Option<Filter> {
    query_language::depth::deeper(|| match filter {
        Filter::All(all) => {
            let mut rest = all
                .iter()
                .filter_map(|part| without_ranked_terms(part, unit, ranked))
                .collect::<Vec<_>>();
            match rest.len() {
                0 => None,
                1 => rest.pop(),
                _ => Some(Filter::All(rest.into())),
            }
        }
        term if conditions::search_term(term, unit)
            .and_then(|(index, _)| conditions::snippet_index(index))
            == Some(ranked) =>
        {
            None
        }
        _ => Some(filter.clone()),
    })
}

/// The rows a ranked text search's non-text conditions select, from which
/// the scope and recency plans start.
pub(super) struct SearchScope {
    /// `{from} WHERE {condition}` selects the scope's rows, keyed by `key`.
    from: String,
    condition: String,
    key: String,
    /// The recency order's hidden order columns, when recency can drive.
    recent: Option<Vec<String>>,
}

/// How the scope plans read the scope's rows.
#[derive(Clone, Copy, PartialEq)]
enum ScopeRows<'a> {
    /// The planning probe: sessions one at a time, so deciding the plan
    /// never reads the whole scope before its first block.
    Probe,
    /// Every scope row.
    All,
    /// Only the batch of row keys bound as a JSON array at this parameter.
    Batch(&'a str),
}

impl Compiler<'_> {
    /// Narrows a ranked search of prose for messages by what the selection
    /// asks besides its words, where the hits themselves say it: when the
    /// message was, which sessions it may be in, and whether its session
    /// shows it. The conditions stay on the rows, so a condition left out
    /// here changes the cost and never the answer. Returns whether the hits
    /// alone are the selection's rows.
    pub(super) fn narrow_prose(
        &mut self,
        selection: &Selection,
        ranking: &mut ranking::TextRank,
        applied: &[(units::DefaultId, String)],
        only_these: bool,
        cx: LoweringContext<'_>,
    ) -> Result<bool, QueryError> {
        use units::DefaultId;
        if ranking.leg.prose.is_none() || selection.unit != Unit::Messages {
            return Ok(false);
        }
        let mut covered = only_these;
        let mut hits = RowContext::plain(Unit::Messages);
        hits.a.m = "prose_hit".into();
        let mut bounds = vec![];
        let mut on_sessions = vec![];
        let mut visible = vec![];
        for filter in selection.conjuncts() {
            match filter {
                Filter::Word(_) => {}
                Filter::Related { prefix, .. } if prefix == "session" => {
                    on_sessions.push(filter);
                }
                Filter::Field(field) if field.field.declaration().unit == Unit::Sessions => {
                    on_sessions.push(filter);
                }
                Filter::Field(field)
                    if matches!(field.field.declaration().name, "since" | "until") =>
                {
                    bounds.push(filter);
                }
                _ => covered = false,
            }
        }
        let mut on_hits = vec![];
        if !bounds.is_empty() {
            // A period without a known end counts from its start,
            // as an instant does, so its precision changes nothing.
            let window = self.lower_conjuncts(&bounds, &hits, cx.inner())?;
            on_hits.push(window.replace("prose_hit.at_precision", "'instant'"));
        }
        let holds = |id| applied.iter().any(|(default, _)| *default == id);
        if holds(DefaultId::NotDuplicate) && holds(DefaultId::OnActivePath) {
            on_hits.push("prose_hit.own=1".into());
        } else {
            covered = false;
        }
        for (id, sql) in applied {
            match id {
                DefaultId::NotDuplicate | DefaultId::OnActivePath => {}
                DefaultId::Visible => visible.push(sql.clone()),
                _ => covered = false,
            }
        }
        let in_sessions = |condition: &str| {
            format!(
                "prose_hit.session IN (SELECT {s}.pk FROM session {s} WHERE {condition})",
                s = hits.a.s
            )
        };
        if !on_sessions.is_empty() {
            let condition = self.lower_conjuncts(&on_sessions, &hits, cx.inner())?;
            on_hits.push(in_sessions(&condition));
        }
        let leg = &mut ranking.leg;
        if let Some((_, conditions)) = &mut leg.prose {
            for condition in on_hits {
                conditions.push_str(" AND ");
                conditions.push_str(&condition);
            }
        }
        self.ctes[leg.ctes.start] = format!(
            "{} AS MATERIALIZED ({})",
            leg.name,
            leg.hits("", true, None)
        );
        // Few sessions are hidden, and finding which reads them all: only a
        // count, which may read the hits alone, asks it of them.
        if !visible.is_empty() {
            leg.shown = format!(" AND {}", in_sessions(&and_all(&visible)));
        }
        if let Some(hits) = leg.matching.first().cloned() {
            debug_assert!(hits.starts_with(&leg.name));
            leg.matching[0] = format!(
                "{} AS MATERIALIZED ({})",
                leg.name,
                leg.hits(&leg.shown, false, None)
            );
        }
        Ok(covered)
    }

    /// The scope that can drive a ranked text search: the selection's
    /// conditions without the ranked words, and the recency order. `None`
    /// when the search cannot run scoped, or only the unit's defaults
    /// remain, which never narrow it.
    pub(super) fn search_scope(
        &mut self,
        selection: &Selection,
        scope: &RowContext,
        ranking: Option<&Ranking>,
        defaults: &[String],
        recent_order: Option<&[OrderTerm]>,
        measured: bool,
    ) -> Result<Option<SearchScope>, QueryError> {
        let Some(leg) = ranking
            .and_then(Ranking::leg)
            .filter(|leg| leg.scoped.is_some())
        else {
            return Ok(None);
        };
        let filter = selection
            .filter
            .as_ref()
            .filter(|_| selection.unit == scope.unit)
            .and_then(|filter| without_ranked_terms(filter, scope.unit, leg.index));
        if filter.is_none() && recent_order.is_none() {
            return Ok(None);
        }
        let mut conditions = defaults.to_vec();
        if let Some(filter) = filter {
            let cx = LoweringContext {
                site: ranking::FilterSite::SearchScope,
                ..LoweringContext::plain(measured)
            };
            conditions.push(self.lower(&filter, scope, cx)?);
        }
        Ok(Some(SearchScope {
            from: self.from(scope, ranking),
            condition: and_all(&conditions),
            key: scope.a.expand(units::spec(scope.unit).key),
            recent: recent_order.map(|order| hidden_order(order, "_o").0),
        }))
    }

    /// The statements that can read a ranked text search besides the whole
    /// ranking: `keys` renders one keys statement over a CTE list. Inputs
    /// a plan reads at execution bind at the parameter after this query's.
    pub(super) fn search_plans(
        &self,
        scope: &RowContext,
        leg: &ranking::FullTextPart,
        source: Option<&units::HitSource>,
        search_scope: Option<&SearchScope>,
        keys: impl Fn(&str, Option<&str>, Option<&str>) -> String,
    ) -> TextSearch {
        let input = format!("?{}", self.parameter_count() + 1);
        let mut indexed = self.ctes.clone();
        // Rank through one extra text so the page can prove its score
        // boundary without a second ranked scan.
        let prefix = format!("{}_prefix", leg.name);
        let with_boundary = format!("CASE WHEN {input}<0 THEN -1 ELSE {input}+1 END");
        let ranked = leg.hits("", true, Some(&with_boundary));
        let hit = leg.key();
        indexed[leg.ctes.start] = format!(
            "{prefix} AS MATERIALIZED ({ranked}), {} AS MATERIALIZED (\
             SELECT * FROM {prefix} ORDER BY rank,{hit} LIMIT {input})",
            leg.name,
        );
        let mut boundary = format!(
            "CASE WHEN {input}>=0 THEN (SELECT rank FROM {prefix} \
             ORDER BY rank,{hit} LIMIT 1 OFFSET {input}) END AS _next_rank"
        );
        if let Some(source) = source
            && leg.prose.is_some()
        {
            // The chosen hit supplies the tie time even for a parent session
            // matched through a child. Output texts have no single timestamp.
            boundary.push_str(&format!(
                ", CASE WHEN {input}>=0 THEN {} > (SELECT at FROM {prefix}
                 ORDER BY rank,{hit} LIMIT 1 OFFSET {input}) END AS _next_older",
                source.at
            ));
        }
        let by_index = keys(&with(&indexed), None, Some(&boundary));
        // Keep definitions referenced by conditions pushed into the postings.
        indexed.drain(leg.ctes.clone());
        TextSearch {
            index: leg.index,
            expression: leg.expression.clone(),
            by_index,
            // An empty filtered page has no row to carry the boundary.
            // We only need to know whether the prefix exhausted the hits.
            // Use the same postings before expansion, without scoring again.
            more: format!(
                "{}SELECT 1 FROM ({}) LIMIT 1 OFFSET {input}",
                with(&indexed),
                leg.hits("", false, None)
            ),
            scope: search_scope.map(|search_scope| {
                let scoped = |rows| self.scoped_ctes(scope, leg, search_scope, rows);
                ScopedSearch {
                    units: format!(
                        "{}SELECT * FROM {}_scope_{}",
                        with(&scoped(ScopeRows::Probe)),
                        leg.name,
                        if leg.prose.is_some() {
                            "units"
                        } else {
                            "blocks"
                        }
                    ),
                    by_scope: keys(&with(&scoped(ScopeRows::All)), None, None),
                    recent: search_scope.recent.as_ref().map(|hidden| RecentSearch {
                        candidates: format!(
                            "{}SELECT {} AS _pk,{} FROM {} WHERE {}",
                            with(&self.ctes),
                            search_scope.key,
                            hidden.join(", "),
                            search_scope.from,
                            search_scope.condition
                        ),
                        batch: keys(
                            &with(&scoped(ScopeRows::Batch(&input))),
                            Some(&format!(
                                "{} IN (SELECT value FROM json_each({input}))",
                                search_scope.key
                            )),
                            None,
                        ),
                    }),
                }
            }),
        }
    }

    /// The CTE list with the search reading the scope's blocks: the ranked
    /// texts are only those the scope's blocks hold. Prose hits name their
    /// message and session, so the scope's own are looked for among them.
    fn scoped_ctes(
        &self,
        scope: &RowContext,
        leg: &ranking::FullTextPart,
        search_scope: &SearchScope,
        rows: ScopeRows<'_>,
    ) -> Vec<String> {
        let SearchScope {
            from,
            condition,
            key,
            ..
        } = search_scope;
        let name = &leg.name;
        let scope_rows = format!("{name}_scope_rows");
        let scope_row_sql = match rows {
            ScopeRows::Batch(batch) => format!(
                "SELECT {key} AS pk FROM json_each({batch}) chosen CROSS JOIN {from} \
                 WHERE {key}=chosen.value AND {condition}"
            ),
            ScopeRows::Probe | ScopeRows::All => {
                format!("SELECT {key} AS pk FROM {from} WHERE {condition}")
            }
        };
        // The scope's sessions and the subagent sessions under them.
        let tree = || {
            // The probe adds scope rows one at a time: seeding every row
            // would read the full scope before its first block.
            let seeds = if rows == ScopeRows::Probe {
                format!(
                    "SELECT min(pk) FROM {scope_rows} UNION \
                         SELECT c.pk FROM tree t CROSS JOIN session p ON p.pk=t.pk \
                         CROSS JOIN session_link l ON l.parent_id=p.id AND l.kind IN ({STRUCTURAL_KINDS}) \
                         CROSS JOIN session c ON c.id=l.child_id UNION \
                         SELECT (SELECT min(pk) FROM {scope_rows} WHERE pk>t.pk) \
                         FROM tree t WHERE t.pk IS NOT NULL"
                )
            } else {
                format!(
                    "SELECT pk FROM {scope_rows} UNION \
                         SELECT c.pk FROM tree t CROSS JOIN session p ON p.pk=t.pk \
                         CROSS JOIN session_link l ON l.parent_id=p.id AND l.kind IN ({STRUCTURAL_KINDS}) \
                         CROSS JOIN session c ON c.id=l.child_id"
                )
            };
            format!("WITH RECURSIVE tree(pk) AS ({seeds})")
        };
        if leg.prose.is_some() {
            let units = format!("{name}_scope_units");
            let (column, unit_sql) = match scope.unit {
                Unit::Sessions => ("session", format!("{} SELECT pk FROM tree", tree())),
                _ => ("message", format!("SELECT pk FROM {scope_rows}")),
            };
            let among = format!(" AND prose_hit.{column} IN (SELECT pk FROM {units})");
            let mut ctes = self.ctes.clone();
            ctes[leg.ctes.start] =
                format!("{name} AS MATERIALIZED ({})", leg.hits(&among, true, None));
            ctes.push(format!(
                "{scope_rows} AS NOT MATERIALIZED ({scope_row_sql})"
            ));
            ctes.push(format!("{units} AS NOT MATERIALIZED ({unit_sql})"));
            return ctes;
        }
        let blocks = format!("{name}_scope_blocks");
        let candidates = leg.candidates();
        let kind = units::output_block("b");
        let eligible = match scope.unit {
            Unit::Sessions => {
                format!(
                    "{} SELECT b.pk AS block,b.text_id FROM tree t \
                     CROSS JOIN message m ON m.session_pk=t.pk \
                     CROSS JOIN block b ON b.message_pk=m.pk \
                     WHERE b.text_id IS NOT NULL AND {kind} AND {}",
                    tree(),
                    fields::own_messages("m", None)
                )
            }
            Unit::Messages => format!(
                "SELECT b.pk AS block,b.text_id FROM {scope_rows} o \
                 CROSS JOIN message m ON m.pk=o.pk \
                 CROSS JOIN block b ON b.message_pk=m.pk \
                 WHERE b.text_id IS NOT NULL AND {kind}"
            ),
            _ => unreachable!("scope-driven source units"),
        };
        let mut ctes = self.ctes[..leg.ctes.start].to_vec();
        ctes.push(format!(
            "{name} AS MATERIALIZED (WITH scoped_texts AS MATERIALIZED (\
               SELECT DISTINCT text_id FROM {candidates}) \
             SELECT text_id,rank FROM ({}))",
            crate::search::ranked_texts(
                &leg.parameter,
                &leg.expression,
                Some("scoped_texts"),
                None
            )
        ));
        ctes.extend(leg.scoped.iter().flatten().cloned());
        ctes.extend(self.ctes[leg.ctes.end..].iter().cloned());
        ctes.push(format!(
            "{scope_rows} AS NOT MATERIALIZED ({scope_row_sql})"
        ));
        ctes.push(format!("{blocks} AS NOT MATERIALIZED ({eligible})"));
        // Execution stores the blocks once and shares them with the text
        // probes and row selection.
        ctes.push(format!(
            "{candidates} AS MATERIALIZED (SELECT * FROM {blocks})"
        ));
        ctes
    }
}

/// A CTE list as the WITH clause that starts a statement.
pub(super) fn with(ctes: &[String]) -> String {
    if ctes.is_empty() {
        String::new()
    } else {
        format!("WITH {} ", ctes.join(", "))
    }
}

/// [`with`] where one of the CTEs reads itself.
pub(super) fn with_recursive(ctes: &[String]) -> String {
    format!("WITH RECURSIVE {} ", ctes.join(", "))
}
