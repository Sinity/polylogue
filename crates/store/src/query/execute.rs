//! Executing the one compiled query and shaping declared public values.
use super::compile::{PageColumns, page_of};
use super::{ColKind, Explanations, Program};
use crate::ResultExt as _;
use crate::search::{HitScope, SearchDriver, SnippetIndex, SnippetQuery};
use crate::selection::sql_value;
use crate::{Reader, SqlValue, StoreError};
use serde_json::Value;

/// One transfer page, prepared independently of its population count.
pub struct QueryPage {
    pub rows: Vec<Value>,
    pub more: bool,
}

/// A chosen output block, valid only within the reader's snapshot.
#[derive(Clone, Copy)]
pub struct OutputBlock(pub(crate) i64);

impl QueryPage {
    /// Keep the source for each row so a fused list can defer cutting
    /// excerpts. Only a ranking of the identical expression is evidence.
    pub fn output_blocks(&self, program: &Program) -> Vec<Option<OutputBlock>> {
        let reuse = program.ranks_for(&SnippetQuery {
            index: SnippetIndex::Output,
            terms: &program.snippet_terms,
        });
        self.rows
            .iter()
            .map(|row| {
                row["_hit_block"]
                    .as_i64()
                    .filter(|_| reuse)
                    .map(OutputBlock)
            })
            .collect()
    }
}

/// Exact counts keyed by the compiled query and the revisions it reads.
#[derive(Default)]
pub(crate) struct CountCache {
    entries: std::collections::VecDeque<(blake3::Hash, (u64, u64))>,
}

impl Program {
    /// Whether a row's chosen block can supply a snippet without a second ranking.
    fn ranks_for(&self, query: &SnippetQuery<'_>) -> bool {
        self.statements.search.as_ref().is_some_and(|search| {
            query.index == search.index
                && query.fts().as_deref() == Some(search.expression.as_str())
        })
    }

    /// A composable membership subquery. Bind this program's parameters and
    /// execute in its selection context. A ranked window keeps the ranking
    /// that chose its members even if the consumer does not need their order.
    pub fn population_sql(&self) -> String {
        self.statements.members(self.counts_near)
    }

    fn broad_ranking(&self, reader: &Reader<'_>) -> Result<bool, StoreError> {
        let Some(plan) = &self.statements.similar else {
            return Ok(false);
        };
        Ok(!reader
            .query(
                &format!(
                    "SELECT 1 FROM ({}) LIMIT 1 OFFSET {}",
                    plan.selected,
                    best_texts_from()
                ),
                &self.params,
            )?
            .is_empty())
    }

    /// Resolve semantic ranking once, with the same notes for listings and
    /// parses. A `similar:` query without a provider is refused.
    pub fn ranking(
        &mut self,
        reader: &Reader<'_>,
        near: Option<&crate::selection::NearFn<'_>>,
    ) -> Result<(), StoreError> {
        let Some(request) = &self.near else {
            return Ok(());
        };
        let near = near.ok_or(polylogue_model::Reason::EmbeddingsOff {})?;
        let narrow = if self.statements.similar.is_some()
            && polylogue_query::selection::stored_seed(&request.text).is_some()
        {
            let broad = reader.with_clock(&self.clock, || self.broad_ranking(reader))?;
            self.best_texts = Some(broad);
            !broad
        } else {
            false
        };
        let result = near(&request.text, narrow);
        reader.check()?;
        self.similarity = Some(match result {
            Ok(similarity) => similarity,
            Err(crate::StoreError::Refused(
                reason @ (polylogue_model::Reason::EmbeddingsOff {}
                | polylogue_model::Reason::EmbeddingStore { .. }
                | polylogue_model::Reason::EmbeddingConfiguration { .. }
                | polylogue_model::Reason::NoVectors { .. }
                | polylogue_model::Reason::EmbeddingProvider { .. }
                | polylogue_model::Reason::EmbeddingLimit { .. }
                | polylogue_model::Reason::EmbeddingCallsOff {}),
            )) => {
                if matches!(reason, polylogue_model::Reason::EmbeddingsOff {})
                    && !request.text_ranked
                {
                    return Err(crate::StoreError::Refused(reason));
                }
                let order = if request.text_ranked {
                    "rows are ranked by text relevance alone"
                } else {
                    "rows are ordered by time and unranked"
                };
                self.incomplete.push(format!("{reason}; {order}"));
                std::sync::Arc::new(crate::vectors::Similarity::unknown())
            }
            Err(error) => return Err(error),
        });
        Ok(())
    }
}

impl Reader<'_> {
    /// Runs `run` under the program's clock and its resolved ranking.
    pub fn with_query_context<T, E>(
        &self,
        program: &Program,
        run: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<StoreError>,
    {
        self.with_clock(&program.clock, || {
            if program.near.is_some() {
                let similarity = program.similarity.clone().ok_or_else(|| {
                    E::from(StoreError::from(polylogue_model::Reason::EmbeddingsOff {}))
                })?;
                crate::read::limit::ReadLimit::set_stage("similarity");
                let params = &program.params;
                // A selection larger than its best texts are likely to
                // reach is ranked from those texts; a smaller one has each
                // of its texts scored.
                let broad = match program.best_texts {
                    Some(broad) => broad,
                    None => program.broad_ranking(self).map_err(E::from)?,
                };
                if broad && let Some(plan) = &program.statements.similar {
                    self.prepare_best_texts(&similarity, &plan.selected_texts, params)
                        .map_err(E::from)?;
                }
                self.with_similarity(Some(similarity), run)
            } else {
                run()
            }
        })
    }
    /// Execute and format one result row at a time. SQLite ordering work may
    /// precede delivery; a callback break stops further result decoding.
    pub fn visit_query_values<E>(
        &self,
        program: &Program,
        mut visit: impl FnMut(Value) -> Result<std::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StoreError>,
    {
        self.validate_selection(program).map_err(E::from)?;
        let scope = self.scope_token();
        self.with_query_context(program, || {
            self.visit_page(program, None, None, false, -1, |mut row| {
                scope.check()?;
                present(program, &mut row)?;
                visit(row)
            })?;
            scope.check().map_err(E::from)
        })
    }

    /// The rows a program selects, as references, each once and in order;
    /// `None` when it does not select rows of a unit.
    pub fn query_references(
        &self,
        program: &Program,
    ) -> Result<Option<Vec<polylogue_model::Reference>>, StoreError> {
        self.validate_selection(program)?;
        let mut seen = std::collections::HashSet::new();
        let mut found = Some(Vec::new());
        self.with_query_context(program, || {
            self.visit_page(program, None, None, false, -1, |row| {
                let Some(reference) = crate::selection::row_reference(program, &row) else {
                    found = None;
                    return Ok(std::ops::ControlFlow::Break(()));
                };
                if let Some(found) = &mut found
                    && seen.insert(reference.to_string())
                {
                    found.push(reference);
                }
                Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
            })
            .map(drop)
        })?;
        Ok(found)
    }

    pub fn query_page(
        &self,
        program: &Program,
        after: Option<&[Value]>,
    ) -> Result<QueryPage, StoreError> {
        self.query_page_at(program, after, None)
    }

    /// The page after the row whose order values are `after`, `served`
    /// being the rows the answer gave before it when that is known: a cut
    /// answer (`| first N`) then reads on from its ranked plans too.
    pub fn query_page_at(
        &self,
        program: &Program,
        after: Option<&[Value]>,
        served: Option<u64>,
    ) -> Result<QueryPage, StoreError> {
        self.page_beside(program, after, served, false)
    }

    /// The page that ends just before the row whose order values are
    /// `before`: the rows a listing showed ahead of that row, in the
    /// listing's order. `more` says rows remain before the page.
    pub fn query_page_before(
        &self,
        program: &Program,
        before: &[Value],
    ) -> Result<QueryPage, StoreError> {
        let mut page = self.page_beside(program, Some(before), None, true)?;
        // Read nearest first; a page lists its rows in the listing's order.
        page.rows.reverse();
        Ok(page)
    }

    fn page_beside(
        &self,
        program: &Program,
        at: Option<&[Value]>,
        served: Option<u64>,
        reverse: bool,
    ) -> Result<QueryPage, StoreError> {
        self.validate_selection(program)?;
        if program.page_size == 0 {
            return Err(StoreError::selection(
                polylogue_model::Code::BadRequest,
                "page size must be positive",
            ));
        }
        self.with_clock(&program.clock, || {
            crate::read::limit::ReadLimit::set_stage("page");
            let mut rows = Vec::new();
            self.visit_page(
                program,
                at,
                served,
                reverse,
                i64::try_from(program.page_size.saturating_add(1)).unwrap_or(i64::MAX),
                |row| {
                    rows.push(row);
                    Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
                },
            )?;
            let more = rows.len() as u64 > program.page_size;
            rows.truncate(usize::try_from(program.page_size).unwrap_or(usize::MAX));
            Ok(QueryPage { rows, more })
        })
    }

    /// The rows of a session listing that sort before `before` and whose
    /// sessions changed after index commit `index` or whose authored
    /// annotations (a title, say) changed after authored commit `authored`:
    /// a continuation read on from `before` cannot show them, because their
    /// order values may have moved them there after the first page. A
    /// logical row counts when any of its member sessions changed. Only the
    /// changed sessions are tested against the cursor. `None` when the rows
    /// are not sessions of the listing's own unit, whose change is not
    /// recorded per row.
    pub fn moved_before(
        &self,
        program: &Program,
        before: &[Value],
        index: i64,
        authored: i64,
    ) -> Result<Option<Vec<Value>>, StoreError> {
        if program.unit != polylogue_query::ast::Unit::Sessions
            || !matches!(program.row_kind, super::RowKind::UnitRows { .. })
        {
            return Ok(None);
        }
        if before.len() != program.order.len() {
            return Err(StoreError::selection(
                polylogue_model::Code::InvalidQuery,
                "selection order position has the wrong arity",
            ));
        }
        self.validate_selection(program)?;
        let Some(hydrate) = program.statements.hydrate(program.params.len()) else {
            return Ok(None);
        };
        self.with_clock(&program.clock, || {
            crate::read::limit::ReadLimit::set_stage("moved rows");
            let changed = self.changed_session_keys(index, authored)?;
            let mut moved = Vec::new();
            if changed.is_empty() {
                return Ok(Some(moved));
            }
            // The changed keys are bound first after the query's own
            // parameters, then the cursor's order values and the limit.
            let base = program.params.len();
            let source = format!(
                "SELECT k.* FROM ({}) k WHERE k._pk IN (SELECT value FROM json_each(?{}))",
                program.statements.selected,
                base + 1
            );
            let page = page_of(
                &source,
                &program.order,
                base + 1,
                Some(super::compile::in_second_part(&program.order, before)),
                true,
                PageColumns::All,
            );
            let mut params = program.params.clone();
            params.push(SqlValue::Text(
                Value::Array(changed.into_iter().map(Value::from).collect()).to_string(),
            ));
            params.extend(before.iter().map(sql_value));
            params.push(SqlValue::Int(-1));
            let mut keys = Vec::new();
            self.query_each(&page, &params, |key| {
                keys.push(key);
                Ok::<_, StoreError>(())
            })?;
            let result = self.visit_hydrated(program, &hydrate, keys, &mut |row| {
                moved.push(row);
                Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
            });
            match result {
                Ok(()) | Err(StreamError::Stop) => {}
                Err(StreamError::Consumer(error) | StreamError::Selection(error)) => {
                    return Err(error);
                }
            }
            // Read nearest first; list them in the listing's order.
            moved.reverse();
            Ok(Some(moved))
        })
    }

    /// The row keys of the sessions, and of their logical roots, that
    /// changed after index commit `index`, or that an annotation written
    /// after authored commit `authored` is about: one in a family that
    /// gained a revision, or that a later annotation revises or withdraws.
    fn changed_session_keys(
        &self,
        index: i64,
        authored: i64,
    ) -> Result<std::collections::BTreeSet<i64>, StoreError> {
        let conn = self.conn()?;
        let mut families = std::collections::BTreeSet::new();
        {
            let mut statement = conn.prepare_cached(
                "SELECT a.root, l.role, l.ref FROM authored.annotation a \
                 LEFT JOIN authored.annotation_link l ON l.annotation = a.id \
                 AND l.role IN ('revises', 'withdraws') \
                 WHERE a.commit_number > ?1",
            )?;
            let rows = statement.query_map([authored], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(2)?))
            })?;
            for row in rows {
                let (root, target) = row?;
                families.insert(root);
                if let Some(polylogue_model::Reference::Annotation(target)) =
                    target.and_then(|target| polylogue_model::Reference::parse(&target).ok())
                {
                    families.insert(target.root);
                }
            }
        }
        // Seek every change by commit or by session ID. Constructing a
        // reference for each session forces even an empty delta to scan.
        let targets = super::fields::exact_session_ids(
            "SELECT l.ref FROM json_each(?2) f
             JOIN authored.annotation a ON a.root = f.value
             JOIN authored.annotation_link l ON l.annotation = a.id AND l.role = 'about'",
        );
        let root = super::fields::logical_root("s");
        let mut statement = conn.prepare_cached(&format!(
            "SELECT s.pk, {root} FROM session s
             WHERE s.commit_number > ?1 OR s.live_commit_number > ?1
             OR s.summary_commit_number > ?1 OR s.id IN ({targets})"
        ))?;
        let families = Value::Array(families.into_iter().map(Value::from).collect()).to_string();
        let rows = statement.query_map(rusqlite::params![index, families], |row| {
            Ok([row.get::<_, Option<i64>>(0)?, row.get::<_, Option<i64>>(1)?])
        })?;
        let mut changed = std::collections::BTreeSet::new();
        for row in rows {
            changed.extend(row?.into_iter().flatten());
        }
        Ok(changed)
    }

    /// Reuse the exact count for the same query and source revisions.
    /// Called after all page presentation, under the request's original bound.
    pub fn query_count(&self, program: &Program) -> Result<Option<(u64, u64)>, StoreError> {
        let count = || self.count_at_position(program);
        let result = match self.limit() {
            Some(limit) => limit.scope(count),
            None => count(),
        };
        match result {
            Err(crate::StoreError::ReadDeadlineExceeded) => {
                self.scope_token().check()?;
                if let Some(limit) = self.limit() {
                    limit.cancellation.check()?;
                }
                Ok(None)
            }
            Ok(counts) => {
                self.scope_token().check()?;
                Ok(Some(counts))
            }
            Err(error) => Err(error),
        }
    }

    /// The exact count of the query's rows when this position's count is
    /// already known, from a listing that counted it; `None` when counting
    /// would mean running the count. A reader that only states the count
    /// asks here and says unknown otherwise.
    pub fn counted_query(&self, program: &Program) -> Result<Option<u64>, StoreError> {
        let (key, _) = self.count_key(program)?;
        Ok(self
            .count_cache()
            .lock()
            .or_internal("count cache lock poisoned")?
            .entries
            .iter()
            .find(|(entry, _)| *entry == key)
            .map(|(_, (count, _))| *count))
    }

    /// What identifies a count: the statement, its values, and everything
    /// it reads. The statement is returned with it.
    fn count_key(&self, program: &Program) -> Result<(blake3::Hash, String), StoreError> {
        let mut position = self.read_position()?;
        let sql = program.statements.count(program.counts_near);
        // Recording a run only changes the counts that read that archive.
        if !program.reads.queries {
            position.queries = 0;
        }
        let search = if program.reads.postings {
            self.search_position()?
        } else {
            None
        };
        // The compiler resolves the current time into SQL or bound values.
        // Calendar functions also consult the logical day at execution.
        let key = blake3::hash(
            &serde_json::to_vec(&(
                &sql,
                &program.params,
                program.clock.day.wire(),
                &program.near,
                &program.incomplete,
                crate::sql_functions::similarity_count_inputs(),
                self.index_identity()?,
                position,
                search,
            ))
            .map_err(crate::StoreError::from)?,
        );
        Ok((key, sql))
    }

    fn count_at_position(&self, program: &Program) -> Result<(u64, u64), StoreError> {
        let (key, sql) = self.count_key(program)?;
        if let Some((_, count)) = self
            .count_cache()
            .lock()
            .or_internal("count cache lock poisoned")?
            .entries
            .iter()
            .find(|(entry, _)| *entry == key)
        {
            return Ok(*count);
        }
        crate::read::limit::ReadLimit::set_stage("count");
        crate::fault::check("query.count", &sql)?;
        let counted =
            self.with_clock(&program.clock, || self.query_counts(&sql, &program.params))?;
        self.keep_count(key, counted)?;
        Ok(counted)
    }

    /// Keeps the exact count already established by a page, as
    /// [`Self::query_count`] would have found it, for
    /// [`Self::counted_query`]. The program ranks nothing by similarity.
    pub fn page_counted(&self, program: &Program, count: u64) -> Result<(), StoreError> {
        let (key, _) = self.count_key(program)?;
        self.keep_count(key, (count, 0))
    }

    fn keep_count(&self, key: blake3::Hash, counted: (u64, u64)) -> Result<(), StoreError> {
        let mut cache = self
            .count_cache()
            .lock()
            .or_internal("count cache lock poisoned")?;
        if !cache.entries.iter().any(|(entry, _)| *entry == key) {
            if cache.entries.len() == 64 {
                cache.entries.pop_front();
            }
            cache.entries.push_back((key, counted));
        }
        Ok(())
    }

    /// Visit the rows of one page in order: at most `limit` rows (all for
    /// -1) after the row whose order values are `after`, or before it when
    /// `reverse`. A unit's rows are read key first: the page's keys in
    /// order, then the columns of those keys only, so no row off the page
    /// is read beyond its key. A derived relation's page holds its rows;
    /// read in reverse, it sorts only order values and reads each row at
    /// its own.
    pub(crate) fn visit_page<E>(
        &self,
        program: &Program,
        after: Option<&[Value]>,
        served: Option<u64>,
        reverse: bool,
        limit: i64,
        mut visit: impl FnMut(Value) -> Result<std::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StoreError>,
    {
        // The statement numbers its parameters: the program's, one per
        // order key, then the limit. A position of another length would put
        // the limit in a key's place.
        if after.is_some_and(|after| after.len() != program.order.len()) {
            return Err(E::from(StoreError::selection(
                polylogue_model::Code::InvalidQuery,
                "selection order position has the wrong arity",
            )));
        }
        // A cut answer never yields more than its window holds. Its keys
        // select only the window's rows; the search plans read the uncut
        // selection, so they serve a window from the selection's start, or
        // after a row when the rows the window gave before it (`served`)
        // say how many it has left.
        let left = match (after, served) {
            (None, _) => Some(0),
            (Some(_), served) => served,
        }
        .map(|served| {
            let served = i64::try_from(served).unwrap_or(i64::MAX);
            program
                .window
                .and_then(|window| window.count)
                .map(|count| count.saturating_sub(served))
        });
        let count = match left {
            Some(left) => left,
            None => program.window.and_then(|window| window.count),
        };
        // A visit that asked for no limit may stop at any row.
        let open_ended = limit < 0;
        let limit = match count {
            Some(count) if limit < 0 || limit > count => count,
            _ => limit,
        };
        let plans = program
            .window
            .is_none_or(|window| window.offset == 0 && left.is_some() && !reverse);
        let mut params = program.params.clone();
        if let Some(after) = after {
            params.extend(after.iter().map(sql_value));
        }
        params.push(SqlValue::Int(limit));
        let row_at = reverse
            .then(|| {
                program
                    .statements
                    .row_at(&program.order, program.params.len())
            })
            .flatten();
        let second = after.map(|after| super::compile::in_second_part(&program.order, after));
        let columns = if row_at.is_some() {
            PageColumns::Order
        } else {
            PageColumns::All
        };
        let page = || {
            program.statements.page(
                &program.order,
                program.params.len(),
                second,
                reverse,
                columns,
            )
        };
        let result = match program.statements.hydrate(program.params.len()) {
            Some(hydrate) => {
                let search = program.statements.search.as_ref().filter(|_| plans);
                let mut prefix = limit;
                let mut proven = None;
                let driver = if limit != 0
                    && let Some(search) = search
                    && let Some(scope) = &search.scope
                {
                    self.search_driver(
                        &scope.units,
                        &program.params,
                        search.index,
                        &search.expression,
                        scope.recent.is_some() && !reverse && limit > 0,
                        || {
                            // A single output text can expand to arbitrarily
                            // many blocks. Only prose has one hit per block.
                            if search.index == SnippetIndex::Prose
                                && !reverse
                                && after.is_none()
                                && limit > 0
                                && scope.recent.is_none()
                            {
                                proven =
                                    self.ranked_prefix(program, search, after, limit, &mut prefix)?;
                            }
                            Ok(proven.is_some())
                        },
                    )
                    .map_err(E::from)?
                } else {
                    SearchDriver::Index
                };
                let selected = search.filter(|search| {
                    driver == SearchDriver::Recency
                        || (driver == SearchDriver::Index
                            && !reverse
                            && limit >= 0
                            && search
                                .scope
                                .as_ref()
                                .is_none_or(|scope| scope.recent.is_none()))
                });
                // A large selection ranked by similarity alone reads a
                // page forward from its best texts, a cut too while the rows
                // it has left are known.
                let similar = program
                    .statements
                    .similar
                    .as_ref()
                    .filter(|_| plans && !reverse && limit > 0 && search.is_none());
                let driven = if let Some(plan) = similar {
                    self.similar_keys(program, plan, after, limit)
                        .map_err(E::from)?
                } else if let Some(search) = selected {
                    if driver == SearchDriver::Recency {
                        Some(
                            self.recent_keys(program, search, after, limit)
                                .map_err(E::from)?,
                        )
                    } else {
                        while proven.is_none() {
                            proven = self
                                .ranked_prefix(program, search, after, limit, &mut prefix)
                                .map_err(E::from)?;
                        }
                        proven
                    }
                } else {
                    None
                };
                if let Some(keys) = driven {
                    let mut keys = keys.into_iter();
                    loop {
                        let chunk = keys.by_ref().take(HYDRATE_BATCH).collect::<Vec<_>>();
                        if chunk.is_empty() {
                            break Ok(());
                        }
                        if let Err(error) =
                            self.visit_hydrated(program, &hydrate, chunk, &mut visit)
                        {
                            break Err(error);
                        }
                    }
                } else {
                    let source = match (driver, search.and_then(|search| search.scope.as_ref())) {
                        (SearchDriver::Scope, Some(scope)) => {
                            Some(std::borrow::Cow::Borrowed(scope.by_scope.as_str()))
                        }
                        _ => self
                            .few_candidates(program)
                            .map_err(E::from)?
                            .map(std::borrow::Cow::Owned),
                    };
                    let page = match source {
                        Some(source) => page_of(
                            &source,
                            &program.order,
                            program.params.len(),
                            second,
                            reverse,
                            PageColumns::All,
                        ),
                        None => page(),
                    };
                    let mut keys = Vec::new();
                    // An open-ended visit reads its first rows in batches
                    // growing from one, so a visitor that stops early reads
                    // no row past the ones it saw.
                    let mut batch = if open_ended { 1 } else { HYDRATE_BATCH };
                    let mut population = None;
                    self.query_each(&page, &params, |mut key| {
                        if let Some(count) = key
                            .as_object_mut()
                            .and_then(|row| row.remove("_population"))
                        {
                            population = count.as_u64();
                        }
                        keys.push(key);
                        if keys.len() < batch {
                            return Ok(());
                        }
                        batch = (batch * 2).min(HYDRATE_BATCH);
                        self.visit_hydrated(
                            program,
                            &hydrate,
                            std::mem::take(&mut keys),
                            &mut visit,
                        )
                    })
                    .and_then(|()| {
                        // A cut changes which rows the count describes.
                        if let Some(count) = population
                            && program.window.is_none()
                            && !program.counts_near
                        {
                            self.page_counted(program, count)
                                .map_err(StreamError::Selection)?;
                        }
                        self.visit_hydrated(program, &hydrate, keys, &mut visit)
                    })
                }
            }
            None => match row_at {
                None => self.query_each(&page(), &params, |row| flow(visit(row))),
                Some(row_at) => self.query_each(&page(), &params, |order| {
                    let mut row_params = program.params.clone();
                    row_params.extend(
                        program
                            .order
                            .iter()
                            .map(|key| sql_value(&order[&key.column])),
                    );
                    let row = self.query(&row_at, &row_params)?.pop().ok_or_else(|| {
                        StreamError::Selection(StoreError::selection(
                            polylogue_model::Code::StaleCursor,
                            "the selected row position is unavailable",
                        ))
                    })?;
                    flow(visit(row))
                }),
            },
        };
        match result {
            Ok(()) | Err(StreamError::Stop) => Ok(()),
            Err(StreamError::Consumer(e)) => Err(e),
            Err(StreamError::Selection(e)) => Err(E::from(e)),
        }
    }

    /// One small posting set suffices: the selected keys still have to
    /// pass all the exact predicates, including the other indexed fields.
    fn few_candidates(&self, program: &Program) -> Result<Option<String>, StoreError> {
        for candidates in &program.statements.candidates {
            let probe = format!(
                "SELECT 1, ?{} FROM ({}) LIMIT 1 OFFSET {}",
                // Every bound parameter needs a place up to the last.
                program.params.len(),
                candidates.named,
                FEW_CANDIDATES
            );
            if self.query(&probe, &program.params)?.is_empty() {
                return Ok(Some(candidates.keys(&program.order, program.window)));
            }
        }
        Ok(None)
    }

    /// One candidate cursor stays open while bounded batches of row keys are tested.
    /// Only the requested page and the current batch live in Rust memory.
    fn recent_keys(
        &self,
        program: &Program,
        search: &super::compile::TextSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Vec<Value>, StoreError> {
        let recent = search
            .scope
            .as_ref()
            .and_then(|scope| scope.recent.as_ref())
            .expect("recency candidate keys");
        let base = program.params.len();
        let paged = |source: &str, params: usize| {
            page_of(
                source,
                &program.order,
                params,
                after.map(|after| super::compile::in_second_part(&program.order, after)),
                false,
                PageColumns::All,
            )
        };
        let inputs = |batch: Option<String>, limit: i64| {
            let mut params = program.params.clone();
            params.extend(batch.map(SqlValue::Text));
            if let Some(after) = after {
                params.extend(after.iter().map(sql_value));
            }
            params.push(SqlValue::Int(limit));
            params
        };
        let candidates = paged(&recent.candidates, base);
        let batch_page = paged(&recent.batch, base + 1);
        let conn = self.conn()?;
        let mut statement = conn
            .prepare_cached(&candidates)
            .map_err(crate::StoreError::from)?;
        for (i, value) in inputs(None, -1).iter().enumerate() {
            statement
                .raw_bind_parameter(i + 1, value)
                .map_err(crate::StoreError::from)?;
        }
        let mut candidates = statement.raw_query();
        let mut rows = Vec::new();
        let mut batch_size = limit.clamp(1, CANDIDATE_BATCH as i64) as usize;
        loop {
            let mut batch = Vec::new();
            let mut exhausted = false;
            for _ in 0..batch_size {
                let Some(row) = candidates.next().map_err(crate::StoreError::from)? else {
                    exhausted = true;
                    break;
                };
                batch.push(row.get::<_, i64>("_pk").map_err(crate::StoreError::from)?);
            }
            if batch.is_empty() {
                break;
            }
            let batch = serde_json::to_string(&batch).expect("row keys serialize");
            let remaining = limit - rows.len() as i64;
            let matched = self.query(&batch_page, &inputs(Some(batch), remaining))?;
            let found = !matched.is_empty();
            rows.extend(matched);
            if rows.len() as i64 >= limit || exhausted {
                break;
            }
            batch_size = if found {
                (limit - rows.len() as i64).clamp(1, CANDIDATE_BATCH as i64) as usize
            } else {
                (batch_size * 2).min(CANDIDATE_BATCH)
            };
        }
        Ok(rows)
    }

    /// Return a proven page, or enlarge the prefix for another attempt at this
    /// page. Each row's best score is chosen in SQL before the cursor applies,
    /// so weaker duplicate hits never bring back an earlier row.
    fn ranked_prefix(
        &self,
        program: &Program,
        search: &super::compile::TextSearch,
        after: Option<&[Value]>,
        limit: i64,
        next: &mut i64,
    ) -> Result<Option<Vec<Value>>, StoreError> {
        if limit == 0 {
            return Ok(Some(Vec::new()));
        }
        let page = page_of(
            &search.by_index,
            &program.order,
            program.params.len() + 1,
            after.map(|after| super::compile::in_second_part(&program.order, after)),
            false,
            PageColumns::All,
        );
        let prefix = *next;
        let mut params = program.params.clone();
        params.push(SqlValue::Int(prefix));
        if let Some(after) = after {
            params.extend(after.iter().map(sql_value));
        }
        params.push(SqlValue::Int(limit));
        let rows = self.query(&page, &params)?;
        if prefix < 0 {
            return Ok(Some(rows));
        }
        if let Some(last) = rows.last() {
            let Some(next_rank) = last["_next_rank"].as_f64() else {
                return Ok(Some(rows));
            };
            if rows.len() as u64 >= limit as u64
                && last["_rank"].as_f64().is_some_and(|rank| {
                    next_rank > rank || (rank == next_rank && last["_next_older"] == 1)
                })
            {
                return Ok(Some(rows));
            }
        } else {
            let mut inputs = program.params.clone();
            inputs.push(SqlValue::Int(prefix));
            if self.query(&search.more, &inputs)?.is_empty() {
                return Ok(Some(rows));
            }
        }
        // Each pass ranks every hit again, so the next prefix follows
        // from the share of this one the conditions kept. Overflow
        // selects the complete index, rather than imposing a
        // correctness limit on a large valid result.
        let short = limit / (rows.len() as i64).max(1);
        *next = prefix.checked_mul(short.clamp(4, 64)).unwrap_or(-1);
        Ok(None)
    }

    /// A page ranked by similarity alone, read from the best texts: the
    /// selected rows holding the best `n` texts, `n` doubling until the
    /// page is full and its last row ranks above every text left out, so
    /// no row it did not reach can come before it. Rows without a vector
    /// follow the last ranked row and are read by whether a text has one.
    /// `None` when the page was not prepared for it or the selection holds
    /// few of the best texts: the keys read it.
    fn similar_keys(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Option<Vec<Value>>, StoreError> {
        let Some(similarity) = crate::sql_functions::current_similarity() else {
            return Ok(None);
        };
        let Some(mut n) = similarity.driven_from() else {
            return Ok(None);
        };
        // Past the last ranked row only rows without a vector remain, which
        // no text reaches.
        if after.is_some_and(|after| super::compile::in_second_part(&program.order, after)) {
            return self.unranked_keys(program, plan, after, limit).map(Some);
        }
        let page = page_of(
            &plan.by_texts,
            &program.order,
            program.params.len() + 2,
            after.map(|after| super::compile::in_second_part(&program.order, after)),
            false,
            PageColumns::All,
        );
        let check = || self.check();
        // A continuation's rows begin where texts score below its last row.
        let before = match after.and_then(|after| {
            program
                .order
                .iter()
                .position(|key| key.column == "_rank")
                .and_then(|at| after.get(at)?.as_f64())
        }) {
            Some(rank) => similarity.texts_scoring_at_least(-rank as f32, &check)?,
            None => 0,
        };
        n += before;
        let mut ids = crate::vectors::TextIds::default();
        loop {
            self.check()?;
            let best = similarity.best_texts(n, &check)?;
            self.extend_text_ids(&best.texts, &mut ids)?;
            // Ranks are negated similarities, lower first.
            let next_rank = best.next.map(|score| -f64::from(score));
            let mut params = program.params.clone();
            params.push(ids.json());
            params.push(next_rank.map_or(SqlValue::Null, SqlValue::Real));
            if let Some(after) = after {
                params.extend(after.iter().map(sql_value));
            }
            params.push(SqlValue::Int(limit));
            let mut rows = self.query(&page, &params)?;
            let full = rows.len() as u64 >= limit as u64;
            let Some(next_rank) = next_rank else {
                // Every text is taken: these are the last ranked rows, and
                // the rows without a vector follow them.
                if !full {
                    // From the first of them: the cursor, if any, is a
                    // ranked row, and every unranked row follows it.
                    let rest = limit - rows.len() as i64;
                    rows.extend(self.unranked_keys(program, plan, None, rest)?);
                }
                return Ok(Some(rows));
            };
            if full
                && rows
                    .last()
                    .and_then(|last| last["_rank"].as_f64())
                    .is_some_and(|rank| rank < next_rank)
            {
                return Ok(Some(rows));
            }
            // Rows the best texts reach have become rare (the selection
            // holds few of these texts): the keys read the rest.
            if !full && rows.len().saturating_mul(crate::vectors::SPARSE) < n - before {
                return Ok(None);
            }
            n = before + (n - before).saturating_mul(2);
        }
    }

    /// The keys of the selected rows without a vector after `after`, in
    /// the answer's order, read without scoring a text.
    fn unranked_keys(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Vec<Value>, StoreError> {
        // Their rank is unknown, so they are ordered by the terms after it,
        // which lead with the time: the time index pages them.
        let skip = program
            .order
            .iter()
            .position(|key| key.column == "_rank")
            .map_or(0, |at| at + 1);
        // A ranked default order is the rank's part, then the unit's time
        // order: whether the time is known, the time, identity.
        let mut order = program.order[skip..].to_vec();
        if let Some(first) = order.first_mut() {
            first.partition = true;
        }
        let order = order.as_slice();
        let after = after.map(|after| &after[skip.min(after.len())..]);
        let page = page_of(
            &plan.unranked,
            order,
            program.params.len(),
            after.map(|after| super::compile::in_second_part(order, after)),
            false,
            PageColumns::All,
        );
        let mut params = program.params.clone();
        if let Some(after) = after {
            params.extend(after.iter().map(sql_value));
        }
        params.push(SqlValue::Int(limit));
        self.query(&page, &params)
    }

    /// The rows of `keys`, in their order, each with its key's order
    /// values, rank and similarity.
    fn visit_hydrated<E>(
        &self,
        program: &Program,
        hydrate: &str,
        keys: Vec<Value>,
        visit: &mut impl FnMut(Value) -> Result<std::ops::ControlFlow<()>, E>,
    ) -> Result<(), StreamError<E>> {
        if keys.is_empty() {
            return Ok(());
        }
        let missing = |what: &str| {
            StreamError::Selection(StoreError::selection(
                polylogue_model::Code::Store,
                format!("a selected row has no {what}"),
            ))
        };
        // A unit's key is an integer or, for changes, text: both are JSON
        // scalars, and json_each returns each with its SQL type.
        let pks = keys
            .iter()
            .map(|key| match &key["_pk"] {
                pk @ (Value::Number(_) | Value::String(_)) => Ok(pk.clone()),
                _ => Err(missing("key")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut params = program.params.clone();
        params.push(SqlValue::Text(Value::Array(pks.clone()).to_string()));
        let mut rows = std::collections::HashMap::with_capacity(pks.len());
        self.query_each(hydrate, &params, |row| {
            rows.insert(row["_pk"].to_string(), row);
            Ok::<_, StreamError<E>>(())
        })?;
        for (key, pk) in keys.into_iter().zip(pks) {
            let mut row = rows
                .get(&pk.to_string())
                .cloned()
                .ok_or_else(|| missing("columns"))?;
            if let Value::Object(key) = key {
                for (name, value) in key {
                    if name == "_rank" {
                        row["rank"] = value.clone();
                    }
                    row[name.as_str()] = value;
                }
            }
            flow(visit(row))?;
        }
        Ok(())
    }

    /// Every row of the answer in order, before presentation.
    #[cfg(any(test, feature = "fixture"))]
    pub fn query_rows(&self, program: &Program) -> Result<Vec<Value>, StoreError> {
        self.validate_selection(program)?;
        let mut rows = Vec::new();
        self.with_clock(&program.clock, || {
            self.visit_page(program, None, None, false, -1, |row| {
                rows.push(row);
                Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
            })
        })?;
        Ok(rows)
    }
    /// Visit the current native cells of accepted occurrences in order. Bind
    /// each exact identity into the projection itself, never a list of keys.
    pub fn visit_current_rows<E: From<StoreError>>(
        &self,
        unit: polylogue_query::ast::Unit,
        paths: &[String],
        columns: &[super::Column],
        options: &super::Options,
        references: &[polylogue_model::Reference],
        mut visit: impl FnMut(usize, Value, Vec<Value>) -> Result<std::ops::ControlFlow<()>, E>,
    ) -> Result<(), E> {
        let scope = self.scope_token();
        scope.check()?;
        let conn = self.conn()?;
        let asked = crate::annotations::fields::named_in(conn, &paths.join(" "))?;
        let (projection, mut values) =
            super::compile::native_projection(unit, paths, columns, options, asked)
                .map_err(StoreError::from)?;
        let parameter_count = values.len();
        self.with_clock(&options.clock, || {
            for (ordinal, reference) in references.iter().enumerate() {
                self.check()?;
                scope.check()?;
                values.truncate(parameter_count);
                let member = super::references::membership(unit, reference, &mut |value| {
                    values.push(SqlValue::Text(value));
                    format!("?{}", values.len())
                }).ok_or_else(|| StoreError::selection(polylogue_model::Code::BadRequest,
                    "reference has no identity in the saved result's unit"))?;
                let sql = format!("SELECT found.* FROM ({member}) selected CROSS JOIN ({projection}) found ON found._pk=selected.pk LIMIT 2");
                let mut rows = self.query(&sql, &values)?;
                if rows.len() != 1 {
                    return Err(E::from(StoreError::selection(polylogue_model::Code::Conflict,
                        "a saved result's reference no longer names one row")));
                }
                let mut row = rows.remove(0);
                let key = (0..super::units::spec(unit).identity.len())
                    .map(|index| row[format!("_identity{index}")].take()).collect();
                let mut output = serde_json::Map::new();
                for column in columns.iter().take(paths.len()) {
                    let mut value = row[&column.name].take();
                    shape_value(column.kind, options.clock.day.zone(), &mut value)?;
                    output.insert(column.name.clone(), value);
                }
                if visit(ordinal, Value::Object(output), key)?.is_break() {
                    break;
                }
            }
            scope.check().map_err(E::from)
        })
    }

    pub fn query_keys(&self, program: &Program) -> Result<Vec<i64>, StoreError> {
        self.validate_selection(program)?;
        let sql = program.population_sql();
        let mut keys = Vec::new();
        self.with_clock(&program.clock, || {
            self.query_each(&sql, &program.params, |row| {
                if let Some(key) = row["_pk"].as_i64() {
                    keys.push(key);
                }
                Ok::<(), StoreError>(())
            })
        })?;
        Ok(keys)
    }
}

impl Program {
    pub(crate) fn needs_enrichment(&self) -> bool {
        self.shape == super::Shape::Rows
            && (!self.snippet_terms.is_empty() || !self.attach.is_empty())
    }

    /// Whether the query's rows have a snippet beside their columns.
    pub fn gives_snippets(&self) -> bool {
        use polylogue_query::ast::Unit;
        self.shape == super::Shape::Rows
            && !self.snippet_terms.is_empty()
            && matches!(self.unit, Unit::Sessions | Unit::Messages)
    }
}

/// Attach the evidence of this page while its raw hit and parent keys exist.
pub fn enrich(
    reader: &Reader<'_>,
    program: &Program,
    rows: &mut [Value],
) -> crate::Result<PageHits> {
    if !program.needs_enrichment() {
        return Ok(PageHits::new());
    }
    let hits = snippets(reader, program, rows)?;
    attach(reader, program, rows)?;
    Ok(hits)
}

/// Native evidence by page index, independent of projected column names.
pub type PageHits = std::collections::BTreeMap<usize, polylogue_model::Reference>;

/// Each row's snippet, ranked or not (an `OR` of words selects without
/// ranking): from text holding the terms of every side the query combines,
/// else from the first side with a text of the row. A row with no such text
/// has a null snippet.
pub fn snippets(
    reader: &Reader<'_>,
    program: &Program,
    rows: &mut [Value],
) -> Result<PageHits, StoreError> {
    let mut hits = PageHits::new();
    if !program.gives_snippets() {
        return Ok(hits);
    }
    for row in rows.iter_mut().filter_map(Value::as_object_mut) {
        // A column the query names `snippet` keeps its value.
        row.entry("snippet").or_insert(Value::Null);
    }
    let scope: fn(i64) -> HitScope = match program.unit {
        polylogue_query::ast::Unit::Sessions => HitScope::Session,
        _ => HitScope::Message,
    };
    let sides = &program.snippet_terms;
    let alone = if sides.len() > 1 { sides.len() } else { 0 };
    let queries = std::iter::once(sides.as_slice())
        .chain(sides.chunks(1).take(alone))
        .flat_map(|terms| {
            [SnippetIndex::Prose, SnippetIndex::Output].map(|index| SnippetQuery { index, terms })
        })
        .filter(|query| query.fts().is_some())
        .collect::<Vec<_>>();
    if queries.is_empty() {
        return Ok(hits);
    }
    let reuse = program.ranks_for(&queries[0]);
    let mut supply = |row: &mut Value, index: usize, snippet: crate::search::Snippet| {
        if let Ok(message) = polylogue_model::MessageId::parse(&snippet.message) {
            let n = snippet.block;
            hits.insert(index, polylogue_model::Reference::Block { message, n });
        }
        row["snippet"] = serde_json::to_value(snippet).unwrap_or(Value::Null);
    };
    let mut supplied = vec![false; rows.len()];
    if reuse {
        let (indices, blocks): (Vec<_>, Vec<_>) = rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| row["_hit_block"].as_i64().map(|block| (index, block)))
            .unzip();
        for (index, snippet) in indices
            .into_iter()
            .zip(reader.snippets_from_blocks(&queries[0], &blocks)?)
        {
            if let Some(snippet) = snippet {
                supply(&mut rows[index], index, snippet);
                supplied[index] = true;
            }
        }
    }
    let (indices, scopes): (Vec<_>, Vec<_>) = rows
        .iter()
        .enumerate()
        .filter_map(|(index, row)| {
            if supplied[index] {
                None
            } else {
                row["_pk"].as_i64().map(|pk| (index, scope(pk)))
            }
        })
        .unzip();
    for (index, snippet) in indices.into_iter().zip(reader.snippets(&queries, &scopes)?) {
        if let Some(snippet) = snippet {
            supply(&mut rows[index], index, snippet);
        }
    }
    Ok(hits)
}

/// Each attachment's child rows, read for the whole page in one statement
/// per attachment.
pub fn attach(
    reader: &Reader<'_>,
    program: &Program,
    rows: &mut [Value],
) -> Result<(), StoreError> {
    if program.attach.is_empty() {
        return Ok(());
    }
    // A join can repeat a parent row; its children are read once and each
    // repeated row carries the same list.
    let mut parents: Vec<i64> = rows.iter().filter_map(|row| row["_pk"].as_i64()).collect();
    parents.sort_unstable();
    parents.dedup();
    reader.with_clock(&program.clock, || {
        for a in &program.attach {
            let mut children: std::collections::HashMap<i64, Vec<Value>> =
                std::collections::HashMap::with_capacity(parents.len());
            let mut params = a.params.clone();
            params.push(SqlValue::Text(Value::from(parents.clone()).to_string()));
            reader.query_each(&a.sql, &params, |mut child| {
                let parent = child["_parent"].as_i64();
                if let Value::Object(fields) = &mut child {
                    fields.remove("_parent");
                }
                for col in &a.columns {
                    shape_value(
                        col.kind,
                        program.clock.day.zone(),
                        &mut child[col.name.as_str()],
                    )?;
                }
                if let Some(parent) = parent {
                    children.entry(parent).or_default().push(child);
                }
                Ok::<_, StoreError>(())
            })?;
            for row in rows.iter_mut() {
                let Some(pk) = row["_pk"].as_i64() else {
                    continue;
                };
                row[a.name.as_str()] = Value::Array(children.get(&pk).cloned().unwrap_or_default());
            }
        }
        Ok(())
    })
}

/// Shape declared output columns and keep generated snippets.
pub fn present(program: &Program, row: &mut Value) -> Result<(), StoreError> {
    *row = project(program, row)?;
    Ok(())
}

/// Keep the raw row for cursor edges, logical coordinates and references.
pub fn project(program: &Program, row: &Value) -> Result<Value, StoreError> {
    let mut output = serde_json::Map::new();
    for col in &program.columns {
        let mut value = row[program.column_slot(&col.name)].clone();
        shape_value(col.kind, program.clock.day.zone(), &mut value)?;
        output.insert(col.name.clone(), value);
    }
    for attachment in &program.attach {
        output.insert(
            attachment.name.clone(),
            row[attachment.name.as_str()].clone(),
        );
    }
    if !program.snippet_terms.is_empty()
        && let Some(snippet) = row.get("snippet")
    {
        output.entry("snippet").or_insert_with(|| snippet.clone());
    }
    Ok(Value::Object(output))
}

/// Times leave as RFC 3339 in `zone` (the query's logical-day zone), with
/// its offset, so a person reads local clock times and a program still gets an
/// exact instant. A zero offset is written `Z`.
pub fn shape_value(
    kind: ColKind,
    zone: &jiff::tz::TimeZone,
    v: &mut Value,
) -> Result<(), StoreError> {
    match kind {
        ColKind::Json => {
            if let Some(text) = v.as_str() {
                *v = serde_json::from_str(text).map_err(|error| {
                    StoreError::selection(
                        polylogue_model::Code::Store,
                        format!("invalid stored JSON value: {error}"),
                    )
                })?;
            }
        }
        ColKind::Ids => {
            if v.is_null() {
                return Ok(());
            }
            let selection: Value = if let Some(text) = v.as_str() {
                serde_json::from_str(text).map_err(|e| {
                    StoreError::selection(
                        polylogue_model::Code::Store,
                        format!("invalid stored selection: {e}"),
                    )
                })?
            } else {
                v.take()
            };
            if selection.is_null() {
                *v = Value::Null;
                return Ok(());
            }
            if !selection.as_array().is_some_and(|ids| {
                ids.iter()
                    .all(|id| id.as_str().is_some_and(|id| !id.is_empty()))
            }) {
                return Err(StoreError::selection(
                    polylogue_model::Code::Store,
                    "a stored selection must be an array of IDs",
                ));
            }
            *v = selection;
        }
        ColKind::Time => {
            if let Some(ms) = v.as_i64() {
                let time = polylogue_model::Timestamp::from_unix_ms(ms).ok_or_else(|| {
                    StoreError::selection(polylogue_model::Code::Store, "invalid stored time")
                })?;
                *v = Value::String(polylogue_model::rfc3339_in(time, zone));
            }
        }
        ColKind::Bool => {
            if let Some(n) = v.as_i64() {
                *v = Value::Bool(n != 0);
            }
        }
        // Integer nano-USD leaves as exact decimal dollars.
        ColKind::Money => {
            if let Some(nusd) = v.as_i64() {
                *v = Value::Number(polylogue_model::money::usd_number(nusd));
            } else if !v.is_null() {
                return Err(StoreError::selection(
                    polylogue_model::Code::Store,
                    "a money value must be integer nano-USD",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// How many rows one clause of an empty query matches, of the rows its
/// unit has. A count the deadline stopped is unknown (`null`).
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct Explanation {
    pub clause: String,
    pub matches: Option<u64>,
    pub of: Option<u64>,
}

/// Each default with the rows it keeps of the rows without it, then each
/// top-level condition counted alone against the rows the defaults keep:
/// `repo:other → 0 of 5`. The counts are optional extras beside a page: one
/// the request's deadline stops is unknown, and the rest still run.
pub fn why(
    reader: &Reader<'_>,
    explanations: &Explanations,
) -> Result<Vec<Explanation>, StoreError> {
    let params = &explanations.params;
    reader.with_clock(&explanations.clock, || {
        let count = |sql: &str| -> Result<Option<u64>, StoreError> {
            let counted = (|| {
                let rows = reader.query(sql, params)?;
                rows.first()
                    .and_then(|row| row["count(*)"].as_u64())
                    .ok_or_else(|| {
                        StoreError::selection(
                            polylogue_model::Code::Internal,
                            "an explanation count returned no count",
                        )
                    })
            })();
            reader.by_deadline(counted)
        };
        let of = count(&explanations.of)?;
        // Each default first: the rows it keeps of the rows without it.
        let defaults = explanations.defaults.iter().map(|w| {
            Ok(Explanation {
                clause: w.clause.clone(),
                matches: match &w.matches_sql {
                    Some(sql) => count(sql)?,
                    None => of,
                },
                of: count(&w.sql)?,
            })
        });
        let clauses = explanations.clauses.iter().map(|w| {
            Ok(Explanation {
                clause: w.clause.clone(),
                matches: count(&w.sql)?,
                of,
            })
        });
        defaults.chain(clauses).collect()
    })
}

/// A top-level condition of an empty answer that alone emptied it: the
/// rows the other conditions keep without it, and for a time bound the
/// nearest bound that would match.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct Relaxation {
    /// The condition as written
    pub clause: String,
    /// Rows the other conditions keep without it
    pub matches: u64,
    /// For `since:`, the latest time among those rows; for `until:`, the earliest: the nearest bound that matches
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest: Option<String>,
}

/// For an empty answer, each top-level condition whose removal alone gives
/// rows. A count the deadline stops names nothing.
pub fn relaxations(
    reader: &Reader<'_>,
    explanations: &Explanations,
) -> Result<Vec<Relaxation>, StoreError> {
    let params = &explanations.params;
    reader.with_clock(&explanations.clock, || {
        let mut out = vec![];
        for clause in &explanations.clauses {
            let Some(sql) = &clause.without_sql else {
                continue;
            };
            let matches = match reader.query(sql, params) {
                Ok(rows) => rows.first().and_then(|row| row["count(*)"].as_u64()),
                Err(StoreError::ReadDeadlineExceeded) => {
                    reader.scope_token().check()?;
                    return Ok(out);
                }
                Err(error) => return Err(error),
            };
            let Some(matches) = matches.filter(|n| *n > 0) else {
                continue;
            };
            let nearest = match &clause.nearest_sql {
                Some(sql) => match reader.query(sql, params) {
                    Ok(rows) => match rows.first().map(|row| row["nearest"].clone()) {
                        Some(mut at) if !at.is_null() => {
                            shape_value(ColKind::Time, explanations.clock.day.zone(), &mut at)?;
                            at.as_str().map(str::to_owned)
                        }
                        _ => None,
                    },
                    Err(StoreError::ReadDeadlineExceeded) => None,
                    Err(error) => return Err(error),
                },
                None => None,
            };
            out.push(Relaxation {
                clause: clause.clause.clone(),
                matches,
                nearest,
            });
        }
        Ok(out)
    })
}

/// Most candidate keys one recency batch reads.
const CANDIDATE_BATCH: usize = 256;

/// A selection with more rows than this is ranked from its best texts.
const BEST_TEXTS_FROM: usize = 4096;

/// Up to this many candidate rows are read and sorted for one page.
const FEW_CANDIDATES: i64 = 4096;

fn best_texts_from() -> usize {
    #[cfg(test)]
    if let Some(rows) = BEST_TEXTS_FROM_IN_TEST.get() {
        return rows;
    }
    BEST_TEXTS_FROM
}

#[cfg(test)]
thread_local! {
    /// The size [`BEST_TEXTS_FROM`] takes in a test that runs both plans
    /// over one selection.
    pub(crate) static BEST_TEXTS_FROM_IN_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}
/// Rows read per statement while a key-first answer streams.
pub(crate) const HYDRATE_BATCH: usize = 256;

fn flow<E>(visited: Result<std::ops::ControlFlow<()>, E>) -> Result<(), StreamError<E>> {
    match visited {
        Ok(std::ops::ControlFlow::Continue(())) => Ok(()),
        Ok(std::ops::ControlFlow::Break(())) => Err(StreamError::Stop),
        Err(e) => Err(StreamError::Consumer(e)),
    }
}

enum StreamError<E> {
    Consumer(E),
    Selection(StoreError),
    Stop,
}
impl<E> From<crate::StoreError> for StreamError<E> {
    fn from(error: crate::StoreError) -> Self {
        Self::Selection(error)
    }
}

/// Capture options that survive binding to the normal form. Transfer size and
/// current alias tables are deliberately outside the immutable execution input.
pub fn options_snapshot(
    options: &super::Options,
    why: bool,
    ranking_identity: Option<String>,
) -> Result<polylogue_model::query_objects::QueryExecutionOptions, StoreError> {
    Ok(polylogue_model::query_objects::QueryExecutionOptions {
        fields: options.fields.clone(),
        self_session: options
            .self_session
            .as_deref()
            .map(polylogue_model::SessionId::parse)
            .transpose()
            .map_err(|error| {
                StoreError::selection(polylogue_model::Code::BadRequest, error.to_string())
            })?,
        here: options.here.clone(),
        seen_marks_of: options.seen_marks_of.clone(),
        embeddings: options.embeddings,
        why,
        ranking_identity,
        references: None,
    })
}

/// Lowering takes saved definitions and saved result schemas from the validated saved
/// Plan. It never needs current names, completion values or command vocabulary.
pub fn options_from_snapshot(
    options: &polylogue_model::query_objects::QueryExecutionOptions,
    clock: query_language::time::Clock,
    random_seed: u64,
    page_size: Option<u64>,
) -> super::Options {
    super::Options {
        clock,
        origins: vec![],
        page_size,
        random_seed: Some(random_seed),
        here: options.here.clone(),
        seen_marks_of: options.seen_marks_of.clone(),
        embeddings: options.embeddings,
        self_session: options.self_session.as_ref().map(ToString::to_string),
        fields: options.fields.clone(),
        conversation_session: None,
    }
}

#[cfg(test)]
mod tests;
