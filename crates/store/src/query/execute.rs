//! Executing the one compiled query and shaping declared public values.
use super::compile::{PageColumns, page_of};
use super::{ColKind, Program};
use crate::ResultExt as _;
use crate::search::{HitScope, SearchDriver, SnippetIndex, SnippetQuery};
use crate::selection::{sql_value, values};
use crate::{Reader, SqlValue, selection::SelectionError};
use serde_json::Value;

/// One transfer page, prepared independently of its population count.
pub struct QueryPage {
    pub rows: Vec<Value>,
    pub more: bool,
}
/// Exact counts keyed by the compiled query and the revisions it reads.
#[derive(Default)]
pub(crate) struct CountCache {
    entries: std::collections::VecDeque<(blake3::Hash, (u64, u64))>,
}

#[derive(Clone, Copy)]
pub enum QueryPopulation {
    Answer,
    MeasureSelection,
    MeasurePopulation,
}

impl Program {
    /// Resolve semantic ranking once, with the same notes for listings and parses.
    pub fn ranking(
        &mut self,
        reader: &Reader<'_>,
        near: Option<&crate::selection::NearFn<'_>>,
    ) -> Result<Option<std::sync::Arc<crate::vectors::Similarity>>, SelectionError> {
        let Some(request) = &self.near else {
            return Ok(None);
        };
        let result = match near {
            Some(near) => near(&request.text),
            None => Err(polylogue_model::Reason::EmbeddingsOff {}.into()),
        };
        reader.check()?;
        match result {
            Ok(similarity) => Ok(Some(similarity)),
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
                    return Err(crate::StoreError::Refused(reason).into());
                }
                let order = if request.text_ranked {
                    "rows are ranked by text relevance alone"
                } else {
                    "rows are ordered by time and unranked"
                };
                self.incomplete.push(format!("{reason}; {order}"));
                Ok(Some(std::sync::Arc::new(
                    crate::vectors::Similarity::unknown(),
                )))
            }
            Err(error) => Err(error.into()),
        }
    }
}

impl Reader<'_> {
    /// Ranking and calendar inputs are injected; this never chooses a provider.
    pub fn with_query_context<T, E>(
        &self,
        program: &Program,
        near: Option<&crate::selection::NearFn<'_>>,
        run: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<SelectionError>,
    {
        self.with_clock(&program.clock, || {
            if let Some(request) = &program.near {
                let near = near.ok_or_else(|| {
                    E::from(SelectionError::from(crate::StoreError::from(
                        polylogue_model::Reason::EmbeddingsOff {},
                    )))
                })?;
                let similarity =
                    near(&request.text).map_err(|error| E::from(SelectionError::from(error)))?;
                crate::read::limit::ReadLimit::set_stage("similarity");
                let params = crate::selection::values(&program.params);
                // A selection larger than its best texts are likely to
                // reach is ranked from those texts; a smaller one has each
                // of its texts scored.
                let best_texts = match &program.statements {
                    super::compile::Statements::Keyed(rows) => match &rows.similar {
                        Some(plan) => self
                            .query(
                                &format!(
                                    "SELECT 1 FROM ({}) LIMIT 1 OFFSET {}",
                                    plan.selected,
                                    best_texts_from()
                                ),
                                &params,
                            )
                            .map_err(|error| E::from(SelectionError::from(error)))?
                            .first()
                            .map(|_| plan),
                        None => None,
                    },
                    _ => None,
                };
                let driven = match best_texts {
                    Some(plan) => self
                        .prepare_best_texts(&similarity, &plan.selected_texts, &params)
                        .map_err(|error| E::from(SelectionError::from(error)))?,
                    None => false,
                };
                if !driven {
                    self.rank_selection(&similarity, &program.statements.members(true), &params)
                        .map_err(|error| E::from(SelectionError::from(error)))?;
                }
                self.with_similarity(similarity, run)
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
        near: Option<&crate::selection::NearFn<'_>>,
        mut visit: impl FnMut(Value) -> Result<std::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<SelectionError>,
    {
        self.validate_selection(program).map_err(E::from)?;
        let scope = self.scope_token();
        self.with_query_context(program, near, || {
            self.visit_page(program, None, None, false, -1, |mut row| {
                scope.check().map_err(SelectionError::from)?;
                present(program, &mut row)?;
                visit(row)
            })?;
            scope.check().map_err(SelectionError::from).map_err(E::from)
        })
    }

    pub fn query_page(
        &self,
        program: &Program,
        after: Option<&[Value]>,
    ) -> Result<QueryPage, SelectionError> {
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
    ) -> Result<QueryPage, SelectionError> {
        self.validate_selection(program)?;
        if program.page_size == 0 {
            return Err(SelectionError::invalid(
                polylogue_model::Code::BadRequest,
                "page size must be positive",
            ));
        }
        self.with_clock(&program.clock, || {
            crate::read::limit::ReadLimit::set_stage("page");
            let mut rows = Vec::new();
            self.visit_page(
                program,
                after,
                served,
                false,
                i64::try_from(program.page_size.saturating_add(1)).unwrap_or(i64::MAX),
                |row| {
                    rows.push(row);
                    Ok::<_, SelectionError>(std::ops::ControlFlow::Continue(()))
                },
            )?;
            let more = rows.len() as u64 > program.page_size;
            rows.truncate(usize::try_from(program.page_size).unwrap_or(usize::MAX));
            Ok(QueryPage { rows, more })
        })
    }
    /// The page that ends just before the row whose order values are
    /// `before`: the rows a listing showed ahead of that row, in the
    /// listing's order. `more` says rows remain before the page.
    pub fn query_page_before(
        &self,
        program: &Program,
        before: &[Value],
    ) -> Result<QueryPage, SelectionError> {
        self.validate_selection(program)?;
        if program.page_size == 0 {
            return Err(SelectionError::invalid(
                polylogue_model::Code::BadRequest,
                "page size must be positive",
            ));
        }
        self.with_clock(&program.clock, || {
            crate::read::limit::ReadLimit::set_stage("page");
            let mut rows = Vec::new();
            self.visit_page(
                program,
                Some(before),
                None,
                true,
                i64::try_from(program.page_size.saturating_add(1)).unwrap_or(i64::MAX),
                |row| {
                    rows.push(row);
                    Ok::<_, SelectionError>(std::ops::ControlFlow::Continue(()))
                },
            )?;
            let more = rows.len() as u64 > program.page_size;
            rows.truncate(usize::try_from(program.page_size).unwrap_or(usize::MAX));
            // Read nearest first; a page lists its rows in the listing's order.
            rows.reverse();
            Ok(QueryPage { rows, more })
        })
    }

    /// Reuse the exact count for the same query and source revisions.
    /// Called after all page presentation, under the request's original bound.
    pub fn query_count(&self, program: &Program) -> Result<Option<(u64, u64)>, SelectionError> {
        let count = || self.count_at_position(program);
        let result = match self.limit() {
            Some(limit) => limit.scope(count),
            None => count(),
        };
        match result {
            Err(SelectionError::Store(crate::StoreError::ReadDeadlineExceeded)) => {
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
    pub fn counted_query(&self, program: &Program) -> Result<Option<u64>, SelectionError> {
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
    fn count_key(&self, program: &Program) -> Result<(blake3::Hash, String), SelectionError> {
        let mut position = self.read_position()?;
        let sql = program.statements.count(program.counts_near);
        // The compiler qualifies every reference to the query archive.
        // Recording a run only changes counts whose SQL reads that archive.
        if !sql.contains("queries.") {
            position.queries = 0;
        }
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
            ))
            .map_err(crate::StoreError::from)?,
        );
        Ok((key, sql))
    }

    fn count_at_position(&self, program: &Program) -> Result<(u64, u64), SelectionError> {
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
        let counted = self.with_clock(&program.clock, || {
            self.query_counts(&sql, &values(&program.params))
        })?;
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
        Ok(counted)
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
        E: From<SelectionError>,
    {
        // The statement numbers its parameters: the program's, one per
        // order key, then the limit. A position of another length would put
        // the limit in a key's place.
        if after.is_some_and(|after| after.len() != program.order.len()) {
            return Err(E::from(SelectionError::invalid(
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
        let mut params = values(&program.params);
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
        let page = program.statements.page(
            &program.order,
            program.params.len(),
            after.map(|after| super::compile::in_second_part(&program.order, after)),
            reverse,
            if row_at.is_some() {
                PageColumns::Order
            } else {
                PageColumns::All
            },
        );
        let result = match program.statements.hydrate(program.params.len()) {
            Some(hydrate) => {
                let search = match &program.statements {
                    super::compile::Statements::Keyed(rows) if plans => rows.search.as_ref(),
                    _ => None,
                };
                let driver = if limit != 0
                    && let Some(search) = search
                    && let Some(scope) = &search.scope
                {
                    self.search_driver(
                        &scope.blocks,
                        &values(&program.params),
                        search.index,
                        &search.expression,
                        scope.recent.is_some() && !reverse && limit > 0,
                    )
                    .map_err(SelectionError::from)
                    .map_err(E::from)?
                } else {
                    SearchDriver::Index
                };
                let page = match (driver, search.and_then(|search| search.scope.as_ref())) {
                    (SearchDriver::Scope, Some(scope)) => page_of(
                        &scope.by_scope,
                        &program.order,
                        program.params.len(),
                        after.map(|after| super::compile::in_second_part(&program.order, after)),
                        reverse,
                        PageColumns::All,
                    ),
                    _ => page,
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
                // A large selection ranked by similarity alone is read from
                // its best texts in every direction and for any number of
                // rows, so no page scores the whole selection.
                // A cut that starts past the selection's start is read from
                // its start: the rows before the cut are skipped.
                let skipped = match (program.window, after) {
                    (Some(window), None) => window.offset,
                    _ => 0,
                };
                let similar = match &program.statements {
                    super::compile::Statements::Keyed(rows)
                        if limit != 0
                            && search.is_none()
                            && (plans
                                || (program.window.is_none() && reverse)
                                || (!reverse && (after.is_none() || left.is_some()))) =>
                    {
                        rows.similar.as_ref()
                    }
                    _ => None,
                };
                let driven = match (similar, after) {
                    (Some(plan), Some(before)) if reverse => self
                        .similar_keys_before(program, plan, before, limit)
                        .map_err(E::from)?,
                    (Some(plan), _) if !reverse => {
                        let wanted = if limit < 0 {
                            i64::MAX
                        } else {
                            limit.saturating_add(skipped)
                        };
                        self.similar_keys(program, plan, after, wanted)
                            .map_err(E::from)?
                            .map(|mut keys| {
                                let skip = usize::try_from(skipped).unwrap_or(usize::MAX);
                                keys.drain(..skip.min(keys.len()));
                                keys
                            })
                    }
                    _ => None,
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
                } else if let Some(search) = selected {
                    let keys = if driver == SearchDriver::Recency {
                        self.recent_keys(program, search, after, limit)
                    } else {
                        self.ranked_keys(program, search, after, limit)
                    };
                    keys.map_err(StreamError::Selection).and_then(|keys| {
                        let mut keys = keys.into_iter();
                        loop {
                            let chunk = keys.by_ref().take(HYDRATE_BATCH).collect::<Vec<_>>();
                            if chunk.is_empty() {
                                break;
                            }
                            self.visit_hydrated(program, &hydrate, chunk, &mut visit)?;
                        }
                        Ok(())
                    })
                } else {
                    let mut keys = Vec::new();
                    // An open-ended visit reads its first rows in batches
                    // growing from one, so a visitor that stops early reads
                    // no row past the ones it saw.
                    let mut batch = if open_ended { 1 } else { HYDRATE_BATCH };
                    self.query_each(&page, &params, |key| {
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
                    .and_then(|()| self.visit_hydrated(program, &hydrate, keys, &mut visit))
                }
            }
            None => match row_at {
                None => self.query_each(&page, &params, |row| flow(visit(row))),
                Some(row_at) => self.query_each(&page, &params, |order| {
                    let mut row_params = values(&program.params);
                    row_params.extend(
                        program
                            .order
                            .iter()
                            .map(|key| sql_value(&order[&key.column])),
                    );
                    let row = self.query(&row_at, &row_params)?.pop().ok_or_else(|| {
                        StreamError::Selection(SelectionError::invalid(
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

    /// One candidate cursor stays open while bounded batches of row keys are tested.
    /// Only the requested page and the current batch live in Rust memory.
    fn recent_keys(
        &self,
        program: &Program,
        search: &super::compile::TextSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Vec<Value>, SelectionError> {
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
            let mut params = values(&program.params);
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

    /// Enlarge the ranked text prefix until no unseen score can enter this
    /// page. Each row's best score is chosen in SQL before the cursor applies,
    /// so weaker duplicate hits never bring back an earlier row.
    fn ranked_keys(
        &self,
        program: &Program,
        search: &super::compile::TextSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Vec<Value>, SelectionError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let page = page_of(
            &search.by_index,
            &program.order,
            program.params.len() + 1,
            after.map(|after| super::compile::in_second_part(&program.order, after)),
            false,
            PageColumns::All,
        );
        let has_more = format!(
            "SELECT 1 FROM ({}) LIMIT 1 OFFSET ?2",
            crate::search::matching_texts(search.index, "?1")
        );
        let mut prefix = limit.max(1);
        loop {
            let mut params = values(&program.params);
            params.push(SqlValue::Int(prefix));
            if let Some(after) = after {
                params.extend(after.iter().map(sql_value));
            }
            params.push(SqlValue::Int(limit));
            let rows = self.query(&page, &params)?;
            if prefix < 0 {
                return Ok(rows);
            }
            if let Some(last) = rows.last() {
                let Some(next_rank) = last["_next_rank"].as_f64() else {
                    return Ok(rows);
                };
                if rows.len() as u64 >= limit as u64
                    && last["_rank"].as_f64().is_some_and(|rank| next_rank > rank)
                {
                    return Ok(rows);
                }
            } else if self
                .query(
                    &has_more,
                    &[
                        SqlValue::Text(search.expression.clone()),
                        SqlValue::Int(prefix),
                    ],
                )?
                .is_empty()
            {
                return Ok(rows);
            }
            // Overflow selects the complete index, rather than imposing a
            // correctness limit on a large valid result.
            prefix = prefix.checked_mul(2).unwrap_or(-1);
        }
    }

    /// A page ranked by similarity alone, read from the best texts: the
    /// selected rows holding the best `n` texts, `n` doubling until the
    /// page is full and its last row ranks above every text left out, so
    /// no row it did not reach can come before it. `None` when the page
    /// was not prepared for it or every text was taken and the page is
    /// not full: rows without a similarity follow, which the keys read.
    fn similar_keys(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Option<Vec<Value>>, SelectionError> {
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
            let mut params = values(&program.params);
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
            n = before + (n - before).saturating_mul(2);
        }
    }

    /// The page that ends before `before`, nearest first, read from the
    /// best texts: the ranked rows above it are those holding a text that
    /// scores at least as well as it, and rows without a vector follow the
    /// last ranked row.
    fn similar_keys_before(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        before: &[Value],
        limit: i64,
    ) -> Result<Option<Vec<Value>>, SelectionError> {
        let Some(similarity) = crate::sql_functions::current_similarity() else {
            return Ok(None);
        };
        let Some(from) = similarity.driven_from() else {
            return Ok(None);
        };
        let check = || self.check();
        let unranked = super::compile::in_second_part(&program.order, before);
        let mut rows = if unranked {
            self.unranked_page(program, plan, Some(before), limit, true)?
        } else {
            Vec::new()
        };
        if rows.len() as i64 >= limit {
            return Ok(Some(rows));
        }
        // Every ranked row above `before`: before a row without a vector,
        // all of them, which every text reaches.
        let n = if unranked {
            similarity.records()
        } else {
            let rank = program
                .order
                .iter()
                .position(|key| key.column == "_rank")
                .and_then(|at| before.get(at)?.as_f64());
            match rank {
                Some(rank) => from.max(similarity.texts_scoring_at_least(-rank as f32, &check)?),
                None => similarity.records(),
            }
        };
        let best = similarity.best_texts(n, &check)?;
        let mut ids = crate::vectors::TextIds::default();
        self.extend_text_ids(&best.texts, &mut ids)?;
        let mut params = values(&program.params);
        params.push(ids.json());
        params.push(SqlValue::Null);
        let left = limit - rows.len() as i64;
        let ranked = if unranked {
            let page = page_of(
                &plan.by_texts,
                &program.order,
                program.params.len() + 2,
                None,
                false,
                PageColumns::All,
            );
            params.push(SqlValue::Int(-1));
            let mut all = self.query(&page, &params)?;
            let keep = all
                .len()
                .saturating_sub(usize::try_from(left).unwrap_or(usize::MAX));
            all.drain(..keep);
            all.reverse();
            all
        } else {
            let page = page_of(
                &plan.by_texts,
                &program.order,
                program.params.len() + 2,
                Some(false),
                true,
                PageColumns::All,
            );
            params.extend(before.iter().map(sql_value));
            params.push(SqlValue::Int(left));
            self.query(&page, &params)?
        };
        rows.extend(ranked);
        Ok(Some(rows))
    }

    /// The keys of the selected rows without a vector after `after`, in
    /// the answer's order, read without scoring a text.
    fn unranked_keys(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        after: Option<&[Value]>,
        limit: i64,
    ) -> Result<Vec<Value>, SelectionError> {
        self.unranked_page(program, plan, after, limit, false)
    }

    /// As [`Self::unranked_keys`], or before `after`, nearest first, when
    /// `reverse`.
    fn unranked_page(
        &self,
        program: &Program,
        plan: &super::compile::SimilarSearch,
        after: Option<&[Value]>,
        limit: i64,
        reverse: bool,
    ) -> Result<Vec<Value>, SelectionError> {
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
            reverse,
            PageColumns::All,
        );
        let mut params = values(&program.params);
        if let Some(after) = after {
            params.extend(after.iter().map(sql_value));
        }
        params.push(SqlValue::Int(limit));
        Ok(self.query(&page, &params)?)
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
            StreamError::Selection(SelectionError::invalid(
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
        let mut params = values(&program.params);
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
    pub fn query_rows(&self, program: &Program) -> Result<Vec<Value>, SelectionError> {
        self.validate_selection(program)?;
        let mut rows = Vec::new();
        self.with_clock(&program.clock, || {
            self.visit_page(program, None, None, false, -1, |row| {
                rows.push(row);
                Ok::<_, SelectionError>(std::ops::ControlFlow::Continue(()))
            })
        })?;
        Ok(rows)
    }
    /// Current columns of the accepted native population, in its original order.
    /// The keyed projection has no selection predicate to evaluate again.
    pub fn query_fixed_rows(
        &self,
        program: &Program,
        references: &[polylogue_model::Reference],
    ) -> Result<Vec<Value>, SelectionError> {
        self.validate_selection(program)?;
        let hydrate = program
            .statements
            .hydrate(program.params.len())
            .ok_or_else(|| {
                SelectionError::invalid(
                    polylogue_model::Code::Internal,
                    "a derived relation cannot hydrate native rows",
                )
            })?;
        let mut keys = Vec::with_capacity(references.len());
        for reference in references {
            let mut params = Vec::new();
            let sql = super::references::membership(program.unit, reference, &mut |value| {
                params.push(SqlValue::Text(value));
                format!("?{}", params.len())
            })
            .ok_or_else(|| {
                SelectionError::invalid(
                    polylogue_model::Code::BadRequest,
                    "reference has no identity in the saved result's unit",
                )
            })?;
            let rows = self.query(&format!("SELECT pk AS _pk FROM ({sql})"), &params)?;
            let [key] = rows.as_slice() else {
                return Err(SelectionError::invalid(
                    polylogue_model::Code::Conflict,
                    "a saved result's reference no longer names one row",
                ));
            };
            keys.push(key.clone());
        }
        let mut rows = Vec::new();
        match self.with_clock(&program.clock, || {
            self.visit_hydrated(program, &hydrate, keys, &mut |row| {
                rows.push(row);
                Ok::<_, SelectionError>(std::ops::ControlFlow::Continue(()))
            })
        }) {
            Ok(()) | Err(StreamError::Stop) => {}
            Err(StreamError::Selection(error) | StreamError::Consumer(error)) => return Err(error),
        }
        Ok(rows)
    }

    pub fn query_keys(
        &self,
        program: &Program,
        population: QueryPopulation,
    ) -> Result<Vec<i64>, SelectionError> {
        self.validate_selection(program)?;
        let sql = match population {
            QueryPopulation::Answer => program.statements.members(program.counts_near),
            QueryPopulation::MeasureSelection => format!(
                "SELECT _pk FROM ({})",
                program
                    .measure
                    .as_ref()
                    .ok_or_else(|| SelectionError::invalid(
                        polylogue_model::Code::BadRequest,
                        "query has no measure selection"
                    ))?
                    .selection_sql
            ),
            QueryPopulation::MeasurePopulation => program
                .measure
                .as_ref()
                .ok_or_else(|| {
                    SelectionError::invalid(
                        polylogue_model::Code::BadRequest,
                        "query has no measure population",
                    )
                })?
                .population_sql
                .clone(),
        };
        let mut keys = Vec::new();
        self.with_clock(&program.clock, || {
            self.query_each(&sql, &values(&program.params), |row| {
                if let Some(key) = row["_pk"].as_i64() {
                    keys.push(key);
                }
                Ok::<(), SelectionError>(())
            })
        })?;
        Ok(keys)
    }
}

/// One snippet per row when the query has positive text terms, ranked or
/// not (an `OR` of words selects without ranking).
pub fn snippets(
    reader: &Reader<'_>,
    program: &Program,
    rows: &mut [Value],
) -> Result<(), SelectionError> {
    let queries = [SnippetIndex::Prose, SnippetIndex::Output]
        .into_iter()
        .filter(|&index| {
            program
                .snippet_terms
                .iter()
                .any(|terms| terms.fts(index).is_some())
        })
        .map(|index| SnippetQuery {
            index,
            terms: &program.snippet_terms,
        })
        .collect::<Vec<_>>();
    if queries.is_empty() {
        return Ok(());
    }
    let scope: fn(i64) -> HitScope = match program.unit {
        polylogue_query::ast::Unit::Sessions => HitScope::Session,
        polylogue_query::ast::Unit::Messages => HitScope::Message,
        _ => return Ok(()),
    };
    let reuse = match &program.statements {
        super::compile::Statements::Keyed(keyed) => keyed.search.as_ref().is_some_and(|search| {
            queries[0].index == search.index
                && queries[0].fts().as_deref() == Some(search.expression.as_str())
        }),
        _ => false,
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
                rows[index]["snippet"] = serde_json::to_value(snippet).unwrap_or(Value::Null);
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
            rows[index]["snippet"] = serde_json::to_value(snippet).unwrap_or(Value::Null);
        }
    }
    Ok(())
}

/// Each attachment's child rows, read for the whole page in one statement
/// per attachment.
pub fn attach(
    reader: &Reader<'_>,
    program: &Program,
    rows: &mut [Value],
) -> Result<(), SelectionError> {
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
            let mut params = values(&a.params);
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
                Ok::<_, SelectionError>(())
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
pub fn present(program: &Program, row: &mut Value) -> Result<(), SelectionError> {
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
    *row = Value::Object(output);
    Ok(())
}

/// Times leave as RFC 3339 in `zone` (the query's logical-day zone), with
/// its offset, so a person reads local clock times and a program still gets an
/// exact instant. A zero offset is written `Z`.
pub fn shape_value(
    kind: ColKind,
    zone: &jiff::tz::TimeZone,
    v: &mut Value,
) -> Result<(), SelectionError> {
    match kind {
        ColKind::Json => {
            if let Some(text) = v.as_str() {
                *v = serde_json::from_str(text).map_err(|_| {
                    SelectionError::invalid(
                        polylogue_model::Code::Store,
                        "invalid stored JSON value",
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
                    SelectionError::invalid(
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
                return Err(SelectionError::invalid(
                    polylogue_model::Code::Store,
                    "a stored selection must be an array of IDs",
                ));
            }
            *v = selection;
        }
        ColKind::Time => {
            if let Some(ms) = v.as_i64() {
                let time = polylogue_model::Timestamp::from_unix_ms(ms).ok_or_else(|| {
                    SelectionError::invalid(polylogue_model::Code::Store, "invalid stored time")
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
                return Err(SelectionError::invalid(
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
    program: &Program,
    params: &[SqlValue],
) -> Result<Vec<Explanation>, SelectionError> {
    reader.with_clock(&program.clock, || {
        let count = |sql: &str| -> Result<Option<u64>, SelectionError> {
            let counted = (|| {
                let rows = reader.query(sql, params)?;
                rows.first()
                    .and_then(|row| row["count(*)"].as_u64())
                    .ok_or_else(|| {
                        SelectionError::invalid(
                            polylogue_model::Code::Internal,
                            "an explanation count returned no count",
                        )
                    })
            })();
            match counted {
                Ok(count) => Ok(Some(count)),
                Err(SelectionError::Store(crate::StoreError::ReadDeadlineExceeded)) => {
                    reader.scope_token().check()?;
                    if let Some(limit) = reader.limit() {
                        limit.cancellation.check()?;
                    }
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        };
        let of = count(&program.why_of)?;
        // Each default first: the rows it keeps of the rows without it.
        let defaults = program.why_defaults.iter().map(|w| {
            Ok(Explanation {
                clause: w.clause.clone(),
                matches: match &w.matches_sql {
                    Some(sql) => count(sql)?,
                    None => of,
                },
                of: count(&w.sql)?,
            })
        });
        let clauses = program.why.iter().map(|w| {
            Ok(Explanation {
                clause: w.clause.clone(),
                matches: count(&w.sql)?,
                of,
            })
        });
        defaults.chain(clauses).collect()
    })
}

/// Most candidate keys one recency batch reads.
const CANDIDATE_BATCH: usize = 256;

/// A selection with more rows than this is ranked from its best texts.
const BEST_TEXTS_FROM: usize = 4096;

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
const HYDRATE_BATCH: usize = 256;

fn flow<E>(visited: Result<std::ops::ControlFlow<()>, E>) -> Result<(), StreamError<E>> {
    match visited {
        Ok(std::ops::ControlFlow::Continue(())) => Ok(()),
        Ok(std::ops::ControlFlow::Break(())) => Err(StreamError::Stop),
        Err(e) => Err(StreamError::Consumer(e)),
    }
}

enum StreamError<E> {
    Consumer(E),
    Selection(SelectionError),
    Stop,
}
impl<E> From<crate::StoreError> for StreamError<E> {
    fn from(error: crate::StoreError) -> Self {
        Self::Selection(error.into())
    }
}

/// Capture options that survive binding to the normal form. Transfer size and
/// current alias tables are deliberately outside the immutable execution input.
pub fn options_snapshot(
    options: &super::Options,
    why: bool,
    ranking_identity: Option<String>,
) -> Result<polylogue_model::query_objects::QueryExecutionOptions, SelectionError> {
    Ok(polylogue_model::query_objects::QueryExecutionOptions {
        fields: options.fields.clone(),
        self_session: options
            .self_session
            .as_deref()
            .map(polylogue_model::SessionId::parse)
            .transpose()
            .map_err(|error| {
                SelectionError::invalid(polylogue_model::Code::BadRequest, error.to_string())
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
        saved: Default::default(),
        fields: options.fields.clone(),
        saved_results: Default::default(),
        provider_catalog: None,
    }
}

/// Measure descriptors choose their transfer grain; Store alone changes the
/// executable relation and its total order.
pub fn prepare_measure(
    program: &mut Program,
    paging: Option<crate::measure::Paging>,
    options: &str,
    page_size: Option<u64>,
) -> Result<(), SelectionError> {
    let Some(measure) = &program.measure else {
        return Ok(());
    };
    // A measured selection is a derived relation: its sessions in order.
    let super::compile::Statements::Derived(derived) = &mut program.statements else {
        return Err(SelectionError::invalid(
            polylogue_model::Code::BadRequest,
            "a measured query reads a derived relation",
        ));
    };
    match paging {
        Some(crate::measure::Paging::Sessions) => {
            derived.rows = crate::measure::comparison::page_query(&derived.rows)
        }
        Some(crate::measure::Paging::Facets) => {
            *derived = super::compile::DerivedRows {
                rows: crate::measure::facets::query(
                    &measure.selection_sql,
                    &measure.population_sql,
                    options,
                )?,
                count: None,
                members: None,
            };
            program.counts_near = false;
            program.page_size = page_size.unwrap_or(100);
            program.order = vec![
                super::OrderKey {
                    column: "family".into(),
                    descending: false,
                    ..Default::default()
                },
                super::OrderKey {
                    column: "value".into(),
                    descending: false,
                    ..Default::default()
                },
            ];
        }
        Some(crate::measure::Paging::Responses) => {
            *derived = super::compile::DerivedRows {
                rows: crate::measure::responses_query(
                    &measure.selection_sql,
                    measure.since,
                    measure.until,
                    options,
                ),
                count: None,
                members: None,
            };
            program.counts_near = false;
            program.page_size = page_size.unwrap_or(50);
            program.order = ["time_order", "id"]
                .into_iter()
                .map(|column| super::OrderKey {
                    column: column.into(),
                    descending: false,
                    ..Default::default()
                })
                .collect();
        }
        None => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests;
