//! Conditions lowered to SQL from their bound form ([`Filter`]): search
//! words, references, and each declared field compared by the stored form
//! binding gave its value.

use super::*;
use polylogue_query::filter::{FieldTest, Filter, SpecialCondition, Test, TimeTest};

/// The conditions of `group`, those of a group of the same kind (`inner`)
/// among them each on its own: parentheses do not separate them.
fn flatten<'b>(
    group: &'b [Filter],
    inner: fn(&Filter) -> Option<&[Filter]>,
    output: &mut Vec<&'b Filter>,
) {
    query_language::depth::deeper(|| {
        for filter in group {
            match inner(filter) {
                Some(group) => flatten(group, inner, output),
                None => output.push(filter),
            }
        }
    })
}
fn all_of(filter: &Filter) -> Option<&[Filter]> {
    match filter {
        Filter::All(all) => Some(all.as_slice()),
        _ => None,
    }
}
fn any_of(filter: &Filter) -> Option<&[Filter]> {
    match filter {
        Filter::Any(any) => Some(any.as_slice()),
        _ => None,
    }
}

/// A short range on either clock is enough to find the candidates. When
/// both sides are long, intersect just the keys before fetching session
/// rows. SQLite otherwise reads the whole older or newer side in time order.
/// The caller still applies both exact time tests to every candidate.
fn session_window_keys(alias: &str, since: i64, until: i64, longest: &str) -> String {
    // At most this many individual row lookups before reading the other
    // covering index is worth considering. The probes only visit index keys.
    const DIRECT: usize = 512;
    let active = format!(
        "SELECT pk FROM session INDEXED BY session_last_active WHERE last_active_at >= {since} - {longest}"
    );
    let started =
        format!("SELECT pk FROM session INDEXED BY session_started WHERE started_at < {until}");
    // The single-row choice drives both arms, so the unused range is never
    // visited. Unary + keeps the membership test from driving a rowid scan.
    format!(
        "{alias}.pk IN (
           WITH side(choice) AS MATERIALIZED (SELECT CASE
             WHEN NOT EXISTS({active} LIMIT 1 OFFSET {DIRECT}) THEN 'active'
             WHEN NOT EXISTS({started} LIMIT 1 OFFSET {DIRECT}) THEN 'started'
             ELSE 'both' END)
           SELECT pk FROM side CROSS JOIN ({active})
           WHERE choice <> 'started' AND (choice = 'active' OR +pk IN ({started}))
           UNION ALL
           SELECT pk FROM side CROSS JOIN ({started}) WHERE choice = 'started'
         )"
    )
}

/// The condition that session row `alias` has `id` as its `column` (`id`
/// or `native_id`), or with `prefix` an ID starting with it, written over
/// the indexed `id`: a native ID is the ID it forms under each of
/// `origins`. `bind` gives each value's parameter.
fn names_session(
    origins: &[String],
    alias: &str,
    column: &str,
    id: &str,
    prefix: bool,
    bind: &mut impl FnMut(String) -> String,
) -> String {
    // Every ID that starts with `start`: the IDs from it up to it followed
    // by the last character there is.
    let mut one = |column: &str, start: String| {
        if prefix {
            let end = format!("{start}\u{10FFFF}");
            format!(
                "({alias}.{column}>={} AND {alias}.{column}<{})",
                bind(start),
                bind(end)
            )
        } else {
            format!("{alias}.{column}={}", bind(start))
        }
    };
    if column == "native_id" && !origins.is_empty() {
        let each: Vec<String> = origins
            .iter()
            .map(|origin| one("id", format!("{origin}:{id}")))
            .collect();
        format!("({})", chain(&each, " OR "))
    } else {
        one(column, id.to_owned())
    }
}

impl<'a> Compiler<'a> {
    /// A bound condition over `scope`'s rows. At the selection's top level
    /// of the answer, the first text term over the search leg's index puts
    /// its ranking there.
    pub(super) fn lower(
        &mut self,
        filter: &Filter,
        scope: &RowContext,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        query_language::depth::deeper(|| {
            Ok(match filter {
                Filter::All(all) => {
                    let mut flat = vec![];
                    flatten(all, all_of, &mut flat);
                    self.lower_conjuncts(&flat, scope, cx)?
                }
                Filter::Any(any) => {
                    let mut flat = vec![];
                    flatten(any, any_of, &mut flat);
                    let parts = flat
                        .into_iter()
                        .map(|x| self.lower(x, scope, cx.inner()))
                        .collect::<Result<Vec<_>, _>>()?;
                    format!("({})", chain(&parts, " OR "))
                }
                Filter::Not(inner) => format!("NOT ({})", self.lower(inner, scope, cx.inner())?),
                Filter::Word(word) => self.text(
                    &[(word.text.clone(), word.phrase, word.span)],
                    scope,
                    Index::Prose,
                    cx,
                )?,
                Filter::SessionWord { word, span } => self.reference_word(word, scope, *span)?,
                Filter::Session { id, span } => self.session_ref(id, scope, *span)?,
                Filter::SessionUrl { url, span } => {
                    self.session_named(scope, *span, |c, id| c.declared_url(id, url))?
                }
                Filter::Kept { result, .. } => self.kept_rows(result, scope),
                Filter::Rows { reference, span } => {
                    self.reference_membership(reference, scope, *span)?
                }
                Filter::Related {
                    prefix,
                    target,
                    filter,
                    span,
                } => self.related(prefix, *target, filter, scope, *span, cx)?,
                Filter::Field(test) => self.field(test, scope, cx)?,
                Filter::Saved(relation) => self.saved_relation(relation, scope, cx)?,
                Filter::Exists { rows, span } => self.exists(rows, scope, *span, cx.inner())?,
                Filter::Count {
                    rows,
                    op,
                    count,
                    span,
                } => self.counted(rows, (*op, *count), scope, *span, cx.inner())?,
                Filter::In { field, query, span } => {
                    self.member_of(field, query, scope, *span, cx.inner())?
                }
                Filter::Sequence { steps, gaps, span } => {
                    self.seq(steps, gaps, scope, *span, cx.inner())?
                }
                Filter::Scalar { predicate, span } => {
                    self.scalar_predicate(predicate, span.start, &mut |compiler, name, at| {
                        compiler.expr(name, scope, at)
                    })?
                }
            })
        })
    }

    /// Conditions joined by AND. Search words among them must occur in the
    /// same prose block, and so must several `output:` or several `thinking:`
    /// terms: each index is searched once for all of its terms, so a common
    /// word never brings its own list of every text holding it. `since:`
    /// and `until:` on one stored time read it once.
    pub(super) fn lower_conjuncts(
        &mut self,
        flat: &[&Filter],
        scope: &RowContext,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let time_bounds = if scope.unit != Unit::ToolCalls {
            fields::time_window(scope.unit, true, &scope.a).filter(|lower| {
                fields::time_window(scope.unit, false, &scope.a)
                    .is_some_and(|upper| lower.at == upper.at)
            })
        } else {
            None
        };
        // Conditions through one single-valued relation (`session.`) test
        // the same related row: they are one conjunction there, so its
        // time window and search terms combine as they do on that row.
        let mut merged: Vec<Filter> = vec![];
        let mut conjuncts: Vec<&Filter> = vec![];
        let single = |prefix: &str| {
            units::spec(scope.unit)
                .relation(prefix)
                .is_some_and(|rel| !matches!(rel.via, Via::Exists { .. }))
        };
        let mut related: Vec<(&str, Unit, Span, Vec<Filter>)> = vec![];
        for filter in flat {
            match filter {
                Filter::Related {
                    prefix,
                    target,
                    filter,
                    span,
                } if single(prefix) => match related.iter_mut().find(|r| r.0 == prefix.as_str()) {
                    Some(group) => group.3.push((***filter).clone()),
                    None => {
                        related.push((prefix.as_str(), *target, *span, vec![(***filter).clone()]))
                    }
                },
                _ => {}
            }
        }
        for (prefix, target, span, filters) in &related {
            if filters.len() > 1 {
                merged.push(Filter::Related {
                    prefix: (*prefix).to_owned(),
                    target: *target,
                    filter: Box::new(Filter::All(filters.clone().into())).into(),
                    span: *span,
                });
            }
        }
        let mut placed = std::collections::HashSet::new();
        for &filter in flat {
            match filter {
                Filter::Related { prefix, .. } if single(prefix) => {
                    if !placed.insert(prefix.as_str()) {
                        continue;
                    }
                    match merged
                        .iter()
                        .find(|m| matches!(m, Filter::Related { prefix: p, .. } if p == prefix))
                    {
                        Some(group) => conjuncts.push(group),
                        None => conjuncts.push(filter),
                    }
                }
                _ => conjuncts.push(filter),
            }
        }
        // AND is commutative: field conditions are lowered in one order
        // whatever order they were written in, so every spelling of a
        // conjunction is one statement. Other conditions keep their places,
        // where a saved relation brings its unit's defaults.
        let simple = |filter: &Filter| {
            matches!(
                filter,
                Filter::Field(_)
                    | Filter::Related { .. }
                    | Filter::Session { .. }
                    | Filter::SessionUrl { .. }
            )
        };
        let places: Vec<usize> = (0..conjuncts.len())
            .filter(|&i| simple(conjuncts[i]))
            .collect();
        let mut fields: Vec<&Filter> = places.iter().map(|&i| conjuncts[i]).collect();
        fields.sort_by_cached_key(|filter| without_spans(&format!("{filter:?}")));
        for (place, filter) in places.into_iter().zip(fields) {
            conjuncts[place] = filter;
        }
        // `latest` beside other session conditions is the newest session that
        // also meets them.
        if scope.unit == Unit::Sessions
            && conjuncts.len() > 1
            && let Some(at) = conjuncts.iter().position(|x| {
                matches!(x, Filter::SessionWord { word, .. } if matches!(word.as_str(), "latest"))
            })
        {
            let rest = Filter::All(
                conjuncts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != at)
                    .map(|(_, x)| (*x).clone())
                    .collect(),
            );
            // The newest session is chosen among the others' rows, but its
            // top-level time bounds still bound what a measure reads.
            if cx.answer().is_some() {
                for x in &conjuncts {
                    if let Filter::Field(FieldTest {
                        field,
                        test: Test::Time(TimeTest::Within(at)),
                        ..
                    }) = x
                    {
                        let at = self.resolved(at);
                        self.measure_bound(field.declaration().name, &at);
                    }
                }
            }
            let inner = RowContext {
                unit: Unit::Sessions,
                a: self.fresh(),
            };
            let within = self.lower(&rest, &inner, cx.inner())?;
            return Ok(self.newest_session(&scope.a.s, &inner.a, Some(within)));
        }
        let bound = |x: &Filter, name: &str| match x {
            Filter::Field(FieldTest {
                field,
                test: Test::Time(TimeTest::Within(at)),
                ..
            }) if field.declaration().name == name => Some(at.clone()),
            _ => None,
        };
        // `since:` and `until:` together ask for overlap with one window,
        // whichever stored times they test (a session's last activity and
        // its start). An empty window overlaps nothing.
        let since = conjuncts
            .iter()
            .filter_map(|x| bound(x, "since"))
            .map(|at| self.resolved(&at).start())
            .max();
        let until = conjuncts
            .iter()
            .filter_map(|x| bound(x, "until"))
            .map(|at| self.resolved(&at).until_bound())
            .min();
        let window = since.zip(until);
        let combine_bounds = time_bounds.is_some() && window.is_some();
        let empty_window = window
            .filter(|(since, until)| time::ceil_ms(*since) >= time::ceil_ms(*until))
            .filter(|_| !combine_bounds);
        let mut parts = vec![];
        // A more selective field, a listing order or an enclosing NOT
        // should keep its own access path and three-valued semantics.
        if scope.unit == Unit::Sessions
            && cx.measured
            && cx.is_answer()
            && conjuncts.len() == 2
            && empty_window.is_none()
            && let Some((since, until)) = window
            && let Some(longest) =
                fields::time_window(scope.unit, true, &scope.a).and_then(|stored| stored.longest())
        {
            parts.push(session_window_keys(
                &scope.a.s,
                time::ceil_ms(since),
                time::ceil_ms(until),
                &longest,
            ));
        }
        let mut words = vec![];
        let mut output = vec![];
        let mut thinking = vec![];
        let enclosing = self.time_windowed;
        self.time_windowed |= since.is_some() || until.is_some();
        for x in conjuncts {
            if combine_bounds && (bound(x, "since").is_some() || bound(x, "until").is_some()) {
                continue;
            }
            if let Some((index, (text, quoted, span))) = search_term(x, scope.unit) {
                let terms = match index {
                    Index::Prose => &mut words,
                    Index::Output => &mut output,
                    Index::Thinking => &mut thinking,
                };
                terms.push((text.to_owned(), quoted, span));
            } else {
                let lowered = self.lower(x, scope, cx);
                self.time_windowed = enclosing || since.is_some() || until.is_some();
                parts.push(lowered?);
            }
        }
        self.time_windowed = enclosing;
        // False for a known time, unknown for a row without one.
        if let Some((since, until)) = empty_window
            && let Some(stored) = fields::time_window(scope.unit, true, &scope.a)
        {
            parts.push(self.time_test(
                &stored,
                time::TimePredicate::Overlap {
                    since: Some(since),
                    until: Some(until),
                },
                cx.requires_match(),
            ));
        }
        if let Some(stored) = time_bounds.filter(|_| combine_bounds) {
            parts.push(self.time_test(
                &stored,
                time::TimePredicate::Overlap { since, until },
                cx.requires_match(),
            ));
        }
        for (mut terms, index) in [
            (words, Index::Prose),
            (output, Index::Output),
            (thinking, Index::Thinking),
        ] {
            if !terms.is_empty() {
                // One search whatever order the terms were written in.
                terms.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
                parts.push(self.text(&terms, scope, index, cx)?);
            }
        }
        Ok(format!("({})", chain(&parts, " AND ")))
    }

    /// A full-text condition over one index. Terms ANDed together must all
    /// occur in the same indexed text. At the top level, the first
    /// term over the search leg's index ranks the rows.
    pub(super) fn text(
        &mut self,
        words: &[(String, bool, Span)],
        scope: &RowContext,
        index: Index,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let mut phrases = vec![];
        // A quoted phrase and a bare word with punctuation both search
        // their tokens in order.
        for (word, _, span) in words {
            let p = polylogue_model::text::fts_phrase(word);
            let Some(p) = p else {
                return Err(QueryError::Invalid {
                    message: format!(
                        "{word:?} has no letter or digit to search for; use command:\"…\" or input:\"…\" for punctuation"
                    ),
                    position: span.start,
                });
            };
            phrases.push(p);
        }
        let refuse = |unit: Unit| QueryError::Invalid {
            message: format!(
                "{} does not support a search word. For example, for tool calls use output:\"…\", command:\"…\" or input:\"…\"",
                unit.name()
            ),
            position: words[0].2.start,
        };
        let a = &scope.a;
        let rows = match units::spec(scope.unit).search {
            Search::Hits { rows, .. } => rows,
            Search::Substring(column) => {
                let mut parts = vec![];
                // A bare word is a fragment of the text; a quoted phrase
                // and a `word*` prefix keep their word boundaries, as the
                // full-text index would read them; a trailing `*` is a
                // prefix inside quotes too.
                for (w, quoted, _) in words {
                    let column = a.expand(column);
                    let prefix = w.ends_with('*');
                    parts.push(if *quoted || prefix {
                        let p =
                            self.text_param(w.strip_suffix('*').filter(|_| prefix).unwrap_or(w));
                        format!("pl_words({column}, {p}, {})", i32::from(prefix))
                    } else {
                        let p = self.text_param(w);
                        format!("instr(pl_key({column}), pl_key({p})) > 0")
                    });
                }
                return Ok(format!("({})", chain(&parts, " AND ")));
            }
            Search::None => return Err(refuse(scope.unit)),
        };
        let match_text = if phrases.len() > 1 {
            format!("({})", phrases.join(" AND "))
        } else {
            phrases.join(" AND ")
        };
        let snippet_index = snippet_index(index);
        // The first top-level term over the search leg's index ranks.
        let top = cx.answer().filter(|top| {
            snippet_index.is_some() && snippet_index == top.index && top.ranking.borrow().is_none()
        });
        let alternate_languages = (scope.unit == Unit::Messages && index == Index::Prose)
            .then_some(cx.alternates)
            .flatten();
        let rank = match (top, alternate_languages) {
            (None, _) => units::HitRank::None,
            (Some(_), Some(_)) => units::HitRank::Score,
            (Some(_), None) => units::HitRank::Source,
        };
        let plans = rank == units::HitRank::Source && top.is_some_and(|top| top.plans);
        let scoped = plans && matches!(scope.unit, Unit::Sessions | Unit::Messages);
        let parameter_start = self.parameter_count();
        let param = self.text_param(&match_text);
        let cte = format!("h{}", self.next_number());
        let candidates = format!("{cte}_scope_candidates");
        let hits = |scope| {
            rows(
                a,
                &units::Hits {
                    cte: &cte,
                    index,
                    rank,
                    scope,
                },
            )
        };
        let Some(hits_relation) = hits(None) else {
            self.params.borrow_mut().truncate(parameter_start);
            return Err(refuse(scope.unit));
        };
        let scoped_ctes = scoped
            .then(|| hits(Some(candidates.as_str())).map(|scoped| scoped.ctes))
            .flatten();
        // Thinking shares the text postings and differs in eligible block kinds.
        let text_index = snippet_index.unwrap_or(polylogue_query::search::SnippetIndex::Prose);
        let start = self.ctes.len();
        // Keep the compound FTS lookup separate from correlated predicates.
        // Flattening it into the call-or-result block test can include calls
        // with no matching output.
        let leg = ranking::FullTextPart {
            index: text_index,
            expression: match_text,
            parameter: param.clone(),
            name: cte.clone(),
            prose: units::Hits::prose(index, scope.unit)
                .map(|(kind, conditions)| (kind, conditions.to_owned())),
            ctes: start..start,
            shown: String::new(),
            matching: vec![],
            scoped: scoped_ctes,
        };
        let posting_matches = format!("{cte} AS MATERIALIZED ({})", leg.hits("", false, None));
        let mut matching = vec![];
        self.record_reads(|reads| {
            reads.postings = true;
            reads.output |= index == Index::Output;
            reads.ranks |= top.is_some();
        });
        if top.is_some() {
            matching.push(posting_matches);
            matching.extend(hits_relation.matching);
            self.ctes.push(format!(
                "{cte} AS MATERIALIZED ({})",
                leg.hits("", true, None)
            ));
        } else {
            self.ctes.push(posting_matches);
        }
        self.ctes.extend(hits_relation.ctes);
        let alternate = if let Some(languages) = alternate_languages {
            let alternates = format!("{cte}_alternates");
            let hits = |rank| {
                format!(
                    "{alternates} AS MATERIALIZED (SELECT vt.alternate,vt.position{rank} \
                 FROM alternate_fts JOIN alternate_text vt ON vt.rowid=alternate_fts.rowid \
                 WHERE alternate_fts MATCH {param})"
                )
            };
            if top.is_some() {
                matching.push(hits(""));
                self.ctes.push(hits(",bm25(alternate_fts) AS rank"));
            } else {
                self.ctes.push(hits(""));
            }
            let mut language = Vec::new();
            for lang in languages {
                language.push(self.text_param(lang));
            }
            let language = if language.is_empty() {
                String::new()
            } else {
                format!(" AND av.to_lang IN ({})", language.join(","))
            };
            let from = format!(
                "FROM {alternates} ah JOIN authored.alternate_part ap ON ap.alternate=ah.alternate AND ap.position=ah.position JOIN authored.alternate av ON av.id=ap.alternate WHERE {} AND {}{language}",
                crate::alternates::current_sql("av"),
                fields::message_alternate_match("av", "ap", &a.m)
            );
            Some((
                format!("EXISTS(SELECT 1 {from})"),
                format!("(SELECT min(ah.rank) {from})"),
            ))
        } else {
            None
        };
        if let Some(top) = top {
            let rank = hits_relation.rank.expect("a top-level text rank");
            *top.ranking.borrow_mut() = Some(ranking::TextRank {
                expression: match &alternate {
                    Some((_, alternate_rank)) => {
                        format!("min(coalesce({rank},1e30),coalesce({alternate_rank},1e30))")
                    }
                    None => rank,
                },
                source: hits_relation.source,
                leg: ranking::FullTextPart {
                    ctes: start..self.ctes.len(),
                    matching,
                    ..leg
                },
                plans,
            });
        }
        Ok(match alternate {
            Some((condition, _)) => format!("({} OR {condition})", hits_relation.condition),
            None => hits_relation.condition,
        })
    }

    /// A word that names something: `latest`, `self`, `here`, or any other
    /// word, read as a native session ID or unique prefix.
    pub(super) fn reference_word(
        &mut self,
        word: &str,
        scope: &RowContext,
        span: Span,
    ) -> Result<String, QueryError> {
        let s = self.session_alias(scope, span)?;
        Ok(match word {
            "latest" => {
                let inner = self.fresh();
                self.newest_session(&s, &inner, None)
            }
            "here" => {
                return super::custom_fields::here(
                    self,
                    &super::custom_fields::Call {
                        unit: scope.unit,
                        name: "here",
                        test: &Test::Special(SpecialCondition::One {
                            text: "here".into(),
                            quoted: false,
                        }),
                        scope,
                        span,
                        cx: LoweringContext::plain(false),
                    },
                    false,
                );
            }
            "self" => {
                let Some(me) = self.opts.self_session.clone() else {
                    return Err(QueryError::NotFound {
                        message: "`self` names the calling session, and this caller is not one"
                            .into(),
                    });
                };
                let p = self.text_param(&me);
                format!("{s}.id = {p}")
            }
            id => self.session_reference(&format!("{s}.id"), "native_id", id, true),
        })
    }

    /// `{outer}.pk` is the most recently active main session read through
    /// `inner` that meets `within`, never the calling session: an agent
    /// asking for the last session means the one before its own.
    fn newest_session(&mut self, outer: &str, inner: &Aliases, within: Option<String>) -> String {
        let n = &inner.s;
        let mut conditions = vec![
            format!(
                "{n}.kind = '{}'",
                polylogue_model::SessionKind::Main.as_str()
            ),
            format!("{n}.has_transcript = 1"),
        ];
        if let Some(me) = self.opts.self_session.clone() {
            conditions.push(format!("{n}.id <> {}", self.text_param(&me)));
        }
        // Alone, the newest session is the first match walking the activity
        // index backward (NULL times sort last), where a scan would read and
        // sort every session; other conditions keep their own access path.
        let from = match &within {
            None => format!("session {n} INDEXED BY session_last_active"),
            Some(_) => self.base_from(Unit::Sessions, inner),
        };
        conditions.extend(within);
        format!(
            "{outer}.pk = (SELECT {n}.pk FROM {from} WHERE {} \
             ORDER BY {n}.last_active_at DESC, {n}.id DESC LIMIT 1)",
            conditions.join(" AND ")
        )
    }

    /// `expr`, a session ID, is that of the one session whose `column`
    /// (`id` or `native_id`) is `id`, or else starts with it: the
    /// caller checks that at most one does before the query runs, so a
    /// prefix two sessions share is refused rather than answered with both,
    /// and that a `reference` names one. An ID that names no session
    /// compares with the empty string, which no ID is, so on a row that has
    /// the column the condition is false rather than unknown, and its
    /// negation holds.
    ///
    /// Both lookups read the index on session IDs: a prefix is a range of
    /// IDs, and a native ID is the ID it forms under each origin. Neither
    /// reads the session table through.
    pub(super) fn session_reference(
        &mut self,
        expr: &str,
        column: &str,
        id: &str,
        reference: bool,
    ) -> String {
        // `opts` outlives the compiler's own borrows.
        let origins: &[String] = &self.opts.origins;
        let mut params = vec![];
        let mut numbered = |value: String| {
            params.push(SqlValue::Text(value));
            format!("?{}", params.len())
        };
        let exact = names_session(origins, "s", column, id, false, &mut numbered);
        let prefix = names_session(origins, "s", column, id, true, &mut numbered);
        self.check_id(IdCheck {
            word: id.to_owned(),
            reference,
            sql: format!(
                "WITH exact AS MATERIALIZED (SELECT id FROM session s WHERE {exact}) \
                 SELECT id FROM exact UNION SELECT s.id \
                 FROM (SELECT 1 WHERE NOT EXISTS(SELECT 1 FROM exact)) missing \
                 CROSS JOIN session s WHERE {prefix} LIMIT 5"
            ),
            params,
        });
        // The check above refuses ambiguous and absent references. Resolve the
        // value once, with a short-circuited fallback, so a full ID remains
        // an indexed equality when it drives a scope.
        let mut bind = |value: String| self.text_param(&value);
        let exact = names_session(origins, "ns", column, id, false, &mut bind);
        let prefix = names_session(origins, "ns", column, id, true, &mut bind);
        format!(
            "{expr}=coalesce(\
             (SELECT ns.id FROM session ns WHERE {exact} LIMIT 1),\
             (SELECT ns.id FROM session ns WHERE {prefix} LIMIT 1),\
             '')"
        )
    }

    /// `origin:native-id` (or a unique prefix of it) as a session condition.
    pub(super) fn session_ref(
        &mut self,
        id: &str,
        scope: &RowContext,
        span: Span,
    ) -> Result<String, QueryError> {
        self.session_named(scope, span, |c, column| {
            c.session_reference(column, "id", id, true)
        })
    }

    /// Has the reader look for what a session reference names. A condition
    /// compiled again, to explain the answer, is one check.
    fn check_id(&mut self, check: IdCheck) {
        super::combine::join(&mut self.id_checks, &mut vec![check]);
    }

    /// `column` is the ID of the one session that states it has the page.
    /// The transcripts of a session's agents repeat its page, so they count
    /// only where no main session states it.
    fn declared_url(&mut self, column: &str, url: &str) -> String {
        let main = polylogue_model::SessionKind::Main.as_str();
        let of = |url: &str| {
            format!(
                "SELECT us.id FROM session_url u JOIN session us ON us.pk = u.session_pk \
                 WHERE u.url = {url} AND (us.kind = '{main}' OR NOT EXISTS(\
                 SELECT 1 FROM session_url mu JOIN session ms ON ms.pk = mu.session_pk \
                 WHERE mu.url = {url} AND ms.kind = '{main}'))"
            )
        };
        self.check_id(IdCheck {
            word: url.to_owned(),
            reference: true,
            sql: format!("{} LIMIT 5", of("?1")),
            params: vec![SqlValue::Text(url.to_owned())],
        });
        let url = self.text_param(url);
        format!("{column} = ({} LIMIT 1)", of(&url))
    }

    /// The rows of the one session that `named` gives a condition on the ID of.
    fn session_named(
        &mut self,
        scope: &RowContext,
        span: Span,
        named: impl FnOnce(&mut Self, &str) -> String,
    ) -> Result<String, QueryError> {
        let s = self.session_alias(scope, span)?;
        let key = if scope.unit == Unit::Sessions {
            format!("{s}.pk")
        } else {
            match units::spec(scope.unit).session_pk {
                "" | "NULL" => {
                    return Ok(named(self, &format!("{s}.id")));
                }
                template => scope.a.expand(template),
            }
        };
        // Resolve the reference once, so the row's own session key can use its index.
        let resolved = named(self, "rs.id");
        // One resolved session has at most one non-null key. For tool calls,
        // IS preserves a miss as false and lets SQLite prefer the session
        // index over the action index, whose common actions span the archive.
        let comparison = if scope.unit == Unit::ToolCalls {
            "IS"
        } else {
            "IN"
        };
        Ok(format!(
            "{key} {comparison} (SELECT rs.pk FROM session rs WHERE {resolved})"
        ))
    }

    /// The alias of the session a row of this unit belongs to.
    pub(super) fn session_alias(
        &self,
        scope: &RowContext,
        span: Span,
    ) -> Result<String, QueryError> {
        if scope.unit == Unit::Sessions || fields::has_session(scope.unit) {
            Ok(scope.a.s.clone())
        } else {
            Err(QueryError::Invalid {
                message: format!("{} rows do not belong to one session", scope.unit.name()),
                position: span.start,
            })
        }
    }

    /// The condition tying the rows of `child` to one row of `parent`:
    /// `key` is that row's key and `session` its session's key. A child
    /// declares the column naming its parent (`UnitSpec::parents`);
    /// otherwise the two relate through the session.
    pub(super) fn under_parent(
        &mut self,
        parent: Unit,
        child: &RowContext,
        key: &str,
        session: Result<String, QueryError>,
    ) -> Result<String, QueryError> {
        let spec = units::spec(child.unit);
        if let Some((_, column)) = spec.parents.iter().find(|(p, _)| *p == parent) {
            return Ok(format!("{} = {key}", child.a.expand(column)));
        }
        let s = session?;
        if fields::has_session(child.unit) {
            Ok(format!(
                "{} = {s}",
                child_session_column(child.unit, &child.a)
            ))
        } else {
            self.session_link(child, &format!("SELECT {s}"))
        }
    }

    /// The rows of a unit without a session alias that relate to the
    /// sessions `sessions` selects.
    pub(super) fn session_link(
        &mut self,
        scope: &RowContext,
        sessions: &str,
    ) -> Result<String, QueryError> {
        let Some(t) = units::spec(scope.unit).session_scope else {
            if scope.unit == Unit::Documents {
                return Err(QueryError::Invalid {
                    message: "documents have no implicit session association".into(),
                    position: 0,
                });
            }
            return Err(not_built(&format!(
                "scoping {} to sessions",
                scope.unit.name()
            )));
        };
        Ok(scope.a.expand(t).replace("{sessions}", sessions))
    }

    fn reference_membership(
        &mut self,
        reference: &polylogue_model::Reference,
        scope: &RowContext,
        _span: Span,
    ) -> Result<String, QueryError> {
        let key = scope.a.expand(units::spec(scope.unit).key);
        let members = crate::query::references::membership(scope.unit, reference, &mut |value| {
            self.text_param(&value)
        })
        .ok_or_else(|| not_built("this reference at the selected row grain"))?;
        Ok(format!("{key} IN ({members})"))
    }

    /// A condition on one declared field. Where only matches count, one on
    /// a field of the archive reads the rows that have an answer first: few
    /// rows of a unit do.
    fn field(
        &mut self,
        t: &FieldTest,
        scope: &RowContext,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let condition = self.field_condition(t, scope, cx)?;
        let def = t.field.declaration();
        let of_answers = match &t.test {
            Test::Any | Test::Unknown => false,
            Test::OneOf { values, unknown } => {
                !unknown && !values.iter().any(|value| value == "not_asked")
            }
            // Every row has a reason, so any other test of `.why` can hold
            // for a row without an answer.
            _ => !def.name.ends_with(polylogue_query::asked::WHY),
        };
        let answered = match t.field {
            polylogue_query::fields::FieldId::Asked(_) if of_answers && cx.requires_match() => {
                fields::answered(def.unit, def.name, &scope.a)
            }
            _ => None,
        };
        Ok(match answered {
            Some(answered) => format!("({answered} AND {condition})"),
            None => condition,
        })
    }

    fn field_condition(
        &mut self,
        t: &FieldTest,
        scope: &RowContext,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let def = t.field.declaration();
        // `F:*` names a field without restricting it; the one exception is
        // `queries where name:*`, which selects the named queries.
        if matches!(t.test, Test::Any) {
            return Ok(if def.unit == Unit::Queries && def.name == "name" {
                scope.a.expand("{r}.name IS NOT NULL")
            } else {
                "1".into()
            });
        }
        let rule = fields::rule(t.field);
        let a = scope.a.clone();
        if let Some(compile) = rule.compile {
            let call = custom_fields::Call {
                unit: def.unit,
                name: def.name,
                test: &t.test,
                scope: &RowContext { unit: def.unit, a },
                span: t.span,
                cx,
            };
            return compile(self, &call);
        }
        let expr = fields::expr(t.field, &a, self.opts.clock.now.as_millisecond())
            .expect("non-special fields have SQL");
        if cx.answer().is_some() && t.test.is_comparison() {
            self.show(def.name, &expr, def.column_kind(), def.column_reference());
        }
        if def.kind == Kind::Time
            && let Some(stored) = fields::stored_time(def.unit, def.name, &a)
        {
            return self.time_condition(&stored, &t.test, t.span, cx.requires_match());
        }
        // A structured value matches by its JSON scalar, so a string value
        // matches its text rather than its quoted JSON spelling.
        if def.column_kind() == ColKind::Json {
            return self.typed(t.field, &format!("json_extract({expr}, '$')"), &t.test);
        }
        self.typed(t.field, &expr, &t.test)
    }

    /// A time predicate over the time's columns, in three-valued logic: a
    /// row whose time is unknown meets no bound and fails none, exactly the
    /// rows `F:unknown` names. A known time whose period has no known end
    /// (a calendar grain) is decided by its start where the start alone
    /// decides, and is otherwise unknown. At the top of a query only the
    /// rows it holds for matter, so it is the condition that holds, led by
    /// a range of starts an index seeks; inside NOT or OR it is true, false
    /// or NULL.
    pub(super) fn time_test(
        &mut self,
        stored: &fields::StoredTime,
        predicate: time::TimePredicate,
        top: bool,
    ) -> String {
        use query_language::time::TimeCondition as C;
        use time::{TimePredicate as P, ceil_ms, floor_ms};
        let at = &stored.at;
        let last = stored.last();
        // A bound on the period's last instant is a bound on its start
        // widened by the longest stored period.
        let widened = |bound: i64| {
            stored
                .longest()
                .map(|longest| format!("{at} >= {bound} - {longest} AND "))
                .unwrap_or_default()
        };
        let (range, holds, fails) = match predicate {
            P::Known => return format!("{at} IS NOT NULL"),
            P::Overlap {
                since: Some(since),
                until: Some(until),
            } if since >= until => (String::new(), "0".into(), "1".into()),
            P::Overlap { since, until } => {
                // The period overlaps the window when its last instant is
                // not before the window and its start is before the window's
                // end; either side alone can show that it does not. A start
                // inside the window decides `since` alone, also for a period
                // without a known end.
                let mut range = String::new();
                let mut holds = vec![];
                let mut fails = vec![];
                if let Some(since) = since {
                    range.push_str(&widened(ceil_ms(since)));
                    // The last instant is never before the start, so the
                    // start stands in for it only where it is unknown.
                    holds.push(format!("coalesce({last}, {at}) >= {}", ceil_ms(since)));
                    fails.push(format!("{last} < {}", ceil_ms(since)));
                }
                if let Some(until) = until {
                    holds.push(format!("{at} < {}", ceil_ms(until)));
                    fails.push(format!("{at} >= {}", ceil_ms(until)));
                }
                if holds.is_empty() {
                    (range, "1".into(), "0".into())
                } else {
                    (
                        range,
                        holds.join(" AND "),
                        format!("({})", fails.join(" OR ")),
                    )
                }
            }
            P::Compare { condition, invert } => {
                let (range, holds, fails) = match condition {
                    C::Before { at: k } => (
                        format!("{at} < {} AND ", ceil_ms(k)),
                        format!("{last} < {}", ceil_ms(k)),
                        format!("{at} >= {}", ceil_ms(k)),
                    ),
                    C::AtOrBefore { at: k } => (
                        format!("{at} <= {} AND ", floor_ms(k)),
                        format!("{last} <= {}", floor_ms(k)),
                        format!("{at} > {}", floor_ms(k)),
                    ),
                    C::After { at: k } => (
                        String::new(),
                        format!("{at} > {}", floor_ms(k)),
                        format!("{last} <= {}", floor_ms(k)),
                    ),
                    C::AtOrAfter { at: k } => (
                        String::new(),
                        format!("{at} >= {}", ceil_ms(k)),
                        format!("{last} < {}", ceil_ms(k)),
                    ),
                    C::Within { range: r } => {
                        let (start, end) = (ceil_ms(r.start), ceil_ms(r.end));
                        if start >= end {
                            (String::new(), "0".into(), "1".into())
                        } else {
                            (
                                format!("{at} < {end} AND "),
                                format!("{at} >= {start} AND {last} < {end}"),
                                format!("({last} < {start} OR {at} >= {end})"),
                            )
                        }
                    }
                    C::Equal { at: k } | C::NotEqual { at: k } => {
                        let equal = if ceil_ms(k) == floor_ms(k) {
                            format!("{at} = {k} AND {last} = {k}", k = floor_ms(k))
                        } else {
                            "0".into()
                        };
                        let differs =
                            format!("({at} > {} OR {last} < {})", floor_ms(k), ceil_ms(k));
                        if matches!(condition, C::Equal { .. }) {
                            (format!("{at} = {} AND ", floor_ms(k)), equal, differs)
                        } else {
                            (String::new(), differs, equal)
                        }
                    }
                };
                if invert {
                    (String::new(), fails, holds)
                } else {
                    (range, holds, fails)
                }
            }
        };
        if top {
            format!("({range}{holds})")
        } else {
            format!(
                "(CASE WHEN {at} IS NULL THEN NULL WHEN {holds} THEN 1 WHEN {fails} THEN 0 END)"
            )
        }
    }

    pub(super) fn time_comparison(value: Time, op: Op) -> Result<time::TimePredicate, QueryError> {
        use query_language::time::{TimeCondition as C, TimeRange};
        use time::TimePredicate as P;
        let (condition, invert) = match (op, value) {
            (Op::Eq | Op::Ne, Time::Instant { at }) => (C::Equal { at }, op == Op::Ne),
            (Op::Eq | Op::Ne, Time::Span { start, end }) => (
                C::Within {
                    range: TimeRange { start, end },
                },
                op == Op::Ne,
            ),
            (Op::Gt, Time::Instant { at }) => (C::After { at }, false),
            (Op::Gt, Time::Span { end, .. }) => (C::AtOrAfter { at: end }, false),
            (Op::Ge, value) => (C::AtOrAfter { at: value.start() }, false),
            (Op::Lt, value) => (C::Before { at: value.start() }, false),
            (Op::Le, Time::Instant { at }) => (C::AtOrBefore { at }, false),
            (Op::Le, Time::Span { end, .. }) => (C::Before { at: end }, false),
            _ => return Err(not_built("this time comparison operator")),
        };
        Ok(P::Compare { condition, invert })
    }

    fn time_condition(
        &mut self,
        stored: &fields::StoredTime,
        test: &Test,
        span: Span,
        top: bool,
    ) -> Result<String, QueryError> {
        use time::TimePredicate as P;
        let predicate = match test {
            Test::Any => return Ok("1".into()),
            Test::Unknown => {
                return Ok(format!("NOT ({})", self.time_test(stored, P::Known, top)));
            }
            Test::Known => return Ok(self.time_test(stored, P::Known, top)),
            Test::Time(test) => self.period_predicate(test, span)?,
            _ => return Err(not_built("this time field condition")),
        };
        Ok(self.time_test(stored, predicate, top))
    }

    /// A time test keeps the same period semantics on the native field and
    /// on a simple projection of that field.
    pub(super) fn period_predicate(
        &mut self,
        test: &TimeTest,
        span: Span,
    ) -> Result<time::TimePredicate, QueryError> {
        match test {
            TimeTest::Within(at) => Self::time_comparison(self.resolved(at), Op::Eq),
            TimeTest::Compare(op, at) => Self::time_comparison(self.resolved(at), *op),
            TimeTest::Between(from, to) => {
                self.time_between(self.resolved(from), self.resolved(to), span)
            }
        }
    }

    fn time_between(
        &self,
        from: Time,
        to: Time,
        span: Span,
    ) -> Result<time::TimePredicate, QueryError> {
        use query_language::time::{TimeCondition, TimeRange};
        let condition = if matches!(to, Time::Instant { at } if at == jiff::Timestamp::MAX) {
            TimeCondition::AtOrAfter { at: from.start() }
        } else {
            let end = match to {
                Time::Instant { at } => at
                    .checked_add(jiff::SignedDuration::from_nanos(1))
                    .map_err(|error| QueryError::Invalid {
                        message: error.to_string(),
                        position: span.start,
                    })?,
                Time::Span { end, .. } => end,
            };
            let range = TimeRange::new(from.start(), end)
                .map_err(|error| QueryError::language(error, self.text))?;
            TimeCondition::Within { range }
        };
        Ok(time::TimePredicate::Compare {
            condition,
            invert: false,
        })
    }
    pub(super) fn display_value(expr: &str, kind: ColKind) -> String {
        match kind {
            ColKind::DurationSeconds => format!("({expr}) / 1000.0"),
            _ => expr.to_owned(),
        }
    }

    pub(super) fn show(
        &mut self,
        name: &str,
        expr: &str,
        kind: ColKind,
        reference: Option<ColumnReference>,
    ) {
        let column = Column {
            name: column_name(name),
            kind,
            reference,
        };
        if !self.shown.iter().any(|row| row.column.name == column.name) {
            self.shown.push(RowColumn {
                column,
                sql: Self::display_value(expr, kind),
                field: name.to_owned(),
            });
        }
    }

    pub(super) fn unknown_field(&self, field: &str, unit: Unit, span: Span) -> QueryError {
        unknown_field(self.text, field, unit, span)
    }

    /// A condition on a related unit's row (`session.repo:x`), read through
    /// the relation the unit declares under `prefix`.
    fn related(
        &mut self,
        prefix: &str,
        target: Unit,
        filter: &Filter,
        scope: &RowContext,
        span: Span,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let cx = cx.inner();
        let a = &scope.a;
        let rel = units::spec(scope.unit)
            .relation(prefix)
            .ok_or_else(|| QueryError::Invalid {
                message: format!("{prefix}. does not apply to {}", scope.unit.name()),
                position: span.start,
            })?;
        match rel.via {
            Via::Same => {
                let inner = RowContext {
                    unit: target,
                    a: a.clone(),
                };
                self.lower(filter, &inner, cx)
            }
            Via::Session(alias) => {
                let inner = RowContext {
                    unit: Unit::Sessions,
                    a: Aliases {
                        s: a.expand(alias),
                        ..a.clone()
                    },
                };
                self.lower(filter, &inner, cx)
            }
            Via::Exists { cond: template, .. } => {
                let n = self.fresh();
                let inner = RowContext {
                    unit: target,
                    a: n.clone(),
                };
                let cond = self.lower(filter, &inner, cx)?;
                Ok(relation_sql(template, a, &n, target, &cond))
            }
        }
    }

    /// A bound test on the stored expression for this field.
    pub(super) fn typed(
        &mut self,
        field: fields::FieldId,
        expr: &str,
        test: &Test,
    ) -> Result<String, QueryError> {
        let def = field.declaration();
        // Closed sets bind to their declared spelling. Annotation kinds
        // accept unknown search words too, but the writer always stores
        // lowercase names and the binder folds the search words. Leave
        // the column bare so annotation_kind_key can drive rule discovery.
        let as_stored = def.kind == Kind::Match
            && (def.values.is_some() || field == fields::FieldId::AnnotationsKind);
        let known;
        let expr = match def.stored_unknown {
            Some(word) if as_stored => {
                known = format!("NULLIF({expr}, '{word}')");
                known.as_str()
            }
            Some(word) => {
                known = format!("NULLIF(pl_lower({expr}), '{word}')");
                known.as_str()
            }
            None => expr,
        };
        Ok(match test {
            Test::Any => "1".into(),
            Test::Unknown => format!("({expr}) IS NULL"),
            Test::Known => format!("({expr}) IS NOT NULL"),
            Test::OneOf { values, unknown } => {
                let ps: Vec<String> = values.iter().map(|x| self.text_param(x)).collect();
                let listed = if as_stored {
                    format!("{expr} IN ({})", ps.join(", "))
                } else {
                    format!("pl_lower({expr}) IN ({})", ps.join(", "))
                };
                match (*unknown, values.is_empty()) {
                    (false, _) => listed,
                    (true, true) => format!("({expr}) IS NULL"),
                    (true, false) => format!("({listed} OR ({expr}) IS NULL)"),
                }
            }
            Test::TextCompare(op, value) => {
                let p = self.text_param(value);
                format!("pl_lower({expr}) {} {p}", op.sql())
            }
            Test::PrefixCompare(op, value) => {
                let p = self.text_param(value);
                format!("{expr} {} {p}", op.sql())
            }
            Test::Prefix(values) => {
                let mut parts = vec![];
                for x in values {
                    if def.column_reference() == Some(ColumnReference::Session) {
                        parts.push(self.session_reference(expr, "id", x, false));
                        continue;
                    }
                    let exact = self.text_param(x);
                    let prefix = self.text_param(&like_prefix(x));
                    parts.push(format!(
                        "{expr} = {exact} OR {expr} LIKE {prefix} ESCAPE '\\'"
                    ));
                }
                format!("({})", chain(&parts, " OR "))
            }
            Test::Substring(values) => {
                let mut parts = vec![];
                for x in values {
                    let p = self.text_param(x);
                    parts.push(format!("instr(pl_key({expr}), pl_key({p})) > 0"));
                }
                format!("({})", chain(&parts, " OR "))
            }
            Test::Subtree(values) => {
                let mut parts = vec![];
                for x in values {
                    parts.push(self.directory_range(expr, x));
                }
                format!("({})", chain(&parts, " OR "))
            }
            Test::Bool(b) => format!("({expr}) = {}", u8::from(*b)),
            Test::NumberEquals(v) => format!("({expr}) = {v}"),
            Test::NumberCompare(op, v) => format!("({expr}) {} {v}", op.sql()),
            Test::NumberBetween(a, b) => format!("(({expr}) >= {a} AND ({expr}) <= {b})"),
            Test::Time(TimeTest::Within(at)) => {
                let t = self.resolved(at);
                format!(
                    "(({expr}) >= {} AND ({expr}) < {})",
                    t.start_ms(),
                    t.end_ms()?
                )
            }
            Test::Time(TimeTest::Compare(op, at)) => {
                let t = self.resolved(at);
                match op {
                    Op::Gt => format!("({expr}) >= {}", t.end_ms()?),
                    Op::Ge => format!("({expr}) >= {}", t.start_ms()),
                    Op::Lt => format!("({expr}) < {}", t.start_ms()),
                    Op::Le => format!("({expr}) < {}", t.end_ms()?),
                    Op::Eq => format!(
                        "(({expr}) >= {} AND ({expr}) < {})",
                        t.start_ms(),
                        t.end_ms()?
                    ),
                    Op::Ne => format!(
                        "(({expr}) < {} OR ({expr}) >= {})",
                        t.start_ms(),
                        t.end_ms()?
                    ),
                    Op::Contains | Op::Prefix => {
                        return Err(not_built("this time comparison operator"));
                    }
                }
            }
            Test::Time(TimeTest::Between(from, to)) => {
                let a = self.resolved(from);
                let b = self.resolved(to);
                format!(
                    "(({expr}) >= {} AND ({expr}) < {})",
                    a.start_ms(),
                    b.end_ms()?
                )
            }
            // Binding gives a special value only to a field with its own
            // rule, which reads it there.
            Test::Special(_) => unreachable!("{} has its own rule", def.name),
        })
    }

    /// A time binding resolved, recorded for the answer's explanation.
    pub(super) fn resolved(&self, resolved: &query_language::time::ResolvedTime) -> Time {
        let mut resolutions = self.resolved_times.borrow_mut();
        if !resolutions.contains(resolved) {
            resolutions.push(resolved.clone());
        }
        resolved.value
    }

    /// A time literal in a computed value, resolved against the
    /// execution's clock and recorded. A computed value's operand types are
    /// fixed by the shared binder, so its literals take their stored form
    /// here, where its expression is lowered.
    pub(super) fn time(&self, text: &str, span: Span) -> Result<Time, QueryError> {
        let resolved = self.resolve_time_literal(text, span)?;
        Ok(self.resolved(&resolved))
    }

    pub(super) fn resolve_time_literal(
        &self,
        text: &str,
        span: Span,
    ) -> Result<time::ResolvedTime, QueryError> {
        polylogue_query::time::resolve(text, &self.opts.clock).map_err(|mut error| {
            error.position = span.start;
            QueryError::language(error, self.text)
        })
    }

    /// `path` and the directories below it, by whole components, as a key
    /// range over `expr` that an index on it serves: `path` itself, then
    /// every value that starts with `path/` (`0` is the character after `/`).
    pub(super) fn directory_range(&mut self, expr: &str, path: &str) -> String {
        crate::session_sql::path_under_sql(expr, path, |value| self.text_param(value))
    }
}

pub(super) use polylogue_query::filter::unknown_field;

/// The terms that join a top-level conjunction's search on this index.
pub(super) fn search_term(filter: &Filter, unit: Unit) -> Option<(Index, (&str, bool, Span))> {
    match filter {
        Filter::Word(word) if polylogue_query::units::spec(unit).words.plain() => {
            Some((Index::Prose, (&word.text, word.phrase, word.span)))
        }
        Filter::Field(FieldTest {
            field,
            test: Test::Special(SpecialCondition::One { text, quoted }),
            span,
        }) => words_index(*field).map(|index| (index, (text.as_str(), *quoted, *span))),
        _ => None,
    }
}

pub(super) fn snippet_index(index: Index) -> Option<polylogue_query::search::SnippetIndex> {
    use polylogue_query::search::SnippetIndex;
    match index {
        Index::Prose => Some(SnippetIndex::Prose),
        Index::Output => Some(SnippetIndex::Output),
        Index::Thinking => None,
    }
}

/// The full-text index an `output:` or `thinking:` field searches.
fn words_index(field: polylogue_query::fields::FieldId) -> Option<Index> {
    use polylogue_query::fields::FieldId;
    match field {
        FieldId::SessionsOutput | FieldId::MessagesOutput | FieldId::ToolCallsOutput => {
            Some(Index::Output)
        }
        FieldId::SessionsThinking | FieldId::MessagesThinking => Some(Index::Thinking),
        _ => None,
    }
}

/// A bound condition's debug text without the source positions it holds,
/// which differ between spellings of one condition.
fn without_spans(text: &str) -> String {
    const SPAN: &str = "Span { start: ";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(SPAN) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find('}').map_or(rest.len(), |end| end + 1);
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}
