//! Choose a page's source blocks together. Small scopes probe the index by
//! text identity; larger scopes start from index hits and walk ancestors once.
use super::*;
use crate::query::fields::STRUCTURAL_KINDS;
use rusqlite::params;

const SMALL_SCOPE: u64 = 256;
/// The scope drives while the word's block occurrences outnumber its text
/// blocks by more than this: reading a scope block (its row and a probe of
/// each full-text file) costs several times one hit's lookups.
const SCOPE_ADVANTAGE: u64 = 8;
/// A scope of more text blocks than this never drives: its plan reads every
/// one of them, so past this size the index, which stops at a full page,
/// is the bounded choice. It also bounds the planning probe, which reads at
/// most this many scope blocks and `SCOPE_ADVANTAGE` times as many
/// occurrences.
const SCOPE_BOUND: u64 = 4096;

impl Reader<'_> {
    pub(super) fn snippet_hits(
        &self,
        queries: &[SnippetQuery<'_>],
        scopes: &[HitScope],
    ) -> Result<Vec<Option<Hit>>> {
        let mut hits = (0..scopes.len()).map(|_| None).collect::<Vec<_>>();
        for (query, terms) in queries.iter().enumerate() {
            let Some(fts) = terms.fts() else { continue };
            let pending = scopes
                .iter()
                .enumerate()
                .filter(|(i, _)| hits[*i].is_none())
                .map(|(i, scope)| match scope {
                    HitScope::Session(pk) => (i, *pk, true),
                    HitScope::Message(pk) => (i, *pk, false),
                })
                .collect::<Vec<_>>();
            if pending.is_empty() {
                break;
            }
            let wanted = serde_json::to_string(&pending).expect("snippet scope serializes");
            let sql = if terms.index == SnippetIndex::Prose {
                prose_sql()
            } else {
                let probe = format!(
                    "WITH RECURSIVE {} SELECT DISTINCT block FROM eligible",
                    scope_ctes(false)
                );
                let driver = self.search_driver(
                    &probe,
                    &[
                        crate::SqlValue::Text(fts.clone()),
                        crate::SqlValue::Text(wanted.clone()),
                    ],
                    terms.index,
                    &fts,
                    false,
                    || Ok(false),
                )?;
                if driver == SearchDriver::Scope {
                    let scope = scope_ctes(true);
                    format!(
                        "WITH RECURSIVE {scope}, \
                        texts AS MATERIALIZED (SELECT DISTINCT text_id FROM eligible), \
                        matches AS MATERIALIZED ({}), \
                        candidates AS (SELECT e.*,h.rank FROM matches h JOIN eligible e USING(text_id)), {}",
                        ranked_texts("?1", &fts, Some("texts"), None),
                        selected()
                    )
                } else {
                    output_sql(&fts)
                }
            };
            let conn = self.conn()?;
            let mut statement = conn.prepare_cached(&sql)?;
            let rows = statement.query_map(params![fts, wanted], |r| {
                Ok((
                    r.get::<_, usize>(0)?,
                    Hit {
                        query,
                        block: r.get(1)?,
                        session_pk: r.get(2)?,
                        session: r.get(3)?,
                        message: r.get(4)?,
                        subagent: r.get(5)?,
                    },
                ))
            })?;
            for row in rows {
                let (ordinal, hit) = row?;
                hits[ordinal] = Some(hit);
            }
        }
        Ok(hits)
    }

    /// What reads a search's rows. `scope` streams what the scope is read by.
    pub(crate) fn search_driver(
        &self,
        scope: &str,
        params: &[crate::SqlValue],
        index: SnippetIndex,
        fts: &str,
        recent: bool,
        first_page: impl FnOnce() -> Result<bool>,
    ) -> Result<SearchDriver> {
        let conn = self.conn()?;
        // A common output term can decide the plan from sequential postings
        // alone. Do not seek into block_text for every matching text unless
        // we exhaust the distinct texts before the comparison is decided.
        // Pending removals can overestimate the cost of the index plan, just
        // as in prose. Only the chosen plan determines membership and score.
        let mut postings = conn.prepare_cached(&match index {
            SnippetIndex::Prose => format!("SELECT 1 FROM {}(?1)", super::prose::table::NAME),
            SnippetIndex::Output => matching_texts("?1", fts),
        })?;
        let mut expanded = (index == SnippetIndex::Output)
            .then(|| {
                conn.prepare_cached(&format!(
            "SELECT 1 FROM ({}) h CROSS JOIN block b INDEXED BY block_text ON b.text_id=h.text_id",
            matching_texts("?1", fts)
        ))
            })
            .transpose()?;
        let mut rows = postings.query([fts])?;
        let mut occurrences = expanded.as_mut().map(|s| s.query([fts])).transpose()?;
        let mut hits = 0u64;
        let mut beyond = |bound: u64| -> Result<bool> {
            while hits <= bound {
                if rows.next()?.is_some() {
                    hits += 1;
                } else if hits > 0
                    && let Some(expanded) = occurrences.take()
                {
                    // A shared text counts once for each block holding it.
                    // Restart with the occurrence count, never add the two.
                    rows = expanded;
                    hits = 0;
                } else {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        // A rare index leg is cheaper to read directly than to establish a
        // scope's size, especially across rows with no in-scope blocks.
        if !beyond(SMALL_SCOPE)? {
            return Ok(SearchDriver::Index);
        }
        if recent {
            return Ok(SearchDriver::Recency);
        }
        let mut scoped = conn.prepare_cached(scope)?;
        for (i, value) in params.iter().take(scoped.parameter_count()).enumerate() {
            scoped.raw_bind_parameter(i + 1, value)?;
        }
        let mut scope_rows = scoped.raw_query();
        let mut blocks = 0u64;
        while blocks <= SMALL_SCOPE {
            if scope_rows.next()?.is_none() {
                return Ok(SearchDriver::Scope);
            }
            blocks += 1;
        }
        // Both sources are substantial. A proven page ends the decision
        // here. Otherwise continue the comparison from these positions.
        if first_page()? {
            return Ok(SearchDriver::Index);
        }
        // Probe the two sources together, without keeping their prefixes.
        // A shared indexed text counts once for every block it expands to.
        loop {
            if !beyond(blocks.saturating_mul(SCOPE_ADVANTAGE))? {
                return Ok(SearchDriver::Index);
            }
            if scope_rows.next()?.is_none() {
                return Ok(SearchDriver::Scope);
            }
            blocks += 1;
            if blocks > SCOPE_BOUND {
                return Ok(SearchDriver::Index);
            }
        }
    }
}

const WANTED: &str = "wanted AS MATERIALIZED (SELECT json_extract(value,'$[0]') AS ordinal,json_extract(value,'$[1]') AS pk,json_extract(value,'$[2]') AS is_session FROM json_each(?2))";

/// The tool output blocks of the wanted sessions and messages.
fn scope_ctes(materialize: bool) -> String {
    let kinds = "'tool_result','tool_call'";
    let storage = if materialize { "" } else { "NOT " };
    let shown = crate::session_sql::own_messages("m", None);
    let tree = tree();
    format!(
        "{WANTED}, {tree}, \
      eligible AS {storage}MATERIALIZED (\
        SELECT w.ordinal,b.pk AS block,b.text_id,m.session_pk,m.pk AS message,m.at \
        FROM wanted w CROSS JOIN message m ON m.pk=w.pk CROSS JOIN block b ON b.message_pk=m.pk WHERE w.is_session=0 AND b.text_id IS NOT NULL AND b.kind IN ({kinds}) \
        UNION ALL \
        SELECT t.ordinal,b.pk,b.text_id,m.session_pk,m.pk,m.at \
        FROM tree t CROSS JOIN message m ON m.session_pk=t.pk CROSS JOIN block b ON b.message_pk=m.pk WHERE {shown} \
          AND b.text_id IS NOT NULL AND b.kind IN ({kinds}))"
    )
}

fn selected() -> String {
    format!(
        "ranked AS ({}) SELECT r.ordinal,r.block,r.session_pk,s.id,m.id,s.kind='subagent' FROM ranked r \
         CROSS JOIN session s ON s.pk=r.session_pk CROSS JOIN message m ON m.pk=r.message",
        super::best_source("candidates", "ordinal")
    )
}

/// The sessions wanted and the subagent sessions under them.
fn tree() -> String {
    format!(
        "tree(ordinal,pk) AS (SELECT ordinal,pk FROM wanted WHERE is_session=1 \
        UNION SELECT t.ordinal,c.pk FROM tree t CROSS JOIN session p ON p.pk=t.pk \
        CROSS JOIN session_link l ON l.parent_id=p.id AND l.kind IN ({STRUCTURAL_KINDS}) CROSS JOIN session c ON c.id=l.child_id)"
    )
}

/// The chosen prose hits, looked for only among those of the wanted
/// messages and sessions.
fn prose_sql() -> String {
    let hits = |among: &str| {
        super::prose_hits(
            super::prose::Kind::Text,
            "?1",
            &format!(" AND prose_hit.eligible=1 AND {among}"),
            true,
            None,
        )
    };
    format!(
        "WITH RECURSIVE {WANTED}, {tree}, \
      candidates AS (\
        SELECT w.ordinal,h.block,h.session AS session_pk,h.message,h.at,h.rank FROM ({messages}) h \
        JOIN wanted w ON w.pk=h.message AND w.is_session=0 \
        UNION ALL \
        SELECT t.ordinal,h.block,h.session,h.message,h.at,h.rank FROM ({sessions}) h \
        JOIN tree t ON t.pk=h.session), {selected}",
        tree = tree(),
        messages = hits("prose_hit.message IN (SELECT pk FROM wanted WHERE is_session=0)"),
        sessions = hits("prose_hit.own=1 AND prose_hit.session IN (SELECT pk FROM tree)"),
        selected = selected()
    )
}

fn output_sql(fts: &str) -> String {
    let shown = crate::session_sql::own_messages("m", None);
    let matched = format!(
        "SELECT b.pk AS block,m.pk AS message,m.session_pk,m.at,h.rank,{shown} AS shown \
         FROM ({}) h CROSS JOIN block b INDEXED BY block_text ON b.text_id=h.text_id \
         CROSS JOIN message m ON m.pk=b.message_pk WHERE b.kind IN ('tool_result','tool_call')",
        ranked_texts("?1", fts, None, None)
    );
    format!(
        "WITH RECURSIVE {WANTED}, matched AS MATERIALIZED ({matched}), \
      ancestors(block,session_pk) AS (SELECT block,session_pk FROM matched WHERE shown \
        AND EXISTS(SELECT 1 FROM wanted WHERE is_session=1) \
        UNION SELECT c.block,p.pk FROM ancestors c CROSS JOIN session cs ON cs.pk=c.session_pk CROSS JOIN session_link l ON l.child_id=cs.id AND l.kind IN ({STRUCTURAL_KINDS}) CROSS JOIN session p ON p.id=l.parent_id), \
      candidates AS (SELECT w.ordinal,m.block,m.session_pk,m.message,m.at,m.rank FROM wanted w JOIN matched m ON m.message=w.pk WHERE w.is_session=0 \
        UNION ALL SELECT w.ordinal,m.block,m.session_pk,m.message,m.at,m.rank FROM wanted w JOIN ancestors a ON a.session_pk=w.pk JOIN matched m ON m.block=a.block WHERE w.is_session=1), {}",
        selected()
    )
}

#[cfg(test)]
mod tests;
