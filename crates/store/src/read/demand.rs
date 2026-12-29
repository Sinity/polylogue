//! A first page of work to bring forward for a listing. Neither a file's
//! activity nor its path proves that any row matches. Only the original
//! query, run after publication, decides what to return.
use super::*;
use crate::places::attribution;
use crate::query::time::ceil_ms;
use crate::stored_chains::{ALIKE, lagging};
use polylogue_query::ast::{TransformKind, Unit};
use polylogue_query::bound::QueryBinding;
use polylogue_query::filter::{Filter, SpecialCondition, Test, TimeTest};
use polylogue_query::selection::Order;

/// One request can jump the queue for at most this many inputs.
const PAGE: usize = 8;

struct Demand {
    since: i64,
    until: i64,
    place: Option<(&'static str, String)>,
}

impl Demand {
    fn from_query(query: &QueryBinding) -> Option<Self> {
        let selection = query.selection.as_ref()?;
        if !matches!(
            selection.unit,
            Unit::Sessions | Unit::Messages | Unit::Blocks | Unit::ToolCalls | Unit::Events
        ) {
            return None;
        }
        let mut demand = Self {
            since: i64::MIN,
            until: i64::MAX,
            place: None,
        };
        // Descend only through conjunctions. A date or project inside a
        // negation, alternative or nested query is not a request for it.
        for term in selection.conjuncts() {
            let term = match term {
                Filter::Related {
                    target: Unit::Sessions,
                    filter,
                    ..
                } => filter.as_ref(),
                other => other,
            };
            let Filter::Field(field) = term else { continue };
            match (field.field.declaration().name, &field.test) {
                ("since", Test::Time(TimeTest::Within(at))) => {
                    demand.since = demand.since.max(ceil_ms(at.value.start()));
                }
                ("until", Test::Time(TimeTest::Within(at))) => {
                    demand.until = demand.until.min(ceil_ms(at.value.until_bound()));
                }
                (
                    name @ ("repo" | "project"),
                    Test::Special(SpecialCondition::One { text, .. }),
                ) if !text.is_empty() && text != "*" && !text.eq_ignore_ascii_case("here") => {
                    let value = if text.starts_with('/') {
                        text.clone()
                    } else {
                        text.to_lowercase()
                    };
                    demand.place = Some((name, value));
                }
                _ => {}
            }
        }
        let recent = selection.unit == Unit::Sessions
            && selection.filter.is_none()
            && selection.semantic.is_none()
            && query.source_condition.is_none()
            && match query.query().transforms.first().map(|stage| &stage.kind) {
                None | Some(TransformKind::Limit { .. }) => selection.order == Order::Default,
                Some(TransformKind::Sort { keys }) => keys
                    .first()
                    .is_some_and(|key| key.descending && key.expression.column() == "last_active"),
                _ => false,
            };
        (demand.since < demand.until
            && (recent
                || demand.since != i64::MIN
                || demand.until != i64::MAX
                || demand.place.is_some()))
        .then_some(demand)
    }
}

impl Reader<'_> {
    /// Pending inputs for a positive place, period, or recent-session
    /// request. Use the same chain states as catch-up and status.
    pub fn pending_for_query(
        &self,
        contracts: &[ParserContract],
        query: &QueryBinding,
    ) -> Result<Vec<String>> {
        let Some(demand) = Demand::from_query(query) else {
            return Ok(Vec::new());
        };
        let conn = self.conn()?;
        let Some(lagging) = lagging(conn, contracts)? else {
            return Ok(Vec::new());
        };
        let mut files = Vec::new();
        if let Some((name, value)) = &demand.place {
            // Use the ordinary directory and checkout attribution, including
            // the sessions whose archived input has an opaque identity.
            let population = if *name == "repo" {
                "recorded"
            } else {
                "worked"
            };
            let sessions = attribution::sessions_named(name, population, "?2");
            files = conn.values(
                &format!(
                    "SELECT k.id FROM session s
                     CROSS JOIN session_parse p ON p.session_id = s.id
                     CROSS JOIN input_key k ON k.pk = p.input_pk
                     CROSS JOIN stored_chain c ON c.input = k.id
                     WHERE s.pk IN ({sessions}) AND {ALIKE}
                       AND (s.last_active_at IS NULL OR s.last_active_at >= ?3)
                       AND (s.started_at IS NULL OR s.started_at < ?4)
                     GROUP BY k.id ORDER BY max(s.last_active_at) DESC, k.id LIMIT ?5"
                ),
                params![lagging, value, demand.since, demand.until, PAGE],
            )?;
        }
        if files.is_empty() {
            // Activity is available even before the first parse. Inspect
            // only the head of the requested range for path clues; a miss
            // must not walk every observation of the archive.
            files = conn.values(
                &format!(
                    "WITH head AS MATERIALIZED (
                        SELECT input, observed_at FROM catch_up_order
                        WHERE observed_at >= ?3 AND observed_at < ?4
                        ORDER BY observed_at DESC, input LIMIT 128)
                    SELECT h.input FROM head h
                    WHERE EXISTS (SELECT 1 FROM stored_chain c WHERE c.input = h.input
                        AND {ALIKE} AND (?2 IS NULL OR NOT c.parsed))
                      AND (?2 IS NULL OR instr(lower(CAST((
                          SELECT path_bytes FROM inputs.observation o
                          WHERE o.input = h.input AND path_bytes IS NOT NULL
                          ORDER BY o.number DESC LIMIT 1) AS TEXT)), lower(?2)) > 0)
                    ORDER BY h.observed_at DESC, h.input LIMIT ?5"
                ),
                params![
                    lagging,
                    demand.place.as_ref().map(|(_, value)| value),
                    demand.since,
                    demand.until,
                    PAGE
                ],
            )?;
        }
        self.check()?;
        Ok(files)
    }
}

#[cfg(test)]
mod tests;
