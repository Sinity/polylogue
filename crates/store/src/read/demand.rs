//! A first page of work to bring forward for a listing of a place or of a
//! past period; catch-up already takes the newest work first. Neither proves
//! that a row matches: the original query, run after publication, decides.
use super::*;
use crate::places::attribution;
use crate::query::time::ceil_ms;
use crate::stored_chains::{ALIKE, lagging};
use polylogue_query::ast::Unit;
use polylogue_query::bound::QueryBinding;
use polylogue_query::filter::{Filter, SpecialCondition, Test, TimeTest};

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
        (demand.since < demand.until && (demand.until != i64::MAX || demand.place.is_some()))
            .then_some(demand)
    }
}

impl Reader<'_> {
    /// Pending inputs for a positive place or period. Use the same chain
    /// states as catch-up and status.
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
        let Some((name, value)) = &demand.place else {
            return conn.values(
                &format!(
                    "SELECT w.input FROM catch_up_order w
                     WHERE w.observed_at >= ?2 AND w.observed_at < ?3
                       AND EXISTS (SELECT 1 FROM stored_chain c WHERE c.input = w.input AND {ALIKE})
                     ORDER BY w.observed_at DESC, w.input LIMIT ?4"
                ),
                params![lagging.keys, demand.since, demand.until, PAGE],
            );
        };
        // The ordinary directory and checkout attribution, over what is
        // known of a session. One without messages was named by a catalog:
        // its own input has the session's ID in its name.
        let population = if *name == "repo" {
            "recorded"
        } else {
            "worked"
        };
        let sessions = attribution::sessions_named(name, population, "?2");
        conn.values(
            &format!(
                "WITH placed AS MATERIALIZED (
                     SELECT s.id, s.origin, s.native_id,
                         coalesce(s.last_active_at, s.started_at) AS at,
                         EXISTS (SELECT 1 FROM message_parse m WHERE m.session_id = s.id) AS read
                     FROM session s WHERE s.pk IN ({sessions})
                       AND (s.last_active_at IS NULL OR s.last_active_at >= ?3)
                       AND (s.started_at IS NULL OR s.started_at < ?4)),
                 unread AS MATERIALIZED (
                     SELECT * FROM placed WHERE NOT read ORDER BY at DESC, id LIMIT ?5)
                 SELECT input FROM (
                     SELECT c.input, s.at FROM placed s
                     CROSS JOIN session_parse p ON p.session_id = s.id
                     CROSS JOIN input_key k ON k.pk = p.input_pk
                     CROSS JOIN stored_chain c ON c.input = k.id
                     WHERE s.read AND {ALIKE}
                     UNION ALL
                     SELECT c.input, s.at FROM stored_chain c CROSS JOIN unread s
                     ON s.origin = c.format AND instr(c.input, s.native_id) > 0
                     WHERE {ALIKE})
                 GROUP BY input ORDER BY max(at) DESC, input LIMIT ?5"
            ),
            params![lagging.keys, value, demand.since, demand.until, PAGE],
        )
    }
}

#[cfg(test)]
mod tests;
