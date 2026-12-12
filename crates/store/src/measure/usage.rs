//! Usage and API-equivalent cost over a selection's own model responses,
//! plus recorded usage parses and per-session totals at the own and
//! with-parents grains.
use super::{Selection, hidden_sessions};
use crate::ConnExt as _;
use crate::row::Columns;
use crate::{Reader, Result};
use polylogue_model::money::Amount;
use polylogue_model::price::Unpriced;
use serde::Serialize;
use std::collections::BTreeMap;

/// One kind of token: the sum over the messages that reported it, and how
/// many model messages did not.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TokenCount {
    pub tokens: u64,
    pub unknown_messages: u64,
    /// Unknown grouping prevents quantifying the missing request denominator.
    pub response_total_unknown: bool,
}

/// The four tokens plus cache writes, which some tools bill apart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TokensByKind {
    /// Input not served from a cache.
    pub input: TokenCount,
    pub cached_input: TokenCount,
    pub cache_write: TokenCount,
    /// Output, without reasoning tokens a tool reported apart.
    pub output: TokenCount,
    pub reasoning: TokenCount,
}

/// Money: the known part, and how many messages it could not price.
/// A total with unpriced messages is partial and never ranked as complete.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Money {
    /// `None` when nothing in selection is priced.
    pub known: Option<Amount>,
    pub priced_messages: u64,
    pub unpriced_messages: u64,
    pub response_total_unknown: bool,
}

impl Money {
    pub fn partial(&self) -> bool {
        (self.unpriced_messages > 0 || self.response_total_unknown) && self.priced_messages > 0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ModelUsage {
    /// `None` for messages that name no model.
    pub model: Option<String>,
    pub messages: u64,
    pub tokens: TokensByKind,
    pub api_cost: Money,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct UsageMeasure {
    /// Recorded usage records, with known response rows and independent observations apart.
    pub grain: &'static str,
    /// Time bounds select source record times, not API spend times.
    pub timed_by: &'static str,
    pub sessions: u64,
    /// Response total, unknown when source items lack response boundaries.
    pub messages: Option<u64>,
    /// Known response rows; this subset is not the total when messages is None.
    pub known_response_messages: u64,
    pub unknown_boundary_items: u64,
    /// Stored assistant contributions written by a model, not API requests.
    pub recorded_model_items: u64,
    pub recorded_usage: RecordedUsage,
    pub tokens: TokensByKind,
    /// What the responses would have cost at API list prices, from the price
    /// catalog. Subscription credit is never added to it.
    pub api_cost: Money,
    /// The tool's own cost figures, where it gives them.
    pub reported_cost: Money,
    pub price_catalog: String,
    pub by_model: Vec<ModelUsage>,
    /// The responses the catalog leaves unpriced, by model and reason.
    pub unpriced_models: Vec<UnpricedModel>,
    /// Hidden sessions included in these figures.
    pub hidden_sessions: u64,
}

pub(crate) use crate::session_sql::{
    cost_of, own_responses, own_responses_sum, response_rows, unpriced_in,
};

/// The responses `usage` sums, one row each: the own responses of the
/// sessions `selection_sql` selects and of their logical sessions, with
/// times inside `since`..`until` when given. `model` narrows them to one
/// recorded model, or with `unknown` to responses naming none; totals stay
/// `usage`'s. Rows order by time, untimed ones last, then by ID.
pub fn responses_query(
    selection_sql: &str,
    since: Option<i64>,
    until: Option<i64>,
    model: &str,
) -> String {
    let mut conditions = vec![own_responses()];
    if let Some(since) = since {
        conditions.push(format!("m.at >= {since}"));
    }
    if let Some(until) = until {
        conditions.push(format!("m.at < {until}"));
    }
    match model {
        "" => {}
        "unknown" => conditions.push("m.model IS NULL".into()),
        name => conditions.push(format!("m.model = '{}'", name.replace('\'', "''"))),
    }
    let kinds = crate::query::fields::STRUCTURAL_KINDS;
    format!(
        "WITH RECURSIVE selected AS MATERIALIZED (SELECT _pk FROM ({selection_sql})),
         logical(pk) AS (SELECT _pk FROM selected UNION SELECT lc.pk FROM session_link l
           JOIN session lp ON lp.id = l.parent_id JOIN logical ON logical.pk = lp.pk
           JOIN session lc ON lc.id = l.child_id WHERE l.kind IN ({kinds}))
         SELECT m.id AS id, s.id AS session, m.at AS at, m.model AS model,
           m.input_tokens AS input_tokens, m.cache_read_tokens AS cache_read_tokens,
           m.cache_write_tokens AS cache_write_tokens, m.output_tokens AS output_tokens,
           m.reasoning_tokens AS reasoning_tokens, m.cost_nusd AS cost_nusd,
           m.provider_cost_nusd AS provider_cost_nusd,
           coalesce(m.at, {untimed}) AS time_order
         FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE m.session_pk IN (SELECT pk FROM logical) AND {}",
        conditions.join(" AND "),
        untimed = i64::MAX,
    )
}

const TOKEN_SUMS: &str = "
    count(*), count(DISTINCT m.session_pk),
    coalesce(sum(m.input_tokens), 0), sum(m.input_tokens IS NULL),
    coalesce(sum(m.cache_read_tokens), 0), sum(m.cache_read_tokens IS NULL),
    coalesce(sum(m.cache_write_tokens), 0), sum(m.cache_write_tokens IS NULL),
    coalesce(sum(m.output_tokens), 0), sum(m.output_tokens IS NULL),
    coalesce(sum(m.reasoning_tokens), 0), sum(m.reasoning_tokens IS NULL),
    sum(m.cost_nusd), sum(m.cost_nusd IS NOT NULL), sum(m.cost_nusd IS NULL),
    sum(m.provider_cost_nusd), sum(m.provider_cost_nusd IS NOT NULL),
    sum(m.provider_cost_nusd IS NULL)";

/// Every timed item of a session: a session is in a selection by the times
/// of its messages and events.
const SESSION_TIMES: &str =
    "(SELECT session_pk,at FROM message UNION ALL SELECT session_pk,at FROM event)";

struct Row {
    messages: u64,
    tokens: TokensByKind,
    api: Money,
    reported: Money,
}

fn row(r: &rusqlite::Row<'_>, at: usize) -> rusqlite::Result<Row> {
    let u = |i: usize| -> rusqlite::Result<u64> {
        Ok(r.get::<_, Option<i64>>(at + i)?.unwrap_or(0) as u64)
    };
    let token_count = |i: usize| -> rusqlite::Result<TokenCount> {
        Ok(TokenCount {
            tokens: u(i)?,
            unknown_messages: u(i + 1)?,
            response_total_unknown: false,
        })
    };
    let money = |i: usize| -> rusqlite::Result<Money> {
        let priced = u(i + 1)?;
        Ok(Money {
            known: r.get::<_, Option<i64>>(at + i)?.map(Amount),
            priced_messages: priced,
            unpriced_messages: u(i + 2)?,
            response_total_unknown: false,
        })
    };
    Ok(Row {
        messages: u(0)?,
        tokens: TokensByKind {
            input: token_count(2)?,
            cached_input: token_count(4)?,
            cache_write: token_count(6)?,
            output: token_count(8)?,
            reasoning: token_count(10)?,
        },
        api: money(12)?,
        reported: money(15)?,
    })
}

/// Tokens by kind and cost over the selection, at the own grain: each model
/// response once, however many sessions show it.
pub fn usage(reader: &Reader<'_>, selection: &Selection) -> Result<UsageMeasure> {
    let (cond, params) = selection.condition();
    let conn = reader.conn()?;
    let mut total = conn.query_row(
        &format!(
            "SELECT {TOKEN_SUMS} FROM message m WHERE {} AND {cond}",
            own_responses()
        ),
        rusqlite::params_from_iter(params.iter()),
        |r| row(r, 0),
    )?;
    let mut by_model = vec![];
    let mut stmt = conn.prepare(&format!(
        "SELECT m.model, {TOKEN_SUMS} FROM message m WHERE {} AND {cond}
         GROUP BY m.model ORDER BY sum(m.cost_nusd) DESC NULLS LAST, count(*) DESC",
        own_responses()
    ))?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        Ok((r.get::<_, Option<String>>(0)?, row(r, 1)?))
    })?;
    for x in rows {
        let (model, x) = x?;
        by_model.push(ModelUsage {
            model,
            messages: x.messages,
            tokens: x.tokens,
            api_cost: x.api,
        });
    }
    let catalog = reader.archive().price_catalog();
    let unpriced_models =
        unpriced_responses(reader, &format!("{} AND {cond}", own_responses()), &params)?;
    let recorded_usage = recorded(reader, selection)?;
    let unknown_boundary_items = unknown_items(reader, &cond, &params)?;
    let unknown = unknown_boundary_items > 0
        || recorded_usage.observations > 0
        || unknown_scope(reader, selection)?;
    mark_unknown(&mut total.tokens, &mut total.api, unknown);
    total.reported.response_total_unknown = unknown;
    Ok(UsageMeasure {
        grain: "own",
        timed_by: "source_record_time",
        sessions: conn.query_row(
            &format!("SELECT count(DISTINCT m.session_pk) FROM {SESSION_TIMES} m WHERE {cond}"),
            rusqlite::params_from_iter(params.iter()),
            |r| r.get::<_, i64>(0).map(|n| n as u64),
        )?,
        messages: (!unknown).then_some(total.messages),
        known_response_messages: total.messages,
        unknown_boundary_items,
        recorded_model_items: total.messages + unknown_boundary_items,
        recorded_usage,
        tokens: total.tokens,
        api_cost: total.api,
        reported_cost: total.reported,
        price_catalog: catalog.version.clone(),
        by_model,
        unpriced_models,
        hidden_sessions: hidden_sessions(reader, selection)?,
    })
}

/// Responses (or recorded observations) of one model whose cost the price
/// catalog leaves unknown for one reason, with how many there are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct UnpricedModel {
    pub model: String,
    pub reason: Unpriced,
    pub count: u64,
    /// The newest of them, Unix milliseconds; `None` when none is timed.
    pub newest_at: Option<i64>,
}

/// Unpriced items grouped by model and reason. An item the catalog is not
/// what leaves unpriced (no model named, token counts not reported) is not
/// counted: a price would not give it a cost.
#[derive(Default)]
pub(crate) struct UnpricedTally(BTreeMap<(String, Unpriced), (u64, Option<i64>)>);

impl UnpricedTally {
    /// Counts `count` items of `model`, the newest at `newest`.
    pub(crate) fn add(
        &mut self,
        model: Option<&str>,
        newest: Option<i64>,
        reason: Unpriced,
        count: u64,
    ) {
        let Some(model) = model.filter(|_| reason.is_catalog_gap()) else {
            return;
        };
        let (total, latest) = self.0.entry((model.to_owned(), reason)).or_default();
        *total += count;
        *latest = (*latest).max(newest);
    }

    /// Most items first, then by model and reason.
    pub(crate) fn models(self) -> Vec<UnpricedModel> {
        let mut models: Vec<UnpricedModel> = self
            .0
            .into_iter()
            .map(|((model, reason), (count, newest_at))| UnpricedModel {
                model,
                reason,
                count,
                newest_at,
            })
            .collect();
        models.sort_by_key(|m| std::cmp::Reverse(m.count));
        models
    }
}

/// The unpriced responses of the messages `condition` selects (over
/// `message m`), by model and reason. A response without token counts is
/// unmeasured, and is counted only under a model the catalog does not know;
/// those are counted in SQL, since most stored responses of some origins
/// carry no counts.
fn unpriced_responses(
    reader: &Reader<'_>,
    condition: &str,
    params: &[rusqlite::types::Value],
) -> Result<Vec<UnpricedModel>> {
    let conn = reader.conn()?;
    let catalog = reader.archive().price_catalog();
    let mut tally = UnpricedTally::default();
    let mut measured = conn.prepare(&format!(
        "SELECT m.model, m.at, {} FROM message m
         WHERE m.cost_nusd IS NULL AND m.input_tokens IS NOT NULL
           AND m.output_tokens IS NOT NULL AND {condition}",
        crate::summary::cost::USAGE_COLUMNS
    ))?;
    let mut rows = measured.query(rusqlite::params_from_iter(params.iter()))?;
    while let Some(row) = rows.next()? {
        let model: Option<String> = row.get(0)?;
        let at: Option<i64> = row.get(1)?;
        let usage = crate::summary::cost::usage_at(row, 2)?;
        // A stored cost not yet recomputed under this catalog is priced now.
        if let Err(reason) = catalog.price_response(model.as_deref(), at, &usage) {
            tally.add(model.as_deref(), at, reason, 1);
        }
    }
    let mut unmeasured = conn.prepare(&format!(
        "SELECT m.model, count(*), max(m.at) FROM message m
         WHERE m.cost_nusd IS NULL AND m.model IS NOT NULL
           AND (m.input_tokens IS NULL OR m.output_tokens IS NULL) AND {condition}
         GROUP BY m.model"
    ))?;
    let mut rows = unmeasured.query(rusqlite::params_from_iter(params.iter()))?;
    while let Some(row) = rows.next()? {
        let model: String = row.get(0)?;
        if !catalog.knows(&model) {
            let count = row.get::<_, i64>(1)? as u64;
            tally.add(Some(&model), row.get(2)?, Unpriced::UnknownModel, count);
        }
    }
    Ok(tally.models())
}

/// The responses at or after `since` (Unix ms) whose cost the price catalog
/// leaves unknown, by model and reason, most first. Read with the status
/// snapshot, so a stale price list shows the day a new model or a new kind
/// of token appears.
pub fn unpriced_models_since(reader: &Reader<'_>, since: i64) -> Result<Vec<UnpricedModel>> {
    unpriced_responses(
        reader,
        "m.at >= ?1 AND m.model IS NOT NULL AND m.duplicate_of IS NULL
         AND m.role = 'assistant' AND m.written_by = 'model'",
        &[rusqlite::types::Value::Integer(since)],
    )
}

/// One session's usage at both grains: `own` counts the responses
/// stored in the session, each response once across the archive; `with_parents`
/// counts what the session shows, the responses it inherited through fork
/// and resume included, so a resumed session's figures with parents repeat its
/// parent's.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SessionUsage {
    pub session: String,
    pub own: Totals,
    pub with_parents: Totals,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Totals {
    /// Response total, unknown when source items lack response boundaries.
    pub messages: Option<u64>,
    pub known_response_messages: u64,
    /// None with parents: parses not tied to a response cannot be
    /// assigned to inherited response history.
    pub recorded_usage: Option<RecordedUsage>,
    pub tokens: TokensByKind,
    pub api_cost: Money,
}

/// Usage of each session in the selection (by session key), at both grains.
pub fn sessions(reader: &Reader<'_>, selection: &Selection) -> Result<Vec<SessionUsage>> {
    let (cond, params) = selection.condition();
    let conn = reader.conn()?;
    let mut stmt = conn.prepare(&format!(
        "SELECT s.pk, s.id, {} FROM session s
         WHERE s.pk IN (SELECT m.session_pk FROM {SESSION_TIMES} m WHERE {cond}) ORDER BY s.started_at, s.id",
        crate::session_sql::may_inherit("s")
    ))?;
    let sessions: Vec<(crate::row::SessionPk, polylogue_model::SessionId, bool)> = stmt
        .query_map(rusqlite::params_from_iter(params.iter()), |r| {
            Ok((r.get(0)?, r.id(1)?, r.get(2)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut out = Vec::with_capacity(sessions.len());
    for (pk, sid, may_inherit) in sessions {
        let mut own = totals(reader, "m.session_pk = ?1", pk.0.into())?;
        let own_scope = Selection {
            sessions: Some(vec![pk.0]),
            ..Selection::default()
        };
        let observations = recorded(reader, &own_scope)?;
        if observations.observations > 0 || unknown_scope(reader, &own_scope)? {
            own.messages = None;
            mark_unknown(&mut own.tokens, &mut own.api_cost, true);
        }
        let mut with_parents = if may_inherit {
            let keys = crate::read::composed_keys(conn, pk, &sid)?;
            totals(
                reader,
                "m.pk IN (SELECT value FROM json_each(?1))",
                keys.into(),
            )?
        } else {
            own.clone()
        };
        if own.messages.is_none() {
            with_parents.messages = None;
            mark_unknown(&mut with_parents.tokens, &mut with_parents.api_cost, true);
        }
        own.recorded_usage = Some(observations);
        out.push(SessionUsage {
            session: sid.to_string(),
            own,
            with_parents,
        });
    }
    Ok(out)
}

/// Token and cost totals over a session key or a composed list of message keys.
fn totals(reader: &Reader<'_>, cond: &str, value: rusqlite::types::Value) -> Result<Totals> {
    let params = [value];
    let mut x = reader
        .conn()?
        .prepare_cached(&format!(
            "SELECT {TOKEN_SUMS} FROM message m WHERE {} AND {cond}",
            own_responses()
        ))?
        .query_row(rusqlite::params_from_iter(&params), |r| row(r, 0))?;
    let unknown = unknown_items(reader, cond, &params)? > 0;
    mark_unknown(&mut x.tokens, &mut x.api, unknown);
    Ok(Totals {
        messages: (!unknown).then_some(x.messages),
        known_response_messages: x.messages,
        recorded_usage: None,
        tokens: x.tokens,
        api_cost: x.api,
    })
}

/// Independent parses have their own denominator. Known sums cover only
/// validated fresh measured reports; unconfirmed parses remain in Events.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RecordedUsage {
    pub observations: u64,
    pub measured_completion_observations: u64,
    pub unconfirmed_observations: u64,
    pub known_usage: polylogue_model::Usage,
    pub known_api_cost: Option<Amount>,
    pub unpriced_observations: u64,
    /// The observations the catalog leaves unpriced, by model and reason.
    pub unpriced_models: Vec<UnpricedModel>,
    /// Observations whose provider spend/measurement time is absent.
    pub untimed_observations: u64,
}

pub(super) fn unknown_items(
    reader: &Reader<'_>,
    cond: &str,
    params: &[rusqlite::types::Value],
) -> Result<u64> {
    Ok(reader.conn()?.query_row(
        &format!(
            "SELECT count(*) FROM message m
        WHERE m.duplicate_of IS NULL AND m.role='assistant' AND m.written_by='model' AND {cond} AND {}",
            crate::session_sql::response_boundary_unknown("m")
        ),
        rusqlite::params_from_iter(params.iter()),
        |row| row.get::<_, i64>(0).map(|n| n as u64),
    )?)
}

pub(super) fn unknown_scope(reader: &Reader<'_>, selection: &Selection) -> Result<bool> {
    // Unknown response boundaries are a property of the selected sources;
    // a later record-time window cannot turn it into known boundaries.
    let selection = Selection {
        since: None,
        until: None,
        undated: false,
        ..selection.clone()
    };
    let (cond, params) = selection.condition();
    reader.conn()?.exists(
        &format!(
            "SELECT EXISTS(SELECT 1 FROM event m
        WHERE m.kind='response_boundaries_unknown' AND {cond})"
        ),
        rusqlite::params_from_iter(params.iter()),
    )
}

pub(super) fn recorded(reader: &Reader<'_>, selection: &Selection) -> Result<RecordedUsage> {
    recorded_with(reader, selection, |_, _, _| Ok(()))
}

pub(super) fn recorded_with(
    reader: &Reader<'_>,
    selection: &Selection,
    mut visit: impl FnMut(Option<i64>, &polylogue_model::UsageReport, Option<i64>) -> Result<()>,
) -> Result<RecordedUsage> {
    let mut out = RecordedUsage::default();
    let mut unpriced = UnpricedTally::default();
    super::reports::visit::<polylogue_model::UsageReport>(
        reader,
        selection,
        polylogue_model::reports::USAGE_REPORT,
        |_, at, value| {
            out.observations += 1;
            if value.measured_at.is_none() {
                out.untimed_observations += 1;
            }
            if value.measured_completion != Some(true) {
                out.unconfirmed_observations += 1;
                return Ok(());
            }
            out.measured_completion_observations += 1;
            let add = |sum: &mut Option<u64>, next: Option<u64>| -> Result<()> {
                if let Some(next) = next {
                    *sum = Some(sum.unwrap_or(0).checked_add(next).ok_or_else(|| {
                        crate::StoreError::stored_data("recorded usage sum exceeds u64")
                    })?);
                }
                Ok(())
            };
            add(&mut out.known_usage.input, value.usage.input)?;
            add(&mut out.known_usage.cached_input, value.usage.cached_input)?;
            add(&mut out.known_usage.cache_write, value.usage.cache_write)?;
            add(&mut out.known_usage.output, value.usage.output)?;
            add(&mut out.known_usage.reasoning, value.usage.reasoning)?;
            let cost = reader.archive().price_catalog().price_response(
                value.model.as_deref(),
                at,
                &value.usage,
            );
            let cost = match cost {
                Ok(cost) => {
                    let sum = out.known_api_cost.map_or(0, Amount::nusd);
                    out.known_api_cost = Some(Amount(sum.checked_add(cost).ok_or_else(|| {
                        crate::StoreError::stored_data(
                            "recorded API-equivalent cost exceeds i64 nano-USD",
                        )
                    })?));
                    Some(cost)
                }
                Err(reason) => {
                    out.unpriced_observations += 1;
                    unpriced.add(value.model.as_deref(), at, reason, 1);
                    None
                }
            };
            visit(at, &value, cost)?;
            Ok(())
        },
    )?;
    out.unpriced_models = unpriced.models();
    Ok(out)
}

fn mark_unknown(tokens: &mut TokensByKind, money: &mut Money, unknown: bool) {
    for token_kind in [
        &mut tokens.input,
        &mut tokens.cached_input,
        &mut tokens.cache_write,
        &mut tokens.output,
        &mut tokens.reasoning,
    ] {
        token_kind.response_total_unknown = unknown;
    }
    money.response_total_unknown = unknown;
}
