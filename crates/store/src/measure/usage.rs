//! Usage and API-equivalent cost over a selection's own model responses,
//! plus recorded usage parses and per-session totals at the own and
//! with-parents grains.
use super::{Members, Selection};
use crate::ConnExt as _;
use crate::query::fields::{STRUCTURAL_KINDS, hidden};
use crate::row::Columns;
use crate::{Reader, Result, SqlValue};
use polylogue_model::money::Amount;
use polylogue_model::price::Unpriced;
use serde::Serialize;
use std::collections::BTreeMap;

/// One kind of token: the sum over the messages that reported it, and how
/// many model messages did not.
#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TokenCount {
    pub tokens: u64,
    pub unknown_messages: u64,
    /// Unknown grouping prevents quantifying the missing request denominator.
    pub response_total_unknown: bool,
}

/// The four tokens plus cache writes, which some tools bill apart.
#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Eq, Serialize)]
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
#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Serialize)]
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

#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Serialize)]
pub struct ModelUsage {
    /// `None` for messages that name no model.
    pub model: Option<String>,
    pub messages: u64,
    pub tokens: TokensByKind,
    pub api_cost: Money,
}

/// Visible text only. No hidden instructions, repeated context or tool
/// overhead are inferred from an exported conversation.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct EstimatedUsage {
    pub validity: &'static str,
    pub method: &'static str,
    pub sessions: u64,
    pub input: u64,
    pub output: u64,
    pub api_cost: Option<Amount>,
    pub unpriced_responses: u64,
    pub unknown_boundary_items: u64,
    pub population: &'static str,
    pub cost_complete: bool,
}

#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Serialize)]
pub struct UsageMeasure {
    /// Recorded usage records, with known response rows and independent observations apart.
    pub grain: &'static str,
    /// Time bounds select source record times, not API spend times.
    pub timed_by: &'static str,
    /// Physical sessions with messages or events in the selected window.
    pub sessions: u64,
    /// How membership was obtained before applying time and origin bounds.
    pub session_scope: &'static str,
    /// Included sessions with at least one structural parent. These can
    /// be selected directly too, and can overlap the compaction count.
    pub child_sessions: u64,
    pub compaction_sessions: u64,
    /// Response total, unknown when source items lack response boundaries.
    pub messages: Option<u64>,
    /// Known response rows; this subset is not the total when messages is None.
    pub known_response_messages: u64,
    pub unknown_boundary_items: u64,
    /// Stored assistant contributions written by a model, not API requests.
    pub recorded_model_items: u64,
    pub recorded_usage: RecordedUsage,
    pub estimated: Option<EstimatedUsage>,
    /// Responses whose cache write lifetime was not specified.
    pub assumed_cache_lifetime: u64,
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

fn visible_usage(reader: &Reader<'_>, selection: &Selection<'_>) -> Result<Option<EstimatedUsage>> {
    use polylogue_model::{
        Usage,
        read::{TOKEN_ESTIMATOR, estimate_tokens},
    };
    let mut total = EstimatedUsage {
        validity: "estimated",
        method: TOKEN_ESTIMATOR,
        sessions: 0,
        input: 0,
        output: 0,
        api_cost: None,
        unpriced_responses: 0,
        unknown_boundary_items: 0,
        population: "visible_own_text",
        cost_complete: false,
    };
    let (cond, mut params) = selection.condition();
    let conn = reader.conn()?;
    let mut origins = Vec::new();
    let mut names = conn.prepare_cached("SELECT DISTINCT origin FROM session")?;
    for origin in names.query_map([], |row| row.get::<_, String>("origin"))? {
        let origin = origin?;
        if polylogue_sources::origin::by_name(&origin).is_some_and(|o| o.web.is_some()) {
            params.to_mut().push(SqlValue::Text(origin));
            origins.push(format!("?{}", params.len()));
        }
    }
    if origins.is_empty() {
        return Ok(None);
    }
    // A time cut through an otherwise metered session must not turn it
    // into an unmetered conversation.
    let mut sql = conn.prepare(&format!(
        "WITH candidates AS (
             SELECT DISTINCT m.session_pk AS pk FROM message m JOIN session s ON s.pk=m.session_pk
              WHERE {cond} AND s.origin IN ({}) AND m.written_by IN ('human','model')
         ), unmetered AS MATERIALIZED (
           SELECT s.pk FROM candidates s
             WHERE NOT EXISTS (SELECT 1 FROM message x WHERE x.session_pk=s.pk AND
                (x.input_tokens IS NOT NULL OR x.output_tokens IS NOT NULL OR x.reasoning_tokens IS NOT NULL
                 OR x.cache_read_tokens IS NOT NULL OR x.cache_write_tokens IS NOT NULL OR x.provider_cost_nusd IS NOT NULL))
             AND NOT EXISTS (SELECT 1 FROM event e WHERE e.session_pk=s.pk AND e.kind='usage_report')
         )
         SELECT m.id,m.session_pk,m.written_by,m.model,m.at, ({}) AS unknown_boundary FROM unmetered s JOIN message m ON m.session_pk=s.pk
          WHERE {cond} AND {} AND m.written_by IN ('human','model')
          ORDER BY m.session_pk,m.session_order,m.id",origins.join(","), crate::session_sql::response_boundary_unknown("m"), crate::session_sql::own_messages("m", None)))?;
    let mut rows = sql.query(rusqlite::params_from_iter(params.iter()))?;
    let mut previous = None;
    let mut pending = 0;
    while let Some(row) = rows.next()? {
        reader.check()?;
        let session: i64 = row.get("session_pk")?;
        let id: String = row.get("id")?;
        let human = row.get::<_, String>("written_by")? == "human";
        let Some(text) = reader.message_text(&id)?.filter(|text| !text.is_empty()) else {
            if !human {
                pending = 0;
            }
            continue;
        };
        if previous != Some(session) {
            previous = Some(session);
            total.sessions += 1;
            pending = 0;
        }
        let n = estimate_tokens(&text) as u64;
        if human {
            total.input += n;
            pending += n;
            continue;
        }
        total.output += n;
        if row.get::<_, bool>("unknown_boundary")? {
            total.unknown_boundary_items += 1;
            pending = 0;
            continue;
        }
        let tokens = Usage {
            input: Some(std::mem::take(&mut pending)),
            output: Some(n),
            ..Usage::default()
        };
        let model: Option<String> = row.get("model")?;
        if let Some(cost) =
            reader
                .archive()
                .price_catalog()
                .cost_nusd(model.as_deref(), row.get("at")?, &tokens)
        {
            let sum = total
                .api_cost
                .map_or(0, |amount| amount.0)
                .checked_add(cost)
                .ok_or_else(|| crate::StoreError::stored_data("estimated cost overflow"))?;
            total.api_cost = Some(Amount(sum));
        } else {
            total.unpriced_responses += 1;
        }
    }
    Ok((total.sessions > 0).then_some(total))
}

/// The same bounded own responses as usage, optionally narrowed by model.
pub(super) fn responses_query(selection: &Selection<'_>, model: &str) -> (String, Vec<SqlValue>) {
    let (condition, mut params) = selection.condition();
    let mut conditions = vec![own_responses(), condition];
    match model {
        "" => {}
        "unknown" => conditions.push("m.model IS NULL".into()),
        name => {
            params.to_mut().push(SqlValue::Text(name.to_owned()));
            conditions.push(format!("m.model = ?{}", params.len()));
        }
    }
    (
        format!(
            "SELECT m.id AS id, s.id AS session, m.at AS at, m.model AS model,
           m.input_tokens AS input_tokens, m.cache_read_tokens AS cache_read_tokens,
           m.cache_write_tokens AS cache_write_tokens, m.output_tokens AS output_tokens,
           m.reasoning_tokens AS reasoning_tokens, {cost} AS cost_nusd,
           m.provider_cost_nusd AS provider_cost_nusd,
           coalesce(m.at, {untimed}) AS time_order
         FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE {}",
            conditions.join(" AND "),
            untimed = i64::MAX,
            cost = crate::cost::COST,
        ),
        params.into_owned(),
    )
}

/// Every token kind's sum with its unknown count, then the catalog cost and
/// the provider-reported charge, each with its known and unknown counts.
/// The cost is priced twice per row (its sum and its count); its unknown
/// count is the rest of the rows ([`row`]).
static TOKEN_SUMS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "
    count(*),
    coalesce(sum(m.input_tokens), 0), sum(m.input_tokens IS NULL),
    coalesce(sum(m.cache_read_tokens), 0), sum(m.cache_read_tokens IS NULL),
    coalesce(sum(m.cache_write_tokens), 0), sum(m.cache_write_tokens IS NULL),
    coalesce(sum(m.output_tokens), 0), sum(m.output_tokens IS NULL),
    coalesce(sum(m.reasoning_tokens), 0), sum(m.reasoning_tokens IS NULL),
    sum({cost}) AS api_cost, count({cost}),
    count(*) FILTER (WHERE m.cache_write_tokens>0 AND m.cache_write_long_tokens IS NULL
        AND m.cache_write_5m_tokens IS NULL) AS assumed_cache_lifetime,
    sum(m.provider_cost_nusd), count(m.provider_cost_nusd)",
        cost = crate::cost::COST
    )
});

/// Every timed item of a session: a session is in a selection by the times
/// of its messages and events.
const SESSION_TIMES: &str =
    "(SELECT session_pk,at FROM message UNION ALL SELECT session_pk,at FROM event)";

#[derive(Default)]
struct Row {
    assumed_cache_lifetime: u64,
    messages: u64,
    tokens: TokensByKind,
    api: Money,
    reported: Money,
}

impl Row {
    /// Model groups partition the same responses, including the group
    /// without a model name. Add known amounts before marking uncertainty
    /// that belongs to the entire selection.
    fn include(&mut self, group: &Self) -> Result<()> {
        self.messages += group.messages;
        self.assumed_cache_lifetime += group.assumed_cache_lifetime;
        let (a, b) = (&mut self.tokens, &group.tokens);
        for (total, part) in [
            (&mut a.input, &b.input),
            (&mut a.cached_input, &b.cached_input),
            (&mut a.cache_write, &b.cache_write),
            (&mut a.output, &b.output),
            (&mut a.reasoning, &b.reasoning),
        ] {
            total.tokens = total
                .tokens
                .checked_add(part.tokens)
                .ok_or_else(|| crate::StoreError::stored_data("token total overflow"))?;
            total.unknown_messages += part.unknown_messages;
        }
        for (total, part) in [
            (&mut self.api, &group.api),
            (&mut self.reported, &group.reported),
        ] {
            if let Some(Amount(value)) = part.known {
                let previous = total.known.map_or(0, |amount| amount.0);
                total.known =
                    Some(Amount(previous.checked_add(value).ok_or_else(|| {
                        crate::StoreError::stored_data("usage cost overflow")
                    })?));
            }
            total.priced_messages += part.priced_messages;
            total.unpriced_messages += part.unpriced_messages;
        }
        Ok(())
    }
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
            unpriced_messages: u(0)? - priced,
            response_total_unknown: false,
        })
    };
    Ok(Row {
        assumed_cache_lifetime: r.get("assumed_cache_lifetime")?,
        messages: u(0)?,
        tokens: TokensByKind {
            input: token_count(1)?,
            cached_input: token_count(3)?,
            cache_write: token_count(5)?,
            output: token_count(7)?,
            reasoning: token_count(9)?,
        },
        api: money(11)?,
        reported: money(14)?,
    })
}

/// Tokens by kind and cost over the selection, at the own grain: each model
/// response once, however many sessions show it.
pub fn usage(reader: &Reader<'_>, selection: &Selection) -> Result<UsageMeasure> {
    let (cond, params) = selection.condition();
    let conn = reader.conn()?;
    let mut total = Row::default();
    let mut by_model = vec![];
    let mut stmt = conn.prepare(&format!(
        "SELECT m.model, {} FROM message m WHERE {} AND {cond}
         GROUP BY m.model ORDER BY api_cost DESC NULLS LAST, count(*) DESC",
        *TOKEN_SUMS,
        own_responses()
    ))?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        Ok((r.get::<_, Option<String>>(0)?, row(r, 1)?))
    })?;
    for x in rows {
        let (model, x) = x?;
        total.include(&x)?;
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
    // Collapse timed records before looking up links, kind and visibility.
    // Event-only sessions belong to the same denominator for all four counts.
    let (sessions, child_sessions, compaction_sessions, hidden_sessions) = conn.query_row(
        &format!(
            "SELECT count(*),
                    count(*) FILTER (WHERE EXISTS (
                        SELECT 1 FROM session_link l WHERE l.child_id=s.id AND l.kind IN ({STRUCTURAL_KINDS}))),
                    count(*) FILTER (WHERE s.kind='compaction'),
                    count(*) FILTER (WHERE {})
             FROM (SELECT DISTINCT m.session_pk FROM {SESSION_TIMES} m WHERE {cond}) selected
             CROSS JOIN session s ON s.pk=selected.session_pk",
            hidden("s")
        ),
        rusqlite::params_from_iter(params.iter()),
        |r| <(u64,u64,u64,u64)>::try_from(r),
    )?;
    Ok(UsageMeasure {
        grain: "own",
        timed_by: "source_record_time",
        sessions,
        session_scope: match selection.members {
            Members::Archive => "all",
            Members::One(_) | Members::Ordered { .. } => "selected",
            Members::Stored { .. } | Members::Query(..) => "selected_with_descendants",
        },
        child_sessions,
        compaction_sessions,
        messages: (!unknown).then_some(total.messages),
        known_response_messages: total.messages,
        unknown_boundary_items,
        recorded_model_items: total.messages + unknown_boundary_items,
        recorded_usage,
        estimated: visible_usage(reader, selection)?,
        assumed_cache_lifetime: total.assumed_cache_lifetime,
        tokens: total.tokens,
        api_cost: total.api,
        reported_cost: total.reported,
        price_catalog: catalog.version.clone(),
        by_model,
        unpriced_models,
        hidden_sessions,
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

fn unpriced_responses(
    reader: &Reader<'_>,
    condition: &str,
    params: &[SqlValue],
) -> Result<Vec<UnpricedModel>> {
    let conn = reader.conn()?;
    let mut tally = UnpricedTally::default();
    let mut responses = conn.prepare(&format!(
        "SELECT m.model, m.at, {} FROM message m
         WHERE m.model IS NOT NULL AND {condition}",
        crate::cost::USAGE_COLUMNS
    ))?;
    tally.responses(
        reader.archive().price_catalog(),
        responses.query(rusqlite::params_from_iter(params.iter()))?,
    )?;
    Ok(tally.models())
}

impl UnpricedTally {
    /// A response without token counts is unmeasured, and is counted only
    /// under a model the catalog does not know.
    fn responses(
        &mut self,
        catalog: &polylogue_model::Catalog,
        mut rows: rusqlite::Rows<'_>,
    ) -> Result<()> {
        while let Some(row) = rows.next()? {
            let model: String = row.get(0)?;
            let at: Option<i64> = row.get(1)?;
            let usage = crate::cost::usage_at(row, 2)?;
            if usage.input.is_none() || usage.output.is_none() {
                if !catalog.knows(&model) {
                    self.add(Some(&model), at, Unpriced::UnknownModel, 1);
                }
            } else if let Err(reason) = catalog.price_response(Some(&model), at, &usage) {
                self.add(Some(&model), at, reason, 1);
            }
        }
        Ok(())
    }

    /// A group has a count but no exact timestamp. It can add unknown
    /// responses once a real response already bounds every time here.
    /// Commit only after all groups agree, as fallback reads the whole session.
    fn count_groups(
        &mut self,
        catalog: &polylogue_model::Catalog,
        mut groups: rusqlite::Rows<'_>,
        since: i64,
        upper: Option<i64>,
    ) -> Result<bool> {
        let mut counts = Vec::new();
        while let Some(row) = groups.next()? {
            let model: String = row.get(0)?;
            let at = row.get::<_, i64>(1)?.checked_mul(DAY_MS);
            if !catalog.knows(&model) {
                let key = (model, Unpriced::UnknownModel);
                let latest = self.0.get(&key).and_then(|(_, at)| *at);
                if at.is_none_or(|start| start < since)
                    || upper.is_none_or(|end| latest < Some(end))
                {
                    return Ok(false);
                }
                counts.push((key, row.get::<_, u64>(12)?));
                continue;
            }
            let usage = crate::cost::usage_at(row, 4)?;
            if usage.input.is_some() && usage.output.is_some() {
                let band: u64 = row.get(3)?;
                if row.get::<_, i64>(2)? != 0
                    || at.is_none()
                    || catalog
                        .price_tokens(Some(&model), at, &usage, band + 1)
                        .is_err()
                {
                    return Ok(false);
                }
            }
        }
        for (key, count) in counts {
            self.0.entry(key).or_default().0 += count;
        }
        Ok(true)
    }
}

const DAY_MS: i64 = 86_400_000;

/// The responses at or after `since` (Unix ms) whose cost the price catalog
/// leaves unknown, by model and reason, most first. The current inputs fold
/// takes the greatest message start across all branches, including copies.
/// Visit recent sessions first to establish exact timestamps early. Even
/// an old or undated session needs checking if that fold is stale.
pub fn unpriced_models_since(reader: &Reader<'_>, since: i64) -> Result<Vec<UnpricedModel>> {
    let condition = format!(
        "m.at >= ?1 AND m.role = 'assistant' AND m.written_by = 'model' AND {}",
        crate::session_sql::counted_once("m")
    );
    let catalog = reader.archive().price_catalog();
    if !catalog.fits_prompt_bands() {
        return unpriced_responses(reader, &condition, &[SqlValue::Int(since)]);
    }
    let conn = reader.conn()?;
    let mut sessions = conn.prepare(&format!(
        "SELECT s.pk, {tokens},
                CASE WHEN {inputs} AND NOT EXISTS (SELECT 1 FROM session_url u WHERE u.session_pk=s.pk)
                     THEN s.last_active_at END
         FROM session s INDEXED BY session_last_active
         WHERE s.last_active_at>=?1 OR NOT {inputs}
         ORDER BY s.last_active_at DESC",
        inputs = crate::session_sql::current("s","inputs"),
        tokens = crate::session_sql::current("s","tokens")
    ))?;
    let mut groups = conn.prepare(
        "SELECT model,day,state,prompt_band,input,output,cache_read,cache_write,reasoning,
                cache_write_long,service_tier,speed,responses
         FROM session_tokens INDEXED BY session_pricing
         WHERE session_pk=?1 AND day>=?2 AND model IS NOT NULL",
    )?;
    let mut messages = conn.prepare(&format!(
        "SELECT m.model, m.at, {} FROM message m INDEXED BY message_session
         WHERE m.session_pk=?2 AND m.model IS NOT NULL AND {condition}",
        crate::cost::USAGE_COLUMNS
    ))?;
    let mut tally = UnpricedTally::default();
    let mut rows = sessions.query([since])?;
    while let Some(row) = rows.next()? {
        let session: i64 = row.get(0)?;
        if row.get::<_, bool>(1)?
            && tally.count_groups(
                catalog,
                groups.query([session, since.div_euclid(DAY_MS)])?,
                since,
                row.get(2)?,
            )?
        {
            continue;
        }
        tally.responses(catalog, messages.query([since, session])?)?;
    }
    Ok(tally.models())
}

/// One session's usage at both grains: `own` counts the responses
/// stored in the session, each response once across the archive; `with_parents`
/// counts what the session shows, the responses it inherited through fork
/// and resume included, so a resumed session's figures with parents repeat its
/// parent's.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionUsage {
    pub session: String,
    pub own: Totals,
    pub with_parents: Totals,
}

#[derive(Debug, Clone, Default, PartialEq)]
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
    let (cond, params) = selection.member_condition("s.pk")?;
    let conn = reader.conn()?;
    let mut stmt = conn.prepare(&format!(
        "SELECT s.pk, s.id, {} FROM session s WHERE {cond} ORDER BY s.started_at, s.id",
        crate::session_sql::may_inherit("s")
    ))?;
    let mut rows = stmt.query(rusqlite::params_from_iter(params.iter()))?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let pk: crate::row::SessionPk = row.get(0)?;
        let sid: polylogue_model::SessionId = row.id(1)?;
        let may_inherit: bool = row.get(2)?;
        let mut own = totals(reader, "m.session_pk = ?1", SqlValue::Int(pk.0))?;
        let own_scope = Selection::one(pk.0);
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
                SqlValue::Text(keys),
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
fn totals(reader: &Reader<'_>, cond: &str, value: SqlValue) -> Result<Totals> {
    let params = [value];
    let mut x = reader
        .conn()?
        .prepare_cached(&format!(
            "SELECT {} FROM message m WHERE {} AND {cond}",
            *TOKEN_SUMS,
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
#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Serialize)]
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

pub(super) fn unknown_items(reader: &Reader<'_>, cond: &str, params: &[SqlValue]) -> Result<u64> {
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
