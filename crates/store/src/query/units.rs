//! Store's projection of the query unit declarations. The compiler reads a
//! unit's table, key, default columns, order, time window, relations, text
//! search and parent rows here. Query owns the shared declarations and the
//! published field names.
//!
//! Templates name the unit's aliases as `{s}` session, `{m}` message, `{b}`
//! block, `{t}` tool call, `{cb}` its call block and `{r}` the unit's own
//! row (see [`Aliases`]). A relation's templates name the related unit's
//! aliases with an `n` prefix (`{ns}`, `{nt}`, `{nr}`, …), its FROM clause as
//! `{from}` and the condition on it as `{cond}`.

use super::fields::STRUCTURAL_KINDS;
use super::orders;
use crate::content::EVENT_DATA_SQL;
use crate::query::compile::ColKind;
use crate::query::fields::{self, Aliases, CALL_OUTCOME_VALUE, Expr};
pub use polylogue_query::defaults::DefaultId;
pub use polylogue_query::units::Unit;

/// Where a source that groups another table's rows takes a condition on them.
const WITHIN: &str = "{within}";

/// Stands for the JSON array of a page's keys until the statement that
/// reads its rows binds it.
pub(super) const PAGE_KEYS: &str = "{page}";

pub struct UnitSpec {
    pub from: Expr,
    /// The row key, `_pk` in the output. It can change when the index is
    /// rebuilt.
    pub key: &'static str,
    /// The terms that name one row, unchanged by an index rebuild; the last
    /// terms of every order, each compared by its own type, so the order is
    /// total and pages continue after a rebuild. Never the row key, and
    /// never bytes, which a cursor cannot carry.
    pub identity: &'static [&'static str],
    /// The default columns: name, SQL template, kind.
    pub columns: &'static [(&'static str, Expr, ColKind)],
    /// The time rows are ordered by.
    pub time: &'static str,
    pub newest_first: bool,
    /// Rows at the same time keep session order: the ordering input, the
    /// record's offset in it, then the message ID.
    pub session_order: bool,
    /// The default order is the identity alone: the unit has no time of its
    /// own, so a key its rows hold for good orders it.
    pub order_by_identity: bool,
    /// The expression naming the row's session key (`session.pk`).
    pub session_pk: &'static str,
    /// For a unit not in one session: its rows related to the sessions
    /// `{sessions}` selects.
    pub session_scope: Option<&'static str>,
    /// How words search this unit's rows.
    pub search: Search,
    pub relations: &'static [Relation],
    /// The column tying a row to a parent row of another unit, for
    /// `exists` and attached rows: a block's or tool call's message. Rows
    /// of a unit not listed relate through their session.
    pub parents: &'static [(Unit, &'static str)],
}

/// Which full-text index a term searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Index {
    /// `text` blocks written by a person or a model.
    Prose,
    /// `thinking` blocks.
    Thinking,
    /// Tool output.
    Output,
}

/// How words search a unit's rows.
pub enum Search {
    /// Words do not search this unit.
    None,
    /// Full-text hits related to the row, as a condition and a rank (lower
    /// is better), or `None` when the index does not apply to the unit.
    /// Which words search it is the query unit's declaration.
    Hits {
        rows: fn(&Aliases, &Hits<'_>) -> Option<HitRelation>,
    },
    /// Each word is a substring of this column: notes are few and live in
    /// authored.db, outside the full-text index.
    Substring(&'static str),
}

/// The full-text hits of one search: the CTE holding them, `(text_id, rank)`
/// for tool output and [`crate::search::prose_hits`] for prose, and the
/// index searched.
pub struct Hits<'a> {
    pub cte: &'a str,
    pub index: Index,
    pub rank: HitRank,
    /// The scope's candidate blocks, when the scope drives the search.
    pub scope: Option<&'a str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HitRank {
    None,
    Score,
    Source,
}

/// The blocks a search hit: `from`, ending in a condition, and what each
/// row's block, message, session and time are.
struct HitBlocks {
    ctes: Vec<String>,
    from: String,
    block: &'static str,
    message: &'static str,
    session: &'static str,
    at: &'static str,
}

/// The condition that block alias `b` holds searched tool output.
pub(crate) fn output_block(b: &str) -> String {
    format!("{b}.kind IN ('tool_result','tool_call')")
}

impl Hits<'_> {
    /// The kind of prose entry `unit` is searched by, and the conditions on
    /// it: a session is found by the messages it shows, and plain words
    /// find no harness prompt.
    pub(crate) fn prose(
        index: Index,
        unit: Unit,
    ) -> Option<(crate::search::prose::Kind, &'static str)> {
        use crate::search::prose::Kind;
        Some(match (index, unit) {
            (Index::Output, _) => return None,
            (Index::Prose, Unit::Documents) => (Kind::Document, ""),
            (Index::Prose, Unit::Sessions) => {
                (Kind::Text, " AND prose_hit.eligible=1 AND prose_hit.own=1")
            }
            (Index::Prose, Unit::Messages) => (Kind::Text, " AND prose_hit.eligible=1"),
            (Index::Prose, _) => (Kind::Text, ""),
            (Index::Thinking, Unit::Sessions) => (Kind::Thinking, " AND prose_hit.own=1"),
            (Index::Thinking, _) => (Kind::Thinking, ""),
        })
    }

    /// The hit blocks; of tool output every block holding a matching text,
    /// or, when the scope drives, only the in-scope candidate blocks, so a
    /// text shared far outside the scope is never expanded. `own` keeps the
    /// messages their sessions show.
    fn blocks(&self, own: bool) -> HitBlocks {
        if self.index != Index::Output {
            return HitBlocks {
                ctes: vec![],
                from: format!("FROM {} h WHERE true", self.cte),
                block: "h.block",
                message: "h.message",
                session: "h.session",
                at: "h.at",
            };
        }
        let (ctes, found) = match self.scope {
            None => (
                vec![],
                format!(
                    "FROM {} h CROSS JOIN block xb ON xb.text_id=h.text_id",
                    self.cte
                ),
            ),
            Some(candidates) => {
                let blocks = format!("{}_blocks", self.cte);
                let cte = format!(
                    "{blocks} AS NOT MATERIALIZED (\
                     SELECT b.pk AS block,h.rank FROM {candidates} e CROSS JOIN block b ON b.pk=e.block \
                     CROSS JOIN {} h ON h.text_id=b.text_id)",
                    self.cte
                );
                (
                    vec![cte],
                    format!("FROM {blocks} h CROSS JOIN block xb ON xb.pk=h.block"),
                )
            }
        };
        let own = if own {
            format!(" AND {}", fields::own_messages("xm", None))
        } else {
            String::new()
        };
        HitBlocks {
            ctes,
            from: format!(
                "{found} CROSS JOIN message xm ON xm.pk=xb.message_pk WHERE {}{own}",
                output_block("xb")
            ),
            block: "xb.pk",
            message: "xm.pk",
            session: "xm.session_pk",
            at: "xm.at",
        }
    }
}

/// Membership, rank and chosen-source expressions from shared hit relations.
pub struct HitRelation {
    pub ctes: Vec<String>,
    /// The hit relation used when only membership is read, under the
    /// same name as the ranked relation tested by `condition`.
    pub matching: Option<String>,
    pub condition: String,
    pub rank: Option<String>,
    pub source: Option<HitSource>,
}

#[derive(Debug, Clone)]
pub struct HitSource {
    pub block: String,
    pub at: String,
}

fn documents_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    if h.index != Index::Prose {
        return None;
    }
    let (cte, pk) = (h.cte, format!("{}.pk", a.row));
    Some(HitRelation {
        ctes: vec![],
        matching: None,
        condition: format!("{pk} IN (SELECT message FROM {cte})"),
        rank: (h.rank != HitRank::None)
            .then(|| format!("(SELECT min(h.rank) FROM {cte} h WHERE h.message={pk})")),
        source: None,
    })
}

fn sessions_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    let sessions = format!("{}_sessions", h.cte);
    let HitBlocks {
        mut ctes,
        from: eligible,
        block,
        message,
        session,
        at,
    } = h.blocks(true);
    let parents = format!(
        "CROSS JOIN session cs ON cs.pk=child.hit_session \
         CROSS JOIN session_link l ON l.child_id=cs.id AND l.kind IN ({STRUCTURAL_KINDS}) \
         CROSS JOIN session parent ON parent.id=l.parent_id"
    );
    let matching = || {
        format!(
            "{sessions} AS (WITH RECURSIVE ancestors(hit_session) AS (\
             SELECT {session} {eligible} UNION \
             SELECT parent.pk FROM ancestors child {parents}) \
             SELECT hit_session AS session_pk FROM ancestors)"
        )
    };
    // Find the owning sessions from the hits, then their subagent ancestors.
    // A session's best own source suffices for every ancestor. UNION over
    // the session and kept score/source bounds cycles and shared descendants.
    // Recursive expansion stays driven by those hits even after ANALYZE.
    let source = h.rank == HitRank::Source;
    let rows = if source {
        let own = crate::search::best_source("candidates", "hit_session");
        let inherited = crate::search::best_source("ancestors", "hit_session");
        format!(
            "{sessions} AS MATERIALIZED (WITH RECURSIVE \
             candidates AS MATERIALIZED (SELECT {session} AS hit_session,{block} AS block,{at} AS at,{message} AS message,h.rank \
               {eligible}), \
             owned AS MATERIALIZED ({own}), \
             ancestors(hit_session,block,at,message,rank) AS (\
               SELECT hit_session,block,at,message,rank FROM owned UNION \
               SELECT parent.pk,child.block,child.at,child.message,child.rank FROM ancestors child {parents}) \
             SELECT hit_session AS session_pk,block,at,rank FROM ({inherited}))"
        )
    } else {
        matching()
    };
    ctes.push(rows);
    Some(HitRelation {
        ctes,
        matching: source.then(matching),
        // A missing related session has no hits, including under NOT.
        condition: format!(
            "({s}.pk IS NOT NULL AND {s}.pk IN (SELECT session_pk FROM {sessions}))",
            s = a.s
        ),
        rank: source.then(|| {
            format!(
                "(SELECT rank FROM {sessions} h WHERE h.session_pk={}.pk)",
                a.s
            )
        }),
        source: source.then(|| HitSource {
            block: format!(
                "(SELECT block FROM {sessions} h WHERE h.session_pk={}.pk)",
                a.s
            ),
            at: format!(
                "(SELECT at FROM {sessions} h WHERE h.session_pk={}.pk)",
                a.s
            ),
        }),
    })
}

fn messages_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    if h.rank == HitRank::Source {
        let HitBlocks {
            mut ctes,
            from: eligible,
            block,
            message,
            at,
            ..
        } = h.blocks(false);
        let found = format!("{}_messages", h.cte);
        // All blocks of a message share its timestamp and stable ID.
        // Only score and block can break a tie within this partition.
        ctes.push(format!(
            "{found} AS MATERIALIZED (SELECT hit_message,block,at,rank FROM (\
             SELECT {message} AS hit_message,{block} AS block,{at} AS at,h.rank,\
             row_number() OVER(PARTITION BY {message} ORDER BY h.rank,{block}) AS choice \
             {eligible}) WHERE choice=1)"
        ));
        return Some(HitRelation {
            // Counts and set stages need membership alone.
            ctes,
            matching: Some(format!(
                "{found} AS (SELECT {message} AS hit_message {eligible})"
            )),
            condition: format!("{}.pk IN (SELECT hit_message FROM {found})", a.m),
            rank: Some(format!(
                "(SELECT rank FROM {found} h WHERE h.hit_message={}.pk)",
                a.m
            )),
            source: Some(HitSource {
                block: format!(
                    "(SELECT block FROM {found} h WHERE h.hit_message={}.pk)",
                    a.m
                ),
                at: format!("(SELECT at FROM {found} h WHERE h.hit_message={}.pk)", a.m),
            }),
        });
    }
    let HitBlocks { from, message, .. } = h.blocks(false);
    let m = &a.m;
    Some(HitRelation {
        ctes: vec![],
        matching: None,
        condition: format!("{m}.pk IN (SELECT {message} {from})"),
        rank: (h.rank == HitRank::Score)
            .then(|| format!("(SELECT min(h.rank) {from} AND {message}={m}.pk)")),
        source: None,
    })
}

fn blocks_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    let (cte, b) = (h.cte, &a.b);
    // A hit names the block, or the text that tool output blocks share.
    let (condition, key, held) = if h.index == Index::Output {
        (format!(" AND {}", output_block(b)), "text_id", "text_id")
    } else {
        (String::new(), "block", "pk")
    };
    Some(HitRelation {
        ctes: vec![],
        matching: None,
        condition: format!("({b}.{held} IN (SELECT {key} FROM {cte}){condition})"),
        rank: (h.rank != HitRank::None)
            .then(|| format!("(SELECT h.rank FROM {cte} h WHERE h.{key}={b}.{held})")),
        source: None,
    })
}

fn tool_call_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    if h.index != Index::Output {
        return None;
    }
    // Find the calls from the hits: a hit's block is the call's own or
    // holds its result.
    let calls = format!("{}_calls", h.cte);
    let relation = |rank: &str| {
        let hits = format!(
            "FROM {} h CROSS JOIN block xb ON xb.text_id=h.text_id",
            h.cte
        );
        format!(
            "SELECT t.pk AS call{rank} {hits} \
             CROSS JOIN tool_call t ON t.call_block_pk=xb.pk \
             UNION ALL SELECT t.pk AS call{rank} {hits} \
             CROSS JOIN message xm ON xm.pk=xb.message_pk \
             CROSS JOIN tool_call t ON t.result_message_id=xm.id AND t.result_position=xb.position"
        )
    };
    let matching = format!("{calls} AS MATERIALIZED ({})", relation(""));
    let pk = format!("{}.pk", a.t);
    let ranked = h.rank != HitRank::None;
    Some(HitRelation {
        ctes: vec![if ranked {
            format!(
                "{calls} AS MATERIALIZED (SELECT call,min(rank) AS rank FROM ({}) GROUP BY call)",
                relation(",h.rank")
            )
        } else {
            matching.clone()
        }],
        matching: ranked.then_some(matching),
        // A missing related call has no output, including under NOT.
        condition: format!("({pk} IS NOT NULL AND {pk} IN (SELECT call FROM {calls}))"),
        rank: ranked.then(|| format!("(SELECT rank FROM {calls} h WHERE h.call={pk})")),
        source: None,
    })
}

/// A `prefix.FIELD` path from one unit to another.
pub struct Relation {
    pub prefix: &'static str,
    pub target: Unit,
    pub via: Via,
}

pub enum Via {
    /// The target is read through the unit's own aliases.
    Same,
    /// A session joined under another alias (`{r}p`, a link's parent).
    Session(&'static str),
    /// A correlated subquery over the target: the condition template, and
    /// the value template (`{e}` the target's expression) when the related
    /// field can be grouped or sorted by.
    Exists {
        cond: &'static str,
        value: Option<&'static str>,
    },
}

impl UnitSpec {
    pub fn from(&self, a: &Aliases) -> String {
        self.from_within(a, "")
    }

    /// The FROM clause with `condition` (` AND …`, or nothing) on the calls
    /// a file's row groups ([`Self::groups_calls`]). SQLite carries no
    /// condition with a subquery into a grouped source by itself, and would
    /// group every call of the archive before testing one session.
    pub fn from_within(&self, a: &Aliases, condition: &str) -> String {
        self.from.render(a, 0).replace(WITHIN, condition)
    }

    /// The unit's rows group tool calls, read as `ft`, by their session:
    /// a condition on the session alone holds for every call of a group or
    /// for none, so it can also choose the calls that are grouped.
    pub fn groups_calls(&self) -> bool {
        matches!(self.from, Expr::Template(t) if t.contains(WITHIN))
    }

    /// The FROM clause for reading given rows by their key: the same joins
    /// without the order a walk in time order forces on them, so the key's
    /// table can lead (a block's page reads its blocks, not every message).
    pub fn keyed_from(&self, a: &Aliases) -> String {
        self.from(a).replace(" CROSS JOIN ", " JOIN ")
    }

    /// [`Self::keyed_from`] for the rows whose keys [`PAGE_KEYS`] holds. A
    /// file's key is its first call, so only the sessions of those calls are
    /// grouped again.
    pub fn page_from(&self, a: &Aliases) -> String {
        if !self.groups_calls() {
            return self.keyed_from(a);
        }
        self.from_within(
            a,
            &format!(
                " AND ft.session_pk IN (SELECT opening.session_pk FROM json_each({PAGE_KEYS}) page \
                 CROSS JOIN tool_call opening ON opening.pk=page.value)"
            ),
        )
    }

    pub fn relation(&self, prefix: &str) -> Option<&'static Relation> {
        self.relations.iter().find(|r| r.prefix == prefix)
    }

    /// The unit's rows are a table's rows, read in an index's order, not
    /// computed from other rows.
    pub(crate) fn reads_a_table(&self) -> bool {
        matches!(self.from, Expr::Template(t) if !t.starts_with('('))
    }
}

/// A relation template over the outer aliases `a` and the target's `n`.
pub fn expand_pair(template: &str, a: &Aliases, n: &Aliases) -> String {
    let inner = template
        .replace("{ns}", &n.s)
        .replace("{nm}", &n.m)
        .replace("{ncb}", &n.cb)
        .replace("{nb}", &n.b)
        .replace("{nt}", &n.t)
        .replace("{nr}", &n.row);
    a.expand(&inner)
}

use Expr::Template as T;

macro_rules! search {
    (none) => {
        Search::None
    };
    (substring($column:literal)) => {
        Search::Substring($column)
    };
    (index($plain:literal, [$($rank:ident),*], $rows:ident)) => {
        Search::Hits { rows: $rows }
    };
}

// Keep the same call, block, message and session joins when only the
// direction of the walk changes.
macro_rules! call_rows {
    ($index:literal, $join:literal) => {
        concat!(
            "tool_call {t}",
            $index,
            $join,
            "block {cb} ON {cb}.pk = {t}.call_block_pk",
            $join,
            "message {m} ON {m}.pk = {cb}.message_pk",
            $join,
            "session {s} ON {s}.pk = {t}.session_pk"
        )
    };
}

const CALL_ROWS: &str = call_rows!("", " JOIN ");

pub(super) fn calls_by_time(a: &Aliases) -> String {
    a.expand(call_rows!(" INDEXED BY tool_call_time", " CROSS JOIN "))
}

macro_rules! store_units {
    ($($unit:ident $query:tt $store:tt)*) => {
        static UNITS: &[UnitSpec] = &[$(UnitSpec $store,)*];
    };
}

/// Whether `unit`'s rows are read from the query archive (queries.db). No
/// other unit, field or relation names that archive.
pub(crate) fn in_query_archive(unit: Unit) -> bool {
    matches!(unit, Unit::Queries | Unit::Runs)
}

/// Dense positions preserve ordering. Membership, citations and saved rows
/// identify the original block, even after the gaps in an export are filled.
/// Keep the ordinary integer key whenever the ordinal fits SQLite, otherwise
/// use its exact decimal representation instead of saturating at i64::MAX.
pub(super) fn identity_value(unit: Unit, part: usize, expression: &str, a: &Aliases) -> String {
    let block = match (unit, part) {
        (Unit::Blocks, 1) => &a.b,
        (Unit::ToolCalls, 1) => &a.cb,
        _ => return a.expand(expression),
    };
    format!(
        "CASE WHEN {block}.source_position IS NULL THEN {block}.position
             WHEN CAST(CAST({block}.source_position AS INTEGER) AS TEXT) = {block}.source_position
             THEN CAST({block}.source_position AS INTEGER) ELSE {block}.source_position END"
    )
}

/// Whether NULL is a value of this part of a row's identity. The writer
/// keeps one link for each reason, branch point and spawning call, none
/// included. Any other part is always known: without it two rows could be
/// taken for one.
pub(crate) fn none_identifies(unit: Unit, part: usize) -> bool {
    unit == Unit::SessionLinks
        && matches!(
            spec(unit).identity[part],
            "{r}.reason" | "{r}.branch_point" | "{r}.spawning_call"
        )
}

pub fn spec(unit: Unit) -> &'static UnitSpec {
    &UNITS[unit as usize]
}

fn session_repo(a: &Aliases) -> String {
    crate::places::attribution::session(&a.s, "repo")
}

fn display_title(a: &Aliases) -> String {
    crate::session_sql::display_title(&a.s)
}

const fn rel(prefix: &'static str, target: Unit, via: Via) -> Relation {
    Relation {
        prefix,
        target,
        via,
    }
}

fn not_hidden(a: &Aliases) -> String {
    format!("NOT {}", fields::hidden(&a.s))
}

fn maybe_session_visible(a: &Aliases) -> String {
    format!("({s}.pk IS NULL OR NOT {})", fields::hidden(&a.s), s = a.s)
}

/// Both grouped counts and direct posting counts require the default
/// message and action predicates. Only grouped counts also handle hidden sessions.
pub(super) fn call_visibility(defaults: &[DefaultId]) -> Option<bool> {
    use DefaultId::{CountedCalls, NotDuplicate, OnActivePath, Visible};
    let visible = defaults.contains(&Visible);
    let required = [NotDuplicate, OnActivePath, CountedCalls];
    (defaults.len() == required.len() + usize::from(visible)
        && required.iter().all(|id| defaults.contains(id)))
    .then_some(visible)
}

fn counts_as_action(a: &Aliases) -> String {
    fields::counts_as_action(&a.t)
}

fn current_annotation(a: &Aliases) -> String {
    fields::current_annotation(&a.row)
}

fn not_withdrawn(a: &Aliases) -> String {
    format!("NOT {}", fields::withdrawn_annotation(&a.row))
}

/// Finding a slot's stored file takes several lookups. Only the blocks that
/// carry a file, which few tool results do, are asked for theirs.
fn pastes_from(a: &Aliases) -> String {
    a.expand(&format!(
        "(SELECT * FROM event WHERE kind='prompt_history') {{r}}
         JOIN event_parse {{r}}p ON {{r}}p.pk={{r}}.statement_pk
         JOIN session {{s}} ON {{s}}.pk={{r}}.session_pk AND {{s}}.origin='claude-code'
         CROSS JOIN json_each(pl_pastes({EVENT_DATA_SQL})) {{r}}x"
    ))
}

fn attachments_from(a: &Aliases) -> String {
    a.expand(&format!(
        "message {{m}} CROSS JOIN block {{b}} ON {{b}}.message_pk={{m}}.pk AND {}
         JOIN session {{s}} ON {{s}}.pk={{m}}.session_pk
         CROSS JOIN json_each(pl_attachments({{m}}.id,
             coalesce({{b}}.source_position, CAST({{b}}.position AS TEXT)))) {{r}}",
        crate::query::fields::block_has_attachments("{b}")
    ))
}

fn sources_from(a: &Aliases) -> String {
    format!(
        "({}) {}",
        crate::read::sources::rows("pl_source_roots()"),
        a.row
    )
}

pub(crate) fn source_state(a: &Aliases, now: i64) -> String {
    a.expand(&crate::read::sources::state(&now.to_string()))
}

pub(crate) fn source_reason(a: &Aliases, now: i64) -> String {
    a.expand(&crate::read::sources::reason(&now.to_string()))
}

fn intervals_from(a: &Aliases) -> String {
    format!(
        "session_interval {r} JOIN session {s} ON {s}.pk={r}.session_pk AND {}",
        crate::session_sql::current(&a.s, "session_span"),
        r = a.row,
        s = a.s
    )
}
fn turns_from(a: &Aliases) -> String {
    format!(
        "{} {r} JOIN session {s} ON {s}.pk = {r}.session_pk",
        turns(),
        r = a.row,
        s = a.s
    )
}

/// Adjacent counted calls use the same complete session order as `seq`.
pub fn adjacent_call(a: &Aliases, previous: bool) -> String {
    let cmp = if previous { "<" } else { ">" };
    let dir = if previous { " DESC" } else { "" };
    let order = ["qm.session_order", "qm.id", "qb.position"];
    format!(
        "SELECT tq.pk FROM tool_call tq JOIN block qb ON qb.pk = tq.call_block_pk JOIN message qm ON qm.pk = qb.message_pk WHERE tq.session_pk = {}.session_pk AND {} AND {} AND ({}) {cmp} ({}) ORDER BY {} LIMIT 1",
        a.t,
        fields::own_messages("qm", None),
        fields::counts_as_action("tq"),
        order.join(", "),
        [
            format!("{}.session_order", a.m),
            format!("{}.id", a.m),
            format!("{}.position", a.cb)
        ]
        .join(", "),
        order
            .iter()
            .map(|term| format!("{term}{dir}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Position in the complete counted-call scope, before query filtering.
pub fn call_position(a: &Aliases) -> String {
    format!(
        "(SELECT count(*) FROM tool_call pt JOIN block pb ON pb.pk=pt.call_block_pk JOIN message pm ON pm.pk=pb.message_pk WHERE pt.session_pk={}.session_pk AND {} AND {} AND (pm.session_order,pm.id,pb.position) <= ({}.session_order,{}.id,{}.position))",
        a.t,
        fields::own_messages("pm", None),
        fields::counts_as_action("pt"),
        a.m,
        a.m,
        a.cb
    )
}

fn current_alternate(a: &Aliases) -> String {
    crate::alternates::current_sql(&a.row)
}

/// Where an import job stands at `now`, or its holder: the model's rule
/// over its events in order. A job always has its `started` event.
pub(crate) fn import_job_part(a: &Aliases, now: i64, part: &str) -> String {
    let fold = a.expand(&format!(
        "(SELECT pl_import_job('{part}',{now},{{r}}_ev.kind,{{r}}_ev.by,{{r}}_ev.at ORDER BY {order}) \
         FROM authored.import_job_event {{r}}_ev WHERE {{r}}_ev.job={{r}}.id)",
        order = crate::authored_records::event_order!("{r}.execution", "{r}_ev", ""),
    ));
    if part == "state" {
        format!("coalesce({fold},'waiting')")
    } else {
        fold
    }
}
pub(crate) fn import_job_state(a: &Aliases, now: i64) -> String {
    import_job_part(a, now, "state")
}
pub(crate) fn import_job_holder(a: &Aliases, now: i64) -> String {
    import_job_part(a, now, "claimed_by")
}
/// The web-chat turn a delivery carries and where it stands at `now`, by the
/// model's rule over its events in order; NULL for another delivery.
pub(crate) fn chat_turn(a: &Aliases, now: i64) -> String {
    a.expand(&format!(
        "(CASE WHEN {{r}}.chat IS NOT NULL THEN json_set((SELECT \
         pl_chat_turn({now},{{r}}.chat,{{r}}_ev.chat,{{r}}_ev.detail,{{r}}_ev.at ORDER BY {order}) \
         FROM (SELECT 1) LEFT JOIN authored.delivery_event {{r}}_ev ON {{r}}_ev.delivery={{r}}.id),\
         '$.text',pl_text({{r}}.body)) END)",
        order = crate::authored_records::event_order!("{r}.execution", "{r}_ev", ""),
    ))
}
pub(crate) fn chat_turn_state(a: &Aliases, now: i64) -> String {
    format!("json_extract({},'$.state')", chat_turn(a, now))
}

/// One of a job's counts as its latest event reports it.
macro_rules! import_job_count {
    ($column:literal) => {
        concat!(
            "(SELECT {r}_ev.",
            $column,
            " FROM authored.import_job_event {r}_ev WHERE {r}_ev.job={r}.id ORDER BY ",
            crate::authored_records::event_order!("{r}.execution", "{r}_ev", " DESC"),
            " LIMIT 1)"
        )
    };
}
pub(crate) use import_job_count;
pub(crate) const IMPORT_JOB_UPDATED: &str =
    concat!("coalesce(", import_job_count!("at"), ",{r}.created_at)");

/// One row per turn: along the active path (or file
/// order when it is unknown), a turn starts at a human prompt that does not
/// follow another prompt, or at a typed command, and runs until the next
/// such start; a session with no prompt is one turn. Duplicates are left out.
/// Usage has both row-value bounds so SQLite can seek each turn in `message_session`.
/// Encoded order keys start with 00 or 01, between the empty blob and FF.
/// Every turn of every session, as a subquery: the `turns` unit's rows.
pub fn turns() -> String {
    format!(
        "(WITH ordered AS (
           SELECT m.pk,m.id,m.session_pk,m.session_order,m.role,m.written_by,m.prompt_kind,m.at,m.on_active_path,
             (m.written_by='human') AS hp,
             coalesce(lag(m.written_by='human') OVER (PARTITION BY m.session_pk ORDER BY m.session_order,m.id),0) AS prev_hp,
             (SELECT count(*) FROM tool_call c JOIN block cb ON cb.pk=c.call_block_pk WHERE cb.message_pk=m.pk) AS tc,
             (SELECT count(*) FROM tool_call c JOIN block cb ON cb.pk=c.call_block_pk WHERE cb.message_pk=m.pk AND c.outcome='error') AS te
           FROM message m WHERE {own_messages} AND m.written_by IN ('human','model')
         ), numbered AS (
           SELECT o.*,
             sum(CASE WHEN o.hp AND (o.prompt_kind='command' OR NOT o.prev_hp) THEN 1 ELSE 0 END)
               OVER (PARTITION BY o.session_pk ORDER BY o.session_order,o.id ROWS UNBOUNDED PRECEDING) AS turn,
             row_number() OVER (PARTITION BY o.session_pk ORDER BY o.session_order,o.id) AS ord
           FROM ordered o
         ), grouped AS (
           SELECT tm.session_pk,tm.turn,min(tm.pk) AS pk,min(tm.session_order) AS first_order,
             substr(min(printf('%012d ',tm.ord)||tm.id),14) AS first_id,
             coalesce(substr(min(CASE WHEN tm.hp THEN printf('%012d ',tm.ord)||tm.id END),14),substr(min(printf('%012d ',tm.ord)||tm.id),14)) AS id,
             substr(max(CASE WHEN tm.hp THEN printf('%012d ',tm.ord)||tm.id END),14) AS last_prompt,
             max(CASE WHEN tm.hp THEN tm.at END) AS last_prompt_at,
             min(tm.at) AS start,max(tm.at) AS \"end\",sum(tm.hp) AS burst,
             json_group_array(tm.id ORDER BY tm.ord) FILTER (WHERE tm.hp) AS prompts,
             substr(min(printf('%012d ',tm.ord)||coalesce(tm.prompt_kind,'')),14)='command' AS slash_command,
             substr(max(CASE WHEN tm.role='assistant' AND tm.written_by='model' THEN printf('%012d ',tm.ord)||tm.id END),14) AS answer,
             CASE WHEN min(coalesce(tm.on_active_path,-1))<0 THEN 'unknown' ELSE 'active' END AS path,
             sum(tm.tc) AS tool_calls,sum(tm.te) AS errors
           FROM numbered tm GROUP BY tm.session_pk,tm.turn
         ), bounds AS (
           SELECT g.*,
             row_number() OVER (PARTITION BY g.session_pk ORDER BY g.turn)=1 AS first_turn,
             lead(g.first_order) OVER (PARTITION BY g.session_pk ORDER BY g.turn) AS next_order,
             lead(g.first_id) OVER (PARTITION BY g.session_pk ORDER BY g.turn) AS next_id
           FROM grouped g
         ) SELECT g.*,
           (SELECT count(*) FROM message ax WHERE ax.parent_id=g.last_prompt AND ax.role='assistant' AND ax.written_by='model') AS attempts,
           (SELECT min(lx.at) FROM message lx WHERE lx.session_pk=g.session_pk AND lx.role='assistant' AND lx.written_by='model' AND lx.at>=g.last_prompt_at)-g.last_prompt_at AS latency,
           (g.answer IS NULL AND g.turn=max(g.turn) OVER (PARTITION BY g.session_pk)) AS abandoned,
           sum({input_tokens}) AS input_tokens,sum({output_tokens}) AS output_tokens,
           sum({reasoning_tokens}) AS reasoning_tokens,
           sum(CASE WHEN {own_response} AND json_type(m.attrs_json,'$.production.thinking_ms')='integer' THEN json_extract(m.attrs_json,'$.production.thinking_ms') END) AS thinking_ms,
           sum(CASE WHEN m.written_by IN ('human','model') AND coalesce(m.on_active_path,1) THEN
               (SELECT coalesce(sum(pl_text_length(pl_text_at(pl_group_body(cg.body,cg.at,cg.length),t.start,t.length))),0)
                FROM block b JOIN text t ON t.id=b.text_id JOIN content_group cg ON cg.id=t.group_id
                WHERE b.message_pk=m.pk AND b.kind='text') END) AS chars,
           max({own_response} AND m.input_tokens IS NULL) AS missing_input_tokens,
           max({own_response} AND m.output_tokens IS NULL) AS missing_output_tokens,
           max({own_response} AND m.reasoning_tokens IS NULL) AS missing_reasoning_tokens,
           sum({cost}) AS cost_nusd,sum({unpriced}) AS unpriced_responses,NOT max({unknown_cost}) AS cost_complete
         FROM bounds g JOIN message m ON m.session_pk=g.session_pk AND m.duplicate_of IS NULL
           AND (m.session_order,m.id)>=(CASE WHEN g.first_turn THEN X'' ELSE g.first_order END,CASE WHEN g.first_turn THEN '' ELSE g.first_id END)
           AND (m.session_order,m.id)<(coalesce(g.next_order,X'FF'),coalesce(g.next_id,''))
         GROUP BY g.session_pk,g.turn)",
        own_messages = fields::own_messages("m", None),
        unpriced = crate::session_sql::response_unpriced(),
        own_response = crate::session_sql::own_responses(),
        input_tokens = crate::session_sql::response_value("m.input_tokens"),
        output_tokens = crate::session_sql::response_value("m.output_tokens"),
        reasoning_tokens = crate::session_sql::response_value("m.reasoning_tokens"),
        cost = crate::session_sql::response_value(crate::cost::COST),
        unknown_cost = crate::session_sql::response_cost_unknown(),
    )
}

#[cfg(test)]
mod tests;

/// The SQL of a default filter over a unit's aliases.
pub fn default_sql(id: DefaultId, a: &Aliases) -> String {
    match id {
        DefaultId::LogicalSessions => "1".into(),
        DefaultId::NotStub => a.expand("{s}.has_transcript = 1"),
        DefaultId::SessionsVisible | DefaultId::Visible => not_hidden(a),
        DefaultId::NotDuplicate => a.expand("{m}.duplicate_of IS NULL"),
        DefaultId::OnActivePath => a.expand("COALESCE({m}.on_active_path, 1) = 1"),
        DefaultId::CountedCalls => counts_as_action(a),
        DefaultId::NotWithdrawalOrSeen => a.expand("{r}.kind NOT IN ('withdrawal','seen')"),
        DefaultId::CurrentAlternate => current_alternate(a),
        DefaultId::NotSeen => a.expand("coalesce({r}.annotation_kind,'') <> 'seen'"),
        DefaultId::CurrentAnnotation => current_annotation(a),
        DefaultId::NotWithdrawn => not_withdrawn(a),
        DefaultId::VisibleIfSession => maybe_session_visible(a),
    }
}

/// The pages named by a `page:` reference's root, as a join every page
/// expression shares.
const CURRENT_PAGE: &str = "authored.annotation pg JOIN authored.revision_standing pgc ON pgc.kind='annotation' AND pgc.id=pg.id AND pgc.state='current' WHERE pg.kind='page'";

/// The current name of the page a stored `page:<root>` reference names;
/// what the reference holds when no current page has that root (a wanted
/// name, a withdrawn page); NULL for any other reference.
pub(crate) fn page_name(reference: &str) -> String {
    format!(
        "coalesce((SELECT pg.key FROM {CURRENT_PAGE} AND pg.root=pl_reference_page({reference})),pl_reference_page({reference}))"
    )
}

/// A stored reference as replies print it: a page by its current name,
/// anything else as stored. Renaming a page changes what this prints and
/// nothing stored.
pub(crate) fn shown_reference(reference: &str) -> String {
    format!(
        "coalesce((SELECT pl_reference('page',pg.key) FROM {CURRENT_PAGE} AND pg.root=pl_reference_page({reference})),{reference})"
    )
}

/// The kind word a stored reference starts with.
fn reference_kind(reference: &str) -> String {
    format!("pl_reference_kind({reference})")
}

/// When a page last changed: the newest write of its record or of a slot
/// placed on it.
pub(crate) const PAGE_LAST_CHANGE: &str = "(SELECT max(pt.at) FROM (SELECT {r}.created_at AS at UNION ALL SELECT sa.created_at FROM authored.annotation_link sl JOIN authored.annotation sa ON sa.id=sl.annotation WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{r}.root)) pt)";

pub(crate) fn slot_page(a: &Aliases) -> String {
    page_name(&a.expand(
        "(SELECT sl.ref FROM authored.annotation_link sl WHERE sl.annotation={r}.id AND sl.role='slot_of')",
    ))
}

fn slot_body(row: &str, field: &str) -> String {
    format!(
        "pl_slot_body({row}.value,(SELECT json_group_array(sl.ref) FROM authored.annotation_link sl \
         WHERE sl.annotation={row}.id AND sl.role='about'),'{field}')"
    )
}

/// The reference actually placed by a slot, if its stored body agrees.
pub(crate) fn slot_target(row: &str) -> String {
    slot_body(row, "target")
}

pub(crate) fn slot_shows(a: &Aliases) -> String {
    shown_reference(&slot_target(&a.row))
}

pub(crate) fn slot_shows_kind(a: &Aliases) -> String {
    reference_kind(&slot_target(&a.row))
}

pub(crate) fn slot_heading(a: &Aliases) -> String {
    slot_body(&a.row, "heading")
}

pub(crate) fn slot_query(a: &Aliases) -> String {
    slot_body(&a.row, "query")
}

pub(crate) fn slot_is_query(a: &Aliases) -> String {
    format!("({} IS NOT NULL)", slot_query(a))
}

pub(crate) fn link_target(a: &Aliases) -> String {
    shown_reference(&a.expand("{r}.ref"))
}

pub(crate) fn link_target_kind(a: &Aliases) -> String {
    reference_kind(&a.expand("{r}.ref"))
}

/// The pages that place a link's record: the page itself for a page
/// record, a slot's page, else the pages whose slots show the record.
pub(crate) fn link_page(a: &Aliases) -> String {
    let own = page_name(&a.expand("pl_reference('page',{r}a.root)"));
    let slot = page_name(&a.expand(
        "(SELECT sl.ref FROM authored.annotation_link sl WHERE sl.annotation={r}.annotation AND sl.role='slot_of')",
    ));
    let placed = page_name("ps.ref");
    a.expand(&format!(
        "coalesce(CASE WHEN {{r}}a.kind='page' THEN {own} END,{slot},\
         (SELECT group_concat(name,' ') FROM (SELECT DISTINCT {placed} AS name \
          FROM authored.annotation_link pa JOIN authored.revision_standing pac ON pac.kind='annotation' AND pac.id=pa.annotation AND pac.state='current' \
          JOIN authored.annotation_link ps ON ps.annotation=pa.annotation AND ps.role='slot_of' \
          JOIN authored.annotation placed_slot ON placed_slot.id=pa.annotation AND placed_slot.kind='slot' \
          WHERE pa.role='about' AND pa.ref IN (pl_reference('annotation',{{r}}a.root),pl_reference('annotation',{{r}}a.root,{{r}}a.id)) \
            AND {} IS NOT NULL ORDER BY 1)))",
        slot_target("placed_slot"),
    ))
}

/// Page records: one row per current page, so a withdrawn page leaves the
/// listing.
pub(crate) const PAGE_SLOT_COUNT: &str = "(SELECT count(*) FROM authored.annotation_link sl JOIN authored.revision_standing sc ON sc.kind='annotation' AND sc.id=sl.annotation AND sc.state='current' WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{r}.root))";

polylogue_query::polylogue_unit_declarations!(store_units);
