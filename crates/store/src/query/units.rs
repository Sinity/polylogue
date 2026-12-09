//! The unit registry: everything about a query unit, declared once. The
//! parser resolves unit names here; the compiler reads a unit's table, key,
//! default columns, order, defaults, time window, relations, text search
//! and parent rows from here; the fields each unit accepts are in
//! [`crate::query::fields::FIELDS`]. Adding a unit is adding its [`Unit`] alternate
//! and one [`UnitSpec`].
//!
//! Templates name the unit's aliases as `{s}` session, `{m}` message, `{b}`
//! block, `{t}` tool call, `{cb}` its call block and `{r}` the unit's own
//! row (see [`Aliases`]). A relation's templates name the related unit's
//! aliases with an `n` prefix (`{ns}`, `{nt}`, `{nr}`, …), its FROM clause as
//! `{from}` and the condition on it as `{cond}`.

use super::fields::STRUCTURAL_KINDS;
use crate::query::compile::ColKind;
use crate::query::fields::{self, Aliases, Expr};
pub use polylogue_query::defaults::DefaultId;
pub use polylogue_query::units::Unit;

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
    /// The default order's terms when it is not the unit's time: the unit
    /// has no time of its own, so a key its rows hold for good orders it.
    pub order: Option<&'static [&'static str]>,
    /// `since:` and `until:`: a condition on `{v}`, the resolved instant.
    pub since: Option<&'static str>,
    pub until: Option<&'static str>,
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
    /// archive.db, outside the full-text index.
    Substring(&'static str),
}

/// The full-text hits of one search: the CTE of `(text_id, rank)` and the
/// index searched.
pub struct Hits<'a> {
    pub cte: &'a str,
    pub index: Index,
    pub source: bool,
    /// The scope's candidate blocks, when the scope drives the search.
    pub scope: Option<&'a str>,
}

impl Hits<'_> {
    /// The condition that block alias `b` is of the index's kind.
    pub fn block_kind(&self, b: &str) -> String {
        let kinds = match self.index {
            Index::Prose => "'text'",
            Index::Thinking => "'thinking'",
            Index::Output => "'tool_result','tool_call'",
        };
        format!("{b}.kind IN ({kinds})")
    }

    /// The hit blocks: every block holding a matching text, or, when the
    /// scope drives, only the in-scope candidate blocks, so a text shared
    /// far outside the scope is never expanded.
    fn blocks(&self) -> (Vec<String>, String) {
        let Some(candidates) = self.scope else {
            return (
                vec![],
                format!(
                    "FROM {} h CROSS JOIN block xb ON xb.text_id=h.text_id",
                    self.cte
                ),
            );
        };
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

    /// Prose excludes harness prompts except summaries. Unknown authorship
    /// keeps its text searchable. Empty for the other indexes.
    pub fn writer(&self, m: &str) -> String {
        match self.index {
            Index::Prose => format!(
                " AND ({m}.written_by IN ('human', 'model', 'unknown') OR {m}.prompt_kind IS 'compaction_summary')"
            ),
            _ => String::new(),
        }
    }
}

/// Membership, rank and chosen-source expressions from shared hit relations.
pub struct HitRelation {
    pub ctes: Vec<String>,
    pub condition: String,
    pub rank: String,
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
    let from = format!(
        "FROM {} h JOIN document_block db ON db.text_id=h.text_id WHERE db.document_pk={}.pk AND db.kind='text'",
        h.cte, a.row
    );
    Some(HitRelation {
        ctes: vec![],
        condition: format!("EXISTS(SELECT 1 {from})"),
        rank: format!("(SELECT min(h.rank) {from})"),
        source: None,
    })
}

fn sessions_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    let sessions = format!("{}_sessions", h.cte);
    let (mut ctes, blocks) = h.blocks();
    // Find the owning sessions from the hits, then their subagent ancestors.
    // A session's best own source suffices for every ancestor. UNION over
    // the session and kept score/source bounds cycles and shared descendants.
    // Recursive expansion stays driven by those hits even after ANALYZE.
    let rows = if h.source {
        let own = crate::search::best_source("candidates", "hit_session");
        let inherited = crate::search::best_source("ancestors", "hit_session");
        format!(
            "{sessions} AS MATERIALIZED (WITH RECURSIVE \
             candidates AS MATERIALIZED (SELECT xm.session_pk AS hit_session,xb.pk AS block,xm.at,xm.id AS message,h.rank \
               {blocks} \
               CROSS JOIN message xm ON xm.pk=xb.message_pk WHERE {}{} AND {}), \
             owned AS MATERIALIZED ({own}), \
             ancestors(hit_session,block,at,message,rank) AS (\
               SELECT hit_session,block,at,message,rank FROM owned UNION \
               SELECT parent.pk,child.block,child.at,child.message,child.rank FROM ancestors child \
               CROSS JOIN session cs ON cs.pk=child.hit_session \
               CROSS JOIN session_link l ON l.child_id=cs.id AND l.kind IN ({STRUCTURAL_KINDS}) \
               CROSS JOIN session parent ON parent.id=l.parent_id) \
             SELECT hit_session AS session_pk,block,at,rank FROM ({inherited}))",
            h.block_kind("xb"),
            h.writer("xm"),
            fields::own_messages("xm", None),
        )
    } else {
        format!(
            "{sessions} AS MATERIALIZED (WITH RECURSIVE \
         matched(session_pk, rank) AS MATERIALIZED (\
           SELECT xm.session_pk, min(h.rank) FROM {texts} h \
           CROSS JOIN block xb ON xb.text_id=h.text_id \
           CROSS JOIN message xm ON xm.pk=xb.message_pk \
           WHERE {}{} AND {} GROUP BY xm.session_pk), \
         ancestors(session_pk, rank) AS (\
           SELECT session_pk, rank FROM matched UNION \
           SELECT parent.pk, child.rank FROM ancestors child \
           CROSS JOIN session cs ON cs.pk=child.session_pk \
           CROSS JOIN session_link l ON l.child_id=cs.id AND l.kind IN ({STRUCTURAL_KINDS}) \
           CROSS JOIN session parent ON parent.id=l.parent_id) \
         SELECT session_pk, min(rank) AS rank FROM ancestors GROUP BY session_pk)",
            h.block_kind("xb"),
            h.writer("xm"),
            fields::own_messages("xm", None),
            texts = h.cte
        )
    };
    ctes.push(rows);
    Some(HitRelation {
        ctes,
        // A missing related session has no hits, including under NOT.
        condition: format!(
            "({s}.pk IS NOT NULL AND {s}.pk IN (SELECT session_pk FROM {sessions}))",
            s = a.s
        ),
        rank: format!(
            "(SELECT rank FROM {sessions} h WHERE h.session_pk={}.pk)",
            a.s
        ),
        source: h.source.then(|| HitSource {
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
    if h.source {
        let (mut ctes, blocks) = h.blocks();
        let found = format!("{}_messages", h.cte);
        let sources = format!("{found}_sources");
        let best = crate::search::best_source(&found, "hit_message");
        let rows = format!(
            "{found} AS MATERIALIZED (\
              SELECT xm.pk AS hit_message,xb.pk AS block,xm.at,xm.id AS message,h.rank \
              {blocks} \
              CROSS JOIN message xm ON xm.pk=xb.message_pk WHERE {}{})",
            h.block_kind("xb"),
            h.writer("xm")
        );
        ctes.extend([rows, format!("{sources} AS MATERIALIZED ({best})")]);
        return Some(HitRelation {
            // Membership reads candidates directly. Only ranked answers read
            // the winner window; SQLite can omit it from counts and set stages.
            ctes,
            condition: format!("{}.pk IN (SELECT hit_message FROM {found})", a.m),
            rank: format!(
                "(SELECT rank FROM {sources} h WHERE h.hit_message={}.pk)",
                a.m
            ),
            source: Some(HitSource {
                block: format!(
                    "(SELECT block FROM {sources} h WHERE h.hit_message={}.pk)",
                    a.m
                ),
                at: format!(
                    "(SELECT at FROM {sources} h WHERE h.hit_message={}.pk)",
                    a.m
                ),
            }),
        });
    }
    let from = format!(
        "FROM {cte} h JOIN block xb ON xb.text_id = h.text_id \
         WHERE xb.message_pk = {m}.pk AND {}",
        h.block_kind("xb"),
        cte = h.cte,
        m = a.m
    );
    let holding = format!(
        "{m}.pk IN (SELECT xb.message_pk FROM {cte} h JOIN block xb ON xb.text_id = h.text_id \
         WHERE {})",
        h.block_kind("xb"),
        cte = h.cte,
        m = a.m
    );
    Some(HitRelation {
        ctes: vec![],
        condition: format!("({holding}{})", h.writer(&a.m)),
        rank: format!("(SELECT min(h.rank) {from})"),
        source: None,
    })
}

fn blocks_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    Some(HitRelation {
        ctes: vec![],
        condition: format!(
            "({b}.text_id IN (SELECT text_id FROM {cte}) AND {})",
            h.block_kind(&a.b),
            b = a.b,
            cte = h.cte
        ),
        rank: format!(
            "(SELECT h.rank FROM {cte} h WHERE h.text_id={b}.text_id)",
            b = a.b,
            cte = h.cte
        ),
        source: None,
    })
}

fn tool_call_hits(a: &Aliases, h: &Hits<'_>) -> Option<HitRelation> {
    if h.index != Index::Output {
        return None;
    }
    let from = format!(
        "FROM {cte} h JOIN block xb ON xb.text_id = h.text_id WHERE xb.pk = {t}.call_block_pk OR (xb.position = {t}.result_position AND xb.message_pk = (SELECT xr.pk FROM message xr WHERE xr.id = {t}.result_message_id))",
        cte = h.cte,
        t = a.t
    );
    Some(HitRelation {
        ctes: vec![],
        condition: format!("EXISTS (SELECT 1 {from})"),
        rank: format!("(SELECT min(h.rank) {from})"),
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
        self.from.render(a, 0)
    }

    /// The FROM clause for reading given rows by their key: the same joins
    /// without the order a walk in time order forces on them, so the key's
    /// table can lead (a block's page reads its blocks, not every message).
    pub fn keyed_from(&self, a: &Aliases) -> String {
        self.from(a).replace(" CROSS JOIN ", " JOIN ")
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

/// How the store reads each unit; exhaustive, so a declared unit fails the
/// build until it has rows here.
pub fn spec(unit: Unit) -> &'static UnitSpec {
    match unit {
        Unit::Sessions => &SESSIONS,
        Unit::Documents => &DOCUMENTS,
        Unit::Messages => &MESSAGES,
        Unit::Blocks => &BLOCKS,
        Unit::ToolCalls => &TOOL_CALLS,
        Unit::Files => &FILES,
        Unit::Events => &EVENTS,
        Unit::Annotations => &ANNOTATIONS,
        Unit::SessionLinks => &LINKS,
        Unit::Turns => &TURNS,
        Unit::Deliveries => &DELIVERIES,
        Unit::LiveIntervals => &LIVE_INTERVALS,
        Unit::Processes => &PROCESSES,
        Unit::Feed => &CHANGES,
        Unit::Alternates => &ALTERNATES,
        Unit::Queries => &QUERIES,
        Unit::Runs => &RUNS,
        Unit::Results => &RESULTS,
        Unit::ImportJobs => &IMPORT_JOBS,
        Unit::ChatActions => &CHAT_ACTIONS,
        Unit::Pages => &PAGES,
        Unit::Slots => &SLOTS,
        Unit::Links => &ANNOTATION_LINKS,
    }
}

use ColKind::*;
use Expr::Template as T;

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

fn counts_as_action(a: &Aliases) -> String {
    fields::counts_as_action(&a.t)
}

fn current_annotation(a: &Aliases) -> String {
    fields::current_annotation(&a.row)
}

fn not_withdrawn(a: &Aliases) -> String {
    format!("NOT {}", fields::withdrawn_annotation(&a.row))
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

const MESSAGE_RELATIONS: &[Relation] = &[rel("session", Unit::Sessions, Via::Same)];

static SESSIONS: UnitSpec = UnitSpec {
    from: Expr::Template("session {s}"),
    key: "{s}.pk",
    identity: &["{s}.id"],
    columns: &[
        ("id", Expr::Template("{s}.id"), Text),
        ("origin", T("{s}.origin"), Text),
        ("kind", T("{s}.kind"), Text),
        ("title", Expr::Fn(display_title), Text),
        ("started", T("{s}.started_at"), Time),
        ("last_active", T("{s}.last_active_at"), Time),
        ("cwd", T("{s}.cwd"), Text),
        ("repo", T("{s}.repo"), Text),
    ],
    time: "{s}.last_active_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{s}.last_active_at >= {v}"),
    until: Some("{s}.started_at < {v}"),
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::Hits {
        rows: sessions_hits,
    },
    relations: &[],
    parents: &[],
};

static DOCUMENTS: UnitSpec = UnitSpec {
    from: Expr::Template("document {r}"),
    key: "{r}.pk",
    identity: &["{r}.id"],
    columns: &[
        ("id", Expr::Template("{r}.id"), Text),
        ("origin", T("{r}.origin"), Text),
        ("purpose", T("{r}.purpose"), Text),
        ("title", T("{r}.title"), Text),
        ("source_time", T("{r}.at"), Time),
        ("authorship", T("{r}.authorship"), Text),
    ],
    time: "{r}.at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.at >= {v}"),
    until: Some("{r}.at < {v}"),
    session_pk: "",
    session_scope: None,
    search: Search::Hits {
        rows: documents_hits,
    },
    relations: &[],
    parents: &[],
};

static MESSAGES: UnitSpec = UnitSpec {
    from: Expr::Template("message {m} JOIN session {s} ON {s}.pk = {m}.session_pk"),
    key: "{m}.pk",
    identity: &["{m}.id"],
    columns: &[
        ("id", Expr::Template("{m}.id"), Text),
        ("session", Expr::Template("{s}.id"), Text),
        ("role", T("{m}.role"), Text),
        ("written_by", T("{m}.written_by"), Text),
        ("at", T("{m}.at"), Time),
        ("model", T("{m}.model"), Text),
    ],
    time: "{m}.at",
    newest_first: false,
    session_order: true,
    order: None,
    since: Some("{m}.at >= {v}"),
    until: Some("{m}.at < {v}"),
    session_pk: "{m}.session_pk",
    session_scope: None,
    search: Search::Hits {
        rows: messages_hits,
    },
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static BLOCKS: UnitSpec = UnitSpec {
    from: Expr::Template(
        // Messages drive, so a page reads blocks in message time order.
        "message {m} CROSS JOIN block {b} ON {b}.message_pk = {m}.pk JOIN session {s} ON {s}.pk = {b}.session_pk",
    ),
    key: "{b}.pk",
    identity: &["{m}.id", "{b}.position"],
    columns: &[
        ("session", Expr::Template("{s}.id"), Text),
        ("message", T("{m}.id"), Text),
        ("kind", T("{b}.kind"), Text),
        ("idx", T("{b}.position"), Number),
        ("at", T("{m}.at"), Time),
    ],
    time: "{m}.at",
    newest_first: false,
    session_order: true,
    order: None,
    since: Some("{m}.at >= {v}"),
    until: Some("{m}.at < {v}"),
    session_pk: "{b}.session_pk",
    session_scope: None,
    search: Search::Hits { rows: blocks_hits },
    relations: &[
        rel("session", Unit::Sessions, Via::Same),
        rel("message", Unit::Messages, Via::Same),
        rel(
            "call",
            Unit::ToolCalls,
            Via::Exists {
                cond: "EXISTS (SELECT 1 FROM {from} WHERE ({nt}.call_block_pk = {b}.pk OR ({nt}.result_position = {b}.position AND {nt}.result_message_id = (SELECT xr.id FROM message xr WHERE xr.pk = {b}.message_pk))) AND {cond})",
                value: None,
            },
        ),
    ],
    parents: &[(Unit::Messages, "{b}.message_pk")],
};

static TOOL_CALLS: UnitSpec = UnitSpec {
    from: Expr::Template(
        "tool_call {t} JOIN block {cb} ON {cb}.pk = {t}.call_block_pk \
         JOIN message {m} ON {m}.pk = {cb}.message_pk JOIN session {s} ON {s}.pk = {t}.session_pk",
    ),
    key: "{t}.pk",
    identity: &["{m}.id", "{cb}.position"],
    columns: &[
        ("session", Expr::Template("{s}.id"), Text),
        ("message", T("{m}.id"), Text),
        ("tool", T("{t}.tool"), Text),
        ("action", T("{t}.action"), Text),
        ("command", T("{t}.command"), Text),
        ("path", T("{t}.path"), Text),
        ("outcome", T("{t}.outcome"), Text),
        ("exit_code", T("{t}.exit_code"), Number),
        ("at", T("{t}.at"), Time),
    ],
    time: "{t}.at",
    newest_first: false,
    session_order: false,
    order: None,
    since: Some("({t}.at >= {v} OR {t}.result_message_id IS NULL)"),
    until: Some("{t}.at < {v}"),
    session_pk: "{t}.session_pk",
    session_scope: None,
    search: Search::Hits {
        rows: tool_call_hits,
    },
    relations: &[
        rel("session", Unit::Sessions, Via::Same),
        rel("message", Unit::Messages, Via::Same),
        rel(
            "child",
            Unit::Sessions,
            Via::Exists {
                cond: "EXISTS (SELECT 1 FROM session_link lc JOIN {from} ON {ns}.id = lc.child_id \
                       WHERE lc.kind = 'spawn' AND lc.parent_id = {s}.id \
                       AND lc.spawning_call = {t}.call_id AND {cond})",
                value: None,
            },
        ),
        rel(
            "next",
            Unit::ToolCalls,
            Via::Exists {
                cond: "EXISTS (SELECT 1 FROM {from} WHERE {nt}.pk = ({next}) AND {cond})",
                value: Some("(SELECT {e} FROM {from} WHERE {nt}.pk = ({next}))"),
            },
        ),
        rel(
            "previous",
            Unit::ToolCalls,
            Via::Exists {
                cond: "EXISTS (SELECT 1 FROM {from} WHERE {nt}.pk = ({previous}) AND {cond})",
                value: Some("(SELECT {e} FROM {from} WHERE {nt}.pk = ({previous}))"),
            },
        ),
    ],
    parents: &[(Unit::Messages, "{cb}.message_pk")],
};

static FILES: UnitSpec = UnitSpec {
    from: Expr::Template(
        "(SELECT ft.session_pk AS session_pk, ft.path AS path, min(ft.pk) AS pk, \
         sum(ft.action = 'file_read') AS reads, sum(ft.action = 'file_write') AS writes, \
         sum(ft.action = 'file_edit') AS edits, min(ft.at) AS first_at, max(ft.at) AS last_at \
         FROM tool_call ft WHERE ft.path IS NOT NULL \
         AND ft.action IN ('file_read', 'file_write', 'file_edit') GROUP BY ft.session_pk, ft.path) {r} \
         JOIN session {s} ON {s}.pk = {r}.session_pk",
    ),
    key: "{r}.pk",
    identity: &["{s}.id", "{r}.path"],
    columns: &[
        ("session", Expr::Template("{s}.id"), Text),
        ("path", T("{r}.path"), Text),
        ("reads", T("{r}.reads"), Number),
        ("writes", T("{r}.writes"), Number),
        ("edits", T("{r}.edits"), Number),
        ("first_at", T("{r}.first_at"), Time),
        ("last_at", T("{r}.last_at"), Time),
    ],
    time: "{r}.first_at",
    newest_first: false,
    session_order: false,
    order: None,
    since: None,
    until: None,
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::None,
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static EVENTS: UnitSpec = UnitSpec {
    from: Expr::Template(
        "event {r} LEFT JOIN session {s} ON {s}.pk = {r}.session_pk JOIN input_key {r}i ON {r}i.pk={r}.input_pk",
    ),
    key: "{r}.pk",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        ("session", Expr::Template("{s}.id"), Text),
        ("input", T("{r}i.id"), Text),
        ("source", T("{r}i.origin"), Text),
        ("kind", T("{r}.kind"), Text),
        ("at", T("{r}.at"), Time),
        (
            "data",
            T(crate::content::DATA_SQL),
            crate::query::compile::ColKind::Json,
        ),
    ],
    time: "{r}.at",
    newest_first: false,
    session_order: false,
    order: None,
    since: Some("{r}.at >= {v}"),
    until: Some("{r}.at < {v}"),
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::None,
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static ANNOTATIONS: UnitSpec = UnitSpec {
    from: Expr::Template("authored.annotation {r}"),
    key: "{r}.rowid",
    identity: &["{r}.id", "{r}.root"],
    columns: &[
        ("id", T("{r}.id"), Text),
        (
            "reference",
            Expr::Template("pl_reference('annotation',{r}.root,{r}.id)"),
            Text,
        ),
        ("kind", T("{r}.kind"), Text),
        ("key", T("{r}.key"), Text),
        (
            "value",
            T("{r}.value"),
            crate::query::compile::ColKind::Json,
        ),
        ("author", T("{r}.author"), Text),
        ("created_at", T("{r}.created_at"), Time),
        ("root", T("{r}.root"), Text),
        (
            "about",
            T(
                "(SELECT group_concat(ref, ' ') FROM (SELECT nt.ref FROM authored.annotation_link nt WHERE nt.annotation = {r}.id AND nt.role = 'about' ORDER BY nt.ref))",
            ),
            Text,
        ),
    ],
    time: "{r}.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.created_at >= {v}"),
    until: Some("{r}.created_at < {v}"),
    session_pk: "{r}.session_pk",
    session_scope: Some(
        "EXISTS (SELECT 1 FROM authored.annotation_link snt JOIN session ss ON 'session:' || ss.id = snt.ref \
         WHERE snt.annotation = {r}.id AND snt.role = 'about' AND ss.pk IN ({sessions}))",
    ),
    search: Search::Substring("{r}.value"),
    relations: &[],
    parents: &[],
};

static LINKS: UnitSpec = UnitSpec {
    from: Expr::Template(
        "session_link {r} LEFT JOIN session {r}p ON {r}p.id = {r}.parent_id LEFT JOIN session {r}c ON {r}c.id = {r}.child_id",
    ),
    key: "{r}.pk",
    identity: &[
        "{r}.parent_id",
        "{r}.child_id",
        "{r}.kind",
        "{r}.reason",
        "{r}.branch_point",
        "{r}.spawning_call",
    ],
    columns: &[
        ("parent", Expr::Template("{r}.parent_id"), Text),
        ("child", Expr::Template("{r}.child_id"), Text),
        ("kind", T("{r}.kind"), Text),
        ("reason", T("{r}.reason"), Text),
        (
            "copies_prefix",
            T(
                "({r}.copies_prefix OR EXISTS(SELECT 1 FROM shared_prefix {r}x WHERE {r}x.parent_id = {r}.parent_id AND {r}x.child_id = {r}.child_id))",
            ),
            Bool,
        ),
        ("evidence", T("{r}.evidence"), Text),
        ("pending", T("({r}p.pk IS NULL)"), Bool),
    ],
    time: "{r}p.last_active_at",
    newest_first: false,
    session_order: false,
    // A link has no time; its identity orders it, so a parent's links are
    // listed together.
    order: Some(&[
        "{r}.parent_id",
        "{r}.child_id",
        "{r}.kind",
        "{r}.reason",
        "{r}.branch_point",
        "{r}.spawning_call",
    ]),
    since: None,
    until: None,
    session_pk: "{r}.session_pk",
    session_scope: Some("({r}c.pk IN ({sessions}) OR {r}p.pk IN ({sessions}))"),
    search: Search::None,
    relations: &[
        rel("parent", Unit::Sessions, Via::Session("{r}p")),
        rel("child", Unit::Sessions, Via::Session("{r}c")),
    ],
    parents: &[],
};

static TURNS: UnitSpec = UnitSpec {
    from: Expr::Fn(turns_from),
    key: "{r}.pk",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        ("session", Expr::Template("{s}.id"), Text),
        ("start", T("{r}.start"), Time),
        ("end", T("{r}.end"), Time),
        ("burst", T("{r}.burst"), Number),
        ("prompts", T("{r}.prompts"), Text),
        ("slash_command", T("{r}.slash_command"), Bool),
        ("answer", T("{r}.answer"), Text),
        ("attempts", T("{r}.attempts"), Number),
        ("path", T("{r}.path"), Text),
        ("latency", T("{r}.latency"), Duration),
        ("tool_calls", T("{r}.tool_calls"), Number),
        ("errors", T("{r}.errors"), Number),
        ("input_tokens", T("{r}.input_tokens"), Number),
        ("output_tokens", T("{r}.output_tokens"), Number),
        ("cost", T("{r}.cost_nusd"), Money),
        ("cost_complete", T("{r}.cost_complete"), Bool),
        ("unpriced_responses", T("{r}.unpriced_responses"), Number),
        ("abandoned", T("{r}.abandoned"), Bool),
    ],
    time: "{r}.start",
    newest_first: false,
    session_order: false,
    order: None,
    since: None,
    until: None,
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::None,
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static DELIVERIES: UnitSpec = UnitSpec {
    from: Expr::Template(
        "authored.delivery {r} LEFT JOIN session {s} ON {s}.id = {r}.recipient_id",
    ),
    key: "{r}.rowid",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        ("recipient", T("{r}.recipient_id"), Text),
        ("event", T("{r}.event"), Text),
        (
            "outcome",
            Expr::Fn(crate::query::fields::deliveries_outcome),
            Text,
        ),
        ("at", T("{r}.at"), Time),
        ("bytes", T("{r}.bytes"), Number),
    ],
    time: "{r}.at",
    newest_first: false,
    session_order: false,
    order: None,
    since: None,
    until: None,
    session_pk: "{s}.pk",
    session_scope: None,
    search: Search::None,
    relations: &[
        rel("session", Unit::Sessions, Via::Same),
        rel("recipient", Unit::Sessions, Via::Same),
    ],
    parents: &[],
};

static LIVE_INTERVALS: UnitSpec = UnitSpec {
    from: Expr::Template("live_interval {r} JOIN session {s} ON {s}.pk = {r}.session_pk"),
    key: "{r}.rowid",
    identity: &["{s}.id", "{r}.aspect", "{r}.started_at"],
    columns: &[
        ("session", Expr::Template("{s}.id"), Text),
        ("aspect", T("{r}.aspect"), Text),
        ("value", T("{r}.value"), Text),
        ("start", T("{r}.started_at"), Time),
        ("end", T("{r}.ended_at"), Time),
        ("duration_ms", T("({r}.ended_at - {r}.started_at)"), Number),
        ("closed_by", T("{r}.closed_by"), Text),
    ],
    time: "{r}.started_at",
    newest_first: false,
    session_order: false,
    order: None,
    since: Some("{r}.ended_at >= {v}"),
    until: Some("{r}.started_at < {v}"),
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::None,
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static PROCESSES: UnitSpec = UnitSpec {
    from: Expr::Template("live_process {r} JOIN session {s} ON {s}.pk = {r}.session_pk"),
    key: "{r}.rowid",
    identity: &["{s}.id", "{r}.boot_id", "{r}.pid", "{r}.start"],
    columns: &[
        ("session", Expr::Template("{s}.id"), Text),
        ("boot_id", T("{r}.boot_id"), Text),
        ("pid", T("{r}.pid"), Number),
        ("start", T("{r}.start"), Number),
        ("parent_pid", T("{r}.parent_pid"), Number),
        ("comm", T("{r}.comm"), Text),
        ("argv", T("{r}.argv"), Text),
        ("cwd", T("{r}.cwd"), Text),
        ("started_at", T("{r}.started_at"), Time),
        ("ended_at", T("{r}.ended_at"), Time),
        ("role", T("{r}.role"), Text),
        (
            "tool_call",
            Expr::Fn(crate::query::fields::processes_tool_call),
            Text,
        ),
    ],
    time: "{r}.started_at",
    newest_first: false,
    session_order: false,
    order: None,
    since: Some("{r}.started_at >= {v}"),
    until: Some("{r}.started_at < {v}"),
    session_pk: "{r}.session_pk",
    session_scope: None,
    search: Search::None,
    relations: MESSAGE_RELATIONS,
    parents: &[],
};

static CHANGES: UnitSpec = UnitSpec {
    from: Expr::Template(
        "(SELECT 'session' AS kind, cs.id AS ref, cs.pk AS session_pk, \
           MAX(cs.commit_number, COALESCE(cs.live_commit_number, 0), COALESCE(cs.summary_commit_number, 0)) AS seq, \
           cs.commit_number AS changed, cs.live_commit_number AS live_changed, cs.summary_commit_number AS summary_changed, \
           NULL AS annotation_kind, 'session:' || cs.id AS target FROM session cs \
         UNION ALL SELECT 'removed', rs.session_id, NULL, rs.commit_number, rs.commit_number, NULL, NULL, NULL, 'session:' || rs.session_id \
           FROM vanished_session rs \
         UNION ALL SELECT 'annotation', cn.id, NULL, cn.commit_number, NULL, NULL, NULL, cn.kind, pl_reference('annotation', cn.root) \
           FROM authored.annotation cn \
         UNION ALL SELECT 'delivery', cd.id, NULL, \
           MAX(cd.commit_number, COALESCE((SELECT MAX(ce.commit_number) FROM authored.delivery_event ce WHERE ce.delivery = cd.id), 0)), \
           NULL, NULL, NULL, NULL, 'delivery:' || cd.id \
           FROM authored.delivery cd \
) {r}",
    ),
    key: "({r}.kind || ':' || {r}.ref)",
    identity: &["{r}.kind", "{r}.ref"],
    columns: &[
        ("kind", T("{r}.kind"), Text),
        ("ref", T("{r}.ref"), Text),
        ("seq", T("{r}.seq"), Number),
        ("live_changed", T("{r}.live_changed"), Number),
        ("annotation_kind", T("{r}.annotation_kind"), Text),
    ],
    time: "{r}.seq",
    newest_first: false,
    session_order: false,
    order: None,
    since: None,
    until: None,
    session_pk: "{r}.session_pk",
    session_scope: Some("({r}.kind = 'session' AND {r}.session_pk IN ({sessions}))"),
    search: Search::None,
    relations: &[],
    parents: &[],
};

fn current_alternate(a: &Aliases) -> String {
    crate::alternates::current_sql(&a.row)
}
static ALTERNATES: UnitSpec = UnitSpec {
    from: T("authored.alternate {r}"),
    key: "{r}.rowid",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        ("root", T("{r}.root"), Text),
        ("base", T("{r}.base"), Text),
        ("source", T("{r}.source"), Text),
        ("kind", T("{r}.kind"), Text),
        ("from_lang", T("{r}.from_lang"), Text),
        ("to_lang", T("{r}.to_lang"), Text),
        ("author", T("{r}.author"), Text),
        ("via", T("{r}.via"), Text),
        ("method", T("{r}.method"), Text),
        ("created_at", T("{r}.created_at"), Time),
    ],
    time: "{r}.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.created_at>={v}"),
    until: Some("{r}.created_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::Substring(
        "(SELECT group_concat(vt.body,' ') FROM alternate_text vt WHERE vt.alternate={r}.id)",
    ),
    relations: &[],
    parents: &[],
};
static QUERIES: UnitSpec = UnitSpec {
    from: T(
        "(SELECT q.hash,q.commit_number,a.key AS name,CASE WHEN count(DISTINCT a.id)=1 THEN min(a.id) END AS revision,coalesce(CASE WHEN count(DISTINCT a.id)<=1 THEN min(json_extract(a.value,'$.text')) END,q.normal_form) AS text,CASE WHEN count(DISTINCT a.id)=1 THEN min(a.created_at) END AS saved_at FROM queries.query q LEFT JOIN authored.annotation a ON a.kind='saved_query' AND json_extract(a.value,'$.hash')=q.hash AND EXISTS(SELECT 1 FROM authored.annotation_current rs WHERE rs.id=a.id AND rs.state='current') GROUP BY q.hash,a.key) {r}",
    ),
    key: "({r}.hash || ':' || coalesce({r}.name,''))",
    identity: &["{r}.hash", "coalesce({r}.name,'')"],
    columns: &[
        ("query", T("'query:'||{r}.hash"), Text),
        ("name", T("{r}.name"), Text),
        ("revision", T("{r}.revision"), Text),
        ("text", T("{r}.text"), Text),
        ("saved_at", T("{r}.saved_at"), Time),
        (
            "saved_result",
            T(
                "(SELECT 'result:'||k.id FROM authored.saved_result k WHERE k.name={r}.name ORDER BY k.id DESC LIMIT 1)",
            ),
            Text,
        ),
        (
            "watched",
            T(
                "EXISTS(SELECT 1 FROM authored.annotation w JOIN authored.annotation_current ws ON ws.id=w.id AND ws.state='current' WHERE w.kind='notice_rule' AND w.key={r}.name)",
            ),
            Bool,
        ),
    ],
    time: "coalesce({r}.saved_at,{r}.commit_number)",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.saved_at>={v}"),
    until: Some("{r}.saved_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::Substring("{r}.text"),
    relations: &[],
    parents: &[],
};
static RUNS: UnitSpec = UnitSpec {
    from: T("queries.query_run {r}"),
    key: "{r}.id",
    identity: &["'run:'||{r}.id"],
    columns: &[
        ("id", T("'run:'||{r}.id"), Text),
        ("query", T("'query:'||{r}.query"), Text),
        ("started_at", T("{r}.started_at"), Time),
        ("finished_at", T("{r}.finished_at"), Time),
        ("read_position", T("{r}.read_position"), Text),
        ("author", T("json_extract({r}.author,'$')"), Text),
        ("via", T("{r}.via"), Text),
        ("count", T("CAST({r}.count AS INTEGER)"), Number),
        ("exact", T("{r}.exact"), Bool),
        ("outcome", T("{r}.outcome"), Json),
    ],
    time: "{r}.started_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.started_at>={v}"),
    until: Some("{r}.started_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::None,
    relations: &[],
    parents: &[],
};
static RESULTS: UnitSpec = UnitSpec {
    from: T("authored.saved_result {r}"),
    key: "{r}.rowid",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("'result:'||{r}.id"), Text),
        ("name", T("{r}.name"), Text),
        ("query", T("{r}.query"), Text),
        ("ran_at", T("{r}.ran_at"), Time),
        ("rows", T("{r}.row_count"), Number),
    ],
    time: "{r}.ran_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.ran_at>={v}"),
    until: Some("{r}.ran_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::None,
    relations: &[],
    parents: &[],
};

/// Where an import job stands at `now`, or its holder: the model's rule
/// over its events in order. A job always has its `started` event.
pub(crate) fn import_job_part(a: &Aliases, now: i64, part: &str) -> String {
    let fold = a.expand(&format!(
        "(SELECT pl_import_job('{part}',{now},{{r}}_ev.kind,{{r}}_ev.by,{{r}}_ev.at ORDER BY {{r}}_ev.at, {{r}}_ev.request) \
         FROM authored.import_job_event {{r}}_ev WHERE {{r}}_ev.job={{r}}.id)"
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
/// Where a chat action stands at `now`, or its holder, by the model's rule.
pub(crate) fn chat_action_part(a: &Aliases, now: i64, part: &str) -> String {
    let fold = a.expand(&format!(
        concat!(
            "(SELECT pl_chat_action('{part}',{now},{{r}}.needs_approval,{{r}}_ev.kind,{{r}}_ev.phase,{{r}}_ev.by,{{r}}_ev.at ORDER BY {order}) ",
            "FROM authored.chat_action_event {{r}}_ev WHERE {{r}}_ev.action={{r}}.id)",
        ),
        order = crate::chat_actions::event_order!("{r}.execution", "{r}_ev", ""),
        part = part,
        now = now,
    ));
    if part == "state" {
        a.expand(&format!(
            "coalesce({fold},CASE WHEN {{r}}.needs_approval THEN 'awaiting_approval' ELSE 'queued' END)"
        ))
    } else {
        fold
    }
}
pub(crate) fn chat_action_state(a: &Aliases, now: i64) -> String {
    chat_action_part(a, now, "state")
}
pub(crate) fn chat_action_holder(a: &Aliases, now: i64) -> String {
    chat_action_part(a, now, "claimed_by")
}
pub(crate) const IMPORT_JOB_POSITION: &str = "(SELECT {r}_ev.provider_position FROM authored.import_job_event {r}_ev WHERE {r}_ev.job={r}.id AND {r}_ev.provider_position IS NOT NULL ORDER BY {r}_ev.at DESC, {r}_ev.request DESC LIMIT 1)";
pub(crate) const IMPORT_JOB_UPDATED: &str = "coalesce((SELECT max({r}_ev.at) FROM authored.import_job_event {r}_ev WHERE {r}_ev.job={r}.id),{r}.created_at)";
/// The files a chat action sends, in the order the extension sends them.
pub(crate) const CHAT_ACTION_ATTACHMENTS: &str = "(SELECT json_group_array(json_object('name',{r}_at.name,'media_type',{r}_at.media_type,'size',{r}_at.size)) FROM (SELECT name,media_type,size FROM authored.chat_action_attachment WHERE action={r}.id ORDER BY id) {r}_at)";
pub(crate) const CHAT_ACTION_UPDATED: &str = "coalesce((SELECT max({r}_ev.at) FROM authored.chat_action_event {r}_ev WHERE {r}_ev.action={r}.id),{r}.created_at)";
pub(crate) const CHAT_ACTION_PHASE: &str = concat!(
    "coalesce((SELECT {r}_ev.phase FROM authored.chat_action_event {r}_ev WHERE {r}_ev.action={r}.id ORDER BY ",
    crate::chat_actions::event_order!("{r}.execution", "{r}_ev", " DESC"),
    " LIMIT 1),'queued')"
);
pub(crate) const CHAT_ACTION_DETAIL: &str = concat!(
    "(SELECT {r}_ev.detail FROM authored.chat_action_event {r}_ev WHERE {r}_ev.action={r}.id ORDER BY ",
    crate::chat_actions::event_order!("{r}.execution", "{r}_ev", " DESC"),
    " LIMIT 1)"
);
pub(crate) const CHAT_ACTION_KIND: &str = "CASE WHEN {r}.stage_only THEN 'draft' ELSE 'submit' END";

/// One of a job's counts as its latest event reports it.
macro_rules! import_job_count {
    ($column:literal) => {
        concat!(
            "(SELECT {r}_ev.",
            $column,
            " FROM authored.import_job_event {r}_ev WHERE {r}_ev.job={r}.id ORDER BY {r}_ev.at DESC, {r}_ev.request DESC LIMIT 1)"
        )
    };
}
pub(crate) use import_job_count;

static IMPORT_JOBS: UnitSpec = UnitSpec {
    from: T("authored.import_job {r}"),
    key: "{r}.rowid",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        ("provider", T("{r}.provider"), Text),
        ("changed_since", T("{r}.since"), Time),
        ("state", Expr::Clock(import_job_state), Text),
        ("listed", T(import_job_count!("listed")), Number),
        ("captured", T(import_job_count!("captured")), Number),
        ("unchanged", T(import_job_count!("unchanged")), Number),
        ("failed", T(import_job_count!("failed")), Number),
        ("position", T(IMPORT_JOB_POSITION), Text),
        ("detail", T(import_job_count!("detail")), Text),
        ("created_at", T("{r}.created_at"), Time),
        ("updated_at", T(IMPORT_JOB_UPDATED), Time),
        ("claimed_by", Expr::Clock(import_job_holder), Text),
    ],
    time: "{r}.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.created_at>={v}"),
    until: Some("{r}.created_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::None,
    relations: &[],
    parents: &[],
};

static CHAT_ACTIONS: UnitSpec = UnitSpec {
    from: T("authored.chat_action {r}"),
    key: "{r}.rowid",
    identity: &["{r}.id"],
    columns: &[
        ("id", T("{r}.id"), Text),
        (
            "provider",
            T("json_extract({r}.request_json,'$.provider')"),
            Text,
        ),
        (
            "conversation",
            T("json_extract({r}.request_json,'$.conversation')"),
            Text,
        ),
        ("model", T("json_extract({r}.request_json,'$.model')"), Text),
        ("text", T("json_extract({r}.request_json,'$.text')"), Text),
        ("kind", T(CHAT_ACTION_KIND), Text),
        ("state", Expr::Clock(chat_action_state), Text),
        ("phase", T(CHAT_ACTION_PHASE), Text),
        ("needs_approval", T("{r}.needs_approval"), Bool),
        ("created_at", T("{r}.created_at"), Time),
        ("updated_at", T(CHAT_ACTION_UPDATED), Time),
        ("claimed_by", Expr::Clock(chat_action_holder), Text),
        ("detail", T(CHAT_ACTION_DETAIL), Text),
        ("attachments", T(CHAT_ACTION_ATTACHMENTS), Json),
    ],
    time: "{r}.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.created_at>={v}"),
    until: Some("{r}.created_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::Substring("json_extract({r}.request_json,'$.text')"),
    relations: &[],
    parents: &[],
};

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
           sum({cost}) AS cost_nusd,sum({unpriced}) AS unpriced_responses,NOT max({unknown_cost}) AS cost_complete
         FROM bounds g JOIN message m ON m.session_pk=g.session_pk AND m.duplicate_of IS NULL
           AND (m.session_order,m.id)>=(CASE WHEN g.first_turn THEN X'' ELSE g.first_order END,CASE WHEN g.first_turn THEN '' ELSE g.first_id END)
           AND (m.session_order,m.id)<(coalesce(g.next_order,X'FF'),coalesce(g.next_id,''))
         GROUP BY g.session_pk,g.turn)",
        own_messages = fields::own_messages("m", None),
        unpriced = crate::session_sql::response_unpriced(),
        input_tokens = crate::session_sql::response_value("input_tokens"),
        output_tokens = crate::session_sql::response_value("output_tokens"),
        cost = crate::session_sql::response_value("cost_nusd"),
        unknown_cost = crate::session_sql::response_cost_unknown(),
    )
}

#[cfg(test)]
mod tests;

/// The sessions the `sessions` unit lists with no filter, with a
/// transcript and not hidden: with `logical`, each logical session once (its
/// root), as the default lists them; otherwise every session, as
/// `sessions where physical:true` lists them. Status counts both, so each of its
/// figures, a listing and that listing's count agree.
pub fn listed_sessions(a: &Aliases, logical: bool) -> String {
    let visible = format!(
        "{} AND {}",
        default_sql(DefaultId::NotStub, a),
        default_sql(DefaultId::SessionsVisible, a),
    );
    if logical {
        format!(
            "{}.id = {} AND {visible}",
            a.s,
            fields::logical_root_id(&a.s)
        )
    } else {
        visible
    }
}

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
const CURRENT_PAGE: &str = "authored.annotation pg JOIN authored.annotation_current pgc ON pgc.id=pg.id AND pgc.state='current' WHERE pg.kind='page'";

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
    format!("substr({reference},1,instr({reference},':')-1)")
}

/// The one link of a slot row in `role`.
fn slot_link(a: &Aliases, role: &str) -> String {
    a.expand(&format!(
        "(SELECT sl.ref FROM authored.annotation_link sl WHERE sl.annotation={{r}}.id AND sl.role='{role}')"
    ))
}

/// When a page last changed: the newest write of its record or of a slot
/// placed on it.
macro_rules! page_last_change {
    () => {
        "(SELECT max(pt.at) FROM (SELECT {r}.created_at AS at UNION ALL SELECT sa.created_at FROM authored.annotation_link sl JOIN authored.annotation sa ON sa.id=sl.annotation WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{r}.root)) pt)"
    };
}
pub(crate) const PAGE_LAST_CHANGE: &str = page_last_change!();

pub(crate) fn slot_page(a: &Aliases) -> String {
    page_name(&slot_link(a, "slot_of"))
}

pub(crate) fn slot_shows(a: &Aliases) -> String {
    shown_reference(&slot_link(a, "about"))
}

pub(crate) fn slot_shows_kind(a: &Aliases) -> String {
    reference_kind(&slot_link(a, "about"))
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
          FROM authored.annotation_link pa JOIN authored.annotation_current pac ON pac.id=pa.annotation AND pac.state='current' \
          JOIN authored.annotation_link ps ON ps.annotation=pa.annotation AND ps.role='slot_of' \
          WHERE pa.role='about' AND pa.ref IN (pl_reference('annotation',{{r}}a.root),pl_reference('annotation',{{r}}a.root,{{r}}a.id)) ORDER BY 1)))"
    ))
}

/// Page records: one row per current page, so a withdrawn page leaves the
/// listing.
static PAGES: UnitSpec = UnitSpec {
    from: T(
        "authored.annotation {r} JOIN authored.annotation_current {r}c ON {r}c.id={r}.id AND {r}c.state='current' AND {r}.kind='page'",
    ),
    key: "{r}.rowid",
    identity: &["{r}.root"],
    columns: &[
        ("name", T("{r}.key"), Text),
        ("reference", T("pl_reference('page',{r}.key)"), Text),
        ("title", T("json_extract({r}.value,'$.title')"), Text),
        ("layout", T("json_extract({r}.value,'$.layout')"), Text),
        ("brief", T("json_extract({r}.value,'$.brief')"), Text),
        ("template", T("json_extract({r}.value,'$.template')"), Text),
        ("slots", T(PAGE_SLOT_COUNT), Number),
        ("last_change", T(PAGE_LAST_CHANGE), Time),
        ("root", T("{r}.root"), Text),
    ],
    time: PAGE_LAST_CHANGE,
    newest_first: true,
    session_order: false,
    order: None,
    since: Some(concat!(page_last_change!(), ">={v}")),
    until: Some(concat!(page_last_change!(), "<{v}")),
    session_pk: "",
    session_scope: None,
    search: Search::Substring("json_extract({r}.value,'$.title')"),
    relations: &[],
    parents: &[],
};

pub(crate) const PAGE_SLOT_COUNT: &str = "(SELECT count(*) FROM authored.annotation_link sl JOIN authored.annotation_current sc ON sc.id=sl.annotation AND sc.state='current' WHERE sl.role='slot_of' AND sl.ref=pl_reference('page',{r}.root))";

/// Slots: one row per current slot of any page.
static SLOTS: UnitSpec = UnitSpec {
    from: T(
        "authored.annotation {r} JOIN authored.annotation_current {r}c ON {r}c.id={r}.id AND {r}c.state='current' AND {r}.kind='slot'",
    ),
    key: "{r}.rowid",
    identity: &["{r}.id", "{r}.root"],
    columns: &[
        ("id", T("{r}.id"), Text),
        (
            "reference",
            T("pl_reference('annotation',{r}.root,{r}.id)"),
            Text,
        ),
        ("page", Expr::Fn(slot_page), Text),
        ("parent", T("json_extract({r}.value,'$.parent')"), Text),
        ("pos", T("json_extract({r}.value,'$.position')"), Text),
        ("mode", T("json_extract({r}.value,'$.mode')"), Text),
        ("form", T("json_extract({r}.value,'$.form')"), Text),
        ("shows", Expr::Fn(slot_shows), Text),
        ("shows_kind", Expr::Fn(slot_shows_kind), Text),
        (
            "heading",
            T("json_extract({r}.value,'$.heading.text')"),
            Text,
        ),
        ("query", T("json_extract({r}.value,'$.query')"), Text),
        ("author", T("{r}.author"), Text),
        ("created_at", T("{r}.created_at"), Time),
        ("root", T("{r}.root"), Text),
    ],
    time: "{r}.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}.created_at>={v}"),
    until: Some("{r}.created_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::Substring("{r}.value"),
    relations: &[],
    parents: &[],
};

/// Links: every reference a current annotation makes to a target, with its
/// role. The `revises` and `withdraws` links are the revision graph, which
/// decides which annotations are current, and are not rows.
static ANNOTATION_LINKS: UnitSpec = UnitSpec {
    from: T(
        "authored.annotation_link {r} JOIN authored.annotation {r}a ON {r}a.id={r}.annotation AND {r}a.kind NOT IN ('seen','withdrawal') \
         JOIN authored.annotation_current {r}c ON {r}c.id={r}.annotation AND {r}c.state='current' AND {r}.role NOT IN ('revises','withdraws')",
    ),
    key: "({r}.annotation||char(31)||{r}.role||char(31)||{r}.ref)",
    identity: &["{r}a.id", "{r}.role", "{r}.ref"],
    columns: &[
        (
            "record",
            T("pl_reference('annotation',{r}a.root,{r}a.id)"),
            Text,
        ),
        ("record_kind", T("{r}a.kind"), Text),
        ("role", T("{r}.role"), Text),
        ("target", Expr::Fn(link_target), Text),
        ("target_kind", Expr::Fn(link_target_kind), Text),
        ("page", Expr::Fn(link_page), Text),
        ("author", T("{r}a.author"), Text),
        ("at", T("{r}a.created_at"), Time),
    ],
    time: "{r}a.created_at",
    newest_first: true,
    session_order: false,
    order: None,
    since: Some("{r}a.created_at>={v}"),
    until: Some("{r}a.created_at<{v}"),
    session_pk: "",
    session_scope: None,
    search: Search::None,
    relations: &[],
    parents: &[],
};
