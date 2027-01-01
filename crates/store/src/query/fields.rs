//! Field expressions and product-specific predicate rules.
use super::ast::Unit;
use super::compile::custom_fields::{self as custom, CustomFieldRule};
use super::orders;
use crate::annotations::sql as annotation_sql;
use crate::content::EVENT_DATA_SQL;
use crate::places::attribution as places;
use crate::{alternates, session_sql};
use Unit::*;

/// Link kinds that join a logical session; `reference` never does.
pub(crate) const STRUCTURAL_KINDS: &str = "'spawn','fork','continuation','resume'";
pub use polylogue_query::fields::{FIELDS, Field, FieldId};
pub use polylogue_query::fields::{
    Kind, SESSION_OUTCOMES, construct, has_session, names, relation,
};

/// How the store reads one field: the SQL of its value, and a compile rule
/// for a field whose conditions say more than comparing that value.
#[derive(Clone, Copy)]
pub struct Rule {
    pub sql: Option<Expr>,
    pub(crate) compile: Option<CustomFieldRule>,
}
/// SQL over a unit's aliases: a template whose `{s}`, `{m}`, `{b}`, `{t}`,
/// `{cb}` and `{r}` name them, or a function for what a template cannot
/// say; `Clock` also takes the query's instant.
#[derive(Clone, Copy)]
pub enum Expr {
    Template(&'static str),
    Count(&'static str),
    Span(&'static str),
    Waiting(&'static str),
    Fn(fn(&Aliases) -> String),
    Clock(fn(&Aliases, i64) -> String),
    StoredTime {
        unit: Unit,
        field: &'static str,
        attribute: TimeAttribute,
    },
}

impl Expr {
    pub fn render(&self, a: &Aliases, now: i64) -> String {
        match self {
            Expr::Template(t) => a.expand(t),
            Expr::Count(column) => session_sql::count(&a.s, column),
            Expr::Span(column) => session_sql::span(&a.s, column),
            Expr::Waiting(party) => format!(
                "(SELECT ms FROM session_party_time st WHERE st.session_pk={s}.pk AND st.party='{party}' AND st.key='' AND {})",
                session_sql::current(&a.s, "session_span"),
                s = a.s
            ),
            Expr::Fn(f) => f(a),
            Expr::Clock(f) => f(a, now),
            Expr::StoredTime {
                unit,
                field,
                attribute,
            } => stored_time(*unit, field, a)
                .map_or_else(|| "NULL".into(), |stored| stored.attribute(*attribute)),
        }
    }
}

impl Rule {
    const NONE: Rule = Rule {
        sql: None,
        compile: None,
    };
    const fn sql(mut self, t: &'static str) -> Self {
        self.sql = Some(Expr::Template(t));
        self
    }
    const fn summary(mut self, expr: Expr) -> Self {
        self.sql = Some(expr);
        self
    }
    const fn sql_fn(mut self, f: fn(&Aliases) -> String) -> Self {
        self.sql = Some(Expr::Fn(f));
        self
    }
    const fn sql_clock(mut self, f: fn(&Aliases, i64) -> String) -> Self {
        self.sql = Some(Expr::Clock(f));
        self
    }
    const fn custom(mut self, f: CustomFieldRule) -> Self {
        self.compile = Some(f);
        self
    }
    const fn time_attribute(
        mut self,
        unit: Unit,
        field: &'static str,
        attribute: TimeAttribute,
    ) -> Self {
        self.sql = Some(Expr::StoredTime {
            unit,
            field,
            attribute,
        });
        self
    }

    pub fn expr(&self, a: &Aliases, now: i64) -> Option<String> {
        query_language::depth::deeper(|| self.sql.map(|e| e.render(a, now)))
    }
}
polylogue_model::stored_names! {
    /// How the source time behind a temporal field is stored: a message's or
    /// session's time tuple, an event body, or the latest of a session's
    /// message times. Conditions compare the millisecond columns; the stored
    /// time is read for its quality and by order relations.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum TimeStorage {
        Tuple => "tuple",
        Event => "event",
        Latest => "latest",
    }
}
polylogue_model::stored_names! {
    #[derive(Clone, Copy)]
    pub enum TimeAttribute {
        Quality => "quality",
        Precision => "precision",
    }
}
/// Partial index recording stored period lengths (`until - start`) for one
/// table and time column, so a lower bound on a period's end seeks the start
/// index instead of scanning the table.
#[derive(Clone, Copy)]
pub(crate) struct PeriodIndex {
    pub table: &'static str,
    pub index: &'static str,
    pub start: &'static str,
    pub until: &'static str,
}

/// A time a condition tests, as the columns that hold it (docs/query.md,
/// times): its start, the exclusive end of its period (NULL for an
/// instant, for an unknown time and for a calendar grain without a bound)
/// and its precision, all in milliseconds. `bytes` and `storage` hold the
/// whole source time, read only for its quality and by order relations.
pub(crate) struct StoredTime {
    pub at: String,
    pub until: String,
    pub precision: String,
    /// The partial index that gives this column's longest stored period, so a
    /// lower bound on the end of a period reads a range of starts; `None` for
    /// a table small enough to read whole.
    pub periods: Option<PeriodIndex>,
    pub bytes: String,
    pub storage: TimeStorage,
    /// A time Polylogue's own clock recorded: intrinsic, to the instant.
    pub own_clock: bool,
}

impl StoredTime {
    /// An instant computed by `expr`, such as an aggregate of times: its
    /// own period, so a time test reads it as it reads a stored instant.
    pub(crate) fn instant(expr: String) -> Self {
        StoredTime {
            until: "NULL".into(),
            precision: "'instant'".into(),
            periods: None,
            bytes: "NULL".into(),
            storage: TimeStorage::Tuple,
            own_clock: false,
            at: expr,
        }
    }

    fn attribute(&self, attribute: TimeAttribute) -> String {
        match attribute {
            TimeAttribute::Precision => self.precision.clone(),
            TimeAttribute::Quality if self.own_clock => {
                format!("iif({} IS NULL, NULL, 'intrinsic')", self.at)
            }
            TimeAttribute::Quality => format!(
                "pl_time_attribute({}, '{}', 'quality')",
                self.bytes,
                self.storage.as_str()
            ),
        }
    }

    /// The last millisecond of the time's period: the instant itself, the
    /// end of a period less one, or NULL when the time or its end is
    /// unknown, so any comparison of it is unknown too.
    pub(crate) fn last(&self) -> String {
        format!(
            "coalesce({} - 1, iif({} = 'instant', {}, NULL))",
            self.until, self.precision, self.at
        )
    }

    /// The longest stored period, read by one seek in its index.
    pub(crate) fn longest(&self) -> Option<String> {
        self.periods.map(|p| {
            format!(
                "(SELECT coalesce(max({until} - {start}), 0) FROM {table} \
                 INDEXED BY {index} WHERE {until} IS NOT NULL)",
                table = p.table,
                index = p.index,
                start = p.start,
                until = p.until,
            )
        })
    }
}
pub(crate) fn stored_time(unit: Unit, field: &str, a: &Aliases) -> Option<StoredTime> {
    let (at, until, precision, periods, bytes, storage) = match (unit, field) {
        (Messages | Blocks | Attachments | ToolCalls, "at") => (
            "{m}.at",
            "{m}.at_until",
            "{m}.at_precision",
            Some(PeriodIndex {
                table: "message",
                index: "message_period",
                start: "at",
                until: "at_until",
            }),
            "{m}.at_time".to_owned(),
            TimeStorage::Tuple,
        ),
        (Sessions, "started") => (
            "{s}.started_at",
            "{s}.started_until",
            "{s}.started_precision",
            Some(PeriodIndex {
                table: "session",
                index: "session_started_period",
                start: "started_at",
                until: "started_until",
            }),
            "{s}.started_time".to_owned(),
            TimeStorage::Tuple,
        ),
        // The latest of the session's message times, which the session
        // summary keeps; its quality is read from the messages.
        (Sessions, "last_active") => (
            "{s}.last_active_at",
            "{s}.last_active_until",
            "{s}.last_active_precision",
            Some(PeriodIndex {
                table: "session",
                index: "session_last_active_period",
                start: "last_active_at",
                until: "last_active_until",
            }),
            "(SELECT pl_time_latest({s}_activity.at_time) FROM message {s}_activity \
              WHERE {s}_activity.session_pk={s}.pk AND {s}_activity.at IS NOT NULL)"
                .to_owned(),
            TimeStorage::Latest,
        ),
        (Events | Pastes, "at") => (
            "{r}.at",
            "{r}.at_until",
            "{r}.at_precision",
            Some(PeriodIndex {
                table: "event",
                index: "event_period",
                start: "at",
                until: "at_until",
            }),
            crate::content::sql_for(crate::content::BODY_BYTES_SQL, "{r}p"),
            TimeStorage::Event,
        ),
        (Documents, "source_time") => (
            "{r}.at",
            "{r}.at_until",
            "{r}.at_precision",
            None,
            "(SELECT {r}_time.at_details FROM document_parse {r}_time WHERE {r}_time.document_id={r}.id AND {r}_time.input_pk={r}.input_pk AND {r}_time.chain={r}.source_chain)".to_owned(),
            TimeStorage::Tuple,
        ),
        // The time of the message reporting the call's result: its
        // recorded period and accuracy; none for a call without one.
        (ToolCalls, "result_at") => {
            let result = |column: &str| {
                format!(
                    "(SELECT {{t}}_result.{column} FROM message {{t}}_result \
                     WHERE {{t}}_result.session_pk={{t}}.session_pk AND {{t}}_result.id={{t}}.result_message_id)"
                )
            };
            return Some(StoredTime {
                at: a.expand("{t}.result_at"),
                until: a.expand(&result("at_until")),
                precision: a.expand(&result("at_precision")),
                periods: None,
                bytes: a.expand(&result("at_time")),
                storage: TimeStorage::Tuple,
                own_clock: false,
            });
        }
        // When the daemon prepared the delivery, by its own clock.
        (Deliveries, "at") => {
            return Some(StoredTime {
                at: a.expand("{r}.at"),
                until: "NULL".into(),
                precision: a.expand("iif({r}.at IS NULL, NULL, 'instant')"),
                periods: None,
                bytes: "NULL".into(),
                storage: TimeStorage::Tuple,
                own_clock: true,
            });
        }
        _ => return None,
    };
    Some(StoredTime {
        at: a.expand(at),
        until: a.expand(until),
        precision: a.expand(precision),
        periods,
        bytes: a.expand(&bytes),
        storage,
        own_clock: false,
    })
}
pub(crate) fn time_window(unit: Unit, since: bool, a: &Aliases) -> Option<StoredTime> {
    let field = if unit == Sessions && !since {
        "started"
    } else {
        polylogue_query::units::spec(unit).main_time?
    };
    stored_time(unit, field, a)
}

/// One value of a `has:` field and the condition it stands for, over the
/// row's alias (`s` for sessions, `m` for messages).
pub struct HasValue {
    pub name: &'static str,
    pub sql: fn(&str) -> String,
}

/// A tool result is evidence even in a user-role message. Otherwise a file
/// going to the model alone cannot identify its supplier.
pub(crate) const ATTACHMENT_SUPPLIER: &str = "CASE
    WHEN {b}.kind='tool_result' THEN 'tool'
    WHEN {m}.written_by='human' AND json_extract({r}.value,'$.direction')='input' THEN 'operator'
    WHEN {m}.written_by='model' AND json_extract({r}.value,'$.direction')='output' THEN 'model'
    END";

/// Only tool results need a body read. Their attachment list stays in the
/// block even when the output text and structured data are stored separately.
pub(crate) fn block_has_attachments(b: &str) -> String {
    let body = crate::content::sql_for(crate::content::BODY_BYTES_SQL, b);
    format!(
        "CASE WHEN {b}.kind = 'tool_result' THEN pl_has_attachments({body})
              ELSE {b}.kind IN ('image', 'file') END"
    )
}

fn message_has_attachments(m: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM block xb WHERE xb.message_pk = {m}.pk AND {})",
        block_has_attachments("xb")
    )
}

pub const SESSION_HAS: [HasValue; 8] = [
    HasValue {
        name: "thinking",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM block xb JOIN message xm ON xm.pk = xb.message_pk WHERE {} AND xb.kind = 'thinking')",
                own_messages("xm", Some(&format!("= {s}.pk")))
            )
        },
    },
    HasValue {
        name: "tool_calls",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM tool_call xt JOIN block xb ON xb.pk = xt.call_block_pk JOIN message xm ON xm.pk = xb.message_pk WHERE {})",
                own_messages("xm", Some(&format!("= {s}.pk")))
            )
        },
    },
    HasValue {
        name: "errors",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM tool_call xt JOIN block xb ON xb.pk = xt.call_block_pk JOIN message xm ON xm.pk = xb.message_pk WHERE {} AND xt.outcome = 'error')",
                own_messages("xm", Some(&format!("= {s}.pk")))
            )
        },
    },
    HasValue {
        name: "attachments",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM message xm WHERE xm.session_pk = {s}.pk AND {})",
                message_has_attachments("xm")
            )
        },
    },
    HasValue {
        name: "compaction",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM event xe WHERE xe.session_pk = {s}.pk AND xe.kind = 'compaction')"
            )
        },
    },
    HasValue {
        name: "branches",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM message xm WHERE xm.session_pk = {s}.pk AND xm.on_active_path = 0)"
            )
        },
    },
    HasValue {
        name: "note",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM authored.annotation hn JOIN authored.annotation_link ht ON ht.annotation = hn.id AND ht.role = 'about' \
                 WHERE (ht.ref = 'session:' || {s}.id OR ht.ref IN (SELECT pl_reference('message', xm.id) FROM message xm WHERE xm.session_pk = {s}.pk)) \
                 AND {})",
                current_annotation("hn")
            )
        },
    },
    HasValue {
        name: "conflict",
        sql: |s| {
            format!(
                "EXISTS (SELECT 1 FROM authored.annotation hn JOIN authored.annotation_link ht ON ht.annotation = hn.id AND ht.role = 'about' \
                 WHERE ht.ref = 'session:' || {s}.id AND {} AND {})",
                current_annotation("hn"),
                crate::annotations::sql::in_conflict(
                    "hn",
                    &crate::annotations::sql::revisions(None)
                )
            )
        },
    },
];

pub const MESSAGE_HAS: [HasValue; 4] = [
    HasValue {
        name: "thinking",
        sql: |m| {
            format!(
                "EXISTS (SELECT 1 FROM block xb WHERE xb.message_pk = {m}.pk AND xb.kind = 'thinking')"
            )
        },
    },
    HasValue {
        name: "tool_calls",
        sql: |m| {
            format!(
                "EXISTS (SELECT 1 FROM block xb WHERE xb.message_pk = {m}.pk AND xb.kind = 'tool_call')"
            )
        },
    },
    HasValue {
        name: "attachments",
        sql: message_has_attachments,
    },
    HasValue {
        name: "code",
        sql: |m| {
            format!(
                "EXISTS (SELECT 1 FROM block xb JOIN text tx ON tx.id = xb.text_id \
                 JOIN content_group xg ON xg.id = tx.group_id WHERE xb.message_pk = {m}.pk \
                 AND xb.kind = 'text' AND instr(pl_text_at(pl_group_body(xg.body,xg.at,xg.length), tx.start, tx.length), char(96, 96, 96)) > 0)"
            )
        },
    },
];

/// The server in a qualified MCP tool name. A plain tool has no server.
pub(crate) fn mcp_server_name(tool: &str) -> String {
    format!(
        "CASE WHEN {tool} LIKE 'mcp\\_\\_%' ESCAPE '\\' AND instr(substr({tool}, 6), '__') > 0 THEN substr({tool}, 6, instr(substr({tool}, 6), '__') - 1) END"
    )
}

macro_rules! field_rules {
    ($($(#[$doc:meta])* $id:ident = $declaration:expr => $rule:expr,)*) => {
        /// How the store reads each published field.
        pub fn rule(id: FieldId) -> Rule {
            match id {
                $(FieldId::$id => $rule,)*
                // [`expr`] gives its SQL.
                FieldId::Asked(asked) if asked.declaration().kind == Kind::Special => {
                    Rule::NONE.custom(super::compile::custom_fields::one_of_several)
                }
                FieldId::Asked(_) => Rule::NONE,
            }
        }
    };
}

polylogue_query::polylogue_field_declarations!(field_rules);

pub use polylogue_query::fields::lookup;

/// The SQL of a field's value.
pub fn expr(id: FieldId, a: &Aliases, now: i64) -> Option<String> {
    match id {
        FieldId::Asked(asked) => {
            let field = asked.declaration();
            answer(field.unit, field.name, a)
        }
        id => rule(id).expr(a, now),
    }
}

/// The settled answer to the archive's field `name` for a row of `unit`, or
/// for `name.why` the reason it has one or none. The row's cells are found
/// by the reference an answer is stored under.
pub(crate) fn answer(unit: Unit, name: &str, a: &Aliases) -> Option<String> {
    let target = match unit {
        Unit::ToolCalls => rule(FieldId::ToolCallsBlock).expr(a, 0)?,
        Unit::Blocks => rule(FieldId::BlocksId).expr(a, 0)?,
        Unit::Sessions => a.expand("'session:' || {s}.id"),
        Unit::Messages => a.expand("pl_reference('message', {m}.id)"),
        Unit::Orders => a.expand("pl_reference('message', {r}.id)"),
        Unit::Documents => a.expand("pl_reference('document', {r}.id)"),
        Unit::Annotations => a.expand("pl_reference('annotation', {r}.root)"),
        Unit::Deliveries => a.expand("pl_reference('delivery', {r}.id)"),
        _ => return None,
    };
    let base = name
        .strip_suffix(polylogue_query::asked::WHY)
        .unwrap_or(name);
    debug_assert!(polylogue_model::annotation::fields::valid_name(base));
    let cells = format!("c.field = '{base}' AND c.target = {target}");
    Some(if base == name {
        crate::annotations::fields::settled(&cells)
    } else {
        crate::annotations::fields::standing(&cells)
    })
}

/// The rows of `unit` that have an answer to the archive's field `name`, as
/// a condition an index of the row's table serves. None for a unit whose
/// rows are few or have no such index.
pub(crate) fn answered(unit: Unit, name: &str, a: &Aliases) -> Option<String> {
    let base = name
        .strip_suffix(polylogue_query::asked::WHY)
        .unwrap_or(name);
    let answers = |read: &str| {
        format!("SELECT {read}(ac.target) FROM authored.value_cell ac WHERE ac.field='{base}'")
    };
    let messages = answers("pl_reference_message");
    Some(a.expand(&match unit {
        Unit::Sessions => format!("{{s}}.id IN ({})", answers("pl_reference_session")),
        Unit::Messages => format!("{{m}}.id IN ({messages})"),
        Unit::Orders => format!("{{r}}.id IN ({messages})"),
        Unit::Blocks | Unit::ToolCalls => format!("{{m}}.id IN ({messages})"),
        _ => return None,
    }))
}

/// SQL over the aliases a unit's row is read through.
#[derive(Debug, Clone)]
pub struct Aliases {
    pub s: String,
    pub m: String,
    pub b: String,
    pub t: String,
    pub cb: String,
    pub row: String,
    /// An annotation selection read as of this cutoff (`seen_by:`): its
    /// rows' standing is read as it stood then, not today.
    pub as_of: Option<i64>,
}

impl Aliases {
    pub fn plain() -> Self {
        Self {
            s: "s".into(),
            m: "m".into(),
            b: "b".into(),
            t: "t".into(),
            cb: "cb".into(),
            row: "r".into(),
            as_of: None,
        }
    }

    /// A template with its alias placeholders filled in.
    pub fn expand(&self, template: &str) -> String {
        template
            .replace("{s}", &self.s)
            .replace("{m}", &self.m)
            .replace("{cb}", &self.cb)
            .replace("{b}", &self.b)
            .replace("{t}", &self.t)
            .replace("{r}", &self.row)
    }

    pub fn suffixed(n: usize) -> Self {
        Self {
            s: format!("s{n}"),
            m: format!("m{n}"),
            b: format!("b{n}"),
            t: format!("t{n}"),
            cb: format!("cb{n}"),
            row: format!("r{n}"),
            as_of: None,
        }
    }
}

pub use crate::session_sql::{counts_as_action, own_messages};

/// The live states.
pub use polylogue_query::fields::LIVE_STATES;

/// One part of session alias `s`'s live view at `now`, computed by
/// [`polylogue_model::live::view`] through the `pl_live` SQL function:
/// `state`, `until`, `since`, `waiting_on`, `stall`, `process_alive` or
/// `rank`.
fn live_part(s: &str, part: &str, now: i64) -> String {
    format!("pl_live({s}.live_facts, {s}.last_active_at, {now}, '{part}')")
}

/// The live state of session alias `s` at `now`.
pub fn live_state(s: &str, now: i64) -> String {
    live_part(s, "state", now)
}

/// When `s`'s live state or stall changes with no new live events; NULL when
/// only new live events can change them.
pub fn live_until(s: &str, now: i64) -> String {
    live_part(s, "until", now)
}

/// The sum of a column over session `s`'s own responses, the population
/// every usage figure sums.
fn own_sum(s: &str, col: &str) -> String {
    crate::measure::own_responses_sum(&format!("{s}.pk"), &format!("m.{col}"))
}

fn sessions_hidden(a: &Aliases) -> String {
    hidden(&a.s)
}

fn sessions_root(a: &Aliases) -> String {
    crate::lineage::lineage_column_sql(&format!("{}.pk", a.s), "root")
}

fn sessions_depth(a: &Aliases) -> String {
    crate::lineage::lineage_column_sql(&format!("{}.pk", a.s), "depth")
}

fn sessions_title(a: &Aliases) -> String {
    crate::session_sql::display_title(&a.s)
}

fn sessions_outcome(a: &Aliases) -> String {
    format!(
        "(SELECT CASE WHEN count(*)=0 THEN '{missing}' WHEN count(*)=1 THEN min(pl_lower(CASE json_type(n.value) WHEN 'text' THEN json_extract(n.value,'$') ELSE json_extract(n.value,'$.text') END)) ELSE NULL END FROM authored.annotation n JOIN authored.annotation_link nt ON nt.annotation=n.id AND nt.role='about' WHERE n.kind='outcome' AND nt.ref='session:' || {s}.id AND {live})",
        missing = polylogue_query::fields::NO_SESSION_OUTCOME,
        s = a.s,
        live = current_annotation("n"),
    )
}

/// The tool call a child process started during: the session's call whose
/// start is at or before the process's first sighting and whose result
/// came after it (or has not come). Never from command text.
pub(crate) fn processes_tool_call(a: &Aliases) -> String {
    format!(
        "(CASE WHEN {r}.role = 'child' THEN (SELECT tc.call_id FROM tool_call tc \
         WHERE tc.session_pk = {r}.session_pk AND tc.at <= {r}.started_at \
         AND (tc.result_at IS NULL OR tc.result_at >= {r}.started_at) \
         ORDER BY tc.at DESC LIMIT 1) END)",
        r = a.row
    )
}

/// What a process used while the session ran in it. A child's counters run
/// from its own start. A harness can have served other sessions before, so
/// its share starts at the session's first reading and needs two.
pub(crate) fn process_used(a: &Aliases, counter: &str) -> String {
    format!(
        "(SELECT CASE WHEN {r}.role = 'child' THEN max(u.{counter}) \
                 WHEN count(u.{counter}) > 1 THEN max(u.{counter}) - min(u.{counter}) END \
          FROM live_reading u WHERE {of})",
        r = a.row,
        of = readings_of(a),
    )
}

fn readings_of(a: &Aliases) -> String {
    format!(
        "u.session_pk = {r}.session_pk AND u.boot_id = {r}.boot_id AND u.pid = {r}.pid \
         AND u.start = {r}.start",
        r = a.row
    )
}

pub(crate) fn process_resident_bytes(a: &Aliases) -> String {
    format!(
        "(SELECT max(u.resident_bytes) FROM live_reading u WHERE {})",
        readings_of(a)
    )
}

/// The latest reading that held counters.
pub(crate) fn process_counters_at(a: &Aliases) -> String {
    format!(
        "(SELECT max(u.at) FROM live_reading u WHERE {} \
          AND coalesce(u.logical_read_bytes, u.cpu_ms) IS NOT NULL)",
        readings_of(a)
    )
}

/// Another session ran in the process `r` (its boot, pid and start) between
/// `from` and `until`. A reused pid has another start.
fn serves_another_session(r: &str, from: &str, until: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM live_process o WHERE o.boot_id = {r}.boot_id AND o.pid = {r}.pid \
          AND o.start = {r}.start AND o.session_pk <> {r}.session_pk \
          AND ({until} IS NULL OR o.started_at <= {until}) \
          AND (o.ended_at IS NULL OR o.ended_at >= {from}))"
    )
}

pub(crate) fn process_io_attribution(a: &Aliases) -> String {
    format!(
        "(CASE WHEN {used} IS NULL THEN 'unmeasured' WHEN {shared} THEN 'shared' \
          ELSE 'exclusive' END)",
        used = process_used(a, "logical_read_bytes"),
        shared = serves_another_session(
            &a.row,
            &format!("{}.started_at", a.row),
            &format!("{}.ended_at", a.row)
        ),
    )
}

/// Why a process has no I/O figures; empty when it has them.
pub(crate) fn process_io_unavailable(a: &Aliases) -> String {
    format!(
        "(CASE WHEN {used} IS NULL THEN coalesce(\
            (SELECT u.unavailable FROM live_reading u WHERE {of} AND u.unavailable IS NOT NULL \
             ORDER BY u.observed DESC LIMIT 1), \
            CASE WHEN EXISTS (SELECT 1 FROM live_reading u WHERE {of}) \
                 THEN 'only one reading of the harness process' \
                 ELSE 'no counters were recorded' END) END)",
        used = process_used(a, "logical_read_bytes"),
        of = readings_of(a),
    )
}

/// The measured call a tool call row is.
fn measured_call(a: &Aliases, value: &str) -> String {
    format!(
        "(SELECT {value} FROM live_call c WHERE {of} \
          ORDER BY c.session_pk <> {t}.session_pk, c.session_pk LIMIT 1)",
        of = hook_rows_of("c", &a.t),
        t = a.t
    )
}

/// The rows `r` of a table of hook readings that are of the tool call `t`. A
/// subagent's hooks name the session that spawned it, so its calls are looked
/// for there as well.
pub(crate) fn hook_rows_of(r: &str, t: &str) -> String {
    format!(
        "{r}.call_id = {t}.call_id \
          AND ({r}.session_pk = {t}.session_pk OR {r}.session_pk IN (\
            WITH RECURSIVE spawner(id) AS (\
              SELECT l.parent_id FROM session_link l WHERE l.kind = 'spawn' \
                AND l.child_id = (SELECT cs.id FROM session cs WHERE cs.pk = {t}.session_pk) \
              UNION SELECT l.parent_id FROM spawner JOIN session_link l \
                ON l.child_id = spawner.id AND l.kind = 'spawn') \
            SELECT ps.pk FROM spawner JOIN session ps ON ps.id = spawner.id))"
    )
}

/// Another call holds the entry `h` too, or may: it ran at the same time and
/// its own window on that log, or on one it did not name, is not known.
fn head_move_overlapped(h: &str) -> String {
    let other =
        |r: &str| format!("({r}.session_pk <> {h}.session_pk OR {r}.call_id <> {h}.call_id)");
    // A short call that ended after the window began ended at most an hour
    // after the window did, which bounds the search; long ones are few.
    let unread = |when: &str| {
        format!(
            "EXISTS (SELECT 1 FROM live_head_window hw JOIN live_head_window u \
              ON u.log IN (hw.log, '') AND u.unavailable IS NOT NULL AND {when} \
              AND u.ended_at >= hw.started_at AND coalesce(u.started_at, u.ended_at) <= hw.ended_at \
              WHERE hw.session_pk = {h}.session_pk AND hw.call_id = {h}.call_id \
              AND hw.log = {h}.log AND {})",
            other("u")
        )
    };
    format!(
        "(EXISTS (SELECT 1 FROM live_head_move o WHERE o.log = {h}.log \
            AND o.position = {h}.position AND o.after_id = {h}.after_id AND {}) \
          OR {} OR {})",
        other("o"),
        unread("u.ended_at <= hw.ended_at + 3600000"),
        unread("u.ended_at - u.started_at >= 3600000"),
    )
}

/// The commits the call's own output reported, among those that appeared.
fn head_move_reported(h: &str, t: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM commit_link cl WHERE cl.session_pk = {t}.session_pk \
          AND cl.evidence_block_pk = {t}.call_block_pk \
          AND substr({h}.after_id, 1, length(cl.commit_hash)) = cl.commit_hash)"
    )
}

/// The commits that appeared in a HEAD log during a call, in the log's order.
fn tool_call_head_commits(a: &Aliases) -> String {
    format!(
        "(SELECT group_concat(id, ' ') FROM (SELECT h.after_id AS id FROM live_head_move h \
          WHERE {} AND h.creates ORDER BY h.log, h.position))",
        hook_rows_of("h", &a.t)
    )
}

/// What is known of who made them. The weakest answer of several stands.
fn tool_call_head_attribution(a: &Aliases) -> String {
    let t = &a.t;
    let moves = format!(
        "FROM live_head_move h WHERE {} AND h.creates",
        hook_rows_of("h", t)
    );
    let windows = format!("FROM live_head_window w WHERE {}", hook_rows_of("w", t));
    let reported = head_move_reported("h", t);
    let overlapped = head_move_overlapped("h");
    format!(
        "(CASE WHEN EXISTS (SELECT 1 {moves}) THEN \
            CASE WHEN EXISTS (SELECT 1 {moves} AND NOT {reported} AND {overlapped}) THEN 'overlapped' \
                 WHEN EXISTS (SELECT 1 {moves} AND NOT {reported}) THEN 'during' \
                 ELSE 'reported' END \
          WHEN NOT EXISTS (SELECT 1 {windows}) \
            OR EXISTS (SELECT 1 {windows} AND w.unavailable IS NOT NULL) THEN 'unmeasured' \
          ELSE 'none' END)"
    )
}

/// Why it is not known what happened to HEAD during a call.
fn tool_call_head_unavailable(a: &Aliases) -> String {
    let windows = format!("FROM live_head_window w WHERE {}", hook_rows_of("w", &a.t));
    format!(
        "(CASE WHEN NOT EXISTS (SELECT 1 {windows}) THEN 'no hook read a HEAD log around it' \
          ELSE (SELECT w.unavailable {windows} AND w.unavailable IS NOT NULL ORDER BY w.log LIMIT 1) END)"
    )
}

fn tool_call_used(a: &Aliases, counter: &str) -> String {
    measured_call(a, &format!("c.{counter}"))
}

fn tool_call_io_attribution(a: &Aliases) -> String {
    let shared = serves_another_session("c", "coalesce(c.started_at, c.ended_at)", "c.ended_at");
    let measured = measured_call(
        a,
        &format!(
            "CASE WHEN c.logical_read_bytes IS NULL THEN 'unmeasured' \
             WHEN {shared} THEN 'shared' WHEN c.overlapped THEN 'overlapped' \
             ELSE 'exclusive' END"
        ),
    );
    format!("coalesce({measured}, 'unmeasured')")
}

/// Why a tool call has no I/O figures; empty when it has them.
fn tool_call_io_unavailable(a: &Aliases) -> String {
    let measured = measured_call(
        a,
        "CASE WHEN c.logical_read_bytes IS NULL \
         THEN coalesce(c.unavailable, 'its counters could not be compared') ELSE '' END",
    );
    format!("nullif(coalesce({measured}, 'no hook recorded counters at its end'), '')")
}

pub(crate) fn deliveries_outcome(a: &Aliases) -> String {
    format!(
        "COALESCE({}, 'prepared')",
        crate::context::deciding_delivery_event(&a.row, "outcome")
    )
}

fn deliveries_detail(a: &Aliases) -> String {
    crate::context::deciding_delivery_event(&a.row, "detail")
}

/// An explicit source turn outranks the event's transcript position. A late
/// error can arrive after the next prompt. Read bodies only on projection.
fn turns_source_errors(a: &Aliases) -> String {
    format!(
        "(SELECT json_group_array(json({data}) ORDER BY se.session_order,se.id)
          FROM event se JOIN event_parse sep ON sep.pk=se.statement_pk
          WHERE se.session_pk={r}.session_pk AND se.kind='error'
          AND EXISTS (SELECT 1 FROM message sm WHERE {own}
              AND (sm.session_order,sm.id)>=({r}.first_order,{r}.first_id)
              AND (sm.session_order,sm.id)<(coalesce({r}.next_order,X'FF'),coalesce({r}.next_id,''))
              AND CASE WHEN json_type({data},'$.turn_id')='text'
                  THEN json_extract(sm.attrs_json,'$.attrs.turn_id')=json_extract({data},'$.turn_id')
                  ELSE sm.id=se.after_message_id END))",
        data=crate::content::sql_for(EVENT_DATA_SQL,"se"),
        own=own_messages("sm",Some("=se.session_pk")),
        r=a.row,
    )
}

fn turns_corrected(a: &Aliases) -> String {
    format!(
        "EXISTS (SELECT 1 FROM authored.annotation nc JOIN authored.annotation_link nct ON nct.annotation = nc.id AND nct.role = 'about' \
         WHERE nc.kind = 'correction' AND nct.ref = pl_reference('message', {r}.answer) \
         AND {} AND NOT {})",
        current_annotation("nc"),
        withdrawn_annotation("nc"),
        r = a.row
    )
}

fn sessions_input_tokens(a: &Aliases) -> String {
    own_sum(&a.s, "input_tokens")
}

fn sessions_output_tokens(a: &Aliases) -> String {
    own_sum(&a.s, "output_tokens")
}

fn sessions_reasoning_tokens(a: &Aliases) -> String {
    own_sum(&a.s, "reasoning_tokens")
}

fn sessions_cache_read_tokens(a: &Aliases) -> String {
    own_sum(&a.s, "cache_read_tokens")
}

fn sessions_cache_write_tokens(a: &Aliases) -> String {
    own_sum(&a.s, "cache_write_tokens")
}

fn sessions_cost(a: &Aliases) -> String {
    crate::measure::cost_of(&format!("{}.pk", a.s))
}

fn sessions_unpriced_responses(a: &Aliases) -> String {
    crate::measure::unpriced_in(&format!("{}.pk", a.s))
}

fn sessions_tree_cost(a: &Aliases) -> String {
    crate::measure::cost_of(&spawn_tree(&a.s))
}

fn sessions_tree_unpriced_responses(a: &Aliases) -> String {
    crate::measure::unpriced_in(&spawn_tree(&a.s))
}

fn sessions_live(a: &Aliases, now: i64) -> String {
    live_state(&a.s, now)
}

fn sessions_waiting(a: &Aliases, now: i64) -> String {
    format!("({} = 'waiting')", live_state(&a.s, now))
}

fn sessions_running(a: &Aliases, now: i64) -> String {
    running(&a.s, now)
}

pub(crate) fn running(s: &str, now: i64) -> String {
    live_part(s, "running", now)
}

fn sessions_waiting_on(a: &Aliases, now: i64) -> String {
    live_part(&a.s, "waiting_on", now)
}

fn sessions_stall(a: &Aliases, now: i64) -> String {
    live_part(&a.s, "stall", now)
}

fn sessions_process_alive(a: &Aliases, now: i64) -> String {
    live_part(&a.s, "process_alive", now)
}

fn sessions_live_until(a: &Aliases, now: i64) -> String {
    live_until(&a.s, now)
}

fn sessions_live_since(a: &Aliases, now: i64) -> String {
    live_part(&a.s, "since", now)
}

fn sessions_live_rank(a: &Aliases, now: i64) -> String {
    live_part(&a.s, "rank", now)
}

/// Peers: the other sessions working, waiting or idle in the same
/// repository (by its identity) or, when either has no repository
/// identity, in the same working directory. Symmetric by construction.
pub(crate) fn sessions_peers(a: &Aliases, now: i64) -> String {
    let s = &a.s;
    let active = |x: &str| format!("{} IN ('working', 'waiting', 'idle')", live_state(x, now));
    format!(
        "(SELECT group_concat(pe.id, ' ') FROM (SELECT pp.id FROM session pp WHERE pp.pk <> {s}.pk \
         AND pp.live_last_at IS NOT NULL AND {mine} AND {theirs} \
         AND coalesce({theirs_key} = {mine_key}, pp.cwd = {s}.cwd) \
         ORDER BY pp.id) pe)",
        mine = active(s),
        theirs = active("pp"),
        mine_key = places::session(s, "key"),
        theirs_key = places::session("pp", "key"),
    )
}

fn notes_current(a: &Aliases) -> String {
    format!("({})", standing(a, "current"))
}

/// The operator's judgment of this exact revision: the key of the current
/// operator `judgment` about it. Judging again revises the judgment, so one
/// family holds it; several current values that differ are `conflict`.
fn notes_judged(a: &Aliases) -> String {
    format!(
        "(SELECT CASE WHEN count(DISTINCT j.key) > 1 THEN 'conflict' ELSE min(j.key) END FROM authored.annotation j JOIN authored.annotation_link jt ON jt.annotation=j.id AND jt.role='about' WHERE jt.ref=pl_reference('annotation',{r}.root,{r}.id) AND j.kind='judgment' AND j.author='operator' AND {live})",
        r = a.row,
        live = annotation_sql::has_state("j", "current", &annotation_sql::revisions(a.as_of)),
    )
}

fn notes_withdrawn(a: &Aliases) -> String {
    format!("({})", standing(a, "withdrawn"))
}

/// Whether the annotation row stands in `state`: today, or as of the
/// selection's `seen_by:` cutoff, as its membership is read.
fn standing(a: &Aliases, state: &str) -> String {
    annotation_sql::has_state(&a.row, state, &annotation_sql::revisions(a.as_of))
}

pub use crate::annotations::sql::{current_annotation, withdrawn_annotation};

/// When Polylogue first had message `m`'s bytes: the earliest time a
/// revision long enough to cover its records was read, over all statements
/// associated with the displayed message.
pub fn first_seen_of(m: &str) -> String {
    format!(
        "(SELECT min(fr.seen_at) FROM message_parse fo \
         JOIN input_key fi ON fi.pk = fo.input_pk \
         JOIN inputs.revision fr ON fr.input = fi.id AND fr.chain = fo.chain \
         AND fr.length > fo.source_start AND fr.length >= fo.source_start + fo.source_length \
         WHERE fo.message_pk = {m}.pk)"
    )
}

macro_rules! open_call {
    () => {
        "({t}.result_message_id IS NULL AND {t}.outcome = 'unknown' \
         AND coalesce(json_extract({s}.live_facts, '$.open_call.call_id') = {t}.call_id, 0))"
    };
}

/// A stored `unknown` call with no result that the session's live state
/// names as its open call: the `pending` outcome, decided when read.
pub(crate) const OPEN_CALL: &str = open_call!();

/// A call's outcome as a column shows, sorts and groups it: `pending` for
/// the open call and no value for a stored `unknown`, as its condition
/// reads it.
pub(crate) const CALL_OUTCOME_VALUE: &str = concat!(
    "NULLIF(CASE WHEN ",
    open_call!(),
    " THEN 'pending' ELSE {t}.outcome END, 'unknown')"
);

pub(crate) fn call_outcome(a: &Aliases) -> String {
    format!(
        "CASE WHEN {} THEN 'pending' ELSE {}.outcome END",
        a.expand(OPEN_CALL),
        a.t
    )
}

fn message_first_seen(a: &Aliases) -> String {
    first_seen_of(&a.m)
}

fn session_first_seen(a: &Aliases) -> String {
    format!(
        "(SELECT min({}) FROM message fm WHERE fm.session_pk = {}.pk)",
        first_seen_of("fm"),
        a.s
    )
}

/// An event's first observation on the chosen statement's chain.
pub fn event_first_seen(a: &Aliases) -> String {
    format!(
        "(SELECT min(fr.seen_at) FROM inputs.revision fr \
         WHERE fr.input = {r}i.id AND fr.chain = {r}p.chain \
         AND fr.length > {r}p.source_start AND fr.length >= {r}p.source_start + coalesce({r}p.source_length, 0))",
        r = a.row
    )
}

/// Read current targets once per statement, starting at the few hidden
/// notes. The complete reference matters: a link into a session is not
/// a link to the session itself.
fn hidden_targets() -> String {
    format!(
        "SELECT ht.ref FROM authored.annotation hn CROSS JOIN authored.annotation_link ht
         ON ht.annotation = hn.id AND ht.role = 'about'
         WHERE hn.kind = 'hidden' AND ht.ref >= 'session:' AND ht.ref < 'session;' AND {}",
        current_annotation("hn")
    )
}

/// A missing session has no hidden note, even in a positive projection.
pub fn hidden(s: &str) -> String {
    format!(
        "coalesce(('session:' || {s}.id) IN ({}), 0)",
        hidden_targets()
    )
}

/// A row with a required session key can skip joining every message to
/// its session. Resolve today's hidden references to keys once per read.
pub(super) fn visible_session_key(key: &str) -> String {
    format!(
        "{key} NOT IN (SELECT hs.pk FROM session hs WHERE hs.id IN ({}))",
        hidden_session_ids()
    )
}

/// Status and grouped listings start at the same targets. Keep only exact
/// session references, even when a more specific reference parses to an ID.
pub fn hidden_session_ids() -> String {
    exact_session_ids(&hidden_targets())
}

/// Only a whole-session target can change the session's own annotations.
pub(super) fn exact_session_ids(targets: &str) -> String {
    format!(
        "SELECT pl_reference_session(ref) FROM ({targets})
         WHERE ref = 'session:' || pl_reference_session(ref)"
    )
}

/// The session and every session below it through `spawn` links: its tree
/// (docs/measures.md, session cost). Continuations, forks and resumes are
/// not trees, so a child belongs to exactly one.
pub fn spawn_tree(s: &str) -> String {
    format!(
        "WITH RECURSIVE tr(pk) AS (SELECT {s}.pk UNION SELECT lc.pk FROM session_link l \
         INDEXED BY session_link_key \
         JOIN session lp ON lp.id = l.parent_id JOIN tr ON tr.pk = lp.pk \
         JOIN session lc ON lc.id = l.child_id \
         WHERE l.kind = 'spawn') SELECT pk FROM tr"
    )
}

/// The priced responses of spawned sessions. A priced session with no spawn
/// links has zero subagent cost; an unresolved or unpriced subtree stays unknown.
fn subagent_cost(a: &Aliases) -> String {
    let s = &a.s;
    let own = crate::measure::cost_of(&format!("{s}.pk"));
    let tree = spawn_tree(s);
    let children = crate::measure::cost_of(&format!("SELECT pk FROM ({tree}) WHERE pk <> {s}.pk"));
    format!(
        "(CASE WHEN EXISTS (SELECT 1 FROM session_link l WHERE l.parent_id = {s}.id AND l.kind='spawn')
          THEN {children} ELSE 0 * {own} END)"
    )
}

/// The session and every session below it through structural links.
pub fn descendants(s: &str) -> String {
    format!(
        "WITH RECURSIVE tr(pk) AS (SELECT {s}.pk UNION SELECT lc.pk FROM session_link l \
         JOIN session lp ON lp.id = l.parent_id JOIN tr ON tr.pk = lp.pk \
         JOIN session lc ON lc.id = l.child_id \
         WHERE l.kind IN ({STRUCTURAL_KINDS})) SELECT pk FROM tr"
    )
}

/// Every session that shows one of the texts in the JSON array `texts`,
/// itself or in a session below it, as pairs `(text_id, pk)`:
/// [`descendants`] read from below.
pub fn sessions_showing(texts: &str) -> String {
    format!(
        "WITH RECURSIVE up(text_id, pk) AS (\
         SELECT hb.text_id, hb.session_pk FROM json_each({texts}) ht \
         CROSS JOIN block hb ON hb.text_id = ht.value \
         UNION SELECT up.text_id, lp.pk FROM up CROSS JOIN session lc ON lc.pk = up.pk \
         CROSS JOIN session_link l ON l.child_id = lc.id CROSS JOIN session lp ON lp.id = l.parent_id \
         WHERE l.kind IN ({STRUCTURAL_KINDS})) SELECT text_id, pk FROM up"
    )
}

/// The known logical root's ID, or the session's ID when its ancestry is unresolved.
pub fn logical_root_id(s: &str) -> String {
    format!(
        "coalesce({}, {s}.id)",
        crate::lineage::lineage_column_sql(&format!("{s}.pk"), "root")
    )
}

/// The logical root's integer row key for joining to stored rows.
pub fn logical_root(s: &str) -> String {
    format!(
        "(SELECT r.pk FROM session r WHERE r.id = {})",
        logical_root_id(s)
    )
}

#[cfg(test)]
mod tests;

/// The alternate's source is the message, or one of its parts' sources is the
/// message or a block or span inside it.
pub(crate) fn message_alternate_match(alternate: &str, part: &str, message: &str) -> String {
    format!(
        "({alternate}.source=pl_reference('message',{message}.id) OR pl_reference_message({part}.source)={message}.id)"
    )
}
fn unapplied_marker(a: &Aliases) -> String {
    format!("{}.pk IN ({})", a.m, crate::annotations::markers::UNAPPLIED)
}
fn message_alternate(a: &Aliases) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.alternate_part vp JOIN authored.alternate v ON v.id=vp.alternate WHERE {} AND {})",
        crate::alternates::current_sql("v"),
        message_alternate_match("v", "vp", &a.m)
    )
}
