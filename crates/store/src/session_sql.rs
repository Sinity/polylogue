//! Session populations and current derived fields shared by query readers.

/// `names(stated_id)`: every session ID the session whose ID is `?1` is
/// shown as: `?1` unless it binds to another session, and each alias it
/// records that binds to it. The rule is the view `session_binding`; this
/// is its reverse seek for one session (the view `session_name` is the
/// same set for every session at once), and the writer's identities read
/// it too.
macro_rules! session_names {
    () => {
        "names(stated_id) AS (
            SELECT ?1 WHERE NOT EXISTS (SELECT 1 FROM session_binding b
                                        WHERE b.alias = ?1 AND b.session_id <> b.alias)
            UNION
            SELECT a.alias FROM session_alias a INDEXED BY session_alias_session
            WHERE a.session_id = ?1 AND a.alias <> ?1
              AND EXISTS (SELECT 1 FROM session_binding b
                          WHERE b.alias = a.alias AND b.session_id = ?1))"
    };
}
pub(crate) use session_names;

/// Exact directory and descendant range, compared as whole path components.
pub fn directory_bounds(directory: &str) -> [String; 3] {
    let base = directory.trim_end_matches('/');
    let exact = if base.is_empty() && !directory.is_empty() {
        "/"
    } else {
        base
    };
    [exact.into(), format!("{base}/"), format!("{base}0")]
}

/// A directory as statements store it: without trailing `/`,
/// except the root itself.
pub fn directory_key(directory: &str) -> &str {
    let base = directory.trim_end_matches('/');
    if base.is_empty() && !directory.is_empty() {
        "/"
    } else {
        base
    }
}

/// The directory `path` and each directory above it, nearest first, in
/// [`directory_key`] form: the stored directories a path lies under.
pub fn directories_above(path: &str) -> Vec<&str> {
    let mut at = directory_key(path);
    let mut above = Vec::new();
    while !at.is_empty() {
        above.push(at);
        at = match at.rfind('/') {
            Some(0) if at != "/" => "/",
            Some(0) | None => break,
            Some(cut) => &at[..cut],
        };
    }
    above
}

pub fn path_under(path: &str, directory: &str) -> bool {
    let [exact, first, end] = directory_bounds(directory);
    path == exact || (path >= first.as_str() && path < end.as_str())
}

pub(crate) fn path_range(path: &str, [exact, first, end]: [String; 3]) -> String {
    format!("({path} = {exact} OR ({path} >= {first} AND {path} < {end}))")
}

/// Bound directory values let SQLite scan the path column by range.
pub fn path_under_sql(path: &str, directory: &str, mut bind: impl FnMut(&str) -> String) -> String {
    path_range(path, directory_bounds(directory).map(|value| bind(&value)))
}

/// A directory read from another row uses the same component range.
pub fn path_under_column(path: &str, directory: &str) -> String {
    let base = format!("rtrim({directory}, '/')");
    path_range(
        path,
        [
            format!("CASE WHEN {base}='' AND {directory}<>'' THEN '/' ELSE {base} END"),
            format!("{base}||'/'"),
            format!("{base}||'0'"),
        ],
    )
}

pub fn live_root(s: &str) -> String {
    format!(
        "(json_extract({s}.live_facts, '$.root') IS NOT NULL AND json_extract({s}.live_facts, '$.root_gone_at') IS NULL AND json_extract({s}.live_facts, '$.ended_at') IS NULL)"
    )
}

/// Keep the two time ranges and the open roots independently seekable.
/// A recently active open root occurs in both sets.
pub static LIVE_CANDIDATES: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "WITH candidate(id) AS (
              SELECT id FROM session INDEXED BY session_live WHERE live_last_at >= ?1
              UNION SELECT id FROM session INDEXED BY session_last_active
                  WHERE last_active_at >= ?2 AND live_last_at IS NULL
              UNION SELECT id FROM session r INDEXED BY session_live_root WHERE {}
          ) SELECT s.id, s.live_facts, s.last_active_at, s.cwd
            FROM candidate c CROSS JOIN session s ON s.id = c.id ORDER BY c.id",
        live_root("r")
    )
});

/// The sessions that can be waiting at `now`: a live root holds the state
/// until an event ends it, hook events alone hold it for the live window
/// ([`polylogue_model::live::view`]).
pub(crate) fn can_wait(now: i64) -> String {
    format!(
        "SELECT id FROM session INDEXED BY session_live WHERE live_last_at >= {}
         UNION SELECT id FROM session r INDEXED BY session_live_root WHERE {}",
        now.saturating_sub(polylogue_model::live::LIVE_WINDOW_MS),
        live_root("r")
    )
}

/// A column, and the SQL that computes it for a session key.
type RowFact = (&'static str, fn(&str) -> String);

/// The columns of `session_triage` that follow from a session's own rows,
/// each with the SQL that computes it for a session key: the summary
/// stores these values, and a read of a session whose summary is not
/// current computes them.
pub(crate) const ROW_FACTS: [RowFact; 4] = [
    ("unanswered_prompt", |session_pk| {
        format!(
            "coalesce((SELECT m.written_by='human' AND coalesce(m.prompt_kind,'prose')<>'command' FROM message m WHERE {} ORDER BY m.session_order DESC,m.id DESC LIMIT 1),0)",
            own_messages("m", Some(&format!("={session_pk}")))
        )
    }),
    // A call's row names its session, as its call block's message does: the
    // call's own session key lets the test read that session's calls instead
    // of every message and block of the session, or every open call there is.
    ("unfinished_tool_call", |session_pk| {
        format!(
            "EXISTS(SELECT 1 FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk WHERE t.session_pk={session_pk} AND {})",
            unfinished_call_on_path(session_pk)
        )
    }),
    ("unrecovered_failures", |session_pk| {
        let runs = command_runs(&format!("t.session_pk={session_pk}"));
        format!(
            "(SELECT count(*) FROM (SELECT outcome, lead(outcome) OVER
            (PARTITION BY command ORDER BY {RUN_ORDER}) AS following FROM ({runs}))
            WHERE following IS NULL AND outcome='error')"
        )
    }),
    ("failure_streak", |session_pk| {
        let runs = command_runs(&format!("t.session_pk={session_pk}"));
        format!(
            "(SELECT coalesce(max(streak),0) FROM (SELECT count(*) AS streak FROM
            (SELECT command,outcome,sum(outcome='ok') OVER (PARTITION BY command
            ORDER BY {RUN_ORDER}) AS run FROM ({runs}))
            WHERE outcome='error' GROUP BY command,run))"
        )
    }),
];

/// A `session_triage` column of the session `s`: the stored value while its
/// summary is current, else computed from the rows.
fn row_fact(s: &str, column: &str) -> String {
    stored_fact(s, &format!("f.{column}"), &compute_fact(s, column))
}

fn compute_fact(s: &str, column: &str) -> String {
    let (_, compute) = ROW_FACTS
        .iter()
        .find(|(name, _)| *name == column)
        .unwrap_or_else(|| panic!("{column} is not a stored row fact"));
    compute(&format!("{s}.pk"))
}

fn stored_fact(s: &str, column: &str, fallback: &str) -> String {
    format!(
        "(CASE WHEN {} THEN (SELECT {column} FROM session_triage f WHERE f.session_pk={s}.pk) ELSE {} END)",
        current(s, "triage"),
        fallback
    )
}

pub fn unanswered_prompt(s: &str) -> String {
    row_fact(s, "unanswered_prompt")
}

pub fn unfinished_tool_call(s: &str) -> String {
    row_fact(s, "unfinished_tool_call")
}

pub fn unrecovered_failures(s: &str) -> String {
    row_fact(s, "unrecovered_failures")
}

pub fn failure_streak(s: &str) -> String {
    row_fact(s, "failure_streak")
}

pub(crate) fn unfinished_call_on_path(session_pk: &str) -> String {
    format!(
        "t.result_message_id IS NULL AND {}",
        own_messages("m", Some(&format!("={session_pk}")))
    )
}

/// The shown messages, optionally of selected sessions: not a duplicate
/// copy, and on the active path or with the path unknown (docs/query.md,
/// the default population of messages). The one place this rule is
/// written. A query that tests `duplicate_of IS NULL` alone means every
/// recorded message once, on and off the active path: a transcript, which
/// shows abandoned branches with their indicator, the branch walks, and the
/// `own` response population (docs/measures.md).
pub fn own_messages(x: &str, join: Option<&str>) -> String {
    let session = join
        .map(|join| format!(" AND {x}.session_pk {join}"))
        .unwrap_or_default();
    format!("{x}.duplicate_of IS NULL AND COALESCE({x}.on_active_path, 1) = 1{session}")
}

/// The outcome reason of the call `t`, whose call block is in the message
/// `m`: its row's, or, for a call no result answers and whose row gives no
/// reason, `passed_without_result` once a later model response of known
/// boundaries exists in its session (a harness answers only after every call
/// of the earlier response has its result), else `no_result`
/// (docs/measures.md, Tool behaviour). Composition owns the row's reason and
/// nothing else writes it, so a call's reason never depends on when a
/// summary ran.
pub(crate) fn call_reason(t: &str, m: &str) -> String {
    let unknown = unknown_call_reason(t, Some(m));
    format!("CASE WHEN {t}.outcome='unknown' THEN {unknown} ELSE {t}.outcome_reason END")
}

/// Without a joined message, look up the parent only for an unanswered
/// call. An unreadable result, for example, already carries its reason.
pub(crate) fn unknown_call_reason(t: &str, message: Option<&str>) -> String {
    let m = message.unwrap_or("parent");
    let missing = format!(
        "CASE WHEN NOT {own_unknown} AND EXISTS(SELECT 1 FROM message later INDEXED BY message_session
                  WHERE later.session_pk = {m}.session_pk
                    AND (later.session_order, later.id) > ({m}.session_order, {m}.id)
                    AND later.role = 'assistant' AND later.written_by = 'model' AND NOT {later_unknown})
                THEN 'passed_without_result' ELSE 'no_result' END",
        own_unknown = response_boundary_unknown(m),
        later_unknown = response_boundary_unknown("later"),
    );
    let evidence = if message.is_some() {
        missing
    } else {
        format!(
            "(SELECT {missing} FROM block b JOIN message {m} ON {m}.pk=b.message_pk
                  WHERE b.pk={t}.call_block_pk)"
        )
    };
    format!(
        "coalesce({t}.outcome_reason,CASE WHEN {t}.result_message_id IS NULL THEN {evidence} END)"
    )
}

/// A script call counts through its commands, or itself when none of them
/// counts. Its commands are the session's script-run calls placed after
/// the script's call and before its result, counted by the same rules as
/// any call (`own_messages`); a script without a result keeps its own
/// count, since what it ran is unknown. The search walks the session's
/// messages between the script's call and its result, then each message's
/// blocks and their calls, so its cost follows that span, not the number of
/// script-run calls in the whole session. Keep the join order fixed and
/// look up each call by its block, not by its session.
pub fn counts_as_action(t: &str) -> String {
    counts_between(
        t,
        &format!(
            "(SELECT wm.session_order FROM block wb JOIN message wm ON wm.pk = wb.message_pk WHERE wb.pk = {t}.call_block_pk)"
        ),
        &format!(
            "(SELECT rm.session_order FROM message rm WHERE rm.session_pk = {t}.session_pk AND rm.id = {t}.result_message_id)"
        ),
    )
}

/// Use the same open interval when a reader already holds the call
/// message and its joined result. A result from another session cannot
/// close this interval, even when its ID is present.
pub(crate) fn counts_joined_action(t: &str, order: &str, result: &str) -> String {
    counts_between(
        t,
        order,
        &format!("CASE WHEN {result}.session_pk={t}.session_pk THEN {result}.session_order END"),
    )
}

fn counts_between(t: &str, lower: &str, upper: &str) -> String {
    format!(
        "NOT (coalesce({t}.action,'') = 'code' AND {t}.result_message_id IS NOT NULL AND EXISTS (\
         SELECT 1 FROM message cwm INDEXED BY message_session CROSS JOIN block cwb ON cwb.message_pk = cwm.pk \
         CROSS JOIN tool_call cw ON cw.call_block_pk = cwb.pk \
         WHERE cwm.session_pk = {t}.session_pk \
         AND cwm.session_order > {lower} \
         AND cwm.session_order < {upper} \
         AND +cw.session_pk = {t}.session_pk AND cw.run_by_script = 1 AND {counted}))",
        counted = own_messages("cwm", None),
    )
}

/// Failed calls in the default shown population, before session visibility.
pub(crate) fn failed_calls(t: &str, m: &str) -> String {
    format!(
        "{t}.outcome='error' AND {} AND {}",
        own_messages(m, None),
        counts_as_action(t)
    )
}

/// The title a session is shown with, everywhere: its current authored
/// `title` annotations (several current families are a conflict, shown as
/// every value joined by ` | `), else the recorded title, else the derived
/// one. Withdrawn titles are not shown.
pub fn display_title(s: &str) -> String {
    format!(
        "COALESCE((SELECT group_concat(tv.value, ' | ') FROM (SELECT DISTINCT json_extract(ta.value, '$') AS value FROM authored.annotation_link tl \
         JOIN authored.annotation ta ON ta.id = tl.annotation AND ta.kind = 'title' \
         JOIN authored.revision_standing ts ON ts.kind='annotation' AND ts.id = ta.id AND ts.state='current' \
         WHERE tl.ref = 'session:' || {s}.id AND tl.role = 'about' ORDER BY 1) tv), \
         {s}.title, {s}.prompt_title)"
    )
}

/// A mark from [`crate::summary::mark_moved_versions`] alone. The first
/// row change also starts at marked=0 and can be past the last ordered row,
/// but leaves a summary_mark. Further marks advance the counter. Publishing
/// changed command normalization moves the restart key to the beginning.
pub(crate) const VERSION_ONLY: &str = "(dd.from_order=X'FF' AND dd.marked=0 AND dd.lineage=0
      AND NOT EXISTS(SELECT 1 FROM summary_mark dm WHERE dm.session_pk=dd.session_pk))";

/// The stamp must match even when no work is pending. Token, tool count and triage
/// facts depend only on rows, so a replay of another rule leaves them
/// usable. Ordered values still wait for publication of the whole fold.
pub fn current(s: &str, name: &str) -> String {
    let name = crate::summary::publication(name);
    let cause = match name {
        "tokens" | "tool_counts" | "triage" => format!(" AND NOT {VERSION_ONLY}"),
        _ => String::new(),
    };
    format!(
        "(NOT EXISTS(SELECT 1 FROM summary_pending dd WHERE dd.session_pk={s}.pk{cause}) AND EXISTS(SELECT 1 FROM summary_state ds WHERE ds.session_pk={s}.pk AND ds.name='{name}' AND pl_summary_current(ds.name,ds.version)))"
    )
}

pub fn span(s: &str, column: &str) -> String {
    // A rowid seek otherwise wins even when the comparison needs only
    // wall time for the entire repository population.
    let index = if column == "wall_ms" {
        " INDEXED BY session_wall"
    } else {
        ""
    };
    format!(
        "(SELECT ss.{column} FROM session_timing ss{index} WHERE ss.session_pk={s}.pk AND {})",
        current(s, "session_span")
    )
}

pub fn current_count(s: &str, column: &str) -> String {
    format!("CASE WHEN {} THEN {s}.{column} END", current(s, "counts"))
}

/// Without branch or duplicate marks, every message is an own message.
/// A marked session may still satisfy this, but proving it could read the
/// whole path. This probe needs only the first entry in the partial index.
pub(crate) fn unmarked(session_pk: &str) -> String {
    format!(
        "NOT EXISTS (SELECT 1 FROM message x INDEXED BY message_marked
           WHERE x.session_pk={session_pk} AND (x.on_active_path IS NOT NULL OR x.duplicate_of IS NOT NULL))"
    )
}

/// The most frequent stated model. Counts and completion values publish
/// together in the ordered fold. Without branch or duplicate marks they
/// cover the same messages as the raw query, except that completion omits
/// empty model names. A strict majority wins even if every other message
/// names the empty string. Leave ties and all other cases to the raw query.
pub(crate) fn model(s: &str) -> String {
    format!(
        "coalesce((SELECT v.value FROM session_field_count v
                   WHERE v.session_pk={s}.pk AND v.field='model' AND v.count > {messages}/2
                     AND {unmarked}),
                  (SELECT x.model FROM message x WHERE x.session_pk={s}.pk AND x.model IS NOT NULL
                   GROUP BY x.model ORDER BY count(*) DESC LIMIT 1))",
        messages = current_count(s, "message_count"),
        unmarked = unmarked(&format!("{s}.pk")),
    )
}

pub fn count(s: &str, column: &str) -> String {
    format!(
        "coalesce({}, {})",
        current_count(s, column),
        compute_count(s, column)
    )
}

/// The row populations the stored session counts aggregate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CountPopulation {
    /// The shown messages ([`own_messages`]).
    Messages,
    /// Compaction events.
    Events,
    /// The shown messages' calls that count as actions ([`counts_as_action`]).
    Calls,
}

impl CountPopulation {
    /// The population's FROM and WHERE for the sessions whose row is
    /// `session` (an SQL comparison suffix such as `=s.pk` or `=?1`).
    pub fn source(self, session: &str) -> String {
        match self {
            Self::Messages => format!("FROM message m WHERE {}", own_messages("m", Some(session))),
            Self::Events => {
                format!("FROM event e WHERE e.session_pk{session} AND e.kind='compaction'")
            }
            Self::Calls => format!(
                // Start with this session's calls. A sparse session can
                // have thousands of unrelated messages and no call.
                "FROM tool_call t CROSS JOIN block b ON b.pk=t.call_block_pk
                 CROSS JOIN message m ON m.pk=b.message_pk
                 WHERE t.session_pk{session} AND {} AND {}",
                own_messages("m", Some(session)),
                counts_as_action("t")
            ),
        }
    }

    /// The aggregates of the count columns over this population, in stored
    /// column order, as one select list.
    pub fn aggregates(self) -> String {
        COUNT_COLUMNS
            .iter()
            .filter(|(_, population, _)| *population == self)
            .map(|(_, _, expr)| *expr)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Every stored session count column, its population and its aggregate, in
/// stored column order. Reads of a pending session and the summary's own
/// recount both compute from these.
pub const COUNT_COLUMNS: &[(&str, CountPopulation, &str)] = &[
    ("message_count", CountPopulation::Messages, "count(*)"),
    (
        "human_prompt_count",
        CountPopulation::Messages,
        "coalesce(sum(m.written_by='human' AND m.prompt_kind='prose'),0)",
    ),
    (
        "human_command_count",
        CountPopulation::Messages,
        "coalesce(sum(m.written_by='human' AND m.prompt_kind='command'),0)",
    ),
    (
        "word_count",
        CountPopulation::Messages,
        "coalesce(sum(CASE WHEN m.written_by IN ('human','model') THEN m.words ELSE 0 END),0)",
    ),
    (
        "human_word_count",
        CountPopulation::Messages,
        "coalesce(sum(CASE WHEN m.written_by='human' THEN m.words ELSE 0 END),0)",
    ),
    (
        "model_word_count",
        CountPopulation::Messages,
        "coalesce(sum(CASE WHEN m.written_by='model' THEN m.words ELSE 0 END),0)",
    ),
    (
        "thinking_count",
        CountPopulation::Messages,
        "coalesce(sum(EXISTS(SELECT 1 FROM block b WHERE b.message_pk=m.pk AND b.kind='thinking')),0)",
    ),
    ("compaction_count", CountPopulation::Events, "count(*)"),
    ("tool_call_count", CountPopulation::Calls, "count(*)"),
    (
        "error_count",
        CountPopulation::Calls,
        "coalesce(sum(t.outcome='error'),0)",
    ),
];

pub use polylogue_model::derived::COUNT_FIELDS;

/// The same aggregate as the stored count column, computed for a behind
/// session. `column` is one of [`COUNT_COLUMNS`].
pub fn compute_count(s: &str, column: &str) -> String {
    let (_, population, expr) = COUNT_COLUMNS
        .iter()
        .find(|(name, _, _)| *name == column)
        .unwrap_or_else(|| panic!("{column} is not a stored count column"));
    format!("(SELECT {expr} {})", population.source(&format!("={s}.pk")))
}

/// `column` (a reference) names the record `root` (an SQL expression giving
/// its reference without a revision, printed by `pl_reference`) or one exact
/// revision of it. A root escapes `@` (docs/references.md#escapes), so its
/// revisions are exactly the references that start with it and `@`.
pub(crate) fn names_record(column: &str, root: &str) -> String {
    format!("({column}={root} OR ({column}>{root}||'@' AND {column}<{root}||'A'))")
}

/// How many of the annotations `a` that satisfy `condition` are about the
/// session `s` or something in it: one of its tool calls or messages, or a
/// block, attachment or span inside one, as the reference parser reads them.
/// The counts of every session are taken once a statement, from the
/// annotations, which are few; the join order is fixed so that no plan reads
/// every session or message.
fn annotations_about(s: &str, condition: &str) -> String {
    let links = "authored.annotation a CROSS JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='about'";
    format!(
        "coalesce((WITH about(session_pk, n) AS MATERIALIZED (
            SELECT session_pk, count(*) FROM (
              SELECT x.pk AS session_pk, a.id FROM {links}
                CROSS JOIN session x ON x.id=pl_reference_session(l.ref) WHERE {condition}
              UNION
              SELECT x.session_pk, a.id FROM {links}
                CROSS JOIN message x ON x.id=pl_reference_message(l.ref) WHERE {condition})
            GROUP BY session_pk)
          SELECT n FROM about WHERE session_pk={s}.pk),0)"
    )
}

// These rules start from the links that name the record, few of any number.
// The archive keeps no statistics, and without the fixed order (CROSS JOIN)
// SQLite walks every current revision instead, for each row it asks about.

/// A current reply names the question's root or one exact revision.
pub fn answered(r: &str, revisions: &str) -> String {
    format!(
        "({r}.kind='question' AND EXISTS(SELECT 1 FROM authored.annotation_link al CROSS JOIN authored.annotation aa ON aa.id=al.annotation CROSS JOIN {revisions} ar ON ar.kind='annotation' AND ar.id=aa.id AND ar.state='current' WHERE al.role='replies_to' AND {}))",
        names_record("al.ref", &format!("pl_reference('annotation',{r}.root)"))
    )
}

/// Open work follows current authored answers, decisions, judgments and blockers.
pub fn open_annotation(r: &str, revisions: &str) -> String {
    let root = format!("pl_reference('annotation',{r}.root)");
    let reply = names_record("rl.ref", &root);
    let blocks = names_record("bl.ref", &root);
    let blocker_answered = names_record("repl.ref", "pl_reference('annotation',ba.root)");
    let closed = format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link rl CROSS JOIN authored.annotation ra ON ra.id=rl.annotation CROSS JOIN {revisions} rr ON rr.kind='annotation' AND rr.id=ra.id AND rr.state='current' WHERE {reply} AND ((rl.role='about' AND ra.kind='decision') OR (rl.role ='replies_to' AND EXISTS(SELECT 1 FROM authored.annotation_link jl CROSS JOIN authored.annotation ja ON ja.id=jl.annotation AND ja.kind='judgment' AND ja.author='operator' AND ja.key='accepted' CROSS JOIN {revisions} jr ON jr.kind='annotation' AND jr.id=ja.id AND jr.state='current' WHERE jl.role='about' AND (jl.ref=pl_reference('annotation',ra.root) OR jl.ref=pl_reference('annotation',ra.root,ra.id))))))"
    );
    let blocked = format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link bl CROSS JOIN authored.annotation ba ON ba.id=bl.annotation CROSS JOIN {revisions} br ON br.kind='annotation' AND br.id=ba.id AND br.state='current' WHERE bl.role='blocks' AND {blocks} AND NOT EXISTS(SELECT 1 FROM authored.annotation_link repl CROSS JOIN {revisions} repls ON repls.kind='annotation' AND repls.id=repl.annotation AND repls.state='current' WHERE repl.role ='replies_to' AND {blocker_answered}))"
    );
    format!(
        "(EXISTS(SELECT 1 FROM {revisions} os WHERE os.kind='annotation' AND os.id={r}.id AND os.state='current') AND (({r}.kind IN ('question','goal','problem') AND NOT {} AND NOT {closed}) OR {blocked}))",
        answered(r, revisions)
    )
}

/// Whether a session was left with something open. Its annotations are found
/// from the session's reference, never by reading every one of a kind.
pub fn ends_open(s: &str) -> String {
    let replied = names_record("reply.ref", "pl_reference('annotation',a.root)");
    format!(
        "({prompt} OR {call} OR json_extract({s}.live_facts,'$.todo') IS NOT NULL OR EXISTS(SELECT 1 FROM authored.annotation_link l CROSS JOIN authored.annotation a ON a.id=l.annotation CROSS JOIN authored.revision_standing ar ON ar.kind='annotation' AND ar.id=a.id AND ar.state='current' WHERE l.role='about' AND l.ref='session:'||{s}.id AND ((a.kind='outcome' AND (json_extract(a.value,'$')='{partial}' OR json_extract(a.value,'$.text')='{partial}')) OR (a.kind='handoff' AND NOT EXISTS(SELECT 1 FROM authored.annotation_link reply CROSS JOIN authored.revision_standing rr ON rr.kind='annotation' AND rr.id=reply.annotation AND rr.state='current' WHERE reply.role ='replies_to' AND {replied})))))",
        prompt = unanswered_prompt(s),
        call = unfinished_tool_call(s),
        partial = polylogue_model::annotation::values::Outcome::Partial.as_str(),
    )
}

/// Applies to command runs both in full queries and in a range of messages.
pub(crate) fn decided_command() -> String {
    let no_match = polylogue_model::command::NO_MATCH_PROGRAMS
        .iter()
        .map(|program| format!("'{program}'"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "t.command_norm IS NOT NULL AND t.outcome IN ('ok','error')
           AND NOT (t.exit_code IS 1 AND (
             substr(t.command_norm,1,instr(t.command_norm || ' ', ' ') - 1)
               IN ({no_match}) OR t.command_norm='git grep'))"
    )
}

/// Decided shell runs in the transcript order used by turns. The caller
/// supplies a session or selection predicate on the message/session aliases.
pub(crate) fn command_runs(condition: &str) -> String {
    format!(
        "SELECT t.session_pk, sess.cwd, sess.id AS session, t.command_norm AS command,
              t.outcome, t.exit_code, coalesce(t.at,m.at) AS at,
              m.session_order, m.id AS message, b.position, t.call_id, coalesce(b.source_position,cast(b.position AS TEXT)) AS ordinal
         FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
         JOIN message m ON m.pk=b.message_pk JOIN session sess ON sess.pk=t.session_pk
         WHERE {} AND ({condition})", decided_command()
    )
}

pub(crate) const RUN_ORDER: &str = "session_order, message, position";

pub fn corrections(s: &str) -> String {
    annotations_about(
        s,
        "a.kind='correction' AND a.author='operator' AND EXISTS(SELECT 1 FROM authored.revision_standing ar WHERE ar.kind='annotation' AND ar.id=a.id AND ar.state='current')",
    )
}
pub fn open_items(s: &str) -> String {
    annotations_about(
        s,
        &format!(
            "a.kind IN ('question','problem') AND {}",
            open_annotation("a", &crate::annotations::sql::revisions(None))
        ),
    )
}
pub(crate) fn own_cost(s: &str) -> String {
    crate::measure::cost_of(&format!("{s}.pk"))
}

pub fn outlier(s: &str) -> String {
    format!("pl_outlier({s}.pk)")
}

pub fn triage_score(s: &str) -> String {
    // The two command facts share a stamp and one row. The tags that
    // suppress a score are sparse, so find their targets once.
    let commands = stored_fact(
        s,
        "f.unrecovered_failures + (f.failure_streak >= 3)",
        &format!(
            "{} + ({} >= 3)",
            compute_fact(s, "unrecovered_failures"),
            compute_fact(s, "failure_streak")
        ),
    );
    format!(
        "CASE WHEN {s}.pk IN (
           SELECT tagged.pk FROM authored.annotation a
           CROSS JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='about'
           CROSS JOIN authored.revision_standing ar ON ar.kind='annotation' AND ar.id=a.id AND ar.state='current'
           CROSS JOIN session tagged ON tagged.id=substr(l.ref,9)
           WHERE a.kind='tag' AND a.key='triaged' AND l.ref='session:'||tagged.id
             AND a.created_at>tagged.last_active_at
         ) THEN 0 ELSE {commands}+{}+({}>=3)+{} END",
        outlier(s),
        corrections(s),
        open_items(s)
    )
}

/// A foreign statement has to support the selected blocks, including
/// original ordinals when either statement is a fragment.
pub(crate) const RESTATED_BLOCKS: &str = "(o.pk=selected.pk OR (o.blocks_hash=selected.blocks_hash AND o.block_shape=selected.block_shape))";

/// Origin-native call IDs can follow a ChatGPT message to another owner.
/// Resolve them through the exact statement that supports the shown blocks.
pub(crate) fn tool_call_membership(session: &str, call: &str, chatgpt: bool) -> String {
    let own = format!(
        "SELECT t.pk FROM tool_call t JOIN session s ON s.pk=t.session_pk
         WHERE s.id={session} AND t.call_id={call}"
    );
    if !chatgpt {
        return own;
    }
    format!(
        "{own}
         UNION ALL
         SELECT t.pk FROM message m JOIN session s ON s.pk=m.session_pk
         JOIN message_parse selected ON selected.pk=m.statement_pk
         JOIN tool_call t ON t.session_pk=m.session_pk AND t.call_id={call}
         JOIN block b ON b.pk=t.call_block_pk AND b.message_pk=m.pk
         WHERE m.id='chatgpt:'||{call} AND m.duplicate_of IS NULL AND s.id<>{session}
           AND (EXISTS(SELECT 1 FROM message_parse o
                WHERE o.message_pk=m.pk AND o.message_id=m.id AND o.session_id={session}
                  AND {RESTATED_BLOCKS})
                OR EXISTS(SELECT 1 FROM shared_prefix_message w JOIN shared_prefix p ON p.pk=w.prefix_pk
                    WHERE w.message_id=m.id AND p.child_id={session} AND p.mode='restated'
                      AND w.agreeing_blocks=selected.blocks_hash))"
    )
}

/// Indexed test for whether a session can have inherited rows. Only a
/// negative answer allows the plain own-session read. The parent walk
/// decides which messages the evidence actually supports.
pub(crate) fn may_inherit(s: &str) -> String {
    format!(
        "(EXISTS(SELECT 1 FROM shared_prefix p WHERE p.child_id={s}.id)
          OR EXISTS(SELECT 1 FROM session_link l WHERE l.child_id={s}.id
                    AND l.kind<>'reference' AND (l.copies_prefix OR l.kind<>'spawn'))
          OR ({s}.origin='chatgpt' AND
            EXISTS(SELECT 1 FROM message_parse o JOIN message m ON m.pk=o.message_pk
                      WHERE o.session_id={s}.id AND o.message_id=m.id
                        AND m.session_pk<>{s}.pk AND m.duplicate_of IS NULL)))"
    )
}

/// SQL needs the same population before filtering, sorting and counting.
/// An incomplete selection gives json_each no rows, hence a NULL sum.
/// Keep the key list outside the message lookup so it runs once per evaluation.
pub fn cost_with_parents(s: &str) -> String {
    format!(
        "CASE WHEN {} THEN
           (SELECT pl_nusd(sum({cost})) FROM json_each(pl_composed_keys({s}.pk,{s}.id)) k
            CROSS JOIN message m ON m.pk=k.value WHERE {})
         ELSE {} END",
        may_inherit(s),
        own_responses(),
        own_cost(s),
        cost = crate::cost::EXACT_COST,
    )
}

pub fn cost_complete(s: &str) -> String {
    format!(
        "(CASE WHEN {}
           THEN NOT EXISTS(SELECT 1 FROM session_tokens t WHERE t.session_pk={s}.pk AND {} IS NULL)
           ELSE NOT EXISTS(SELECT 1 FROM message m WHERE m.session_pk={s}.pk AND m.duplicate_of IS NULL AND {}) END
          AND NOT {})",
        tokens_answer(s),
        crate::cost::TOKENS_COST,
        message_cost_unknown(),
        session_boundaries_unknown(&format!("{s}.pk"))
    )
}

/// Whether the `session_tokens` rows of the session alias `s` give its own
/// cost: they are current, the prices fit them, and no other copy of the
/// session can count one of the responses they sum.
fn tokens_answer(s: &str) -> String {
    format!(
        "pl_prices_fit() AND {} AND NOT {}",
        current(s, "tokens"),
        page_is_shared(&format!("{s}.pk"))
    )
}

/// `value`, an expression over the message `m`, for an own response;
/// NULL for any other message.
pub(crate) fn response_value(value: &str) -> String {
    format!("CASE WHEN {} THEN {value} END", own_responses())
}

/// A missing price or unknown response boundary, before the session-wide
/// boundary flag. Callers exclude duplicate messages from this population.
pub(crate) fn message_cost_unknown() -> String {
    format!(
        "(m.role='assistant' AND m.written_by='model' AND ({} IS NULL OR {}) AND NOT {})",
        crate::cost::COST,
        response_boundary_unknown("m"),
        counted_in_another_copy("m")
    )
}

pub(crate) fn response_cost_unknown() -> String {
    format!(
        "({} OR {})",
        message_cost_unknown(),
        session_boundaries_unknown("m.session_pk")
    )
}

/// Whether the session whose key is `session_pk` comes from a source that
/// states, for the whole session, that it cannot tell where responses end:
/// the response figures of a scope holding it are unknown even where it has
/// no message (docs/measures.md, Token kinds and populations).
pub(crate) fn session_boundaries_unknown(session_pk: &str) -> String {
    format!(
        "({session_pk} IN (SELECT e.session_pk FROM event e WHERE e.kind='response_boundaries_unknown' AND e.session_pk IS NOT NULL))"
    )
}

/// Whether the source of the message `m` cannot say where its response
/// ends. The parser states it on each such message (a source that states
/// the session-wide event states it on every message of the session too),
/// so the message's own row answers it and a summary that reads rows in
/// order needs no later row. The response population, the count of items
/// with unknown boundaries and the reasons of unanswered tool calls
/// (`summary/tool_calls.rs`) read it.
pub(crate) fn response_boundary_unknown(m: &str) -> String {
    format!(
        "(coalesce(json_extract({m}.attrs_json, '$.production.response_boundary_unknown'), 0) <> 0)"
    )
}

/// The responses whose boundaries are known: model-written assistant
/// messages, duplicates included.
pub(crate) fn response_rows() -> String {
    response_row("m")
}

fn response_row(m: &str) -> String {
    format!(
        "{m}.role = 'assistant' AND {m}.written_by = 'model' AND NOT {}",
        response_boundary_unknown(m)
    )
}

/// The `own` population (docs/measures.md, populations): each recorded
/// response once, its shown version, on and off the active path, however
/// many copies of a cloud session hold it. Every cost and token figure sums
/// over it.
pub(crate) fn own_responses() -> String {
    own_response("m")
}

/// Whether the message `m` is in the `own` population.
pub(crate) fn own_response(m: &str) -> String {
    format!("{} AND {}", counted_once(m), response_row(m))
}

/// Whether `m` is the one message its response is counted by: no other
/// message of its session shows it, and no other copy of its session is the
/// one that counts it.
pub(crate) fn counted_once(m: &str) -> String {
    format!(
        "{m}.duplicate_of IS NULL AND NOT {}",
        counted_in_another_copy(m)
    )
}

/// The pages the main sessions state. The transcripts of a session's agents
/// repeat its page and are no copies of it.
fn pages(alias: &str) -> String {
    format!(
        "session_url {alias} CROSS JOIN session {alias}s ON {alias}s.pk={alias}.session_pk
           AND {alias}s.kind='{}'",
        polylogue_model::SessionKind::Main.as_str()
    )
}

/// Whether another session states a page that the session whose key is
/// `session_pk` states too: a cloud session copied out more than once, or a
/// session and one resumed from its transcript. Seek that session's pages
/// first. A repository comparison executes one statement per peer and
/// would otherwise rebuild the entire list of shared pages for every one.
fn page_is_shared(session_pk: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM {} WHERE u.session_pk={session_pk} AND EXISTS (
            SELECT 1 FROM {} WHERE o.url=u.url AND o.session_pk<>u.session_pk))",
        pages("u"),
        pages("o")
    )
}

/// Whether the response `m` states is counted in another copy of its
/// session. A copy can write its records under IDs of its own, so nothing
/// but the provider's name for a response says that two copies hold the same
/// one. A record that says it was copied out of the cloud gives way to one
/// that does not. The response counts in the first of those left by its time,
/// then by session and message ID, whatever order the copies arrived in.
///
/// Copies are the sessions connected by the pages they state. Two sessions
/// without a common page are never compared: what one of them continued from
/// the other is found by its records or its links.
pub(crate) fn counted_in_another_copy(m: &str) -> String {
    format!(
        "({shared} AND EXISTS (
           {copies} SELECT 1 FROM copies c {earlier}))",
        shared = page_is_shared(&format!("{m}.session_pk")),
        copies = copies(&format!("{m}.session_pk")),
        earlier = earlier_copy(m),
    )
}

fn copies(owner: &str) -> String {
    format!(
        "WITH RECURSIVE copies(pk) AS (
           SELECT {owner}
           UNION SELECT o.session_pk FROM copies c
             CROSS JOIN session_url u ON u.session_pk=c.pk CROSS JOIN {pages}
             WHERE o.url=u.url)",
        pages = pages("o"),
    )
}

/// Seek the provider's response within the other copy, using the same
/// ordering for a single message and for a complete session.
fn earlier_copy(m: &str) -> String {
    let place = |x: &str, session: &str| {
        format!(
            "(coalesce(json_extract({x}.attrs_json,'$.attrs.{}'),0), {x}.at IS NULL,
              coalesce({x}.at,0), {session}.id, {x}.id)",
            polylogue_model::cloud::COPIED_OUT
        )
    };
    format!(
        "CROSS JOIN session own ON own.pk={m}.session_pk AND own.pk<>c.pk
         CROSS JOIN message_parse stated ON stated.pk={m}.statement_pk
         CROSS JOIN session copy ON copy.pk=c.pk
         CROSS JOIN session_parse held ON held.session_id=copy.id
         CROSS JOIN message_parse same ON same.input_pk=held.input_pk AND same.chain=held.chain
           AND same.response_key=stated.response_key
         CROSS JOIN message peer ON peer.pk=same.message_pk AND peer.statement_pk=same.pk
           AND peer.session_pk=copy.pk
         WHERE stated.response_key IS NOT NULL AND peer.duplicate_of IS NULL
           AND {response} AND {other} < {this}",
        response = response_row("peer"),
        other = place("peer", "copy"),
        this = place(m, "own"),
    )
}

/// When the token rows cannot answer, walk the pages once for session x.
/// A child may cite its parent's page without being a copy of it.
fn response_keys() -> String {
    format!(
        "{copies}
         SELECT a.pk FROM message a WHERE a.session_pk=x.pk
           AND a.duplicate_of IS NULL AND {response}
         EXCEPT
         SELECT a.pk FROM copies c
           CROSS JOIN message a ON a.session_pk=x.pk AND c.pk<>x.pk
             AND x.kind='{main}'
           {earlier}",
        copies = copies("x.pk"),
        response = response_row("a"),
        main = polylogue_model::SessionKind::Main.as_str(),
        earlier = earlier_copy("a"),
    )
}

pub(crate) fn response_unpriced() -> String {
    format!("({} AND {} IS NULL)", own_responses(), crate::cost::COST)
}

/// The sum of `value`, an expression over the message `m`, over the own responses of the sessions `sessions`.
pub(crate) fn own_responses_sum(sessions: &str, value: &str) -> String {
    format!(
        "(SELECT sum({}) FROM message m WHERE m.session_pk IN ({sessions}))",
        response_value(value)
    )
}

/// What the sessions `sessions` (an SQL set of session keys) sum to: each
/// from its `session_tokens` rows `t` where they answer
/// ([`tokens_answer`]), else from its messages `m`.
fn from_tokens(sessions: &str, rows: &str, messages: &str) -> String {
    format!(
        "(SELECT sum(CASE WHEN {}
                       THEN (SELECT {rows} FROM session_tokens t WHERE t.session_pk = x.pk)
                       ELSE (SELECT {messages} FROM message m WHERE m.pk IN ({})) END)
          FROM session x WHERE x.pk IN ({sessions}))",
        tokens_answer("x"),
        response_keys(),
    )
}

/// How many own responses of the sessions `sessions` have no price: above
/// zero, their cost is a lower bound.
pub(crate) fn unpriced_in(sessions: &str) -> String {
    format!(
        "coalesce({},0)",
        from_tokens(
            sessions,
            &format!(
                "sum(t.responses) FILTER (WHERE t.state <> 2 AND {} IS NULL)",
                crate::cost::TOKENS_COST
            ),
            &format!("count(*) FILTER (WHERE {} IS NULL)", crate::cost::COST),
        )
    )
}

/// The one session cost: the known cost of the own responses of the
/// sessions `sessions`; none when no response is priced. It is summed
/// exactly and rounded once. The field, `agg` and `compare` read it.
pub(crate) fn cost_of(sessions: &str) -> String {
    format!(
        "pl_nusd({})",
        from_tokens(
            sessions,
            &format!("sum({})", crate::cost::TOKENS_COST),
            &format!("sum({})", crate::cost::EXACT_COST),
        )
    )
}

#[cfg(test)]
mod tests;
