//! Session populations and current derived fields shared by query readers.

/// `names(stated_id)`: every session ID the stored session whose ID is `?1`
/// is shown as. The rule of the view `session_name`, written for one session
/// so that each part seeks by that ID: joined to a session's key, the view
/// is built for every session first.
macro_rules! session_names {
    () => {
        "names(stated_id) AS (
            SELECT s.id FROM session s WHERE s.id = ?1
              AND (SELECT count(DISTINCT a.session_id) FROM session_alias a
                   WHERE a.alias = s.id AND a.session_id <> s.id) <> 1
            UNION
            SELECT a.alias FROM session s JOIN session_alias a ON a.session_id = s.id AND a.alias <> s.id
            WHERE s.id = ?1
              AND (SELECT count(DISTINCT b.session_id) FROM session_alias b
                   WHERE b.alias = a.alias AND b.session_id <> b.alias) = 1)"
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

pub fn path_under(path: &str, directory: &str) -> bool {
    let [exact, first, end] = directory_bounds(directory);
    path == exact || (path >= first.as_str() && path < end.as_str())
}

fn path_range(path: &str, [exact, first, end]: [String; 3]) -> String {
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

/// Candidates include live roots regardless of the age of their last event.
pub fn live_candidates(s: &str, now: &str) -> String {
    use polylogue_model::live;
    format!(
        "({} OR {s}.live_last_at >= {now}-{} OR ({s}.live_last_at IS NULL AND {s}.last_active_at >= {now}-{}))",
        live_root(s),
        live::STALE_FOR_MS + live::LIVE_WINDOW_MS,
        live::LIVE_WINDOW_MS + 1
    )
}

pub fn unanswered_prompt(session_pk: &str) -> String {
    format!(
        "coalesce((SELECT m.written_by='human' AND coalesce(m.prompt_kind,'prose')<>'command' FROM message m WHERE {} ORDER BY m.session_order DESC,m.id DESC LIMIT 1),0)",
        own_messages("m", Some(&format!("={session_pk}")))
    )
}

/// A call's row names its session, as its call block's message does: the
/// call's own session key lets the test read that session's calls instead
/// of every message and block of the session, or every open call there is.
pub fn unfinished_tool_call(session_pk: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk WHERE t.session_pk={session_pk} AND {} AND t.result_message_id IS NULL)",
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
    format!(
        "CASE WHEN {t}.outcome = 'unknown' AND {t}.result_message_id IS NULL AND {t}.outcome_reason IS NULL THEN
           CASE WHEN NOT {own_unknown} AND EXISTS(SELECT 1 FROM message later INDEXED BY message_session
                  WHERE later.session_pk = {m}.session_pk
                    AND (later.session_order, later.id) > ({m}.session_order, {m}.id)
                    AND later.role = 'assistant' AND later.written_by = 'model' AND NOT {later_unknown})
                THEN 'passed_without_result' ELSE 'no_result' END
         ELSE {t}.outcome_reason END",
        own_unknown = response_boundary_unknown(m),
        later_unknown = response_boundary_unknown("later"),
    )
}

/// A script call counts through its recorded commands, or itself when none exist.
pub fn counts_as_action(t: &str) -> String {
    format!(
        "NOT (coalesce({t}.action,'') = 'code' AND EXISTS (SELECT 1 FROM tool_call cw WHERE cw.session_pk = {t}.session_pk AND cw.run_by_script = 1))"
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
         JOIN authored.annotation_current ts ON ts.id = ta.id AND ts.state='current' \
         WHERE tl.ref = 'session:' || {s}.id AND tl.role = 'about' ORDER BY 1) tv), \
         {s}.title, {s}.prompt_title)"
    )
}

/// Whether the session summary `name` of the session `s` is current: the
/// session has no pending mark and the summary was computed under its
/// current rule version (docs/measures.md, Reads of pending sessions). The
/// one place this rule is written; lineage alone differs, since its value
/// waits only for marks with a lineage cause (`lineage::lineage_column_sql`).
pub fn current(s: &str, name: &str) -> String {
    format!(
        "(NOT EXISTS(SELECT 1 FROM summary_pending dd WHERE dd.session_pk={s}.pk) AND EXISTS(SELECT 1 FROM summary_state ds WHERE ds.session_pk={s}.pk AND ds.name='{name}' AND pl_summary_current(ds.name,ds.version)))"
    )
}

pub fn span(s: &str, column: &str) -> String {
    format!(
        "(SELECT ss.{column} FROM session_timing ss WHERE ss.session_pk={s}.pk AND {})",
        current(s, "session_span")
    )
}

pub fn count(s: &str, column: &str) -> String {
    format!(
        "CASE WHEN {} THEN {s}.{column} ELSE {} END",
        current(s, "counts"),
        compute_count(s, column)
    )
}

/// SQL aggregates over the shown message population, in stored column order.
pub const MESSAGE_COUNTS: &[(&str, &str)] = &[
    ("message_count", "count(*)"),
    (
        "human_prompt_count",
        "coalesce(sum(m.written_by='human' AND m.prompt_kind='prose'),0)",
    ),
    (
        "human_command_count",
        "coalesce(sum(m.written_by='human' AND m.prompt_kind='command'),0)",
    ),
    (
        "word_count",
        "coalesce(sum(CASE WHEN m.written_by IN ('human','model') THEN m.words ELSE 0 END),0)",
    ),
    (
        "human_word_count",
        "coalesce(sum(CASE WHEN m.written_by='human' THEN m.words ELSE 0 END),0)",
    ),
    (
        "model_word_count",
        "coalesce(sum(CASE WHEN m.written_by='model' THEN m.words ELSE 0 END),0)",
    ),
    (
        "thinking_count",
        "coalesce(sum(EXISTS(SELECT 1 FROM block b WHERE b.message_pk=m.pk AND b.kind='thinking')),0)",
    ),
];

pub use polylogue_model::derived::COUNT_FIELDS;

/// The same aggregate as the stored column, computed for a behind session.
pub fn compute_count(s: &str, column: &str) -> String {
    if let Some((_, expr)) = MESSAGE_COUNTS.iter().find(|(name, _)| *name == column) {
        return format!(
            "(SELECT {expr} FROM message m WHERE {})",
            own_messages("m", Some(&format!("={s}.pk")))
        );
    }
    if column == "compaction_count" {
        return format!(
            "(SELECT count(*) FROM event e WHERE e.session_pk={s}.pk AND e.kind='compaction')"
        );
    }
    let expr = if column == "error_count" {
        "coalesce(sum(t.outcome='error'),0)"
    } else {
        "count(*)"
    };
    format!(
        "(SELECT {expr} FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk WHERE {} AND {})",
        own_messages("m", Some(&format!("={s}.pk"))),
        counts_as_action("t")
    )
}

/// `column` (a reference) names the record `root` (an SQL expression giving
/// its reference without a revision, printed by `pl_reference`) or one exact
/// revision of it. A root escapes `@` (docs/references.md#escapes), so its
/// revisions are exactly the references that start with it and `@`.
pub(crate) fn names_record(column: &str, root: &str) -> String {
    format!("({column}={root} OR ({column}>{root}||'@' AND {column}<{root}||'A'))")
}

/// Annotation `a` is about session `s` or something in it: one of its tool
/// calls or messages, or a block, attachment or span inside one, as the
/// reference parser reads them.
fn about_session(a: &str, s: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link l WHERE l.annotation={a}.id AND l.role='about' AND (pl_reference_session(l.ref)={s}.id OR pl_reference_message(l.ref) IN (SELECT m.id FROM message m WHERE m.session_pk={s}.pk)))"
    )
}

/// A current reply names the question's root or one exact revision.
pub fn answered(r: &str) -> String {
    format!(
        "({r}.kind='question' AND EXISTS(SELECT 1 FROM authored.annotation_link al JOIN authored.annotation aa ON aa.id=al.annotation JOIN authored.annotation_current ar ON ar.id=aa.id AND ar.state='current' WHERE al.role='replies_to' AND {}))",
        names_record("al.ref", &format!("pl_reference('annotation',{r}.root)"))
    )
}

/// Open work follows current authored answers, decisions, judgments and blockers.
pub fn open_annotation(r: &str) -> String {
    let root = format!("pl_reference('annotation',{r}.root)");
    let reply = names_record("rl.ref", &root);
    let blocks = names_record("bl.ref", &root);
    let blocker_answered = names_record("repl.ref", "pl_reference('annotation',ba.root)");
    let closed = format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link rl JOIN authored.annotation ra ON ra.id=rl.annotation JOIN authored.annotation_current rr ON rr.id=ra.id AND rr.state='current' WHERE {reply} AND ((rl.role='about' AND ra.kind='decision') OR (rl.role ='replies_to' AND EXISTS(SELECT 1 FROM authored.annotation_link jl JOIN authored.annotation ja ON ja.id=jl.annotation AND ja.kind='judgment' AND ja.author='operator' AND ja.key='accepted' JOIN authored.annotation_current jr ON jr.id=ja.id AND jr.state='current' WHERE jl.role='about' AND (jl.ref=pl_reference('annotation',ra.root) OR jl.ref=pl_reference('annotation',ra.root,ra.id))))))"
    );
    let blocked = format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link bl JOIN authored.annotation ba ON ba.id=bl.annotation JOIN authored.annotation_current br ON br.id=ba.id AND br.state='current' WHERE bl.role='blocks' AND {blocks} AND NOT EXISTS(SELECT 1 FROM authored.annotation_link repl JOIN authored.annotation_current repls ON repls.id=repl.annotation AND repls.state='current' WHERE repl.role ='replies_to' AND {blocker_answered}))"
    );
    format!(
        "(EXISTS(SELECT 1 FROM authored.annotation_current os WHERE os.id={r}.id AND os.state='current') AND (({r}.kind IN ('question','goal','problem') AND NOT {} AND NOT {closed}) OR {blocked}))",
        answered(r)
    )
}

pub fn ends_open(s: &str) -> String {
    let last = format!(
        "({} OR {})",
        unanswered_prompt(&format!("{s}.pk")),
        unfinished_tool_call(&format!("{s}.pk"))
    );
    let replied = names_record("reply.ref", "pl_reference('annotation',a.root)");
    format!(
        "(coalesce({last},0) OR json_extract({s}.live_facts,'$.todo') IS NOT NULL OR EXISTS(SELECT 1 FROM authored.annotation a JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='about' JOIN authored.annotation_current ar ON ar.id=a.id AND ar.state='current' WHERE l.ref='session:'||{s}.id AND ((a.kind='outcome' AND (json_extract(a.value,'$')='{partial}' OR json_extract(a.value,'$.text')='{partial}')) OR (a.kind='handoff' AND NOT EXISTS(SELECT 1 FROM authored.annotation_link reply JOIN authored.annotation_current rr ON rr.id=reply.annotation AND rr.state='current' WHERE reply.role ='replies_to' AND {replied})))))",
        partial = polylogue_model::annotation::values::Outcome::Partial.as_str(),
    )
}

pub fn unrecovered_failures(s: &str) -> String {
    format!(
        "(SELECT count(*) FROM (SELECT t.command_norm FROM tool_call t WHERE t.session_pk={s}.pk AND t.command_norm IS NOT NULL AND t.outcome='error' AND NOT EXISTS(SELECT 1 FROM tool_call later WHERE later.session_pk=t.session_pk AND later.command_norm=t.command_norm AND later.outcome='ok' AND (coalesce(later.at,0),later.pk)>(coalesce(t.at,0),t.pk)) GROUP BY t.command_norm))"
    )
}
pub fn failure_streak(s: &str) -> String {
    format!(
        "(SELECT coalesce(max(streak),0) FROM (SELECT count(*) AS streak FROM (SELECT t.command_norm,t.outcome,row_number() OVER(PARTITION BY t.command_norm ORDER BY coalesce(t.at,0),t.pk)-row_number() OVER(PARTITION BY t.command_norm,t.outcome ORDER BY coalesce(t.at,0),t.pk) AS run FROM tool_call t WHERE t.session_pk={s}.pk AND t.command_norm IS NOT NULL) WHERE outcome='error' GROUP BY command_norm,run))"
    )
}
pub fn corrections(s: &str) -> String {
    format!(
        "(SELECT count(DISTINCT a.id) FROM authored.annotation a JOIN authored.annotation_current ar ON ar.id=a.id AND ar.state='current' WHERE a.kind='correction' AND a.author='operator' AND {})",
        about_session("a", s)
    )
}
pub fn open_items(s: &str) -> String {
    format!(
        "(SELECT count(*) FROM authored.annotation a WHERE a.kind IN ('question','problem') AND {} AND {})",
        open_annotation("a"),
        about_session("a", s)
    )
}
fn own_cost(s: &str) -> String {
    crate::measure::cost_of(&format!("{s}.pk"))
}
/// Compare only the same repository's preceding thirty days, never future work.
pub fn outlier(s: &str) -> String {
    let distribution = |value: String| {
        format!(
            "(SELECT avg(value) FROM (SELECT value,row_number() OVER(ORDER BY value) AS n,count(*) OVER() AS total FROM (SELECT {value} AS value FROM session previous WHERE (({s}.repo_root IS NOT NULL AND previous.repo_root={s}.repo_root) OR ({s}.repo_root IS NULL AND {s}.repo IS NOT NULL AND previous.repo={s}.repo)) AND previous.last_active_at>={s}.last_active_at-2592000000 AND previous.last_active_at<{s}.last_active_at) WHERE value IS NOT NULL) WHERE n IN ((total+1)/2,(total+2)/2))"
        )
    };
    let cost = distribution(own_cost("previous"));
    let wall = distribution(span("previous", "wall_ms"));
    format!(
        "(coalesce(({})>=3*{cost} AND {cost}>0,0) OR coalesce(({})>=3*{wall} AND {wall}>0,0))",
        own_cost(s),
        span(s, "wall_ms")
    )
}
pub fn triage_score(s: &str) -> String {
    format!(
        "CASE WHEN EXISTS(SELECT 1 FROM authored.annotation a JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='about' JOIN authored.annotation_current ar ON ar.id=a.id AND ar.state='current' WHERE a.kind='tag' AND a.key='triaged' AND l.ref='session:'||{s}.id AND a.created_at>{s}.last_active_at) THEN 0 ELSE {}+({}>=3)+{}+({}>=3)+{} END",
        unrecovered_failures(s),
        failure_streak(s),
        outlier(s),
        corrections(s),
        open_items(s)
    )
}

/// A listed copy (`p`) can reach the canonical row (`m`) when the
/// recorded parent owns it, states it, or itself has an exact copy from
/// its owner.
macro_rules! listed_copy_evidence {
    () => {
        "(m.session_pk=(SELECT pk FROM session WHERE id=p.parent_id)
          OR (m.stated_session=p.parent_id AND m.stated_id IS NULL)
          OR EXISTS(SELECT 1 FROM message_other_parse o
                    WHERE o.message_pk=m.pk AND o.message_id=p.message_id AND o.session_id=p.parent_id)
          OR EXISTS(SELECT 1 FROM shared_prefix_message prior JOIN session owner ON owner.pk=m.session_pk
                    WHERE prior.child_id=p.parent_id AND prior.parent_id=owner.id
                      AND prior.message_id=p.message_id))"
    };
}
pub(crate) use listed_copy_evidence;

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
         JOIN tool_call t ON t.session_pk=m.session_pk AND t.call_id={call}
         JOIN block b ON b.pk=t.call_block_pk AND b.message_pk=m.pk
         WHERE m.id='chatgpt:'||{call} AND m.duplicate_of IS NULL AND s.id<>{session}
           AND ((m.stated_session={session} AND m.stated_id IS NULL)
             OR EXISTS(SELECT 1 FROM message_other_parse o
                WHERE o.message_pk=m.pk AND o.message_id=m.id AND o.session_id={session}
                  AND o.blocks_hash=m.blocks_hash))"
    )
}

/// The message population of the reader's recorded parent prefixes, including own rows.
/// Limits compare the position of a branch point in the composed ancestry rather
/// than treating an ancestor's entire history as inherited.
pub fn parent_prefix_messages(s: &str) -> String {
    let listed = listed_copy_evidence!();
    let own = own_messages("m", None);
    format!(
        "WITH RECURSIVE ancestors(pk,id,depth,path,child_id,point,copied) AS (
           SELECT {s}.pk,{s}.id,0,'/'||{s}.pk||'/',NULL,NULL,0
           UNION ALL
           SELECT p.pk,p.id,a.depth+1,a.path||p.pk||'/',a.id,l.branch_point,
                  (EXISTS(SELECT 1 FROM shared_prefix pc WHERE pc.child_id=a.id
                          AND pc.parent_id=p.id AND pc.explicit_members=1)
                   OR l.copies_prefix=1 AND l.branch_point IS NULL)
           FROM ancestors a JOIN session_prefix l ON l.child_id=a.id
           JOIN session p ON p.id=l.parent_id AND p.has_transcript=1
           WHERE a.copied=0 AND instr(a.path,'/'||p.pk||'/')=0
             AND (l.branch_point IS NULL OR (SELECT count(*) FROM session_prefix conflicting
                   WHERE conflicting.child_id=a.id AND conflicting.branch_point IS NOT NULL)=1)),
         candidates AS (
           SELECT a.*,m.pk AS message_pk,m.id AS message_id,m.session_order
           FROM ancestors a JOIN message m ON m.session_pk=a.pk WHERE {own}
           UNION ALL
           SELECT a.*,m.pk,m.id,m.session_order
           FROM ancestors a JOIN shared_prefix_message p ON p.child_id=a.child_id AND p.parent_id=a.id
           JOIN message m ON m.id=p.message_id
           WHERE a.copied=1 AND m.session_pk<>a.pk AND m.duplicate_of IS NULL AND {listed}
           UNION ALL
           SELECT a.*,m.pk,m.id,m.session_order FROM ancestors a
           JOIN message m ON m.stated_session=a.id AND m.stated_id IS NULL
           WHERE a.depth=0 AND a.id LIKE 'chatgpt:%' AND m.session_pk<>a.pk AND m.duplicate_of IS NULL
           UNION ALL
           SELECT a.*,m.pk,m.id,m.session_order FROM ancestors a
           JOIN message_other_parse o ON o.session_id=a.id JOIN message m ON m.pk=o.message_pk
           WHERE a.depth=0 AND a.id LIKE 'chatgpt:%' AND o.message_id=m.id
             AND m.session_pk<>a.pk AND m.duplicate_of IS NULL)
         SELECT DISTINCT c.message_pk FROM candidates c
         WHERE c.depth=0 OR NOT EXISTS(
           SELECT 1 FROM ancestors edge WHERE edge.depth>0 AND instr(c.path,edge.path)=1
           AND ((edge.copied=1 AND NOT(
             EXISTS(SELECT 1 FROM shared_prefix_message p WHERE p.child_id=edge.child_id
                    AND p.parent_id=edge.id AND p.message_id=c.message_id)
             OR EXISTS(SELECT 1 FROM message_parse ms
                       JOIN shared_prefix pc ON pc.input_pk=ms.input_pk AND pc.chain=ms.chain
                         AND pc.explicit_members=0
                       WHERE ms.message_id=c.message_id AND pc.child_id=edge.child_id AND pc.parent_id=edge.id
                         AND NOT EXISTS(SELECT 1 FROM shared_prefix explicit WHERE explicit.child_id=pc.child_id
                           AND explicit.parent_id=pc.parent_id AND explicit.input_pk=pc.input_pk
                           AND explicit.chain=pc.chain AND explicit.explicit_members=1))))
           OR (edge.copied=0 AND NOT EXISTS(
             SELECT 1 FROM candidates point WHERE point.message_id=edge.point AND instr(point.path,edge.path)=1
               AND (c.depth>point.depth OR c.depth=point.depth
                    AND (c.session_order,c.message_id)<=(point.session_order,point.message_id))))))"
    )
}
pub fn cost_with_parents(s: &str) -> String {
    format!(
        "(SELECT sum(m.cost_nusd) FROM message m WHERE m.pk IN ({}) AND {})",
        parent_prefix_messages(s),
        crate::measure::response_rows()
    )
}

pub fn cost_complete(s: &str) -> String {
    format!(
        "(NOT EXISTS(SELECT 1 FROM message m WHERE m.session_pk={s}.pk AND m.duplicate_of IS NULL AND {}) AND NOT {})",
        response_cost_unknown(),
        session_boundaries_unknown(&format!("{s}.pk"))
    )
}

pub(crate) fn response_value(column: &str) -> String {
    format!("CASE WHEN {} THEN m.{column} END", own_responses())
}

/// A missing price or unknown response boundary, before the session-wide
/// boundary flag. Callers exclude duplicate messages from this population.
pub(crate) fn message_cost_unknown() -> String {
    format!(
        "(m.role='assistant' AND m.written_by='model' AND (m.cost_nusd IS NULL OR NOT ({})))",
        own_responses()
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
    format!(
        "m.role = 'assistant' AND m.written_by = 'model' AND NOT {}",
        response_boundary_unknown("m")
    )
}

/// The `own` population (docs/measures.md, populations): each recorded
/// response once, its shown version, on and off the active path. Every
/// cost and token figure sums over it.
pub(crate) fn own_responses() -> String {
    format!("m.duplicate_of IS NULL AND {}", response_rows())
}

pub(crate) fn response_unpriced() -> String {
    format!("({} AND m.cost_nusd IS NULL)", own_responses())
}

/// The sum of `column` over the own responses of the sessions `sessions`.
pub(crate) fn own_responses_sum(sessions: &str, column: &str) -> String {
    format!(
        "(SELECT sum({}) FROM message m WHERE m.session_pk IN ({sessions}))",
        response_value(column)
    )
}

/// Whether an own response of the sessions `sessions` has no price: the
/// session cost is then a lower bound.
pub(crate) fn unpriced_in(sessions: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM message m WHERE m.session_pk IN ({sessions}) AND {})",
        response_unpriced()
    )
}

/// The one session cost: the known cost of the own responses of the
/// sessions `sessions` (an SQL set of session keys); none when no response
/// is priced. The field, `agg`, `compare` and `usage` all read it.
pub(crate) fn cost_of(sessions: &str) -> String {
    own_responses_sum(sessions, "cost_nusd")
}

#[cfg(test)]
mod tests;
