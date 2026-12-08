//! The views `polylogue dev sql` offers outside programs. The tables are
//! internal and change with the owning index format; these views keep their
//! names and columns. A change that would alter a view's columns adds the
//! next version beside it (`v2_sessions`), so a program written against one
//! version keeps working. They are temporary views of each read connection,
//! because a view stored in the index cannot read the attached archive files
//! (`authored.db` holds notes).

use rusqlite::Connection;

/// Each view: its name and its query. Times are Unix milliseconds, costs
/// nano-USD; an unknown value is NULL, never 0. `{title}` stands for the
/// session's displayed title ([`crate::session_sql::display_title`]),
/// `{conflict}` whether annotation `a` is in conflict
/// ([`crate::annotations::sql::in_conflict`], the rule queries use).
pub const VIEWS: &[(&str, &str)] = &[
    (
        "v1_sessions",
        "SELECT s.id, s.origin, s.kind, {title} AS title, \
         s.cwd, s.repo, s.branch, s.harness, s.started_at, s.last_active_at \
         FROM main.session s WHERE s.has_transcript = 1",
    ),
    (
        "v1_messages",
        "SELECT m.id, s.id AS session, m.role, m.written_by, m.model, m.at, \
         (SELECT group_concat(pl_text_at(pl_group_body(g.body,g.at,g.length), t.start, t.length), char(10)) FROM \
            (SELECT b.text_id FROM main.block b WHERE b.message_pk = m.pk AND b.kind = 'text' ORDER BY b.position) bt \
            JOIN main.text t ON t.id = bt.text_id JOIN main.content_group g ON g.id = t.group_id) AS text, \
         m.input_tokens, m.output_tokens, m.cache_read_tokens, m.cache_write_tokens, \
         m.cost_nusd, m.duplicate_of, m.on_active_path \
         FROM main.message m JOIN main.session s ON s.pk = m.session_pk",
    ),
    (
        "v1_tool_calls",
        "SELECT s.id AS session, c.call_id, c.at, c.tool, c.action, c.command, c.path, \
         c.outcome, c.exit_code \
         FROM main.tool_call c JOIN main.session s ON s.pk = c.session_pk",
    ),
    (
        "v1_links",
        "SELECT l.parent_id AS parent, l.child_id AS child, l.kind, l.reason \
         FROM main.session_link l",
    ),
    (
        "v1_annotations",
        "SELECT a.id,a.root,a.kind,a.key,a.value,a.author,a.via,a.machine,a.created_at,a.valid_until, \
         (SELECT group_concat(ref,' ') FROM (SELECT ref FROM authored.annotation_link WHERE annotation=a.id AND role='about' ORDER BY ref)) AS about, \
         rs.state='current' AS current,rs.state='withdrawn' AS withdrawn,{conflict} AS conflict \
         FROM authored.annotation a JOIN authored.annotation_current rs ON rs.id=a.id",
    ),
    (
        // `about` is a JSON array of the references in order: v1 joined
        // them with spaces, which a reference may hold.
        "v2_annotations",
        "SELECT a.id,a.root,a.kind,a.key,a.value,a.author,a.via,a.machine,a.created_at,a.valid_until, \
         (SELECT json_group_array(ref) FROM (SELECT ref FROM authored.annotation_link WHERE annotation=a.id AND role='about' ORDER BY ref)) AS about, \
         rs.state='current' AS current,rs.state='withdrawn' AS withdrawn,{conflict} AS conflict \
         FROM authored.annotation a JOIN authored.annotation_current rs ON rs.id=a.id",
    ),
];

/// Creates the views on a read connection with the archive files attached
/// as `inputs`, `authored` and `queries`.
pub fn create(conn: &Connection) -> rusqlite::Result<()> {
    for (name, query) in VIEWS {
        conn.execute_batch(&format!("CREATE TEMP VIEW {name} AS {}", filled(query)))?;
    }
    Ok(())
}

/// A view's query with its placeholders filled.
pub(crate) fn filled(query: &str) -> String {
    query
        .replace("{title}", &crate::session_sql::display_title("s"))
        .replace("{conflict}", &crate::annotations::sql::in_conflict("a"))
}

#[cfg(test)]
mod tests;
