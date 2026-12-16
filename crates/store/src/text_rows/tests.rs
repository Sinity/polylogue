use super::*;
use crate::archive::{cache, open_write};

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |row| row.get(0)).unwrap()
}

/// A group body holding only `text`.
fn alone(text: &str) -> Vec<u8> {
    zstd::bulk::compress(text.as_bytes(), 1).unwrap()
}

/// The group holding only `text`, stored once.
fn alone_group(conn: &Connection, text: &str) -> i64 {
    let body = alone(text);
    let hash = *blake3::hash(&body).as_bytes();
    crate::content::store(conn, &crate::content::Group { hash, body }).unwrap()
}

/// Inserts a text row, under the hashes given, holding `text` in a group of
/// its own.
pub(crate) fn insert_alone(conn: &Connection, id: Option<i64>, hash: &[u8], text: &str) -> i64 {
    let group = alone_group(conn, text);
    conn.execute(
        "INSERT INTO text(id,hash,group_id,start,length)
         VALUES (?1,?2,?3,0,?4)",
        params![id, hash, group, text.len() as i64],
    )
    .unwrap();
    conn.last_insert_rowid()
}

/// Points text `id` at a new group holding only `text`, leaving its hashes.
pub(crate) fn replace_text(conn: &Connection, id: i64, text: &str) {
    let group = alone_group(conn, text);
    let changed = conn
        .execute(
            "UPDATE text SET group_id=?2, start=0, length=?3 WHERE id=?1",
            params![id, group, text.len() as i64],
        )
        .unwrap();
    assert_eq!(changed, 1);
}

/// Replaces the body of the group holding text `id`.
fn replace_group_body(conn: &Connection, id: i64, body: &[u8]) {
    let changed = conn
        .execute(
            "UPDATE content_group SET at=NULL, body=?2, length=length(?2)
             WHERE id=(SELECT group_id FROM text WHERE id=?1)",
            params![id, body],
        )
        .unwrap();
    assert_eq!(changed, 1);
}

fn index_of(table: &str) -> crate::search::SnippetIndex {
    match table {
        "text_fts" => crate::search::SnippetIndex::Prose,
        _ => crate::search::SnippetIndex::Output,
    }
}

/// The entries of `table` over every full-text file.
fn entries(conn: &Connection, table: &str) -> i64 {
    matching(conn, table, None).len() as i64
}

/// The keys of the entries in `table` matching `expression` (all entries
/// when `None`), over every full-text file, in key order.
fn matching(conn: &Connection, table: &str, expression: Option<&str>) -> Vec<i64> {
    let sql = match expression {
        Some(expression) => crate::search::matching_texts(
            index_of(table),
            &format!("'{}'", expression.replace('\'', "''")),
        ),
        None => (0..crate::search::files::FILES)
            .map(|n| format!("SELECT rowid AS text_id FROM search_{n}.{table} WHERE rowid > 0"))
            .collect::<Vec<_>>()
            .join(" UNION ALL "),
    };
    conn.prepare(&format!("SELECT text_id FROM ({sql}) ORDER BY text_id"))
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

/// The index path of a new archive, whose open installs its index and the
/// full-text files catch-up writes.
fn installed(dir: &std::path::Path) -> std::path::PathBuf {
    let (archive, _lock) = crate::Archive::open_or_create(&dir.join("archive")).unwrap();
    archive.index_db()
}

/// A connection to the index at `path`. The block rows these tests place
/// stand alone: no session or message holds them.
fn open_index(path: &std::path::Path) -> Connection {
    let conn = open_write(path, cache::SETUP).unwrap();
    conn.pragma_update(None, "foreign_keys", false).unwrap();
    conn
}

/// A connection to an installed index, whose files catch-up writes.
fn index(dir: &std::path::Path) -> Connection {
    open_index(&installed(dir))
}

/// The block kind that puts a text in the index of `role`.
fn kind_of(role: i64) -> &'static str {
    match role {
        1 => "text",
        _ => "tool_result",
    }
}

/// Stores `body` and, unless `role` is 0, places a block naming it in that
/// role (1 prose, 2 tool output), as composition does.
fn text(conn: &Connection, body: &str, role: i64) -> i64 {
    let id = intern(conn, body).unwrap();
    if role != 0 {
        let pk: i64 = conn
            .query_row("SELECT coalesce(max(pk), 0) + 1 FROM block", [], |r| {
                r.get(0)
            })
            .unwrap();
        block(conn, pk, kind_of(role), id);
    }
    id
}

/// Removes every block naming text `id`, then the text, as a released parse
/// does.
fn release(conn: &Connection, id: i64) {
    conn.execute("DELETE FROM block WHERE text_id = ?1", [id])
        .unwrap();
    conn.execute("DELETE FROM document_block WHERE text_id = ?1", [id])
        .unwrap();
    remove(conn, id).unwrap();
}

#[test]
fn repeated_text_is_stored_once_and_indexed_in_both_searches() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    let tx = conn.transaction().unwrap();
    let id = text(&tx, "walrus", 1);
    assert_eq!(text(&tx, "walrus", 1), id);
    assert_eq!(text(&tx, "walrus", 2), id);
    tx.commit().unwrap();
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 1);
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 2);
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(matching(&conn, "text_fts", Some("walrus")).len() as i64, 1);
    assert_eq!(
        matching(&conn, "output_fts", Some("walrus")).len() as i64,
        1
    );
    assert_eq!(text(&conn, "walrus", 1), id);
    assert_eq!(index_pending(&conn).unwrap(), 0);
}

#[test]
fn removal_and_rollback_do_not_leave_search_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    {
        let tx = conn.transaction().unwrap();
        text(&tx, "rolled back", 1);
    }
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    assert_eq!(index_pending(&conn).unwrap(), 0);
    let tx = conn.transaction().unwrap();
    let id = text(&tx, "removed", 1);
    release(&tx, id);
    tx.commit().unwrap();
    // Its queue row settles to no entry.
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(entries(&conn, "text_fts"), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
}

#[test]
fn a_failed_decode_keeps_the_pending_entry() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "walrus", 1);
    replace_group_body(&conn, id, b"damaged");
    assert!(index_pending(&conn).is_err());
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 1);
    assert_eq!(entries(&conn, "text_fts"), 0);
}

#[test]
fn pending_byte_limit_commits_complete_entries_and_retry_keeps_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let first = text(&conn, "walrus", 1);
    let second = text(&conn, "narwhal", 2);
    text(&conn, "dolphin", 1);
    replace_group_body(&conn, second, b"\0");
    assert_eq!(pending_batch(&conn, 1).unwrap(), 1);
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 2);
    assert!(index_pending(&conn).is_err());
    assert_eq!(entries(&conn, "text_fts"), 1);
    assert_eq!(entries(&conn, "output_fts"), 0);
    assert_eq!(matching(&conn, "text_fts", None)[0], first);
    replace_group_body(&conn, second, &alone("narwhal"));
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(index_pending(&conn).unwrap(), 0);
    assert_eq!(entries(&conn, "text_fts"), 2);
    assert_eq!(
        matching(&conn, "output_fts", Some("narwhal")).len() as i64,
        1
    );
}

#[test]
fn a_later_decode_failure_rolls_back_earlier_search_entries_in_its_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    text(&conn, "walrus", 1);
    let second = text(&conn, "narwhal", 1);
    replace_group_body(&conn, second, b"\0");
    assert!(index_pending(&conn).is_err());
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 2);
    assert_eq!(entries(&conn, "text_fts"), 0);
}

#[test]
fn pending_searches_keep_ascii_unicode_and_search_kinds() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    let tx = conn.transaction().unwrap();
    for n in 0..SEARCH_ROWS + 3 {
        text(&tx, &format!("walrus{n}"), 1);
    }
    let shared = "Łódź Straße Øresund";
    let id = text(&tx, shared, 1);
    assert_eq!(text(&tx, shared, 2), id);
    text(&tx, "notindexed", 0);
    tx.commit().unwrap();
    assert_eq!(index_pending(&conn).unwrap(), (SEARCH_ROWS + 5) as u64);
    assert_eq!(entries(&conn, "text_fts"), SEARCH_ROWS + 4);
    assert_eq!(entries(&conn, "output_fts"), 1);
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
    for table in ["text_fts", "output_fts"] {
        assert_eq!(matching(&conn, table, Some("lodz strasse oresund")), [id]);
        assert!(matching(&conn, table, Some("notindexed")).is_empty());
    }
    assert_eq!(
        matching(
            &conn,
            "text_fts",
            Some(format!("walrus{}", SEARCH_ROWS + 2).as_str())
        )
        .len(),
        1
    );
}

#[test]
fn a_text_is_one_row_and_a_removed_texts_key_is_never_given_again() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    let first = intern(&conn, "shared synthetic text").unwrap();
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
    assert_eq!(intern(&conn, "shared synthetic text").unwrap(), first);
    let prepared = PreparedTexts::pack(["shared synthetic text"]).unwrap();
    let hash = *blake3::hash(b"shared synthetic text").as_bytes();
    assert_eq!(resolve(&conn, &hash, None).unwrap(), first);
    assert_eq!(resolve(&conn, &hash, prepared.get(&hash)).unwrap(), first);
    let unknown = *blake3::hash(b"never stored").as_bytes();
    assert!(resolve(&conn, &unknown, None).is_err());
    // The newest key leaves; the next text gets a new one.
    remove(&conn, first).unwrap();
    let second = intern(&conn, "another synthetic text").unwrap();
    assert!(second > first, "{second} reused {first}");
}

/// A block, document block or tool call holding `text`, written as
/// composition writes it.
fn block(conn: &Connection, pk: i64, kind: &str, text: i64) {
    conn.execute(
        "INSERT INTO block(pk,message_pk,session_pk,position,kind,text_id,content_group,content_start,content_length)
         VALUES (?1,1,1,?1,?2,?3,0,0,0)",
        params![pk, kind, text],
    )
    .unwrap();
}

/// The queue rows of text `id` as `role:wanted`, in role order.
fn queued(conn: &Connection, id: i64) -> String {
    conn.query_row(
        "SELECT coalesce(group_concat(role || ':' || wanted, ','), '')
         FROM (SELECT role, wanted FROM search_pending WHERE text_id = ?1 ORDER BY role)",
        [id],
        |r| r.get(0),
    )
    .unwrap()
}

/// Which full-text indexes hold an entry for text `id`: (prose, output).
fn held(conn: &Connection, id: i64) -> (bool, bool) {
    (
        matching(conn, "text_fts", None).contains(&id),
        matching(conn, "output_fts", None).contains(&id),
    )
}

fn document_block(conn: &Connection, position: i64, text: i64) {
    conn.execute(
        "INSERT INTO document_block(document_pk,position,kind,body,text_id) VALUES (1,?1,'text',x'00',?2)",
        [position, text],
    )
    .unwrap();
}

#[test]
fn search_membership_follows_the_blocks_that_hold_a_text() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = intern(&conn, "synthetic walrus output").unwrap();
    // A tool result joins the output index and is queued once.
    block(&conn, 1, "tool_result", id);
    block(&conn, 2, "tool_call", id);
    assert_eq!(queued(&conn, id), "2:1");
    // A prose block joins the prose index too.
    block(&conn, 3, "text", id);
    assert_eq!(queued(&conn, id), "1:1,2:1");
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(
        (queued(&conn, id), held(&conn, id)),
        ("".into(), (true, true))
    );
    // The output index keeps it while one tool block holds it.
    conn.execute("DELETE FROM block WHERE pk=1", []).unwrap();
    assert_eq!(queued(&conn, id), "");
    // Its last tool block leaving queues the entry's removal.
    conn.execute("DELETE FROM block WHERE pk=2", []).unwrap();
    assert_eq!(queued(&conn, id), "2:0");
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(
        (queued(&conn, id), held(&conn, id)),
        ("".into(), (true, false))
    );
    // A document block holds it for the prose index after its last prose block.
    document_block(&conn, 0, id);
    conn.execute("DELETE FROM block WHERE pk=3", []).unwrap();
    assert_eq!(queued(&conn, id), "");
    conn.execute("DELETE FROM document_block", []).unwrap();
    assert_eq!(queued(&conn, id), "1:0");
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(
        (queued(&conn, id), held(&conn, id)),
        ("".into(), (false, false))
    );
    // A text that arrives and leaves before its entry is written keeps one
    // queue row, which settles to no entry.
    block(&conn, 4, "tool_result", id);
    assert_eq!(queued(&conn, id), "2:1");
    conn.execute("DELETE FROM block WHERE pk=4", []).unwrap();
    assert_eq!(queued(&conn, id), "2:0");
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(
        (queued(&conn, id), held(&conn, id)),
        ("".into(), (false, false))
    );
}

#[test]
fn an_old_text_moving_from_prose_to_output_only_leaves_the_prose_index() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "synthetic beluga answer", 1);
    index_pending(&conn).unwrap();
    assert_eq!(held(&conn, id), (true, false));
    // A recomposition replaces the prose block by a tool result naming
    // the same stored text.
    conn.execute("DELETE FROM block WHERE text_id = ?1", [id])
        .unwrap();
    block(&conn, 10, "tool_result", id);
    assert_eq!(queued(&conn, id), "1:0,2:1");
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(held(&conn, id), (false, true));
    assert!(matching(&conn, "text_fts", Some("beluga")).is_empty());
    assert_eq!(matching(&conn, "output_fts", Some("beluga")), [id]);
}

#[test]
fn a_text_in_both_roles_keeps_each_entry_while_its_role_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "synthetic orca both", 1);
    text(&conn, "synthetic orca both", 2);
    document_block(&conn, 0, id);
    index_pending(&conn).unwrap();
    assert_eq!(held(&conn, id), (true, true));
    // The prose block leaves but the document still names it as prose.
    conn.execute("DELETE FROM block WHERE text_id = ?1 AND role = 1", [id])
        .unwrap();
    assert_eq!(queued(&conn, id), "");
    assert_eq!(held(&conn, id), (true, true));
    // The output role leaving takes only the output entry.
    conn.execute("DELETE FROM block WHERE text_id = ?1", [id])
        .unwrap();
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(held(&conn, id), (true, false));
}

#[test]
fn a_released_text_leaves_both_indexes_after_its_row_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "synthetic narwhal released", 1);
    text(&conn, "synthetic narwhal released", 2);
    index_pending(&conn).unwrap();
    assert_eq!(held(&conn, id), (true, true));
    release(&conn, id);
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    // Both removals outlive the text row and settle to no entry.
    assert_eq!(queued(&conn, id), "1:0,2:0");
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(held(&conn, id), (false, false));
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
}

#[test]
fn a_wanted_entry_without_its_text_is_settled_as_a_removal() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let kept = text(&conn, "synthetic heron kept", 1);
    conn.execute(
        "INSERT INTO search_pending(text_id,role,wanted) VALUES (?1,1,1)",
        [i64::MAX],
    )
    .unwrap();
    // The stray row neither stops the queue nor leaves an entry behind.
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(held(&conn, kept), (true, false));
    assert_eq!(held(&conn, i64::MAX), (false, false));
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
}

#[test]
fn the_trigram_index_follows_tool_calls() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    conn.pragma_update(None, "foreign_keys", false).unwrap();
    let matches = |value: &str| -> i64 {
        conn.query_row(
            "SELECT count(*) FROM tool_call_trigram WHERE tool_call_trigram MATCH ?1",
            [crate::search::holds_every_sequence(value)],
            |row| row.get(0),
        )
        .unwrap()
    };
    conn.execute(
        "INSERT INTO tool_call(pk,session_pk,call_block_pk,tool,command,path,outcome)
         VALUES (1,1,1,'shell','cargo walrus','/home/op/narwhal.rs','ok')",
        [],
    )
    .unwrap();
    assert_eq!((matches("walrus"), matches("narwhal")), (1, 1));
    conn.execute("UPDATE tool_call SET command='git beluga' WHERE pk=1", [])
        .unwrap();
    assert_eq!((matches("walrus"), matches("beluga")), (0, 1));
    conn.execute("UPDATE tool_call SET path='/İST' WHERE pk=1", [])
        .unwrap();
    assert_eq!(matches("i\u{307}st"), 1);
    conn.execute(
        "INSERT INTO tool_call_trigram(tool_call_trigram) VALUES ('rebuild')",
        [],
    )
    .unwrap();
    assert_eq!(matches("i\u{307}st"), 1);
    conn.execute("DELETE FROM tool_call WHERE pk=1", [])
        .unwrap();
    assert_eq!((matches("beluga"), matches("i\u{307}st")), (0, 0));
    conn.execute(
        "INSERT INTO tool_call_trigram(tool_call_trigram, rank) VALUES ('integrity-check', 1)",
        [],
    )
    .unwrap();
}

mod durability;

#[test]
fn search_work_follows_the_queue_instead_of_text_history() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    const HISTORY: u64 = 8192;
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    let tx = conn.transaction().unwrap();
    for number in 0..HISTORY {
        text(&tx, &format!("historical text {number}"), 0);
    }
    tx.commit().unwrap();
    // A completed bulk build has history and an empty queue when analyzed.
    conn.execute_batch("ANALYZE").unwrap();
    let id = text(&conn, "walrus", 1);
    assert_eq!(text(&conn, "walrus", 2), id);
    // A text removed before indexing must not strand the queue or enter FTS.
    conn.execute(
        "INSERT INTO search_pending(text_id,role,wanted) VALUES (?1,1,0)",
        [i64::MAX],
    )
    .unwrap();
    let work = Arc::new(AtomicU64::new(0));
    let seen = Arc::clone(&work);
    conn.progress_handler(
        100,
        Some(move || {
            seen.fetch_add(100, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    assert_eq!(index_pending(&conn).unwrap(), 3);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    // Even one VM instruction per unrelated historical text exceeds the
    // complete budget for two queued entries and the orphan's removal.
    assert!(
        work.load(Ordering::Relaxed) < HISTORY,
        "search drain visited history: {} VM instructions",
        work.load(Ordering::Relaxed)
    );
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 0);
    for table in ["text_fts", "output_fts"] {
        assert_eq!(matching(&conn, table, Some("walrus")), [id]);
    }
    assert_eq!(index_pending(&conn).unwrap(), 0);
}

#[test]
fn computed_entries_apply_only_to_the_queue_and_text_they_were_read_from() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let walrus = text(&conn, "walrus", 1);
    let narwhal = text(&conn, "narwhal", 2);
    // The writer indexed the queue itself after the search thread read it.
    let stale =
        pending_entries(&conn, SEARCH_BYTES, FIRST_SEARCH_KEY, LAST_SEARCH_KEY, None).unwrap();
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(apply_entries(&conn, &stale).unwrap(), 0);
    assert_eq!(entries(&conn, "text_fts"), 1);
    assert_eq!(entries(&conn, "output_fts"), 1);

    // A text removed and its key given to other content after the read.
    let orca = text(&conn, "orca", 1);
    let stale =
        pending_entries(&conn, SEARCH_BYTES, FIRST_SEARCH_KEY, LAST_SEARCH_KEY, None).unwrap();
    release(&conn, orca);
    insert_alone(&conn, Some(orca), b"beluga-hash", "beluga");
    block(&conn, 100, "text", orca);
    assert_eq!(apply_entries(&conn, &stale).unwrap(), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM search_pending"), 1);
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(matching(&conn, "text_fts", Some("beluga"))[0], orca);
    assert_eq!(matching(&conn, "text_fts", Some("orca")).len() as i64, 0);
    assert_eq!(matching(&conn, "text_fts", Some("walrus"))[0], walrus);
    assert_eq!(matching(&conn, "output_fts", Some("narwhal"))[0], narwhal);
}
