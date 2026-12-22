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

/// The entries over every full-text file.
fn entries(conn: &Connection) -> i64 {
    matching(conn, None).len() as i64
}

/// The keys of the entries matching `expression` (all entries
/// when `None`), over every full-text file, in key order.
fn matching(conn: &Connection, expression: Option<&str>) -> Vec<i64> {
    let sql = match expression {
        Some(expression) => {
            crate::search::matching_texts(&format!("'{}'", expression.replace('\'', "''")))
        }
        None => (0..crate::search::files::FILES)
            .map(|n| format!("SELECT rowid AS text_id FROM search_{n}.output_fts WHERE rowid > 0"))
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

/// Stores `body` and places a tool result block naming it, as composition
/// does.
fn text(conn: &Connection, body: &str) -> i64 {
    let id = intern(conn, body).unwrap();
    let pk: i64 = conn
        .query_row("SELECT coalesce(max(pk), 0) + 1 FROM block", [], |r| {
            r.get(0)
        })
        .unwrap();
    block(conn, pk, "tool_result", id);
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
fn repeated_text_is_stored_and_indexed_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    let tx = conn.transaction().unwrap();
    let id = text(&tx, "walrus");
    assert_eq!(text(&tx, "walrus"), id);
    tx.commit().unwrap();
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 1);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 1);
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(matching(&conn, Some("walrus")), [id]);
    assert_eq!(text(&conn, "walrus"), id);
    assert_eq!(index_pending(&conn).unwrap(), 0);
}

#[test]
fn removal_and_rollback_do_not_leave_search_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    {
        let tx = conn.transaction().unwrap();
        text(&tx, "rolled back");
    }
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    assert_eq!(index_pending(&conn).unwrap(), 0);
    let tx = conn.transaction().unwrap();
    let id = text(&tx, "removed");
    release(&tx, id);
    tx.commit().unwrap();
    // Its queue row settles to no entry.
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(entries(&conn), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
}

#[test]
fn a_failed_decode_keeps_the_pending_entry() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "walrus");
    replace_group_body(&conn, id, b"damaged");
    assert!(index_pending(&conn).is_err());
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 1);
    assert_eq!(entries(&conn), 0);
}

#[test]
fn pending_byte_limit_commits_complete_entries_and_retry_keeps_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let first = text(&conn, "walrus");
    let second = text(&conn, "narwhal");
    text(&conn, "dolphin");
    replace_group_body(&conn, second, b"\0");
    assert_eq!(pending_batch(&conn, 1).unwrap(), 1);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 2);
    assert!(index_pending(&conn).is_err());
    assert_eq!(entries(&conn), 1);
    assert_eq!(matching(&conn, None)[0], first);
    replace_group_body(&conn, second, &alone("narwhal"));
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(index_pending(&conn).unwrap(), 0);
    assert_eq!(entries(&conn), 3);
    assert_eq!(matching(&conn, Some("narwhal")).len() as i64, 1);
}

#[test]
fn a_later_decode_failure_rolls_back_earlier_search_entries_in_its_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    text(&conn, "walrus");
    let second = text(&conn, "narwhal");
    replace_group_body(&conn, second, b"\0");
    assert!(index_pending(&conn).is_err());
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 2);
    assert_eq!(entries(&conn), 0);
}

#[test]
fn pending_searches_keep_ascii_and_unicode() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = index(dir.path());
    let tx = conn.transaction().unwrap();
    for n in 0..SEARCH_ROWS + 3 {
        text(&tx, &format!("walrus{n}"));
    }
    let shared = "Łódź Straße Øresund";
    let id = text(&tx, shared);
    intern(&tx, "notindexed").unwrap();
    tx.commit().unwrap();
    assert_eq!(index_pending(&conn).unwrap(), (SEARCH_ROWS + 4) as u64);
    assert_eq!(entries(&conn), SEARCH_ROWS + 4);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
    assert_eq!(matching(&conn, Some("lodz strasse oresund")), [id]);
    assert!(matching(&conn, Some("notindexed")).is_empty());
    assert_eq!(
        matching(&conn, Some(format!("walrus{}", SEARCH_ROWS + 2).as_str())).len(),
        1
    );
}

#[test]
fn a_text_is_one_row_and_a_removed_texts_key_is_never_given_again() {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    let first = intern(&conn, "shared synthetic text").unwrap();
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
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

/// What the queue wants of text `id`'s entry, when it waits there.
fn queued(conn: &Connection, id: i64) -> Option<bool> {
    conn.value("SELECT wanted FROM output_pending WHERE text_id = ?1", [id])
        .unwrap()
}

/// Whether the index holds an entry for text `id`.
fn held(conn: &Connection, id: i64) -> bool {
    matching(conn, None).contains(&id)
}

#[test]
fn search_membership_follows_the_blocks_that_hold_a_text() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = intern(&conn, "synthetic walrus output").unwrap();
    // A tool result joins the index and is queued once; prose has its own
    // queue.
    block(&conn, 1, "tool_result", id);
    block(&conn, 2, "tool_call", id);
    block(&conn, 3, "text", id);
    assert_eq!(queued(&conn, id), Some(true));
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!((queued(&conn, id), held(&conn, id)), (None, true));
    // The index keeps it while one tool block holds it.
    conn.execute("DELETE FROM block WHERE pk=1", []).unwrap();
    assert_eq!(queued(&conn, id), None);
    // Its last tool block leaving queues the entry's removal, though prose
    // still names the text.
    conn.execute("DELETE FROM block WHERE pk=2", []).unwrap();
    assert_eq!(queued(&conn, id), Some(false));
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!((queued(&conn, id), held(&conn, id)), (None, false));
    // A text that arrives and leaves before its entry is written keeps one
    // queue row, which settles to no entry.
    block(&conn, 4, "tool_result", id);
    assert_eq!(queued(&conn, id), Some(true));
    conn.execute("DELETE FROM block WHERE pk=4", []).unwrap();
    assert_eq!(queued(&conn, id), Some(false));
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!((queued(&conn, id), held(&conn, id)), (None, false));
}

#[test]
fn a_released_text_leaves_the_index_after_its_row_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let id = text(&conn, "synthetic narwhal released");
    index_pending(&conn).unwrap();
    assert!(held(&conn, id));
    release(&conn, id);
    assert_eq!(count(&conn, "SELECT count(*) FROM text"), 0);
    // The removal outlives the text row and settles to no entry.
    assert_eq!(queued(&conn, id), Some(false));
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert!(!held(&conn, id));
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
}

#[test]
fn a_wanted_entry_without_its_text_is_settled_as_a_removal() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let kept = text(&conn, "synthetic heron kept");
    conn.execute(
        "INSERT INTO output_pending(text_id,wanted) VALUES (?1,1)",
        [i64::MAX],
    )
    .unwrap();
    // The stray row neither stops the queue nor leaves an entry behind.
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert!(held(&conn, kept));
    assert!(!held(&conn, i64::MAX));
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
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
        intern(&tx, &format!("historical text {number}")).unwrap();
    }
    tx.commit().unwrap();
    // A completed bulk build has history and an empty queue when analyzed.
    conn.execute_batch("ANALYZE").unwrap();
    let id = text(&conn, "walrus");
    // A text removed before indexing must not strand the queue or enter FTS.
    conn.execute(
        "INSERT INTO output_pending(text_id,wanted) VALUES (?1,0)",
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
    assert_eq!(index_pending(&conn).unwrap(), 2);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    // Even one VM instruction per unrelated historical text exceeds the
    // complete budget for a queued entry and the orphan's removal.
    assert!(
        work.load(Ordering::Relaxed) < HISTORY,
        "search drain visited history: {} VM instructions",
        work.load(Ordering::Relaxed)
    );
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
    assert_eq!(matching(&conn, Some("walrus")), [id]);
    assert_eq!(index_pending(&conn).unwrap(), 0);
}

#[test]
fn computed_entries_apply_only_to_the_queue_and_text_they_were_read_from() {
    let dir = tempfile::tempdir().unwrap();
    let conn = index(dir.path());
    let walrus = text(&conn, "walrus");
    let narwhal = text(&conn, "narwhal");
    // The writer indexed the queue itself after the search thread read it.
    let stale =
        pending_entries(&conn, SEARCH_BYTES, FIRST_SEARCH_KEY, LAST_SEARCH_KEY, None).unwrap();
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(apply_entries(&conn, &stale).unwrap(), 0);
    assert_eq!(entries(&conn), 2);

    // A text removed and its key given to other content after the read.
    let orca = text(&conn, "orca");
    let stale =
        pending_entries(&conn, SEARCH_BYTES, FIRST_SEARCH_KEY, LAST_SEARCH_KEY, None).unwrap();
    release(&conn, orca);
    insert_alone(&conn, Some(orca), b"beluga-hash", "beluga");
    block(&conn, 100, "tool_result", orca);
    assert_eq!(apply_entries(&conn, &stale).unwrap(), 0);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 1);
    assert_eq!(index_pending(&conn).unwrap(), 1);
    assert_eq!(matching(&conn, Some("beluga"))[0], orca);
    assert_eq!(matching(&conn, Some("orca")).len() as i64, 0);
    assert_eq!(matching(&conn, Some("walrus"))[0], walrus);
    assert_eq!(matching(&conn, Some("narwhal"))[0], narwhal);
}
