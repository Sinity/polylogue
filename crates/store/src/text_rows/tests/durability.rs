//! A crash between the full-text files' commit and the queue's leaves the
//! queue, and applying it again gives the same entries.
use super::*;
use crate::fault::{self, Action};

#[test]
fn a_crash_between_a_file_commit_and_the_queue_is_completed_by_a_flush() {
    let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let path = installed(dir.path());
    let conn = open_index(&path);
    let walrus = text(&conn, "walrus tusk");
    let narwhal = text(&conn, "narwhal tusk");
    let orca = text(&conn, "orca");
    assert_eq!(index_pending(&conn).unwrap(), 3);
    let ranked = |conn: &Connection| -> Vec<(i64, f64)> {
        conn.prepare(&format!(
            "SELECT text_id, rank FROM ({}) ORDER BY rank, text_id",
            crate::search::ranked_texts("'tusk'", "tusk", None, None)
        ))
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
    };
    // One text joins, one leaves its index, and the files commit both
    // before the process dies.
    let beluga = text(&conn, "beluga tusk tusk");
    release(&conn, orca);
    fault::clear();
    fault::arm("search.before_queue", "", Action::Fail, 0, 1);
    assert!(index_pending(&conn).is_err());
    fault::clear();
    drop(conn);
    assert_eq!(
        matching(&open_write(&path, cache::SETUP).unwrap(), None).len(),
        3
    );

    let conn = open_index(&path);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 2);
    assert_eq!(index_pending(&conn).unwrap(), 2);
    assert_eq!(count(&conn, "SELECT count(*) FROM output_pending"), 0);
    assert_eq!(matching(&conn, None), [walrus, narwhal, beluga]);

    // The same texts written once rank the same.
    let other = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let once = index(other.path());
    for body in ["walrus tusk", "narwhal tusk"] {
        text(&once, body);
    }
    let removed = text(&once, "orca");
    text(&once, "beluga tusk tusk");
    release(&once, removed);
    index_pending(&once).unwrap();
    assert_eq!(ranked(&conn), ranked(&once));
    assert_eq!(ranked(&conn).len(), 3);
}
