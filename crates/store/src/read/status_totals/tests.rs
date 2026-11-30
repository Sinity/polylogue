use super::*;
use crate::fixture::writer::{WriterArchive, bash, prose, sid};
use polylogue_model::{IdKind, MessageRow, Output, Session, SessionKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn exercise(sessions: u32) -> usize {
    let mut archive = WriterArchive::new();
    let now = 24 * 60 * 60_000;
    let mut output = Output::default();
    for n in 0..sessions {
        let id = format!("status-{n}");
        output
            .sessions
            .push(Session::new(sid(&id), SessionKind::Main));
        let message = prose(&id, 0, 1000, "stored prompt").pop().unwrap();
        output.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind: IdKind::Native,
            offset: u64::from(n),
            end: u64::from(n) + 1,
            message,
        });
    }
    archive.write_output(
        "status-input",
        "claude-code",
        "/p/status",
        output,
        u64::from(sessions),
    );
    archive.writer.derive().unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let old = pool.reader().unwrap();
    let cold = old.running_candidates(now).unwrap().at(now);
    assert_eq!(
        old.visible_activity_counts().unwrap(),
        (sessions.into(), 0, sessions.into())
    );
    assert_eq!(old.running_candidates(now).unwrap().at(now), cold);

    // Use a new input for this session, as a separately observed `.jsonl` would.
    archive.write("status-0", bash("status-0", 1, now, "true", true, ""));
    let new = pool.reader().unwrap();
    let conn = new.conn().unwrap();
    let ticks = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&ticks);
    conn.progress_handler(
        1,
        Some(move || {
            observed.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let totals = new.visible_activity_counts().unwrap();
    let running = new.running_candidates(now).unwrap().at(now);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    let all = recount(conn).unwrap();
    assert_eq!(totals, (all.0, all.1, all.2));
    assert_eq!(totals, (u64::from(sessions) + 2, 1, sessions.into()));
    assert_eq!(running.len(), 1);
    assert_eq!(
        old.visible_activity_counts().unwrap(),
        (sessions.into(), 0, sessions.into())
    );
    ticks.load(Ordering::Relaxed)
}

#[test]
fn hot_status_totals_and_recent_activity_follow_changed_sessions() {
    let small = exercise(12);
    let large = exercise(1_200);
    assert!(
        large <= small + 100,
        "SQLite steps: small {small}, large {large}"
    );
}
