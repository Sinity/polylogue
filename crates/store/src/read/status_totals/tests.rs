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
            attributes: Default::default(),
        });
    }
    archive.write_output(
        "status-input",
        "claude-code",
        "/p/status",
        output,
        u64::from(sessions),
    );
    archive.writer.summarize().unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let old = pool.reader().unwrap();
    let cold = old.running_candidates(now).unwrap().at(now);
    let old_origins = old.origin_sessions().unwrap();
    assert_eq!(
        old.visible_activity_counts().unwrap(),
        (sessions.into(), 0, sessions.into())
    );
    assert_eq!(old.running_candidates(now).unwrap().at(now), cold);
    assert_eq!(old.origin_sessions().unwrap(), old_origins);

    // Use a new input for this session, as a separately observed `.jsonl` would.
    archive.write("status-0", bash("status-0", 1, now, "true", true, ""));
    let new = pool.reader().unwrap();
    let conn = new.conn().unwrap();
    let all = recount(conn).unwrap();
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
    // The live worker often observes a commit before the next status
    // request. Its reads must advance through the same changed sessions.
    let observed = new.running_candidates(now).unwrap();
    assert!(observed.roots().is_empty());
    assert!(observed.edited_files(now).is_empty());
    assert_eq!(observed.untils(now).len(), 1);
    let totals = new.visible_activity_counts().unwrap();
    let origins = new.origin_sessions().unwrap();
    let running = new.running_candidates(now).unwrap().at(now);
    // Status restarts after quota. A commit during that read makes the
    // origin counts the first consumer of a newer snapshot.
    archive.write("fresh", prose("fresh", 0, now + 10, "newest"));
    new.restart().unwrap();
    let latest = new.origin_sessions().unwrap();
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    assert_eq!(old.origin_sessions().unwrap(), old_origins);
    assert_eq!(old.running_candidates(now).unwrap().at(now), cold);
    assert_eq!(origins.len(), 1);
    assert_eq!(origins[0].sessions, u64::from(sessions));
    assert_eq!(totals, (all.0, all.1, all.2));
    assert_eq!(totals, (u64::from(sessions) + 2, 1, sessions.into()));
    assert_eq!(running.len(), 1);
    assert_eq!(
        old.visible_activity_counts().unwrap(),
        (sessions.into(), 0, sessions.into())
    );
    assert_eq!(latest.len(), 1);
    assert_eq!(latest[0].sessions, u64::from(sessions) + 1);
    assert_eq!(latest[0].newest_active.unwrap().unix_ms(), now + 10);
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

#[test]
fn origin_newest_time_recedes_after_removals_and_retains_untimed_transcripts() {
    let mut totals = SessionTotalsAt {
        index: 0,
        rows: HashMap::new(),
        all: Counts::default(),
        roots: BTreeSet::new(),
        by_origin: BTreeMap::new(),
    };
    for (pk, active) in [(1, None), (2, Some(25)), (3, Some(25)), (4, Some(8))] {
        totals.replace(
            pk.to_string(),
            Counts(0, 0, 1),
            false,
            Some(Transcript {
                origin: "codex".into(),
                pk,
                active,
            }),
        );
    }
    for (pk, left, latest) in [(2, 3, Some(25)), (3, 2, Some(8)), (4, 1, None)] {
        totals.replace(pk.to_string(), Counts::default(), false, None);
        let origins = totals.origins();
        assert_eq!(origins[0].sessions, left);
        assert_eq!(origins[0].newest_active.map(|t| t.unix_ms()), latest);
    }
    totals.replace("1".into(), Counts::default(), false, None);
    assert!(totals.origins().is_empty());
}

#[test]
fn side_file_status_follows_classification_and_reuses_unchanged_totals() {
    let mut archive = WriterArchive::new();
    let index = Connection::open(archive.archive.paths().index_db()).unwrap();
    index
        .execute_batch(
            "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<1000)
         INSERT INTO side_file(input,origin,kind)
         SELECT 'old-'||x,'synthetic','attachment' FROM n",
        )
        .unwrap();
    drop(index);

    let pool = archive.reads().unwrap();
    let old = pool.reader().unwrap();
    let seeded = SideFiles {
        origin: "synthetic".into(),
        kind: "attachment".into(),
        count: 1000,
        in_sessions: 0,
    };
    assert_eq!(
        old.side_files().unwrap().as_slice(),
        std::slice::from_ref(&seeded)
    );
    archive.write("unrelated", prose("unrelated", 0, 1000, "hello"));
    let same = pool.reader().unwrap();
    let ticks = Arc::new(AtomicUsize::new(0));
    let noted = Arc::clone(&ticks);
    let conn = same.conn().unwrap();
    conn.progress_handler(
        1000,
        Some(move || {
            noted.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    assert_eq!(
        same.side_files().unwrap().as_slice(),
        std::slice::from_ref(&seeded)
    );
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    assert_eq!(
        ticks.load(Ordering::Relaxed),
        0,
        "read the unchanged side-file population"
    );
    drop(same);

    archive.write_output(
        "classified",
        "claude-code-side",
        "/home/test/.claude/jobs/ab12/state.json",
        Output::default(),
        1,
    );
    let current = pool.reader().unwrap();
    let job = SideFiles {
        origin: "claude-code".into(),
        kind: "background job".into(),
        count: 1,
        in_sessions: 0,
    };
    assert_eq!(current.side_files().unwrap(), [job.clone(), seeded.clone()]);
    assert_eq!(
        old.side_files().unwrap().as_slice(),
        std::slice::from_ref(&seeded)
    );
    drop(old);
    archive.write_output(
        "classified",
        "claude-code-side",
        "/home/test/.claude/tasks/5f0c1d2e-0000-4000-8000-00000000000a/3.json",
        Output::default(),
        1,
    );
    let newest = pool.reader().unwrap();
    assert_eq!(
        newest.side_files().unwrap(),
        [
            SideFiles {
                kind: "task".into(),
                in_sessions: 1,
                ..job.clone()
            },
            seeded.clone()
        ]
    );
    assert_eq!(current.side_files().unwrap(), [job, seeded]);
}
