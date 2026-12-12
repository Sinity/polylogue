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
    let recount = conn
        .query_row(
            "SELECT sum(message_count), sum(tool_call_count), sum(has_transcript) FROM session",
            [],
            |row| <(u64, u64, u64)>::try_from(row),
        )
        .unwrap();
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
    // The live worker can observe a commit before the next status request.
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
    assert_eq!(totals, recount);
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
fn status_totals_track_replacement_stubs_rollbacks_and_pinned_reads() {
    let mut archive = WriterArchive::new();
    archive.writer.stop();
    let mut db = crate::archive::open_write(&archive.archive.index_db(), 1).unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let commit = |db: &mut rusqlite::Connection, sql: &str| {
        let tx = db.transaction().unwrap();
        crate::archive::bump_counter(&tx).unwrap();
        tx.execute_batch(sql).unwrap();
        tx.commit().unwrap();
    };
    commit(&mut db, "INSERT INTO session
        (id,origin,native_id,kind,commit_number,has_transcript,message_count,tool_call_count,last_active_at,last_active_precision)
        VALUES ('codex:a','codex','a','main',1,1,2,1,10,'ms'),
               ('codex:b','codex','b','main',1,1,3,2,20,'ms'),
               ('codex:c','codex','c','main',1,1,NULL,NULL,20,'ms'),
               ('test:d','test','d','main',1,0,4,1,30,'ms'),
               ('codex:e','codex','e','main',1,1,NULL,NULL,NULL,NULL)");
    let origins = |reader: &Reader<'_>| {
        reader
            .origin_sessions()
            .unwrap()
            .into_iter()
            .map(|o| (o.origin, o.sessions, o.newest_active.map(|t| t.unix_ms())))
            .collect::<Vec<_>>()
    };
    let current = || origins(&pool.reader().unwrap());
    let old = pool.reader().unwrap();
    assert_eq!(origins(&old), [("codex".to_owned(), 4, Some(20))]);
    assert_eq!(old.visible_activity_counts().unwrap(), (9, 4, 4));
    commit(&mut db, "DELETE FROM session WHERE id='codex:b'");
    assert_eq!(current(), [("codex".to_owned(), 3, Some(20))]);
    commit(&mut db, "DELETE FROM session WHERE id='codex:c'");
    assert_eq!(current(), [("codex".to_owned(), 2, Some(10))]);
    let rejected = db
        .execute(
            "UPDATE session SET id='test:a', origin='test' WHERE id='codex:a'",
            [],
        )
        .unwrap_err();
    assert!(rejected.to_string().contains("cannot change identity"));
    assert_eq!(current(), [("codex".to_owned(), 2, Some(10))]);
    commit(
        &mut db,
        "DELETE FROM session WHERE id='codex:a';
         INSERT INTO session(id,origin,native_id,kind,commit_number,has_transcript,message_count,tool_call_count,last_active_at,last_active_precision)
            VALUES ('test:a','test','a','main',4,1,2,1,40,'ms');
         SAVEPOINT unit;
         DELETE FROM session;
         ROLLBACK TO unit;
         RELEASE unit;",
    );
    assert_eq!(
        current(),
        [
            ("codex".to_owned(), 1, None),
            ("test".to_owned(), 1, Some(40))
        ]
    );
    assert_eq!(
        pool.reader().unwrap().visible_activity_counts().unwrap(),
        (6, 2, 2)
    );
    commit(&mut db, "UPDATE session SET has_transcript=1, message_count=NULL, tool_call_count=0 WHERE id='test:d';
         DELETE FROM session WHERE id IN ('codex:e','test:a');
         INSERT INTO session(id,origin,native_id,kind,commit_number,has_transcript)
            VALUES ('test:a','test','a','main',4,0)");
    assert_eq!(current(), [("test".to_owned(), 1, Some(30))]);
    let new = pool.reader().unwrap();
    assert_eq!(new.visible_activity_counts().unwrap(), (0, 0, 1));
    assert_eq!(origins(&old), [("codex".to_owned(), 4, Some(20))]);
    assert_eq!(old.visible_activity_counts().unwrap(), (9, 4, 4));
    let instance = new.read_position().unwrap().index_instance;
    archive.archive.advance_index_instance_for_test().unwrap();
    assert!(new.origin_sessions().is_err());
    assert!(old.visible_activity_counts().is_err());
    drop((new, old));
    let rotated = pool.reader().unwrap();
    assert_ne!(rotated.read_position().unwrap().index_instance, instance);
    assert_eq!(origins(&rotated), [("test".to_owned(), 1, Some(30))]);
    assert_eq!(rotated.visible_activity_counts().unwrap(), (0, 0, 1));
}

#[test]
fn status_totals_live_roots_are_ordered_unique_and_survive_the_cutoff() {
    let mut archive = WriterArchive::new();
    archive.writer.stop();
    let db = crate::archive::open_write(&archive.archive.index_db(), 1).unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let now = 86_400_000;
    for (name, at) in [("z", 1), ("a", now), ("b", 1)] {
        db.execute(
            "INSERT INTO session(id,origin,native_id,kind,commit_number,live_last_at,live_facts)
             VALUES ('test:'||?1,'test',?1,'main',1,?2,
                     json_object('root',json_object('boot','test','pid',2,'start',1),'last_at',?2))",
            (name, at),
        ).unwrap();
    }
    let roots = |r: &Reader<'_>, now| {
        r.running_candidates(now)
            .unwrap()
            .roots()
            .into_iter()
            .map(|r| r.session)
            .collect::<Vec<_>>()
    };
    let pinned = pool.reader().unwrap();
    assert_eq!(roots(&pinned, now), ["test:a", "test:b", "test:z"]);
    assert_eq!(roots(&pinned, now * 2), ["test:a", "test:b", "test:z"]);
    db.execute_batch(
        "UPDATE session SET live_facts=json_set(live_facts,'$.ended_at',3) WHERE id='test:z';
        UPDATE session SET live_facts=json_set(live_facts,'$.root_gone_at',3) WHERE id='test:b'",
    )
    .unwrap();
    assert_eq!(roots(&pool.reader().unwrap(), now * 2), ["test:a"]);
    assert_eq!(roots(&pinned, now * 2), ["test:a", "test:b", "test:z"]);
}

#[test]
fn status_totals_live_queries_seek_by_time_and_scan_only_open_roots() {
    let plan = crate::read::tests::statement_plans::plan(
        &crate::session_sql::LIVE_CANDIDATES
            .replace("?1", "1")
            .replace("?2", "2"),
    );
    for index in ["session_live_root", "session_last_active", "session_live"] {
        assert!(
            plan.iter()
                .any(|step| step.split_whitespace().any(|word| word == index)),
            "{plan:?}"
        );
    }
}

#[test]
fn side_file_status_follows_classification_and_reuses_unchanged_totals() {
    let mut archive = WriterArchive::new();
    let index = rusqlite::Connection::open(archive.archive.paths().index_db()).unwrap();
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
