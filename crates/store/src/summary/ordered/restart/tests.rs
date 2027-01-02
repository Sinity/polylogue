use super::*;

#[test]
fn timing_restart_reuses_inputs_at_one_exact_cut() {
    use crate::fixture::writer::{WriterArchive, bash, event};
    use crate::measure::time::intervals::{Events, changed_suffix, derive};
    use crate::memory::take_page_reads;
    use polylogue_model::derived::CLUSTER_GAP_MS;
    use std::time::Instant;

    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 1..=1024 {
        let start = 1000 + i64::from(n) * 20;
        messages.extend(bash("s", n, start, "cargo test", true, "ok"));
        let mut clock = event("claude-code:s", "item_time", 100000 + i64::from(n), None);
        clock.data = serde_json::json!({"item_id":format!("t{n}"),"started_at_ms":start,"completed_at_ms":start + 8});
        w.events.push(clock);
    }
    let process = |kind, at| {
        let mut line = event("claude-code:s", kind, at, None);
        line.data = serde_json::json!({"pid":7, "start":10, "boot_id":"test"});
        line
    };
    w.events.push(process("process_started", 90000));
    w.write("s", messages);
    let pk = w.session_pk("claude-code:s");
    let path = w.archive.index_db().canonicalize().unwrap();
    let file = with_suffix(&path, SUFFIX);
    w.writer.stop();
    let bytes = std::fs::read(&file).unwrap();
    let db = w.archive.open_index_read().unwrap();
    let commit: i64 = db
        .query_row(
            "SELECT summary_commit_number FROM session WHERE pk=?1",
            [pk],
            |r| r.get(0),
        )
        .unwrap();
    let page: u64 = db.query_row("PRAGMA page_size", [], |r| r.get(0)).unwrap();
    take_page_reads(&db).unwrap();
    let begin = Instant::now();
    let full = derive(&db, pk, CLUSTER_GAP_MS, None).unwrap();
    let cold = begin.elapsed();
    let full_bytes = page * take_page_reads(&db).unwrap();
    assert!(full.1.iter().any(|f| f.evidence == "item_time"));
    drop(db);

    let db = w.archive.open_index_read().unwrap();
    take_page_reads(&db).unwrap();
    assert!(Events::read(&db, pk, None).unwrap().has_items());
    let event_bytes = page * take_page_reads(&db).unwrap();
    drop(db);

    let db = w.archive.open_index_read().unwrap();
    take_page_reads(&db).unwrap();
    let begin = Instant::now();
    let mut ends = EndStates::restore(&db, &path);
    let restore = begin.elapsed();
    assert!(!file.exists());
    let saved = ends.published(pk, Some(commit)).unwrap();
    assert!(saved.states.is_empty());
    let last: Vec<u8> = db
        .query_row(
            "SELECT max(session_order) FROM message WHERE session_pk=?1",
            [pk],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        saved.messages_before(&Key::past_every_row()),
        Some(last.as_slice())
    );
    assert_eq!(saved.messages_before(&Key::message(&last, "tied")), None);
    assert_eq!(saved.messages_before(&Key::start()), None);
    assert!(saved.process_bound > Key::start());
    let prior = |ends: &mut EndStates, commit| {
        ends.prior(
            pk,
            Some(commit),
            &Key::past_every_row(),
            &Key::start(),
            true,
        )
    };
    assert!(ends.published(pk, Some(commit + 1)).is_none());
    assert_eq!(prior(&mut ends, commit + 1).timing.size(), 0);
    let restart = prior(&mut ends, commit);
    assert!(!restart.appended && restart.span.is_none());
    assert_eq!(restart.rows.last_message, Some(last));
    assert!(matches!(
        restart.rows.processes,
        super::super::PriorProcesses::Replayed
    ));
    let mut inputs = restart.timing;
    assert_ne!(inputs.size(), 0);
    assert!(inputs.span().is_none());
    inputs.resume(&Key::past_every_row(), Vec::new());
    let again = derive(&db, pk, CLUSTER_GAP_MS, Some(&mut inputs)).unwrap();
    let warm = begin.elapsed();
    let restart_bytes = page * take_page_reads(&db).unwrap() + bytes.len() as u64;
    assert_eq!(again, full);
    assert!(
        restart_bytes < full_bytes / 2,
        "{restart_bytes} vs {full_bytes}"
    );

    let compare = |facts, saved| {
        crate::fixture::steps(&db, |_| changed_suffix(&db, pk, facts, saved).unwrap())
    };
    let (expected, cold_steps) = compare(full.1.clone(), None);
    let (actual, steps) = compare(again.1.clone(), Some(&mut inputs));
    assert_eq!(actual, expected);
    assert!(steps < cold_steps / 2, "{steps} vs {cold_steps}");
    eprintln!("interval comparison after restart {cold_steps} -> {steps} VM steps");

    let id = ends.put(pk, Vec::new(), inputs, None, None, Key::start());
    ends.save(&db, &path);
    assert!(!file.exists(), "candidate before commit");
    ends.publish(pk, id, commit);
    let begin = Instant::now();
    ends.save(&db, &path);
    eprintln!(
        "timing restart {} packed bytes, save {:?}, load {restore:?}, full {full_bytes} bytes {cold:?} (events alone {event_bytes}), resumed incl load {restart_bytes} bytes {warm:?}",
        bytes.len(),
        begin.elapsed()
    );

    let mut restored = prior(&mut EndStates::restore(&db, &path), commit).timing;
    let mut edit = again.1;
    edit[17].censored = !edit[17].censored;
    let expected = changed_suffix(&db, pk, edit.clone(), None).unwrap();
    assert_eq!(expected.0, 17);
    assert_eq!(
        changed_suffix(&db, pk, edit, Some(&mut restored)).unwrap(),
        expected
    );

    let mut broken = bytes.clone();
    *broken.last_mut().unwrap() ^= 1;
    std::fs::write(&file, broken).unwrap();
    assert!(EndStates::restore(&db, &path).states.is_empty());
    assert!(
        EndStates::restore(&db, &path).states.is_empty(),
        "missing on crash"
    );
    drop(db);
    let db = Connection::open(&path).unwrap();
    let rejected = || {
        std::fs::write(&file, &bytes).unwrap();
        assert!(EndStates::restore(&db, &path).states.is_empty());
    };
    for key in ["index_instance", "commit_number"] {
        db.execute_batch("BEGIN").unwrap();
        db.execute("UPDATE meta SET value='other' WHERE key=?1", [key])
            .unwrap();
        rejected();
        db.execute_batch("ROLLBACK").unwrap();
    }
    db.execute_batch("BEGIN").unwrap();
    db.execute(
        "UPDATE session SET summary_commit_number=summary_commit_number+1 WHERE pk=?1",
        [pk],
    )
    .unwrap();
    rejected();
    db.execute_batch("ROLLBACK").unwrap();
    db.execute_batch("BEGIN").unwrap();
    db.execute(
        "INSERT INTO summary_pending(session_pk,from_order,observed_at) VALUES(?1,X'',1)",
        [pk],
    )
    .unwrap();
    rejected();
    db.execute_batch("ROLLBACK").unwrap();

    drop(db);

    // Reopen through the actual writer. All the previous clocks are
    // unplaced, so a new message can force a rewind before them.
    std::fs::write(&file, &bytes).unwrap();
    w.restart();
    assert!(!file.exists());
    let mut late = event("claude-code:s", "item_time", 150000, None);
    late.data =
        serde_json::json!({"item_id":"t1025","started_at_ms":110000,"completed_at_ms":110009});
    w.events.push(late);
    w.events.push(process("process_ended", 130000));
    w.write("s", bash("s", 1025, 110000, "cargo test", true, "ok"));
    let db = w.archive.open_index_read().unwrap();
    assert_eq!(
        db.query_row(
            "SELECT ended_at FROM live_process WHERE session_pk=?1 AND pid=7",
            [pk],
            |r| r.get::<_, i64>(0),
        )
        .unwrap(),
        130000
    );
    let (_, facts) = derive(&db, pk, CLUSTER_GAP_MS, None).unwrap();
    assert!(
        facts
            .iter()
            .any(|f| f.call.as_deref() == Some("t1025") && f.end == Some(110009))
    );
    let count = facts.len();
    let (unchanged, tail) = changed_suffix(&db, pk, facts, None).unwrap();
    assert_eq!(unchanged, count);
    assert!(tail.is_empty());
}
