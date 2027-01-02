//! The outlier comparison, the prices it reads, and what the
//! built-in queries `unfinished` and `triage` cost as an archive grows.

use super::*;
use crate::fixture::writer::{checkout, checkout_of};
use polylogue_model::Catalog;
use serde_json::json;
use std::sync::Arc;

const DAY: i64 = 86_400_000;
const DOLLAR: i64 = 1_000_000_000;

/// One response of `cost` at `at` in a session of the repository `repo`,
/// whose root commit is `root` when it is known.
fn session_in(f: &mut WriterArchive, id: &str, repo: &str, root: Option<&str>, at: i64, cost: i64) {
    let id = format!("test:{id}");
    let mut session = session_of(&id);
    let directory = format!("/work/{repo}-{}", root.unwrap_or("rootless"));
    session.offer_cwd(&directory);
    let roots: Vec<&str> = root.into_iter().collect();
    f.directories.push(checkout(&directory, Some(repo), &roots));
    f.write_session(session, vec![priced(&id, &format!("{id}-m"), at, cost)]);
}

fn outliers(f: &WriterArchive) -> Vec<String> {
    rows(f, "sessions where outlier:true | sort by id", &["id"])
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn an_outlier_is_three_times_its_repositorys_median_of_the_thirty_days_before() {
    let start = 100 * DAY;
    let sessions: &[(&str, &str, Option<&str>, i64, i64)] = &[
        // (session, repository, root commit, active at, dollars)
        ("a1", "a", Some("ra"), start, 1),
        ("a2-under", "a", Some("ra"), start + DAY, 2),
        // The median of 1 and 2 is 1.5: three times is 4.5.
        ("a3-under", "a", Some("ra"), start + 2 * DAY, 4),
        ("a4-at", "a", Some("ra"), start + 3 * DAY, 9),
        // At the same instant as a4: neither precedes the other.
        ("a5-tied", "a", Some("ra"), start + 3 * DAY, 9),
        // Exactly 30 days after a4 and a5, whose median is 9; a day later
        // no session precedes it, so there is nothing to compare with.
        ("a6-last-day", "a", Some("ra"), start + 33 * DAY, 27),
        ("a7-later", "a", Some("ra"), start + 64 * DAY, 900),
        // Another repository's sessions do not count.
        ("b1", "b", Some("rb"), start + 65 * DAY, 1),
        // One remote is one repository, whether a lookup gave its root
        // commit or not: b2 compares with b1, and b3 with both, whose
        // median is 2.
        ("b2-rootless", "b", None, start + 66 * DAY, 3),
        ("b3-under", "b", Some("rb"), start + 67 * DAY, 5),
    ];
    let expected = [
        "test:a4-at",
        "test:a5-tied",
        "test:a6-last-day",
        "test:b2-rootless",
    ];
    let mut forward = WriterArchive::new();
    for &(id, repo, root, at, dollars) in sessions {
        session_in(&mut forward, id, repo, root, at, dollars * DOLLAR);
    }
    assert_eq!(outliers(&forward), expected);
    let mut backward = WriterArchive::new();
    for &(id, repo, root, at, dollars) in sessions.iter().rev() {
        session_in(&mut backward, id, repo, root, at, dollars * DOLLAR);
    }
    assert_eq!(
        outliers(&backward),
        expected,
        "arrival order changes nothing"
    );
}

/// The comparison prices the stored rows under the reader's catalog, with no
/// index write between.
#[test]
fn outliers_follow_the_readers_prices() {
    let home = tempfile::tempdir().unwrap();
    let catalog = |first: i64, second: i64| {
        let prices = serde_json::from_value(json!({
            "first": {"input": first, "output": 0},
            "second": {"input": second, "output": 0},
        }))
        .unwrap();
        Arc::new(Catalog::builtin().with_overrides(prices))
    };
    let response = |session: &str, n: i64, model: &str| {
        let id = format!("test:{session}");
        let mut m = said(
            &id,
            &format!("{id}-{n}"),
            Role::Assistant,
            n * DAY,
            "priced",
        );
        m.model = Some(model.into());
        m.usage = Usage {
            input: Some(1_000_000),
            output: Some(0),
            ..Usage::default()
        };
        m
    };
    let in_repo = |id: &str| {
        let mut session = session_of(id);
        session.offer_cwd(&checkout_of("r"));
        session
    };
    {
        let mut f = WriterArchive::priced_at(home.path(), catalog(1, 1));
        f.write_session(in_repo("test:a"), vec![response("a", 1, "first")]);
        f.write_session(in_repo("test:b"), vec![response("b", 2, "second")]);
        assert_eq!(outliers(&f), Vec::<String>::new());
    }
    {
        let (archive, _lock) =
            crate::Archive::open_with_catalog(home.path(), catalog(1, 4), |_| {}).unwrap();
        let pool = crate::ReadPool::open(&archive).unwrap();
        let mut options = all_columns_options();
        options.fields = vec!["id".into()];
        let program = crate::query::compile("sessions where outlier:true", &options).unwrap();
        let read = pool.reader().unwrap().query_rows(&program).unwrap();
        assert_eq!(read.len(), 1);
        assert_eq!(read[0]["id"], "test:b");
    }
}

/// Two archives open in one process each price the same session by their own list.
#[test]
fn archives_open_together_keep_their_own_prices() {
    let homes = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
    let mut open = [1, 4].map(|input| {
        let prices =
            serde_json::from_value(json!({"shared": {"input": input, "output": 0}})).unwrap();
        let home = &homes[usize::from(input == 4)];
        WriterArchive::priced_at(
            home.path(),
            Arc::new(Catalog::builtin().with_overrides(prices)),
        )
    });
    for f in &mut open {
        let mut answer = said("test:a", "test:a-1", Role::Assistant, DAY, "priced");
        answer.model = Some("shared".into());
        answer.usage = Usage {
            input: Some(1_000_000),
            output: Some(0),
            ..Usage::default()
        };
        f.write_session(session_of("test:a"), vec![answer]);
    }
    let cost =
        |f: &WriterArchive| rows(f, "sessions where id:test:a", &["cost"])[0]["cost"].clone();
    // The first is read again after the second, while both stay open.
    assert_eq!(
        [cost(&open[0]), cost(&open[1]), cost(&open[0])],
        [json!(1), json!(4), json!(1)]
    );
}

/// SQLite steps of the built-in `unfinished` (in one repository) and
/// `triage`, over `sessions` sessions of `runs` failing or passing runs.
fn built_in_steps(sessions: i64, runs: u32) -> [u64; 2] {
    let mut f = WriterArchive::new();
    let mut batch = Vec::new();
    for n in 0..sessions {
        let id = format!("test:s{n:04}");
        let at = 100 * DAY + n * 60_000;
        let mut messages = vec![priced(&id, &format!("{id}-m"), at, DOLLAR)];
        for r in 0..runs {
            messages.extend(run(&id, r, at + 1 + i64::from(r), "cargo test", n % 8 != 0));
        }
        let mut session = session_of(&id);
        session.offer_cwd(&checkout_of("r"));
        batch.push((session, messages));
    }
    f.write_many(batch);
    f.writer.summarize().unwrap();
    f.note("question", None, Some("why?"), "session:test:s0001");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = all_columns_options();
    options.fields = vec!["id".into()];
    options.page_size = Some(1_000);
    let count = |text: &str, found: i64| {
        let program = crate::query::compile(text, &options).unwrap();
        let (rows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.query_rows(&program).unwrap()
        });
        assert_eq!(rows.len() as i64, found, "{text}");
        steps
    };
    [
        count(
            "sessions where repo:r ends_open:true | sort by last_event_at desc",
            0,
        ),
        count(
            "sessions where triage_score > 0 | sort by triage_score desc",
            sessions / 8 + 1,
        ),
    ]
}

#[test]
fn unfinished_and_triage_read_stored_facts() {
    let small = built_in_steps(64, 4);
    let longer = built_in_steps(64, 32);
    let more = built_in_steps(512, 4);
    println!("unfinished, triage: 64x4 {small:?}, 64x32 {longer:?}, 512x4 {more:?}");
    // Whether a session ends open is read without its messages or calls.
    assert!(
        longer[0] <= small[0] + small[0] / 20,
        "eight times the calls: {small:?} became {longer:?}"
    );
    // The outlier comparison prices each response, once: eight times the
    // messages cost at most in proportion.
    assert!(
        longer[1] <= small[1] * 10,
        "eight times the calls: {small:?} became {longer:?}"
    );
    for i in 0..2 {
        // Eight times the sessions cost eight times the steps, not 64.
        assert!(
            more[i] <= small[i] * 10,
            "eight times the sessions: {small:?} became {more:?}"
        );
    }
}

/// Ranking, projection and a separate count use one comparison. Neither a
/// restart nor a later checkout may inherit a previous snapshot's winners.
#[test]
fn repository_outliers_belong_to_one_read_snapshot() {
    let mut f = WriterArchive::new();
    let mut add = |name: &str, day: i64, price: i64| {
        session_in(&mut f, name, "r", Some("root"), day * DAY, price * DOLLAR);
    };
    add("early", 100, 1);
    add("later", 102, 3);
    let pool = f.reads().unwrap();
    let mut opts = all_columns_options();
    opts.fields = vec!["id".into(), "outlier".into()];
    let program = crate::query::compile("sessions where outlier:true | sort by id", &opts).unwrap();
    let winners = |reader: &crate::Reader<'_>| {
        let (rows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            let rows = reader.query_rows(&program).unwrap();
            assert_eq!(
                reader.query_count(&program).unwrap().unwrap().0,
                rows.len() as u64
            );
            rows
        });
        (
            rows.into_iter()
                .map(|row| row["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>(),
            steps,
        )
    };
    let reader = pool.reader().unwrap();
    let (first, initial) = winners(&reader);
    assert_eq!(first, ["test:later"]);
    let (same, repeated) = winners(&reader);
    assert_eq!(same, first);
    assert!(repeated < initial / 2, "{initial} then {repeated} steps");
    session_in(&mut f, "middle", "r", Some("root"), 101 * DAY, 2 * DOLLAR);
    assert_eq!(winners(&reader).0, first);
    reader.restart().unwrap();
    assert!(winners(&reader).0.is_empty());
    drop(reader);
    session_in(&mut f, "last", "r", Some("root"), 103 * DAY, 6 * DOLLAR);
    assert_eq!(winners(&pool.reader().unwrap()).0, ["test:last"]);
}

#[test]
fn ranking_counts_the_whole_selection_but_a_cut_counts_only_its_rows() {
    let mut f = WriterArchive::new();
    for (day, name, dollars) in [(1, "a", 1), (2, "b", 3), (3, "c", 6)] {
        session_in(&mut f, name, "r", Some("root"), day * DAY, dollars * DOLLAR);
    }
    let mut opts = all_columns_options();
    opts.fields = vec!["id".into()];
    opts.page_size = Some(1);
    for text in [
        "sessions where triage_score > 0 | sort by triage_score desc",
        "sessions where triage_score > 0 | sort by triage_score + 0 desc",
    ] {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let program = crate::query::compile(text, &opts).unwrap();
        let first = reader.query_page(&program, None).unwrap();
        assert!(first.more);
        assert_eq!(first.rows[0]["id"], "test:b");
        assert_eq!(reader.counted_query(&program).unwrap(), Some(2));
        let position: Vec<_> = program
            .order
            .iter()
            .map(|key| first.rows[0][&key.column].clone())
            .collect();
        let second = reader.query_page(&program, Some(&position)).unwrap();
        assert!(!second.more);
        assert_eq!(second.rows[0]["id"], "test:c");
        let cut = crate::query::compile(&format!("{text} | first 1"), &opts).unwrap();
        assert!(!reader.query_page(&cut, None).unwrap().more);
        assert_eq!(reader.query_count(&cut).unwrap().unwrap().0, 1);
    }
}

#[test]
fn outlier_inputs_follow_directory_evidence_pending_rows_and_publication() {
    let mut f = WriterArchive::new();
    for (id, day, dollars) in [("test:first", 100, 1), ("test:later", 101, 3)] {
        let mut session = session_of(id);
        session.offer_cwd("/work/initially-unknown");
        f.write_session(
            session,
            vec![priced(id, &format!("{id}-m"), day * DAY, dollars * DOLLAR)],
        );
    }
    let pool = f.reads().unwrap();
    let mut opts = all_columns_options();
    opts.fields = vec!["id".into()];
    let program = crate::query::compile("sessions where outlier:true", &opts).unwrap();
    let winners = || {
        pool.reader()
            .unwrap()
            .query_rows(&program)
            .unwrap()
            .into_iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert!(winners().is_empty());

    // Neither priced session changed. A new source identifies their
    // checkout, so the second one is now right at the threshold.
    f.directories.push(checkout(
        "/work/initially-unknown",
        Some("newly-known"),
        &[],
    ));
    session(&mut f, "test:source");
    assert_eq!(winners(), ["test:later"]);

    // Price the changed input from messages before its token rows publish.
    f.write_underived(
        "test:first",
        vec![priced("test:first", "test:extra", 100 * DAY, DOLLAR)],
    );
    assert!(winners().is_empty());
    f.writer.summarize().unwrap();
    assert!(winners().is_empty());
    f.write_underived(
        "test:later",
        vec![priced("test:later", "test:more", 101 * DAY, 3 * DOLLAR)],
    );
    assert_eq!(winners(), ["test:later"]);
    f.writer.summarize().unwrap();
    assert_eq!(winners(), ["test:later"]);
}

#[test]
fn triage_during_an_unrelated_rule_replay_reads_unchanged_facts() {
    let mut f = WriterArchive::new();
    let id = "claude-code:busy";
    let mut session = session_of(id);
    session.offer_cwd(&checkout_of("r"));
    let mut messages = vec![priced(id, "claude-code:priced", DAY, DOLLAR)];
    for n in 0..128 {
        messages.extend(run(id, n, DAY + i64::from(n) + 1, "cargo test", n != 127));
    }
    f.write_session(session, messages);
    let mut opts = all_columns_options();
    opts.fields = vec!["id".into()];
    let program = crate::query::compile(
        "sessions where triage_score > 0 | sort by triage_score desc",
        &opts,
    )
    .unwrap();
    let read = |pool: &crate::ReadPool| {
        let reader = pool.reader().unwrap();
        let (rows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.query_rows(&program).unwrap()
        });
        (
            rows.into_iter()
                .map(|r| r["id"].clone())
                .collect::<Vec<_>>(),
            steps,
        )
    };
    let (before, settled) = read(&f.reads().unwrap());
    assert_eq!(before, [json!(id)]);
    let mut conn = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    conn.execute_batch(
        "UPDATE summary_state SET version='old' WHERE name='inputs';
         UPDATE meta SET value=json_set(value,'$.inputs','old') WHERE key='summary_versions';",
    )
    .unwrap();
    crate::summary::mark_moved_versions(&mut conn, &crate::summary::VERSIONS).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM summary_pending", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        1
    );
    let pool = f.reads().unwrap();
    let (during, initial) = read(&pool);
    let (again, repeated) = read(&pool);
    assert_eq!(before, during);
    assert_eq!(during, again);
    println!("triage steps: settled {settled}, replay {initial}, repeated {repeated}");
    assert!(initial < 2 * settled, "{initial} vs {settled}");
    assert!(repeated < initial, "{repeated} vs {initial}");

    // A real write during replay recovers the failed command immediately,
    // before the writer publishes the next summary.
    let pause = f.writer.sender().pause_summary_for_test();
    f.write_underived("busy", run(id, 128, DAY + 129, "cargo test", true));
    pause.wait().unwrap();
    assert!(read(&pool).0.is_empty());
    pause.release();
    f.writer.summarize().unwrap();
    assert!(read(&pool).0.is_empty());
}

#[test]
fn triage_rejects_an_old_rule_and_a_row_mark_past_the_last_message() {
    for old_rule in [true, false] {
        let mut f = WriterArchive::new();
        let id = "test:failed";
        f.write_session(session_of(id), run(id, 1, DAY, "cargo test", false));
        let mut conn = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
        // An earlier published value missed the failure. Neither a stale
        // rule nor a row change outside the ordered fold permits reuse.
        conn.execute("UPDATE session_triage SET unrecovered_failures=0", [])
            .unwrap();
        if old_rule {
            conn.execute_batch(
                "UPDATE summary_state SET version='old' WHERE name='triage';
                 UPDATE meta SET value=json_set(value,'$.triage','old') WHERE key='summary_versions';",
            ).unwrap();
            crate::summary::mark_moved_versions(&mut conn, &crate::summary::VERSIONS).unwrap();
        } else {
            let pk = conn
                .query_row("SELECT pk FROM session", [], |r| r.get(0))
                .unwrap();
            crate::summary::mark(
                &conn,
                pk,
                &crate::summary::Impact::messages(crate::summary::Key::past_every_row()),
                None,
            )
            .unwrap();
        }
        let found = rows(&f, "sessions where triage_score > 0", &["id"]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0]["id"], id);
        f.writer.summarize().unwrap();
    }
}

#[test]
fn interrupted_comparisons_reuse_only_finished_pending_members() {
    use crate::read::outliers::Cache;
    let mut f = WriterArchive::new();
    let mut batch = Vec::new();
    for n in 0..12 {
        let id = format!("test:s{n}");
        let mut session = session_of(&id);
        session.offer_cwd(&checkout_of("r"));
        let messages = (0..32)
            .map(|i| {
                priced(
                    &id,
                    &format!("{id}-{i}"),
                    (100 + n) * DAY,
                    if n == 11 { 3 * DOLLAR } else { DOLLAR },
                )
            })
            .collect();
        batch.push((session, messages));
    }
    f.write_many(batch);
    f.writer.summarize().unwrap();
    let pool = f.reads().unwrap();
    let mut db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    // Half are replaying stale token rules, half have changed messages
    // under current rules. Both must price the actual responses.
    db.execute_batch(
        "UPDATE session_tokens SET input=0;
        UPDATE summary_state SET version='old' WHERE name='tokens' AND session_pk%2=0;
        INSERT INTO summary_pending(session_pk,from_order)
            SELECT pk,CASE WHEN pk%2=0 THEN X'FF' ELSE X'' END FROM session;",
    )
    .unwrap();
    let last: i64 = db
        .query_row("SELECT pk FROM session WHERE id='test:s11'", [], |r| {
            r.get(0)
        })
        .unwrap();
    let cache = Cache::default();
    let read = |cache: &Cache| {
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        crate::fixture::steps(conn, |_| {
            cache.compare(conn, &reader.scope_token()).unwrap()
        })
    };
    let (direct, full) = read(&Cache::default());
    assert_eq!(*direct, std::collections::HashSet::from([last]));
    {
        let mut reader = pool.reader().unwrap();
        let scope = reader.scope_token();
        let conn = reader.conn_mut().unwrap();
        conn.progress_handler(i32::try_from(full * 3 / 4).unwrap(), Some(|| true))
            .unwrap();
        let result = cache.compare(conn, &scope);
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        assert!(result.is_err());
    }
    let (found, resumed) = read(&cache);
    assert_eq!(found, direct);
    let (again, repeated) = read(&cache);
    assert_eq!(again, direct);
    assert!(std::sync::Arc::ptr_eq(&found, &again));
    println!(
        "pending comparison SQLite steps: full {full}, resumed {resumed}, repeated {repeated}"
    );
    assert!(resumed < full * 3 / 4);
    assert!(repeated < full / 4);

    // A second row edit while still pending changes the comparison.
    for factor in [1, 3] {
        let tx = db.transaction().unwrap();
        let commit = crate::archive::bump_counter(&tx).unwrap();
        tx.execute(
            "UPDATE session SET commit_number=?1 WHERE pk=?2",
            [commit, last],
        )
        .unwrap();
        tx.execute(
            "UPDATE message SET input_tokens=?1 WHERE session_pk=?2",
            [factor * DOLLAR / 250, last],
        )
        .unwrap();
        tx.commit().unwrap();
        let (updated, steps) = read(&cache);
        assert_eq!(updated, read(&Cache::default()).0);
        assert_eq!(updated.contains(&last), factor == 3);
        assert!(steps < full / 2);
        println!("single pending edit SQLite steps: {steps}");
    }

    // Partial spans can arrive without a commit. An otherwise unrelated
    // call prevents fallback to the starting checkout until a span uses it.
    let tx = db.transaction().unwrap();
    let commit = crate::archive::bump_counter(&tx).unwrap();
    tx.execute(
        "UPDATE session SET summary_commit_number=?1 WHERE pk=?2",
        [commit, last],
    )
    .unwrap();
    tx.execute("INSERT INTO session_place(session_pk,directory,calls,mentions) VALUES(?1,'/elsewhere',1,0)",[last]).unwrap();
    tx.execute("DELETE FROM work_span WHERE session_pk=?1", [last])
        .unwrap();
    tx.commit().unwrap();
    assert!(read(&cache).0.is_empty());
    assert!(read(&Cache::default()).0.is_empty());
    db.execute(
        "INSERT INTO work_span VALUES(?1,X'01','[]','start')",
        [last],
    )
    .unwrap();
    assert_eq!(read(&cache).0, direct);
    assert_eq!(read(&Cache::default()).0, direct);
    let tx = db.transaction().unwrap();
    let commit = crate::archive::bump_counter(&tx).unwrap();
    crate::session_row::remove(&tx, last, "test:s11", commit).unwrap();
    tx.commit().unwrap();
    assert!(read(&cache).0.is_empty());
    assert!(read(&Cache::default()).0.is_empty());
}

/// Peer pricing runs once per repository member. Adding unrelated cloud
/// pages must not multiply that work or change the dated aggregate.
#[test]
fn pricing_does_not_rescan_unrelated_cloud_pages() {
    use crate::read::outliers::Cache;
    let mut f = WriterArchive::new();
    let mut batch = Vec::new();
    for n in 0..64 {
        let id = format!("test:s{n:02}");
        let at = 1_785_542_400_000 + n * 60_000;
        let mut session = session_of(&id);
        session.offer_cwd(&checkout_of("r"));
        let cost = if n == 63 { 3 * DOLLAR } else { DOLLAR };
        batch.push((session, vec![priced(&id, &format!("{id}-m"), at, cost)]));
    }
    batch.push((
        session_of("test:unrelated"),
        vec![priced("test:unrelated", "test:earlier", DAY, DOLLAR)],
    ));
    f.write_many(batch);
    f.writer.summarize().unwrap();
    let measure = || {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let (found, peer_steps) = crate::fixture::steps(conn, |_| {
            Cache::default()
                .compare(conn, &reader.scope_token())
                .unwrap()
        });
        let (rows, cost_steps) = crate::fixture::steps(conn, |_| {
            group_rows(
                &reader,
                "sessions where since:2026-08-01 | agg count(), sum(cost)",
            )
        });
        assert_eq!(found.len(), 1);
        assert_eq!(rows[0]["count"], 64, "{rows:?}");
        assert_eq!(rows[0]["sum_cost"], 66.0, "{rows:?}");
        ((found, rows), [peer_steps, cost_steps])
    };
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    let (before, base) = measure();
    // Read every other session from the messages during a rebuild.
    db.execute_batch(
        "INSERT INTO summary_pending(session_pk,from_order)
            SELECT pk,X'' FROM session WHERE pk%2=0;",
    )
    .unwrap();
    let (pending, rebuilding) = measure();
    assert_eq!(before, pending);
    db.execute_batch(
        "WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<256)
         INSERT INTO session_url(session_pk,url,row_key)
         SELECT pk,'https://example.test/chat/'||i,X'01' FROM session,n WHERE id='test:unrelated';",
    )
    .unwrap();
    let (pending, rebuilding_extra) = measure();
    assert_eq!(before, pending);
    db.execute("DELETE FROM summary_pending", []).unwrap();
    let (after, extra) = measure();
    assert_eq!(before, after);
    for (small, large) in [(base, extra), (rebuilding, rebuilding_extra)] {
        println!("peer, cost steps without and with unrelated pages: {small:?} {large:?}");
        for (n, m) in small.into_iter().zip(large) {
            assert!(m <= n + n / 10, "{small:?} became {large:?}");
        }
    }
}
