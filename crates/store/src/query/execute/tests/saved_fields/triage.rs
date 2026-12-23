//! The outlier comparison, prices under the stored cost, and what the
//! built-in queries `unfinished` and `triage` cost as an archive grows.

use super::*;
use polylogue_model::{Catalog, RepoLookup};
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
    f.repo_lookups.push(RepoLookup {
        path: directory,
        remote: Some(repo.into()),
        root_commits: root.map(Into::into).into_iter().collect(),
    });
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
        // Without a root commit a session compares with every session of
        // its repository's name, those with a root included.
        ("b2-rootless", "b", None, start + 66 * DAY, 3),
        // With one, only with sessions of the same root: b1 alone.
        ("b3-own-root", "b", Some("rb"), start + 67 * DAY, 3),
    ];
    let expected = [
        "test:a4-at",
        "test:a5-tied",
        "test:a6-last-day",
        "test:b2-rootless",
        "test:b3-own-root",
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

/// A stored cost holds only under the catalog that priced it: a reader with
/// other prices reads the right answer before anything is stored again, and
/// the summary then stores the cost under them.
#[test]
fn a_changed_catalog_prices_stored_costs_again() {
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
    let costs = |f: &WriterArchive| -> Vec<Value> {
        f.rows(
            "SELECT t.cost_nusd / 1000000000 AS dollars FROM session_triage t
             JOIN session s ON s.pk = t.session_pk ORDER BY s.id",
        )
        .into_iter()
        .map(|row| row["dollars"].clone())
        .collect()
    };
    let in_repo = |id: &str| {
        let mut session = session_of(id);
        session.repo = Some("r".into());
        session
    };
    {
        let mut f = WriterArchive::priced_at(home.path(), catalog(1, 1));
        f.write_session(in_repo("test:a"), vec![response("a", 1, "first")]);
        f.write_session(in_repo("test:b"), vec![response("b", 2, "second")]);
        assert_eq!(costs(&f), [1, 1]);
        assert_eq!(outliers(&f), Vec::<String>::new());
    }
    // The same stored rows under other prices, before any summary runs.
    {
        let (archive, _lock, _) =
            crate::Archive::open_with_prepared_index(home.path(), None, catalog(1, 4), |_| {})
                .unwrap();
        let pool = crate::ReadPool::open(&archive).unwrap();
        let mut options = all_columns_options();
        options.fields = vec!["id".into()];
        let program = crate::query::compile("sessions where outlier:true", &options).unwrap();
        let read = pool.reader().unwrap().query_rows(&program).unwrap();
        assert_eq!(read.len(), 1);
        assert_eq!(read[0]["id"], "test:b");
    }
    let mut f = WriterArchive::priced_at(home.path(), catalog(1, 4));
    f.writer.summarize().unwrap();
    assert_eq!(costs(&f), [1, 4]);
    f.write_session(in_repo("test:b"), vec![response("b", 3, "first")]);
    assert_eq!(costs(&f), [1, 5]);
    assert_eq!(outliers(&f), ["test:b"]);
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
        session.repo = Some("r".into());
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
    for i in 0..2 {
        // Neither query reads a session's messages or calls.
        assert!(
            longer[i] <= small[i] + small[i] / 20,
            "eight times the calls: {small:?} became {longer:?}"
        );
        // Eight times the sessions cost eight times the steps, not 64.
        assert!(
            more[i] <= small[i] * 10,
            "eight times the sessions: {small:?} became {more:?}"
        );
    }
}
