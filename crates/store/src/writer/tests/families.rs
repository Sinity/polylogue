//! A family of sessions, each read from its own file, is listed at the time
//! of its latest session. After any one file is read differently, the rows
//! and that order are the ones a fresh build of the final readings gives.
use super::*;
use crate::fixture::writer::message;

/// One file's reading: a session, its messages' times and the session it
/// continues.
#[derive(Clone)]
struct Reading {
    session: &'static str,
    at: Vec<i64>,
    continues: Option<&'static str>,
}

fn reading(session: &'static str, at: &[i64], continues: Option<&'static str>) -> Reading {
    Reading {
        session,
        at: at.to_vec(),
        continues,
    }
}

impl Reading {
    fn batch(&self) -> Batch {
        let rows = self
            .at
            .iter()
            .enumerate()
            .map(|(n, at)| {
                let name = format!("m{n}");
                let text = Block::Text {
                    text: format!("{} {name}", self.session),
                };
                row(
                    n as u64,
                    message(&name, self.session, Role::User, *at, vec![text]),
                )
            })
            .collect();
        let mut batch = batch(self.session, Route::Live, 0, rows, &[self.session]);
        batch.parse[0]
            .output
            .links
            .extend(self.continues.map(|parent| polylogue_model::Link {
                parent: sid(parent),
                child: sid(self.session),
                kind: LinkKind::Continuation,
                copies_prefix: false,
                reason: None,
                branch_point: None,
                call_id: None,
                evidence: "synthetic explicit marker".into(),
            }));
        batch
    }

    /// Bytes added to the file that state nothing.
    fn grown(&self) -> Batch {
        batch(self.session, Route::Live, 100, vec![], &[])
    }
}

fn store(w: &TestArchive, batch: Batch) -> StoredInput {
    w.store_reading(batch, Some(&SOURCE_RECORD)).unwrap()
}

/// Reads the file of `reading` again, now as it says.
fn read_again(w: &TestArchive, reading: &Reading) {
    let chain = w.head(reading.session).unwrap().chain;
    let mut batch = reading.batch();
    let mut parse = Replacement::new().unwrap();
    parse.push(batch.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(batch.input, chain, batch.length, parse)
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
}

fn settle(w: &TestArchive) {
    w.writer.summarize().unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
}

/// The families as a listing by activity orders them: each root and the
/// time it stands at.
fn listed(w: &TestArchive) -> Vec<(String, i64)> {
    crate::archive::open_read(&w.archive.index_db())
        .unwrap()
        .prepare(
            "SELECT s.id, s.logical_active_at FROM session s
             JOIN session_lineage v ON v.session_pk = s.pk
             WHERE v.root = s.id ORDER BY s.logical_active_at DESC, s.id",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

/// `w` has the rows of one build of `readings` and lists the families as
/// `expected`; so does each session's own reading of its family.
fn assert_as_built_once(
    w: &TestArchive,
    readings: &[Reading],
    grown: Option<&Reading>,
    expected: &[(&str, i64)],
) {
    settle(w);
    let fresh = TestArchive::preparing();
    for reading in readings {
        store(&fresh, reading.batch());
    }
    if let Some(reading) = grown {
        store(&fresh, reading.grown());
    }
    fresh.writer.index_filled();
    settle(&fresh);
    let expected: Vec<(String, i64)> = expected
        .iter()
        .map(|(id, at)| (format!("claude-code:{id}"), *at))
        .collect();
    assert_eq!(listed(w), expected);
    assert_eq!(listed(&fresh), expected);
    let compared =
        crate::index_rows::compare(&w.archive.index_db(), &fresh.archive.index_db(), 5).unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    for reading in readings {
        let steps = pool
            .reader()
            .unwrap()
            .session_steps(&[], &sid(reading.session), |_, _| None)
            .unwrap()
            .unwrap();
        let place = steps.place.unwrap();
        assert_eq!(place.listed_at, place.latest_at, "{}", reading.session);
    }
}

/// Two families: `a`, continued by `c`, and `b`.
fn stored() -> (TestArchive, Vec<Reading>) {
    let readings = vec![
        reading("a", &[1_000], None),
        reading("b", &[2_000], None),
        reading("c", &[1_500, 9_000], Some("a")),
    ];
    let w = test_archive();
    for reading in &readings {
        store(&w, reading.batch());
    }
    settle(&w);
    (w, readings)
}

#[test]
fn a_session_given_another_parent_moves_its_time_to_the_other_family() {
    let (w, mut readings) = stored();
    readings[2].continues = Some("b");
    read_again(&w, &readings[2]);
    assert_as_built_once(&w, &readings, None, &[("b", 9_000), ("a", 1_000)]);
    // And to a family of its own.
    readings[2].continues = None;
    read_again(&w, &readings[2]);
    assert_as_built_once(
        &w,
        &readings,
        None,
        &[("c", 9_000), ("b", 2_000), ("a", 1_000)],
    );
}

#[test]
fn a_corrected_time_moves_its_family_back() {
    let (w, mut readings) = stored();
    readings[2].at = vec![1_500, 1_600];
    read_again(&w, &readings[2]);
    assert_as_built_once(&w, &readings, None, &[("b", 2_000), ("a", 1_600)]);
}

#[test]
fn a_family_loses_the_time_of_its_removed_last_message() {
    let (w, mut readings) = stored();
    readings[2].at.pop();
    read_again(&w, &readings[2]);
    assert_as_built_once(&w, &readings, None, &[("b", 2_000), ("a", 1_500)]);
}

#[test]
fn bytes_that_state_nothing_leave_the_order_alone() {
    let (w, readings) = stored();
    store(&w, readings[2].grown());
    assert_as_built_once(
        &w,
        &readings,
        Some(&readings[2]),
        &[("a", 9_000), ("b", 2_000)],
    );
}

#[test]
fn a_summary_finished_after_a_newer_change_does_not_bring_the_older_one_back() {
    let (w, mut readings) = stored();
    let summary = w.writer.sender().pause_summary_for_test();
    readings[2].continues = Some("b");
    read_again(&w, &readings[2]);
    // Computed from the first change, and applied after the second.
    summary.wait().unwrap();
    readings[2].at = vec![1_500, 1_600];
    read_again(&w, &readings[2]);
    summary.release();
    assert_as_built_once(&w, &readings, None, &[("b", 2_000), ("a", 1_000)]);
}
