//! More conditions than SQLite nests expressions (1,000 levels) give what
//! the same conditions give when they are asked a few at a time.
use super::*;
use crate::fixture::writer::many_sessions;
use std::collections::BTreeSet;

const SESSIONS: usize = 60;
const CONDITIONS: usize = 1_200;
/// Conditions asked in one query to find the expected answer.
const FEW: usize = 100;
const SESSIONS_WHERE: &str = "sessions where";
/// Rows that a stage of the query already holds, not a unit's own.
const DERIVED: &str = "sessions | sort by id | limit 1000 | where";

type Ids = BTreeSet<String>;

struct Asked<'a> {
    reader: crate::Reader<'a>,
    options: crate::query::Options,
}

impl Asked<'_> {
    fn ids(&self, source: &str, condition: &str) -> Ids {
        let text = format!("{source} {condition}");
        let start: String = text.chars().take(100).collect();
        let program = crate::query::compile(&text, &self.options)
            .unwrap_or_else(|error| panic!("{start}: {error}"));
        let rows = self
            .reader
            .query_rows(&program)
            .unwrap_or_else(|error| panic!("{start}: {error}"));
        rows.iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect()
    }

    /// `conditions` asked [`FEW`] at a time, joined by `op`, with each
    /// answer combined with those before it.
    fn in_groups(
        &self,
        source: &str,
        conditions: &[String],
        op: &str,
        combine: impl Fn(Ids, Ids) -> Ids,
    ) -> Ids {
        conditions
            .chunks(FEW)
            .map(|few| self.ids(source, &few.join(op)))
            .reduce(combine)
            .unwrap()
    }
}

/// `(a OP (b OP (c …)))`.
fn nested_right(conditions: &[String], op: &str) -> String {
    let (last, before) = conditions.split_last().unwrap();
    let open: String = before.iter().map(|c| format!("({c}{op}")).collect();
    format!("{open}{last}{}", ")".repeat(before.len()))
}

/// `(((a OP b) OP c) …)`.
fn nested_left(conditions: &[String], op: &str) -> String {
    let (first, after) = conditions.split_first().unwrap();
    let close: String = after.iter().map(|c| format!("{op}{c})")).collect();
    format!("{}{first}{close}", "(".repeat(after.len()))
}

/// Asks an archive of [`SESSIONS`] sessions.
fn asked(check: impl Fn(&Asked<'_>)) {
    let mut fixture = WriterArchive::new();
    let last = 1_780_000_000_000;
    fixture.write_many(many_sessions("/synthetic", SESSIONS, 2, 0, last));
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = None;
    check(&Asked {
        reader: pool.reader().unwrap(),
        options,
    });
}

/// The session that a condition names. Every second session of the archive
/// is named, by conditions at the start, in the middle and at the end of the
/// chain; the others name none.
fn named(n: usize) -> usize {
    match n {
        0..10 => 2 * n,
        600..610 => 20 + 2 * (n - 600),
        1190..1200 => 40 + 2 * (n - 1190),
        _ => SESSIONS + n,
    }
}

fn is() -> Vec<String> {
    (0..CONDITIONS)
        .map(|n| format!("id = \"test:many-{}\"", named(n)))
        .collect()
}

fn is_not() -> Vec<String> {
    is().iter().map(|one| format!("NOT {one}")).collect()
}

/// The sessions that some condition names.
fn even() -> Ids {
    (0..SESSIONS)
        .step_by(2)
        .map(|n| format!("test:many-{n}"))
        .collect()
}

fn odd() -> Ids {
    (1..SESSIONS)
        .step_by(2)
        .map(|n| format!("test:many-{n}"))
        .collect()
}

#[test]
fn a_few_conditions_at_a_time_give_the_expected_answers() {
    asked(|asked| {
        for source in [SESSIONS_WHERE, DERIVED] {
            let any = asked.in_groups(source, &is(), " OR ", |a, b| a.union(&b).cloned().collect());
            assert_eq!(any, even(), "{source}");
            let all = asked.in_groups(source, &is_not(), " AND ", |a, b| {
                a.intersection(&b).cloned().collect()
            });
            assert_eq!(all, odd(), "{source}");
        }
    });
}

fn side_by_side(source: &str) {
    asked(|asked| {
        assert_eq!(asked.ids(source, &is().join(" OR ")), even());
        assert_eq!(asked.ids(source, &is_not().join(" AND ")), odd());
    });
}

fn negated(source: &str) {
    asked(|asked| {
        let not_any = format!("NOT ({})", is().join(" OR "));
        assert_eq!(asked.ids(source, &not_any), odd());
        let not_all = format!("NOT ({})", is_not().join(" AND "));
        assert_eq!(asked.ids(source, &not_all), even());
    });
}

fn nested(source: &str, nest: fn(&[String], &str) -> String) {
    asked(|asked| {
        assert_eq!(asked.ids(source, &nest(&is(), " OR ")), even());
        assert_eq!(asked.ids(source, &nest(&is_not(), " AND ")), odd());
    });
}

#[test]
fn many_conditions_side_by_side() {
    side_by_side(SESSIONS_WHERE);
}

#[test]
fn many_conditions_side_by_side_on_derived_rows() {
    side_by_side(DERIVED);
}

#[test]
fn many_conditions_negated_as_one() {
    negated(SESSIONS_WHERE);
}

#[test]
fn many_conditions_negated_as_one_on_derived_rows() {
    negated(DERIVED);
}

#[test]
fn many_conditions_nested_to_the_right() {
    nested(SESSIONS_WHERE, nested_right);
}

#[test]
fn many_conditions_nested_to_the_right_on_derived_rows() {
    nested(DERIVED, nested_right);
}

#[test]
fn many_conditions_nested_to_the_left() {
    nested(SESSIONS_WHERE, nested_left);
}

#[test]
fn many_conditions_nested_to_the_left_on_derived_rows() {
    nested(DERIVED, nested_left);
}

#[test]
fn many_values_of_one_field() {
    asked(|asked| {
        let values: Vec<String> = (0..CONDITIONS)
            .map(|n| format!("\"test:many-{}\"", named(n)))
            .collect();
        let listed = asked.ids(SESSIONS_WHERE, &format!("id:({})", values.join("|")));
        assert!(listed.is_superset(&even()));
    });
}

/// AND and OR inside each other add levels: `(a OR (true AND (b OR …)))`.
#[test]
fn a_hundred_alternations_of_and_and_or() {
    asked(|asked| {
        let is = is();
        let alternating = is[..100].iter().rfold(is[100].clone(), |inner, one| {
            format!("({one} OR (NOT id = \"test:none\" AND {inner}))")
        });
        assert_eq!(
            asked.ids(SESSIONS_WHERE, &alternating),
            asked.ids(SESSIONS_WHERE, &is[..=100].join(" OR ")),
        );
    });
}
