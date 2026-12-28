//! More conditions than SQLite nests expressions (1,000 levels) give what
//! the same conditions give when they are asked a few at a time.
use super::*;
use crate::fixture::writer::many_sessions;
use std::collections::BTreeSet;

const SESSIONS: usize = 60;
const CONDITIONS: usize = 1_200;
/// Conditions asked in one query to find the expected answer.
const FEW: usize = 8;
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

#[test]
fn many_conditions_answer_as_a_few_at_a_time_do() {
    let mut fixture = WriterArchive::new();
    fixture.write_many(many_sessions(
        "/synthetic",
        SESSIONS,
        2,
        0,
        1_780_000_000_000,
    ));
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = None;
    let asked = Asked {
        reader: pool.reader().unwrap(),
        options,
    };
    // Every second session is named, the last ones by the conditions in
    // the middle and at the end of the chain.
    let named = |n: usize| match n {
        0..10 => 2 * n,
        600..610 => 20 + 2 * (n - 600),
        1190..1200 => 40 + 2 * (n - 1190),
        _ => SESSIONS + n,
    };
    let is: Vec<String> = (0..CONDITIONS)
        .map(|n| format!("id = \"test:many-{}\"", named(n)))
        .collect();
    let is_not: Vec<String> = is.iter().map(|one| format!("NOT {one}")).collect();
    let every: Ids = (0..SESSIONS).map(|n| format!("test:many-{n}")).collect();
    let even: Ids = (0..SESSIONS)
        .step_by(2)
        .map(|n| format!("test:many-{n}"))
        .collect();
    let odd: Ids = every.difference(&even).cloned().collect();

    for source in ["sessions where", DERIVED] {
        let any = asked.in_groups(source, &is, " OR ", |a, b| a.union(&b).cloned().collect());
        let all = asked.in_groups(source, &is_not, " AND ", |a, b| {
            a.intersection(&b).cloned().collect()
        });
        assert_eq!((&any, &all), (&even, &odd), "{source}");
        for (shape, condition, expected) in [
            ("any", is.join(" OR "), &any),
            ("any, nested right", nested_right(&is, " OR "), &any),
            ("any, nested left", nested_left(&is, " OR "), &any),
            ("not any", format!("NOT ({})", is.join(" OR ")), &all),
            ("all", is_not.join(" AND "), &all),
            ("all, nested right", nested_right(&is_not, " AND "), &all),
            ("all, nested left", nested_left(&is_not, " AND "), &all),
            ("not all", format!("NOT ({})", is_not.join(" AND ")), &any),
        ] {
            // Seen if a shape ends the process.
            println!("{source}: {shape}");
            assert_eq!(
                &asked.ids(source, &condition),
                expected,
                "{source}: {shape}"
            );
        }
    }

    let values: Vec<String> = (0..CONDITIONS)
        .map(|n| format!("\"test:many-{}\"", named(n)))
        .collect();
    let listed = asked.ids("sessions where", &format!("id:({})", values.join("|")));
    assert!(listed.is_superset(&even), "a list of values");

    // AND and OR inside each other add levels: `(a OR (true AND (b OR …)))`.
    let alternating = is[..100].iter().rfold(is[100].clone(), |inner, one| {
        format!("({one} OR (NOT id = \"test:none\" AND {inner}))")
    });
    assert_eq!(
        asked.ids("sessions where", &alternating),
        asked.ids("sessions where", &is[..=100].join(" OR ")),
        "alternating"
    );
}
