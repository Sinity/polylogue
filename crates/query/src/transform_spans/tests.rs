use super::*;
use crate::{Bindings, plan::prepare};

fn plan(text: &str) -> crate::plan::Plan {
    let bindings = Bindings {
        origins: vec!["claude-code".into(), "codex".into()],
        ..Bindings::default()
    };
    prepare(text, &bindings, |_| Ok(())).unwrap()
}

/// Each stage of `text` after its selection: its transform indexes and kind.
fn shapes(text: &str) -> Vec<(Range<usize>, TransformSpanKind)> {
    let plan = plan(text);
    stages(&plan.expanded_query().query().transforms, 0)
        .unwrap()
        .into_iter()
        .map(|stage| (stage.transforms, stage.kind))
        .collect()
}

#[test]
fn a_grouping_and_the_row_selection_or_aggregate_after_it_are_one_stage() {
    use TransformSpanKind::*;
    for (text, expected) in [
        (
            "sessions | group by origin | first 1",
            vec![(0..2, PerGroup)],
        ),
        ("sessions | group by origin | count", vec![(0..2, PerGroup)]),
        (
            "sessions | group by origin | agg count() | limit 1",
            vec![(0..2, PerGroup), (2..3, Rows)],
        ),
        // A grouping read by anything else is a stage of its own, and so
        // is a row selection after it.
        (
            "sessions | group by origin | sort by count | first 1",
            vec![(0..1, Rows), (1..2, Rows), (2..3, Rows)],
        ),
        (
            "sessions | group by origin | group by count | first 1",
            vec![(0..1, Rows), (1..3, PerGroup)],
        ),
    ] {
        assert_eq!(shapes(text), expected, "{text}");
    }
}

#[test]
fn consecutive_unions_and_fuses_are_one_fusion() {
    use TransformSpanKind::*;
    for (text, expected) in [
        (
            "sessions where origin:codex | union (sessions where origin:claude-code) | fuse (sessions where \"tests\") | limit 2",
            vec![(0..2, Fusion), (2..3, Rows)],
        ),
        (
            "sessions | union (sessions where origin:codex) | limit 2 | union (sessions where origin:claude-code)",
            vec![(0..1, Fusion), (1..2, Rows), (2..3, Fusion)],
        ),
        // Intersect and except restrict membership one operand at a time.
        (
            "sessions | intersect (sessions where origin:codex) | except (sessions where origin:claude-code)",
            vec![(0..1, Rows), (1..2, Rows)],
        ),
    ] {
        assert_eq!(shapes(text), expected, "{text}");
    }
}

#[test]
fn selection_holds_the_stages_after_its_filters() {
    let plan = plan("sessions where repo:morrow | where origin:codex | group by origin | first 1");
    let clock = crate::time::Clock::new(
        jiff::Timestamp::from_millisecond(1_790_000_000_000).unwrap(),
        crate::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::constant(4, 0, 0, 0),
        )
        .unwrap(),
    );
    let selection = plan
        .bound(&crate::Options::fixture(clock, vec![]))
        .unwrap()
        .selection
        .unwrap();
    assert_eq!(
        selection.stages,
        vec![TransformSpan {
            transforms: 1..3,
            kind: TransformSpanKind::PerGroup
        }]
    );
}

#[test]
fn measure_stage_refusals_point_at_the_written_text() {
    let text = "sessions | measure cost | limit 1";
    let error = prepare(
        text,
        &Bindings {
            origins: vec!["claude-code".into()],
            ..Bindings::default()
        },
        |_| Ok(()),
    )
    .unwrap_err();
    let QueryError::Invalid { message, position } = error else {
        panic!("{error:?}");
    };
    assert_eq!(message, "`| measure WHAT` is the last transform");
    assert_eq!(position, 26);
    assert_eq!(&text[position..], "limit 1");
}

#[test]
fn a_measure_ends_the_query() {
    assert_eq!(
        shapes("sessions | limit 3 | measure cost"),
        vec![
            (0..1, TransformSpanKind::Rows),
            (1..2, TransformSpanKind::Rows)
        ]
    );
}
