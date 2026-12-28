use super::*;
use crate::{
    Bindings,
    defaults::{self, DefaultId},
    plan::prepare,
    search::{SnippetIndex, SnippetTerms},
};

fn selection(text: &str) -> Selection {
    selection_with(text, &[])
}

fn bindings() -> Bindings {
    Bindings {
        origins: vec!["claude-code".into(), "codex".into()],
        ..Bindings::default()
    }
}

fn clock() -> crate::time::Clock {
    crate::time::Clock::new(
        jiff::Timestamp::from_millisecond(1_790_000_000_000).unwrap(),
        crate::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::constant(4, 0, 0, 0),
        )
        .unwrap(),
    )
}

fn options(fields: &[String]) -> crate::Options {
    crate::Options {
        fields: fields.to_vec(),
        ..crate::Options::fixture(clock(), bindings().origins)
    }
}

fn selection_with(text: &str, fields: &[String]) -> Selection {
    prepare(text, &bindings())
        .unwrap()
        .bound(&options(fields))
        .unwrap()
        .selection
        .unwrap()
}

fn error(text: &str) -> QueryError {
    prepare(text, &bindings())
        .unwrap()
        .bound(&options(&[]))
        .unwrap_err()
}

/// The filter's top-level conditions, written back as text and sorted, so
/// differently written queries compare by what they select.
fn conditions(selection: &Selection) -> Vec<String> {
    let catalog = Bindings::default().catalog();
    let mut conditions: Vec<String> = selection
        .top_level()
        .into_iter()
        .map(|condition| {
            let query = Query {
                source: Source::Unit {
                    unit: selection.unit.name().into(),
                    implicit: false,
                    condition: Some(condition),
                },
                transforms: vec![],
                attach: vec![],
            };
            query_language::format::format_query(&query, &catalog).unwrap()
        })
        .collect();
    conditions.sort();
    conditions
}

/// `A B`, `A | where B` and `(A) AND (B)` select the same rows: one filter,
/// the same defaults, no stage left.
#[test]
fn where_stages_after_the_source_join_its_filter() {
    let joined = selection("sessions where repo:morrow origin:codex");
    // Every transform before `stages_from` joined the filter.
    for (text, stages_from) in [
        ("sessions where repo:morrow | where origin:codex", 1),
        ("sessions where (repo:morrow) AND (origin:codex)", 0),
    ] {
        let other = selection(text);
        assert_eq!(conditions(&other), conditions(&joined), "{text}");
        assert_eq!(other.defaults, joined.defaults, "{text}");
        assert_eq!(other.stages_from, stages_from, "{text}");
    }
    assert_eq!(
        selection("sessions where repo:morrow | where origin:codex | sort by started").stages_from,
        1
    );
}

/// A where stage after `latest`, after an order condition, or before
/// `| matches` stays a stage, because the conjunction means something else.
#[test]
fn where_stages_that_change_meaning_stay_stages() {
    for text in [
        "sessions where latest | where origin:codex",
        "sessions where repo:morrow | where latest",
        "sessions where exists tool_calls(action:shell) | where origin:codex | matches",
    ] {
        assert_eq!(selection(text).stages_from, 0, "{text}");
    }
}

/// The selection's top-level conditions bind its defaults wherever they are
/// written: in the source, or in a where stage that is part of it. A where
/// stage after another stage filters that stage's rows and binds none.
#[test]
fn defaults_follow_every_condition_of_the_selection() {
    let all = defaults::declared(Unit::Sessions).to_vec();
    let shown_hidden = vec![DefaultId::LogicalSessions, DefaultId::NotStub];
    assert_eq!(selection("sessions").defaults.plain, all);
    assert_eq!(
        selection("sessions where hidden:true").defaults.plain,
        shown_hidden
    );
    assert_eq!(
        selection("sessions where repo:morrow | where hidden:true")
            .defaults
            .plain,
        shown_hidden
    );
    assert_eq!(
        selection("sessions | where repo:morrow | where hidden:true")
            .defaults
            .plain,
        shown_hidden
    );
    assert_eq!(
        selection("sessions where repo:morrow | limit 5 | where hidden:true")
            .defaults
            .plain,
        all
    );
}

/// `similar:` ranks rather than filters: it leaves the filter, and a row
/// unit without its own similarity ranks by its session's.
#[test]
fn similar_is_the_semantic_leg() {
    let ranked = selection("messages where similar:\"retry budget\" role:user");
    assert_eq!(
        ranked.semantic.as_ref().map(|s| (s.text.as_str(), s.unit)),
        Some(("retry budget", Unit::Messages))
    );
    assert_eq!(conditions(&ranked), ["messages where role:\"user\""]);
    let blocks = selection("blocks where similar:deploy");
    assert_eq!(blocks.semantic.map(|s| s.unit), Some(Unit::Messages));
    let calls = selection("tool_calls where similar:deploy");
    assert_eq!(calls.semantic.map(|s| s.unit), Some(Unit::Sessions));
    assert!(calls.written.is_empty());
    assert_eq!(calls.filter, None);
    // A second similar: stays in the filter for lowering to refuse.
    let twice = selection("sessions where similar:deploy similar:retry");
    assert_eq!(
        twice.semantic.as_ref().map(|s| s.text.as_str()),
        Some("deploy")
    );
    assert_eq!(twice.written.len(), 1);
    assert!(matches!(
        twice.conjuncts().as_slice(),
        [crate::filter::Filter::Field(crate::filter::FieldTest {
            field: crate::fields::FieldId::SessionsSimilar,
            ..
        })]
    ));
}

#[test]
fn quoted_prose_that_starts_like_a_reference_ranks_as_text() {
    let ranked = selection("sessions where similar:\"codex: rate limit exceeded\"");
    assert_eq!(
        ranked.semantic.as_ref().map(|s| s.text.as_str()),
        Some("codex: rate limit exceeded")
    );
}

#[test]
fn similar_expands_session_shorthand_and_refuses_other_reference_kinds() {
    assert_eq!(
        selection("sessions where similar:claude-code:abc")
            .semantic
            .unwrap()
            .text,
        "session:claude-code:abc"
    );
    assert_eq!(
        error("sessions where similar:repo:example").kind(),
        polylogue_model::Code::InvalidQuery
    );
}

/// The columns shown are a field selection beside the selection.
#[test]
fn shown_fields_sit_beside_the_selection() {
    let fields = vec!["id".to_owned(), "repo".to_owned()];
    let shown = selection_with("sessions where repo:morrow", &fields);
    assert_eq!(shown.field_selection, FieldSelection::Fields(fields));
    let plain = selection("sessions where repo:morrow");
    assert_eq!(plain.field_selection, FieldSelection::Default);
    assert_eq!(conditions(&shown), conditions(&plain));
    assert_eq!(shown.defaults, plain.defaults);
}

fn word(text: &str, index: SnippetIndex) -> SnippetTerms {
    SnippetTerms::Word {
        text: text.into(),
        index,
    }
}

#[test]
fn prose_words_rank_before_output_terms() {
    use SnippetIndex::*;
    let ranks = |text: &str| selection(text).search.rank;
    assert_eq!(ranks("sessions where output:panic retry"), Some(Prose));
    assert_eq!(ranks("sessions where output:panic"), Some(Output));
    assert_eq!(ranks("tool_calls where output:panic"), Some(Output));
    assert_eq!(ranks("documents where retry"), Some(Prose));
    assert_eq!(
        ranks("blocks where (retry backoff) output:panic"),
        Some(Prose)
    );
    // Thinking and substring terms filter without ranking; words under
    // OR or NOT do not rank either.
    assert_eq!(ranks("sessions where thinking:retry"), None);
    assert_eq!(ranks("annotations where retry"), None);
    assert_eq!(ranks("sessions where retry OR backoff"), None);
    assert_eq!(ranks("sessions where NOT retry"), None);
    assert_eq!(ranks("sessions where repo:polylogue"), None);
}

#[test]
fn snippet_terms_are_the_positive_words_by_index() {
    use SnippetIndex::*;
    assert_eq!(
        selection("sessions where retry -flaky output:panic | where \"back off\"")
            .search
            .terms,
        Some(SnippetTerms::All(
            vec![
                SnippetTerms::All(vec![word("panic", Output), word("retry", Prose)].into()),
                word("back off", Prose),
            ]
            .into()
        ))
    );
    assert_eq!(
        selection("messages where retry OR (backoff thinking:x) OR session:abc")
            .search
            .terms,
        Some(SnippetTerms::Any(
            vec![word("backoff", Prose), word("retry", Prose)].into()
        ))
    );
    // Words do not search tool calls; their output does.
    assert_eq!(
        selection("tool_calls where output:panic").search.terms,
        Some(word("panic", Output))
    );
    assert_eq!(selection("sessions where repo:x").search.terms, None);
}

#[test]
fn order_names_the_rankings_a_reader_sees() {
    let order = |text: &str| selection(text).order;
    assert_eq!(order("sessions where repo:x"), Order::Default);
    assert_eq!(
        order("sessions where retry"),
        Order::Ranked(Ranking::Relevance)
    );
    assert_eq!(
        order("sessions where similar:\"slow tests\""),
        Order::Ranked(Ranking::Similarity)
    );
    assert_eq!(
        order("messages where retry similar:\"slow tests\""),
        Order::Fused
    );
    // A row selection reads the ranked order; a sort, grouping or
    // aggregate replaces it first.
    assert_eq!(
        order("sessions where retry similar:\"x\" | limit 3"),
        Order::Fused
    );
    assert_eq!(
        order("sessions where retry similar:\"x\" | group by repo | first 1"),
        Order::Fused
    );
    assert_eq!(
        order("sessions where retry similar:\"x\" | sort by cost desc | limit 3"),
        Order::Sorted
    );
    assert_eq!(
        order("sessions where similar:\"x\" | group by repo"),
        Order::Sorted
    );
    assert_eq!(
        order("sessions where similar:\"x\" | agg count()"),
        Order::Sorted
    );
}

#[test]
fn stages_after_the_selection_split_at_the_first_relation() {
    let s = selection("sessions where repo:x | where retry | sort by cost | limit 2");
    assert_eq!((s.stages_from, s.relations_from), (1, Some(1)));
    let s = selection("sessions where repo:x | measure cost");
    assert_eq!(
        (s.stages_from, s.relations_from, s.measured),
        (0, None, true)
    );
    // A window changes the measured relation, while its input still includes hidden sessions.
    let s = selection("sessions where repo:x | limit 3 | measure cost");
    assert_eq!((s.relations_from, s.measured), (Some(0), true));
}

#[test]
fn related_requires_held_out_recall_before_ranking() {
    let refusal = error("sessions where related:session:claude-code:abc");
    assert_eq!(refusal.kind(), polylogue_model::Code::NotBuilt);
    assert!(refusal.to_string().contains("held-out recall at 10"));
}
