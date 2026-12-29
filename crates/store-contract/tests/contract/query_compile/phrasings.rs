//! One question in several spellings lowers to one plan, so its cost never
//! depends on how it was worded.

use super::*;

/// The statements of `text`, parentheses aside, and its parameters as a
/// set: the words a snippet marks are bound in the order they were written.
fn plan(text: &str, options: &Options) -> (String, Vec<String>) {
    let program = compile(text, options).unwrap_or_else(|e| panic!("{text}: {e}"));
    let mut params: Vec<String> = program
        .params
        .iter()
        .map(|param| format!("{param:?}"))
        .collect();
    params.sort();
    (statements(&program).replace(['(', ')'], ""), params)
}

/// Every spelling in `spellings` has the plan of the first.
fn one_plan(spellings: &[&str]) {
    let options = opts();
    let first = plan(spellings[0], &options);
    for other in &spellings[1..] {
        assert_eq!(plan(other, &options), first, "{} / {other}", spellings[0]);
    }
}

/// Terms of one full-text index joined by AND are one search of it,
/// in any order, grouping or stage.
#[test]
fn full_text_terms_of_a_conjunction_are_one_search_however_written() {
    one_plan(&[
        "messages where output:needle output:common",
        "messages where output:common output:needle",
        "messages where output:needle AND output:common",
        "messages where (output:needle) (output:common)",
        "messages where output:needle (output:common)",
        "messages where output:needle | where output:common",
    ]);
    one_plan(&[
        "sessions where output:needle output:common thinking:plan thinking:next",
        "sessions where thinking:next output:common (thinking:plan output:needle)",
        "sessions where output:common thinking:plan | where output:needle thinking:next",
    ]);
    one_plan(&[
        "messages where needle common",
        "messages where common needle",
        "messages where needle (common)",
        "messages where common | where needle",
    ]);
    // Each index is searched once: two words and two output terms are two
    // match expressions, not four.
    let program = c("messages where needle common output:left output:right");
    let matches: std::collections::BTreeSet<&str> = program
        .params
        .iter()
        .filter_map(|param| match param {
            SqlValue::Text(text) if text.contains(" AND ") => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        matches.into_iter().collect::<Vec<_>>(),
        ["(\"common\" AND \"needle\")", "(\"left\" AND \"right\")"]
    );
}

/// A word search narrowed by other conditions has one plan whatever the
/// order of its conditions, and whether the unit is written or implied.
#[test]
fn a_narrowed_word_search_is_one_plan_however_written() {
    one_plan(&[
        "sessions where origin:codex needle since:2026-10-01",
        "sessions where needle since:2026-10-01 origin:codex",
        "sessions where since:2026-10-01 (origin:codex needle)",
        "sessions where since:2026-10-01 origin:codex | where needle",
        "origin:codex needle since:2026-10-01",
    ]);
}

/// Cuts and sorts by the unit's own order are one way of reading the
/// selection, however many stages spell them.
#[test]
fn a_cut_of_the_selection_is_one_plan_however_written() {
    one_plan(&[
        "messages where role:user | limit 3",
        "messages where role:user | first 3",
        "messages where role:user | limit 9 | limit 3",
        "messages where role:user | offset 0 | limit 3",
        "messages where role:user | sort by at | limit 3",
        "messages where role:user | sort by id | sort by at | limit 3",
        "messages | where role:user | limit 3",
    ]);
    one_plan(&[
        "messages where role:user | limit 3 | fields id, at",
        "messages where role:user | fields id, at | limit 3",
        "messages where role:user | sort by at | fields id, at | first 3",
    ]);
    one_plan(&[
        "messages where role:user | offset 2 | limit 3",
        "messages where role:user | limit 5 | offset 2",
    ]);
    one_plan(&[
        "sessions where origin:codex | limit 2",
        "sessions where origin:codex origin:codex | limit 2",
        "origin:codex | where origin:codex | sort by id | sort by last_active desc | first 2",
        "sessions where origin:codex | sort by last_active desc | limit 2",
        "origin:codex | first 2",
    ]);
    // Either direction of the unit's order, for units ordered by a time.
    for (unit, time) in [("events", "at"), ("tool_calls", "at"), ("messages", "at")] {
        one_plan(&[
            &format!("{unit} | sort by {time} desc | limit 5"),
            &format!("{unit} | sort by {time} desc | first 5"),
            &format!("{unit} | sort by {time} desc | limit 7 | limit 5"),
        ]);
    }
}

/// A condition that sets aside a default does so wherever the selection
/// states it: in the source or in a `where` stage that is part of it.
#[test]
fn defaults_follow_the_conditions_of_a_where_stage() {
    one_plan(&[
        "sessions where parent:codex:0000002a-0000-4000-8000-000000000000",
        "sessions | where parent:codex:0000002a-0000-4000-8000-000000000000",
    ]);
    one_plan(&[
        "sessions where kind:subagent",
        "sessions | where kind:subagent",
    ]);
}

/// `since:` on tool calls is one plan whatever the outcome asked for and
/// however the conditions are ordered or staged.
#[test]
fn a_bounded_tool_call_question_is_one_plan_however_written() {
    one_plan(&[
        "tool_calls where outcome:error since:2026-10-01",
        "tool_calls where since:2026-10-01 outcome:error",
        "tool_calls | where since:2026-10-01 | where outcome:error",
    ]);
    one_plan(&[
        "tool_calls where tool:Bash command:\"cargo xtask\" outcome:error since:2026-10-01",
        "tool_calls where outcome:error since:2026-10-01 command:\"cargo xtask\" tool:Bash",
    ]);
    one_plan(&[
        "tool_calls where outcome:error since:2026-10-01 | group by tool | count",
        "tool_calls where since:2026-10-01 outcome:error | group by tool | agg count()",
    ]);
}

/// A count a session summary holds is one plan in every spelling.
#[test]
fn a_count_a_summary_holds_is_one_plan_however_written() {
    one_plan(&[
        "tool_calls where outcome:error | group by tool | count",
        "tool_calls | where outcome:error | group by tool | agg count()",
        "tool_calls where (outcome:error) | group by tool | count",
        "tool_calls where outcome:error | fields tool | group by tool | count",
        "tool_calls where outcome:error | sort by at | group by tool | count",
    ]);
    one_plan(&[
        "tool_calls where outcome:error session.repo:east | group by tool, session.repo | count",
        "tool_calls where session.repo:east outcome:error | group by tool, session.repo | count",
        "tool_calls | where session.repo:east | where outcome:error | group by tool, session.repo | agg count()",
    ]);
}
