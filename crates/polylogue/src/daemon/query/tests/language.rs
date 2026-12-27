//! What query texts mean: which rows, columns, notes and outcome each one
//! gives through the daemon's own query handler, over the ingested Morrow archive, individual writer scenarios and homes the real engine reads. Expected values come from those
//! inputs and the docs, never from the handler's own assembly.

mod agent_input;
mod combine;
mod composition;
mod counts;
mod day;
mod generated;
mod input_events;
mod live;
mod logical_sessions;
mod metadata;
mod morrow;
mod references;
mod reported_timing;
mod rows;
mod sequences;
mod shared_cases;
mod titles;
mod unknowns;
mod upstream;

use crate::test_daemon::archives::*;
use polylogue_model::{
    Block, ErrorReason, LinkKind, Message, PromptKind, Role, Session, SessionKind, ToolAction,
    ToolOutcome,
};
use polylogue_store::Reader;
use query_language::time::{Clock, DaySetting};
use serde_json::{Value, json};

pub(super) use super::{Failure, QueryRequest, ask, fixture_context, q, run, run_q};

/// `now` (ms) in `zone`, whose logical day starts `start_minutes` after
/// midnight.
pub fn clock(now: i64, zone: &str, start_minutes: u16) -> Clock {
    Clock::new(
        jiff::Timestamp::from_millisecond(now).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get(zone).unwrap(),
            jiff::civil::Time::constant(
                (start_minutes / 60) as i8,
                (start_minutes % 60) as i8,
                0,
                0,
            ),
        )
        .unwrap(),
    )
}

/// Every row of `request`, read page by page through each page's `next`
/// cursor, and the count every page carries.
pub fn every_page(reader: &Reader<'_>, request: QueryRequest<'_>) -> (Vec<Value>, Value) {
    let mut rows = Vec::new();
    let mut cursor: Option<String> = None;
    let mut count = None;
    loop {
        let page = run(
            reader,
            QueryRequest {
                cursor: cursor.as_deref(),
                ..request.clone()
            },
        )
        .unwrap_or_else(|f| panic!("{}: {} {}", request.text, f.code(), f.message));
        match &count {
            None => count = Some(page["count"].clone()),
            // A continuation states the first page's count.
            Some(count) => assert_eq!(&page["count"], count, "{}", request.text),
        }
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        match page["next"].as_str() {
            Some(next) => cursor = Some(next.to_owned()),
            None => break,
        }
    }
    (rows, count.expect("a first page"))
}

/// Writes the saved query `name` of `text` into `archive`, compiled against
/// the definitions already saved there.
pub fn save_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.saved_query(name, &plan);
}

/// The saved query `name` of `text` as another archive wrote it, restored
/// beside any definition of the same name written here.
pub fn save_restored_definition(archive: &WriterArchive, name: &str, text: &str) {
    let plan = definition(archive, text);
    archive.restore_saved_query(name, &plan);
}

fn definition(archive: &WriterArchive, text: &str) -> polylogue_query::plan::Plan {
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let options = crate::daemon::query::execution_options(&reader, &ask(text), 7).unwrap();
    reader.prepare_query_plan(text, &options).unwrap()
}

pub(super) fn morrow_cases(archive: &WriterArchive, pool: &polylogue_store::ReadPool) {
    morrow::morrow_query_meaning(pool);
    agent_input::every_agent_string_gets_rows_or_a_corrected_query(archive);
    combine::set_stages_select_what_their_conditions_would(archive);
    combine::set_stages_refuse_what_does_not_combine(archive);
    combine::a_union_of_ranked_rows_fuses_their_orders(archive);
    combine::counted_conditions_count_related_rows(archive);
    combine::in_compares_with_the_values_a_query_groups_by(archive);
    composition::in_ignores_unknown_group_values_and_keeps_unknown_left_values_unknown(archive);
    composition::a_scoped_query_keeps_the_session_selection_and_discards_its_ranking(archive);
    composition::membership_refuses_group_values_of_another_type(archive);
    generated::query_values_never_become_statements(archive);
    metadata::selected_money_field_keeps_the_declared_dollar_unit(archive);
    references::an_annotation_reference_names_the_current_revision_or_one_revision(archive);
    rows::matches_return_the_rows_that_matched(archive);
    rows::text_search_ranks_and_cuts_snippets(archive);
    rows::tool_calls_and_blocks_are_named_by_their_own_references(archive);
    rows::id_condition_finds_subagent_or_names_filter(archive);
    rows::prose_words_rank_a_query_that_also_searches_output(archive);
    rows::attached_rows_follow_each_session(archive);
    rows::attached_rows_repeat_with_a_repeated_parent(archive);
    rows::a_column_named_like_an_attached_list_is_refused(archive);
    rows::attachment_windows_apply_per_parent_across_the_page(archive);
    unknowns::similar_with_the_provider_down_answers_unranked_and_incomplete(archive);
}
