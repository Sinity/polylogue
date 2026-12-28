//! The ranking of a search brief's lists against one query that fuses all
//! the rows of all of them.
use super::super::search::lists::{List, OUTPUT, PROSE, Ranking, excluded, lists};
use super::*;

/// `asked` as the brief reads it, without the sessions it leaves out.
pub(super) fn lists_of(asked: &str, directory: Option<&str>) -> Vec<List> {
    let words: Vec<_> = asked.split(' ').map(str::to_owned).collect();
    lists(&words, directory, &excluded(&[]))
}

pub(super) fn context_of<'a, 'reader>(
    reader: &'a Reader<'reader>,
    context: &'a std::sync::Arc<polylogue_reading::operation::Context>,
) -> BriefContext<'a, 'reader> {
    BriefContext {
        reader,
        pending_deliveries: &[],
        coverage: None,
        delivery_id: None,
        context,
        ranking_identity: None,
        near: None,
        checks: None,
    }
}

/// The first 20 messages of the lists ranked together.
pub(super) fn ranked(brief: &BriefContext<'_, '_>, lists: &[List]) -> Vec<String> {
    let mut ranking = Ranking::default();
    assert!(ranking.read(brief, lists, None).unwrap().is_empty());
    let hits = ranking.ranked().into_iter().map(|hit| hit.message);
    hits.take(20).collect()
}

/// The first 20 messages of the one query: `union` over the lists, and
/// `fuse` with those of the directory, which rank the hits once more.
pub(super) fn fused(brief: &BriefContext<'_, '_>, lists: &[List]) -> Vec<String> {
    let mut query = lists[0].query().to_owned();
    for in_directory in [false, true] {
        for list in &lists[1..] {
            if list.in_directory == in_directory {
                let stage = if in_directory { "fuse" } else { "union" };
                query.push_str(&format!(" | {stage} ({})", list.query()));
            }
        }
    }
    let answer = crate::daemon::query::recall_page(
        brief.reader,
        crate::daemon::query::QueryRequest {
            page_size: Some(20),
            ..crate::daemon::query::QueryRequest::new(&query, brief.context.clone())
        },
    )
    .unwrap();
    let rows = answer.value.into_rows().unwrap().rows;
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

/// While no list has more hits than are ranked, both orders are one.
#[test]
fn the_lists_of_the_example_rank_as_one_query_over_them() {
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let pool = archive.reads();
    let reader = pool.reader().unwrap();
    let context = fixture_context(Timestamp::from_unix_ms(T0).unwrap());
    let brief = context_of(&reader, &context);
    let mut found = 0;
    for asked in [
        "morrow",
        "tests",
        "error",
        "chrono weekday",
        "cargo test",
        "parse dates",
        "changelog entry",
        "chrono strict mode",
        "parse weekday dates tomorrow",
        "docs error rubric tests cargo",
    ] {
        for directory in [None, Some("/home/op/morrow")] {
            let lists = lists_of(asked, directory);
            assert_eq!(lists[0].name, PROSE);
            assert_eq!(lists.last().unwrap().name, OUTPUT);
            let new = ranked(&brief, &lists);
            assert_eq!(new, fused(&brief, &lists), "{asked} in {directory:?}");
            found += new.len();
        }
    }
    assert!(found > 40, "{found} hits prove little");
}
