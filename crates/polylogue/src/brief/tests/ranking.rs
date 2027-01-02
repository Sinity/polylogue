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
            if list.directory.is_some() == in_directory {
                let stage = if in_directory { "fuse" } else { "union" };
                query.push_str(&format!(" | {stage} ({})", list.query()));
            }
        }
    }
    let answer = crate::daemon::query::candidate_page(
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

/// Only the weaker message was written by a person or belongs here.
/// It can fall outside the global prefix. Its directory was one of two
/// recorded, and its neighbour's directory just shares a string prefix.
#[test]
fn the_human_and_local_lists_keep_hits_beyond_the_global_cut() {
    let mut archive = WriterArchive::new();
    let words = "wombat burrow lamp";
    archive.write_session(
        session_of("test:away", None, Some("/work/sunset"), Some(T0)),
        (0..105)
            .map(|i| {
                said(
                    "test:away",
                    &format!("test:a{i:03}"),
                    Role::Assistant,
                    Some(T0 + i),
                    vec![text(words)],
                )
            })
            .collect(),
    );
    let mut local = session_of("test:near", None, Some("/work/sun/src"), Some(T0));
    local.offer_cwd("/elsewhere");
    archive.write_session(
        local,
        vec![said(
            "test:near",
            "test:prompt",
            Role::User,
            Some(T0 - 1),
            vec![text("wombat burrow lamp and several extra words")],
        )],
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let context = fixture_context(Timestamp::from_unix_ms(T0).unwrap());
    let brief = context_of(&reader, &context);
    for directory in [None, Some("/work/sun")] {
        // Global and one restriction, so the first place of each ties.
        // The global winner is newer.
        let lists = lists_of(words, directory);
        let mut ranking = Ranking::default();
        assert!(ranking.read(&brief, &lists[..2], None).unwrap().is_empty());
        assert!(ranking.cut);
        let ids: Vec<_> = ranking
            .ranked()
            .into_iter()
            .map(|hit| hit.message)
            .collect();
        assert_eq!(ids.len(), 101);
        assert_eq!(&ids[..2], ["test:a104", "test:prompt"]);
    }
}

/// A cursor can end immediately after the human list of an omitted
/// word. Every such prefix has the order of its own direct queries.
#[test]
fn complete_lists_keep_the_direct_order_and_spend_less_work() {
    use polylogue_store::read::limit::ReadLimit;
    let mut archive = WriterArchive::new();
    for (name, dir, role, words) in [
        (
            "away",
            "/work/sunset",
            Role::Assistant,
            "wombat burrow lamp den",
        ),
        ("human", "/work/sun", Role::User, "wombat burrow lamp"),
        (
            "other",
            "/work/sun/src",
            Role::Assistant,
            "wombat burrow den",
        ),
    ] {
        let session = format!("test:{name}");
        archive.write_session(
            session_of(&session, None, Some(dir), Some(T0)),
            vec![said(
                &session,
                &format!("test:m-{name}"),
                role,
                Some(T0),
                vec![text(words)],
            )],
        );
    }
    let pool = archive.reads().unwrap();
    let context = fixture_context(Timestamp::from_unix_ms(T0).unwrap());
    let lists = lists_of("wombat burrow lamp den", Some("/work/sun"));
    let measure = |separate: bool| {
        let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
        limit.scope(|| {
            let reader = pool.reader().unwrap();
            let brief = context_of(&reader, &context);
            if separate {
                for list in &lists {
                    crate::daemon::query::candidate_page(
                        &reader,
                        crate::daemon::query::QueryRequest {
                            page_size: Some(super::super::search::lists::BEST_OF_EACH as u64),
                            ..crate::daemon::query::QueryRequest::new(list.query(), context.clone())
                        },
                    )
                    .unwrap();
                }
            } else {
                assert_eq!(ranked(&brief, &lists).len(), 3);
            }
        });
        limit.statement_steps()
    };
    let direct = measure(true);
    let shared = measure(false);
    assert!(
        shared < direct,
        "{shared} steps sharing rankings against {direct} independently"
    );
    let reader = pool.reader().unwrap();
    let brief = context_of(&reader, &context);
    for end in 1..=lists.len() {
        let prefix = &lists[..end];
        assert_eq!(ranked(&brief, prefix), fused(&brief, prefix), "{end} lists");
    }
}

#[test]
fn output_passages_reuse_the_ranked_block_after_fusion() {
    use polylogue_store::read::limit::ReadLimit;
    let mut archive = WriterArchive::new();
    archive.write_session(
        session_of("test:away", None, Some("/work/sunset"), Some(T0)),
        (0..48)
            .map(|i| {
                let id = format!("test:item-{i}");
                let other = format!("test:other-{i}");
                let blocks = vec![
                    text("needle thread"),
                    shell_block(&id, "true"),
                    result_block(
                        &id,
                        ToolOutcome::Ok,
                        &format!("needle thread id{i} {}", "more ".repeat(60)),
                    ),
                    shell_block(&other, "true"),
                    result_block(
                        &other,
                        ToolOutcome::Ok,
                        &format!("needle thread short id{i}"),
                    ),
                ];
                said("test:away", &id, Role::Assistant, Some(T0 + i), blocks)
            })
            .collect(),
    );
    let pool = archive.reads().unwrap();
    let context = fixture_context(Timestamp::from_unix_ms(T0).unwrap());
    let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        let brief = context_of(&reader, &context);
        let mut ranking = Ranking::default();
        let lists = lists_of("needle thread", Some("/work/sunset"));
        assert!(ranking.read(&brief, &lists, None).unwrap().is_empty());
        let hits = ranking.ranked();
        assert_eq!(hits.len(), 48);
        let words = ["needle".into(), "thread".into()];
        let read = |reuse: bool| {
            let messages: Vec<_> = hits
                .iter()
                .take(20)
                .map(|h| (h.message.as_str(), reuse.then(|| h.output_block.unwrap())))
                .collect();
            let before = limit.statement_steps();
            let cut = reader.output_snippets(&words, &messages).unwrap();
            (cut, limit.statement_steps() - before)
        };
        let (expected, old) = read(false);
        let (actual, new) = read(true);
        assert_eq!(actual.len(), 20);
        assert_eq!(actual, expected);
        eprintln!("Output excerpt steps {old} -> {new}");
        assert!(new < old);
    });
}
