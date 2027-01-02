use super::*;
use crate::fixture::writer::{event, link, shell_block};
use polylogue_model::{LinkKind, PromptKind};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

// The original downward-subtree query is an independent membership/rank oracle.
fn downward() -> String {
    format!(
        "WITH hits AS MATERIALIZED ({}) {DOWNWARD}",
        crate::search::prose_hits(
            crate::search::prose::Kind::Text,
            "'\"' || ?1 || '\"'",
            "",
            true,
            None
        )
    )
}

const DOWNWARD: &str = "SELECT id,rank FROM (
    SELECT s.id,s.last_active_at,(SELECT min(h.rank) FROM hits h
      JOIN block b ON b.pk=h.block JOIN message m ON m.pk=b.message_pk
      WHERE b.kind='text' AND (m.written_by IN ('human','model','unknown') OR m.prompt_kind='compaction_summary')
        AND m.duplicate_of IS NULL AND coalesce(m.on_active_path,1)=1
        AND m.session_pk IN (WITH RECURSIVE tree(pk) AS (
          SELECT s.pk UNION SELECT child.pk FROM session_link l
          JOIN session parent ON parent.id=l.parent_id JOIN tree ON tree.pk=parent.pk
          JOIN session child ON child.id=l.child_id
          WHERE l.kind IN ('spawn','fork','continuation','resume')
        ) SELECT pk FROM tree)) AS rank
    FROM session s WHERE s.origin='test' AND s.kind='main'
) WHERE rank IS NOT NULL ORDER BY rank,last_active_at DESC,id";

fn session_of(id: &str, kind: SessionKind) -> Session {
    Session::new(SessionId::parse(id).unwrap(), kind)
}

/// A message `id` of `session` (full IDs) by `role` holding `text`, at
/// `at` ms or untimed.
fn said(session: &str, id: &str, role: Role, at: Option<i64>, text: &str) -> Message {
    let mut m = message_in(
        session,
        id,
        role,
        at.unwrap_or(0),
        vec![Block::Text { text: text.into() }],
    );
    if at.is_none() {
        m.at = None;
        m.at_quality = polylogue_model::TimeQuality::Unknown;
        m.at_precision = None;
    }
    m
}

/// Sessions `test:many-<n>` (n from 0) working in
/// `<prefix>/d<n mod 97>/w<n mod 13>`, the highest numbers the newest: the
/// last at `last` ms, each earlier one a minute before the next. Session
/// `n` holds what `messages(session, n, at)` gives. All are written as new
/// inputs in one commit.
fn many_sessions(
    fixture: &mut WriterArchive,
    prefix: &str,
    count: usize,
    last: i64,
    messages: impl Fn(&str, usize, i64) -> Vec<Message>,
) {
    let sessions = (0..count)
        .map(|n| {
            let id = format!("test:many-{n}");
            let mut session = session_of(&id, SessionKind::Main);
            session.offer_cwd(&format!("{prefix}/d{}/w{}", n % 97, n % 13));
            let at = last - 60_000 * i64::try_from(count - 1 - n).unwrap();
            let messages = messages(&id, n, at);
            (session, messages)
        })
        .collect();
    fixture.write_many(sessions);
}

/// One model answer with no text, as unrelated history.
fn silent_answer(session: &str, _: usize, at: i64) -> Vec<Message> {
    vec![message_in(
        session,
        &format!("{session}-0"),
        Role::Assistant,
        at,
        vec![],
    )]
}

fn archive(unrelated: usize, cycle: bool) -> WriterArchive {
    let mut fixture = WriterArchive::new();
    let mut harness = said(
        "test:harness-only",
        "test:harness-only-hit",
        Role::User,
        Some(1000),
        "needle",
    );
    harness.prompt_kind = Some(PromptKind::Harness);
    for (id, kind, messages) in [
        ("root-a", SessionKind::Main, vec![]),
        (
            "root-b",
            SessionKind::Main,
            vec![said(
                "test:root-b",
                "test:own-hit",
                Role::Assistant,
                Some(1000),
                "a longer plain report with one needle",
            )],
        ),
        ("leaf", SessionKind::Subagent, vec![]),
        (
            "deep",
            SessionKind::Subagent,
            vec![said(
                "test:deep",
                "test:deep-hit",
                Role::User,
                Some(1000),
                "needle needle",
            )],
        ),
        (
            "inactive-only",
            SessionKind::Main,
            vec![
                said(
                    "test:inactive-only",
                    "test:inactive-only-hit",
                    Role::User,
                    Some(1000),
                    "needle",
                ),
                said(
                    "test:inactive-only",
                    "test:inactive-only-leaf",
                    Role::User,
                    Some(1000),
                    "elsewhere",
                ),
            ],
        ),
        ("harness-only", SessionKind::Main, vec![harness]),
    ] {
        let session = format!("test:{id}");
        match id {
            "root-a" => fixture
                .links
                .push(link(LinkKind::Spawn, "test:root-a", "test:leaf")),
            "leaf" => fixture
                .links
                .push(link(LinkKind::Spawn, "test:leaf", "test:deep")),
            // Search reachability is bounded even when stated source links
            // cycle. This test reads query rows, independently of
            // transcript layout indexes.
            "deep" if cycle => fixture
                .links
                .push(link(LinkKind::Spawn, "test:deep", "test:leaf")),
            // The only needle of `inactive-only` lies on a branch its active
            // leaf does not reach.
            "inactive-only" => fixture.events.push(event(
                &session,
                "active_leaf",
                1000,
                Some("test:inactive-only-leaf"),
            )),
            _ => {}
        }
        // Every session holds a message, so each has a transcript.
        let messages = if messages.is_empty() {
            silent_answer(&session, 0, 1000)
        } else {
            messages
        };
        fixture.write_session(session_of(&session, kind), messages);
    }
    many_sessions(
        &mut fixture,
        "/home/op/unrelated",
        unrelated,
        1000,
        silent_answer,
    );
    fixture
}

/// Gathers the planner's statistics, as the daemon's catch-up does.
fn analyze(fixture: &WriterArchive) {
    crate::archive::open_write(&fixture.archive.index_db(), 1024)
        .unwrap()
        .execute_batch("ANALYZE")
        .unwrap();
}

/// The work over the larger archive is at most the smaller's plus
/// `1/slack` of it, while the reference plan's work grows more than
/// `grows` times: the plan's cost does not follow the archive.
fn assert_flat(what: &str, small: (u64, u64), large: (u64, u64), slack: u64, grows: u64) {
    assert!(
        large.0 <= small.0 + small.0 / slack,
        "{what}: {} steps became {}",
        small.0,
        large.0
    );
    assert!(
        large.1 > small.1 * grows,
        "{what}: the reference plan went from {} to only {} steps",
        small.1,
        large.1
    );
}

fn options_for_search() -> crate::query::Options {
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = None;
    options
}

fn result(rows: &[Value]) -> Vec<(String, f64)> {
    rows.iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap().to_owned(),
                row["rank"].as_f64().unwrap(),
            )
        })
        .collect()
}

#[test]
fn tool_call_output_excludes_non_matching_calls() {
    let mut fixture = WriterArchive::new();
    let mut calls = crate::fixture::writer::bash("rank", 1, 1, "true", true, "needle");
    calls.extend(crate::fixture::writer::bash(
        "rank",
        2,
        3,
        "false",
        false,
        "unrelated",
    ));
    fixture.write("rank", calls);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options_for_search();
    options.fields = vec!["message".into()];
    let program = crate::query::compile("tool_calls where output:needle", &options).unwrap();
    let rows = pages(&reader, &program);
    assert_eq!(rows.len(), 1);
    assert_eq!(reader.query_count(&program).unwrap(), Some((1, 0)));
    assert_eq!(
        reader.query_keys(&program).unwrap(),
        [rows[0]["_pk"].as_i64().unwrap()]
    );
}

/// A page starts from the calls an index names while they are few, and
/// tests each call in the page's order when they are many. Both give the
/// same calls in the same order, and the count and members agree.
#[test]
fn few_and_many_calls_holding_a_command_are_listed_alike() {
    use crate::fixture::writer::bash;
    let mut fixture = WriterArchive::new();
    let calls = (0..5000)
        .flat_map(|n| {
            let command = format!("cargo {} {n}", if n % 1000 == 0 { "bench" } else { "test" });
            bash("many", n, i64::from(n) * 2, &command, true, "ok")
        })
        .collect();
    fixture.write("many", calls);
    analyze(&fixture);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options_for_search();
    options.page_size = Some(2);
    options.fields = vec!["command".into()];
    let bench = |n: u32| format!("cargo bench {n}");
    for (query, count, first) in [
        ("tool_calls where command:bench", 5, [bench(0), bench(1000)]),
        (
            "tool_calls where command:cargo",
            5000,
            [bench(0), "cargo test 1".into()],
        ),
        (
            "tool_calls where command:cargo command:bench",
            5,
            [bench(0), bench(1000)],
        ),
    ] {
        let program = crate::query::compile(query, &options).unwrap();
        assert!(!program.statements.candidates.is_empty(), "{query}");
        let (page, steps) = counted(&reader, || reader.query_page(&program, None).unwrap());
        if count == 5000 {
            // The common case probes a bounded prefix. Do not materialize
            // all matches just to read the first two calls.
            assert!(steps < 25_000, "{steps} steps for {query}");
        }
        let shown: Vec<_> = page.rows.iter().map(|row| row["command"].clone()).collect();
        assert_eq!(shown, first, "{query}");
        assert_eq!(
            reader.query_count(&program).unwrap(),
            Some((count, 0)),
            "{query}"
        );
        assert_eq!(
            reader.query_keys(&program).unwrap().len() as u64,
            count,
            "{query}"
        );
    }
    // Whichever small conjunct drives the page, the cut applies after
    // all conditions. A second page and a backwards page stay in the cut.
    for filters in [
        "command:bench command:cargo",
        "command:cargo command:bench",
        "command:bench command:bench",
    ] {
        let query = format!("tool_calls where {filters} | offset 1 | limit 3");
        let mut program = crate::query::compile(&query, &options).unwrap();
        let rows = pages(&reader, &program);
        assert_eq!(
            rows.iter()
                .map(|row| row["command"].clone())
                .collect::<Vec<_>>(),
            [bench(1000), bench(2000), bench(3000)]
        );
        let before = program
            .order
            .iter()
            .map(|key| rows[2][&key.column].clone())
            .collect::<Vec<_>>();
        let back = reader.query_page_before(&program, &before).unwrap();
        assert_eq!(back.rows, rows[..2]);
        assert_eq!(reader.query_count(&program).unwrap(), Some((3, 0)));
        assert_eq!(reader.query_keys(&program).unwrap().len(), 3);
        program.statements.candidates.clear();
        assert_eq!(rows, pages(&reader, &program));
    }
    // An explicit count has no page boundary. It can use the same
    // unordered population as a page's optional exact total.
    for (phrase, expected) in [
        (r#""cargo test""#, 4995),
        (r#""cargo bench""#, 5),
        (r#""test cargo""#, 0),
        ("(cargo|test|bench)", 5000),
    ] {
        let selection = format!("tool_calls where command:{phrase}");
        let program = crate::query::compile(&selection, &options).unwrap();
        let measure = |sql: &str| {
            let pool = crate::ReadPool::open(&fixture.archive).unwrap();
            let read = pool.reader().unwrap();
            read.take_page_reads().unwrap();
            let ((n, _), work) =
                counted(&read, || read.query_counts(sql, &program.params).unwrap());
            assert_eq!(n, expected);
            (work, read.take_page_reads().unwrap())
        };
        let count = program.statements.count(false);
        let direct_plan = measure(&count);
        let posted = &program.statements.candidates[0].named;
        let materialized = measure(&count.replace(
            posted,
            &format!("WITH hits(id) AS MATERIALIZED ({posted}) SELECT id AS rowid FROM hits"),
        ));
        let joined = measure(&format!(
            "SELECT count(*),0 FROM ({})",
            program.statements.members(false)
        ));
        eprintln!(
            "{phrase}: count steps/pages {direct_plan:?}, materialized {materialized:?}, joined {joined:?}"
        );
        if expected > 1000 {
            assert!(direct_plan.0 < materialized.0);
            assert!(direct_plan.1 < joined.1);
        }
        let (total, direct) = counted(&reader, || reader.query_count(&program).unwrap());
        assert_eq!(total, Some((expected, 0)));
        let run = |stage: &str| {
            let query = format!("{selection} {stage} | count");
            counted(&reader, || {
                group_rows(&reader, &query)[0]["count"].as_u64().unwrap()
            })
        };
        let (actual, steps) = run("");
        assert_eq!(actual, expected);
        let (limited, ordered) = run("| limit 5000");
        assert_eq!(limited, expected);
        eprintln!("{phrase}: count {steps} steps, page total {direct}, ordered {ordered}");
        // Both count surfaces must beat materializing the common posting
        // list. A fixed difference between them also measures unrelated
        // setup on the first execution of a new statement.
        if expected > 1000 {
            assert!(direct < materialized.0 && steps < materialized.0);
            assert!(steps < ordered);
        }
        assert_eq!(run("| limit 3").0, expected.min(3));
        assert_eq!(run("| offset 4").0, expected.saturating_sub(4));
        assert_eq!(run("| count").0, 1);
        assert_eq!(run("| group by tool | count").0, u64::from(expected > 0));
    }
}

/// Calls are found from the word: by their result's output, by the body
/// they write, or by a fragment of their command. The work does not grow
/// with the calls that lack it, and NOT keeps exactly those.
#[test]
fn calls_found_by_output_or_command_cost_nothing_for_unrelated_calls() {
    use crate::fixture::writer::{bash, call};
    let mut work = std::collections::BTreeMap::<String, Vec<u64>>::new();
    for unrelated in [100_u32, 2000] {
        let mut fixture = WriterArchive::new();
        let mut calls = bash(
            "found",
            1,
            1,
            "run sharpneedle.sh",
            true,
            "a needle in output",
        );
        let mut writes = call(
            "found",
            2,
            3,
            "Write",
            None,
            serde_json::json!({"file_path": "/w/a.txt"}),
            Ok("written"),
        );
        let Block::ToolCall {
            written_text, path, ..
        } = &mut writes[0].blocks[0]
        else {
            unreachable!("a call's first block");
        };
        *written_text = Some("a needle in the body".into());
        *path = Some("/w/a.txt".into());
        calls.extend(writes);
        fixture.write("found", calls);
        let others = (0..unrelated)
            .flat_map(|n| bash("others", n, i64::from(n) * 2, "true", true, "nothing"))
            .collect();
        fixture.write("others", others);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut options = options_for_search();
        options.fields = vec!["message".into()];
        for (query, found) in [
            ("tool_calls where output:needle", 2),
            ("tool_calls where command ~ \"DLE.sh\"", 1),
            ("tool_calls where command:\"dle.sh\"", 1),
            ("tool_calls where path ~ \"a.TXT\"", 1),
        ] {
            let program = crate::query::compile(query, &options).unwrap();
            let (rows, page) = counted(&reader, || pages(&reader, &program));
            assert_eq!(rows.len(), found, "{query}");
            let (count, counting) = counted(&reader, || reader.query_count(&program).unwrap());
            assert_eq!(count, Some((found as u64, 0)), "{query}");
            let (mut keys, listing) = counted(&reader, || reader.query_keys(&program).unwrap());
            keys.sort_unstable();
            let mut shown: Vec<_> = rows.iter().map(|r| r["_pk"].as_i64().unwrap()).collect();
            shown.sort_unstable();
            assert_eq!(keys, shown, "{query}");
            for (part, steps) in [("page", page), ("count", counting), ("keys", listing)] {
                work.entry(format!("{query}: {part}"))
                    .or_default()
                    .push(steps);
            }
        }
        for (query, kept) in [
            ("tool_calls where NOT output:needle", unrelated),
            // The Write call has no command, so nothing is known of it.
            ("tool_calls where NOT command ~ \"dle.sh\"", unrelated),
        ] {
            let program = crate::query::compile(query, &options).unwrap();
            assert_eq!(
                reader.query_count(&program).unwrap(),
                Some((u64::from(kept), 0)),
                "{query}"
            );
        }
    }
    for (part, steps) in work {
        assert!(
            steps[1] <= steps[0] + steps[0] / 10,
            "{part}: {} steps with 100 unrelated calls, {} with 2000",
            steps[0],
            steps[1]
        );
    }
}

#[test]
fn long_word_queries_count_only_the_matching_messages() {
    for stem in [
        "short".to_owned(),
        "a".repeat(32766),
        "a".repeat(32767),
        "a".repeat(32768),
        "界".repeat(10923),
    ] {
        let x = format!("{stem}x");
        let y = format!("{stem}y");
        let messages = [
            ("test:a", 3000, x.clone()),
            ("test:b", 2000, y),
            ("test:c", 1000, format!("{x}tra")),
        ]
        .into_iter()
        .map(|(id, at, body)| {
            let mut m = said("test:long", id, Role::User, Some(at), &body);
            m.blocks.push(result_block(id, ToolOutcome::Ok, &body));
            m
        })
        .collect();
        let fixture = archive_of(vec![("test:long", messages)]);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut options = options_for_search();
        options.page_size = Some(1);
        for field in ["output:", ""] {
            for (term, expected) in [
                (x.clone(), vec!["test:a"]),
                (format!("{x}*"), vec!["test:a", "test:c"]),
                (format!("{stem}*"), vec!["test:a", "test:b", "test:c"]),
                (format!("{stem}z"), vec![]),
            ] {
                let query = format!("messages where {field}\"{term}\"");
                // Each body is one token, so equal scores break by time.
                for (suffix, wanted) in [
                    ("", expected.as_slice()),
                    (" | offset 1", expected.get(1..).unwrap_or_default()),
                ] {
                    let program =
                        crate::query::compile(&format!("{query}{suffix}"), &options).unwrap();
                    assert_eq!(
                        ids(&pages(&reader, &program)),
                        wanted,
                        "{field} {} bytes{suffix}",
                        term.len()
                    );
                    assert_eq!(
                        reader.query_count(&program).unwrap(),
                        Some((wanted.len() as u64, 0))
                    );
                }
            }
        }
    }
}

#[test]
fn ranked_message_count_keeps_visible_messages_once_across_pages() {
    let mut repeated = said(
        "test:visible",
        "test:strong",
        Role::User,
        Some(1),
        "needle needle",
    );
    repeated.blocks.push(Block::Text {
        text: "another needle".into(),
    });
    let mut harness = said(
        "test:visible",
        "test:harness",
        Role::User,
        Some(4),
        "needle",
    );
    harness.prompt_kind = Some(PromptKind::Harness);
    let fixture = archive_of(vec![
        (
            "test:visible",
            vec![
                repeated,
                said(
                    "test:visible",
                    "test:weak",
                    Role::User,
                    Some(2),
                    "a longer report about the needle here",
                ),
                said(
                    "test:visible",
                    "test:assistant",
                    Role::Assistant,
                    Some(3),
                    "needle",
                ),
                harness,
            ],
        ),
        (
            "test:hidden",
            vec![said(
                "test:hidden",
                "test:hidden-hit",
                Role::User,
                Some(5),
                "needle",
            )],
        ),
    ]);
    fixture.note("hidden", None, None, "session:test:hidden");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options_for_search();
    options.page_size = Some(1);
    let program = crate::query::compile(r#"messages where "needle" role:user"#, &options).unwrap();
    assert_eq!(ids(&pages(&reader, &program)), ["test:strong", "test:weak"]);
    assert_eq!(reader.query_count(&program).unwrap(), Some((2, 0)));
    // The word alone: its hits could be counted without reading a message.
    let program = crate::query::compile(r#"messages where "needle""#, &options).unwrap();
    let rows = pages(&reader, &program);
    let shown = ids(&rows);
    assert!(!shown.contains(&"test:hidden-hit"), "{shown:?}");
    assert_eq!(
        reader.query_count(&program).unwrap(),
        Some((shown.len() as u64, 0))
    );
}

pub(super) fn counted<T>(reader: &Reader<'_>, run: impl FnOnce() -> T) -> (T, u64) {
    crate::fixture::steps(reader.conn().unwrap(), |_| run())
}

fn read(fixture: &WriterArchive, analyzed: bool) -> (u64, u64) {
    if analyzed {
        analyze(fixture);
    }
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let program =
        crate::query::compile("sessions where kind:main needle", &options_for_search()).unwrap();
    let (actual, actual_steps) = counted(&reader, || {
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(reader.query_count(&program).unwrap(), Some((2, 0)));
        rows
    });
    let (expected, original_steps) = counted(&reader, || {
        reader
            .query(&downward(), &[crate::SqlValue::Text("needle".into())])
            .unwrap()
    });
    assert_eq!(result(&actual), result(&expected));
    let mut ids = actual
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect::<Vec<_>>();
    ids.sort();
    assert_eq!(ids, ["test:root-a", "test:root-b"]);
    (actual_steps, original_steps)
}

#[test]
fn session_hits_and_ranks_follow_subagent_ancestors_including_cycles() {
    for cycle in [false, true] {
        let fixture = archive(20, cycle);
        read(&fixture, false);
        read(&fixture, true);
    }
}

#[test]
fn boolean_search_counts_inherited_sessions_and_the_non_text_branch() {
    let fixture = archive(20, true);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options_for_search();
    options.page_size = Some(1);
    for (query, expected) in [
        (
            "sessions where kind:main (needle OR id:test:harness-only) NOT elsewhere | sort by id",
            ["test:harness-only", "test:root-a", "test:root-b"].as_slice(),
        ),
        (
            "sessions where kind:main needle (needle OR missing) NOT elsewhere | sort by id",
            ["test:root-a", "test:root-b"].as_slice(),
        ),
    ] {
        let program = crate::query::compile(query, &options).unwrap();
        let rows = pages(&reader, &program);
        assert_eq!(ids(&rows), expected, "{query}");
        assert_eq!(
            reader.query_count(&program).unwrap(),
            Some((expected.len() as u64, 0))
        );
        let mut members = reader.query_keys(&program).unwrap();
        members.sort_unstable();
        let mut page_keys: Vec<_> = rows
            .iter()
            .map(|row| row["_pk"].as_i64().unwrap())
            .collect();
        page_keys.sort_unstable();
        assert_eq!(members, page_keys, "{query}");
    }
}

#[test]
fn fused_search_counts_and_pages_the_same_population() {
    let fixture = archive_of(vec![(
        "test:fusion",
        [
            ("test:strong", "needle needle needle"),
            ("test:middle", "needle near report"),
            (
                "test:vector",
                "a long synthetic report that contains just one needle",
            ),
            ("test:outside", "a separate report"),
        ]
        .into_iter()
        .enumerate()
        .map(|(n, (id, text))| said("test:fusion", id, Role::User, Some(n as i64 + 1), text))
        .chain(std::iter::once(search_message(
            "test:fusion",
            "test:call",
            Some(5),
            "needle from the tool",
            true,
        )))
        .collect(),
    )]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let key = "local/fusion-test/2/document/unit";
    let hash = |id| {
        reader.conn().unwrap().query_row(
            "SELECT t.hash FROM message m JOIN block b ON b.message_pk=m.pk JOIN text t ON t.id=b.text_id WHERE m.id=?1",
            [id],
            |row| row.get(0),
        ).unwrap()
    };
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &["test:vector", "test:outside"].map(|id| crate::vectors::Vector {
                text_hash: hash(id),
                chunk: 0,
                values: vec![1.0, 0.0],
            }),
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let reader = pool.reader().unwrap();
    let vectors = Arc::new(reader.vectors().unwrap().load(key).unwrap());
    let ranked = |query: &str, options: &_| {
        let mut program = crate::query::compile(query, options).unwrap();
        program.similarity = Some(Arc::new(vectors.similarity(&[1.0, 0.0]).unwrap()));
        program
    };
    let mut options = options_for_search();
    options.page_size = Some(1);
    let query = "messages where needle similar:report";
    let program = ranked(query, &options);
    reader
        .with_query_context(&program, || -> Result<_, StoreError> {
            let rows = pages(&reader, &program);
            assert_eq!(ids(&rows), ["test:vector", "test:strong", "test:middle"]);
            let before: Vec<_> = program
                .order
                .iter()
                .map(|key| rows[2][&key.column].clone())
                .collect();
            assert_eq!(
                ids(&reader.query_page_before(&program, &before)?.rows),
                ["test:strong"]
            );
            assert_eq!(reader.query_count(&program)?, Some((3, 2)));
            let mut members = reader.query_keys(&program)?;
            members.sort_unstable();
            let mut page_keys: Vec<_> = rows
                .iter()
                .map(|row| row["_pk"].as_i64().unwrap())
                .collect();
            page_keys.sort_unstable();
            assert_eq!(members, page_keys);
            Ok(())
        })
        .unwrap();
    let limited = ranked(
        &format!("{query} | first 2 | where id:test:middle"),
        &options,
    );
    reader
        .with_query_context(&limited, || -> Result<_, StoreError> {
            assert!(pages(&reader, &limited).is_empty());
            assert!(reader.query_keys(&limited)?.is_empty());
            assert_eq!(reader.query_count(&limited)?, Some((0, 0)));
            Ok(())
        })
        .unwrap();

    options.fields = vec!["message".into()];
    for (query, expected, missing) in [
        (
            "blocks where needle similar:report",
            ["test:vector", "test:strong", "test:middle"].as_slice(),
            2,
        ),
        (
            "tool_calls where output:needle command:true similar:report",
            ["test:call"].as_slice(),
            0,
        ),
    ] {
        let program = ranked(query, &options);
        reader
            .with_query_context(&program, || -> Result<_, StoreError> {
                let rows = pages(&reader, &program);
                let messages: Vec<_> = rows.iter().map(|row| &row["message"]).collect();
                assert_eq!(messages, expected, "{query}");
                assert_eq!(
                    reader.query_count(&program)?,
                    Some((expected.len() as u64, missing))
                );
                assert_eq!(reader.query_keys(&program)?.len(), expected.len());
                Ok(())
            })
            .unwrap();
    }
}

#[test]
fn fused_members_avoid_relevance_work() {
    let fixture = many_hits(2048, false);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile(
        "messages where needle similar:report",
        &options_for_search(),
    )
    .unwrap();
    let keyed = &program.statements;
    assert!(keyed.hydration.is_some(), "expected keyed search");
    // Both statements answer the same request. The reference enumerates
    // members from the ranked page keys, as keyed member reads used to.
    let ranked = format!("SELECT _pk, _near FROM ({})", keyed.selected);
    let members = program.statements.members(true);
    let params = &program.params;
    let read = |sql| {
        let (mut rows, steps) = counted(&reader, || reader.query(sql, params).unwrap());
        rows.sort_unstable_by_key(|row| row["_pk"].as_i64().unwrap());
        (rows, steps)
    };
    let (expected, ranked_steps) = read(&ranked);
    let (rows, member_steps) = read(&members);
    assert_eq!(rows.len(), 2049);
    assert_eq!(rows, expected);
    eprintln!(
        "fused search member work: {ranked_steps} ranked-key steps, {member_steps} membership steps"
    );
    assert!(member_steps < ranked_steps / 2);
}

#[test]
fn rare_word_steps_stay_flat_as_unrelated_history_grows_with_or_without_statistics() {
    let small = archive(100, false);
    let large = archive(2000, false);
    let runs = [false, true].map(|analyze| (read(&small, analyze), read(&large, analyze)));
    // The reference keeps the per-row traversal, so its growth shows the
    // comparison discriminates.
    for (analyzed, (small, large)) in [false, true].into_iter().zip(runs) {
        assert_flat(&format!("statistics={analyzed}"), small, large, 10, 8);
    }
    let ((plain_small, _), (plain_large, _)) = runs[0];
    let ((analyzed_small, _), (analyzed_large, _)) = runs[1];
    assert!(
        analyzed_small <= plain_small + plain_small / 10,
        "100 unrelated: {plain_small} -> {analyzed_small} after ANALYZE"
    );
    assert!(
        analyzed_large <= plain_large + plain_large / 10,
        "2000 unrelated: {plain_large} -> {analyzed_large} after ANALYZE"
    );
}

#[test]
fn rare_ranked_pages_skip_a_catalog_sized_scope_probe() {
    let mut work = Vec::new();
    for unrelated in [100, 2000] {
        let fixture = archive(unrelated, false);
        let mut program =
            crate::query::compile("sessions where kind:main needle", &options_for_search())
                .unwrap();
        program.page_size = 1;
        for analyzed in [false, true] {
            if analyzed {
                analyze(&fixture);
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let (rows, steps) = counted(&reader, || pages(&reader, &program));
            let mut ids = rows
                .iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect::<Vec<_>>();
            ids.sort();
            assert_eq!(ids, ["test:root-a", "test:root-b"]);
            work.push(steps);
        }
    }
    // Without, then with statistics: 100 unrelated sessions, then 2000.
    for (small, large) in work[..2].iter().zip(&work[2..]) {
        assert!(
            large <= &(small + small / 10),
            "rare page work: {small} -> {large}"
        );
    }
}

/// A model message `id` of `session` at `at` ms (or untimed) holding
/// `text`, or, with `output`, a shell call whose result's output is `text`.
fn search_message(session: &str, id: &str, at: Option<i64>, text: &str, output: bool) -> Message {
    let mut m = said(session, id, Role::Assistant, at, text);
    if output {
        m.blocks = vec![
            shell_block(&format!("{id}-call"), "true"),
            result_block(&format!("{id}-call"), ToolOutcome::Ok, text),
        ];
    }
    m
}

fn many_hits(blocks: usize, output: bool) -> WriterArchive {
    let mut fixture = WriterArchive::new();
    fixture
        .links
        .push(link(LinkKind::Spawn, "test:old", "test:leaf"));
    // A kept cycle must not change the best-score choice per session.
    fixture
        .links
        .push(link(LinkKind::Spawn, "test:leaf", "test:old"));
    let mut messages: std::collections::BTreeMap<&str, Vec<Message>> = Default::default();
    for n in 0..=blocks {
        let session = if n == blocks {
            "test:new"
        } else if n % 2 == 0 {
            "test:old"
        } else {
            "test:leaf"
        };
        messages.entry(session).or_default().push(search_message(
            session,
            &format!("test:hit-{n:06}"),
            Some(if n == blocks { 2000 } else { 1000 }),
            &format!("needle token{n:06}"),
            output,
        ));
    }
    for (id, kind) in [
        ("test:old", SessionKind::Main),
        ("test:new", SessionKind::Main),
        ("test:leaf", SessionKind::Subagent),
    ] {
        let held = messages.remove(id).unwrap_or_default();
        fixture.write_session(session_of(id, kind), held);
    }
    fixture
}

fn pages(reader: &Reader<'_>, program: &Program) -> Vec<Value> {
    let mut after = None;
    let mut rows = Vec::new();
    loop {
        let page = reader.query_page(program, after.as_deref()).unwrap();
        if page.rows.is_empty() {
            break;
        }
        after = page.rows.last().map(|row| {
            program
                .order
                .iter()
                .map(|key| row[&key.column].clone())
                .collect::<Vec<_>>()
        });
        rows.extend(page.rows);
        if !page.more {
            // The final cursor also has no weaker duplicate session left behind it.
            assert!(
                reader
                    .query_page(program, after.as_deref())
                    .unwrap()
                    .rows
                    .is_empty()
            );
            break;
        }
    }
    rows
}

/// `count` sessions outside the search scope, each holding a model message
/// with the same `text` (or, with `output`, the same tool output), whose
/// stored body is therefore one shared text.
fn shared_body_outside_scope(fixture: &mut WriterArchive, text: &str, output: bool, count: usize) {
    many_sessions(
        fixture,
        "/synthetic/outside-search-scope",
        count,
        1000,
        |session, _, at| {
            vec![search_message(
                session,
                &format!("{session}-0"),
                Some(at),
                text,
                output,
            )]
        },
    );
}

#[test]
fn recency_scope_and_index_agree_across_batches_shared_children_and_unknown_times() {
    for output in [false, true] {
        let mut fixture = WriterArchive::new();
        for parent in ["a", "d", "e"] {
            fixture.links.push(link(
                LinkKind::Spawn,
                &format!("test:{parent}"),
                "test:child",
            ));
        }
        // Kept cycles do not change best-source membership or batches.
        fixture
            .links
            .push(link(LinkKind::Spawn, "test:child", "test:a"));
        for (id, kind, last, hit) in [
            ("a", SessionKind::Main, Some(5000), None),
            (
                "b",
                SessionKind::Main,
                Some(4000),
                Some(("test:miss-b", "other")),
            ),
            (
                "c",
                SessionKind::Main,
                Some(3000),
                Some(("test:miss-c", "other")),
            ),
            ("d", SessionKind::Main, Some(2000), None),
            ("e", SessionKind::Main, Some(2000), None),
            (
                "f",
                SessionKind::Main,
                Some(500),
                Some(("test:own-f", "needle own")),
            ),
            (
                "g",
                SessionKind::Main,
                None,
                Some(("test:own-g", "needle own")),
            ),
            (
                "child",
                SessionKind::Subagent,
                Some(1000),
                Some(("test:shared-hit", "needle")),
            ),
        ] {
            let session = format!("test:{id}");
            let message = match hit {
                Some((message, text)) => search_message(&session, message, last, text, output),
                // The session's activity, without the searched word.
                None => said(
                    &session,
                    &format!("{session}-activity"),
                    Role::Assistant,
                    last,
                    "activity",
                ),
            };
            fixture.write_session(session_of(&session, kind), vec![message]);
        }
        shared_body_outside_scope(&mut fixture, "needle", output, 512);
        let identities = ["a", "b", "c", "d", "e", "f", "g"]
            .map(|id| format!("id:test:{id}"))
            .join(" OR ");
        let term = if output { "output:needle" } else { "needle" };
        for (query, page_size, expected_ids) in [
            (
                format!(
                    "sessions where kind:main ({identities}) {term} | sort by last_active desc"
                ),
                3,
                // Newest first is the default order read backwards: e and d
                // share a time, so the greater ID comes first.
                vec!["test:a", "test:e", "test:d", "test:f", "test:g"],
            ),
            (
                format!(
                    "messages where (id:test:shared-hit OR id:test:miss-b OR id:test:miss-c OR id:test:own-f OR id:test:own-g) {term} | sort by at desc"
                ),
                2,
                vec!["test:shared-hit", "test:own-f", "test:own-g"],
            ),
        ] {
            let mut program = crate::query::compile(&query, &options_for_search()).unwrap();
            program.page_size = page_size;
            let scope = program
                .statements
                .search
                .as_ref()
                .expect("direct recency sort stays keyed")
                .scope
                .as_ref()
                .unwrap()
                .clone();
            assert!(scope.recent.is_some());
            let mut indexed = program.clone();
            indexed.statements.search = None;
            let mut scoped = indexed.clone();
            scoped.statements.selected = scope.by_scope.clone();
            for analyzed in [false, true] {
                if analyzed {
                    analyze(&fixture);
                }
                let pool = fixture.reads().unwrap();
                let reader = pool.reader().unwrap();
                assert_eq!(
                    reader
                        .search_driver(
                            &scope.units,
                            &program.params,
                            if output {
                                SnippetIndex::Output
                            } else {
                                SnippetIndex::Prose
                            },
                            "\"needle\"",
                            true,
                            || Ok(false),
                        )
                        .unwrap(),
                    SearchDriver::Recency
                );
                let expected = reader.query_rows(&indexed).unwrap();
                assert_eq!(
                    expected
                        .iter()
                        .map(|row| row["id"].as_str().unwrap())
                        .collect::<Vec<_>>(),
                    expected_ids
                );
                for candidate in [&program, &scoped] {
                    let mut actual = pages(&reader, candidate);
                    assert_eq!(result(&actual), result(&expected));
                    assert_eq!(
                        reader.query_count(candidate).unwrap(),
                        Some((expected_ids.len() as u64, 0))
                    );
                    let mut expected = expected.clone();
                    crate::query::execute::snippets(&reader, candidate, &mut actual).unwrap();
                    crate::query::execute::snippets(&reader, &program, &mut expected).unwrap();
                    assert_eq!(
                        actual.iter().map(|row| &row["snippet"]).collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|row| &row["snippet"])
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}

#[test]
fn recent_page_skips_older_matching_sessions() {
    let mut work = Vec::new();
    for outside in [512, 4096] {
        let mut fixture = WriterArchive::new();
        for (id, at, text) in [
            ("newest", 5000, "needle"),
            ("runner-up", 4000, "needle second"),
        ] {
            let session = format!("test:{id}");
            fixture.write_session(
                session_of(&session, SessionKind::Main),
                vec![search_message(
                    &session,
                    &format!("{session}-message"),
                    Some(at),
                    text,
                    false,
                )],
            );
        }
        shared_body_outside_scope(&mut fixture, "needle", false, outside);
        for unit in ["sessions", "messages"] {
            let time = if unit == "sessions" {
                "last_active"
            } else {
                "at"
            };
            let mut program = crate::query::compile(
                &format!("{unit} where needle | sort by {time} desc"),
                &options_for_search(),
            )
            .unwrap();
            program.page_size = 1;
            let mut indexed = program.clone();
            indexed.statements.search = None;
            for analyzed in [false, true] {
                if analyzed {
                    analyze(&fixture);
                }
                let pool = fixture.reads().unwrap();
                let reader = pool.reader().unwrap();
                let (actual, steps) =
                    counted(&reader, || reader.query_page(&program, None).unwrap().rows);
                let (expected, old_steps) =
                    counted(&reader, || reader.query_page(&indexed, None).unwrap().rows);
                assert_eq!(result(&actual), result(&expected));
                assert_eq!(
                    actual[0]["id"],
                    if unit == "sessions" {
                        "test:newest"
                    } else {
                        "test:newest-message"
                    }
                );
                work.push((steps, old_steps));
            }
        }
    }
    // 512 shared bodies outside the scope, then 4096; each by unit, then
    // without and with statistics.
    for (small, large) in work[..4].iter().zip(&work[4..]) {
        assert_flat("recency work", *small, *large, 5, 4);
    }
}

#[test]
fn scope_and_index_plans_agree_on_rows_sources_counts_and_continuations() {
    for output in [false, true] {
        let mut fixture = many_hits(32, output);
        shared_body_outside_scope(&mut fixture, "needle token000032", output, 512);
        for analyzed in [false, true] {
            if analyzed {
                analyze(&fixture);
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let term = if output { "output:needle" } else { "needle" };
            for query in [
                format!("sessions where (id:test:old OR id:test:new) {term}"),
                format!("sessions where id:test:old {term}"),
                format!("sessions where {term} | where id:test:new"),
                format!("messages where {term} id:test:hit-000032"),
            ] {
                let mut program = crate::query::compile(&query, &options_for_search()).unwrap();
                program.page_size = 1;
                let by_scope = program
                    .statements
                    .search
                    .as_ref()
                    .expect("scoped search has keyed rows")
                    .scope
                    .as_ref()
                    .unwrap()
                    .by_scope
                    .clone();
                let mut scoped = program.clone();
                scoped.statements.selected = by_scope;
                scoped.statements.search = None;
                let mut indexed = program.clone();
                indexed.statements.search = None;
                let expected = reader.query_rows(&indexed).unwrap();
                for candidate in [&program, &scoped] {
                    assert_eq!(
                        result(&reader.query_rows(candidate).unwrap()),
                        result(&expected),
                        "whole selection: {query}"
                    );
                    let mut actual = pages(&reader, candidate);
                    assert_eq!(result(&actual), result(&expected), "{query}");
                    assert_eq!(
                        reader.query_count(candidate).unwrap(),
                        Some((expected.len() as u64, 0))
                    );
                    let mut expected = expected.clone();
                    crate::query::execute::snippets(&reader, candidate, &mut actual).unwrap();
                    crate::query::execute::snippets(&reader, &program, &mut expected).unwrap();
                    assert_eq!(
                        actual.iter().map(|row| &row["snippet"]).collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|row| &row["snippet"])
                            .collect::<Vec<_>>(),
                        "{query}"
                    );
                }
            }
        }
    }
}

/// docs/search.md, The search leg: the hit-set size picks the plan, and
/// each plan is its own statement returning the rows, ranks and order of a
/// reference that ranks every hit at once.
#[test]
fn an_empty_ranked_page_checks_remaining_hits_before_expanding_shared_texts() {
    for output in [true, false] {
        let mut fixture = many_hits(32, output);
        shared_body_outside_scope(&mut fixture, "needle token000032", output, 16);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let query = if output {
            "messages where id:test:absent output:needle"
        } else {
            "messages where id:test:absent needle"
        };
        let program = crate::query::compile(query, &options_for_search()).unwrap();
        let search = program.statements.search.as_ref().unwrap();
        // One posting per distinct output, one per prose occurrence.
        let hits = if output { 33 } else { 49 };
        for prefix in [1, hits - 1, hits] {
            let mut params = program.params.clone();
            params.push(crate::SqlValue::Int(prefix));
            assert!(reader.query(&search.by_index, &params).unwrap().is_empty());
            assert_eq!(
                reader.query(&search.more, &params).unwrap().is_empty(),
                prefix == hits
            );
        }
    }
}

#[test]
fn a_search_runs_each_plan_as_its_own_statement() {
    for (shared, query, plan) in [
        (
            0,
            "messages where id:test:hit-000032 needle",
            SearchDriver::Index,
        ),
        (
            0,
            "sessions where id:test:new output:needle",
            SearchDriver::Index,
        ),
        (
            512,
            "sessions where id:test:new output:needle",
            SearchDriver::Scope,
        ),
        (
            512,
            "sessions where id:test:new needle",
            SearchDriver::Scope,
        ),
        (
            512,
            "sessions where (id:test:old OR id:test:new) needle | sort by last_active desc",
            SearchDriver::Recency,
        ),
        (
            512,
            "messages where (id:test:hit-000031 OR id:test:hit-000032) needle | sort by at desc",
            SearchDriver::Recency,
        ),
        (
            512,
            "messages where id:test:hit-000032 output:needle",
            SearchDriver::Scope,
        ),
    ] {
        let output = query.contains("output:");
        let mut fixture = many_hits(32, output);
        if shared > 0 {
            shared_body_outside_scope(&mut fixture, "needle token000032", output, shared);
        }
        let mut program = crate::query::compile(query, &options_for_search()).unwrap();
        program.page_size = 1;
        let search = program.statements.search.clone().expect("search plans");
        let scope = search.scope.as_ref().expect("a scope can drive");
        let mut reference = program.clone();
        reference.statements.search = None;
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader
                .search_driver(
                    &scope.units,
                    &program.params,
                    search.index,
                    &search.expression,
                    scope.recent.is_some(),
                    || Ok(false),
                )
                .unwrap(),
            plan,
            "{query}"
        );
        let expected = reader.query_rows(&reference).unwrap();
        assert!(!expected.is_empty(), "{query}");
        assert_eq!(
            result(&pages(&reader, &program)),
            result(&expected),
            "{query}"
        );
        assert_eq!(
            reader.query_count(&program).unwrap(),
            Some((expected.len() as u64, 0)),
            "{query}"
        );
        // The index plan reads the best `prefix` texts, its own input after
        // the query's parameters; the whole index gives the reference.
        let mut params = program.params.clone();
        params.push(crate::SqlValue::Int(-1));
        let mut by_index = reader.query(&search.by_index, &params).unwrap();
        by_index.sort_by(|a, b| a["_pk"].as_i64().cmp(&b["_pk"].as_i64()));
        let mut whole = reader
            .query(&program.statements.selected, &program.params)
            .unwrap();
        whole.sort_by(|a, b| a["_pk"].as_i64().cmp(&b["_pk"].as_i64()));
        // A full ranking has no unseen text at its boundary.
        for row in &mut whole {
            row["_next_rank"] = serde_json::Value::Null;
            if !output && !query.contains(" | sort") {
                row["_next_older"] = serde_json::Value::Null;
            }
        }
        assert_eq!(by_index, whole, "{query}");
    }
}

#[test]
fn a_narrow_search_scope_does_not_expand_shared_bodies_outside_it() {
    let mut work = Vec::new();
    for outside in [512, 4096] {
        let mut fixture = many_hits(32, false);
        shared_body_outside_scope(&mut fixture, "needle token000032", false, outside);
        let program = crate::query::compile("id:test:new needle", &options_for_search()).unwrap();
        let mut unlimited = program.clone();
        unlimited.statements.search = None;
        for analyzed in [false, true] {
            if analyzed {
                analyze(&fixture);
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let (rows, steps) =
                counted(&reader, || reader.query_page(&program, None).unwrap().rows);
            let (old, old_steps) = counted(&reader, || {
                reader.query_page(&unlimited, None).unwrap().rows
            });
            assert_eq!(result(&rows), result(&old));
            assert_eq!(rows[0]["id"], "test:new");
            work.push((steps, old_steps));
        }
    }
    // 512 shared bodies outside the scope, then 4096; each without and with
    // statistics.
    for (small, large) in work[..2].iter().zip(&work[2..]) {
        assert_flat("scope work", *small, *large, 5, 4);
    }
}

#[test]
fn project_search_with_a_time_bound_skips_older_messages() {
    let query = "messages where needle repo:project since:1970-01-01T00:00:02Z";
    let program = crate::query::compile(query, &options_for_search()).unwrap();
    let mut work = Vec::new();
    for older in [512, 4096] {
        let mut fixture = WriterArchive::new();
        let mut session = session_of("test:project", SessionKind::Main);
        session.offer_cwd("/checkouts/project");
        let messages = (0..older)
            .map(|n| {
                said(
                    "test:project",
                    &format!("test:old-{n}"),
                    Role::Assistant,
                    Some(1000),
                    "unrelated history",
                )
            })
            .chain([
                said(
                    "test:project",
                    "test:recent",
                    Role::Assistant,
                    Some(3000),
                    "needle",
                ),
                said(
                    "test:project",
                    "test:untimed",
                    Role::Assistant,
                    None,
                    "needle",
                ),
            ])
            .collect();
        fixture.write_session(session, messages);
        // The first plan probe sees a frequent word, so the time-bounded
        // scope is considered. Keep the number of sessions and hits fixed.
        fixture.write_session(
            session_of("test:outside", SessionKind::Main),
            (0..300)
                .map(|n| {
                    said(
                        "test:outside",
                        &format!("test:outside-{n}"),
                        Role::Assistant,
                        Some(1000),
                        "needle",
                    )
                })
                .collect(),
        );
        analyze(&fixture);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let (page, steps) = counted(&reader, || reader.query_page(&program, None).unwrap().rows);
        assert_eq!(
            page.iter().map(|row| &row["id"]).collect::<Vec<_>>(),
            ["test:recent"]
        );
        work.push(steps);
    }
    assert!(
        work[1] * 2 < work[0] * 3,
        "512 to 4096 older messages: {work:?}"
    );
}

/// Several `output:` terms mean one tool output holding them all, in every
/// spelling of the conjunction: written together, grouped, or as a stage.
#[test]
fn output_terms_select_the_same_rows_however_the_conjunction_is_written() {
    let mut fixture = WriterArchive::new();
    for (session, cwd, outputs) in [
        // Both words in one output.
        (
            "test:together",
            "/checkouts/project",
            &["left beside right"][..],
        ),
        // One word in each of two outputs.
        (
            "test:apart",
            "/checkouts/project",
            &["left alone", "right alone"][..],
        ),
        (
            "test:elsewhere",
            "/checkouts/other",
            &["left beside right"][..],
        ),
    ] {
        let mut row = session_of(session, SessionKind::Main);
        row.offer_cwd(cwd);
        let messages = outputs
            .iter()
            .enumerate()
            .map(|(n, text)| {
                search_message(session, &format!("{session}-{n}"), Some(1000), text, true)
            })
            .collect();
        fixture.write_session(row, messages);
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in [
        "sessions where output:left output:right repo:project",
        "sessions where output:right repo:project output:left",
        "sessions where (output:left repo:project) output:right",
        "sessions where output:left repo:project | where output:right",
    ] {
        let program = crate::query::compile(query, &options_for_search()).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(
            rows.iter().map(|row| &row["id"]).collect::<Vec<_>>(),
            ["test:together"],
            "{query}"
        );
        assert_eq!(
            reader.query_count(&program).unwrap(),
            Some((1, 0)),
            "{query}"
        );
    }
}

#[test]
fn several_output_terms_read_one_hit_list_however_common_a_word_is() {
    let mut fixture = WriterArchive::new();
    let messages = [
        ("test:both".to_owned(), "needle beside common".to_owned()),
        ("test:needle".to_owned(), "needle alone".to_owned()),
    ]
    .into_iter()
    .chain((0..2048).map(|n| {
        (
            format!("test:common-{n:05}"),
            format!("common beside token{n:05}"),
        )
    }))
    .map(|(id, text)| search_message("test:outputs", &id, Some(1000), &text, true))
    .collect();
    fixture.write_session(session_of("test:outputs", SessionKind::Main), messages);
    analyze(&fixture);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let page = |query: &str| {
        let program = crate::query::compile(query, &options_for_search()).unwrap();
        let (rows, steps) = counted(&reader, || reader.query_page(&program, None).unwrap().rows);
        let mut ids = rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        ids.sort();
        (ids, reader.query_count(&program).unwrap(), steps)
    };
    let (rare, rare_count, rare_steps) = page("messages where output:needle");
    assert_eq!(rare, ["test:both", "test:needle"]);
    assert_eq!(rare_count, Some((2, 0)));
    let (both, both_count, both_steps) = page("messages where output:needle output:common");
    assert_eq!(both, ["test:both"]);
    assert_eq!(both_count, Some((1, 0)));
    // The 2,048 outputs that hold only the common word are never joined to
    // their blocks: the pair costs about what the rare word alone does.
    assert!(
        both_steps < rare_steps * 2,
        "the rare word alone took {rare_steps} steps, with the common word {both_steps}"
    );
}

/// A scope of a few hundred blocks drives the search whatever lies outside
/// it: the planning probe counts occurrences up to a multiple of the scope
/// and reads no block or message row to do it, and the plan it picks reads
/// the scope. Neither follows the number of hits elsewhere.
#[test]
fn a_mid_sized_scope_costs_the_same_however_many_hits_lie_outside_it() {
    let query = "messages where needle repo:project";
    let program = crate::query::compile(query, &options_for_search()).unwrap();
    let mut work = Vec::new();
    for outside in [3000, 12_000] {
        let mut fixture = WriterArchive::new();
        let mut session = session_of("test:project", SessionKind::Main);
        session.offer_cwd("/checkouts/project");
        let messages = (0..300)
            .map(|n| {
                said(
                    "test:project",
                    &format!("test:plain-{n:03}"),
                    Role::Assistant,
                    Some(1000),
                    "unrelated history",
                )
            })
            .chain([said(
                "test:project",
                "test:inside",
                Role::Assistant,
                Some(3000),
                "needle",
            )])
            .collect();
        fixture.write_session(session, messages);
        fixture.write_session(
            session_of("test:outside", SessionKind::Main),
            (0..outside)
                .map(|n| {
                    said(
                        "test:outside",
                        &format!("test:outside-{n:05}"),
                        Role::Assistant,
                        Some(1000),
                        &format!("needle token{n:05}"),
                    )
                })
                .collect(),
        );
        analyze(&fixture);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let (page, steps) = counted(&reader, || reader.query_page(&program, None).unwrap().rows);
        assert_eq!(
            page.iter().map(|row| &row["id"]).collect::<Vec<_>>(),
            ["test:inside"]
        );
        work.push(steps);
    }
    assert!(
        work[1] * 2 < work[0] * 3,
        "3,000 to 12,000 hits outside the scope: {work:?}"
    );
}

/// `count` prompts of one session, a second apart from one second on,
/// every fourth one holding "needle".
fn timed_prompts(count: usize) -> WriterArchive {
    let mut fixture = WriterArchive::new();
    let messages = (0..count)
        .map(|n| {
            said(
                "test:timed",
                &format!("test:timed-{n:05}"),
                Role::User,
                Some(1000 * (n as i64 + 1)),
                if n % 4 == 0 { "needle" } else { "plain" },
            )
        })
        .collect();
    fixture.write_session(session_of("test:timed", SessionKind::Main), messages);
    analyze(&fixture);
    fixture
}

fn ids(rows: &[Value]) -> Vec<&str> {
    rows.iter().map(|row| row["id"].as_str().unwrap()).collect()
}

/// Stages that only reorder or cut a selection's rows read the rows they
/// keep, in every spelling: the work does not follow the selection's size.
#[test]
fn cuts_and_sorts_read_their_rows_and_not_the_selection_however_written() {
    let mut options = options_for_search();
    options.page_size = Some(20);
    let oldest = ["test:timed-00000", "test:timed-00001", "test:timed-00002"];
    let mut work: Vec<Vec<u64>> = Vec::new();
    for count in [512, 4096] {
        let fixture = timed_prompts(count);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let newest = [
            format!("test:timed-{:05}", count - 1),
            format!("test:timed-{:05}", count - 2),
        ];
        let newest: Vec<&str> = newest.iter().map(String::as_str).collect();
        let mut steps = Vec::new();
        for (query, expected) in [
            // The unit's own order, oldest first.
            ("messages where role:user | limit 3", &oldest[..]),
            ("messages where role:user | first 3", &oldest[..]),
            ("messages where role:user | limit 9 | limit 3", &oldest[..]),
            ("messages where role:user | offset 0 | limit 3", &oldest[..]),
            (
                "messages where role:user | sort by at | limit 3",
                &oldest[..],
            ),
            ("messages | where role:user | limit 3", &oldest[..]),
            (
                "messages where role:user | limit 3 | fields id, at",
                &oldest[..],
            ),
            (
                "messages where role:user | fields id, at | limit 3",
                &oldest[..],
            ),
            (
                "messages where role:user | offset 1 | limit 2",
                &oldest[1..],
            ),
            (
                "messages where role:user | limit 3 | offset 1",
                &oldest[1..],
            ),
            // The same index read backwards.
            (
                "messages where role:user | sort by at desc | limit 2",
                &newest[..],
            ),
            (
                "messages where role:user | sort by at desc | first 2",
                &newest[..],
            ),
            (
                "messages where role:user | sort by at desc | fields id | limit 2",
                &newest[..],
            ),
        ] {
            let program = crate::query::compile(query, &options).unwrap();
            let mut more = None;
            let (mut rows, took) = counted(&reader, || {
                let page = reader.query_page(&program, None).unwrap();
                more = Some(page.more);
                page.rows
            });
            for row in &mut rows {
                present(&program, row).unwrap();
            }
            assert_eq!(ids(&rows), expected, "{query}");
            assert_eq!(more, Some(false), "{query}");
            assert_eq!(
                reader.query_count(&program).unwrap(),
                Some((expected.len() as u64, 0)),
                "{query}"
            );
            steps.push(took);
        }
        // Fewer rows than the limit: all of them, counted as they are.
        let all = crate::query::compile(
            "messages where role:user since:1970-01-01T00:00:00Z until:1970-01-01T00:00:02.5Z | limit 9",
            &options,
        )
        .unwrap();
        assert_eq!(
            ids(&reader.query_page(&all, None).unwrap().rows),
            ["test:timed-00000", "test:timed-00001"]
        );
        assert_eq!(reader.query_count(&all).unwrap(), Some((2, 0)));
        work.push(steps);
    }
    for (small, large) in work[0].iter().zip(&work[1]) {
        assert!(large * 2 < small * 3, "512 to 4096 messages: {work:?}");
    }
}

#[test]
fn a_limit_over_a_search_keeps_the_best_ranked_rows_across_pages() {
    // Every fourth prompt has the same body. The newest wins each tie.
    let fixture = timed_prompts(64);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options_for_search();
    for width in [1, 2, 5, 17] {
        options.page_size = Some(width);
        for limit in [1, 5, 16, 17] {
            let query = format!("messages where needle | limit {limit}");
            let program = crate::query::compile(&query, &options).unwrap();
            let expected = (0..64)
                .step_by(4)
                .rev()
                .take(limit)
                .map(|n| format!("test:timed-{n:05}"))
                .collect::<Vec<_>>();
            let first = reader.query_page(&program, None).unwrap();
            let end = expected.len().min(width as usize);
            assert_eq!(first.more, end < expected.len());
            assert_eq!(ids(&first.rows), expected[..end]);
            assert_eq!(ids(&pages(&reader, &program)), expected);
            assert_eq!(
                reader.query_count(&program).unwrap(),
                Some((expected.len() as u64, 0))
            );
            assert_eq!(ids(&reader.query_rows(&program).unwrap()), expected);
        }
    }
}

#[test]
fn ranked_pages_do_not_repeat_many_hit_sessions() {
    for output in [false, true] {
        let fixture = many_hits(384, output);
        for statistics in [false, true] {
            if statistics {
                analyze(&fixture);
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let term = if output { "output:needle" } else { "needle" };
            let program = crate::query::compile(
                &format!("sessions where kind:main {term}"),
                &options_for_search(),
            )
            .unwrap();
            let mut program = program;
            program.page_size = 1;
            let expected = reader.query_rows(&program).unwrap();
            let actual = pages(&reader, &program);
            assert_eq!(result(&actual), result(&expected));
            assert_eq!(
                actual
                    .iter()
                    .map(|row| row["id"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                ["test:new", "test:old"]
            );
            assert_eq!(reader.query_count(&program).unwrap(), Some((2, 0)));
            let scoped =
                crate::query::compile(&format!("id:test:new {term}"), &options_for_search())
                    .unwrap();
            assert_eq!(pages(&reader, &scoped).len(), 1);
        }
    }
}

#[test]
fn many_hit_page_and_continuation_work_grows_with_input_not_its_square() {
    let mut work = Vec::new();
    for blocks in [128, 512] {
        let fixture = many_hits(blocks, false);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut program =
            crate::query::compile("sessions where kind:main needle", &options_for_search())
                .unwrap();
        program.page_size = 1;
        let (rows, steps) = counted(&reader, || pages(&reader, &program));
        assert_eq!(
            rows.iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["test:new", "test:old"],
            "{blocks} blocks"
        );
        work.push(steps);
    }
    // A fourfold input grows the prefix fold roughly by N log N. The old
    // per-candidate session reconstruction exceeded this bound already at256.
    assert!(work[1] < work[0] * 7, "128→512 blocks: {work:?}");
}

#[test]
fn first_ranked_page_skips_worse_shared_body_sessions() {
    let mut work = Vec::new();
    for outside in [64, 512] {
        let mut fixture = WriterArchive::new();
        let body = format!("needle {}", "ordinary ".repeat(80));
        many_sessions(
            &mut fixture,
            "/home/op/shared-body",
            outside,
            1000,
            |session, n, at| {
                let mut messages = silent_answer(session, n, at);
                messages.push(said(
                    session,
                    &format!("test:weak-{n}"),
                    Role::Assistant,
                    Some(at),
                    &body,
                ));
                messages
            },
        );
        for (id, text) in [("strong", "needle"), ("runner-up", "needle second")] {
            let session = format!("test:{id}");
            fixture.write_session(
                session_of(&session, SessionKind::Main),
                vec![said(
                    &session,
                    &format!("{session}-message"),
                    Role::User,
                    Some(2000),
                    text,
                )],
            );
        }
        let mut program = crate::query::compile("needle", &options_for_search()).unwrap();
        program.page_size = 1;
        // The same logical selection without the prefix driver is the old
        // full-index page, not an unpaged answer with extra hydration work.
        let mut unlimited = program.clone();
        assert!(
            unlimited.statements.search.take().is_some(),
            "search has keyed rows"
        );
        for statistics in [false, true] {
            if statistics {
                analyze(&fixture);
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let (actual, steps) =
                counted(&reader, || reader.query_page(&program, None).unwrap().rows);
            let (old, old_steps) = counted(&reader, || {
                reader.query_page(&unlimited, None).unwrap().rows
            });
            assert_eq!(result(&actual), result(&old));
            assert_eq!(actual[0]["id"], "test:strong");
            work.push((steps, old_steps));
        }
    }
    // 64 weaker sessions, then 512; each without and with statistics.
    for (small, large) in work[..2].iter().zip(&work[2..]) {
        assert_flat("first ranked page", *small, *large, 5, 4);
    }
}

fn assert_hit_sources(fixture: &WriterArchive, expected: &[(&str, &str)]) {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut program = crate::query::compile("needle", &options_for_search()).unwrap();
    program.page_size = 1;
    let mut rows = pages(&reader, &program);
    crate::query::execute::snippets(&reader, &program, &mut rows).unwrap();
    let mut fallback = rows.clone();
    for row in &mut fallback {
        row.as_object_mut().unwrap().remove("_hit_block");
        row.as_object_mut().unwrap().remove("snippet");
    }
    crate::query::execute::snippets(&reader, &program, &mut fallback).unwrap();
    for (row, other) in rows.iter().zip(fallback) {
        let snippet = &row["snippet"];
        assert_eq!(*snippet, other["snippet"]);
        if snippet["message"] == "test:child-hit" {
            assert_eq!(snippet["session"], "test:child");
            assert_eq!(snippet["via"], "subagent");
        } else {
            assert!(snippet.get("via").is_none());
        }
    }
    let actual = rows
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap(),
                row["snippet"]["message"].as_str().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn relevance_ties_use_the_chosen_message_and_snippets_keep_its_source() {
    let mut fixture = WriterArchive::new();
    let message = |session: &str, id: &str, text: &str, at: i64, kind: Option<PromptKind>| {
        let mut m = said(
            session,
            id,
            if kind.is_some() {
                Role::User
            } else {
                Role::Assistant
            },
            Some(at),
            text,
        );
        m.prompt_kind = kind;
        m
    };
    fixture.write_session(
        session_of("test:activity", SessionKind::Main),
        vec![
            message(
                "test:activity",
                "test:old-hit",
                "needle",
                1000,
                Some(PromptKind::Prose),
            ),
            message(
                "test:activity",
                "test:activity-tail",
                "unrelated activity",
                9000,
                None,
            ),
        ],
    );
    fixture.write_session(
        session_of("test:matching", SessionKind::Main),
        vec![message(
            "test:matching",
            "test:recent-hit",
            "needle",
            2000,
            Some(PromptKind::Prose),
        )],
    );
    fixture.write_session(
        session_of("test:activity", SessionKind::Main),
        vec![message(
            "test:activity",
            "test:harness-copy",
            "needle",
            10000,
            Some(PromptKind::Harness),
        )],
    );
    assert_hit_sources(
        &fixture,
        &[
            ("test:matching", "test:recent-hit"),
            ("test:activity", "test:old-hit"),
        ],
    );
    fixture
        .links
        .push(link(LinkKind::Spawn, "test:activity", "test:child"));
    fixture.write_session(
        session_of("test:child", SessionKind::Subagent),
        vec![message(
            "test:child",
            "test:child-hit",
            "needle",
            3000,
            None,
        )],
    );
    assert_hit_sources(
        &fixture,
        &[
            ("test:activity", "test:child-hit"),
            ("test:matching", "test:recent-hit"),
        ],
    );
    fixture.write_session(
        session_of("test:activity", SessionKind::Main),
        vec![message(
            "test:activity",
            "test:summary-hit",
            "needle",
            11000,
            Some(PromptKind::CompactionSummary),
        )],
    );
    assert_hit_sources(
        &fixture,
        &[
            ("test:activity", "test:summary-hit"),
            ("test:matching", "test:recent-hit"),
        ],
    );
}

#[test]
fn snippet_reuse_does_not_rescan_many_hit_sessions() {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
    let mut work = Vec::new();
    for blocks in [128, 512] {
        let fixture = many_hits(blocks, false);
        let pool = fixture.reads().unwrap();
        let mut reader = pool.reader().unwrap();
        let program = crate::query::compile("needle", &options_for_search()).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        let mut fallback = rows.clone();
        for row in &mut fallback {
            row.as_object_mut().unwrap().remove("_hit_block");
        }

        reader
            .conn_mut()
            .unwrap()
            .authorizer(Some(|context: AuthContext<'_>| {
                if matches!(context.action,AuthAction::Read { table_name, .. }
                if table_name == "prose" || table_name.starts_with("output_fts"))
                {
                    Authorization::Deny
                } else {
                    Authorization::Allow
                }
            }))
            .unwrap();
        let (reused, steps) = counted(&reader, || {
            let mut rows = rows;
            crate::query::execute::snippets(&reader, &program, &mut rows).unwrap();
            rows
        });
        reader
            .conn_mut()
            .unwrap()
            .authorizer(None::<fn(AuthContext<'_>) -> Authorization>)
            .unwrap();
        let (fallback, old_steps) = counted(&reader, || {
            crate::query::execute::snippets(&reader, &program, &mut fallback).unwrap();
            fallback
        });
        assert_eq!(
            reused.iter().map(|row| &row["snippet"]).collect::<Vec<_>>(),
            fallback
                .iter()
                .map(|row| &row["snippet"])
                .collect::<Vec<_>>()
        );
        work.push((steps, old_steps));
    }
    assert!(
        work[1].0 <= work[0].0 + work[0].0 / 5,
        "selected-source work: {work:?}"
    );
}

#[test]
fn ranking_reuses_one_score_for_the_rank_field() {
    let fixture = many_hits(32, false);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile("needle", &options_for_search()).unwrap();
    assert!(program.statements.hydration.is_some(), "ranked keyed rows");
    let keys = &program.statements.selected;
    for row in reader.query(keys, &program.params).unwrap() {
        let score = &row["_rank"];
        assert!(score.as_f64().is_some_and(|score| score < 0.0));
        assert_eq!(
            row.as_object()
                .unwrap()
                .values()
                .filter(|value| *value == score)
                .count(),
            1,
            "the score is one stored value, reused by ordering and presentation: {row}"
        );
    }
    let mut expected = result(&reader.query_rows(&program).unwrap());
    expected.sort_by(|left, right| left.0.cmp(&right.0));
    for query in [
        "needle",
        "needle | sort by id",
        "needle | sort by last_active desc",
    ] {
        let projected = crate::query::compile(query, &options_for_search()).unwrap();
        let mut actual = reader.query_rows(&projected).unwrap();
        for row in &mut actual {
            present(&projected, row).unwrap();
        }
        // Explicit sort keys can change row order when scores tie. Every
        // identity must retain the same single stored score under each sort.
        let mut scores = result(&actual);
        scores.sort_by(|left, right| left.0.cmp(&right.0));
        assert_eq!(scores, expected, "{query}");
    }
}

#[test]
fn recency_sort_keeps_a_source_order_condition() {
    let fixture = many_hits(32, false);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let condition = "messages where before(messages where id:test:hit-000032) within 2s";
    for query in [
        condition.to_owned(),
        format!("{condition} | sort by at desc"),
    ] {
        let program = crate::query::compile(&query, &options_for_search()).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(rows.len(), 32, "{query}");
        assert!(
            rows.iter().all(|row| row["id"] != "test:hit-000032"),
            "{query}"
        );
    }
}

/// A read stopped while the index reads a row for ranking is a stopped
/// read, at whichever step it stops: the interrupt reaches the statement
/// the index runs for itself as well as the search's own.
#[test]
fn a_search_stopped_inside_the_index_is_a_stopped_read() {
    use crate::{cancellation::Cancellation, read::limit::ReadLimit};
    let fixture = many_hits(512, false);
    let pool = fixture.reads().unwrap();
    let program = crate::query::compile("messages where needle", &options_for_search()).unwrap();
    for stop_at in (200..6000u64).step_by(7) {
        let cancellation = Cancellation::default();
        let limit = ReadLimit::without_deadline(cancellation.clone());
        let outcome = limit.scope(|| {
            let mut reader = pool.reader().unwrap();
            let steps = Arc::new(AtomicU64::new(0));
            let (counter, stop) = (Arc::clone(&steps), cancellation.clone());

            reader
                .conn_mut()
                .unwrap()
                .progress_handler(
                    1,
                    Some(move || {
                        let reached = counter.fetch_add(1, Ordering::Relaxed) + 1 == stop_at;
                        if reached {
                            stop.cancel();
                        }
                        reached
                    }),
                )
                .unwrap();
            let outcome = reader
                .query_page(&program, None)
                .map(|page| page.rows.len());
            // Reader::drop removes the handler before returning the
            // connection. Reopening a cancelled read here is itself refused.
            drop(reader);
            (outcome, steps.load(Ordering::Relaxed))
        });
        match outcome {
            (Err(crate::StoreError::ReadCancelled), _) => {}
            // The page was complete before the step was reached.
            (Ok(_), steps) if steps < stop_at => {}
            other => panic!("stopped at step {stop_at}: {other:?}"),
        }
    }
}

/// One session per entry of `calls_at`, each with one answered shell call
/// at that time running `cargo build crates/needle-path`.
fn path_history(calls_at: &[i64]) -> WriterArchive {
    let mut fixture = WriterArchive::new();
    for (n, at) in calls_at.iter().enumerate() {
        let session = format!("test:path-{n}");
        let call = format!("{session}-call");
        let mut asked = said(
            &session,
            &format!("{session}-m"),
            Role::Assistant,
            Some(*at),
            "",
        );
        asked.blocks = vec![shell_block(&call, "cargo build crates/needle-path")];
        let mut answer = said(
            &session,
            &format!("{session}-r"),
            Role::User,
            Some(at + 1),
            "",
        );
        answer.blocks = vec![crate::fixture::writer::result_block(
            &call,
            polylogue_model::ToolOutcome::Ok,
            "ok",
        )];
        fixture.write_session(
            Session::new(SessionId::parse(&session).unwrap(), SessionKind::Main),
            vec![asked, answer],
        );
    }
    fixture
}

/// A `command:` (or `path:`) under a time window tests the window's calls,
/// so matching calls outside the window add no work however many there are.
#[test]
fn a_tool_text_condition_in_a_window_reads_the_window_not_the_history() {
    let recent = 1_790_000_000_000; // 2026-09-21
    let steps = [100, 1000].map(|old| {
        let mut times = vec![recent];
        times.extend((0..old).map(|n| 1_000 + n));
        let fixture = path_history(&times);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let program = crate::query::compile(
            "tool_calls where command:needle-path since:2026-09-01",
            &options_for_search(),
        )
        .unwrap();
        let (rows, steps) = counted(&reader, || reader.query_rows(&program).unwrap());
        assert_eq!(rows.len(), 1, "{rows:?}");
        steps
    });
    assert!(
        steps[1] <= steps[0] + steps[0] / 10,
        "window work grew with history: {steps:?}"
    );
}

#[test]
fn session_conjunction_counts_require_one_output_before_and_after_summary() {
    use crate::fixture::writer::bash;

    let mut fixture = WriterArchive::new();
    let mut apart = bash("apart", 1, 1000, "exit 1", false, "left alone");
    apart.extend(bash("apart", 2, 2000, "exit 1", false, "right alone"));
    // Hold back summaries while the output index catches up.
    let pause = fixture.writer.sender().pause_summary_for_test();
    fixture.write_underived("apart", apart);
    pause.wait().unwrap();
    fixture.write_underived(
        "together",
        bash("together", 1, 1000, "exit 1", false, "left and right"),
    );
    fixture.writer.finish_search().unwrap();
    let check = || {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        for conditions in [
            "outcome:error session.output:left session.output:right",
            "(session.output:right outcome:error) session.output:left",
        ] {
            let query = format!("tool_calls where {conditions}");
            let mut opts = options();
            opts.fields = vec!["session.id".into()];
            let program = crate::query::compile(&query, &opts).unwrap();
            let rows = pages(&reader, &program);
            assert_eq!(rows.len(), 1, "{query}");
            assert_eq!(rows[0]["session_id"], "claude-code:together");
            assert_eq!(
                group_rows(&reader, &format!("{query} | count")),
                [serde_json::json!({"count":1})]
            );
            assert_eq!(
                group_rows(&reader, &format!("{query} | group by tool | count")),
                [serde_json::json!({"tool":"Bash","count":1})]
            );
        }
    };
    assert_eq!(fixture.writer.summaries_pending().unwrap(), 2);
    check();
    pause.release();
    fixture.writer.summarize().unwrap();
    assert_eq!(fixture.writer.summaries_pending().unwrap(), 0);
    check();
}

#[test]
fn session_conjunction_counts_on_ranked_hits_respect_the_whole_window() {
    use polylogue_model::{Precision, SourceTime, Timestamp};

    let mut fixture = WriterArchive::new();
    let mut session = session_of("test:span", SessionKind::Main);
    session.offer_start(SourceTime::intrinsic(
        Timestamp::from_unix_ms(1000).unwrap(),
        Precision::Instant,
    ));
    fixture.write_session(
        session,
        vec![
            said("test:span", "test:early", Role::User, Some(1000), "needle"),
            said("test:span", "test:late", Role::User, Some(9000), "needle"),
        ],
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options_for_search();
    opts.page_size = Some(1);
    for (since, until, expected) in [(6, 4, &[][..]), (4, 6, &["test:late", "test:early"][..])] {
        let query = format!(
            "messages where needle session.since:1970-01-01T00:00:0{since}Z session.until:1970-01-01T00:00:0{until}Z"
        );
        for (suffix, ids_expected) in [
            ("", expected),
            (" | offset 1", expected.get(1..).unwrap_or_default()),
        ] {
            let text = format!("{query}{suffix}");
            let program = crate::query::compile(&text, &opts).unwrap();
            assert_eq!(ids(&pages(&reader, &program)), ids_expected, "{text}");
            assert_eq!(
                reader.query_count(&program).unwrap(),
                Some((ids_expected.len() as u64, 0)),
                "{text}"
            );
        }
    }
}

#[test]
fn logical_activity_survives_projection_compound_order_and_cuts() {
    let mut fixture = WriterArchive::new();
    fixture
        .links
        .push(link(LinkKind::Resume, "test:root", "test:later"));
    for (id, at) in [
        ("test:root", 1000),
        ("test:other", 5000),
        ("test:later", 9000),
    ] {
        fixture.write_session(
            session_of(id, SessionKind::Main),
            vec![prompt(id, &format!("{id}-msg"), at)],
        );
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let root = ("test:root", 9000);
    let other = ("test:other", 5000);
    for (query, expected) in [
        ("sessions", vec![root, other]),
        ("sessions | sort by last_active desc | limit 1", vec![root]),
        (
            "sessions | sort by last_active desc, id | limit 1",
            vec![root],
        ),
        (
            "sessions | sort by last_active desc, id | offset 1",
            vec![other],
        ),
        ("sessions | sort by last_active, id", vec![other, root]),
        (
            "sessions | sort by last_active desc, id | fields id, last_active",
            vec![root, other],
        ),
        (
            "sessions where physical:true | sort by last_active desc, id",
            vec![("test:later", 9000), other, ("test:root", 1000)],
        ),
    ] {
        for fields in [vec![], vec!["id".into(), "last_active".into()]] {
            let mut opts = options();
            opts.fields = fields;
            let program = crate::query::compile(query, &opts).unwrap();
            let rows = pages(&reader, &program);
            let actual: Vec<_> = rows
                .iter()
                .map(|row| {
                    (
                        row[program.column_slot("id")].as_str().unwrap(),
                        row[program.column_slot("last_active")].as_i64().unwrap(),
                    )
                })
                .collect();
            assert_eq!(actual, expected, "{query} {:?}", opts.fields);
        }
    }

    // Re-reading accepted native cells starts with a physical reference.
    // The logical activity must still come from the continuation.
    let mut opts = options();
    opts.fields = vec!["id".into(), "last_active".into()];
    let program = crate::query::compile("sessions", &opts).unwrap();
    let mut current = vec![];
    reader
        .visit_current_rows::<crate::StoreError>(
            program.unit,
            program.current_fields.as_deref().unwrap(),
            &program.columns,
            &opts,
            &[polylogue_model::Reference::parse("session:test:root").unwrap()],
            |_, row, _| {
                current.push(row);
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )
        .unwrap();
    assert_eq!(
        current,
        [serde_json::json!({"id":"test:root", "last_active":"1970-01-01T00:00:09Z"})]
    );
}

#[test]
fn prose_conjunction_requires_one_block_even_in_one_message() {
    let mut f = WriterArchive::new();
    let session = "test:room";
    let block = |s: &str| Block::Text { text: s.into() };
    f.write_session(
        session_of(session, SessionKind::Main),
        vec![
            message_in(
                session,
                "test:split",
                Role::User,
                1000,
                vec![block("orchard"), block("plum")],
            ),
            message_in(
                session,
                "test:whole",
                Role::User,
                2000,
                vec![block("plum in orchard")],
            ),
        ],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in [
        "messages where orchard plum",
        "messages where plum | where orchard",
    ] {
        let program = crate::query::compile(query, &options_for_search()).unwrap();
        let rows = reader.query_rows(&program).unwrap();
        assert_eq!(
            rows.iter().map(|row| &row["id"]).collect::<Vec<_>>(),
            ["test:whole"]
        );
        assert_eq!(reader.query_count(&program).unwrap(), Some((1, 0)));
    }
}

#[test]
fn a_proven_first_prose_page_stops_the_scope_probe() {
    let mut f = WriterArchive::new();
    let id = "test:rank";
    f.write_session(
        session_of(id, SessionKind::Main),
        (0..512)
            .map(|i| {
                let text = format!("needle {}item{i}", "extra ".repeat(i.min(10)));
                search_message(id, &format!("test:item-{i}"), Some(1000), &text, false)
            })
            .collect(),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let visits = Arc::new(AtomicU64::new(0));
    let calls = visits.clone();
    reader
        .conn()
        .unwrap()
        .create_scalar_function(
            "visit_scope",
            0,
            rusqlite::functions::FunctionFlags::SQLITE_UTF8,
            move |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            },
        )
        .unwrap();
    let mut program = crate::query::compile(
        "messages where needle role:assistant",
        &options_for_search(),
    )
    .unwrap();
    program.page_size = 2;
    let scope = program
        .statements
        .search
        .as_mut()
        .unwrap()
        .scope
        .as_mut()
        .unwrap();
    scope.units = format!("SELECT * FROM ({}) WHERE visit_scope()", scope.units);
    let mut exhaustive = program.clone();
    exhaustive.statements.search = None;
    let actual = reader.query_page(&program, None).unwrap();
    let expected = reader.query_page(&exhaustive, None).unwrap();
    assert_eq!(result(&actual.rows), result(&expected.rows));
    assert!(actual.more);
    assert_eq!(visits.load(Ordering::Relaxed), 257);
}

#[test]
fn ranked_prose_can_finish_inside_a_score_tie_only_with_an_older_boundary() {
    let mut f = WriterArchive::new();
    let messages = (0..640)
        .map(|i| {
            let at = match i {
                0..=4 => None,
                500..=510 => Some(500),
                _ => Some(i),
            };
            search_message("test:s", &format!("test:t{i:03}"), at, "needle", false)
        })
        .collect();
    f.write_session(session_of("test:s", SessionKind::Main), messages);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut page = crate::query::compile("messages where needle", &options_for_search()).unwrap();
    page.page_size = 100;
    let mut full = page.clone();
    assert!(full.statements.search.take().is_some());
    let (first, short_steps) = counted(&reader, || reader.query_page(&page, None).unwrap());
    let (expected, full_steps) = counted(&reader, || reader.query_page(&full, None).unwrap());
    assert_eq!(result(&first.rows), result(&expected.rows));
    assert!(
        short_steps < full_steps,
        "prefix {short_steps} vs full {full_steps}"
    );
    // Cut through an exact score/time tie: identity still decides the page,
    // including the final untimed messages and every following cursor.
    page.page_size = 133;
    let all = reader.query_rows(&full).unwrap();
    assert_eq!(result(&pages(&reader, &page)), result(&all));
}

#[test]
fn ranked_sessions_use_the_chosen_hit_time_to_bound_equal_scores() {
    let mut f = WriterArchive::new();
    many_sessions(&mut f, "/work", 256, 20000000, |session, n, at| {
        vec![
            search_message(
                session,
                &format!("test:match-{n}"),
                Some(at),
                "needle",
                false,
            ),
            search_message(
                session,
                &format!("test:other-{n}"),
                Some(42000000 - at),
                "other",
                false,
            ),
        ]
    });
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut page = crate::query::compile("needle", &options_for_search()).unwrap();
    page.page_size = 20;
    let mut full = page.clone();
    assert!(full.statements.search.take().is_some());
    let (first, short_steps) = counted(&reader, || reader.query_page(&page, None).unwrap());
    let (expected, full_steps) = counted(&reader, || reader.query_page(&full, None).unwrap());
    assert_eq!(result(&first.rows), result(&expected.rows));
    assert_eq!(first.rows[0]["id"], "test:many-255");
    eprintln!("equal relevance session page: prefix {short_steps} vs full {full_steps}");
    assert!(
        short_steps < full_steps,
        "prefix {short_steps} vs full {full_steps}"
    );
}

#[test]
fn command_counts_obey_message_marks_hidden_sessions_and_scopes() {
    use crate::fixture::writer::bash;
    let mut f = WriterArchive::new();
    for session in ["open", "marked", "hidden"] {
        let calls = (1..=4)
            .flat_map(|i| {
                let mut rows = bash(
                    session,
                    i,
                    i64::from(i) * 1000,
                    if i == 4 {
                        "GiT STATUS"
                    } else {
                        "git status --short"
                    },
                    true,
                    "ok",
                );
                if let Block::ToolCall { path, .. } = &mut rows[0].blocks[0] {
                    *path = Some("/demo/Git Status".into());
                }
                rows
            })
            .collect();
        f.write(session, calls);
    }
    f.note("hidden", None, None, "session:claude-code:hidden");
    f.writer.stop();
    let db = crate::archive::open_write(&f.archive.index_db(), 16).unwrap();
    db.execute_batch(
        "UPDATE message SET on_active_path=0 WHERE pk=(
          SELECT b.message_pk FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
          JOIN session s ON s.pk=t.session_pk WHERE s.id='claude-code:marked' ORDER BY t.at LIMIT 1);
        UPDATE message SET duplicate_of='another' WHERE pk=(
          SELECT b.message_pk FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
          JOIN session s ON s.pk=t.session_pk WHERE s.id='claude-code:marked' ORDER BY t.at LIMIT 1 OFFSET 1);",
    ).unwrap();
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let mut opts = options_for_search();
    // Reordering a complete set of defaults neither changes the count
    // nor forces the joined fallback. Lifting visibility does change it.
    use crate::query::compile::{Methods, lower_bound, lower_with_methods};
    let aggregate = polylogue_query::compile("tool_calls | count", &opts).unwrap();
    let mut group = aggregate.bound(&opts).unwrap();
    let original = lower_bound(&aggregate, Some(&group), &opts).unwrap();
    group.selection.as_mut().unwrap().defaults.plain.reverse();
    let reversed = lower_bound(&aggregate, Some(&group), &opts).unwrap();
    assert_eq!(original.statements.selected, reversed.statements.selected);
    opts.fields = vec!["command".into()];
    opts.page_size = Some(2);
    let plan = polylogue_query::compile(r#"tool_calls where command:"git status""#, &opts).unwrap();
    let mut bound = plan.bound(&opts).unwrap();
    let direct = lower_bound(&plan, Some(&bound), &opts).unwrap();
    let count = direct.statements.count(false);
    let mut defaults = bound.selection.as_ref().unwrap().defaults.plain.clone();
    for _ in 0..defaults.len() {
        defaults.rotate_left(1);
        bound
            .selection
            .as_mut()
            .unwrap()
            .defaults
            .plain
            .clone_from(&defaults);
        let reordered = lower_bound(&plan, Some(&bound), &opts).unwrap();
        assert_eq!(reordered.statements.count(false), count);
        assert_eq!(r.query_count(&reordered).unwrap(), Some((6, 0)));
    }
    bound
        .selection
        .as_mut()
        .unwrap()
        .defaults
        .plain
        .retain(|id| *id != polylogue_query::defaults::DefaultId::Visible);
    let all = lower_bound(&plan, Some(&bound), &opts).unwrap();
    assert_eq!(r.query_count(&all).unwrap(), Some((10, 0)));
    assert_eq!(r.query_keys(&all).unwrap().len(), 10);
    let restricted = lower_with_methods(
        &plan,
        None,
        &opts,
        &plan.bindings().saved_results,
        Methods::Condition("cwd:/missing"),
    )
    .unwrap();
    assert_eq!(r.query_count(&restricted).unwrap(), Some((0, 0)));
    assert!(r.query_keys(&restricted).unwrap().is_empty());
    assert!(pages(&r, &restricted).is_empty());

    // More alternatives than SQLite allows compound SELECTs or nested
    // SQL expressions. Both matching terms hit every visible call.
    let mut alternatives = (0..1200).map(|i| format!("missing{i}")).collect::<Vec<_>>();
    alternatives.extend(["git".into(), "status".into()]);
    let query = format!("tool_calls where command:({})", alternatives.join("|"));
    let many = crate::query::compile(&query, &opts).unwrap();
    assert_eq!(r.query_count(&many).unwrap(), Some((6, 0)));
    assert_eq!(pages(&r, &many).len(), 6);

    for (condition, expected) in [
        (r#"command:"git status""#, 6),
        (r#"path:"git status""#, 6),
        ("command:(git|status)", 6),
        ("path:(git|status)", 6),
        ("command:(short|demo)", 4),
        ("command:(git|it)", 6),
        ("path:(short|missing)", 0),
        (r#"command:"git status" session:claude-code:marked"#, 2),
        (r#"session:claude-code:marked command:"git status""#, 2),
        (
            r#"command:"git status" | where session:claude-code:marked"#,
            2,
        ),
        (
            r#"session:claude-code:marked | limit 1 | where command:"git status""#,
            1,
        ),
        (r#"command:"git status" path:demo"#, 6),
        (r#"path:demo command:"git status""#, 6),
        (r#"command:"git status" path:short"#, 0),
        (r#"command:"demo""#, 0),
        (r#"command:"git status" command:short"#, 4),
        (r#"command:"status --short""#, 4),
        (r#"command:"git status" idx >= 0"#, 6),
        (r#"command:"git status" since:2026-01-01"#, 0),
    ] {
        let query = format!("tool_calls where {condition}");
        let program = crate::query::compile(&query, &opts).unwrap();
        assert_eq!(
            r.query_count(&program).unwrap(),
            Some((expected, 0)),
            "{condition}"
        );
        let mut shown: Vec<_> = pages(&r, &program)
            .iter()
            .map(|row| row["_pk"].as_i64().unwrap())
            .collect();
        assert_eq!(shown.len() as u64, expected, "{condition}");
        let mut members = r.query_keys(&program).unwrap();
        members.sort_unstable();
        shown.sort_unstable();
        assert_eq!(members, shown, "{condition}");
        assert_eq!(
            group_rows(&r, &format!("{query} | count"))[0]["count"],
            expected,
            "{condition}"
        );
    }
}
