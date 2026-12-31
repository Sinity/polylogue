use super::*;
use crate::fixture::writer::{event, link, shell_block};
use crate::query::ast::Unit;
use polylogue_model::{
    ErrorReason, Json, LinkKind, MessageId, Reference, Usage,
    annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
    user::UserWrite,
};

mod parent_cost;
mod triage;

fn all_columns_options() -> crate::query::Options {
    let mut opts = super::options();
    opts.fields.clear();
    opts
}

fn rows(f: &WriterArchive, text: &str, fields: &[&str]) -> Vec<Value> {
    let mut opts = all_columns_options();
    opts.fields = fields.iter().map(|s| (*s).into()).collect();
    opts.page_size = Some(100);
    let program = crate::query::compile(text, &opts).unwrap_or_else(|e| panic!("{text}: {e}"));
    let mut rows = f
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .query_rows(&program)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    for row in &mut rows {
        present(&program, row).unwrap();
    }
    rows
}
fn statement(kind: AnnotationKind, value: &str, links: &[(LinkRole, String)]) -> NewAnnotation {
    NewAnnotation {
        kind,
        key: None,
        value: Some(Json::String(value.into())),
        valid_until: None,
        links: links
            .iter()
            .map(|(role, r)| NewAnnotationLink {
                role: *role,
                reference: Reference::parse(r).unwrap(),
            })
            .collect(),
    }
}
fn session_of(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

/// A message `id` of `session` (full IDs) holding `text`.
fn said(session: &str, id: &str, role: Role, at: i64, text: &str) -> Message {
    message_in(
        session,
        id,
        role,
        at,
        vec![Block::Text { text: text.into() }],
    )
}

/// The session `id` (a full ID), holding one model message.
fn session(f: &mut WriterArchive, id: &str) {
    f.write_session(
        session_of(id),
        vec![said(
            id,
            &format!("{id}-said"),
            Role::Assistant,
            1_000,
            "work",
        )],
    );
}

/// A model in the built-in price catalog at 250 nano-USD an input token.
const PRICED: &str = "claude-3-haiku-20240307";

/// A response `id` of `session` at `at` ms whose API-equivalent cost is
/// `nusd`, a multiple of 250: input tokens of [`PRICED`] and no output.
fn priced(session: &str, id: &str, at: i64, nusd: i64) -> Message {
    let mut m = said(session, id, Role::Assistant, at, "priced");
    m.model = Some(PRICED.into());
    m.usage = Usage {
        input: Some(u64::try_from(nusd / 250).unwrap()),
        output: Some(0),
        ..Usage::default()
    };
    m
}

/// Shell call `n` of `session` running `command` at `at` ms and its
/// result: passed, or failed with exit code 1.
fn run(session: &str, n: u32, at: i64, command: &str, ok: bool) -> Vec<Message> {
    let call = format!("call-{n}");
    let (outcome, output) = if ok {
        (ToolOutcome::Ok, "passed")
    } else {
        (
            ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(1)),
            },
            "failure",
        )
    };
    let mut result = message_in(
        session,
        &format!("{session}-result-{n}"),
        Role::User,
        at,
        vec![result_block(&call, outcome, output)],
    );
    result.prompt_kind = Some(polylogue_model::PromptKind::Harness);
    vec![
        message_in(
            session,
            &format!("{session}-call-{n}"),
            Role::Assistant,
            at,
            vec![shell_block(&call, command)],
        ),
        result,
    ]
}

/// A hook event of `session` (a full ID) of `kind` at `at` ms with `data`.
fn hook(session: &str, kind: &str, at: i64, data: Value) -> polylogue_model::Event {
    let mut line = event(
        session,
        &format!("{}{kind}", polylogue_model::live::HOOK_PREFIX),
        at,
        None,
    );
    line.data = data;
    line
}

#[test]
fn request_field_matches_every_row_of_one_write() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    // The writer's outcome names the request's first write
    // (`<request>.1`); the request is the one this test sends.
    let request = "two-notes";
    f.writer
        .archive()
        .user(crate::fixture::authored::operator_request(
            request.into(),
            UserWrite::Assert {
                annotations: vec![
                    statement(
                        AnnotationKind::Note,
                        "first",
                        &[(LinkRole::About, "session:test:work".into())],
                    ),
                    statement(
                        AnnotationKind::Note,
                        "second",
                        &[(LinkRole::About, "session:test:work".into())],
                    ),
                ],
            },
        ))
        .unwrap();
    let got = rows(
        &f,
        &format!("annotations where request:{request} | sort by id"),
        &["id", "value"],
    );
    assert_eq!(
        got.iter()
            .map(|x| x["value"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert!(
        rows(
            &f,
            &format!("annotations where request:{request}x"),
            &["id"]
        )
        .is_empty()
    );
}

#[test]
fn links_to_matches_supports_links_and_ignores_about_links() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    let target = f.note("note", None, Some("original"), "session:test:work");
    let linked = f
        .user(UserWrite::Assert {
            annotations: vec![statement(
                AnnotationKind::Note,
                "support",
                &[
                    (LinkRole::About, "session:test:work".into()),
                    (LinkRole::Supports, format!("annotation:{target}@{target}")),
                ],
            )],
        })
        .unwrap();
    assert_eq!(
        rows(
            &f,
            &format!("annotations where links_to:annotation:{target}"),
            &["id"]
        )[0]["id"],
        linked
    );
    assert!(
        rows(&f, "annotations where links_to:session:test:work", &["id"]).is_empty(),
        "about links do not satisfy links_to"
    );
}

#[test]
fn a_session_counts_open_items_and_corrections_about_anything_inside_it() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    session(&mut f, "test:other");
    // One reference of each kind that lies in the session, and one outside it.
    let inside = [
        "session:test:work",
        "message:test:work-m",
        "block:test:work-m#0",
        "span:message:test:work-m#b=0-2",
        "span:block:test:work-m#0#c=0-2",
        "tool:test:work#call-1",
    ];
    for kind in [AnnotationKind::Question, AnnotationKind::Correction] {
        for target in inside.into_iter().chain(["session:test:other"]) {
            f.user(UserWrite::Assert {
                annotations: vec![statement(kind, target, &[(LinkRole::About, target.into())])],
            })
            .unwrap();
        }
    }
    // The message arrives after the annotations that name it and its parts.
    f.write_session(
        session_of("test:work"),
        vec![said(
            "test:work",
            "test:work-m",
            Role::Assistant,
            2_000,
            "work",
        )],
    );
    let found = rows(&f, "sessions", &["id", "open_items", "corrections"]);
    let counts: Vec<_> = found
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap(),
                row["open_items"].as_i64().unwrap(),
                row["corrections"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(counts.len(), 2);
    assert!(counts.contains(&("test:work", 6, 6)), "{counts:?}");
    assert!(counts.contains(&("test:other", 1, 1)), "{counts:?}");
}

#[test]
fn answered_and_open_follow_links() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    let query_id = f
        .user(UserWrite::Assert {
            annotations: vec![statement(
                AnnotationKind::Question,
                "why?",
                &[(LinkRole::About, "session:test:work".into())],
            )],
        })
        .unwrap();
    assert_eq!(
        rows(&f, "annotations where kind:question open:true", &["id"])[0]["id"],
        query_id
    );
    assert_eq!(
        rows(
            &f,
            "annotations where kind:question answered:false",
            &["id"]
        )[0]["id"],
        query_id
    );
    f.user(UserWrite::Assert {
        annotations: vec![statement(
            AnnotationKind::Note,
            "because",
            &[
                (LinkRole::About, format!("annotation:{query_id}@{query_id}")),
                (
                    LinkRole::RepliesTo,
                    format!("annotation:{query_id}@{query_id}"),
                ),
            ],
        )],
    })
    .unwrap();
    assert!(rows(&f, "annotations where kind:question open:true", &["id"]).is_empty());
    assert_eq!(
        rows(&f, "annotations where kind:question answered:true", &["id"])[0]["id"],
        query_id
    );
    let blocker = f
        .user(UserWrite::Assert {
            annotations: vec![statement(
                AnnotationKind::Problem,
                "blocked",
                &[
                    (LinkRole::About, "session:test:work".into()),
                    (LinkRole::About, format!("annotation:{query_id}@{query_id}")),
                    (
                        LinkRole::Blocks,
                        format!("annotation:{query_id}@{query_id}"),
                    ),
                ],
            )],
        })
        .unwrap();
    assert_eq!(
        rows(
            &f,
            &format!("annotations where id:{query_id} open:true"),
            &["id"]
        )[0]["id"],
        query_id
    );
    f.user(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::parse(&format!("annotation:{blocker}@{blocker}")).unwrap()],
        reason: None,
    })
    .unwrap();
    assert!(
        rows(
            &f,
            &format!("annotations where id:{query_id} open:true"),
            &["id"]
        )
        .is_empty()
    );
}

#[test]
fn judged_unknown_includes_an_unjudged_revision() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    let note = f.note("note", None, Some("unreviewed"), "session:test:work");
    assert_eq!(
        rows(&f, "annotations where judged:unknown", &["id"])[0]["id"],
        note
    );
}

/// Distinct inputs whose native IDs have predictable, unique prefixes.
fn indexed_sessions(count: usize) -> WriterArchive {
    let mut archive = WriterArchive::new();
    archive.write_many(
        (0..count)
            .map(|n| {
                let id = format!("test:{n:08x}-0000-4000-8000-000000000000");
                let message = said(&id, &format!("{id}-m"), Role::User, 1_000, "recorded");
                (session_of(&id), vec![message])
            })
            .collect(),
    );
    archive
}

/// A native ID, a prefix of one and an `origin:prefix` each name their
/// session through the index on session IDs: resolving one costs the same
/// however many sessions there are.
#[test]
fn an_id_prefix_names_its_session_without_reading_the_others() {
    let mut work = Vec::new();
    for sessions in [48, 384] {
        let f = indexed_sessions(sessions);
        let mut opts = all_columns_options();
        opts.fields = vec!["id".into()];
        opts.page_size = Some(100);
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut steps = Vec::new();
        for query in [
            "sessions where 0000002a",
            "sessions where 0000002a-0000-4000-8000-000000000000",
            "sessions where test:0000002a",
        ] {
            let program = crate::query::compile(query, &opts).unwrap();
            let (rows, took) =
                super::search::counted(&reader, || reader.query_page(&program, None).unwrap().rows);
            assert_eq!(
                rows.iter()
                    .map(|row| row["id"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                ["test:0000002a-0000-4000-8000-000000000000"],
                "{query}"
            );
            steps.push(took);
        }
        // A prefix two sessions share names neither.
        let shared = crate::query::compile("sessions where 0000002", &opts);
        assert!(
            shared.is_err() || {
                let program = shared.unwrap();
                reader.query_page(&program, None).is_err()
                    || reader.query_page(&program, None).unwrap().rows.len() != 1
            }
        );
        work.push(steps);
    }
    for query in 0..3 {
        assert!(
            work[1][query] * 2 < work[0][query] * 3,
            "48 to 384 sessions: {work:?}"
        );
    }
}

/// Whether a session ends open reads that session's calls: not its other
/// messages, and not the open calls of other sessions. The index holds no
/// planner statistics here, as a served index holds none.
#[test]
fn ends_open_reads_a_sessions_own_calls() {
    let mut work = Vec::new();
    for size in [64, 1024] {
        let mut f = WriterArchive::new();
        // A long answered session with no call at all.
        f.write_session(
            session_of("test:quiet"),
            (0..size)
                .map(|n| {
                    said(
                        "test:quiet",
                        &format!("test:quiet-{n:04}"),
                        Role::Assistant,
                        1_000 + n,
                        "recorded",
                    )
                })
                .collect(),
        );
        // Another whose every call is still open.
        f.write_session(
            session_of("test:busy"),
            (0..size)
                .map(|n| {
                    let mut m = said(
                        "test:busy",
                        &format!("test:busy-{n:04}"),
                        Role::Assistant,
                        1_000 + n,
                        "recorded",
                    );
                    m.blocks
                        .push(shell_block(&format!("call-{n}"), "cargo test"));
                    m
                })
                .collect(),
        );
        let mut opts = all_columns_options();
        opts.fields = vec!["id".into()];
        opts.page_size = Some(100);
        let program = crate::query::compile("sessions where ends_open:true", &opts).unwrap();
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let (rows, steps) =
            super::search::counted(&reader, || reader.query_page(&program, None).unwrap().rows);
        assert_eq!(
            rows.iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["test:busy"]
        );
        work.push(steps);
    }
    assert!(
        work[1] * 2 < work[0] * 3,
        "64 to 1,024 messages and open calls per session: {work:?}"
    );
}

#[test]
fn ends_open_each_fact() {
    let mut f = WriterArchive::new();
    for id in ["prompt", "tool", "todo", "partial", "handoff", "done"] {
        let session = format!("test:{id}");
        let mut m = said(
            &session,
            &format!("test:{id}-m"),
            if id == "prompt" {
                Role::User
            } else {
                Role::Assistant
            },
            1_000,
            "recorded",
        );
        match id {
            // A call with no result: its outcome is unknown.
            "tool" => m.blocks.push(shell_block("call-1", "cargo test")),
            // The harness's in-progress todo item, from the hooks of a
            // finished TodoWrite call.
            "todo" => {
                let call = serde_json::json!({
                    "tool_name": "TodoWrite",
                    "tool_input": {"todos": [{"content": "next item", "status": "in_progress"}]},
                });
                f.events
                    .push(hook(&session, "pre_tool_use", 1_000, call.clone()));
                f.events.push(hook(&session, "post_tool_use", 1_001, call));
            }
            _ => {}
        }
        f.write_session(session_of(&session), vec![m]);
        match id {
            "partial" => {
                f.note("outcome", None, Some("partial"), "session:test:partial");
            }
            "handoff" => {
                f.note("handoff", None, Some("continue"), "session:test:handoff");
            }
            _ => {}
        }
    }
    let got = rows(&f, "sessions where ends_open:true | sort by id", &["id"]);
    assert_eq!(
        got.iter()
            .map(|x| x["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "test:handoff",
            "test:partial",
            "test:prompt",
            "test:todo",
            "test:tool"
        ]
    );
}

/// A failure is recovered by a later passing run of the same command
/// (docs/measures.md, tool outcomes); a later failure is not recovery.
#[test]
fn a_failure_is_recovered_only_by_a_later_success() {
    let mut f = WriterArchive::new();
    let mut messages = vec![said("test:work", "test:work-m", Role::Assistant, 0, "work")];
    for (n, (command, ok, at)) in [
        ("cargo test", false, 1),
        ("cargo test", false, 2),
        ("cargo build", false, 3),
        ("cargo build", true, 4),
    ]
    .into_iter()
    .enumerate()
    {
        messages.extend(run("test:work", u32::try_from(n).unwrap(), at, command, ok));
    }
    f.write_session(session_of("test:work"), messages);
    let got = rows(&f, "sessions where id:test:work", &["unrecovered_failures"]);
    assert_eq!(got[0]["unrecovered_failures"], 1);
}

#[test]
fn triage_score_sums_named_facts() {
    let mut f = WriterArchive::new();
    let mut messages = vec![said("test:work", "test:work-m", Role::Assistant, 0, "work")];
    for n in 0..3 {
        messages.extend(run("test:work", n, i64::from(n), "cargo test", false));
    }
    f.write_session(session_of("test:work"), messages);
    for _ in 0..3 {
        f.note("correction", None, Some("correction"), "session:test:work");
    }
    f.note("question", None, Some("open question"), "session:test:work");
    let got = rows(
        &f,
        "sessions where id:test:work",
        &[
            "unrecovered_failures",
            "failure_streak",
            "outlier",
            "corrections",
            "open_items",
            "triage_score",
        ],
    );
    assert_eq!(got[0]["unrecovered_failures"], 1);
    assert_eq!(got[0]["failure_streak"], 3);
    assert_eq!(got[0]["outlier"], false);
    assert_eq!(got[0]["corrections"], 3);
    assert_eq!(got[0]["open_items"], 1);
    assert_eq!(got[0]["triage_score"], 4);
    f.note("tag", Some("triaged"), None, "session:test:work");
    assert_eq!(
        rows(&f, "sessions where id:test:work", &["triage_score"])[0]["triage_score"],
        0
    );
    // A later model message, after the triage tag's time.
    f.write_session(
        session_of("test:work"),
        vec![said(
            "test:work",
            "test:work-later",
            Role::Assistant,
            1000,
            "more work",
        )],
    );
    assert_eq!(
        rows(&f, "sessions where id:test:work", &["triage_score"])[0]["triage_score"],
        4,
        "activity after triage exposes the remaining work again"
    );
}

#[test]
fn month_day_matches_across_years() {
    let mut f = WriterArchive::new();
    let mut messages = vec![];
    for (id, at) in [
        ("test:old", "2025-11-09T12:00:00Z"),
        ("test:new", "2026-11-09T12:00:00Z"),
        ("test:other", "2026-11-10T12:00:00Z"),
    ] {
        let at = at.parse::<jiff::Timestamp>().unwrap().as_millisecond();
        messages.push(said("test:work", id, Role::User, at, "date"));
    }
    f.write_session(session_of("test:work"), messages);
    assert_eq!(
        rows(&f, "messages where month_day:11-09 | sort by id", &["id"])
            .iter()
            .map(|x| x["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["test:new", "test:old"]
    );
}

#[test]
fn cost_with_parents_includes_prefix() {
    let mut f = WriterArchive::new();
    for (id, values, parent) in [
        (
            "a",
            vec![2_000_000_000, 3_000_000_000, 100_000_000_000],
            None,
        ),
        ("b", vec![5_000_000_000], Some(("test:a", "test:a-1"))),
        ("c", vec![7_000_000_000], Some(("test:b", "test:a-0"))),
    ] {
        let session = format!("test:{id}");
        if let Some((from, branch)) = parent {
            let mut fork = link(LinkKind::Fork, from, &session);
            fork.branch_point = Some(MessageId::parse(branch).unwrap());
            f.links.push(fork);
        }
        let messages = values
            .into_iter()
            .enumerate()
            .map(|(i, cost)| priced(&session, &format!("test:{id}-{i}"), 1_000, cost))
            .collect();
        f.write_session(session_of(&session), messages);
    }
    assert_eq!(
        rows(&f, "sessions where id:test:b", &["cost_with_parents"])[0]["cost_with_parents"],
        10
    );
    assert_eq!(
        rows(&f, "sessions where id:test:c", &["cost_with_parents"])[0]["cost_with_parents"],
        9,
        "a branch point in the inherited prefix excludes b's own message and a's tail"
    );
}

#[test]
fn alternate_true_admits_alternate_text() {
    use crate::fixture::{
        authored::operator_request,
        writer::{WriterArchive, message},
    };
    use polylogue_model::{
        AlternateKind, AlternateRelation, Block, NewAlternate, NewAlternatePart, PromptKind, Role,
    };
    let mut archive = WriterArchive::new();
    let mut harness = message(
        "harness",
        "work",
        Role::User,
        2,
        vec![Block::Text {
            text: "unikalny unikalny".into(),
        }],
    );
    harness.prompt_kind = Some(PromptKind::Harness);
    archive.write(
        "work",
        vec![
            message(
                "original",
                "work",
                Role::Assistant,
                1,
                vec![Block::Text {
                    text: "original text".into(),
                }],
            ),
            harness,
        ],
    );
    let source = "message:claude-code:work-original";
    let part = "block:claude-code:work-original#0";
    let hash = |reference: &str| {
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        reader
            .reference_hash(&Reference::parse(reference).unwrap())
            .unwrap()
            .unwrap()
    };
    let source_hash = hash(source);
    let translate = |id: &str, base: Option<&str>, source: &str, part: &str, body: &str| {
        archive
            .writer
            .archive()
            .user(operator_request(
                id.into(),
                UserWrite::Alternate {
                    alternate: NewAlternate {
                        base: base.map(str::to_owned),
                        source: source.into(),
                        source_hash: hash(source),
                        kind: AlternateKind::Translation,
                        from_lang: Some("en".into()),
                        to_lang: Some("pl".into()),
                        method: None,
                        parts: vec![NewAlternatePart {
                            of: part.into(),
                            of_hash: hash(part),
                            relation: AlternateRelation::Translates,
                            body: body.into(),
                        }],
                    },
                },
            ))
            .unwrap();
        archive.writer.flush_rows().unwrap();
    };
    translate("translated", None, source, part, "unikalny");
    let read = |text: &str| {
        let mut opts = all_columns_options();
        opts.origins = vec!["claude-code".into()];
        opts.fields = vec!["id".into()];
        let program = crate::query::compile(text, &opts).unwrap();
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        let mut rows = reader.query_rows(&program).unwrap();
        assert_eq!(
            reader.query_count(&program).unwrap(),
            Some((rows.len() as u64, 0)),
            "{text}"
        );
        for row in &mut rows {
            present(&program, row).unwrap();
        }
        rows
    };
    assert!(read("messages where unikalny").is_empty());
    assert_eq!(
        read("messages where alternate:true unikalny")[0]["id"],
        "claude-code:work-original"
    );
    assert_eq!(
        read("messages where lang:pl unikalny")[0]["id"],
        "claude-code:work-original"
    );
    assert_eq!(
        read("messages where lang:pl (unikalny OR missing)")[0]["id"],
        "claude-code:work-original"
    );
    assert!(read("messages where lang:pl NOT unikalny").is_empty());
    assert!(read("messages where lang:de unikalny").is_empty());
    assert_eq!(read("alternates where to_lang:pl").len(), 1);
    let assert_head = |expected: Option<&str>| {
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        let chosen = reader
            .selected_alternate(source, source_hash, &["translation:pl".into()], false)
            .unwrap();
        assert_eq!(chosen.as_ref().map(|v| v.id.as_str()), expected);
        let expected_rows = expected
            .into_iter()
            .map(|id| serde_json::json!({"id":id}))
            .collect::<Vec<_>>();
        assert_eq!(read("alternates where to_lang:pl"), expected_rows);
    };
    let revise = |id, base, body| translate(id, Some(base), source, part, body);
    let withdraw = |id: &str, target: &str| {
        archive
            .writer
            .archive()
            .user(operator_request(
                id.into(),
                UserWrite::WithdrawAnnotations {
                    targets: vec![Reference::parse(target).unwrap()],
                    reason: None,
                },
            ))
            .unwrap();
        archive.writer.flush_rows().unwrap();
    };
    assert_head(Some("translated"));
    revise("translated-next", "translated", "drugi");
    revise("translated-last", "translated-next", "trzeci");
    assert_head(Some("translated-last"));
    assert!(read("messages where alternate:true unikalny").is_empty());
    assert_eq!(read("messages where lang:pl trzeci").len(), 1);
    assert_eq!(read("alternates where current:false to_lang:pl").len(), 2);
    // A withdrawn intermediate revision remains transparent to its successor.
    withdraw("withdraw-middle", "alternate:translated@translated-next");
    assert_head(Some("translated-last"));
    assert!(read("messages where alternate:true unikalny").is_empty());
    assert_eq!(read("alternates where withdrawn:true to_lang:pl").len(), 1);
    withdraw("withdraw-last", "alternate:translated@translated-last");
    assert_head(Some("translated"));
    assert_eq!(read("messages where lang:pl unikalny").len(), 1);
    withdraw("withdraw-root", "alternate:translated");
    assert_head(None);
    assert!(read("messages where alternate:true unikalny").is_empty());
    assert!(read("messages where lang:pl unikalny").is_empty());
    withdraw("restore-root", "annotation:withdraw-root@withdraw-root");
    assert_head(Some("translated"));
    assert_eq!(read("messages where alternate:true unikalny").len(), 1);

    translate(
        "translated-harness",
        None,
        "message:claude-code:work-harness",
        "block:claude-code:work-harness#0",
        "unikalny",
    );
    assert!(read("messages where unikalny").is_empty());
    let translated = read("messages where lang:pl unikalny");
    assert_eq!(translated.len(), 2);
    // Identical translations score alike. The original harness prompt
    // supplies no prose match or score, even when a translation accepts it.
    assert!(translated[0]["rank"].is_number());
    assert_eq!(translated[0]["rank"], translated[1]["rank"]);

    // Standalone imports and local requests have independent ID spaces.
    // The withdrawal here has exactly the name of the harness alternate.
    withdraw("undo-last", "annotation:withdraw-last@withdraw-last");
    let assert_translation = |id: &str| {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader
                .selected_alternate(source, source_hash, &["translation:pl".into()], false)
                .unwrap()
                .unwrap()
                .id,
            id
        );
        let hits = crate::fixture::options::alternates_holding(&reader, "trzeci", "pl");
        let expected = usize::from(id == "translated-last");
        assert_eq!(hits.len(), expected);
        assert_eq!(read("messages where lang:pl trzeci").len(), expected);
        let current = read("alternates where current:true to_lang:pl");
        assert_eq!(current.len(), 2);
        assert!(current.iter().any(|row| row["id"] == id));
        assert!(current.iter().any(|row| row["id"] == "translated-harness"));
    };
    assert_translation("translated-last");
    use polylogue_model::annotation::{AnnotationFact, AnnotationLink};
    let mut imported = AnnotationFact::from_request(
        "translated-harness".into(),
        "translated-harness".into(),
        NewAnnotation {
            kind: AnnotationKind::Withdrawal,
            key: None,
            value: None,
            valid_until: None,
            links: vec![],
        },
        vec![AnnotationLink {
            role: LinkRole::Withdraws,
            reference: Reference::parse("alternate:translated@translated-last").unwrap(),
            seen_hash: None,
            quote: None,
            reading_version: None,
        }],
        &operator_request(
            "translated-harness".into(),
            UserWrite::WithdrawAnnotations {
                targets: vec![Reference::parse("alternate:translated@translated-last").unwrap()],
                reason: None,
            },
        ),
    );
    imported.via = polylogue_model::authorship::Channel::Import;
    archive
        .writer
        .archive()
        .restore_annotation(imported, None)
        .unwrap();
    archive.writer.flush_rows().unwrap();
    assert_translation("translated");
    withdraw(
        "undo-import",
        "annotation:translated-harness@translated-harness",
    );
    assert_translation("translated-last");
}

#[test]
fn queries_runs_results_units_list_rows() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    let plan = polylogue_query::plan::prepare(
        "sessions",
        &polylogue_query::Bindings {
            origins: vec!["test".into()],
            ..Default::default()
        },
    )
    .unwrap();
    f.saved_query("example", &plan);
    f.keep_result("018f0000-0000-7000-8000-000000000001","sessions",r#"{"unit":"sessions","columns":[{"name":"id","kind":"text"}],"rows":[{"id":"test:work"}]}"#);
    let named = rows(&f, "queries where name:*", &["name", "text", "query"]);
    assert_eq!(named.len(), 1);
    assert_eq!(named[0]["name"], "example");
    assert_eq!(named[0]["text"], "sessions");
    assert_eq!(named[0]["query"], format!("query:{}", plan.query_id()));
    let saved_result = rows(&f, "results", &["id", "query", "rows"]);
    assert_eq!(saved_result.len(), 1);
    assert_eq!(
        saved_result[0]["id"],
        "result:018f0000-0000-7000-8000-000000000001"
    );
    assert_eq!(saved_result[0]["rows"], 1);
    assert!(
        rows(&f, "runs", &["id", "query", "started_at"]).is_empty(),
        "the fixture has no executed run; listing must not invent one"
    );
}

#[test]
fn last_is_a_search_word() {
    let mut f = WriterArchive::new();
    for (id, text) in [("test:first", "last word"), ("test:second", "different")] {
        f.write_session(
            session_of(id),
            vec![said(id, &format!("{id}-m"), Role::User, 1_000, text)],
        );
    }
    assert_eq!(rows(&f, "last", &["id"])[0]["id"], "test:first");
}

#[test]
fn here_matches_worktrees_and_the_repository() {
    let mut f = WriterArchive::new();
    for (id, cwd, root) in [
        ("test:main", "/workspace/main/src", None),
        ("test:worktree", "/workspace/branch/src", None),
        (
            "test:clone",
            "/elsewhere/clone",
            Some((None, "shared-root")),
        ),
        // Its key is its remote; the scope holds only the root commit.
        (
            "test:remote",
            "/elsewhere/remote",
            Some((Some("git@example.org:op/morrow.git"), "shared-root")),
        ),
        (
            "test:stranger",
            "/elsewhere/stranger",
            Some((Some("git@example.org:op/acme.git"), "other-root")),
        ),
        ("test:other", "/workspace/mainly", None),
    ] {
        // A repository's root commit comes from a lookup of the directory
        // the session worked in.
        if let Some((remote, root)) = root {
            f.directories
                .push(crate::fixture::writer::checkout(cwd, remote, &[root]));
        }
        let mut session = session_of(id);
        session.offer_cwd(cwd);
        f.write_session(
            session,
            vec![said(
                id,
                &format!("{id}-said"),
                Role::Assistant,
                1_000,
                "work",
            )],
        );
    }
    let mut opts = all_columns_options();
    opts.page_size = Some(20);
    opts.fields = vec!["id".into()];
    opts.here = Some(polylogue_model::query_objects::HereScope {
        paths: vec!["/workspace/main".into(), "/workspace/branch".into()],
        repositories: vec!["root:shared-root".into()],
    });
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, expected) in [
        (
            "here | sort by id",
            vec!["test:clone", "test:main", "test:remote", "test:worktree"],
        ),
        (
            "repo:here | sort by id",
            vec!["test:clone", "test:main", "test:remote", "test:worktree"],
        ),
        ("cwd:here | sort by id", vec!["test:main", "test:worktree"]),
        (
            "NOT repo:here | sort by id",
            vec!["test:other", "test:stranger"],
        ),
    ] {
        let p = crate::query::compile(text, &opts).unwrap();
        let got = reader.query_rows(&p).unwrap();
        assert_eq!(
            got.iter()
                .map(|r| r["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            expected,
            "{text}"
        );
    }
}

#[test]
fn here_without_cwd_refused() {
    for text in ["here", "repo:here", "cwd:here"] {
        let error = crate::query::compile(text, &all_columns_options())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("here names the caller's repository")
                && error.contains("no working directory"),
            "{text}: {error}"
        );
    }
}

#[test]
fn goal_stays_open_until_a_current_reply_is_accepted() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:work");
    let goal = f
        .user(UserWrite::Assert {
            annotations: vec![statement(
                AnnotationKind::Goal,
                "finish",
                &[(LinkRole::About, "session:test:work".into())],
            )],
        })
        .unwrap();
    let reply = f
        .user(UserWrite::Assert {
            annotations: vec![statement(
                AnnotationKind::Note,
                "done",
                &[
                    (LinkRole::About, format!("annotation:{goal}@{goal}")),
                    (LinkRole::RepliesTo, format!("annotation:{goal}@{goal}")),
                ],
            )],
        })
        .unwrap();
    assert_eq!(
        rows(&f, "annotations where kind:goal open:true", &["id"])[0]["id"],
        goal
    );
    let then = rows(&f, "annotations where kind:note", &["created_at"])[0]["created_at"]
        .as_str()
        .unwrap()
        .to_owned();
    f.user(UserWrite::Assert {
        annotations: vec![NewAnnotation {
            kind: AnnotationKind::Judgment,
            key: Some("accepted".into()),
            value: None,
            valid_until: None,
            links: vec![NewAnnotationLink {
                role: LinkRole::About,
                reference: Reference::parse(&format!("annotation:{reply}@{reply}")).unwrap(),
            }],
        }],
    })
    .unwrap();
    assert!(rows(&f, "annotations where kind:goal open:true", &["id"]).is_empty());
    let before = format!("annotations where kind:goal seen_by:{then} open:true");
    assert_eq!(
        rows(&f, &before, &["id", "open"])[0],
        serde_json::json!({"id":goal,"open":true})
    );
    let before = format!("annotations where kind:note seen_by:{then} judged:unknown");
    assert_eq!(rows(&f, &before, &["id"])[0]["id"], reply);
    assert_eq!(
        rows(&f, "annotations where kind:note judged:accepted", &["id"])[0]["id"],
        reply
    );
}

#[test]
fn outlier_uses_only_the_repositorys_preceding_thirty_days() {
    let mut f = WriterArchive::new();
    let now = "2026-10-29T12:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    for (id, repo, at, cost) in [
        ("p1", "morrow", now - 86400000, 2_000_000_000),
        ("p2", "morrow", now - 2 * 86400000, 3_000_000_000),
        ("p3", "morrow", now - 3 * 86400000, 4_000_000_000),
        ("future", "morrow", now + 86400000, 1_000_000_000_000),
        ("old", "morrow", now - 31 * 86400000, 1_000_000_000_000),
        ("other", "elsewhere", now - 86400000, 1_000_000_000_000),
        ("current", "morrow", now, 9_000_000_000),
        // Its window is p1..p3 and current: median (3e9+4e9)/2 = 3.5e9, so the
        // outlier threshold is 10.5e9 and 10e9 stays below it.
        ("modest", "morrow", now + 1000, 10_000_000_000),
    ] {
        let name = format!("test:{id}");
        let mut session = session_of(&name);
        session.offer_cwd(&format!("/checkouts/{repo}"));
        f.write_session(
            session,
            vec![priced(&name, &format!("test:{id}-m"), at, cost)],
        );
    }
    assert_eq!(
        rows(&f, "sessions where id:test:current", &["outlier"])[0]["outlier"],
        true
    );
    assert_eq!(
        rows(&f, "sessions where id:test:modest", &["outlier"])[0]["outlier"],
        false
    );
}

#[test]
fn since_seen_tracks_the_computed_author_and_new_source_or_authored_work() {
    use crate::fixture::{
        authored::operator_request,
        writer::{WriterArchive, message},
    };
    use polylogue_model::{
        Role,
        annotation::{AnnotationPatch, Change},
        user::SeenMark,
    };
    use serde_json::json;
    let mut archive = WriterArchive::new();
    let first = message("first", "reader", Role::User, 1, vec![]);
    archive.write("reader", vec![first.clone()]);
    let note = archive
        .writer
        .archive()
        .user(operator_request(
            "note-for-reader".into(),
            UserWrite::Assert {
                annotations: vec![statement(
                    AnnotationKind::Note,
                    "original",
                    &[(LinkRole::About, "session:claude-code:reader".into())],
                )],
            },
        ))
        .unwrap()
        .id;
    let rows = |archive: &WriterArchive, author: &str, query: &str| {
        let mut opts = all_columns_options();
        opts.origins = vec!["claude-code".into()];
        opts.seen_marks_of = Some(author.into());
        let program = crate::query::compile(query, &opts).unwrap();
        let mut rows = crate::ReadPool::open(&archive.archive)
            .unwrap()
            .reader()
            .unwrap()
            .query_rows(&program)
            .unwrap();
        for row in &mut rows {
            present(&program, row).unwrap();
        }
        rows
    };
    let count =
        |archive: &WriterArchive, author: &str, query: &str| rows(archive, author, query).len();
    let sessions = "sessions where since:seen";
    let annotations = "annotations where kind:note since:seen";
    let feed = "feed where since:seen | fields kind, ref | sort by kind, ref";
    let note_change = json!({"kind": "annotation", "ref": note});
    let session_change = json!({"kind": "session", "ref": "claude-code:reader"});
    assert_eq!(count(&archive, "operator", sessions), 1);
    assert_eq!(count(&archive, "operator", annotations), 1);
    assert_eq!(
        rows(&archive, "operator", feed),
        [note_change.clone(), session_change.clone()]
    );
    let at = crate::ReadPool::open(&archive.archive)
        .unwrap()
        .reader()
        .unwrap()
        .read_position()
        .unwrap();
    archive
        .writer
        .archive()
        .user(operator_request(
            "mark-reader".into(),
            UserWrite::MarkSeen {
                marks: vec![
                    SeenMark {
                        target: "session:claude-code:reader".into(),
                        item: None,
                        at: at.clone(),
                    },
                    SeenMark {
                        target: format!("annotation:{note}"),
                        item: None,
                        at,
                    },
                ],
            },
        ))
        .unwrap();
    assert_eq!(count(&archive, "operator", sessions), 0);
    assert_eq!(count(&archive, "operator", annotations), 0);
    assert!(rows(&archive, "operator", feed).is_empty());
    assert_eq!(count(&archive, "operator", "annotations"), 1);
    assert_eq!(
        count(&archive, "operator", "annotations where kind:seen"),
        2
    );
    assert_eq!(count(&archive, "other-reader", sessions), 1);
    assert_eq!(count(&archive, "other-reader", annotations), 1);
    assert_eq!(
        rows(&archive, "other-reader", feed),
        [note_change, session_change.clone()]
    );
    archive.write(
        "reader",
        vec![
            first,
            message("later", "reader", Role::Assistant, 2, vec![]),
        ],
    );
    assert_eq!(count(&archive, "operator", sessions), 1);
    assert_eq!(count(&archive, "operator", annotations), 0);
    assert_eq!(
        rows(&archive, "operator", feed).as_slice(),
        std::slice::from_ref(&session_change)
    );
    let revised = archive
        .writer
        .archive()
        .user(operator_request(
            "revise-reader-note".into(),
            UserWrite::ReviseAnnotations {
                bases: vec![polylogue_model::RevisionReference::exact(
                    note.clone(),
                    note,
                )],
                patch: AnnotationPatch {
                    value: Change::Set(Json::String("new authored content".into())),
                    ..Default::default()
                },
                patches: Vec::new(),
                additions: Vec::new(),
            },
        ))
        .unwrap()
        .id;
    assert_eq!(count(&archive, "operator", annotations), 1);
    assert_eq!(
        rows(&archive, "operator", feed),
        [
            json!({"kind": "annotation", "ref": revised}),
            session_change
        ]
    );
}

#[test]
fn runs_lists_the_native_begin_completion_and_reopened_record() {
    use crate::fixture::writer::{WriterArchive, message};
    use polylogue_model::Role;
    use polylogue_model::{
        Author, RunId, Timestamp,
        authorship::{Authorship, Channel},
        query_objects::{
            ExecutionBinding, ExecutionPresentation, QueryRun, QueryRunOutcome, RerunBinding,
            RunBinding, RunOutcome,
        },
    };
    use std::collections::BTreeMap;
    let mut archive = WriterArchive::new();
    let opts = all_columns_options();
    archive.write(
        "run-before",
        vec![message(
            "before",
            "run-before",
            Role::User,
            opts.clock.now.as_millisecond() - 3600000,
            vec![],
        )],
    );
    let plan = polylogue_query::plan::prepare(
        "sessions where since:1d",
        &polylogue_query::Bindings::default(),
    )
    .unwrap();
    let object = plan.query_object().unwrap();
    archive
        .writer
        .archive()
        .query_objects(vec![object.clone()], None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let position = pool.reader().unwrap().read_position().unwrap();
    drop(pool);
    let expected = QueryRun {
        id: RunId::parse("018f0000-0000-7000-8000-000000000011").unwrap(),
        query_id: Some(object.id),
        at: opts.clock.now.into(),
        read_position: position.clone(),
        machine: "synthetic-machine".into(),
        authorship: Authorship {
            author: Author::Operator,
            via: Channel::Mcp,
        },
        binding: RunBinding::Original {
            execution: Box::new(ExecutionBinding {
                query_options: crate::query::execute::options_snapshot(&opts, false, None).unwrap(),
                presentation: ExecutionPresentation::Query,
                accepted_request: Some(
                    serde_json::json!({"id":"accepted-run","operation":"rows","arguments":{"selection":"sessions where since:1d"}}),
                ),
                replay: RerunBinding {
                    definitions: vec![],
                    context: query_language::cursor::CursorContext {
                        query: object.id,
                        clock: opts.clock.wire(),
                        resolved_times: vec![],
                        random_seed: 7,
                        read_positions: BTreeMap::from([
                            ("index_instance".into(), position.index_instance.clone()),
                            ("index".into(), position.index.to_string()),
                            ("inputs".into(), position.inputs.to_string()),
                            ("authored".into(), position.authored.to_string()),
                            ("queries".into(), position.queries.to_string()),
                        ]),
                        versions: BTreeMap::from([("compiler".into(), "shared-query-v1".into())]),
                    },
                    access_fingerprint: None,
                    original_text: "sessions where since:1d".into(),
                },
            }),
        },
    };
    let read = |archive: &WriterArchive, text: &str| {
        let program = crate::query::compile(text, &opts).unwrap();
        let pool = crate::ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        let mut rows = reader.query_rows(&program).unwrap();
        for row in &mut rows {
            present(&program, row).unwrap();
        }
        rows
    };
    archive
        .writer
        .archive()
        .begin_query_run(vec![], expected.clone(), None)
        .unwrap();
    let begun = read(&archive, "runs");
    assert_eq!(begun.len(), 1);
    assert_eq!(begun[0]["id"], format!("run:{}", expected.id));
    assert_eq!(begun[0]["query"], format!("query:{}", object.id));
    assert_eq!(begun[0]["author"], "operator");
    assert_eq!(begun[0]["via"], "mcp");
    assert_eq!(begun[0]["read_position"], position.to_string());
    assert!(begun[0]["finished_at"].is_null());
    assert_eq!(
        serde_json::from_value::<Timestamp>(begun[0]["started_at"].clone()).unwrap(),
        expected.at
    );
    assert!(begun[0]["count"].is_null());
    assert!(begun[0]["outcome"].is_null());
    let completed = QueryRunOutcome {
        run: expected.id.clone(),
        binding_hash: expected.binding_hash().unwrap(),
        run_hash: expected.record_hash().unwrap(),
        at: expected.at,
        outcome: RunOutcome::Ok,
        count: Some(7),
        exact: true,
        next: None,
    };
    archive
        .writer
        .archive()
        .finish_query_run(completed.clone())
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    let finished = read(&archive, "runs where outcome:ok");
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0]["count"], 7);
    assert_eq!(finished[0]["exact"], true);
    assert_eq!(finished[0]["outcome"], serde_json::json!({"state":"ok"}));
    assert!(read(&archive, "runs where outcome:error").is_empty());
    archive
        .writer
        .archive()
        .begin_query_run(vec![], expected.clone(), None)
        .unwrap();
    archive
        .writer
        .archive()
        .finish_query_run(completed)
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    assert_eq!(
        read(&archive, "runs"),
        finished,
        "retry creates no duplicate row"
    );
    archive.restart();
    assert_eq!(
        read(&archive, "runs"),
        finished,
        "native reopen retains the same projected row"
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    assert_eq!(
        pool.reader().unwrap().query_run(&expected.id).unwrap(),
        Some(expected.clone())
    );
    drop(pool);
    let later_clock = query_language::time::Clock::new(
        "2026-10-31T12:00:00Z".parse().unwrap(),
        opts.clock.day.clone(),
    );
    archive.write(
        "run-after",
        vec![message(
            "after",
            "run-after",
            Role::User,
            later_clock.now.as_millisecond() - 3600000,
            vec![],
        )],
    );
    let mut current = opts.clone();
    current.clock = later_clock;
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader
        .prepare_query_selection(&format!("run:{}", expected.id), &current)
        .unwrap();
    assert_eq!(selected.query_id(), object.id);
    let mut rerun = reader.query_rows(selected.program()).unwrap();
    for row in &mut rerun {
        present(selected.program(), row).unwrap();
    }
    assert_eq!(
        rerun
            .iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["claude-code:run-after"]
    );
    assert_eq!(
        reader.query_run(&expected.id).unwrap(),
        Some(expected.clone()),
        "running the question again does not rewrite the original run"
    );
    assert_eq!(
        reader
            .prepare_query_selection("run:018f0000-0000-7000-8000-000000000099", &current)
            .err()
            .expect("unknown run must fail")
            .code(),
        polylogue_model::Code::NotFound
    );
    drop(selected);
    drop(reader);
    drop(pool);
    let mut object_run = expected.clone();
    object_run.id = RunId::parse("018f0000-0000-7000-8000-000000000012").unwrap();
    object_run.query_id = None;
    object_run.binding = RunBinding::OriginalObject {
        execution: Box::new(polylogue_model::query_objects::ObjectExecutionBinding {
            reference: Reference::Request("synthetic-original-read".into()),
            content_hash: polylogue_model::BlobHash::of(b"synthetic original object"),
            access_fingerprint: None,
            versions: Default::default(),
            presentation: ExecutionPresentation::Read {
                options: Default::default(),
                delivery: polylogue_model::read::ReadDelivery::Stream,
                format: polylogue_model::read::Format::Jsonl,
                page_budget: None,
            },
            accepted_request: None,
        }),
    };
    archive
        .writer
        .archive()
        .begin_query_run(vec![], object_run.clone(), None)
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let no_query = reader
        .prepare_query_selection(&format!("run:{}", object_run.id), &current)
        .err()
        .expect("an original-object read has no question");
    assert_eq!(no_query.code(), polylogue_model::Code::BadRequest);
    assert!(no_query.to_string().contains("has no query"));
    assert_eq!(reader.query_run(&object_run.id).unwrap(), Some(object_run));
}

#[test]
fn original_kept_bodies_retain_their_recorded_units_and_reference_columns() {
    let original: Value =
        serde_json::from_str(include_str!("fixtures/saved-result-bodies.json")).unwrap();
    let fixture = WriterArchive::new();
    for record in original["saved_results"].as_array().unwrap() {
        let id = record["id"].as_str().unwrap();
        let query = record["query"].as_str().unwrap();
        let bytes = record["rows_json"].as_str().unwrap();
        let body: Value = serde_json::from_str(bytes).unwrap();
        fixture.keep_result(id, query, bytes);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        use sha2::{Digest, Sha256};
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes.as_bytes())),
            record["rows_sha256"].as_str().unwrap()
        );
        // Each row is stored as the exact text the original body held.
        #[derive(serde::Deserialize)]
        struct Rows<'a> {
            #[serde(borrow)]
            rows: Vec<&'a serde_json::value::RawValue>,
        }
        let original_rows: Vec<String> = serde_json::from_str::<Rows<'_>>(bytes)
            .unwrap()
            .rows
            .iter()
            .map(|row| row.get().to_owned())
            .collect();
        let stored: Vec<String> = reader
            .conn()
            .unwrap()
            .prepare(
                "SELECT values_json FROM authored.saved_result_row
                 WHERE result=?1 AND part='rows' ORDER BY ordinal",
            )
            .unwrap()
            .query_map([id], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(
            stored, original_rows,
            "original row bytes survive the commit"
        );
        let prepared = reader
            .prepare_query_selection(&format!("result:{id}"), &all_columns_options())
            .unwrap();
        let program = prepared.program();
        let mut values = reader.query_rows(program).unwrap();
        for row in &mut values {
            present(program, row).unwrap();
        }
        assert_eq!(values, body["rows"].as_array().unwrap().clone(), "{id}");
        let schema = prepared.plan().output_schema().unwrap();
        assert_eq!(schema.unit.as_deref(), Some("annotations"));
        assert!(
            matches!(
                &program.row_kind,
                crate::query::compile::RowKind::UnitRows {
                    unit: Unit::Annotations,
                    ..
                }
            ),
            "recorded annotations keep native authored identity"
        );
        let reference = program
            .columns
            .iter()
            .find(|c| c.name == "reference")
            .unwrap();
        assert_eq!(
            reference.reference,
            Some(polylogue_query::ColumnReference::Annotation)
        );
        assert_eq!(body["columns"][1]["reference"], "annotation");
        assert_eq!(values[0]["reference"], "annotation:f4-note-1@f4-note-1");
    }
}

#[test]
fn shipped_queries_find_their_expected_populations() {
    use polylogue_model::{query_objects::HereScope, saved_queries::SHIPPED_QUERIES};
    use std::collections::{BTreeMap, BTreeSet};
    let mut fixture = WriterArchive::new();
    let mut opts = all_columns_options();
    opts.page_size = Some(100);
    opts.here = Some(HereScope {
        paths: vec!["/workspace/morrow".into()],
        repositories: vec!["root:demo-root".into()],
    });
    let now = opts.clock.now.as_millisecond();
    // The repository at the live sessions' directory has the root commit
    // the here scope names.
    fixture.directories.push(crate::fixture::writer::checkout(
        "/workspace/morrow",
        None,
        &["demo-root"],
    ));
    for (id, cwd, live, waiting) in [
        ("test:running", "/workspace/morrow", true, None),
        (
            "test:waiting",
            "/workspace/morrow",
            true,
            Some("permission"),
        ),
        ("test:unfinished", "/workspace/morrow/src", false, None),
        ("test:elsewhere", "/workspace/other", false, None),
    ] {
        let mut session = session_of(id);
        session.offer_cwd(cwd);
        session.started = polylogue_model::Timestamp::from_unix_ms(now - 1000);
        session.started_quality = polylogue_model::TimeQuality::Intrinsic;
        session.started_precision = Some(polylogue_model::Precision::Instant);
        if live {
            fixture
                .events
                .push(hook(id, "user_prompt_submit", now, serde_json::json!({})));
            // The permission request the session then waits on.
            if waiting == Some("permission") {
                fixture.events.push(hook(
                    id,
                    "permission_request",
                    now,
                    serde_json::json!({"tool_name": "Bash"}),
                ));
            }
        }
        fixture.write_session(
            session,
            vec![said(
                id,
                &format!("{id}-message"),
                Role::User,
                now,
                "A synthetic open task",
            )],
        );
    }
    fixture.note(
        "question",
        None,
        Some("What remains?"),
        "session:test:unfinished",
    );
    let saved = polylogue_query::plan::prepare(
        "sessions where id:test:unfinished",
        &polylogue_query::Bindings {
            origins: vec!["test".into()],
            ..Default::default()
        },
    )
    .unwrap();
    fixture.saved_query("demo-saved", &saved);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut counts = BTreeMap::new();
    for shipped in SHIPPED_QUERIES {
        let selection = format!("query:{}", shipped.name);
        let prepared = reader
            .prepare_query_selection(&selection, &opts)
            .unwrap_or_else(|e| panic!("{}: {e}", shipped.name));
        assert!(
            prepared
                .plan()
                .definitions()
                .iter()
                .any(|d| d.name == shipped.name),
            "{} resolves through the current saved-name reader",
            shipped.name
        );
        let mut values = reader
            .query_rows(prepared.program())
            .unwrap_or_else(|e| panic!("{}: {e}", shipped.name));
        for row in &mut values {
            present(prepared.program(), row).unwrap();
        }
        if shipped.name == "unfinished" {
            assert!(values.iter().any(|row| row["id"] == "test:unfinished"));
            assert!(
                values.iter().all(|row| row["id"] != "test:elsewhere"),
                "here excludes the other repository"
            );
        }
        counts.insert(shipped.name, values.len());
    }
    assert_eq!(
        counts.keys().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "running",
            "waiting",
            "recent",
            "unfinished",
            "notices",
            "review",
            "questions",
            "triage",
            "saved",
            "open",
        ])
    );
    for nonempty in [
        "running",
        "waiting",
        "recent",
        "unfinished",
        "questions",
        "triage",
        "saved",
        "open",
    ] {
        assert!(
            counts[nonempty] > 0,
            "{nonempty} must execute against matching facts"
        );
    }
    // This fixture has neither signal deliveries nor non-operator annotations.
    assert_eq!(counts["notices"], 0);
    assert_eq!(counts["review"], 0);
}

#[test]
fn resolved_result_name_is_disclosed_with_its_immutable_id() {
    let fixture = WriterArchive::new();
    let id = "018f0000-0000-7000-8000-000000000021";
    fixture.keep_result(id,"sessions",r#"{"unit":"sessions","columns":[{"name":"id","kind":"text"}],"rows":[{"id":"test:fixed"}]}"#);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let opts = all_columns_options();
    let mut bindings = reader
        .selection_definitions(&format!("result:{id}"), &opts.origins)
        .unwrap();
    // The name resolver owns this mapping; lowering must carry its decision
    // into the existing reply field without putting the alias in query identity.
    bindings
        .saved_result_names
        .insert("latest-report".into(), id.into());
    let named = polylogue_query::plan::prepare("result:latest-report", &bindings).unwrap();
    let direct = polylogue_query::plan::prepare(&format!("result:{id}"), &bindings).unwrap();
    assert_eq!(named.query_id(), direct.query_id());
    let program = reader.lower_plan(&named, &opts).unwrap();
    assert!(program.definitions.contains(&polylogue_query::Definition {
        name: "result:latest-report".into(),
        revision: format!("result:{id}"),
    }));
    let mut rows = reader.query_rows(&program).unwrap();
    for row in &mut rows {
        present(&program, row).unwrap();
    }
    assert_eq!(rows, [serde_json::json!({"id":"test:fixed"})]);
}

#[test]
fn running_keeps_a_silent_session_whose_root_is_alive() {
    let mut f = WriterArchive::new();
    // One hook line naming the harness process, and nothing about the turn.
    f.events.push(hook(
        "test:silent",
        "notification",
        1_000,
        serde_json::json!({"boot_id": "boot", "harness_pid": 1, "harness_start": 1}),
    ));
    session(&mut f, "test:silent");
    // A live root does not age out: three days of silence is still running.
    let now = 1_000 + 3 * 86_400_000;
    let running = f
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .running_candidates(now)
        .unwrap()
        .at(now);
    let ids: Vec<&str> = running.iter().map(|r| r.session.as_str()).collect();
    assert_eq!(ids, ["test:silent"]);
}

#[test]
fn since_seen_returns_a_session_whose_live_or_derived_counter_passed_the_mark() {
    use crate::fixture::{
        authored::operator_request,
        writer::{WriterArchive, message},
    };
    use polylogue_model::{Role, user::SeenMark};
    let mut archive = WriterArchive::new();
    archive.write("live", vec![message("one", "live", Role::User, 1, vec![])]);
    archive.write(
        "derived",
        vec![message("one", "derived", Role::User, 1, vec![])],
    );
    let ids = |archive: &WriterArchive| {
        let mut opts = all_columns_options();
        opts.origins = vec!["claude-code".into()];
        opts.seen_marks_of = Some("operator".into());
        let program =
            crate::query::compile("sessions where since:seen | fields id", &opts).unwrap();
        let mut ids: Vec<String> = crate::ReadPool::open(&archive.archive)
            .unwrap()
            .reader()
            .unwrap()
            .query_rows(&program)
            .unwrap()
            .iter_mut()
            .map(|row| {
                present(&program, row).unwrap();
                row["id"].as_str().unwrap().to_owned()
            })
            .collect();
        ids.sort();
        ids
    };
    let at = crate::ReadPool::open(&archive.archive)
        .unwrap()
        .reader()
        .unwrap()
        .read_position()
        .unwrap();
    archive
        .writer
        .archive()
        .user(operator_request(
            "mark-both".into(),
            UserWrite::MarkSeen {
                marks: ["live", "derived"]
                    .map(|name| SeenMark {
                        target: format!("session:claude-code:{name}"),
                        item: None,
                        at: at.clone(),
                    })
                    .to_vec(),
            },
        ))
        .unwrap();
    assert!(ids(&archive).is_empty());
    // A live-state change or a summary pass after the mark makes the session
    // changed again (docs/live-sessions.md: live-state changes are session
    // changes on the change feed).
    let index = crate::archive::open_write(&archive.archive.index_db(), 16).unwrap();
    for (column, name) in [
        ("live_commit_number", "live"),
        ("summary_commit_number", "derived"),
    ] {
        index
            .execute(
                &format!("UPDATE session SET {column} = ?1 WHERE id = ?2"),
                rusqlite::params![at.index + 5, format!("claude-code:{name}")],
            )
            .unwrap();
    }
    drop(index);
    assert_eq!(
        ids(&archive),
        vec![
            "claude-code:derived".to_owned(),
            "claude-code:live".to_owned()
        ]
    );
}

/// A session's tree is its own responses and those of every session below it
/// through `spawn` links; a fork is not part of the tree, nor is what the
/// fork spawned (docs/measures.md, session cost).
#[test]
fn tree_cost_follows_spawn_links_only() {
    let mut f = WriterArchive::new();
    for (id, cost, parent) in [
        ("parent", 1_000_000_000, None),
        ("spawned", 2_000_000_000, Some((LinkKind::Spawn, "parent"))),
        (
            "grandchild",
            4_000_000_000,
            Some((LinkKind::Spawn, "spawned")),
        ),
        ("fork", 8_000_000_000, Some((LinkKind::Fork, "parent"))),
        (
            "fork-spawned",
            16_000_000_000,
            Some((LinkKind::Spawn, "fork")),
        ),
    ] {
        let session = format!("test:{id}");
        if let Some((kind, parent)) = parent {
            f.links
                .push(link(kind, &format!("test:{parent}"), &session));
        }
        f.write_session(
            session_of(&session),
            vec![priced(&session, &format!("test:{id}-0"), 1_000, cost)],
        );
    }
    let costs = |fixture: &WriterArchive, id: &str| {
        let row = rows(
            fixture,
            &format!("sessions where id:test:{id}"),
            &["tree_cost", "subagent_cost"],
        )
        .remove(0);
        (row["tree_cost"].clone(), row["subagent_cost"].clone())
    };
    // Costs are shown in USD.
    let usd = |whole: i64| serde_json::json!(whole);
    assert_eq!(costs(&f, "parent"), (usd(7), usd(6)));
    assert_eq!(costs(&f, "fork"), (usd(24), usd(16)));
    assert_eq!(costs(&f, "grandchild"), (usd(4), usd(0)));
    // A later step of the grandchild's input names a child the archive lacks.
    f.links
        .push(link(LinkKind::Spawn, "test:grandchild", "test:missing"));
    f.write_session(session_of("test:grandchild"), vec![]);
    assert_eq!(costs(&f, "grandchild"), (usd(4), serde_json::Value::Null));
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let row = &group_rows(
        &reader,
        "sessions where id:test:parent | agg sum(cost), sum(tree_cost)",
    )[0];
    assert_eq!(row["sum_cost"], 1.0, "{row}");
    assert_eq!(row["partial_cost"], 0);
    assert_eq!(row["sum_tree_cost"], 7.0);
    assert_eq!(row["partial_tree_cost"], 1);
    assert_eq!(row["unpriced_tree_cost"], 0);
}

/// A page's short references: each session's origin and the shortest start
/// of its native ID that names only it, at least eight characters. They
/// are read from the index on session IDs, so twenty of them cost the same
/// in an archive eight times the size.
#[test]
fn short_references_name_their_sessions_and_cost_the_same_at_any_size() {
    let mut work = Vec::new();
    for sessions in [48, 384] {
        let mut f = indexed_sessions(sessions);
        // Two sessions alike past the eighth character of their native IDs,
        // and one whose native ID is shorter than eight.
        for id in ["test:ffffffff-aaaa-1", "test:ffffffff-aaaa-2", "test:zz"] {
            f.write_session(
                session_of(id),
                vec![said(id, &format!("{id}-m"), Role::User, 1_000, "recorded")],
            );
        }
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let asked: Vec<SessionId> = (0..17)
            .map(|n| format!("test:{n:08x}-0000-4000-8000-000000000000"))
            .chain(["test:ffffffff-aaaa-1", "test:ffffffff-aaaa-2", "test:zz"].map(String::from))
            .map(|id| SessionId::parse(&id).unwrap())
            .collect();
        let (short, steps) = super::search::counted(&reader, || {
            reader
                .short_session_references(&asked)
                .unwrap()
                .into_iter()
                .map(Value::String)
                .collect::<Vec<_>>()
        });
        let mut expected: Vec<String> = (0..17).map(|n| format!("test:{n:08x}")).collect();
        expected
            .extend(["test:ffffffff-aaaa-1", "test:ffffffff-aaaa-2", "test:zz"].map(String::from));
        assert_eq!(
            short,
            expected.into_iter().map(Value::String).collect::<Vec<_>>()
        );
        work.push(steps);
    }
    assert!(
        work[1] * 2 < work[0] * 3,
        "20 short references, 48 to 384 sessions: {work:?} SQLite steps"
    );
}

#[test]
fn untimed_retries_break_failure_streaks_in_recorded_order() {
    let mut f = WriterArchive::new();
    let mut messages = vec![];
    for (n, ok) in [false, true, false, true].into_iter().enumerate() {
        let mut pair = run("test:work", u32::try_from(n).unwrap(), 1, "cargo test", ok);
        if ok {
            for m in &mut pair {
                m.at = None;
                m.at_quality = polylogue_model::TimeQuality::Unknown;
                m.at_precision = None;
                m.at_until = None;
            }
        }
        messages.extend(pair);
    }
    f.write_session(session_of("test:work"), messages);
    let got = rows(
        &f,
        "sessions where id:test:work",
        &["unrecovered_failures", "failure_streak"],
    );
    assert_eq!(got[0]["unrecovered_failures"], 0);
    assert_eq!(got[0]["failure_streak"], 1);
}

#[test]
fn issue_filter_selects_linked_sessions() {
    let mut f = WriterArchive::new();
    f.write(
        "morrow",
        crate::fixture::writer::bash(
            "morrow",
            1,
            100,
            "gh issue create",
            true,
            "https://github.com/example/morrow/issues/42",
        ),
    );
    f.write(
        "pull",
        crate::fixture::writer::bash(
            "pull",
            2,
            101,
            "gh pr create",
            true,
            "https://github.com/example/morrow/pull/42",
        ),
    );
    for term in [
        "42",
        "Example/Morrow#42",
        "https://github.com/example/morrow/issues/42",
    ] {
        let got = rows(&f, &format!("sessions where issue:\"{term}\""), &["id"]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["id"], "claude-code:morrow");
    }
}

#[test]
fn pastes_unit_groups_repeats_by_hash() {
    use serde_json::json;
    let mut archive = WriterArchive::new();
    let history = |id, kind, at, contents| {
        let mut row = event(id, kind, at, None);
        row.data = json!({"pastedContents": contents});
        row
    };
    let id = "claude-code:pastings";
    let content = json!({"type": "text", "content": "blue fern"});
    let digest = polylogue_model::BlobHash::of(b"blue fern").to_string();
    let entries = json!({
        "1":content, "2":content, "3":{"type":"text","contentHash":digest},
        "4":{"type":"image","content":"blue fern"}, "5":{"type":"text"}
    });
    archive.write_sessions_with_events([(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        vec![prompt(id, "claude-code:spoken", 1)],
        vec![
            history(id, "prompt_history", 10, entries.clone()),
            history(id, "other", 11, entries),
            history(id, "prompt_history", 12, json!({"1":content})),
        ],
    )]);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        group_rows(&reader, "pastes | group by hash"),
        [
            json!({"hash":format!("blake3:{digest}"),"count":3}),
            json!({"hash":format!("claude-code:{digest}"),"count":1}),
        ]
    );
    let mut opts = all_columns_options();
    opts.page_size = Some(1);
    let query = crate::query::compile("pastes where state:exact fern", &opts).unwrap();
    let first = reader.query_page(&query, None).unwrap();
    assert!(first.more);
    let after = query
        .order
        .iter()
        .map(|k| first.rows[0][&k.column].clone())
        .collect::<Vec<_>>();
    let second = reader.query_page(&query, Some(&after)).unwrap();
    let a = &first.rows[0];
    let b = &second.rows[0];
    assert_eq!(a["session"], id);
    assert_eq!(a["event"], b["event"]);
    assert_eq!(a["slot"], "1");
    assert_eq!(b["slot"], "2");
}
