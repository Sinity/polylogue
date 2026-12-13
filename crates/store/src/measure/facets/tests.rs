use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, ToolOutcome};

fn session(id: &str, kind: SessionKind) -> Session {
    Session::new(SessionId::parse(id).unwrap(), kind)
}

fn all(reader: &Reader<'_>, selection: &str, options: &str) -> (Vec<Value>, Summary) {
    use crate::measure::{Access, Grain, Page, Paging};
    let opts = crate::fixture::options::query_options(
        "2026-10-07T10:00:00Z",
        "UTC",
        0,
        &["claude-code", "codex"],
    );
    let mut program = crate::query::compile("sessions | measure facets", &opts).unwrap();
    // These family fixtures choose a physical set and denominator explicitly.
    program.statements = crate::query::Statements::Derived(crate::query::DerivedRows {
        rows: selection.into(),
        count: None,
        members: None,
    });
    program.measure.as_mut().unwrap().population_sql =
        Some("SELECT pk AS _pk FROM session WHERE kind='main' AND has_transcript=1".into());
    let page = Page::default();
    reader
        .with_query_context(&program, None, || {
            reader.with_measure(
                &program,
                Grain::Sessions,
                Access::Page(Paging::Facets),
                page,
                |scope| {
                    let rows = Paging::Facets.project(reader, scope, page, options)?.rows;
                    Ok::<_, crate::StoreError>((rows, summary(reader)?))
                },
            )
        })
        .unwrap()
}

fn find<'a>(rows: &'a [Value], family: &str, value: Option<&str>) -> &'a Value {
    rows.iter()
        .find(|r| r["family"] == family && r["value"].as_str() == value)
        .unwrap()
}

#[test]
fn facets_group_distinct_sessions_and_compute_idf_and_lift_at_read() {
    let mut f = WriterArchive::new();
    for (id, kind) in [
        ("codex:a", SessionKind::Main),
        ("codex:b", SessionKind::Main),
        ("claude-code:c", SessionKind::Main),
        ("codex:child", SessionKind::Subagent),
    ] {
        // Three responses, each reading a file whose result's status cannot
        // be read.
        let mut messages = vec![];
        for n in 0..3 {
            let call = format!("{id}-read{n}");
            let mut response = message_in(
                id,
                &format!("{id}-{n}"),
                Role::Assistant,
                0,
                vec![Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some(call.clone()),
                    tool: Some("Read".into()),
                    action: polylogue_model::ToolAction::FileRead,
                    input: serde_json::Value::Null,
                    command: None,
                    path: None,
                }],
            );
            response.model = Some("synthetic-model".into());
            messages.push(response);
            messages.push(message_in(
                id,
                &format!("{id}-{n}-result"),
                Role::User,
                0,
                vec![result_block(
                    &call,
                    ToolOutcome::Unknown {
                        reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
                    },
                    "contents",
                )],
            ));
        }
        f.write_session(session(id, kind), messages);
        f.note("tag", Some("common"), None, &format!("session:{id}"));
    }
    f.note("tag", Some("Rare"), None, "session:codex:a");
    f.note("tag", Some("rare"), None, "session:codex:a");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (mut rows, summary) = all(
        &reader,
        "SELECT pk AS _pk FROM session WHERE id='codex:a'",
        "deep",
    );
    assert_eq!((summary.selected_sessions, summary.global_sessions), (1, 3));
    weights(&mut rows, &summary);
    assert_eq!(find(&rows, "tags", Some("rare"))["selected_count"], 1);
    assert_eq!(find(&rows, "tags", Some("rare"))["global_count"], 1);
    assert_eq!(find(&rows, "roles", Some("assistant"))["selected_count"], 1);
    assert_eq!(find(&rows, "actions", Some("file_read"))["global_count"], 3);
    assert_eq!(find(&rows, "tags", Some("common"))["idf"], 0.0);
    assert!(
        (find(&rows, "tags", Some("rare"))["idf"].as_f64().unwrap() - 3.0_f64.ln()).abs() < 1e-12
    );
    assert_eq!(find(&rows, "tags", Some("rare"))["lift"], 3.0);
    assert_eq!(
        find(&rows, "models", Some("synthetic-model"))["global_count"],
        3
    );
}

#[test]
fn empty_selection_keeps_global_counts_and_unknowns() {
    let mut f = WriterArchive::new();
    f.write_session(
        session("codex:empty", SessionKind::Main),
        vec![message_in(
            "codex:empty",
            "codex:empty-m",
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (mut rows, summary) = all(&reader, "SELECT pk AS _pk FROM session WHERE 0", "basic");
    assert_eq!(summary.outcome, "empty");
    weights(&mut rows, &summary);
    assert_eq!(find(&rows, "origins", Some("codex"))["selected_count"], 0);
    assert_eq!(find(&rows, "repositories", None)["global_count"], 1);
    assert!(rows.iter().all(|r| r["lift"].is_null()));
    assert!(query("unsupported").is_err());
}

#[test]
fn withdrawn_and_revised_tags_change_counts_without_derivation() {
    use polylogue_model::{
        Reference, RevisionReference,
        annotation::{AnnotationPatch, Change},
        user::UserWrite,
    };
    let mut f = WriterArchive::new();
    f.write_session(
        session("codex:tag", SessionKind::Main),
        vec![message_in(
            "codex:tag",
            "codex:tag-m",
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    let note = f.note("tag", Some("old"), None, "session:codex:tag");
    f.user(UserWrite::ReviseAnnotations {
        bases: vec![RevisionReference::exact(note.clone(), note.clone())],
        patch: AnnotationPatch {
            key: Change::Set("new".into()),
            ..Default::default()
        },
    })
    .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (rows, _) = all(&reader, "SELECT pk AS _pk FROM session", "tags");
    assert!(rows.iter().all(|r| r["value"] != "old"));
    assert_eq!(find(&rows, "tags", Some("new"))["selected_count"], 1);
    drop(reader);
    drop(pool);
    f.user(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::Annotation(RevisionReference {
            root: note,
            revision: None,
        })],
        reason: None,
    })
    .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        all(&reader, "SELECT pk AS _pk FROM session", "tags")
            .0
            .is_empty()
    );
}

/// Two inputs state which repository one directory is, one by its remote
/// and one by its root commit: a session under it counts once, under the
/// statement that stands (docs/measures.md).
#[test]
fn a_directory_two_lookups_state_counts_its_session_under_one_repository() {
    let mut f = WriterArchive::new();
    let text = |id: &str| {
        vec![message_in(
            id,
            &format!("{id}-m"),
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )]
    };
    let mut under = session("claude-code:a", SessionKind::Main);
    under.offer_cwd("/r/project/x/sub");
    f.repo_lookups.push(polylogue_model::RepoLookup {
        path: "/r/project/x".into(),
        remote: Some("https://example.com/x".into()),
        root_commits: vec![],
    });
    f.write_session(under, text("claude-code:a"));
    let mut elsewhere = session("claude-code:b", SessionKind::Main);
    elsewhere.offer_cwd("/r/other");
    f.repo_lookups.push(polylogue_model::RepoLookup {
        path: "/r/project/x".into(),
        remote: None,
        root_commits: vec!["abc".into()],
    });
    f.write_session(elsewhere, text("claude-code:b"));
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (rows, _) = all(
        &reader,
        "SELECT pk AS _pk FROM session WHERE id='claude-code:a'",
        "repositories",
    );
    let mut counted: Vec<(Option<&str>, &Value)> = rows
        .iter()
        .map(|r| (r["value"].as_str(), &r["selected_count"]))
        .collect();
    counted.sort_by_key(|(value, _)| *value);
    assert_eq!(
        counted,
        [
            (None, &serde_json::json!(0)),
            (Some("https://example.com/x"), &serde_json::json!(1))
        ]
    );
}
