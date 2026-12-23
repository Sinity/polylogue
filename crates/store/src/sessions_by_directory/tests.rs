use super::*;
use crate::fixture::writer::{WriterArchive, event, message_in};
use polylogue_model::{
    Block, DirectoryStatement, RepositoryIdentity, Role, Session, SessionId, SessionKind,
};

const NOW: i64 = 1_790_856_000_000;

/// Writes the session `id` of `kind` working in `cwd` with one prompt at
/// `last` ms; its stored key.
fn session_of_kind(
    f: &mut WriterArchive,
    id: &str,
    kind: SessionKind,
    cwd: &str,
    repo: Option<&str>,
    last: i64,
) -> i64 {
    let mut s = Session::new(SessionId::parse(id).unwrap(), kind);
    s.cwd = vec![cwd.into()];
    if let Some(repo) = repo {
        let repository = RepositoryIdentity::of_remote(repo);
        f.directories
            .push(DirectoryStatement::inside(cwd, None, repository));
    }
    f.write_session(
        s,
        vec![message_in(
            id,
            &format!("{id}:p"),
            Role::User,
            last,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    f.session_pk(id)
}

fn session(f: &mut WriterArchive, id: &str, cwd: &str, repo: Option<&str>, last: i64) -> i64 {
    session_of_kind(f, id, SessionKind::Main, cwd, repo, last)
}

/// The hook event `kind` (with its `hook_` prefix) of the session `id` at
/// `at` ms carrying `data`, written as the session's hook input does.
fn hook(f: &mut WriterArchive, id: &str, kind: &str, at: i64, data: serde_json::Value) {
    let mut e = event(id, kind, at, None);
    e.data = data;
    f.write_output(
        &format!("hooks-{id}"),
        "claude-code",
        &format!("/hooks/{id}"),
        polylogue_model::Output {
            events: vec![e].into_iter().map(Into::into).collect(),
            ..Default::default()
        },
        1,
    );
}

fn ids(sessions: Vec<ScopeSession>) -> Vec<String> {
    sessions
        .into_iter()
        .map(|s| s.session.id.to_string())
        .collect()
}

#[test]
fn sessions_under_a_directory_match_whole_path_components_newest_first() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:root", "/work/proj", Some("proj"), NOW - 3_000);
    session(
        &mut f,
        "test:sub",
        "/work/proj/crates/a",
        Some("proj"),
        NOW - 1_000,
    );
    session(
        &mut f,
        "test:sibling",
        "/work/proj-old",
        Some("old"),
        NOW - 2_000,
    );
    session(&mut f, "test:other", "/elsewhere", Some("else"), NOW);
    session_of_kind(
        &mut f,
        "test:helper",
        SessionKind::Subagent,
        "/work/proj",
        None,
        NOW,
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let dirs = |d: &[&str]| d.iter().map(|d| (*d).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        ids(reader
            .sessions_under(
                &dirs(&["/work/proj", "/work/proj/crates", "/work/proj/"]),
                None,
                None
            )
            .unwrap()),
        ["test:sub", "test:root"]
    );
    assert_eq!(
        ids(reader
            .sessions_under(&dirs(&["/work/proj/"]), Some("test:sub"), None)
            .unwrap()),
        ["test:root"]
    );
    assert_eq!(
        ids(reader.sessions_under(&dirs(&["/"]), None, None).unwrap()),
        ["test:other", "test:sub", "test:sibling", "test:root"]
    );
    assert!(
        reader
            .sessions_under(&dirs(&["/work/pro"]), None, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn work_here_is_listed_once_under_its_logical_session() {
    use crate::fixture::writer::link;
    use polylogue_model::LinkKind;
    let mut f = WriterArchive::new();
    // The lead worked elsewhere; its subagent and continuation worked here.
    session(&mut f, "test:lead", "/elsewhere", None, NOW - 5_000);
    f.links = vec![link(LinkKind::Spawn, "test:lead", "test:worker")];
    session_of_kind(
        &mut f,
        "test:worker",
        SessionKind::Subagent,
        "/work/proj",
        None,
        NOW - 4_000,
    );
    f.links = vec![link(LinkKind::Continuation, "test:lead", "test:next")];
    session(&mut f, "test:next", "/work/proj", None, NOW - 3_000);
    f.links = Vec::new();
    session(&mut f, "test:alone", "/work/proj", None, NOW - 4_500);
    f.writer.summarize().unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let here = vec!["/work/proj".to_owned()];
    // One entry for the lead's logical session, ordered by its latest member.
    assert_eq!(
        ids(reader.sessions_under(&here, None, None).unwrap()),
        ["test:lead", "test:alone"]
    );
    let members = reader
        .logical_members(&[SessionId::parse("test:lead").unwrap()])
        .unwrap();
    assert_eq!(
        members["test:lead"],
        [("main".to_owned(), 1), ("subagent".to_owned(), 1)]
    );
}

#[test]
fn live_sessions_and_open_beads_come_from_the_held_facts() {
    let mut f = WriterArchive::new();
    for id in ["test:waiting", "test:idle", "test:ended", "test:stale"] {
        session(&mut f, id, "/work/proj", None, NOW - 60_000);
    }
    session(&mut f, "test:working", "/work/proj/sub", None, NOW - 60_000);
    let tool = serde_json::json!({"tool_name": "Bash"});
    hook(
        &mut f,
        "test:waiting",
        "hook_notification",
        NOW - 1_000,
        serde_json::json!({"notification_type": "permission_prompt"}),
    );
    hook(
        &mut f,
        "test:working",
        "hook_pre_tool_use",
        NOW - 2_000,
        tool.clone(),
    );
    hook(
        &mut f,
        "test:idle",
        "hook_stop",
        NOW - 3_000,
        serde_json::json!({}),
    );
    hook(
        &mut f,
        "test:ended",
        "hook_session_end",
        NOW - 1_000,
        serde_json::json!({}),
    );
    hook(
        &mut f,
        "test:stale",
        "hook_pre_tool_use",
        NOW - 16 * 60 * 1000,
        tool,
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let dirs = vec!["/work/proj".to_owned()];
    let live: Vec<(String, &str)> = reader
        .live_under(&dirs, Some("test:idle"), NOW)
        .unwrap()
        .into_iter()
        .map(|l| (l.session.session.id.to_string(), l.state.as_str()))
        .collect();
    assert_eq!(
        live,
        [
            ("test:waiting".to_owned(), "waiting"),
            ("test:working".to_owned(), "working")
        ]
    );
    assert_eq!(reader.live_under(&dirs, None, NOW).unwrap().len(), 3);
    assert!(reader.open_beads(&dirs).unwrap().is_empty());
}

#[test]
fn titles_and_membership_use_the_same_pinned_read() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};

    let mut f = WriterArchive::new();
    session(&mut f, "test:first", "/work/proj", None, NOW - 2_000);
    // Isolate the authored commit. The normal index follower also advances
    // the index counter when it records an authored watermark.
    f.writer.stop();
    let writer =
        crate::archive::writer::ArchiveWriter::start(&f.archive, Default::default()).unwrap();
    let pool = crate::ReadPool::with_budget(&f.archive, 1, 128 << 20).unwrap();
    let held = pool.reader().unwrap();
    let dirs = vec!["/work/proj".to_owned()];
    let before = held.sessions_under(&dirs, None, None).unwrap();
    let position = held.read_position().unwrap();
    assert_eq!(ids(before.clone()), ["test:first"]);
    assert_ne!(before[0].session.title.as_deref(), Some("New title"));
    writer
        .user(crate::fixture::authored::operator_request(
            "retitle".into(),
            polylogue_model::user::UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Title,
                    key: None,
                    value: Some(serde_json::json!("New title")),
                    valid_until: None,
                    links: vec![NewAnnotationLink {
                        role: LinkRole::About,
                        reference: polylogue_model::Reference::Session(
                            before[0].session.id.clone(),
                        ),
                    }],
                }],
            },
        ))
        .unwrap();
    assert_eq!(held.sessions_under(&dirs, None, None).unwrap(), before);
    assert_eq!(held.read_position().unwrap(), position);
    held.restart().unwrap();
    let current = held.read_position().unwrap();
    assert_eq!(current.index_instance, position.index_instance);
    assert_eq!(current.index, position.index);
    assert!(current.authored > position.authored);
    let mut expected = before;
    expected[0].session.title = Some("New title".into());
    assert_eq!(held.sessions_under(&dirs, None, None).unwrap(), expected);
}

#[test]
fn directory_counts_are_unknown_until_the_pinned_summary_is_current() {
    let mut f = WriterArchive::new();
    let id = "test:first";
    session(&mut f, id, "/work", None, NOW);
    let pool = crate::ReadPool::with_budget(&f.archive, 1, 128 << 20).unwrap();
    let reader = pool.reader().unwrap();
    let messages = || {
        reader
            .sessions_under(&["/work".into()], None, None)
            .unwrap()[0]
            .session
            .messages
    };
    assert_eq!(messages(), Some(1));
    let pause = f.writer.sender().pause_summary_for_test();
    let mut updated = Session::new(SessionId::parse(id).unwrap(), SessionKind::Main);
    updated.offer_cwd("/work");
    f.write_from_underived(
        "input-first",
        updated,
        vec![message_in(
            id,
            "test:first:second",
            Role::Assistant,
            NOW + 1,
            vec![Block::Text {
                text: "reply".into(),
            }],
        )],
    );
    assert_eq!(messages(), Some(1));
    reader.restart().unwrap();
    assert_eq!(messages(), None);
    pause.release();
    f.writer.summarize().unwrap();
    assert_eq!(messages(), None);
    reader.restart().unwrap();
    assert_eq!(messages(), Some(2));
}

#[test]
fn live_facts_are_read_from_the_session_live_columns() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:live", "/work/proj", None, NOW);
    hook(
        &mut f,
        "test:live",
        "hook_notification",
        NOW - 1_000,
        serde_json::json!({"notification_type": "elicitation_dialog"}),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let held = &reader
        .sessions_under(&["/work".into()], None, None)
        .unwrap()[0];
    assert_eq!(held.last_event_at(), Some(NOW - 1_000));
    assert_eq!(held.waiting_on_at(NOW), Some("question"));
    assert!(!held.open_tool_call());
    assert_eq!((held.todo(), held.task()), (None, None));
}

#[test]
fn typed_order_in_global_prefix_and_path_fallback() {
    let mut f = WriterArchive::new();
    for id in ["codex-database:y", "codex:z", "codex:x"] {
        session(&mut f, id, "/work/proj", Some("repo"), NOW);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let dirs = ["/work/proj".into()];
    for n in [2, 4] {
        let selected = reader.recent_ids(&dirs, n).unwrap();
        assert_eq!(
            selected.iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["codex:x", "codex:z", "codex-database:y"][..n.min(3)]
        );
    }
    assert_eq!(reader.count_under(&dirs).unwrap(), 3);
    assert!(reader.repository_named("/work/proj/src", "repo").unwrap());
    assert!(!reader.repository_named("/work/pro", "repo").unwrap());
    assert_eq!(
        ids(reader.sessions_under(&dirs, Some("codex:x"), None).unwrap()),
        ["codex:z", "codex-database:y"]
    );
    assert!(
        reader
            .sessions_under(&dirs, None, Timestamp::from_unix_ms(NOW))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn live_uses_recorded_directories_visibility_and_clock_but_recent_uses_latest() {
    let mut f = WriterArchive::new();
    for id in [
        "codex-database:y",
        "codex:x",
        "test:hidden",
        "test:moved",
        "test:self",
    ] {
        let mut session = Session::new(SessionId::parse(id).unwrap(), SessionKind::Main);
        session.offer_cwd("/work/d5/src");
        if id == "test:moved" {
            session.offer_cwd("/else");
        }
        f.write_session(
            session,
            vec![message_in(
                id,
                &format!("{id}:p"),
                Role::User,
                NOW - 1_000,
                vec![Block::Text {
                    text: "prompt".into(),
                }],
            )],
        );
        let at = if id == "test:moved" { NOW } else { NOW - 500 };
        hook(
            &mut f,
            id,
            "hook_pre_tool_use",
            at,
            serde_json::json!({"tool_name":"Read"}),
        );
    }
    f.note("hidden", None, None, "session:test:hidden");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let dirs = ["/work/d5".into()];
    let peers = reader.live_under(&dirs, Some("test:self"), NOW).unwrap();
    assert_eq!(
        peers
            .iter()
            .map(|p| p.session.session.id.to_string())
            .collect::<Vec<_>>(),
        ["test:moved", "codex:x", "codex-database:y"]
    );
    assert!(
        reader
            .live_under(&dirs, None, NOW + polylogue_model::live::LIVE_WINDOW_MS + 1)
            .unwrap()
            .is_empty()
    );
    assert_eq!(reader.count_under(&dirs).unwrap(), 4);
    assert_eq!(
        ids(reader
            .sessions_under(&dirs, Some("test:self"), None)
            .unwrap()),
        ["codex:x", "codex-database:y", "test:hidden"]
    );
}

#[test]
#[ignore = "builds 20,000 tied sessions for native cold-reader comparison"]
fn directory_recency_cold_workload() {
    use crate::{ConnectionClass, ReadPool, read::limit::ReadLimit};
    use std::time::{Duration, Instant};
    let mut f = WriterArchive::new();
    let mut sessions = Vec::with_capacity(20_000);
    for origin in ["codex-database", "codex"] {
        for n in 0..10_000 {
            let id = format!("{origin}:{n:05}");
            let mut session = Session::new(SessionId::parse(&id).unwrap(), SessionKind::Main);
            session.offer_cwd(if n % 997 == 5 {
                "/work/d5/src"
            } else {
                "/work/d50"
            });
            let mut prompt = message_in(
                &id,
                &format!("{id}:p"),
                Role::User,
                NOW,
                vec![Block::Text {
                    text: "prompt".into(),
                }],
            );
            if n >= 9000 {
                prompt.at = None;
                prompt.at_quality = polylogue_model::TimeQuality::Unknown;
                prompt.at_precision = None;
            }
            sessions.push((session, vec![prompt]));
        }
    }
    f.write_many(sessions);
    for (cwd, count) in [
        ("/", 20_000),
        ("/work", 20_000),
        ("/work/d5", 22),
        ("/work/d50", 19_978),
        ("/absent", 0),
    ] {
        let pool = ReadPool::with_budget(&f.archive, 2, 128 << 20).unwrap();
        let _ordinary = [pool.reader().unwrap(), pool.reader().unwrap()];
        let limit = ReadLimit::new(Duration::from_millis(1500), Default::default());
        let start = Instant::now();
        let reader = pool.checkout(ConnectionClass::Interactive, &limit).unwrap();
        reader.take_page_reads().unwrap();
        let dirs = [cwd.to_owned()];
        let first = reader.recent_ids(&dirs, 9).unwrap();
        let elapsed = start.elapsed();
        let pages = reader.take_page_reads().unwrap();
        let steps = limit.sqlite_steps();
        let total = reader.count_under(&dirs).unwrap();
        assert_eq!(total, count);
        let expected = (0..9000)
            .filter(|n| match cwd {
                "/absent" => false,
                "/work/d5" => n % 997 == 5,
                "/work/d50" => n % 997 != 5,
                _ => true,
            })
            .take(9)
            .map(|n| format!("codex:{n:05}"))
            .collect::<Vec<_>>();
        assert_eq!(
            first.iter().map(ToString::to_string).collect::<Vec<_>>(),
            expected
        );
        eprintln!(
            "cwd={cwd} top9_us={} pages={pages} vm_steps={steps} count_us={} count_pages={} count_vm_steps={}",
            elapsed.as_micros(),
            (start.elapsed() - elapsed).as_micros(),
            reader.take_page_reads().unwrap(),
            limit.sqlite_steps() - steps
        );
    }
}
