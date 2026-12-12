use super::*;
use crate::fixture::writer::{WriterArchive, event, message_in};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind};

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
    s.repo = repo.map(str::to_owned);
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
    assert_eq!(
        reader.repos_under(&dirs(&["/work"])).unwrap(),
        ["proj", "old"]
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
    let mut f = WriterArchive::new();
    session(&mut f, "test:first", "/work/proj", None, NOW - 2_000);
    let pool = f.reads().unwrap();
    let held = pool.reader().unwrap();
    let dirs = vec!["/work/proj".to_owned()];
    let before = held.sessions_under(&dirs, None, None).unwrap();
    f.note("title", None, Some("New title"), "session:test:first");
    assert_eq!(held.sessions_under(&dirs, None, None).unwrap(), before);
    let pool2 = f.reads().unwrap();
    let reader = pool2.reader().unwrap();
    assert_eq!(
        reader.sessions_under(&dirs, None, None).unwrap()[0]
            .session
            .title
            .as_deref(),
        Some("New title")
    );
    assert_eq!(
        held.read_position().unwrap().index,
        reader.read_position().unwrap().index
    );
    assert!(held.read_position().unwrap().authored < reader.read_position().unwrap().authored);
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
    assert!(reader.repo_under("/work", "repo").unwrap());
    assert!(!reader.repo_under("/work/pro", "repo").unwrap());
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
