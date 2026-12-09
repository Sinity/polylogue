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

fn ids(sessions: Vec<&ScopeSession>) -> Vec<String> {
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
    let index = SessionsByDirectory::new(pool.reader().unwrap().scope_changes(None).unwrap());
    let dirs = |d: &[&str]| d.iter().map(|d| (*d).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        ids(index.sessions_under(&dirs(&["/work/proj"]), None)),
        ["test:sub", "test:root"]
    );
    assert_eq!(
        ids(index.sessions_under(&dirs(&["/work/proj/"]), Some("test:sub"))),
        ["test:root"]
    );
    assert_eq!(
        ids(index.sessions_under(&dirs(&["/"]), None)),
        ["test:other", "test:sub", "test:sibling", "test:root"]
    );
    assert!(index.sessions_under(&dirs(&["/work/pro"]), None).is_empty());
    assert_eq!(index.repos_under(&dirs(&["/work"])), ["proj", "old"]);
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
    let index = SessionsByDirectory::new(pool.reader().unwrap().scope_changes(None).unwrap());
    let dirs = vec!["/work/proj".to_owned()];
    let live: Vec<(String, &str)> = index
        .live_under(&dirs, Some("test:idle"), NOW)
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
    assert_eq!(index.live_under(&dirs, None, NOW).len(), 3);
    assert!(index.open_beads(&dirs).is_empty());
}

#[test]
fn the_index_follows_sessions_changed_after_its_position() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:first", "/work/proj", None, NOW - 2_000);
    let pool = f.reads().unwrap();
    let mut index = SessionsByDirectory::new(pool.reader().unwrap().scope_changes(None).unwrap());
    let held = index.position().cloned();
    session(
        &mut f,
        "test:second",
        "/work/proj/sub",
        Some("proj"),
        NOW - 1_000,
    );
    f.note("title", None, Some("Second"), "session:test:second");
    let changes = pool.reader().unwrap().scope_changes(held.as_ref()).unwrap();
    assert!(
        !changes.full,
        "a delta after a position of the same generation"
    );
    let changed_second = changes.rows.iter().filter(|row| row.id == "test:second");
    assert_eq!(changed_second.count(), 1);
    assert!(!index.is_newer_than(&changes));
    index.apply(changes);
    let dirs = vec!["/work/proj".to_owned()];
    assert_eq!(
        ids(index.sessions_under(&dirs, None)),
        ["test:second", "test:first"]
    );
    assert_eq!(
        index.sessions_under(&dirs, None)[0]
            .session
            .title
            .as_deref(),
        Some("Second")
    );
    assert_eq!(index.repos_under(&dirs), ["proj"]);
}

/// The map of sessions by directory reads the same live facts as the query's live view.
#[test]
fn live_facts_are_read_from_the_session_live_columns() {
    let mut f = WriterArchive::new();
    let pk = session(&mut f, "test:live", "/work/proj", None, NOW);
    hook(
        &mut f,
        "test:live",
        "hook_notification",
        NOW - 1_000,
        serde_json::json!({"notification_type": "elicitation_dialog"}),
    );
    let pool = f.reads().unwrap();
    let index = SessionsByDirectory::new(pool.reader().unwrap().scope_changes(None).unwrap());
    let held = &index.sessions[&pk];
    assert_eq!(held.last_event_at(), Some(NOW - 1_000));
    assert_eq!(held.waiting_on_at(NOW), Some("question"));
    assert!(!held.open_tool_call());
    assert_eq!((held.todo(), held.task()), (None, None));
}

#[test]
fn equal_activity_orders_by_session_identity() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:a", "/work/proj", None, NOW);
    session(&mut f, "test:b", "/work/proj", None, NOW);
    let pool = f.reads().unwrap();
    let index = SessionsByDirectory::new(pool.reader().unwrap().scope_changes(None).unwrap());
    assert_eq!(
        ids(index.sessions_under(&["/work/proj".into()], None)),
        ["test:a", "test:b"]
    );
}

#[test]
fn a_written_title_lists_its_session_as_changed_after_the_held_position() {
    let mut f = WriterArchive::new();
    session(&mut f, "test:titled", "/work/proj", None, NOW - 2_000);
    session(&mut f, "test:plain", "/work/proj", None, NOW - 1_000);
    let pool = f.reads().unwrap();
    let held = pool.reader().unwrap().scope_changes(None).unwrap().position;
    let reader = pool.reader().unwrap();
    assert!(
        crate::read::retitled_sessions(reader.conn().unwrap(), held.authored)
            .unwrap()
            .is_empty()
    );
    f.note("title", None, Some("Authored"), "session:test:titled");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        crate::read::retitled_sessions(reader.conn().unwrap(), held.authored)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["test:titled"]
    );
    let changes = reader.scope_changes(Some(&held)).unwrap();
    assert!(!changes.full);
    assert!(changes.rows.iter().any(|row| row.id == "test:titled"));
}
