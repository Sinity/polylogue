use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, Title, TitleSource};

/// A session with one prompt at `at` (none when `None`: its activity time
/// stays unknown) and its own facts.
fn write(w: &mut WriterArchive, s: Session, at: Option<i64>) {
    let id = s.id.to_string();
    let mut prompt = message_in(
        &id,
        &format!("{id}-prompt"),
        Role::User,
        at.unwrap_or(0),
        vec![Block::Text {
            text: "prompt".into(),
        }],
    );
    if at.is_none() {
        prompt.at = None;
        prompt.at_quality = polylogue_model::TimeQuality::Unknown;
        prompt.at_precision = None;
    }
    w.write_session(s, vec![prompt]);
}

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

fn origins() -> Vec<String> {
    vec!["codex".into(), "claude-code".into()]
}

#[test]
fn sessions_match_full_and_native_id_prefixes_with_their_shortest_unique_prefix() {
    let mut fixture = WriterArchive::new();
    for (id, last) in [
        ("codex:abc123", Some(300)),
        ("codex:abd456", Some(200)),
        ("claude-code:abx", None),
        ("codex:zzz", Some(100)),
    ] {
        write(&mut fixture, session(id), last);
    }
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let found = |prefix: &str| {
        reader
            .completion_sessions(prefix, &origins())
            .unwrap()
            .into_iter()
            .map(|session| (session.id, session.prefix))
            .collect::<Vec<_>>()
    };
    // Most recent first; sessions without activity last.
    assert_eq!(
        found("ab"),
        [
            ("codex:abc123".into(), "codex:abc".into()),
            ("codex:abd456".into(), "codex:abd".into()),
            ("claude-code:abx".into(), "claude-code:a".into()),
        ]
    );
    assert_eq!(found("codex:z"), [("codex:zzz".into(), "codex:z".into())]);
    assert!(found("codex:q").is_empty());
}

#[test]
fn a_prefix_matching_no_id_matches_titles_in_order() {
    let mut fixture = WriterArchive::new();
    for (id, title) in [("codex:one", "Back off on 429"), ("codex:two", "Unrelated")] {
        let titled = Session {
            title: Some(Title {
                text: title.into(),
                source: TitleSource::Custom,
            }),
            ..session(id)
        };
        write(&mut fixture, titled, Some(1_000));
    }
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let titles: Vec<_> = reader
        .completion_sessions("bkoff", &origins())
        .unwrap()
        .into_iter()
        .map(|session| session.title)
        .collect();
    assert_eq!(titles, ["Back off on 429"]);
}

#[test]
fn values_count_sessions_and_current_tags() {
    let mut fixture = WriterArchive::new();
    for (id, repo, cwd) in [
        ("codex:a", "sinex", "/home/op/sinex"),
        ("codex:b", "sinex", "/home/op/sinex/crates"),
        ("codex:c", "polylogue", "/home/op/polylogue"),
    ] {
        fixture
            .directories
            .push(polylogue_model::DirectoryStatement::inside(
                cwd,
                None,
                polylogue_model::RepositoryIdentity::of_remote(repo),
            ));
        let placed = Session {
            cwd: vec![cwd.into()],
            ..session(id)
        };
        write(&mut fixture, placed, Some(1_000));
    }
    fixture.note("tag", Some("rate-limits"), None, "session:codex:a");
    fixture.note("tag", Some("rate-limits"), None, "session:codex:b");
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let values = |field: &str, prefix: &str| {
        reader
            .completion_values(field, prefix)
            .unwrap()
            .into_iter()
            .map(|value| (value.value, value.count))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        values("repo", ""),
        [("sinex".into(), 2), ("polylogue".into(), 1)]
    );
    assert_eq!(
        values("cwd", "/home/op/s"),
        [
            ("/home/op/sinex".into(), 2),
            ("/home/op/sinex/crates".into(), 1)
        ]
    );
    assert_eq!(values("tag", "rate"), [("rate-limits".into(), 2)]);
    assert!(values("model", "").is_empty());
}

#[test]
fn scoped_session_title_fallback_keeps_the_requested_origin() {
    let mut fixture = WriterArchive::new();
    for id in ["codex:abc", "claude-code:abc"] {
        let mut item = session(id);
        item.title = Some(Title {
            text: "Blue Kite".into(),
            source: TitleSource::Custom,
        });
        write(&mut fixture, item, Some(100));
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let found = reader.completion_sessions("codex:bk", &origins()).unwrap();
    assert_eq!(
        found.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        ["codex:abc"]
    );
    assert_eq!(reader.completion_sessions("", &origins()).unwrap().len(), 2);
}
