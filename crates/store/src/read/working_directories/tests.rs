use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[test]
fn every_directory_a_session_worked_in_is_named_once() {
    let mut fixture = WriterArchive::new();
    for (id, cwd) in [
        ("codex:a", vec!["/home/op/one", "/home/op/two"]),
        ("codex:b", vec!["/home/op/two"]),
        ("codex:c", vec![]),
    ] {
        let session = Session {
            cwd: cwd.into_iter().map(Into::into).collect(),
            ..Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
        };
        let prompt = message_in(
            id,
            &format!("{id}-prompt"),
            Role::User,
            1_000,
            vec![Block::Text {
                text: "prompt".into(),
            }],
        );
        fixture.write_session(session, vec![prompt]);
    }
    let db = crate::archive::open_write(&fixture.archive.paths.index_db(), 1).unwrap();
    db.execute_batch(
        "INSERT INTO session_place(session_pk, directory, calls, mentions)
         SELECT pk, '/home/op/three', 1, 0 FROM session
         UNION ALL SELECT pk, '/home/op/two', 1, 0 FROM session
         UNION ALL SELECT pk, '/mentioned', 0, 1 FROM session;",
    )
    .unwrap();
    drop(db);
    let reads = fixture.reads().unwrap();
    let named = reads
        .reader()
        .unwrap()
        .session_working_directories()
        .unwrap();
    assert_eq!(
        named,
        BTreeSet::from([
            PathBuf::from("/home/op/one"),
            PathBuf::from("/home/op/two"),
            PathBuf::from("/home/op/three")
        ])
    );
}
