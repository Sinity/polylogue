use super::*;
use crate::fixture::writer::{WriterArchive, prose, sid};

/// The private index follows the same committed inputs and authored rows as
/// the serving writer. Its lifetime and flush are independent of capture.
#[test]
fn another_index_follows_the_existing_archive_writer() {
    let mut fixture = WriterArchive::new();
    fixture.write("before", prose("before", 1, 1, "captured before startup"));
    let authority = fixture.writer.archive().clone();
    let before = authority.committed_position();

    let directory = tempfile::tempdir_in(&fixture.archive.root).unwrap();
    let path = directory.path().join("index.db");
    let conn = Connection::open(&path).unwrap();
    crate::schema::ensure_index(&conn).unwrap();
    drop(conn);
    let candidate = IndexWriter::start(
        &fixture.archive,
        path.clone(),
        authority.commit_reader(),
        crate::completion::CommitEvents::default(),
        Arc::default(),
        Arc::default(),
    )
    .unwrap();

    let wait_for = |position| {
        let published = &candidate.queue.published;
        let (state, _) = published
            .changed
            .wait_timeout_while(
                published.state.locked(),
                std::time::Duration::from_secs(30),
                |state| !state.position.index_covers(&position),
            )
            .unwrap();
        assert!(state.position.index_covers(&position));
    };
    wait_for(before);
    fixture.write("during", prose("during", 1, 2, "captured while building"));
    fixture.note("tag", Some("during"), None, "session:claude-code:during");
    let during = authority.committed_position();
    assert!(during.inputs > before.inputs);
    assert!(during.authored > before.authored);
    wait_for(during);

    let selected = fixture.reads().unwrap();
    assert_eq!(
        selected
            .reader()
            .unwrap()
            .messages(&sid("during"), false)
            .unwrap()
            .len(),
        1
    );
    let report = candidate
        .queue
        .ask(|reply| IndexWriterMessage::Flush {
            reply,
            search: None,
            archive_report: None,
        })
        .unwrap();
    assert!(report.errors.is_empty());
    let private = candidate.queue.read_pool(1, 8 << 20).unwrap();
    let selected = selected.reader().unwrap();
    let reader = private.reader().unwrap();
    assert_ne!(
        reader.index_identity().unwrap(),
        selected.index_identity().unwrap()
    );
    assert!(reader.messages(&sid("during"), false).unwrap().is_empty());
    drop(reader);
    drop(private);
    let conn = crate::archive::open_read(&path).unwrap();
    assert!(index_position(&conn).unwrap().index_covers(&during));
    drop(conn);
    drop(candidate);

    fixture.write(
        "after",
        prose("after", 1, 3, "captured after stopping the candidate"),
    );
    assert!(authority.committed_position().inputs > during.inputs);
}
