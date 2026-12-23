//! The archive writer's commits: positions, read-back after a position, the
//! request ID rule, and user writes beside the index writer.
use super::*;
use crate::source::ArchiveSchema;
use crate::staging::PreparedBatch;
use crate::{InputKey, Observation};

fn source_observation(input: &str, bytes: &[u8]) -> Batch {
    Batch {
        input: InputKey {
            id: input.into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        change: crate::Change::First,
        observation: Some(Observation {
            machine: "test-machine".into(),
            host: "test-host".into(),
            path: format!("/home/op/{input}"),
            path_bytes: format!("/home/op/{input}").into_bytes(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length: bytes.len() as u64,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    }
}

/// Captures `bytes` as the whole of a new file `input`.
fn capture(archive: &Archive, writer: &Writer, input: &str, bytes: &[u8]) -> StoredInput {
    writer
        .store_bytes(
            archive.prepare_bytes(bytes).unwrap(),
            source_observation(input, bytes),
        )
        .unwrap()
}

#[test]
fn a_mixed_capture_group_keeps_each_inputs_own_earlier_chain() {
    let w = crate::fixture::writer::WriterArchive::new();
    capture(&w.archive, &w.writer, "left", b"left old contents");
    capture(&w.archive, &w.writer, "right", b"right old contents");
    let group = [
        ("new-a", b"unseen a".as_slice(), crate::Change::First),
        ("right", b"right again", crate::Change::Rewritten),
        ("new-b", b"unseen b", crate::Change::First),
        ("left", b"left again", crate::Change::First),
    ]
    .into_iter()
    .map(|(input, bytes, change)| {
        let mut batch = source_observation(input, bytes);
        let file = w.archive.prepare_bytes(bytes).unwrap();
        batch.change = change;

        PreparedBatch::new(batch, vec![file])
    })
    .collect();
    let committed = w.writer.store_group(group).unwrap();
    let chains: Vec<_> = committed
        .into_iter()
        .map(|entry| entry.unwrap().stored.chain)
        .collect();
    assert_eq!(chains, [1, 2, 1, 2]);
    let conn = inputs(&w.archive);
    let agreements = conn
        .prepare(
            "SELECT input, agrees_with_chain, agrees_through FROM inputs.chain
         WHERE number = 2 OR input LIKE 'new-%' ORDER BY input",
        )
        .unwrap()
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<i64>>(1)?,
                row.get::<_, u64>(2)?,
            ))
        })
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        agreements,
        [
            ("left".to_owned(), Some(1), 5),
            ("new-a".to_owned(), None, 0),
            ("new-b".to_owned(), None, 0),
            ("right".to_owned(), Some(1), 6),
        ]
    );
}

#[test]
fn revision_and_observation_commit_together_across_restart() {
    let directory = tempfile::tempdir().unwrap();
    let head = {
        let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        capture(&archive, &writer, "first", b"first synthetic file");
        capture(&archive, &writer, "second", b"second synthetic file");
        writer.archive_position().inputs
    };
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    assert_eq!(writer.archive_position().inputs, head);
    capture(&archive, &writer, "third", b"third synthetic file");
    let conn = inputs(&archive);
    let rows = conn
        .prepare(
            "SELECT r.input,r.commit_number,o.commit_number
        FROM inputs.revision r JOIN inputs.observation o ON r.input=o.input
        ORDER BY r.commit_number",
        )
        .unwrap()
        .query_map([], |r| <(String, u64, u64)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        rows,
        [
            ("first".into(), head - 1, head - 1),
            ("second".into(), head, head),
            ("third".into(), head + 1, head + 1),
        ]
    );
}

fn setting(id: &str, value: &str) -> UserRequest {
    UserRequest {
        authorship: polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
        },
        id: id.into(),
        machine: "machine".into(),
        at: Timestamp::from_unix_ms(1).unwrap(),
        write: UserWrite::SetSetting {
            key: "browser.actions".into(),
            value: value.into(),
            machine: None,
        },
    }
}

/// The committed commit number of one archive file.
fn commit_number(archive: &Archive, schema: ArchiveSchema) -> u64 {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach(&conn, &archive.paths, &[schema]).unwrap();
    crate::source::commit_number(&conn, schema).unwrap()
}

#[test]
fn a_repeated_request_id_answers_the_first_commit_and_writes_nothing() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let first = archive
        .writer
        .archive()
        .submit(setting("repeated", "on"), None)
        .unwrap();
    let intervening = archive
        .writer
        .archive()
        .submit(setting("intervening", "off"), None)
        .unwrap();
    assert!(first.position < intervening.position);
    let counter = commit_number(&archive.archive, ArchiveSchema::Authored);
    let again = archive
        .writer
        .archive()
        .submit(setting("repeated", "on"), None)
        .unwrap();
    assert_eq!(again.position, first.position);
    assert_eq!(again.outcome.outcome.id, first.outcome.outcome.id);
    assert!(again.outcome.outcome.repeat);
    assert_eq!(
        commit_number(&archive.archive, ArchiveSchema::Authored),
        counter
    );
    let committed = archive
        .writer
        .archive()
        .committed_for("repeated")
        .unwrap()
        .expect("the request is recorded");
    assert_eq!(committed.outcome.id, first.outcome.outcome.id);
}

#[test]
fn accepted_deliveries_are_pending_until_their_commit() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let sender = archive.writer.archive().clone();
    let pause = sender.pause_user_dispatch_for_test("delivery-one", DispatchStage::Owned);
    let delivery = UserRequest {
        id: "delivery-one".into(),
        write: UserWrite::Deliver(polylogue_model::user::Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:recipient".into()),
            sender: polylogue_model::DeliverySender::Hook,
            event: polylogue_model::DeliveryEvent::SessionStart,
            cwd: None,
            text: "synthetic brief".into(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: Some(polylogue_model::ReadPosition {
                index_instance: "synthetic".into(),
                index: 1,
                inputs: 1,
                authored: 7,
                queries: 0,
            }),
            channel: None,
            control: None,
            chat: None,
        }),
        ..setting("delivery-one", "on")
    };
    let committed = sender.accept_delivery(delivery.clone()).unwrap();
    pause.wait().unwrap();
    let pending = |sender: &crate::archive::writer::ArchiveSender| {
        sender
            .pending_deliveries()
            .iter()
            .map(|request| match &request.write {
                UserWrite::Deliver(delivery) => (
                    request.id.clone(),
                    delivery
                        .read_position
                        .as_ref()
                        .map(|position| position.authored),
                ),
                _ => panic!("a delivery"),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(pending(&sender), [("delivery-one".to_owned(), Some(7))]);
    let repeated = sender.accept_delivery(delivery).unwrap();
    assert_eq!(pending(&sender)[0], ("delivery-one".to_owned(), Some(7)));
    pause.release();
    let first = committed.recv().unwrap().unwrap();
    let again = repeated.recv().unwrap().unwrap();
    assert_eq!(again.position, first.position);
    assert!(again.outcome.outcome.repeat);
    assert!(sender.pending_deliveries().is_empty());
}

#[test]
fn a_user_write_commits_while_the_index_writer_holds_a_transaction() {
    use crate::fault::{self, Action};
    let mut archive = crate::fixture::writer::WriterArchive::new();
    fault::clear();
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let writer = archive.writer.sender();
    let held = std::thread::spawn(move || {
        archive.write(
            "held-session",
            crate::fixture::writer::prose("held-session", 1, 1_000, "a synthetic prompt"),
        );
        archive
    });
    fault::wait_held();
    // The index writer is inside its transaction; a user write needs one
    // archive commit only.
    let committed = writer
        .archive()
        .submit(setting("while-held", "on"), None)
        .unwrap();
    assert!(!committed.outcome.outcome.repeat);
    fault::release();
    held.join().unwrap();
    fault::clear();
}

#[test]
fn followed_returns_once_the_index_holds_the_alternate_text() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let committed = archive
        .writer
        .archive()
        .commit(Group::RestoredRequest(Box::new(super::alternate())))
        .unwrap();
    archive.writer.followed(committed.position, None).unwrap();
    assert!(archive.writer.followed_position() >= committed.position);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let mut found = 0;
    pool.reader()
        .unwrap()
        .visit_alternate_search("pierwszy", Some("pl"), |_| {
            found += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(found, 1);
}

#[test]
fn followed_ends_with_the_writer_and_at_a_past_deadline() {
    let far_ahead = || Position {
        inputs: u64::MAX,
        authored: u64::MAX,
        queries: u64::MAX,
    };
    let mut archive = crate::fixture::writer::WriterArchive::new();
    let sender = archive.writer.sender();
    let limit = crate::read::limit::ReadLimit::new(
        std::time::Duration::ZERO,
        crate::cancellation::Cancellation::default(),
    );
    assert!(matches!(
        sender.followed(far_ahead(), Some(&limit)),
        Err(StoreError::ReadDeadlineExceeded)
    ));
    archive.writer.stop();
    assert!(matches!(
        sender.followed(far_ahead(), None),
        Err(StoreError::WriterGone)
    ));
}

/// Stores `bytes` as the step `change` of input `input` found at `path`.
fn step(
    archive: &Archive,
    writer: &Writer,
    input: &str,
    path: &str,
    change: crate::Change,
    bytes: &[u8],
    length: u64,
) -> StoredInput {
    let file = archive.prepare_bytes(bytes).unwrap();
    let batch = Batch {
        input: InputKey {
            id: input.into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        change,
        observation: Some(Observation {
            machine: "test-machine".into(),
            host: "test-host".into(),
            path: path.into(),
            path_bytes: path.as_bytes().to_vec(),
            facts: Some(crate::FileFacts {
                device: 1,
                inode: 2,
                size: length,
                mtime_ns: 3,
                ctime_ns: 4,
            }),
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    };
    writer
        .store_group(vec![PreparedBatch::new(batch, vec![file])])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap()
        .stored
}

/// A connection with inputs.db attached read-only.
fn inputs(archive: &Archive) -> rusqlite::Connection {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach(&conn, &archive.paths, &[ArchiveSchema::Inputs]).unwrap();
    conn
}

fn rows(archive: &Archive, sql: &str) -> i64 {
    inputs(archive)
        .query_row(sql, [], |row| row.get(0))
        .unwrap()
}

/// An append at the location the input was last observed at adds a
/// revision and no observation; an append at another location and a
/// rewrite each add one (docs/archive.md, stored inputs).
#[test]
fn appends_at_same_location_add_no_observation() {
    let w = crate::fixture::writer::WriterArchive::new();
    let (archive, writer) = (&w.archive, &w.writer);
    step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::First,
        b"one\n",
        4,
    );
    step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::Appended { from: 4 },
        b"two\n",
        8,
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.revision WHERE input = 'file'"
        ),
        2
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.observation WHERE input = 'file'"
        ),
        1
    );
    step(
        archive,
        writer,
        "file",
        "/home/op/b",
        crate::Change::Appended { from: 8 },
        b"three\n",
        14,
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.observation WHERE input = 'file' AND kind = 'appended'"
        ),
        1
    );
    step(
        archive,
        writer,
        "file",
        "/home/op/b",
        crate::Change::Rewritten,
        b"other\n",
        6,
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.observation WHERE input = 'file'"
        ),
        3
    );
    // Each revision keeps when its bytes were read.
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.revision WHERE input = 'file' AND seen_at = 1"
        ),
        4
    );
}

/// A rewrite back to bytes an earlier chain of the same input holds
/// continues that chain: a revision of it, no second chain and no extent.
#[test]
fn an_exact_rewrite_is_not_hidden_by_a_newer_longer_prefix_match() {
    for original in [b"A".as_slice(), b"".as_slice()] {
        let w = crate::fixture::writer::WriterArchive::new();
        let capture = |change, bytes: &[u8]| {
            step(
                &w.archive,
                &w.writer,
                "file",
                "/source/file",
                change,
                bytes,
                bytes.len() as u64,
            )
        };
        let first = capture(crate::Change::First, original);
        capture(crate::Change::Rewritten, b"X");
        capture(crate::Change::Rewritten, b"AB");
        let restored = capture(crate::Change::Rewritten, original);
        assert_eq!(restored.chain, first.chain);
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(*) FROM inputs.chain WHERE input='file'"
            ),
            3
        );
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(*) FROM inputs.revision WHERE input='file'"
            ),
            4
        );
    }
}

#[test]
fn a_rewrite_to_an_earlier_chains_bytes_continues_that_chain() {
    let w = crate::fixture::writer::WriterArchive::new();
    let (archive, writer) = (&w.archive, &w.writer);
    let first = step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::First,
        b"one\n",
        4,
    );
    step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::Rewritten,
        b"other\n",
        6,
    );
    let back = step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::Rewritten,
        b"one\n",
        4,
    );
    assert_eq!(back.chain, first.chain);
    assert_eq!(
        rows(
            archive,
            "SELECT count(DISTINCT chain) FROM inputs.revision WHERE input = 'file'"
        ),
        2
    );
    assert_eq!(
        rows(
            archive,
            "SELECT chain FROM inputs.revision WHERE input = 'file' ORDER BY number DESC LIMIT 1"
        ),
        first.chain
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.extent WHERE input = 'file'"
        ),
        2
    );
    assert_eq!(
        rows(
            archive,
            "SELECT count(*) FROM inputs.chain WHERE input = 'file'"
        ),
        2
    );
    // The file then grows from the earlier chain's bytes.
    let grown = step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::Appended { from: 4 },
        b"two\n",
        8,
    );
    assert_eq!(grown.chain, first.chain);
    // A rewrite to a prefix of an earlier chain is new bytes: a chain of its own.
    let prefix = step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::Rewritten,
        b"on",
        2,
    );
    assert_ne!(prefix.chain, first.chain);
}

#[test]
fn captured_agreement_matches_chain_bytes_after_growth_and_a_return() {
    use crate::archive::writer::agreement::{Agreement, recorded};

    let w = crate::fixture::writer::WriterArchive::new();
    let archive = &w.archive;
    let input = "file";
    let capture = |change, bytes: &[u8], length| {
        step(
            archive,
            &w.writer,
            input,
            "/home/op/a",
            change,
            bytes,
            length,
        )
        .chain
    };
    let first: &[u8] = b"header|alpha|xyz";
    let prefix: &[u8] = b"header|";
    let grown: &[u8] = b"header|alpha|abc";
    let longer_match: &[u8] = b"header|alpha|xy-new";
    let tied: &[u8] = b"header|alpha|z";
    let first_chain = capture(crate::Change::First, first, first.len() as u64);
    let grown_chain = capture(crate::Change::Rewritten, prefix, prefix.len() as u64);
    assert_ne!(grown_chain, first_chain);
    assert_eq!(
        capture(
            crate::Change::Appended {
                from: prefix.len() as u64
            },
            &grown[prefix.len()..],
            grown.len() as u64,
        ),
        grown_chain
    );
    let conn = inputs(archive);
    assert_eq!(
        recorded(&conn, input).unwrap().0[&grown_chain],
        Agreement {
            begins_like: Some(first_chain),
            agrees_to: prefix.len() as u64
        },
    );

    let blobs = archive.blobs().unwrap();
    let read = |chain, expected: &[u8]| {
        let length = expected.len() as u64;
        let actual = archive
            .stored_chain(input, chain, length)
            .unwrap()
            .read_range(&blobs, 0, length)
            .unwrap();
        assert_eq!(actual, expected);
        actual
    };
    let check = |chain, bytes: &[u8], earlier: &[(i64, Vec<u8>)]| {
        let actual = read(chain, bytes);
        let (prefix, parent) = earlier
            .iter()
            .map(|(parent, stored)| {
                let prefix = actual
                    .iter()
                    .zip(stored)
                    .take_while(|(a, b)| a == b)
                    .count() as u64;
                (prefix, *parent)
            })
            .max()
            .unwrap();
        assert_eq!(
            recorded(&conn, input).unwrap().0[&chain],
            Agreement {
                begins_like: Some(parent),
                agrees_to: prefix
            },
        );
        actual
    };

    let mut earlier = vec![
        (first_chain, read(first_chain, first)),
        (grown_chain, read(grown_chain, grown)),
    ];
    let third_chain = capture(
        crate::Change::Rewritten,
        longer_match,
        longer_match.len() as u64,
    );
    earlier.push((third_chain, check(third_chain, longer_match, &earlier)));
    assert_eq!(
        capture(crate::Change::Rewritten, first, first.len() as u64),
        first_chain
    );
    let fourth_chain = capture(crate::Change::Rewritten, tied, tied.len() as u64);
    check(fourth_chain, tied, &earlier);
}

/// The observation's length is the length of the revision when it was
/// observed: a file stored in two steps of one read keeps the first step's.
#[test]
fn an_observation_keeps_the_length_its_step_stored() {
    let w = crate::fixture::writer::WriterArchive::new();
    let (archive, writer) = (&w.archive, &w.writer);
    step(
        archive,
        writer,
        "file",
        "/home/op/a",
        crate::Change::First,
        b"first half\n",
        11,
    );
    let file = archive.prepare_bytes(b"second half\n".as_slice()).unwrap();
    let batch = Batch {
        input: InputKey {
            id: "file".into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        change: crate::Change::Appended { from: 11 },
        observation: None,
        continues: true,
        new_blob: None,
        blobs: Vec::new(),
        length: 23,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    };
    writer
        .store_group(vec![PreparedBatch::new(batch, vec![file])])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(
        rows(
            archive,
            "SELECT length FROM inputs.revision WHERE input = 'file'"
        ),
        23
    );
    assert_eq!(
        rows(
            archive,
            "SELECT length FROM inputs.observation WHERE input = 'file'"
        ),
        11
    );
}

/// An imported file is one commit of one chain.
#[test]
fn an_imported_file_is_one_commit_of_one_chain() {
    imported_on_two_archives();
}

/// An input named by its content has the same input, revision and extent
/// rows on every archive that imports it (observations aside).
#[test]
fn a_content_named_input_on_two_archives_has_the_same_input_revision_and_extent_rows() {
    let record = imported_on_two_archives();
    assert_eq!(record[0], record[1]);
}

/// Imports one file into two new archives; each import is one commit of
/// one chain. Returns each archive's input, revision and extent rows.
fn imported_on_two_archives() -> Vec<Vec<String>> {
    let bytes = b"synthetic exported conversation\n";
    let mut record = Vec::new();
    for _ in 0..2 {
        let w = crate::fixture::writer::WriterArchive::new();
        let before = commit_number(&w.archive, ArchiveSchema::Inputs);
        w.writer
            .store_group(vec![super::imported(&w.archive, bytes)])
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        assert_eq!(commit_number(&w.archive, ArchiveSchema::Inputs), before + 1);
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(DISTINCT chain) FROM inputs.revision"
            ),
            1
        );
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(*) FROM inputs.chain WHERE agrees_with_chain IS NULL AND agrees_through = 0"
            ),
            1
        );
        let conn = inputs(&w.archive);
        let mut statement = conn
            .prepare(
                "SELECT 'input', id, origin, '', '' FROM inputs.input
                 UNION ALL SELECT 'revision', input, number, chain, length FROM inputs.revision
                 UNION ALL SELECT 'extent', input, chain, chain_offset, hex(blob) FROM inputs.extent
                 ORDER BY 1, 2, 3",
            )
            .unwrap();
        let these: Vec<String> = statement
            .query_map([], |row| {
                Ok((0..5)
                    .map(|n| format!("{:?}", row.get_ref(n).unwrap()))
                    .collect::<Vec<_>>()
                    .join(" "))
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        record.push(these);
    }
    record
}

/// "Latest" is ordered by the observation ID, so a VACUUM, which may
/// renumber rows, changes no answer.
#[test]
fn after_vacuum_the_known_inputs_and_the_import_members_read_the_same() {
    let w = crate::fixture::writer::WriterArchive::new();
    let (archive, writer) = (&w.archive, &w.writer);
    for (input, path) in [
        ("one", "/home/op/a"),
        ("two", "/home/op/a"),
        ("three", "/home/op/b"),
    ] {
        step(
            archive,
            writer,
            input,
            path,
            crate::Change::First,
            input.as_bytes(),
            input.len() as u64,
        );
    }
    let mut item = super::imported(archive, b"exported\n");
    item.batch_mut().observation.as_mut().unwrap().import = Some(crate::ImportMember {
        version: 1,
        import_id: "vacuum".into(),
        member: "file-Example.dat".into(),
        authorship: None,
        not_expanded: None,
        format: None,
    });
    writer
        .store_group(vec![item])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    let read = || {
        let pool = crate::ReadPool::open(archive).unwrap();
        let reader = pool.reader().unwrap();
        let known: Vec<(String, Vec<u8>)> = reader
            .known_inputs("test-machine")
            .unwrap()
            .into_iter()
            .map(|known| (known.input_id, known.path_bytes))
            .collect();
        (
            known,
            reader.query("SELECT observation,import_id,input,member FROM import_member ORDER BY observation",&[]).unwrap(),
        )
    };
    writer
        .followed(writer.archive().committed_position(), None)
        .unwrap();
    let before = read();
    crate::archive::open_write(&archive.paths.inputs_db(), crate::archive::cache::SETUP)
        .unwrap()
        .execute_batch("VACUUM")
        .unwrap();
    assert_eq!(read(), before);
    // Two locations and one import.
    assert_eq!(before.0.len(), 3);
    assert_eq!(before.1.len(), 1);
}

/// An archive writer with nothing to do truncates its write-ahead log once.
#[test]
fn an_idle_archive_writer_truncates_its_log() {
    let archive = crate::fixture::writer::WriterArchive::new();
    archive
        .writer
        .archive()
        .submit(setting("before-idle", "on"), None)
        .unwrap();
    let log = crate::index::file::with_suffix(&archive.archive.paths.authored_db(), "-wal");
    assert!(std::fs::metadata(&log).unwrap().len() > 0);
    let deadline =
        std::time::Instant::now() + crate::archive::IDLE_AFTER + std::time::Duration::from_secs(10);
    while std::fs::metadata(&log).unwrap().len() > 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the idle writer kept its log"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

fn prepared_source(archive: &Archive, input: &str, body: &[u8]) -> PreparedBatch {
    PreparedBatch::new(
        source_observation(input, body),
        vec![archive.prepare_bytes(body).unwrap()],
    )
}

#[test]
fn independent_units_rollback_in_order_and_keep_synced_bodies() {
    let w = crate::fixture::writer::WriterArchive::new();
    let make = |input: &str, body: &[u8]| prepared_source(&w.archive, input, body);
    let before = w.writer.archive_position().inputs;
    let result = w
        .writer
        .archive()
        .commit_groups(vec![
            vec![make("first", b"a")],
            vec![
                make("refused", b"shared"),
                make("first", b"orphan").expect_missing(),
            ],
            vec![make("last", b"shared")],
        ])
        .unwrap();
    assert_eq!(result.position.inputs, before + 1);
    let [first, refused, conflict, last] = result.outcome.try_into().unwrap();
    assert_eq!(first.unwrap().bytes_written, 1);
    assert!(refused.is_err() && conflict.is_err());
    assert_eq!(last.unwrap().bytes_written, 6);
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(
        (
            report.segment_syncs,
            report.archive_write.blob_catalog_commits,
            report.archive_write.capture_commits
        ),
        (1, 1, 1)
    );
    let conn = inputs(&w.archive);
    let observations = conn
        .prepare("SELECT input, substr(id,18,16) FROM inputs.observation ORDER BY id")
        .unwrap()
        .query_map([], |r| <(String, String)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        observations,
        [
            ("first".into(), "0000000000000001".into()),
            ("last".into(), "0000000000000002".into())
        ]
    );
    assert_eq!(rows(&w.archive, "SELECT count(*) FROM inputs.revision"), 2);
    assert_eq!(rows(&w.archive, "SELECT count(*) FROM inputs.blob"), 3);
    assert_eq!(
        w.archive
            .blobs()
            .unwrap()
            .read_range(&hashed_blobs::Hash::of(b"orphan"), 0, 6)
            .unwrap(),
        b"orphan"
    );
}

#[test]
fn a_stale_same_length_head_leaves_only_a_catalog_commit() {
    let w = crate::fixture::writer::WriterArchive::new();
    let old = capture(&w.archive, &w.writer, "source", b"abc");
    let mut append = source_observation("source", b"abcdef");
    append.change = Change::Appended { from: 3 };
    let stale = || {
        PreparedBatch::new(
            append.clone(),
            vec![w.archive.prepare_bytes(&b"def"[..]).unwrap()],
        )
        .with_expected_head(old.revision.unwrap(), old.chain, old.length)
    };
    let mut replacement = source_observation("source", b"xyz");
    replacement.change = Change::Rewritten;
    w.writer
        .store_bytes(w.archive.prepare_bytes(&b"xyz"[..]).unwrap(), replacement)
        .unwrap();
    let before = w.writer.archive_position().inputs;
    for _ in 0..2 {
        let result = w.writer.archive().commit_group(vec![stale()]).unwrap();
        assert!(matches!(
            result.outcome[0],
            Err(StoreError::SourceChanged(_))
        ));
        assert_eq!(result.position.inputs, before + 1);
        assert_eq!(w.writer.archive_position().inputs, before + 1);
        assert_eq!(
            rows(
                &w.archive,
                "SELECT CAST(value AS INTEGER) FROM inputs.meta WHERE key='capture_commit'"
            ),
            before as i64
        );
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(*) FROM inputs.commit_identity WHERE commit_number = (SELECT CAST(value AS INTEGER) FROM inputs.meta WHERE key='commit_number')"
            ),
            1
        );
        assert_eq!(rows(&w.archive, "SELECT count(*) FROM inputs.extent"), 2);
    }
    assert_eq!(
        w.archive
            .blobs()
            .unwrap()
            .read_range(&hashed_blobs::Hash::of(b"def"), 0, 3)
            .unwrap(),
        b"def"
    );
    w.writer
        .followed(w.writer.archive_position(), None)
        .unwrap();
}

#[test]
fn native_sightings_name_their_encoding_even_when_lengths_repeat() {
    let w = crate::fixture::writer::WriterArchive::new();
    let sighting = |encoded: &[u8], n, length| {
        let mut batch = source_observation("rollout", b"abc");
        let files = if n == 0 {
            vec![w.archive.prepare_bytes(&b"abc"[..]).unwrap()]
        } else {
            batch.change = Change::Observed {
                revision: 1,
                chain: 1,
            };
            Vec::new()
        };
        let observation = batch.observation.as_mut().unwrap();
        observation.path_bytes = format!("rollout-{n}.zst").into_bytes();
        observation.container = Some(crate::InContainer {
            container: BlobHash::of(encoded),
            format: "zstd".into(),
            container_length: length,
            member_count: 1,
            position: 0,
            kind: "file".into(),
            path_bytes: format!("rollout-{n}").into_bytes(),
            stored_length: Some(length),
            checksum: None,
            modified_at: Some(n),
            within: None,
            directories: Vec::new(),
        });
        w.writer
            .archive()
            .commit_group(vec![PreparedBatch::new(batch, files)])
            .unwrap()
            .outcome
            .pop()
            .unwrap()
    };
    let bodies = [b"frame X", b"frame Y", b"frame X"];
    for (n, body) in bodies.iter().enumerate() {
        sighting(*body, n as i64, body.len() as u64).unwrap();
    }
    let before = w.writer.archive_position();
    assert!(matches!(
        sighting(b"frame X", 3, 8),
        Err(StoreError::Conflict(_))
    ));
    assert_eq!(w.writer.archive_position(), before);
    let db = inputs(&w.archive);
    let seen = db.prepare(
        "SELECT json_extract(details_json,'$.encoded[0]'),json_extract(details_json,'$.encoded[1]')
         FROM inputs.observation ORDER BY id"
    ).unwrap().query_map([], |r| <(String,i64)>::try_from(r)).unwrap()
        .collect::<rusqlite::Result<Vec<_>>>().unwrap();
    assert_eq!(seen, bodies.map(|body| (BlobHash::of(body).to_string(), 0)));
    assert_eq!(
        rows(&w.archive, "SELECT count(*) FROM inputs.container_member"),
        2
    );
    assert_eq!(rows(&w.archive, "SELECT count(*) FROM inputs.revision"), 1);
}

#[test]
fn chunked_rewrites_compare_repeated_chunks_and_reuse_the_original_chain() {
    let w = crate::fixture::writer::WriterArchive::new();
    let mut bytes = vec![b'a'; (2 << 20) + 19];
    let different = (1 << 20) + 7;
    let write = |body: &[u8], change| {
        let mut batch = source_observation("document", body);
        batch.change = change;
        let item = w.archive.prepare_chunked(body).unwrap().place(batch);
        w.writer
            .archive()
            .commit_group(vec![item])
            .unwrap()
            .outcome
            .pop()
            .unwrap()
            .unwrap()
    };
    let first = write(&bytes, Change::First);
    bytes[different] = b'b';
    let changed = write(&bytes, Change::Rewritten);
    assert_ne!(first.chain, changed.chain);
    assert_eq!(
        rows(
            &w.archive,
            "SELECT agrees_through FROM inputs.chain WHERE number=2"
        ),
        different as i64
    );
    bytes[different] = b'a';
    let restored = write(&bytes, Change::Rewritten);
    assert_eq!(
        (restored.revision, restored.chain, restored.bytes_written),
        (Some(3), first.chain, 0)
    );
}

#[test]
fn standalone_bodies_waiting_together_share_one_sync_and_one_identity() {
    use crate::fault::{self, Action};
    let w = crate::fixture::writer::WriterArchive::new();
    let before = w.writer.archive_position().inputs;
    let submit = |n| {
        let body = w
            .archive
            .prepare_bytes(format!("body {n}").as_bytes())
            .unwrap();
        let (reply, wait) = sync_channel(1);
        w.writer
            .archive()
            .send_capture(Capture::Admit(captured::Submission::Blobs(
                vec![body],
                reply,
            )))
            .unwrap();
        wait
    };
    fault::arm("segment.after_append", "", Action::Hold, 0, 1);
    let first = submit(0);
    let held = fault::wait_held_within(std::time::Duration::from_secs(10));
    let queued: Vec<_> = (1..=8).map(submit).collect();
    fault::release();
    first.recv().unwrap().unwrap();
    for wait in queued {
        wait.recv().unwrap().unwrap();
    }
    fault::clear();
    assert!(held);
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(
        (
            report.blobs_appended,
            report.segment_syncs,
            report.archive_write.blob_catalog_commits
        ),
        (9, 2, 2)
    );
    assert_eq!(w.writer.archive_position().inputs, before + 2);
}

#[test]
fn a_first_observation_at_another_path_reuses_the_same_inputs_bytes() {
    for bytes in [b"".as_slice(), b"abc".as_slice()] {
        let w = crate::fixture::writer::WriterArchive::new();
        let capture = |path: &str| {
            step(
                &w.archive,
                &w.writer,
                "file",
                path,
                crate::Change::First,
                bytes,
                bytes.len() as u64,
            )
        };
        let original = capture("/source/original");
        let alias = capture("/source/alias");
        assert_eq!(alias.chain, original.chain);
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(*) FROM inputs.revision WHERE input='file' AND kind='first'"
            ),
            2
        );
        assert_eq!(
            rows(
                &w.archive,
                "SELECT count(DISTINCT path_bytes) FROM inputs.observation WHERE input='file'"
            ),
            2
        );
    }
}
