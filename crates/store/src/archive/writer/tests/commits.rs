//! The archive writer's commits: positions, read-back after a position, the
//! request ID rule, and user writes beside the index writer.
use super::*;
use crate::fixture::changes::PreparedBatch;
use crate::read::RevisionPoint;
use crate::source::ArchiveSchema;
use crate::staging::{Op, Store};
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
            seen_at_ms: 0,
            import: None,
            container: None,
            database: None,
        }),
        length: bytes.len() as u64,
        parse: Vec::new(),
        release: Default::default(),
    }
}

/// What the archive holds where `stored` says, each blob checked by its hash.
fn stored(archive: &Archive, stored: &StoredInput) -> Vec<u8> {
    archive
        .stored_chain(&stored.input, stored.chain, stored.length)
        .unwrap()
        .read_range(&archive.blobs().unwrap(), 0, stored.length)
        .unwrap()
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
    let committed: Vec<_> = w
        .writer
        .store_group(group)
        .unwrap()
        .into_iter()
        .map(|entry| entry.unwrap().stored)
        .collect();
    let chains: Vec<_> = committed.iter().map(|entry| entry.chain).collect();
    assert_eq!(chains, [1, 2, 1, 2]);
    for (entry, bytes) in committed.iter().zip([
        b"unseen a".as_slice(),
        b"right again",
        b"unseen b",
        b"left again",
    ]) {
        assert_eq!(stored(&w.archive, entry), bytes);
    }
}

#[test]
fn revision_and_observation_commit_together_across_restart() {
    let directory = tempfile::tempdir().unwrap();
    let head = {
        let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        capture(&archive, &writer, "first", b"first synthetic file");
        capture(&archive, &writer, "second", b"second synthetic file");
        writer.archive_position().inputs
    };
    let (archive, _lock) = crate::fixture::writer::open_counting(directory.path()).unwrap();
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
    let pause = crate::fault::pause("write.user_owned", "delivery-one");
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
    let found =
        crate::fixture::options::alternates_holding(&pool.reader().unwrap(), "pierwszy", "pl");
    assert_eq!(found.len(), 1);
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
    step_at(archive, writer, input, (path, 0), change, bytes, length)
}

/// [`step`], seen at a time in milliseconds.
pub(crate) fn step_at(
    archive: &Archive,
    writer: &Writer,
    input: &str,
    (path, seen_at_ms): (&str, i64),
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
            seen_at_ms,
            import: None,
            container: None,
            database: None,
        }),
        length,
        parse: Vec::new(),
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
            "SELECT count(*) FROM inputs.revision WHERE input = 'file' AND seen_at = 0"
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

/// Growth, rewrites that begin like an earlier chain and a return to one
/// leave the bytes of every chain as they were captured.
#[test]
fn every_chain_reads_back_as_captured_after_growth_and_a_return() {
    let w = crate::fixture::writer::WriterArchive::new();
    let capture = |change, bytes: &[u8], length: usize| {
        let (archive, path) = (&w.archive, "/home/op/a");
        step(
            archive,
            &w.writer,
            "file",
            path,
            change,
            bytes,
            length as u64,
        )
    };
    let rewrite = |bytes: &[u8]| capture(crate::Change::Rewritten, bytes, bytes.len());
    let first = b"header|alpha|xyz";
    let mut kept = vec![(
        capture(crate::Change::First, first, first.len()),
        &first[..],
    )];
    let start = rewrite(b"header|");
    let grown = capture(crate::Change::Appended { from: 7 }, b"alpha|abc", 16);
    assert_eq!(grown.chain, start.chain);
    kept.push((grown, b"header|alpha|abc"));
    // As long as the first chain, and equal to it but for the last byte.
    for bytes in [&b"header|alpha|xy-"[..], b"header|alpha|xy-new"] {
        kept.push((rewrite(bytes), bytes));
    }
    let chains: std::collections::BTreeSet<_> = kept.iter().map(|(at, _)| at.chain).collect();
    assert_eq!(chains.len(), kept.len());
    let back = rewrite(first);
    assert_eq!((back.chain, back.bytes_written), (kept[0].0.chain, 0));
    for (at, bytes) in &kept {
        assert_eq!(stored(&w.archive, at), *bytes);
    }
}

/// An earlier chain whose bytes cannot be read is not taken for equal: the
/// file's own bytes start a chain.
#[test]
fn a_rewrite_never_returns_to_a_chain_that_cannot_be_read() {
    let w = crate::fixture::writer::WriterArchive::new();
    let first = capture(&w.archive, &w.writer, "file", b"the same bytes");
    let mut other = source_observation("file", b"something else");
    other.change = Change::Rewritten;
    let body = w.archive.prepare_bytes(&b"something else"[..]).unwrap();
    w.writer.store_bytes(body, other).unwrap();
    // The chain now names a blob the archive never stored.
    let conn =
        crate::archive::open_write(&w.archive.paths.inputs_db(), crate::archive::cache::SETUP)
            .unwrap();
    let changed = conn.execute_batch(
        "PRAGMA foreign_keys=OFF; DROP TRIGGER IF EXISTS extent_is_kept;
         UPDATE extent SET blob = zeroblob(32) WHERE chain = 1;",
    );
    changed.unwrap();
    let mut again = source_observation("file", b"the same bytes");
    again.change = Change::Rewritten;
    let body = w.archive.prepare_bytes(&b"the same bytes"[..]).unwrap();
    let back = w.writer.store_bytes(body, again).unwrap();
    assert_ne!(back.chain, first.chain);
    assert_eq!(stored(&w.archive, &back), b"the same bytes");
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
        change: crate::Change::Continued,
        observation: None,
        length: 23,
        parse: Vec::new(),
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
            "SELECT max(length) FROM inputs.revision WHERE input = 'file'"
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
        assert_eq!(rows(&w.archive, "SELECT count(*) FROM inputs.chain"), 1);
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

/// A chain's number is its reading time, raised only above the same input's
/// newest entry, so it does not depend on which other files came first.
#[test]
fn chains_are_numbered_alike_whichever_input_arrives_first() {
    let first = |input, at| (input, crate::Change::First, at);
    let again = |input, at| (input, crate::Change::Rewritten, at);
    let numbers = |order: &[(&str, crate::Change, i64)]| {
        let w = crate::fixture::writer::WriterArchive::new();
        for (input, change, at) in order {
            let bytes = format!("{input} {change:?}").into_bytes();
            let mut batch = source_observation(input, &bytes);
            batch.change = change.clone();
            batch.observation.as_mut().unwrap().seen_at_ms = *at;
            w.writer
                .store_bytes(w.archive.prepare_bytes(bytes.as_slice()).unwrap(), batch)
                .unwrap();
        }
        inputs(&w.archive)
            .prepare("SELECT input, number, chain FROM inputs.revision ORDER BY input, number")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<rusqlite::Result<Vec<(String, i64, i64)>>>()
            .unwrap()
    };
    // The clock stands still between the two readings of `left`.
    let expected = [
        ("left".to_owned(), 10_000, 10_000),
        ("left".to_owned(), 10_001, 10_001),
        ("right".to_owned(), 5_000, 5_000),
        ("right".to_owned(), 20_000, 20_000),
    ];
    for order in [
        [
            first("left", 10),
            first("right", 5),
            again("left", 10),
            again("right", 20),
        ],
        [
            first("right", 5),
            again("right", 20),
            first("left", 10),
            again("left", 10),
        ],
    ] {
        assert_eq!(numbers(&order), expected);
    }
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

#[test]
fn idle_capture_and_authored_writers_keep_small_logs_across_reopen_and_later_writes() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let write = |archive: &crate::fixture::writer::WriterArchive, id: &str| {
        archive
            .writer
            .archive()
            .submit(setting(id, "on"), None)
            .unwrap();
        capture(&archive.archive, &archive.writer, id, id.as_bytes())
    };
    let first = write(&archive, "before-idle");
    let logs = [ArchiveSchema::Inputs, ArchiveSchema::Authored].map(|schema| {
        crate::index::file::with_suffix(&schema.path(&archive.archive.paths), "-wal")
    });
    let frames = logs.each_ref().map(|log| std::fs::read(log).unwrap());
    assert!(frames.iter().all(|bytes| !bytes.is_empty()));
    std::thread::sleep(crate::archive::IDLE_AFTER + std::time::Duration::from_millis(500));
    for (log, before) in logs.iter().zip(frames) {
        assert!(std::fs::read(log).unwrap() == before);
    }
    let archive = archive.reopen_after(|_| {});
    let second = write(&archive, "after-idle");
    let archive = archive.reopen_after(|_| {});
    for (entry, id) in [(first, "before-idle"), (second, "after-idle")] {
        assert_eq!(stored(&archive.archive, &entry), id.as_bytes());
        assert!(
            archive
                .writer
                .archive()
                .committed_for(id)
                .unwrap()
                .is_some()
        );
    }
}

fn prepared_source(archive: &Archive, input: &str, body: &[u8]) -> PreparedBatch {
    PreparedBatch::new(
        source_observation(input, body),
        vec![archive.prepare_bytes(body).unwrap()],
    )
}

#[test]
fn discovery_includes_new_files_and_excludes_new_imports_before_following() {
    let w = crate::fixture::writer::WriterArchive::new();
    let result = w
        .writer
        .archive()
        .commit_batches(vec![
            prepared_source(&w.archive, "watched", b"live"),
            super::imported(&w.archive, b"export"),
        ])
        .unwrap();
    assert!(result.outcome.iter().all(Result::is_ok));
    let pool = w.reads().unwrap();
    let positions = || {
        let reader = pool.reader().unwrap();
        assert_eq!(reader.known_inputs("test-machine").unwrap().len(), 2);
        assert_eq!(
            reader.recent_watched_paths("test-machine", 64).unwrap(),
            [b"/home/op/watched".to_vec()]
        );
        let watched = reader.known_watched_inputs("test-machine").unwrap();
        assert_eq!(watched.len(), 1);
        assert_eq!(watched[0].input_id, "watched");
        assert_eq!(
            reader
                .known_watched_input_at("test-machine", b"/home/op/watched")
                .unwrap()
                .as_ref(),
            Some(&watched[0])
        );
        assert!(
            reader
                .known_watched_input_at("test-machine", b"/home/op/export.json")
                .unwrap()
                .is_none()
        );
        assert_eq!(watched[0].stored, 4);
        watched
    };
    let before = positions();
    w.writer.followed(result.position, None).unwrap();
    assert_eq!(before, positions());
}

#[test]
fn independent_units_rollback_in_order_and_keep_synced_bodies() {
    let w = crate::fixture::writer::WriterArchive::new();
    let make = |input: &str, body: &[u8]| prepared_source(&w.archive, input, body);
    let before = w.writer.archive_position().inputs;
    let archive = w.writer.archive();
    let units = [
        vec![make("first", b"a")],
        vec![
            make("refused", b"shared"),
            make("first", b"orphan").expect_missing(),
        ],
        vec![make("last", b"shared")],
    ]
    .map(|unit| archive.steps(unit).unwrap());
    let result = archive.commit_groups(units.into()).unwrap();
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
        .prepare("SELECT input, sequence FROM inputs.observation ORDER BY id")
        .unwrap()
        .query_map([], |r| <(String, i64)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(observations, [("first".into(), 1), ("last".into(), 2)]);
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
        .with_expected_head(old.revision, old.chain, old.length)
    };
    let mut replacement = source_observation("source", b"xyz");
    replacement.change = Change::Rewritten;
    w.writer
        .store_bytes(w.archive.prepare_bytes(&b"xyz"[..]).unwrap(), replacement)
        .unwrap();
    let before = w.writer.archive_position().inputs;
    for _ in 0..2 {
        let result = w.writer.archive().commit_batches(vec![stale()]).unwrap();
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

/// Every stored fact of `file`, in a fixed order. A refused step's bytes can
/// stay in the segment and its catalog, which no input names.
fn facts(archive: &Archive) -> Vec<String> {
    let db = inputs(archive);
    let mut facts = Vec::new();
    for table in ["input", "chain", "revision", "extent", "observation"] {
        let mut rows = db
            .prepare(&format!("SELECT * FROM inputs.{table} "))
            .unwrap();
        let columns = rows.column_count();
        let mut rows = rows.query([]).unwrap();
        while let Some(row) = rows.next().unwrap() {
            let values: Vec<rusqlite::types::Value> =
                (0..columns).map(|n| row.get(n).unwrap()).collect();
            facts.push(format!("{table} {values:?}"));
        }
    }
    facts.sort();
    facts
}

/// Appends `bytes` after `to`, as a new sighting or as a later range of the
/// read that stored the newest revision.
fn append(
    w: &crate::fixture::writer::WriterArchive,
    to: RevisionPoint,
    bytes: &[u8],
    seen: bool,
) -> Result<StoredInput> {
    let batch = source_observation("file", bytes);
    let body = w.archive.prepare_bytes(bytes).unwrap().into();
    let seen = batch.observation.filter(|_| seen);
    let step = Store::new(
        batch.input,
        Op::Append {
            to,
            body,
            end_only: None,
        },
        seen,
    );
    w.writer
        .archive()
        .commit_group(vec![step])?
        .one()
        .map(|one| one.outcome)
}

/// The file `abcdef`, stored in two steps, and the revisions they made.
fn grown() -> (crate::fixture::writer::WriterArchive, [RevisionPoint; 2]) {
    let w = crate::fixture::writer::WriterArchive::new();
    capture(&w.archive, &w.writer, "file", b"abc");
    let older = w.head("file").unwrap();
    append(&w, older, b"def", true).unwrap();
    let newest = w.head("file").unwrap();
    assert_eq!((older.length, newest.length), (3, 6));
    (w, [older, newest])
}

/// What the archive holds at `point`, each blob checked by its hash.
fn held(archive: &Archive, point: RevisionPoint) -> Vec<u8> {
    let chain = archive.stored_chain("file", point.chain, point.length);
    let blobs = archive.blobs().unwrap();
    chain.unwrap().read_range(&blobs, 0, point.length).unwrap()
}

#[test]
fn an_append_against_an_older_head_changes_no_stored_fact() {
    let (w, [older, newest]) = grown();
    let before = facts(&w.archive);
    // The bytes already stored there, other bytes, and more than is stored.
    for bytes in [&b"def"[..], b"xyz", b"defghi"] {
        for seen in [true, false] {
            let refused = append(&w, older, bytes, seen);
            assert!(
                matches!(refused, Err(StoreError::SourceChanged(_))),
                "{refused:?}"
            );
            assert_eq!(facts(&w.archive), before);
        }
    }
    assert_eq!(held(&w.archive, older), b"abc");
    assert_eq!(held(&w.archive, newest), b"abcdef");
    // The same bytes placed after the newest revision are stored.
    append(&w, newest, b"ghi", true).unwrap();
    assert_eq!(held(&w.archive, w.head("file").unwrap()), b"abcdefghi");
}

/// A look made before a newer revision was stored says nothing of it: written
/// after it, it would give the location older facts or mark it gone.
#[test]
fn a_look_made_before_a_newer_revision_is_not_recorded_after_it() {
    let looks: [fn(RevisionPoint) -> Op; 3] = [
        |over| Op::Seen {
            over,
            point: over,
            compared: false,
        },
        |over| Op::Prefix { over, length: 2 },
        |over| Op::Gone { over },
    ];
    for look in looks {
        let (w, [older, newest]) = grown();
        let known = || {
            let reads = crate::ReadPool::open(&w.archive).unwrap();
            let reader = reads.reader().unwrap();
            let at = reader.known_watched_input_at("test-machine", b"/home/op/file");
            at.unwrap().unwrap()
        };
        let facts_at = |size, mtime_ns| crate::FileFacts {
            device: 1,
            inode: 2,
            size,
            mtime_ns,
            ctime_ns: mtime_ns,
        };
        let record = |op, facts| {
            let batch = source_observation("file", b"");
            let mut seen = batch.observation.unwrap();
            seen.facts = facts;
            let step = Store::new(batch.input, op, Some(seen));
            w.writer.archive().commit_group(vec![step]).unwrap().one()
        };
        let now = Some(facts_at(6, 20));
        let seen = Op::Seen {
            compared: false,
            over: newest,
            point: newest,
        };
        record(seen, now).unwrap();
        let before = facts(&w.archive);
        assert_eq!(known().facts, now);

        let refused = record(look(older), None);
        assert!(
            matches!(refused, Err(StoreError::SourceChanged(_))),
            "{refused:?}"
        );
        assert_eq!(facts(&w.archive), before);
        assert_eq!((known().facts, known().stored), (now, 6));
        // The same look at the newest revision is recorded.
        record(look(newest), Some(facts_at(6, 30))).unwrap();
        assert_ne!(facts(&w.archive), before);
    }
}

#[test]
fn a_return_to_an_earlier_revision_is_recorded_under_the_newest() {
    let (w, [older, newest]) = grown();
    let batch = source_observation("file", b"");
    let back = Op::Seen {
        compared: false,
        over: newest,
        point: older,
    };
    let step = Store::new(batch.input, back, batch.observation);
    let committed = w.writer.archive().commit_group(vec![step]).unwrap();
    let stored = committed.one().unwrap().outcome;
    assert_eq!((stored.revision, stored.length), (older.number, 3));
    assert_eq!(w.head("file"), Some(newest));
}

/// The newest revision can only name another length than its chain holds in a
/// damaged archive. Bytes placed by it would leave a gap in the chain or lie
/// over stored bytes, so none are stored, equal ones neither.
#[test]
fn bytes_that_do_not_begin_at_the_end_of_the_stored_chain_are_refused() {
    let cases: [(&str, i64, &[u8]); 4] = [
        ("a gap", 9, b"jkl"),
        ("an overlap with the same bytes", 3, b"def"),
        ("an overlap with other bytes", 3, b"xyz"),
        ("an overlap inside a stored extent", 4, b"ef"),
    ];
    for (name, length, bytes) in cases {
        let (w, [older, newest]) = grown();
        let db =
            crate::archive::open_write(&w.archive.paths.inputs_db(), crate::archive::cache::SETUP)
                .unwrap();
        let damaged = db.execute(
            "INSERT INTO revision(input, number, kind, chain, length, recorder, sequence,
                 commit_number)
             VALUES ('file', ?1, 'appended', ?2, ?3, 1, 1000, 1)",
            rusqlite::params![newest.number + 1, newest.chain, length],
        );
        assert_eq!(damaged.unwrap(), 1);
        let head = w.head("file").unwrap();
        assert_eq!(head.length, length as u64, "{name}");
        let before = facts(&w.archive);
        for seen in [true, false] {
            let refused = append(&w, head, bytes, seen);
            assert!(
                matches!(refused, Err(StoreError::Internal(_))),
                "{name}: {refused:?}"
            );
            assert_eq!(facts(&w.archive), before, "{name}");
        }
        // Without the damage, the bytes read back as captured.
        db.execute("DELETE FROM revision WHERE number > ?1", [newest.number])
            .unwrap();
        assert_eq!(held(&w.archive, older), b"abc", "{name}");
        assert_eq!(held(&w.archive, newest), b"abcdef", "{name}");
    }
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
            .commit_batches(vec![PreparedBatch::new(batch, files)])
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
        let item = PreparedBatch::of(batch, w.archive.prepare_chunked(body).unwrap());
        w.writer
            .archive()
            .commit_batches(vec![item])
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
    assert_eq!(stored(&w.archive, &changed), bytes);
    bytes[different] = b'a';
    let restored = write(&bytes, Change::Rewritten);
    assert_eq!(
        (restored.revision, restored.chain, restored.bytes_written),
        (3, first.chain, 0)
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

#[test]
fn chunked_append_after_a_whole_blob_preserves_both_revisions() {
    use std::io::Read as _;
    let w = crate::fixture::writer::WriterArchive::new();
    let mut bytes = vec![b'a'; 1 << 20];
    let old = capture(&w.archive, &w.writer, "source", &bytes);
    bytes.extend_from_within(..);
    let mut append = source_observation("source", &bytes);
    append.change = Change::Appended { from: old.length };
    let suffix = &bytes[old.length as usize..];
    let body = w
        .archive
        .prepare_append(suffix, Some(suffix.len() as u64))
        .unwrap();
    let mut staged = Vec::new();
    body.reader().read_to_end(&mut staged).unwrap();
    assert!(staged == suffix);
    let item =
        PreparedBatch::of(append, body).with_expected_head(old.revision, old.chain, old.length);
    let new = w
        .writer
        .archive()
        .commit_batches(vec![item])
        .unwrap()
        .outcome
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(new.chain, old.chain);
    assert!(stored(&w.archive, &old) == bytes[..old.length as usize]);
    assert!(stored(&w.archive, &new) == bytes);
    assert!(
        rows(&w.archive, "SELECT count(*) FROM inputs.extent")
            > rows(&w.archive, "SELECT count(*) FROM inputs.blob")
    );
}
