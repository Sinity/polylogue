use super::*;
use crate::fixture::changes::PreparedBatch;
use crate::{Archive, Batch, Change, InFlight, InputKey, Observation, Writer};

struct Stored {
    archive: Archive,
    writer: Writer,
    _lock: crate::ArchiveLock,
    _dir: tempfile::TempDir,
}

impl Stored {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (archive, lock) = crate::fixture::writer::open_counting(dir.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        Self {
            archive,
            writer,
            _lock: lock,
            _dir: dir,
        }
    }

    /// Stores `body` as the bytes of `input` from `from` on: its first
    /// revision at zero, an append after.
    fn store(&self, input: &str, from: u64, body: &[u8]) {
        let file = self.archive.prepare_bytes(body).unwrap();
        let batch = Batch {
            input: InputKey {
                id: input.into(),
                format: "test-bytes".into(),
                route: polylogue_model::Route::Live,
            },
            change: if from == 0 {
                Change::First
            } else {
                Change::Appended { from }
            },
            observation: Some(Observation {
                machine: "synthetic-machine".into(),
                host: "synthetic-host".into(),
                path: format!("/home/op/{input}"),
                path_bytes: format!("/home/op/{input}").into_bytes(),
                facts: None,
                seen_at_ms: 0,
                import: None,
                container: None,
                database: None,
            }),
            length: from + body.len() as u64,
            parse: Vec::new(),
            release: InFlight::default(),
        };
        self.writer
            .store_group(vec![PreparedBatch::new(batch, vec![file])])
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
    }

    fn verify(&self, manifest: Option<&mut dyn Write>) -> Verification {
        self.writer.flush().unwrap();
        let pool = ReadPool::open(&self.archive).unwrap();
        verify(
            &pool,
            &Arc::new(self.archive.blobs().unwrap()),
            manifest,
            &mut |_: &dyn Fn()| Ok(()),
        )
        .unwrap()
    }

    /// Runs `sql` on inputs.db, whose tables it names unqualified.
    fn edit(&self, sql: &str) {
        self.writer.flush().unwrap();
        crate::archive::open_write(&self.archive.paths.inputs_db(), 1)
            .unwrap()
            .execute_batch(sql)
            .unwrap();
    }
}

/// Two inputs: `growing` written in three steps (one chain, three
/// revisions) and `whole` written once.
fn two_inputs() -> Stored {
    let stored = Stored::new();
    stored.store("growing", 0, b"first line\n");
    stored.store("growing", 11, b"second line\n");
    stored.store("growing", 23, b"third line\n");
    stored.store("whole", 0, b"one whole file\n");
    stored
}

fn kinds(found: &Verification) -> Vec<ProblemKind> {
    found.problems.iter().map(|problem| problem.kind).collect()
}

#[test]
fn a_waiting_reader_can_see_which_archive_check_is_running() {
    use std::{sync::mpsc, time::Duration};

    let stored = two_inputs();
    stored.writer.flush().unwrap();
    let pool = ReadPool::open(&stored.archive).unwrap();
    let blobs = Arc::new(stored.archive.blobs().unwrap());
    let (ready_sender, ready) = mpsc::sync_channel(1);
    let (continue_check, waiting) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name("verify-phase-test".into())
            .spawn_scoped(scope, move || {
                let mut first = true;
                verify(&pool, &blobs, None, &mut |_| {
                    if std::mem::take(&mut first) {
                        ready_sender.send(()).unwrap();
                        waiting.recv_timeout(Duration::from_secs(10)).unwrap();
                    }
                    Ok(())
                })
                .unwrap()
            })
            .unwrap();
        ready.recv_timeout(Duration::from_secs(10)).unwrap();
        let phase = crate::activity::threads(Duration::ZERO)
            .into_iter()
            .find(|thread| thread.name == "verify-phase-test")
            .and_then(|thread| thread.doing.into_iter().last());
        continue_check.send(()).unwrap();
        assert_eq!(phase.unwrap().what, "checking archive rows");
        assert!(thread.join().unwrap().problems.is_empty());
    });
}

#[test]
fn a_consistent_archive_has_no_problems_and_counts_every_class() {
    let stored = two_inputs();
    let found = stored.verify(None);
    assert_eq!(found.problems, []);
    assert_eq!(
        found.counts,
        Counts {
            inputs: 2,
            revisions: 4,
            end_only_revisions: 0,
            extents: 4,
            observations: 4,
            blobs: 4,
            blob_bytes: 11 + 12 + 11 + 15,
        }
    );
    assert_eq!(
        found.formats,
        [FormatCount {
            format: "test-bytes".into(),
            inputs: 2,
            revisions: 4,
            revision_bytes: 11 + 23 + 34 + 15,
        }]
    );
    assert_eq!(
        found.revision_kinds,
        [
            ClassCount {
                class: "appended".into(),
                count: 2
            },
            ClassCount {
                class: "first".into(),
                count: 2
            },
        ]
    );
    assert_eq!(
        found.observation_classes,
        [
            ClassCount {
                class: "appended".into(),
                count: 2
            },
            ClassCount {
                class: "first".into(),
                count: 2
            },
        ]
    );
    assert_eq!(
        found.blobs,
        BlobCheck {
            checked: 4,
            bytes: 11 + 12 + 11 + 15,
            stored_bytes: found.blobs.stored_bytes,
            mismatched: 0,
        }
    );
    assert!(found.blobs.stored_bytes > 0);
    let schemas: Vec<_> = found
        .databases
        .iter()
        .map(|database| (database.schema.as_str(), database.result.clone()))
        .collect();
    assert!(
        schemas.contains(&("main", vec!["ok".to_string()])),
        "{schemas:?}"
    );
    assert!(
        schemas.contains(&("inputs", vec!["ok".to_string()])),
        "{schemas:?}"
    );
    assert!(
        schemas.contains(&("vectors", vec!["ok".to_string()])),
        "{schemas:?}"
    );
    assert_eq!(found.manifest, None);
}

#[test]
fn unreadable_vector_pages_under_an_intact_schema_are_reported() {
    let stored = two_inputs();
    let path = stored.archive.paths.vectors_db();
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
            .unwrap();
    }
    // Page 1 holds the schema; the pages after it hold the tables.
    let mut bytes = std::fs::read(&path).unwrap();
    let page = 4096;
    assert!(bytes.len() > 2 * page, "{} bytes", bytes.len());
    bytes[page..2 * page].fill(0xff);
    std::fs::write(&path, &bytes).unwrap();
    let found = stored.verify(None);
    assert!(kinds(&found).contains(&ProblemKind::Database), "{found:?}");
    let vectors = found
        .databases
        .iter()
        .find(|database| database.schema == "vectors")
        .unwrap();
    assert_ne!(vectors.result, ["ok"]);
}

#[test]
fn the_manifest_names_each_revision_with_the_hash_of_its_bytes() {
    let stored = two_inputs();
    let mut manifest = Vec::new();
    let found = stored.verify(Some(&mut manifest));
    assert_eq!(found.problems, []);
    // Expected lines from the bytes themselves, not from the store.
    let growing = b"first line\nsecond line\nthird line\n";
    let line = |input: &str, number: u32, bytes: &[u8]| {
        format!(
            "{input}\t{number}\t{}\t{}\n",
            bytes.len(),
            blake3::hash(bytes).to_hex()
        )
    };
    let expected = [
        line("growing", 1, &growing[..11]),
        line("growing", 2, &growing[..23]),
        line("growing", 3, &growing[..]),
        line("whole", 1, b"one whole file\n"),
    ]
    .concat();
    assert_eq!(String::from_utf8(manifest).unwrap(), expected);
    assert_eq!(
        found.manifest,
        Some(ManifestSummary {
            revisions: 4,
            bytes_read: 34 + 15,
        })
    );
}

#[test]
fn the_blob_scan_covers_the_catalog_counted_at_the_start() {
    let stored = two_inputs();
    stored.writer.flush().unwrap();
    let pool = ReadPool::open(&stored.archive).unwrap();
    let blobs = Arc::new(stored.archive.blobs().unwrap());
    let mut calls = 0;
    let checked = verify(&pool, &blobs, None, &mut |_| {
        calls += 1;
        if calls == 2 {
            stored.store("arrived-during-check", 0, b"later");
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(checked.counts.blobs, 4);
    assert_eq!(checked.blobs.checked, 4);
    assert!(checked.problems.is_empty());
    assert_eq!(stored.verify(None).blobs.checked, 5);
}

#[test]
fn a_corrupted_stored_byte_is_named_and_left_as_it_is() {
    let stored = two_inputs();
    stored.writer.flush().unwrap();
    let blob = blake3::hash(b"second line\n");
    let storage: Vec<u8> = crate::archive::open_read(&stored.archive.paths.inputs_db())
        .unwrap()
        .query_row(
            "SELECT location FROM blob WHERE hash = ?1",
            [blob.as_bytes().as_slice()],
            |row| row.get(0),
        )
        .unwrap();
    let extent = hashed_blobs::Extent::decode(&storage).unwrap();
    let segment = stored.archive.blobs().unwrap().root().join(&extent.segment);
    let mut bytes = std::fs::read(&segment).unwrap();
    let at = usize::try_from(extent.offset + extent.len / 2).unwrap();
    bytes[at] ^= 0xff;
    std::fs::write(&segment, &bytes).unwrap();

    let mut manifest = Vec::new();
    let found = stored.verify(Some(&mut manifest));
    let named: Vec<_> = found
        .problems
        .iter()
        .filter(|problem| problem.kind == ProblemKind::BlobBytes)
        .map(|problem| problem.subject.clone())
        .collect();
    assert_eq!(named, [blob.to_hex().to_string()]);
    assert_eq!(found.blobs.mismatched, 1);
    // The revisions that read the damaged blob are named; the others, the
    // one before it in the same chain included, keep their lines.
    let unreadable: Vec<_> = found
        .problems
        .iter()
        .filter(|problem| problem.kind == ProblemKind::RevisionUnreadable)
        .map(|problem| problem.subject.as_str())
        .collect();
    assert_eq!(unreadable, ["growing#2", "growing#3"]);
    let manifest = String::from_utf8(manifest).unwrap();
    let inputs: Vec<_> = manifest
        .lines()
        .map(|line| line.split('\t').take(2).collect::<Vec<_>>().join("#"))
        .collect();
    assert_eq!(inputs, ["growing#1", "whole#1"]);
    assert_eq!(
        std::fs::read(&segment).unwrap(),
        bytes,
        "verify rewrote a segment"
    );
}

#[test]
fn verifying_changes_no_row() {
    let stored = two_inputs();
    stored.writer.flush().unwrap();
    let snapshot = || {
        let conn = crate::archive::open_read(&stored.archive.paths.inputs_db()).unwrap();
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        tables
            .into_iter()
            .map(|table| {
                let mut select = conn.prepare(&format!("SELECT * FROM \"{table}\"")).unwrap();
                let columns = select.column_count();
                let rows: Vec<Vec<String>> = select
                    .query_map([], |row| {
                        (0..columns)
                            .map(|column| row.get_ref(column).map(|value| format!("{value:?}")))
                            .collect::<rusqlite::Result<Vec<_>>>()
                    })
                    .unwrap()
                    .collect::<rusqlite::Result<_>>()
                    .unwrap();
                (table, rows)
            })
            .collect::<Vec<_>>()
    };
    // The snapshot includes meta, and with it the commit number.
    let before = snapshot();
    let found = stored.verify(Some(&mut Vec::new()));
    assert_eq!(found.problems, []);
    assert_eq!(snapshot(), before);
}

#[test]
fn a_missing_middle_extent_is_a_gap() {
    let stored = two_inputs();
    stored.edit("DELETE FROM extent WHERE input = 'growing' AND chain_offset = 11");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::ExtentGap]);
    assert_eq!(found.problems[0].subject, "growing/1@23");
    assert_eq!(found.problems[0].detail, "gap after 11");
}

#[test]
fn a_revision_longer_than_its_extents_is_reported() {
    let stored = two_inputs();
    stored.edit("DELETE FROM extent WHERE input = 'growing' AND chain_offset = 23");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::RevisionUncovered]);
    assert_eq!(found.problems[0].subject, "growing#3");
    assert_eq!(
        found.problems[0].detail,
        "length 34, extents of chain 1 cover 23"
    );
}

#[test]
fn a_negative_revision_length_is_reported() {
    let stored = two_inputs();
    stored.edit("UPDATE revision SET length = -1 WHERE input = 'whole'");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::RevisionUncovered]);
    assert_eq!(found.problems[0].subject, "whole#1");
    assert_eq!(
        found.problems[0].detail,
        "length -1, extents of chain 1 cover 15"
    );
}

#[test]
fn an_extent_citing_an_absent_blob_is_reported() {
    let stored = two_inputs();
    let missing = "00".repeat(32);
    stored.edit(&format!(
        "PRAGMA foreign_keys = OFF;
         UPDATE extent SET blob = x'{missing}' WHERE input = 'whole'"
    ));
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::ExtentWithoutBlob]);
    assert_eq!(found.problems[0].subject, "whole/1@0");
    assert_eq!(found.problems[0].detail, format!("blob {missing}"));
}

#[test]
fn an_extent_reaching_past_its_blob_is_reported() {
    let stored = two_inputs();
    stored.edit("UPDATE extent SET blob_offset = 5 WHERE input = 'whole'");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::ExtentOutsideBlob]);
    assert_eq!(found.problems[0].subject, "whole/1@0");
    assert_eq!(found.problems[0].detail, "bytes 5..20 of a blob of 15");
}

/// The catalog's sizes are checked against the blob's stored descriptor,
/// and a descriptor that cannot be decoded is named, not skipped.
#[test]
fn a_catalog_row_disagreeing_with_its_descriptor_is_reported() {
    let stored = two_inputs();
    let whole = "(SELECT blob FROM extent WHERE input = 'whole')";
    stored.edit(&format!(
        "UPDATE blob SET length = length + 1 WHERE hash = {whole}"
    ));
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::BlobCatalog], "{found:?}");
    assert!(
        found.problems[0]
            .detail
            .starts_with("catalog size 16 stored "),
        "{found:?}"
    );
    assert_eq!(found.blobs.mismatched, 1);

    let stored = two_inputs();
    stored.edit(&format!(
        "UPDATE blob SET location = x'00' WHERE hash = {whole}"
    ));
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::BlobCatalog], "{found:?}");
    assert!(
        found.problems[0].detail.starts_with("descriptor: "),
        "{found:?}"
    );
    assert_eq!(found.blobs.mismatched, 1);
}

#[test]
fn verification_stops_when_its_pace_refuses() {
    let stored = two_inputs();
    stored.writer.flush().unwrap();
    let pool = ReadPool::open(&stored.archive).unwrap();
    let mut calls = 0;
    let result = verify(
        &pool,
        &Arc::new(stored.archive.blobs().unwrap()),
        None,
        &mut |_: &dyn Fn()| {
            calls += 1;
            if calls > 3 {
                Err(StoreError::ReadCancelled)
            } else {
                Ok(())
            }
        },
    );
    assert!(
        matches!(result, Err(StoreError::ReadCancelled)),
        "{result:?}"
    );
}

#[test]
fn an_archive_file_whose_schema_differs_from_its_format_is_reported() {
    let stored = two_inputs();
    stored.edit("CREATE INDEX synthetic_extra ON input(origin)");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::Schema], "{found:?}");
    assert_eq!(found.problems[0].subject, "inputs.db");
    assert!(
        found.problems[0].detail.contains("synthetic_extra"),
        "{}",
        found.problems[0].detail
    );
}

#[test]
fn verifies_full_text_after_a_merge_and_reports_damage() {
    let stored = Stored::new();
    let pool = ReadPool::open(&stored.archive).unwrap();
    let path = {
        let reader = pool.reader().unwrap();
        crate::search::files::paths(reader.conn().unwrap())
            .unwrap()
            .unwrap()
            .remove(0)
    };
    let mut writer = rusqlite::Connection::open(path).unwrap();
    // Each commit adds a segment to the same full-text file the reader checks.
    for segment in 0..5 {
        let tx = writer.transaction().unwrap();
        for id in segment * 20 + 1..=segment * 20 + 20 {
            let body = (0..60)
                .map(|word| format!("w{}", (id * 7 + word * 13) % 997))
                .collect::<Vec<_>>()
                .join(" ");
            tx.execute(
                "INSERT INTO output_fts(rowid, body) VALUES (?1, ?2)",
                params![id, body],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }
    let check = || verify_index(&pool, &mut |_| Ok(())).unwrap();
    assert_eq!(kinds(&check()), []);
    writer
        .execute_batch("INSERT INTO output_fts(output_fts) VALUES ('optimize')")
        .unwrap();
    assert_eq!(kinds(&check()), []);
    assert_eq!(
        writer
            .execute(
                "DELETE FROM output_fts_data
                 WHERE id = (SELECT min(id) FROM output_fts_data WHERE id > 1000)",
                [],
            )
            .unwrap(),
        1,
    );
    let found = check();
    assert_eq!(kinds(&found), [ProblemKind::Database], "{found:?}");
}

#[test]
fn verifies_the_prose_index_and_reports_damage() {
    let mut fixture = crate::fixture::writer::WriterArchive::new();
    fixture.write(
        "s",
        crate::fixture::writer::prose("s", 1, 1_000, "synthetic walrus prose"),
    );
    let pool = fixture.reads().unwrap();
    assert_eq!(kinds(&verify_index(&pool, &mut |_| Ok(())).unwrap()), []);
    let directory = {
        let reader = pool.reader().unwrap();
        crate::search::files::paths(reader.conn().unwrap())
            .unwrap()
            .unwrap()[0]
            .with_file_name(crate::search::prose::DIRECTORY)
    };
    let terms = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|e| e == "term"))
        .unwrap();
    let mut bytes = std::fs::read(&terms).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&terms, bytes).unwrap();
    let found = verify_index(&pool, &mut |_| Ok(())).unwrap();
    assert_eq!(kinds(&found), [ProblemKind::Database], "{found:?}");
}

#[test]
fn the_observation_cannot_replace_the_revision_in_the_same_entry() {
    let stored = two_inputs();
    stored.edit("DELETE FROM revision WHERE input='growing' AND number=2");
    let found = stored.verify(None);
    assert_eq!(kinds(&found), [ProblemKind::Incomplete]);
    assert!(found.problems[0].detail.contains("observation"));
    assert!(!found.recovery.unwrap().complete);
}

#[test]
fn an_external_original_needs_its_whole_revision_even_when_split() {
    use crate::pack::{Exporter, External, PackWriter, Record};
    use polylogue_model::BlobHash;

    let stored = Stored::new();
    let paths = stored.archive.paths();
    let pack = paths.home().join("outside.pack");
    let mut writer = PackWriter::create(&pack, &paths.scratch_dir()).unwrap();
    writer
        .record(&Record::External(External {
            required: false,
            input: "outside".into(),
            origin: "test-bytes".into(),
            hash: Some(BlobHash::of(b"first and second")),
            length: 16,
            reason: "ordinary backup".into(),
        }))
        .unwrap();
    writer
        .finish(
            Exporter {
                archive: "elsewhere".into(),
                build: "fixture".into(),
                at: 1,
            },
            vec![],
            vec![],
        )
        .unwrap();
    stored
        .archive
        .import_pack(stored.writer.archive(), &pack, &|| Ok(()))
        .unwrap();
    let check = || restored(paths.home(), None).unwrap();
    let missing = check();
    assert!(!missing.recovery.unwrap().complete);
    assert_eq!(missing.problems[0].subject, "outside");
    stored.store("outside", 0, b"first ");
    assert!(!check().recovery.unwrap().complete);
    stored.store("outside", 6, b"and second");
    let closed = check();
    assert_eq!(closed.problems, []);
    assert!(closed.recovery.unwrap().complete);
    stored.edit("UPDATE pack SET complete=0");
    assert_eq!(kinds(&check()), [ProblemKind::Incomplete]);
    stored.edit("UPDATE pack SET complete=1; DELETE FROM pack_record WHERE kind='external'");
    let lost = check();
    assert_eq!(kinds(&lost), [ProblemKind::Incomplete]);
    assert_eq!(lost.problems[0].subject, "external");
    assert!(!lost.recovery.unwrap().complete);
}

#[test]
fn a_newer_cut_must_still_hold_the_earlier_values() {
    use crate::query_objects::tests::{outcome, run, sample_object};
    let stored = two_inputs();
    let object = sample_object("sessions");
    let started = run(
        &object,
        "pending",
        4,
        polylogue_model::ReadPosition {
            index_instance: "fixture".into(),
            index: 1,
            inputs: 1,
            authored: 1,
            queries: 1,
        },
    );
    let writer = stored.writer.archive();
    writer
        .begin_query_run(vec![object], started.clone(), None)
        .unwrap();
    stored.writer.flush().unwrap();
    let paths = stored.archive.paths();
    let before = tempfile::tempdir().unwrap();
    let old = crate::paths::HomePaths::of(before.path());
    std::fs::create_dir(old.archive_dir()).unwrap();
    for file in crate::schema::ARCHIVE_FILES {
        let conn = rusqlite::Connection::open(file.schema.path(paths)).unwrap();
        conn.execute("VACUUM INTO ?1", [file.schema.path(&old).to_str().unwrap()])
            .unwrap();
    }
    let check = || restored(paths.home(), Some(before.path())).unwrap();
    stored.store("later", 0, b"new evidence");
    writer
        .finish_query_run(outcome(&started, 3))
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    let later = check();
    assert_eq!(later.problems, []);
    assert!(later.recovery.unwrap().complete);
    assert_eq!(later.counts.inputs, 3);
    stored.edit("UPDATE input SET origin='another' WHERE id='whole'");
    let changed = check();
    assert!(!changed.recovery.as_ref().unwrap().complete);
    assert_eq!(kinds(&changed), [ProblemKind::Lost]);
    assert_eq!(changed.problems[0].subject, "inputs.input");
}

#[test]
fn an_unreadable_catalogue_or_identity_is_an_incomplete_restore() {
    for identity in [true, false] {
        let home = tempfile::tempdir().unwrap();
        let paths = crate::paths::HomePaths::of(home.path());
        drop(Archive::open_or_create(home.path()).unwrap());
        let target = if identity {
            paths.archive_json()
        } else {
            paths.inputs_db()
        };
        std::fs::write(target, b"unreadable").unwrap();
        let report = restored(home.path(), None).unwrap();
        assert!(!report.recovery.as_ref().unwrap().complete);
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.subject == if identity { "archive.json" } else { "inputs" }),
            "{report:?}"
        );
    }
}

/// An import records the members of a container that it read: a symbolic link
/// in a tar is counted by the file and has no row.
#[test]
fn a_container_can_have_more_members_than_were_read() {
    let stored = two_inputs();
    let inputs = stored.archive.paths().inputs_db();
    let change = |sql: &str| {
        let db = crate::archive::open_write(&inputs, 1).unwrap();
        db.execute_batch(sql).unwrap();
    };
    change(
        "INSERT INTO container(hash, format, length, member_count, commit_number)
             VALUES (zeroblob(32), 'tar', 9, 5, 1);
         INSERT INTO container_member(container, position, kind, path_bytes, commit_number)
             VALUES (zeroblob(32), 1, 'file', x'61', 1), (zeroblob(32), 4, 'file', x'62', 1);",
    );
    assert_eq!(stored.verify(None).problems, []);
    for damage in [
        "UPDATE container_member SET position = 5 WHERE position = 4",
        "DELETE FROM container_member",
    ] {
        change(damage);
        let problems = stored.verify(None).problems;
        assert_eq!(problems.len(), 1, "{damage}: {problems:?}");
        assert_eq!(problems[0].subject, "00".repeat(32));
    }
}
