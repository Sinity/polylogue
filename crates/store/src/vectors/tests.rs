use super::*;
use crate::fixture::writer::WriterArchive;
use std::sync::Arc;

#[test]
fn an_unread_vector_snapshot_keeps_its_cut_across_owner_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let clock = polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH);
    let key = "synthetic/model/2/query/unit";
    let beginning = [key.to_owned()];
    let writer = Vectors::writer(&archive, 256).unwrap();
    writer
        .put_query_vector(key, "original", &[1.0, -2.0], &clock)
        .unwrap();
    let old = Vectors::snapshot(&archive, 256).unwrap();
    let aborted: Result<()> = writer.write(|tx| {
        tx.execute("DELETE FROM vectors.query_vector", [])?;
        Err(StoreError::invalid("abort the vector transaction"))
    });
    assert!(aborted.is_err());
    drop(writer);
    drop(lock);

    let (successor, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Vectors::writer(&successor, 256).unwrap();
    writer
        .put_query_vector(key, "successor", &[3.0, 4.0], &clock)
        .unwrap();

    assert_eq!(old.query_vector(&beginning, "successor").unwrap(), None);
    assert_eq!(
        old.query_vector(&beginning, "original").unwrap(),
        Some(vec![1.0, -2.0])
    );
    let current = Vectors::snapshot(&successor, 256).unwrap();
    assert_eq!(
        current.query_vector(&beginning, "original").unwrap(),
        Some(vec![1.0, -2.0])
    );
    assert_eq!(
        current.query_vector(&beginning, "successor").unwrap(),
        Some(vec![3.0, 4.0])
    );
}

#[test]
fn vector_writes_hold_the_native_owner_only_through_the_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let stale = Vectors::writer(&archive, 1024).unwrap();
    let clock = polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH);
    let key = "synthetic/model/1/query/unit";
    archive.stop().cancel();
    stale
        .write(|tx| {
            tx.execute(
                "INSERT INTO vectors.query_vector(embedding_key, text_hash, vector, embedded_at)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    key,
                    query_text_hash("in flight"),
                    1.0f32.to_le_bytes(),
                    clock.now_ms()
                ],
            )?;
            drop(lock);
            assert!(matches!(
                Archive::open_or_create(dir.path()),
                Err(StoreError::Locked { .. })
            ));
            Ok(())
        })
        .unwrap();

    let (renewed, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let current = Vectors::writer(&renewed, 1024).unwrap();
    assert!(matches!(
        stale.put_query_vector(key, "retired", &[2.0], &clock),
        Err(StoreError::Stopped)
    ));
    current
        .put_query_vector(key, "renewed", &[3.0], &clock)
        .unwrap();
    let begins = [key.to_owned()];
    assert_eq!(
        current.query_vector(&begins, "in flight").unwrap(),
        Some(vec![1.0])
    );
    assert_eq!(
        current.query_vector(&begins, "renewed").unwrap(),
        Some(vec![3.0])
    );
    assert_eq!(current.query_vector(&begins, "retired").unwrap(), None);
}

#[test]
fn logical_members_use_known_roots_before_and_after_lineage_derivation() {
    use crate::fixture::writer::{WriterArchive, prose, sid};
    use polylogue_model::LinkKind;
    let mut w = WriterArchive::new();
    let names = [
        "root",
        "continued",
        "spawned",
        "forked",
        "resumed",
        "reference",
        "other",
        "conflict",
        "missing",
        "cycle-a",
        "cycle-b",
    ];
    for (n, name) in names.iter().enumerate() {
        w.write(name, prose(name, 0, 1_000 + n as i64, "a synthetic prompt"));
    }
    for (parent, child, kind) in [
        ("root", "continued", LinkKind::Continuation),
        ("continued", "spawned", LinkKind::Spawn),
        ("spawned", "forked", LinkKind::Fork),
        ("forked", "resumed", LinkKind::Resume),
        ("root", "reference", LinkKind::Reference),
        ("root", "conflict", LinkKind::Continuation),
        ("other", "conflict", LinkKind::Fork),
        ("absent", "missing", LinkKind::Continuation),
        ("cycle-a", "cycle-b", LinkKind::Continuation),
        ("cycle-b", "cycle-a", LinkKind::Continuation),
    ] {
        w.links.push(polylogue_model::Link {
            kind,
            copies_prefix: false,
            reason: (kind == LinkKind::Reference)
                .then_some(polylogue_model::ReferenceReason::Briefing),
            parent: sid(parent),
            child: sid(child),
            branch_point: None,
            call_id: None,
            evidence: "recorded source relation".into(),
        });
    }
    // The links arrive with a later step of one input, before the lineage
    // they make is derived.
    w.write_underived("root", prose("root", 1, 2_000, "a second synthetic prompt"));
    for derived in [false, true] {
        if derived {
            w.writer.summarize().unwrap();
        }
        let pool = crate::ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        let members = |names: &[&str]| {
            reader
                .logical_session_members(
                    &names
                        .iter()
                        .map(|name| format!("claude-code:{name}"))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
        };
        assert_eq!(
            members(&["root", "root"]),
            [
                "claude-code:continued",
                "claude-code:forked",
                "claude-code:resumed",
                "claude-code:root",
                "claude-code:spawned"
            ],
            "derived={derived}"
        );
        for name in ["conflict", "missing", "cycle-a", "cycle-b", "reference"] {
            assert_eq!(
                members(&[name]),
                [format!("claude-code:{name}")],
                "derived={derived}"
            );
        }
        assert!(members(&[]).is_empty());
        assert!(members(&["unknown"]).is_empty());
    }
}

fn missing(vectors: &Vectors, key: &str, hash: &[u8], chunks: usize) -> HashSet<u32> {
    let stored = vectors.stored_chunks(key, &[hash]).unwrap();
    let held = stored.get(hash);
    (0..u32::try_from(chunks).unwrap())
        .filter(|chunk| !held.is_some_and(|held| held.contains(chunk)))
        .collect()
}

/// Index text rows for `hashes`.
fn texts(archive: &Archive, hashes: &[&[u8]]) {
    let index =
        crate::archive::open_write(&archive.index_db(), crate::archive::cache::SETUP).unwrap();
    for hash in hashes {
        crate::text_rows::tests::insert_alone(&index, None, hash, "\0");
    }
}

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

#[test]
fn stores_scans_and_survives_reopening() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1], &[2], &[3]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut v = reader.vectors_writer().unwrap();
    let key = "local/test/3/document/unit";
    v.put(
        key,
        &[
            Vector {
                text_hash: vec![1],
                chunk: 0,
                values: unit(&[1.0, 0.0, 0.0]),
            },
            Vector {
                text_hash: vec![2],
                chunk: 0,
                values: unit(&[0.0, 1.0, 0.0]),
            },
            // A second chunk of text 2, nearer the query: the text's
            // best chunk counts.
            Vector {
                text_hash: vec![2],
                chunk: 1,
                values: unit(&[0.9, 0.1, 0.0]),
            },
        ],
        &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
    )
    .unwrap();
    v.fail(
        key,
        &[3],
        "too long",
        &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
    )
    .unwrap();
    drop(v);
    drop(reader);
    drop(pool);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let v = reader.vectors().unwrap();
    let loaded = std::sync::Arc::new(v.load(key).unwrap());
    assert_eq!(loaded.vectors(), 3);
    assert_eq!(loaded.revision, v.revision(key).unwrap());
    let near = loaded.similarity(&unit(&[1.0, 0.05, 0.0])).unwrap();
    let (one, two) = (
        near.of(&v, &[1]).unwrap().unwrap(),
        near.of(&v, &[2]).unwrap().unwrap(),
    );
    assert!(one > two, "{one} {two}");
    // Text 2's nearer second chunk counts, not its first.
    // cos = (0.9*1 + 0.1*0.05) / (|[0.9,0.1,0]| * |[1,0.05,0]|) = 0.99816
    assert!((two - 0.9982).abs() < 0.01, "{two}");
    assert!(near.of(&v, &[3]).unwrap().is_none());
    // A query of another dimension is refused, not scored.
    match loaded.similarity(&[1.0, 0.0]).err() {
        Some(StoreError::Internal(message)) => assert_eq!(
            message,
            format!("the query vector has 2 values; vectors under {key} have 3")
        ),
        other => panic!("wanted a refusal, got {other:?}"),
    }
    assert!(missing(&v, key, &[1], 1).is_empty());
    assert!(missing(&v, key, &[2], 2).is_empty());
    assert_eq!(v.rejected(key, &[&[3]]).unwrap(), HashSet::from([vec![3]]));
    assert_eq!(
        v.status().unwrap().keys,
        [KeyStatus {
            key: key.into(),
            dims: Some(3),
            texts: 2,
            vectors: 3,
            failures: 1,
        }]
    );
    // Another key's vectors never answer this one.
    let other = std::sync::Arc::new(v.load("other").unwrap());
    assert_eq!(other.vectors(), 0);
    assert!(
        other
            .similarity(&[1.0, 0.0, 0.0])
            .unwrap()
            .of(&v, &[1])
            .unwrap()
            .is_none()
    );
}

#[test]
fn readers_share_one_budget_with_their_single_optional_vector_connection() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    let budget = (8 << 20) + 123;
    let pool = crate::ReadPool::with_budget(&archive, 3, budget).unwrap();
    let readers: Vec<_> = (0..3).map(|_| pool.reader().unwrap()).collect();
    let mut total = 0;
    for reader in &readers {
        for schema in ["main", "inputs", "authored", "queries"] {
            let row = reader
                .query(&format!("PRAGMA {schema}.cache_size"), &[])
                .unwrap();
            total += row[0]["cache_size"].as_i64().unwrap().unsigned_abs() * 1024;
        }
        let vectors = reader.vectors().unwrap();
        let cache: i64 = vectors
            .conn
            .pragma_query_value(Some("vectors"), "cache_size", |r| r.get(0))
            .unwrap();
        let mmap: i64 = vectors
            .conn
            .pragma_query_value(Some("vectors"), "mmap_size", |r| r.get(0))
            .unwrap();
        assert!(cache < 0);
        assert_eq!(mmap, 0);
        total += cache.unsigned_abs() * 1024;
        assert!(reader.vectors().is_err());
        assert!(reader.vectors_writer().is_err());
    }
    // Each reader slot holds six equal shares: the index, the three
    // attached archive files, the full-text files together, and vectors.
    // All but the full-text share are counted here.
    let share = budget / (3 * 6 * 1024) * 1024;
    assert!(total <= budget);
    assert_eq!(total, 3 * 5 * share);
}

#[test]
fn vector_write_upgrade_keeps_its_cache_and_its_read_results() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1]]);
    let pool = crate::ReadPool::with_budget(&archive, 1, 3 << 20).unwrap();
    let reader = pool.reader().unwrap();
    assert!(reader.vectors().unwrap().status().unwrap().keys.is_empty());
    let mut vectors = reader.vectors_writer().unwrap();
    let cache: i64 = vectors
        .conn
        .pragma_query_value(Some("vectors"), "cache_size", |r| r.get(0))
        .unwrap();
    let mmap: i64 = vectors
        .conn
        .pragma_query_value(Some("vectors"), "mmap_size", |r| r.get(0))
        .unwrap();
    // One reader slot of 3 MiB in six shares.
    assert_eq!(cache, -512);
    assert_eq!(mmap, 0);
    vectors
        .put(
            "synthetic",
            &[Vector {
                text_hash: vec![1],
                chunk: 0,
                values: vec![1.0],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    drop(vectors);
    assert_eq!(
        reader.vectors().unwrap().status().unwrap().keys[0].vectors,
        1
    );
}

#[test]
fn the_smallest_vector_writer_budget_gives_the_writer_one_cache_share() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1; 32], &[2; 32]]);
    let pool = crate::ReadPool::with_budget(&archive, 1, 6 * 1024).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let main: i64 = vectors
        .conn
        .pragma_query_value(Some("vectors"), "cache_size", |r| r.get(0))
        .unwrap();
    assert_eq!(main, -1);
    vectors
        .put(
            "synthetic",
            &[Vector {
                text_hash: vec![1; 32],
                chunk: 0,
                values: vec![1.0],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    vectors
        .fail(
            "synthetic",
            &[2; 32],
            "synthetic failure",
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert!(missing(&vectors, "synthetic", &[1; 32], 1).is_empty());
    assert!(
        vectors
            .rejected("synthetic", &[&[2; 32]])
            .unwrap()
            .contains(&vec![2; 32])
    );
}

#[test]
fn pl_similarity_answers_only_inside_its_query() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1], &[2]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &[Vector {
                text_hash: vec![1],
                chunk: 0,
                values: unit(&[1.0, 0.0]),
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    let similarity = std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap());
    let sql = "SELECT hex(hash) AS h, pl_similarity(hash) AS s FROM text ORDER BY hash";
    let rows = reader
        .with_similarity(Some(similarity), || reader.query(sql, &[]))
        .unwrap();
    assert!(
        (rows[0]["s"].as_f64().unwrap() - 1.0).abs() < 0.01,
        "{rows:?}"
    );
    assert!(rows[1]["s"].is_null());
    let outside = reader.query(sql, &[]).unwrap();
    assert!(outside[0]["s"].is_null());
}

#[test]
fn purchased_vectors_are_kept_when_their_text_has_no_current_index_row() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let key = "paid/synthetic/1/document/unit";
    vectors
        .put(
            key,
            &[Vector {
                text_hash: vec![9; 32],
                chunk: 0,
                values: vec![1.0],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert!(missing(&vectors, key, &[9; 32], 1).is_empty());
    assert_eq!(vectors.load(key).unwrap().vectors(), 1);
}

#[test]
fn loaded_vectors_keep_their_database_snapshot_revision_after_a_concurrent_write() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1], &[2]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let writer_reader = pool.reader().unwrap();
    let key = "synthetic/model/2/document/unit";
    let mut writer = writer_reader.vectors_writer().unwrap();
    writer
        .put(
            key,
            &[Vector {
                text_hash: vec![1],
                chunk: 0,
                values: vec![1., 0.],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let old_reader = pool.reader().unwrap();
    let old = old_reader.vectors().unwrap();
    let revision = old.revision(key).unwrap();
    // A concurrent write: another text's vector.
    writer
        .put(
            key,
            &[Vector {
                text_hash: vec![2],
                chunk: 0,
                values: vec![0., 1.],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let old_load = Arc::new(old.load(key).unwrap());
    assert_eq!(old_load.revision, revision);
    assert_eq!(old_load.vectors(), 1);
    assert_eq!(
        old_load
            .similarity(&[1., 0.])
            .unwrap()
            .of(&old, &[2])
            .unwrap(),
        None
    );
    let new_reader = pool.reader().unwrap();
    let new_load = Arc::new(new_reader.vectors().unwrap().load(key).unwrap());
    assert!(new_load.revision > revision);
    assert_eq!(new_load.vectors(), 2);
    assert_eq!(
        new_load
            .similarity(&[1., 0.])
            .unwrap()
            .of(&new_reader.vectors().unwrap(), &[2])
            .unwrap(),
        Some(0.)
    );
}

#[test]
fn missing_chunks_keep_holes_and_dimension_keys_separate() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let key = "local/synthetic/2/document/unit";
    let other = "local/synthetic/3/document/unit";
    vectors
        .put(
            key,
            &[
                Vector {
                    text_hash: vec![1; 32],
                    chunk: 0,
                    values: vec![1.0, 0.0],
                },
                Vector {
                    text_hash: vec![1; 32],
                    chunk: 2,
                    values: vec![0.0, 1.0],
                },
            ],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    vectors
        .put(
            other,
            &[Vector {
                text_hash: vec![1; 32],
                chunk: 1,
                values: vec![1.0, 0.0, 0.0],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert_eq!(missing(&vectors, key, &[1; 32], 3), HashSet::from([1]));
    assert_eq!(missing(&vectors, other, &[1; 32], 3), HashSet::from([0, 2]));
    assert_eq!(
        missing(&vectors, key, &[2; 32], 3),
        HashSet::from([0, 1, 2])
    );
    vectors
        .fail(
            key,
            &[2; 32],
            "permanent provider refusal",
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert!(vectors.rejected(key, &[&[1; 32]]).unwrap().is_empty());
    assert!(
        vectors
            .rejected(key, &[&[2; 32]])
            .unwrap()
            .contains(&vec![2; 32])
    );
    assert!(
        !vectors
            .rejected(other, &[&[2; 32]])
            .unwrap()
            .contains(&vec![2; 32])
    );
    assert_eq!(
        missing(&vectors, key, &[2; 32], 3),
        HashSet::from([0, 1, 2])
    );
}

#[test]
fn embeddings_writer_uses_full_sync() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let writer = reader.vectors_writer().unwrap();
    // 2 is FULL: a committed batch of paid vectors is on disk before put returns.
    let synchronous: i64 = writer
        .conn
        .pragma_query_value(None, "synchronous", |row| row.get(0))
        .unwrap();
    assert_eq!(synchronous, 2);
}

#[test]
fn put_refuses_different_vector() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let key = "paid/synthetic/2/document/unit";
    let vector = |text: u8, values: Vec<f32>| Vector {
        text_hash: vec![text; 32],
        chunk: 0,
        values,
    };
    let stored = || -> Vec<(Vec<u8>, Vec<u8>)> {
        let conn = rusqlite::Connection::open(archive.paths.vectors_db()).unwrap();
        conn.prepare("SELECT text_hash, vector FROM vector ORDER BY text_hash")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    vectors
        .put(
            key,
            &[vector(1, vec![1.0, 0.0])],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let first = stored();
    // The same vector again is already stored.
    vectors
        .put(
            key,
            &[vector(1, vec![1.0, 0.0])],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    assert_eq!(stored(), first);
    // A different one for the same text, key and chunk is refused, and
    // nothing else the call carried is stored.
    let error = vectors
        .put(
            key,
            &[vector(2, vec![0.0, 1.0]), vector(1, vec![0.0, 1.0])],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap_err();
    assert!(matches!(error, crate::StoreError::Internal(_)), "{error}");
    assert_eq!(stored(), first);
}

/// Options for compiling a ranked query over a fixture archive.
fn ranked_options() -> crate::query::Options {
    crate::query::Options {
        random_seed: Some(7),
        embeddings: true,
        ..crate::fixture::options::query_options(
            "2026-10-29T12:00:00Z",
            "Europe/Warsaw",
            4,
            &["claude-code"],
        )
    }
}

/// Writes `sessions` sessions `many-<n>` through the real writer, a minute
/// apart, each in `/home/op/work/d<n % 97>/w<n % 13>` with three messages:
/// a model message, a prompt, and a model answer whose one text is
/// "Answer <n>: the synthetic work is finished.".
fn many_sessions(sessions: usize) -> WriterArchive {
    use crate::fixture::writer::{message, sid};
    use polylogue_model::{Block, Role, Session, SessionKind};
    let last = 1_800_000_000_000_i64;
    let mut w = WriterArchive::new();
    w.write_many(
        (0..sessions)
            .map(|n| {
                let native = format!("many-{n}");
                let mut session = Session::new(sid(&native), SessionKind::Main);
                session.cwd = vec![format!("/home/op/work/d{}/w{}", n % 97, n % 13)];
                let started = last - 60_000 * (sessions - 1 - n) as i64 - 30_000;
                let messages = (0..3)
                    .map(|m| {
                        let model = m != 1;
                        let blocks = if m == 2 {
                            vec![Block::Text {
                                text: format!("Answer {n}: the synthetic work is finished."),
                            }]
                        } else {
                            Vec::new()
                        };
                        let role = if model { Role::Assistant } else { Role::User };
                        message(&m.to_string(), &native, role, started + m, blocks)
                    })
                    .collect();
                (session, messages)
            })
            .collect(),
    );
    w
}

/// An archive of `sessions` sessions whose answers each have one text,
/// every text with a vector from `vector(session number)`.
fn ranked_archive(sessions: usize, vector: impl Fn(usize) -> Vec<f32>) -> WriterArchive {
    ordered_archive(sessions, false, vector)
}

fn ordered_archive(
    sessions: usize,
    reverse: bool,
    vector: impl Fn(usize) -> Vec<f32>,
) -> WriterArchive {
    let f = many_sessions(sessions);
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let texts = reader
        .query(
            "SELECT hex(t.hash) AS hash, s.native_id AS native FROM text t
             JOIN block b ON b.text_id = t.id JOIN session s ON s.pk = b.session_pk",
            &[],
        )
        .unwrap();
    let mut vectors: Vec<Vector> = texts
        .iter()
        .map(|row| {
            let hash = row["hash"].as_str().unwrap();
            let n: usize = row["native"].as_str().unwrap()["many-".len()..]
                .parse()
                .unwrap();
            Vector {
                text_hash: (0..hash.len())
                    .step_by(2)
                    .map(|at| u8::from_str_radix(&hash[at..at + 2], 16).unwrap())
                    .collect(),
                chunk: 0,
                values: vector(n),
            }
        })
        .collect();
    assert_eq!(vectors.len(), sessions);
    if reverse {
        vectors.reverse();
    }
    reader
        .vectors_writer()
        .unwrap()
        .put(
            &format!("local/test/{}/document/unit", vectors[0].values.len()),
            &vectors,
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    drop(reader);
    drop(pool);
    f
}

/// The message IDs `text` answers in order, ranked by `similarity`.
fn ranked_ids(f: &WriterArchive, text: &str, similarity: &Arc<Similarity>) -> Vec<String> {
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut program = crate::query::compile(text, &ranked_options()).unwrap();
    assert!(program.near.is_some(), "{text}");
    program.similarity = Some(Arc::clone(similarity));
    let mut ids = Vec::new();
    reader
        .visit_query_values(&program, |row| {
            ids.push(row["id"].as_str().unwrap().to_owned());
            Ok::<_, crate::StoreError>(std::ops::ControlFlow::Continue(()))
        })
        .unwrap();
    ids
}

fn loaded_similarity(f: &WriterArchive, query: &[f32]) -> Arc<Similarity> {
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let loaded = Arc::new(
        reader
            .vectors()
            .unwrap()
            .load(format!("local/test/{}/document/unit", query.len()).as_str())
            .unwrap(),
    );
    Arc::new(loaded.similarity(query).unwrap())
}

#[test]
fn similar_scores_only_the_selected_rows_vectors() {
    // Session 3 alone works in d3/w3 below 1261 sessions; its answer is
    // its one text with a vector.
    for text in [
        "sessions where cwd:/home/op/work/d3/w3 similar:\"finished work\"",
        "messages where session.cwd:/home/op/work/d3/w3 similar:\"finished work\"",
    ] {
        for sessions in [100, 1_200] {
            let f = ranked_archive(sessions, |_| unit(&[1.0, 1.0]));
            let similarity = loaded_similarity(&f, &unit(&[1.0, 0.0]));
            let ids = ranked_ids(&f, text, &similarity);
            assert!(similarity.allocated_scores() <= 512);
            // Rows without a vector follow the ranked ones, so a messages
            // answer lists all of session 3's messages, its vectored one first.
            if text.starts_with("sessions") {
                assert_eq!(ids, ["claude-code:many-3"], "{text}");
            } else {
                assert_eq!(
                    ids.first().map(String::as_str),
                    Some("claude-code:many-3-2"),
                    "{text}"
                );
                assert!(
                    ids.iter().all(|id| id.starts_with("claude-code:many-3-")),
                    "{ids:?}"
                );
            }
            assert_eq!(
                similarity.vectors_scored(),
                1,
                "{text} over {sessions} sessions"
            );
        }
    }
}

#[test]
fn full_scores_order_what_int8_misorders() {
    // Along the query, 0.303 is nearer than 0.298, but as int8 copies
    // (each scaled by its larger value) both take 40 steps of their scale,
    // and 0.298's scale is the larger: int8 ranks it first.
    let along = |x: f32| vec![x, (1.0 - x * x).sqrt()];
    let f = ranked_archive(12, |n| match n {
        4 => along(0.298),
        7 => along(0.303),
        _ => vec![0.0, 1.0],
    });
    let similarity = loaded_similarity(&f, &[1.0, 0.0]);
    let ids = ranked_ids(&f, "messages where similar:\"near\"", &similarity);
    assert_eq!(
        ids[..2],
        ["claude-code:many-7-2", "claude-code:many-4-2"],
        "{ids:?}"
    );
}

/// At 201 texts the weakest used to win: its normalized prefix scored
/// about 0.99 against 200 full scores of 0.8. A query along the tail
/// reverses that order. Both plans must also resolve every tie by time.
#[test]
fn semantic_pages_match_exhaustive_scores_across_the_batch_boundary() {
    for count in [199, 200, 201] {
        let vector = |n: usize| {
            let mut v = vec![0f32; 1024];
            if n == 0 {
                v[0] = 0.7;
                v[1] = 0.1;
                v[512] = 0.5f32.sqrt();
            } else {
                v[0] = 0.8;
                v[512] = 0.6;
            }
            v
        };
        for reverse in [false, true] {
            let f = ordered_archive(count, reverse, vector);
            let pool = crate::ReadPool::open(&f.archive).unwrap();
            let reader = pool.reader().unwrap();
            let store = reader.vectors().unwrap();
            let space = Space::from("local/test/1024/document/unit");
            let file = SearchFile::of(&f.archive, &store.archive_id().unwrap(), &space);
            let loaded = file.bring(&store, None).unwrap();
            drop(store);
            for axis in [0, 512] {
                let mut query = vec![0f32; 1024];
                query[axis] = 1.;
                let mut expected: Vec<_> = (0..count)
                    .map(|n| {
                        let score: f32 = vector(n).iter().zip(&query).map(|(x, q)| x * q).sum();
                        (score, n)
                    })
                    .collect();
                expected.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
                let expected: Vec<_> = expected
                    .into_iter()
                    .map(|(_, n)| format!("claude-code:many-{n}-2"))
                    .collect();
                for threshold in [0, 1 << 40] {
                    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(threshold));
                    let mut options = ranked_options();
                    options.page_size = Some(37);
                    let mut program = crate::query::compile(
                        r#"messages where similar:"near" | first 201"#,
                        &options,
                    )
                    .unwrap();
                    let mut after: Option<Vec<serde_json::Value>> = None;
                    let mut rows = Vec::new();
                    while rows.len() < count {
                        let similarity = Arc::new(loaded.similarity(&query).unwrap());
                        program.similarity = Some(Arc::clone(&similarity));
                        let page = reader
                            .with_query_context(&program, || {
                                reader.query_page_at(
                                    &program,
                                    after.as_deref(),
                                    Some(rows.len() as u64),
                                )
                            })
                            .unwrap();
                        assert_eq!(similarity.driven_from().is_some(), threshold == 0);
                        rows.extend(page.rows.iter().map(row_name));
                        let last = page.rows.last().unwrap();
                        after = Some(
                            program
                                .order
                                .iter()
                                .map(|key| last[key.column.as_str()].clone())
                                .collect(),
                        );
                    }
                    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
                    assert_eq!(
                        &rows[..count],
                        expected,
                        "{count} texts, reverse {reverse}, axis {axis}, threshold {threshold}"
                    );
                }
            }
        }
    }
}

#[test]
fn query_vectors_are_stored_once_by_key_and_text() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    let writer = Vectors::writer(&archive, 256).unwrap();
    let prefix = &["local/synthetic/".to_owned()];
    assert_eq!(writer.query_vector(prefix, "parser").unwrap(), None);
    writer
        .put_query_vector(
            "local/synthetic/2/query/unit",
            "parser",
            &[0.6, 0.8],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    // The vector stored first stays: every earlier ranking used it.
    writer
        .put_query_vector(
            "local/synthetic/2/query/unit",
            "parser",
            &[0.8, 0.6],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    drop(writer);
    let snapshot = Vectors::snapshot(&archive, 256).unwrap();
    assert_eq!(
        snapshot.query_vector(prefix, "parser").unwrap(),
        Some(vec![0.6, 0.8])
    );
    assert_eq!(snapshot.query_vector(prefix, "parsers").unwrap(), None);
    assert_eq!(
        snapshot
            .query_vector(&["voyage/voyage-4/".to_owned()], "parser")
            .unwrap(),
        None
    );
}

mod restore;
mod search;

#[test]
fn a_stored_vector_of_another_length_is_named_by_its_values() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let key = "local/test/2/document/unit";
    vectors
        .put(
            key,
            &[Vector {
                text_hash: vec![1],
                chunk: 0,
                values: unit(&[1.0, 0.0]),
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    // A row written outside Polylogue: self-consistent at three values, in a two-value key.
    vectors
        .conn
        .execute(
            "INSERT INTO vectors.vector(text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at)
             VALUES (x'02', ?1, 0, 6000, 3, zeroblob(12), 0)",
            [key],
        )
        .unwrap();
    let Err(error) = vectors.load(key) else {
        panic!("a vector of another length loaded");
    };
    assert_eq!(
        error.to_string(),
        "stored data is unreadable: a stored vector under local/test/2/document/unit has 3 values, not 2"
    );
}

#[test]
fn full_scores_equal_the_f32_dot_product_and_never_exceed_the_bound() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut vectors = reader.vectors_writer().unwrap();
    let key = "local/test/64/document/unit";
    // A fixed linear congruential sequence of components in [-1, 1).
    let mut state = 12345u32;
    let mut random_unit = || {
        let raw: Vec<f32> = (0..64)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        unit(&raw)
    };
    let stored: Vec<Vector> = (0..200u8)
        .map(|n| Vector {
            text_hash: vec![n],
            chunk: 0,
            values: random_unit(),
        })
        .collect();
    vectors
        .put(
            key,
            &stored,
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let query = random_unit();
    let similarity = Arc::new(vectors.load(key).unwrap())
        .similarity(&query)
        .unwrap();
    let best = similarity.best_texts(stored.len(), &|| Ok(())).unwrap();
    for vector in &stored {
        let exact: f32 = vector.values.iter().zip(&query).map(|(a, b)| a * b).sum();
        let scored = similarity.of(&vectors, &vector.text_hash).unwrap().unwrap();
        assert_eq!(scored.to_bits(), exact.to_bits());
        let (_, bound) = best
            .texts
            .iter()
            .find(|(hash, _)| hash.as_ref() == vector.text_hash.as_slice())
            .unwrap();
        assert!(exact <= *bound);
    }
}

/// A provider that refuses a text before its first vector has told the
/// dimensions leaves the refusal under a key with no vectors. Status lists
/// that key with its refusals, and a key that holds both counts both.
#[test]
fn status_counts_refused_texts_under_a_key_with_no_vectors() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("a")).unwrap();
    texts(&archive, &[&[1], &[2], &[3]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut v = reader.vectors_writer().unwrap();
    let at = polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH);
    let before_dimensions = "local/test/0/document/unit";
    let known = "local/test/3/document/unit";
    v.fail(before_dimensions, &[1], "too long", &at).unwrap();
    v.fail(before_dimensions, &[2], "too long", &at).unwrap();
    assert_eq!(
        v.status().unwrap().keys,
        [KeyStatus {
            key: before_dimensions.into(),
            dims: None,
            texts: 0,
            vectors: 0,
            failures: 2,
        }]
    );
    v.put(
        known,
        &[Vector {
            text_hash: vec![3],
            chunk: 0,
            values: unit(&[1.0, 0.0, 0.0]),
        }],
        &at,
    )
    .unwrap();
    v.fail(known, &[2], "too long", &at).unwrap();
    assert_eq!(
        v.status().unwrap().keys,
        [
            KeyStatus {
                key: before_dimensions.into(),
                dims: None,
                texts: 0,
                vectors: 0,
                failures: 2,
            },
            KeyStatus {
                key: known.into(),
                dims: Some(3),
                texts: 1,
                vectors: 1,
                failures: 1,
            },
        ]
    );
}

/// The writer raises a key's revision once per row it inserts, changes or
/// refuses, and leaves other keys alone; nothing else keeps the revision.
#[test]
fn the_writer_raises_a_key_revision_once_per_changed_row() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let clock = polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH);
    let key = "local/test/2/document/unit";
    let other = "local/other/2/document/unit";
    let mut v = Vectors::writer(&archive, 1024).unwrap();
    assert_eq!(v.revision(key).unwrap(), 0);
    let vector = |text: u8| Vector {
        text_hash: vec![text],
        chunk: 0,
        values: unit(&[1.0, 0.0]),
    };
    v.put(key, &[vector(1), vector(2)], &clock).unwrap();
    assert_eq!(v.revision(key).unwrap(), 2);
    // The same vectors again change no row.
    v.put(key, &[vector(1), vector(2)], &clock).unwrap();
    assert_eq!(v.revision(key).unwrap(), 2);
    v.fail(key, &[3], "too long", &clock).unwrap();
    assert_eq!(v.revision(key).unwrap(), 3);
    assert_eq!(v.revision(other).unwrap(), 0);
}

/// The first page of `text` and the next, ranked by `similarity`, with the
/// SQLite steps both took, preparation included.
fn ranked_pages(
    f: &WriterArchive,
    text: &str,
    similarity: &Arc<Similarity>,
) -> (Vec<String>, Vec<String>, u64) {
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut options = ranked_options();
    options.page_size = Some(50);
    let mut program = crate::query::compile(text, &options).unwrap();
    program.similarity = Some(Arc::clone(similarity));
    let ids = |page: &crate::query::execute::QueryPage| -> Vec<String> {
        page.rows
            .iter()
            .map(|row| {
                // A block is named by its message and position.
                match row["id"].as_str() {
                    Some(id) => id.to_owned(),
                    None => format!("{}#{}", row["message"].as_str().unwrap(), row["position"]),
                }
            })
            .collect()
    };
    let (pages, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        reader.with_query_context(&program, || {
            let first = reader.query_page(&program, None)?;
            let last = first.rows.last().unwrap();
            let after: Vec<serde_json::Value> = program
                .order
                .iter()
                .map(|key| last[key.column.as_str()].clone())
                .collect();
            let second = reader.query_page(&program, Some(&after))?;
            Ok::<_, crate::StoreError>((ids(&first), ids(&second)))
        })
    });
    let (first, second) = pages.unwrap();
    (first, second, steps)
}

/// Compare two real pages on the same warm file. Varying the last
/// coordinate matters even where the entire leading half is identical.
#[test]
fn bounded_and_exhaustive_pages_match_on_a_mapped_space() {
    const TEXTS: usize = 2048;
    let vector = |n: usize| {
        let mut v = vec![0.015625; 1024];
        v[0] = 0.;
        let angle = ((n * 73) % TEXTS) as f32 * std::f32::consts::TAU / TEXTS as f32;
        v[1022] = angle.cos();
        v[1023] = angle.sin();
        unit(&v)
    };
    let query = vector(1742);
    let mut reference: Vec<_> = (0..TEXTS)
        .map(|n| {
            let score: f32 = vector(n).iter().zip(&query).map(|(x, q)| x * q).sum();
            (score, n)
        })
        .collect();
    reference.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    let expected: Vec<_> = reference
        .iter()
        .take(100)
        .map(|(_, n)| format!("claude-code:many-{n}-2"))
        .collect();
    let f = ordered_archive(TEXTS, true, vector);
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let store = reader.vectors().unwrap();
    let space = Space::from("local/test/1024/document/unit");
    let file = SearchFile::of(&f.archive, &store.archive_id().unwrap(), &space);
    let start = std::time::Instant::now();
    file.bring(&store, None).unwrap();
    let built = start.elapsed();
    let loaded = file.bring(&store, None).unwrap();
    eprintln!(
        "{TEXTS} x 1024, built in {built:?}, {} mapped bytes, {} heap bytes",
        loaded.records.bytes().len(),
        loaded.memory_bytes()
    );
    for threshold in [0, 1 << 40, 1 << 40, 0] {
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(threshold));
        let start = std::time::Instant::now();
        let similarity = Arc::new(loaded.similarity(&query).unwrap());
        let (first, second, steps) =
            ranked_pages(&f, r#"messages where similar:"near""#, &similarity);
        let elapsed = start.elapsed();
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
        assert_eq!(similarity.driven_from().is_some(), threshold == 0);
        assert_eq!(first, expected[..50]);
        assert_eq!(second, expected[50..]);
        eprintln!(
            "two warm pages, candidate plan {}, {steps} SQLite steps, {elapsed:?}",
            threshold == 0
        );
    }
    // All texts are orthogonal. Until every bound has been visited,
    // a tie on a later text can change either page.
    let mut across = vec![0.; 1024];
    across[0] = 1.;
    let tied: Vec<_> = (0..TEXTS)
        .rev()
        .take(100)
        .map(|n| format!("claude-code:many-{n}-2"))
        .collect();
    for threshold in [0, 1 << 40] {
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(threshold));
        let start = std::time::Instant::now();
        let similarity = Arc::new(loaded.similarity(&across).unwrap());
        let (first, second, steps) =
            ranked_pages(&f, r#"messages where similar:"near""#, &similarity);
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
        assert_eq!(first, tied[..50]);
        assert_eq!(second, tied[50..]);
        eprintln!(
            "all {TEXTS} tied, candidate plan {}, {steps} SQLite steps, {:?}",
            threshold == 0,
            start.elapsed()
        );
    }
}

/// Without other conditions, a page ranked by similarity is read from the
/// best texts. It gives the full-score order and its SQL work does not
/// grow with the number of rows the query selects.
#[test]
fn a_ranked_page_of_a_large_selection_reads_its_best_texts() {
    // Along the query, session 20's 0.303 is nearer than session 10's
    // 0.298, which int8 ranks first (see the test above); every other
    // session is farther, nearer the higher its number.
    let along = |x: f32| vec![x, (1.0 - x * x).sqrt()];
    let mut steps = vec![];
    for sessions in [1_400, 2_800] {
        let f = ranked_archive(sessions, |n| match n {
            10 => along(0.298),
            20 => along(0.303),
            n => along(0.25 * n as f32 / sessions as f32),
        });
        let expected: Vec<String> = [20, 10]
            .into_iter()
            .chain((0..sessions).rev().filter(|n| *n != 10 && *n != 20))
            .map(|n| format!("claude-code:many-{n}-2"))
            .collect();
        let similarity = loaded_similarity(&f, &[1.0, 0.0]);
        let (first, second, taken) =
            ranked_pages(&f, "messages where similar:\"near\"", &similarity);
        assert_eq!(first, expected[..50], "{sessions} sessions");
        assert_eq!(second, expected[50..100], "{sessions} sessions");
        steps.push(taken);
    }
    // Twice the selected rows may deepen an index by a level, never add
    // work per row.
    assert!(
        steps[1] <= steps[0] + steps[0] / 5,
        "{} steps over 1400 sessions, {} over 2800",
        steps[0],
        steps[1]
    );
}

/// `sessions` sessions of three messages: a model message without text, a
/// prompt (`Prompt <n>`, no vector) and a model answer. Every tenth answer
/// is one text shared by those sessions; every seventh answer's vector
/// ties with the others of its kind; the rest are farther from the query
/// the lower their number.
fn equivalence_archive(sessions: usize) -> WriterArchive {
    equivalence_archive_with(sessions, |n, sessions| {
        Some(if n % 10 == 0 {
            0.7
        } else if n % 7 == 0 {
            0.5
        } else {
            0.2 + 0.6 * n as f32 / sessions as f32
        })
    })
}

/// As [`equivalence_archive`], each answer's vector at `along(n, sessions)`
/// along the query, or none.
fn equivalence_archive_with(
    sessions: usize,
    along_query: fn(usize, usize) -> Option<f32>,
) -> WriterArchive {
    use crate::fixture::writer::{message, sid};
    use polylogue_model::{Block, Role, Session, SessionKind};
    let last = 1_800_000_000_000_i64;
    let mut w = WriterArchive::new();
    w.write_many(
        (0..sessions)
            .map(|n| {
                let native = format!("many-{n}");
                let session = Session::new(sid(&native), SessionKind::Main);
                let started = last - 60_000 * (sessions - n) as i64;
                let text = |text: String| vec![Block::Text { text }];
                let answer = if n % 10 == 0 {
                    "A shared answer.".to_owned()
                } else {
                    format!("Answer {n}.")
                };
                let messages = vec![
                    message("0", &native, Role::Assistant, started, Vec::new()),
                    message(
                        "1",
                        &native,
                        Role::User,
                        started + 1,
                        text(format!("Prompt {n}.")),
                    ),
                    message("2", &native, Role::Assistant, started + 2, text(answer)),
                ];
                (session, messages)
            })
            .collect(),
    );
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let texts = reader
        .query(
            "SELECT hex(t.hash) AS hash, min(s.native_id) AS native FROM text t
             JOIN block b ON b.text_id = t.id JOIN message m ON m.pk = b.message_pk
             JOIN session s ON s.pk = b.session_pk WHERE m.role = 'assistant' GROUP BY t.hash",
            &[],
        )
        .unwrap();
    let along = |x: f32| vec![x, (1.0 - x * x).sqrt()];
    let vectors: Vec<Vector> = texts
        .iter()
        .filter_map(|row| {
            let hash = row["hash"].as_str().unwrap();
            let n: usize = row["native"].as_str().unwrap()["many-".len()..]
                .parse()
                .unwrap();
            Some(Vector {
                text_hash: (0..hash.len())
                    .step_by(2)
                    .map(|at| u8::from_str_radix(&hash[at..at + 2], 16).unwrap())
                    .collect(),
                chunk: 0,
                values: along(along_query(n, sessions)?),
            })
        })
        .collect();
    reader
        .vectors_writer()
        .unwrap()
        .put(
            "local/test/2/document/unit",
            &vectors,
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    drop(reader);
    drop(pool);
    w
}

/// Every row of `text` page by page, each page its own request with its
/// own similarity, and whether the first page was read from the best texts.
fn every_page(f: &WriterArchive, text: &str, best_texts_from: usize) -> (Vec<String>, bool) {
    pages(f, text, best_texts_from, usize::MAX)
}

/// As [`every_page`], the first `limit` pages.
fn pages(
    f: &WriterArchive,
    text: &str,
    best_texts_from: usize,
    limit: usize,
) -> (Vec<String>, bool) {
    let (rows, driven, _) = paged(f, text, best_texts_from, limit, &|_| {});
    (rows, driven)
}

/// The row a test names: a message by its ID, a block by its message and
/// place.
fn row_name(row: &serde_json::Value) -> String {
    match row["id"].as_str() {
        Some(id) => id.to_owned(),
        None => format!("{}#{}", row["message"].as_str().unwrap(), row["idx"]),
    }
}

/// The first `limit` pages of `text`, each its own request: page 1 ranks by
/// the vectors stored then, and later pages by the same vectors (the pin
/// a cursor carries), whatever `between(page)` stores before each. Also
/// the order values of the last row.
fn paged(
    f: &WriterArchive,
    text: &str,
    best_texts_from: usize,
    limit: usize,
    between: &dyn Fn(usize),
) -> (Vec<String>, bool, Option<Vec<serde_json::Value>>) {
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(best_texts_from));
    let mut options = ranked_options();
    options.page_size = Some(7);
    let mut program = crate::query::compile(text, &options).unwrap();
    let mut rows = Vec::new();
    let mut after: Option<Vec<serde_json::Value>> = None;
    let mut driven = None;
    let mut pin: Option<String> = None;
    for page_number in 0..limit {
        between(page_number);
        // Each page is its own request, reading the archive as it is then.
        let pool = crate::ReadPool::open(&f.archive).unwrap();
        let reader = pool.reader().unwrap();
        let loaded = loaded_similarity(f, &[1.0, 0.0]);
        let similarity = match &pin {
            Some(pin) => Arc::new(loaded.pinned(&reader, pin).unwrap().unwrap()),
            None => {
                pin = Some(loaded.pin());
                loaded
            }
        };
        program.similarity = Some(Arc::clone(&similarity));
        let page = reader
            .with_query_context(&program, || {
                reader.query_page_at(&program, after.as_deref(), Some(rows.len() as u64))
            })
            .unwrap();
        driven.get_or_insert(similarity.driven_from().is_some());
        rows.extend(page.rows.iter().map(row_name));
        let Some(last) = page.rows.last() else {
            break;
        };
        after = Some(
            program
                .order
                .iter()
                .map(|key| last[key.column.as_str()].clone())
                .collect(),
        );
        if !page.more {
            break;
        }
    }
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
    (rows, driven.unwrap_or(false), after)
}

/// Every row of `text` before the row whose order values are `end`, read
/// backwards page by page, each page its own request, in the answer's
/// order.
fn backwards(
    f: &WriterArchive,
    text: &str,
    best_texts_from: usize,
    end: Vec<serde_json::Value>,
) -> Vec<String> {
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(best_texts_from));
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut options = ranked_options();
    options.page_size = Some(7);
    let mut program = crate::query::compile(text, &options).unwrap();
    let mut rows: Vec<String> = Vec::new();
    let mut before = end;
    loop {
        let similarity = loaded_similarity(f, &[1.0, 0.0]);
        program.similarity = Some(similarity);
        let page = reader
            .with_query_context(&program, || reader.query_page_before(&program, &before))
            .unwrap();
        let mut names: Vec<String> = page.rows.iter().map(row_name).collect();
        names.append(&mut rows);
        rows = names;
        let Some(first) = page.rows.first() else {
            break;
        };
        before = program
            .order
            .iter()
            .map(|key| first[key.column.as_str()].clone())
            .collect();
        if !page.more {
            break;
        }
    }
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
    rows
}

/// Reading a page from the best texts and scoring the whole selection
/// answer with the same rows in the same order, page after page: with
/// ties, a text several messages share, rows without a vector, a filter,
/// blocks, and a selection just above and just at the size where the
/// plan changes.
#[test]
fn both_plans_of_a_ranked_selection_give_the_same_pages() {
    let f = equivalence_archive(60);
    // Each query, the rows it answers, the rows its selection holds.
    for (text, answered, selected, driven) in [
        ("messages where similar:\"near\"", 180, 180, true),
        (
            "messages where similar:\"near\" role:assistant",
            120,
            120,
            true,
        ),
        ("blocks where similar:\"near\"", 120, 120, true),
        // A cut answer reads on from where its last page ended.
        (
            "messages where similar:\"near\" | first 100",
            100,
            180,
            true,
        ),
        ("messages where similar:\"near\" | offset 5", 175, 180, true),
        (
            "messages where similar:\"near\" | offset 5 | limit 30",
            30,
            180,
            true,
        ),
        // No prompt has a vector: every row follows the ranked ones, which
        // the keys read once the best texts are all taken.
        ("messages where similar:\"near\" role:user", 60, 60, true),
    ] {
        let (whole, scored) = every_page(&f, text, 1 << 40);
        assert!(!scored, "{text}");
        assert_eq!(whole.len(), answered, "{text}");
        let unique: std::collections::BTreeSet<_> = whole.iter().collect();
        assert_eq!(unique.len(), answered, "{text}: {whole:?}");
        for from in [0, selected - 1] {
            let (best, by_texts) = every_page(&f, text, from);
            assert_eq!(by_texts, driven, "{text} from {from}");
            assert_eq!(best, whole, "{text} from {from}");
        }
        // Read backwards from the last row, each plan gives the rows
        // before it in the same order.
        if !text.contains('|') {
            let (_, _, end) = paged(&f, text, 1 << 40, usize::MAX, &|_| {});
            let end = end.unwrap();
            for from in [0, 1 << 40] {
                assert_eq!(
                    backwards(&f, text, from, end.clone()),
                    whole[..whole.len() - 1],
                    "{text} backwards from {from}"
                );
            }
        }
        // At exactly its size the selection scores its own texts.
        let (at_size, by_texts) = every_page(&f, text, selected);
        assert!(!by_texts, "{text}");
        assert_eq!(at_size, whole, "{text}");
    }
}

/// A session ranks by the best text of its whole family, so its page too
/// can be read from the best texts: families of three, a child and the
/// child's own child, whose best text may be anywhere in them.
#[test]
fn both_plans_rank_sessions_by_the_best_text_of_their_family() {
    let mut f = equivalence_archive(60);
    let id = |n: usize| format!("claude-code:many-{n}");
    let links = (0..60)
        .filter(|n| n % 3 != 0)
        .map(|n| crate::fixture::writer::link(polylogue_model::LinkKind::Spawn, &id(n - 1), &id(n)))
        .collect();
    f.write_output(
        "input-links",
        "claude-code",
        "/p/links",
        polylogue_model::Output {
            links,
            ..Default::default()
        },
        1,
    );
    for (text, answered) in [
        ("sessions where similar:\"near\"", 20),
        ("sessions where similar:\"near\" | first 11", 11),
    ] {
        let (whole, scored) = every_page(&f, text, 1 << 40);
        assert!(!scored, "{text}");
        assert_eq!(whole.len(), answered, "{text}: {whole:?}");
        for from in [0, 179] {
            let (best, by_texts) = every_page(&f, text, from);
            assert!(by_texts, "{text} from {from}");
            assert_eq!(best, whole, "{text} from {from}");
        }
        // The size that decides is that of the families' messages.
        let (at_size, by_texts) = every_page(&f, text, 180);
        assert!(!by_texts, "{text}");
        assert_eq!(at_size, whole, "{text}");
    }
}

/// A page read from the best texts answers only once its last row ranks
/// above every text not taken. A tie across several batches must include
/// the newest answers even if their vectors were stored last.
#[test]
fn a_page_read_from_the_best_texts_proves_its_boundary() {
    let f = equivalence_archive_with(1_000, |n, _| Some(if n < 900 { 0.61 } else { 0.2 }));
    let text = "messages where similar:\"near\" role:assistant";
    let (whole, scored) = pages(&f, text, 1 << 40, 3);
    assert!(!scored);
    let (best, by_texts) = pages(&f, text, 0, 3);
    assert!(by_texts);
    assert_eq!(best, whole);
}

/// The count of a ranked selection, and of its rows without a vector,
/// scores no text: `similar:` orders and never filters.
#[test]
fn counting_a_ranked_selection_scores_nothing() {
    let f = equivalence_archive(30);
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let program =
        crate::query::compile("messages where similar:\"near\"", &ranked_options()).unwrap();
    let similarity = loaded_similarity(&f, &[1.0, 0.0]);
    let counted = reader
        .with_similarity(Some(Arc::clone(&similarity)), || {
            reader.query_counts(
                &program.statements.count(program.counts_near),
                &program.params,
            )
        })
        .unwrap();
    // 90 messages; the answers have vectors (one text shared by three).
    assert_eq!(counted, (90, 60));
    assert_eq!(similarity.vectors_scored(), 0);
    assert_eq!(similarity.allocated_scores(), 0);
}

/// More records than one thread takes at a time: each is scored once, the
/// order is the one of the scores, and a stop leaves a later read to finish.
#[test]
fn records_scored_on_several_threads_are_each_scored_once() {
    let records = 300_000_i64;
    use super::search::{LoadedVectors, Records};
    let mut bytes = Vec::new();

    // One vector points along the query; the others stand across it.
    let nearest = 212_345;
    for id in 1..=records {
        let values: [f32; 2] = if id == nearest {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        };
        let raw: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        records::write(&mut bytes, id, &id.to_be_bytes(), &raw).unwrap();
    }

    let loaded = LoadedVectors::new(
        &Space::default(),
        1,
        2,
        Records::Memory(bytes),
        records as usize,
        None,
    )
    .unwrap();
    let similarity = Arc::new(loaded).similarity(&[1.0, 0.0]).unwrap();
    assert_eq!(similarity.allocated_scores(), 0);
    let left = std::cell::Cell::new(1);
    let stopped = similarity.best_texts(1, &|| match left.replace(left.get() - 1) {
        0 => Err(StoreError::ReadDeadlineExceeded),
        _ => Ok(()),
    });
    assert!(matches!(stopped, Err(StoreError::ReadDeadlineExceeded)));
    for _ in 0..2 {
        let best = similarity.best_texts(1, &|| Ok(())).unwrap();
        assert_eq!(*best.texts[0].0, nearest.to_be_bytes());
        assert_eq!(similarity.vectors_scored(), records as usize);
        assert_eq!(similarity.allocated_scores(), records as usize);
    }
}

/// Vectors stored between pages change no later page, on either plan: a
/// later chunk of a text the first page ranked, nearer the query, is not
/// read by the pages after it.
#[test]
fn a_chunk_stored_between_pages_moves_no_row() {
    for from in [0, 1 << 40] {
        let f = equivalence_archive(60);
        let text = "messages where similar:\"near\" role:assistant";
        let (whole, _, _) = paged(&f, text, from, usize::MAX, &|_| {});
        // Answer 33's text lies well down the order; its second chunk
        // points along the query.
        let hash = {
            let pool = crate::ReadPool::open(&f.archive).unwrap();
            let reader = pool.reader().unwrap();
            let hex = reader
                .query(
                    "SELECT hex(t.hash) AS hash FROM text t JOIN block b ON b.text_id = t.id
                     JOIN session s ON s.pk = b.session_pk
                     WHERE s.native_id = 'many-33' AND b.message_pk IN
                       (SELECT pk FROM message WHERE role = 'assistant')",
                    &[],
                )
                .unwrap()[0]["hash"]
                .as_str()
                .unwrap()
                .to_owned();
            (0..hex.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
                .collect::<Vec<u8>>()
        };
        let store = |page: usize| {
            if page != 1 {
                return;
            }
            let pool = crate::ReadPool::open(&f.archive).unwrap();
            let reader = pool.reader().unwrap();
            reader
                .vectors_writer()
                .unwrap()
                .put(
                    "local/test/2/document/unit",
                    &[Vector {
                        text_hash: hash.clone(),
                        chunk: 1,
                        values: vec![1.0, 0.0],
                    }],
                    &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
                )
                .unwrap();
        };
        let (pinned, _, _) = paged(&f, text, from, usize::MAX, &store);
        assert_eq!(pinned, whole, "from {from}");
    }
}

/// Pages past the last ranked row read the rows without a vector by
/// whether a text has one: the steps of the first page and of a page among
/// those rows stay flat as the selection grows.
#[test]
fn pages_of_rows_without_a_vector_score_nothing_of_the_selection() {
    let mut steps = vec![];
    for sessions in [300, 900] {
        // The same hundred answers have vectors whatever the selection.
        let f = equivalence_archive_with(sessions, |n, _| (n < 100).then_some(0.5));
        let text = "messages where similar:\"near\"";
        // A row well past the ranked ones, found by reading every row.
        let mut options = ranked_options();
        options.page_size = Some(7);
        let mut program = crate::query::compile(text, &options).unwrap();
        let listed = every_row(&f, text, 0, false, None);
        let unranked = &listed[listed.len() - 20];
        assert!(unranked["_rank"].is_null(), "{unranked}");
        let after: Vec<_> = program
            .order
            .iter()
            .map(|key| unranked[key.column.as_str()].clone())
            .collect();
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(0));
        let pool = crate::ReadPool::open(&f.archive).unwrap();
        let reader = pool.reader().unwrap();
        let similarity = loaded_similarity(&f, &[1.0, 0.0]);
        program.similarity = Some(Arc::clone(&similarity));
        let (read, taken) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.with_query_context(&program, || {
                reader.query_page(&program, None)?;
                let page = reader.query_page_at(&program, Some(&after), None)?;
                assert_eq!(page.rows.len(), 7);
                Ok::<_, crate::StoreError>(())
            })
        });
        read.unwrap();
        crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
        assert!(similarity.driven_from().is_some());
        steps.push(taken);
    }
    assert!(
        steps[1] <= steps[0] + steps[0] / 2,
        "{} steps over 300 sessions, {} over 900",
        steps[0],
        steps[1]
    );
}

/// Every row of `text` read in one visit with no row limit, forwards from
/// the start or backwards from the row whose order values are `before`, as
/// the `read` verb reads: in the answer's order.
fn every_row(
    f: &WriterArchive,
    text: &str,
    best_texts_from: usize,
    reverse: bool,
    before: Option<&[serde_json::Value]>,
) -> Vec<serde_json::Value> {
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(Some(best_texts_from));
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut program = crate::query::compile(text, &ranked_options()).unwrap();
    let similarity = loaded_similarity(f, &[1.0, 0.0]);
    program.similarity = Some(similarity);
    let mut rows = Vec::new();
    reader
        .with_query_context(&program, || {
            reader.visit_page(&program, before, None, reverse, -1, |row| {
                rows.push(row);
                Ok::<_, crate::StoreError>(std::ops::ControlFlow::Continue(()))
            })
        })
        .unwrap();
    crate::query::execute::BEST_TEXTS_FROM_IN_TEST.set(None);
    if reverse {
        rows.reverse();
    }
    rows
}

/// A read with no row limit gives the whole listing forwards, and every
/// row before a ranked or an unranked row backwards, on both plans.
#[test]
fn reads_without_a_row_limit_give_the_whole_listing_on_both_plans() {
    let f = equivalence_archive(60);
    for text in [
        "messages where similar:\"near\"",
        "messages where similar:\"near\" role:assistant",
        "blocks where similar:\"near\"",
    ] {
        let (whole, _) = every_page(&f, text, 1 << 40);
        let program = crate::query::compile(text, &ranked_options()).unwrap();
        for from in [0, 1 << 40] {
            let forwards = every_row(&f, text, from, false, None);
            let names: Vec<String> = forwards.iter().map(row_name).collect();
            assert_eq!(names, whole, "{text} forwards from {from}");
            // Before the last row (unranked) and before the first ranked
            // row's successor.
            for at in [whole.len() - 1, 1] {
                let before: Vec<_> = program
                    .order
                    .iter()
                    .map(|key| forwards[at][key.column.as_str()].clone())
                    .collect();
                let backwards: Vec<String> = every_row(&f, text, from, true, Some(&before))
                    .iter()
                    .map(row_name)
                    .collect();
                assert_eq!(backwards, whole[..at], "{text} before row {at} from {from}");
            }
        }
    }
}

#[test]
fn stored_seeds_rank_each_grain_without_a_provider() {
    use crate::fixture::writer::{link, message, sid};
    use polylogue_model::{Block, LinkKind, Role, Session, SessionKind};
    let mut f = WriterArchive::new();
    f.links.push(link(
        LinkKind::Spawn,
        "claude-code:parent",
        "claude-code:child",
    ));
    for (n, name) in ["seed", "parent", "child", "other", "unknown"]
        .into_iter()
        .enumerate()
    {
        let kind = if name == "child" {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        f.write_session(
            Session::new(sid(name), kind),
            vec![message(
                "m",
                name,
                Role::Assistant,
                1000 + n as i64,
                vec![Block::Text { text: name.into() }],
            )],
        );
    }
    let note = |text| f.note("note", None, Some(text), "session:claude-code:unknown");
    let seed = note("anchor");
    let good = note("good");
    let bad = note("bad");
    let missing = note("missing");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let key = "local/test/2/document/unit";
    let purchases = [
        ("seed", [1., 0.]),
        ("parent", [-1., 0.]),
        ("child", [0.8, 0.6]),
        ("other", [0., 1.]),
        ("anchor", [1., 0.]),
        ("good", [0.6, 0.8]),
        ("bad", [-0.8, 0.6]),
    ]
    .map(|(text, vector)| Vector {
        text_hash: blake3::hash(text.as_bytes()).as_bytes().to_vec(),
        chunk: 0,
        values: vector.to_vec(),
    });
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &purchases,
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    drop(reader);
    let reader = pool.reader().unwrap();
    let loaded = Arc::new(reader.vectors().unwrap().load(key).unwrap());
    // All three seeds point along x. The cosine of each candidate is its
    // first coordinate, including negative values before unknown scores.
    for (unit, address, expected) in [
        (
            "sessions",
            "session:claude-code:seed".to_owned(),
            vec![
                "claude-code:parent",
                "claude-code:other",
                "claude-code:unknown",
            ],
        ),
        (
            "messages",
            "message:claude-code:seed-m".to_owned(),
            vec![
                "claude-code:child-m",
                "claude-code:other-m",
                "claude-code:parent-m",
                "claude-code:unknown-m",
            ],
        ),
        (
            "annotations",
            format!("annotation:{seed}"),
            vec![good.as_str(), bad.as_str(), missing.as_str()],
        ),
        (
            "blocks",
            "session:claude-code:seed".to_owned(),
            vec![
                "claude-code:seed-m",
                "claude-code:child-m",
                "claude-code:other-m",
                "claude-code:parent-m",
                "claude-code:unknown-m",
            ],
        ),
    ] {
        let mut opts = ranked_options();
        let column = if unit == "blocks" { "message" } else { "id" };
        opts.fields = vec![column.to_owned()];
        let query = format!("{unit} where similar:{address}");
        let mut program = crate::query::compile(&query, &opts).unwrap();
        let near = |text: &str, narrow| {
            let item = polylogue_query::selection::stored_seed(text).unwrap();
            let seed = loaded.space.stored_seed(&reader, &item, loaded.through())?;
            if narrow {
                seed.selected().map(Arc::new)
            } else {
                seed.rank(&loaded).map(Arc::new)
            }
        };
        program.ranking(&reader, Some(&near)).unwrap();
        let counts = reader
            .with_similarity(program.similarity.clone(), || {
                reader.query_counts(
                    &program.statements.count(program.counts_near),
                    &program.params,
                )
            })
            .unwrap();
        assert_eq!(counts, (expected.len() as u64, 1), "{query}");
        let mut found = Vec::new();
        reader
            .visit_query_values(&program, |row| {
                found.push(row[column].as_str().unwrap().to_owned());
                Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
            })
            .unwrap();
        assert_eq!(found, expected, "{query}");
    }
}

#[test]
fn a_session_seed_reads_just_its_own_and_descendant_blocks() {
    use crate::fixture::writer::{link, message, sid};
    use polylogue_model::{Block, LinkKind, Reference, Role, Session, SessionKind};

    let mut f = WriterArchive::new();
    f.links.push(link(
        LinkKind::Spawn,
        "claude-code:root",
        "claude-code:child",
    ));
    for (name, count) in [("root", 1), ("child", 1), ("other", 512)] {
        let kind = if name == "child" {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        f.write_session(
            Session::new(sid(name), kind),
            vec![message(
                "m",
                name,
                Role::Assistant,
                0,
                vec![Block::Text { text: name.into() }; count],
            )],
        );
    }
    let pool = f.reads().unwrap();
    let key = "local/test/2/document/unit";
    let purchases =
        [("child", vec![1., 0.]), ("other", vec![0., 1.])].map(|(text, values)| Vector {
            text_hash: blake3::hash(text.as_bytes()).as_bytes().to_vec(),
            chunk: 0,
            values,
        });
    pool.reader()
        .unwrap()
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &purchases,
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let reader = pool.reader().unwrap();
    let loaded = Arc::new(reader.vectors().unwrap().load(key).unwrap());
    // The parent has no vector. Only the child can supply this seed.
    let seed = Reference::Session(sid("root"));
    let (near, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        loaded
            .space
            .stored_seed(&reader, &seed, loaded.through())
            .unwrap()
            .rank(&loaded)
            .unwrap()
    });
    let store = reader.vectors().unwrap();
    let hash = blake3::hash(b"child");
    assert_eq!(near.of(&store, hash.as_bytes()).unwrap(), Some(1.0));
    assert!(near.pinned(&reader, "2").unwrap().is_none());
    let pin = near.pin();
    drop(store);
    drop(reader);
    pool.reader()
        .unwrap()
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &[Vector {
                text_hash: blake3::hash(b"root").as_bytes().to_vec(),
                chunk: 0,
                values: vec![0., 1.],
            }],
            &polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH),
        )
        .unwrap();
    let reader = pool.reader().unwrap();
    let newer = Arc::new(reader.vectors().unwrap().load(key).unwrap());
    let changed = newer
        .space
        .stored_seed(&reader, &seed, newer.through())
        .unwrap()
        .rank(&newer)
        .unwrap();
    let continued = changed.pinned(&reader, &pin).unwrap().unwrap();
    let direct = newer
        .space
        .stored_seed(&reader, &seed, newer.through())
        .unwrap()
        .selected()
        .unwrap();
    let pinned = direct.pinned(&reader, &pin).unwrap().unwrap();
    let store = reader.vectors().unwrap();
    assert!(changed.of(&store, hash.as_bytes()).unwrap().unwrap() < 0.8);
    assert_eq!(continued.pin(), pin);
    assert_eq!(pinned.pin(), pin);
    assert!(pinned.has_vector(&store, hash.as_bytes()).unwrap());
    assert!(
        !pinned
            .has_vector(&store, blake3::hash(b"root").as_bytes())
            .unwrap()
    );
    assert_eq!(pinned.of(&store, hash.as_bytes()).unwrap(), Some(1.0));
    assert_eq!(continued.of(&store, hash.as_bytes()).unwrap(), Some(1.0));
    assert_eq!(
        continued
            .of(&store, blake3::hash(b"root").as_bytes())
            .unwrap(),
        None
    );
    assert!(steps < 512, "{steps} steps for two blocks");
}
