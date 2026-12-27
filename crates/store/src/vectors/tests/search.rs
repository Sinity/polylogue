//! The space several keys form, the search form and its file, and
//! the record of what was sent to a provider.
use super::*;

fn clock() -> polylogue_model::WallClock {
    polylogue_model::WallClock::fixed(jiff::Timestamp::UNIX_EPOCH)
}

fn vector(hash: u8, values: &[f32]) -> Vector {
    Vector {
        text_hash: vec![hash; 32],
        chunk: 0,
        values: unit(values),
    }
}

fn store(dir: &std::path::Path) -> (Archive, crate::ArchiveLock, Vectors) {
    let (archive, lock) = Archive::open_or_create(dir).unwrap();
    let vectors = Vectors::writer(&archive, 256).unwrap();
    (archive, lock, vectors)
}

/// What a daemon holding `held`, or starting with the file alone, ranks by.
fn bring(
    archive: &Archive,
    v: &Vectors,
    space: &Space,
    held: Option<&Arc<LoadedVectors>>,
) -> Arc<LoadedVectors> {
    SearchFile::of(archive, &v.archive_id().unwrap(), space)
        .bring(v, held.cloned())
        .unwrap()
}

/// The path of the only search file.
fn search_file(archive: &Archive) -> std::path::PathBuf {
    let mut files = std::fs::read_dir(archive.paths.index_dir().join("vectors")).unwrap();
    let file = files.next().unwrap().unwrap().path();
    assert!(files.next().is_none());
    file
}

/// Which file it is: an append keeps it, a set read whole replaces it.
fn inode(archive: &Archive) -> u64 {
    std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(search_file(archive)).unwrap())
}

const SERIES: &str = "voyage/voyage-4*/{dims}/document/unit";

fn series() -> Vec<String> {
    ["voyage-4-large", "voyage-4", "voyage-4-lite"]
        .map(|model| format!("voyage/{model}/"))
        .to_vec()
}

#[test]
fn the_keys_of_one_space_rank_together_and_a_new_key_joins_them() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    assert_eq!(v.space(SERIES, &series()).unwrap(), None);
    v.put(
        "voyage/voyage-4/2/document/unit",
        &[vector(1, &[1., 0.])],
        &clock(),
    )
    .unwrap();
    v.put(
        "voyage/voyage-4-lite/2/document/unit",
        &[vector(2, &[0., 1.])],
        &clock(),
    )
    .unwrap();
    // Neither another model's vectors nor a refusal recorded before any
    // dimension was known belongs to the space.
    v.put(
        "local/other/2/document/unit",
        &[vector(3, &[1., 0.])],
        &clock(),
    )
    .unwrap();
    v.fail(
        "voyage/voyage-4-large/0/document/unit",
        &[4; 32],
        "refused",
        &clock(),
    )
    .unwrap();
    let space = v.space(SERIES, &series()).unwrap().unwrap();
    assert_eq!(
        space,
        Space {
            name: "voyage/voyage-4*/2/document/unit".into(),
            keys: vec![
                "voyage/voyage-4-lite/2/document/unit".into(),
                "voyage/voyage-4/2/document/unit".into(),
            ],
        }
    );
    let loaded = bring(&archive, &v, &space, None);
    let file = inode(&archive);
    assert_eq!((loaded.vectors(), loaded.revision), (2, 2));
    let near = loaded.similarity(&[1., 0.]).unwrap();
    assert_eq!(
        [
            near.of(&v, &[1; 32]).unwrap(),
            near.of(&v, &[2; 32]).unwrap(),
            near.of(&v, &[3; 32]).unwrap()
        ],
        [Some(1.), Some(0.), None]
    );
    // The configured model's first vector adds its key: only its row is read.
    v.put(
        "voyage/voyage-4-large/2/document/unit",
        &[vector(5, &[0.6, 0.8])],
        &clock(),
    )
    .unwrap();
    let grown = v.space(SERIES, &series()).unwrap().unwrap();
    assert_eq!(grown.keys.len(), 3);
    let extended = bring(&archive, &v, &grown, Some(&loaded));
    assert_eq!((extended.vectors(), extended.revision), (3, 3));
    assert_eq!(inode(&archive), file);
    let score = extended
        .similarity(&[1., 0.])
        .unwrap()
        .of(&v, &[5; 32])
        .unwrap()
        .unwrap();
    assert!((score - 0.6).abs() < 0.01, "{score}");
    // Keys of another dimension are a space of their own; the dimension
    // with more writes is the one ranked.
    v.put(
        "voyage/voyage-4/3/document/unit",
        &[vector(6, &[1., 0., 0.])],
        &clock(),
    )
    .unwrap();
    assert_eq!(
        v.space(SERIES, &series()).unwrap().unwrap().name,
        "voyage/voyage-4*/2/document/unit"
    );
}

/// A set that follows newer rows still answers a reader's older snapshot,
/// up to that snapshot's last row. After a change that was no append it does
/// not, and the snapshot's own rows do.
#[test]
fn an_older_snapshot_ranks_by_its_own_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/2/document/unit";
    let space = Space::from(key);
    v.put(key, &[vector(1, &[1., 0.]), vector(2, &[0., 1.])], &clock())
        .unwrap();
    let older = Vectors::snapshot(&archive, 256).unwrap();
    let (revision, last) = (older.revision(key).unwrap(), older.last_row().unwrap());
    let own = |set: &Arc<LoadedVectors>| {
        let near = set.similarity_through(&[1., 0.], last).unwrap();
        let best = near.best_texts(9, &|| Ok(())).unwrap();
        assert_eq!(best.texts.len(), 2);
        assert!(near.pinned(&last.to_string()).is_none());
        assert_eq!(near.pinned(&near.pin()).unwrap().pin(), near.pin());
        assert!(!near.has_vector(&[3; 32]));
        [1, 2, 3].map(|hash| near.of(&older, &[hash; 32]).unwrap())
    };
    let expected = [Some(1.), Some(0.), None];

    // The third text is new, and so is a nearer chunk of the second.
    let nearer = Vector {
        chunk: 1,
        ..vector(2, &[1., 0.])
    };
    v.put(key, &[vector(3, &[1., 0.]), nearer], &clock())
        .unwrap();
    let set = bring(&archive, &v, &space, None);
    assert_eq!(set.vectors(), 4);
    assert!(set.answers(revision, last));
    assert_eq!(own(&set), expected);

    // A refusal, then a withdrawn text.
    v.fail(key, &[4; 32], "refused", &clock()).unwrap();
    let set = bring(&archive, &v, &space, Some(&set));
    assert!(!set.answers(revision, last));
    assert_eq!(own(&Arc::new(older.load(key).unwrap())), expected);
    v.conn
        .execute(
            "DELETE FROM vectors.vector WHERE text_hash = ?1",
            [[1u8; 32]],
        )
        .unwrap();
    raise_revision(&v.conn, key, 1).unwrap();
    let set = bring(&archive, &v, &space, Some(&set));
    assert_eq!(set.vectors(), 3);
    assert_eq!(
        set.similarity(&[1., 0.]).unwrap().of(&v, &[1; 32]).unwrap(),
        None
    );
    assert!(!set.answers(revision, last));
    assert_eq!(own(&Arc::new(older.load(key).unwrap())), expected);
}

#[test]
fn the_tail_breaks_a_tie_even_on_first_lookup() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    texts(&archive, &[&[1; 32], &[2; 32]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let dims = 512 + 2;
    let key = format!("local/test/{dims}/document/unit");
    // Two vectors alike in their first values; the last two tell them apart.
    let with_tail = |tail: [f32; 2]| {
        let mut values = vec![0.02; 512];
        values.extend(tail);
        unit(&values)
    };
    let (one, two) = (with_tail([0.5, 0.0]), with_tail([0.0, 0.5]));
    reader
        .vectors_writer()
        .unwrap()
        .put(
            &key,
            &[
                Vector {
                    text_hash: vec![1; 32],
                    chunk: 0,
                    values: one.clone(),
                },
                Vector {
                    text_hash: vec![2; 32],
                    chunk: 0,
                    values: two.clone(),
                },
            ],
            &clock(),
        )
        .unwrap();
    let store = reader.vectors().unwrap();
    let loaded = Arc::new(store.load(&key).unwrap());
    assert_eq!(loaded.dims, dims);
    let near = loaded.similarity(&two).unwrap();
    let exact: f32 = one.iter().zip(&two).map(|(a, b)| a * b).sum();
    assert!((near.of(&store, &[1; 32]).unwrap().unwrap() - exact).abs() < 1e-5);
    assert!((near.of(&store, &[2; 32]).unwrap().unwrap() - 1.0).abs() < 1e-5);
    assert!(exact < 0.9);
}

/// Every set brought from the file scores as one read from the store alone,
/// also where a text's best chunk is in the file and where it came later.
#[test]
fn the_search_file_follows_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/3/document/unit";
    let space = Space::from(key);
    let chunk = |hash: u8, chunk, values: &[f32]| Vector {
        text_hash: vec![hash; 32],
        chunk,
        values: unit(values),
    };
    let scores = |v: &Vectors, set: Arc<LoadedVectors>| {
        let near = set.similarity(&[1., 0., 0.]).unwrap();
        [1u8, 2, 3, 4, 5].map(|hash| near.of(v, &[hash; 32]).unwrap())
    };
    // Checks a start with the file alone, and gives what it ranks by.
    let started = |v: &Vectors, vectors: usize, revision: i64| {
        let set = bring(&archive, v, &space, None);
        assert_eq!(
            (set.vectors(), set.revision, set.dims),
            (vectors, revision, 3)
        );
        assert_eq!(
            scores(v, set.clone()),
            scores(v, Arc::new(v.load(&space).unwrap()))
        );
        set
    };
    let first = [
        chunk(1, 0, &[0.1, 1., 0.]),
        chunk(2, 0, &[1., 0.1, 0.]),
        chunk(3, 0, &[0., 0., 1.]),
    ];
    v.put(key, &first, &clock()).unwrap();
    let set = started(&v, 3, 3);
    let (file, length) = (
        inode(&archive),
        std::fs::metadata(search_file(&archive)).unwrap().len(),
    );
    started(&v, 3, 3);

    // Rows stored since are appended, by a daemon holding the earlier set
    // and by one that starts with the file.
    v.put(key, &[chunk(1, 1, &[1., 0., 0.])], &clock()).unwrap();
    let held = bring(&archive, &v, &space, Some(&set));
    assert_eq!(scores(&v, held), scores(&v, started(&v, 4, 4)));
    let later = [chunk(2, 1, &[0., 1., 0.]), chunk(4, 0, &[1., 1., 0.])];
    v.put(key, &later, &clock()).unwrap();
    let shown = scores(&v, started(&v, 6, 6));
    assert_eq!(inode(&archive), file);
    assert_eq!(
        std::fs::metadata(search_file(&archive)).unwrap().len(),
        length + 3 * (8 + 1 + 32 + 12 + 3)
    );
    let expected = [1., 1. / 1.01_f32.sqrt(), 0., 0.5_f32.sqrt()];
    for (score, expected) in shown.iter().zip(expected) {
        assert!((score.unwrap() - expected).abs() < 0.01, "{shown:?}");
    }
    assert_eq!(shown[4], None);
    // The set mapped before the appends reads as it did.
    assert_eq!(set.vectors(), 3);
    assert!(scores(&v, set)[0].unwrap() < 0.2);

    // A row changed in place is no append: a new file holds the new value.
    v.conn
        .execute(
            "UPDATE vectors.vector SET vector = x'00000000000000000000803f' WHERE text_hash = ?1",
            [[4u8; 32]],
        )
        .unwrap();
    raise_revision(&v.conn, key, 1).unwrap();
    assert_eq!(scores(&v, started(&v, 6, 7))[3], Some(0.));
    assert_ne!(inode(&archive), file);

    // The store is put back from an older copy: it holds less than the file
    // and at an earlier revision.
    v.conn
        .execute_batch(&format!(
            "DELETE FROM vectors.vector WHERE id > 3;
             UPDATE vectors.key_revision SET revision = 3 WHERE embedding_key = '{key}';"
        ))
        .unwrap();
    started(&v, 3, 3);
}

/// Without a file that can be read or written a query ranks the same, and
/// `vectors.db` is only read.
#[test]
fn a_missing_damaged_or_unwritable_search_file_still_answers() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/2/document/unit";
    let space = Space::from(key);
    v.put(key, &[vector(1, &[1., 0.]), vector(2, &[0., 1.])], &clock())
        .unwrap();
    let paid = |archive: &Archive| {
        let path = archive.paths.vectors_db();
        let log = path.with_file_name("vectors.db-wal");
        (std::fs::read(path).unwrap(), std::fs::read(log).ok())
    };
    let before = paid(&archive);
    let answers = |v: &Vectors, set: &Arc<LoadedVectors>| {
        let near = set.similarity(&[1., 0.]).unwrap();
        assert_eq!(
            [1, 2].map(|hash| near.of(v, &[hash; 32]).unwrap()),
            [Some(1.), Some(0.)]
        );
    };
    answers(&v, &bring(&archive, &v, &space, None));
    let file = search_file(&archive);
    let whole = std::fs::read(&file).unwrap();
    let mut foreign = whole.clone();
    foreign[8] ^= 1;
    let mut old = whole.clone();
    old[..8].copy_from_slice(b"PLGVEC01");
    let mut count = whole.clone();
    count[48] ^= 1;
    for damaged in [
        &whole[..whole.len() - 1],
        &whole[..50],
        b"",
        &foreign,
        &old,
        &count,
    ] {
        std::fs::write(&file, damaged).unwrap();
        answers(&v, &bring(&archive, &v, &space, None));
        assert_eq!(std::fs::read(&file).unwrap(), whole);
    }
    std::fs::remove_file(&file).unwrap();
    let held = bring(&archive, &v, &space, None);
    answers(&v, &held);
    assert_eq!(std::fs::read(&file).unwrap(), whole);
    assert_eq!(paid(&archive), before);

    // No directory can be made where a file stands: the records use
    // scratch, later ones too, until a file can be written again.
    let parent = file.parent().unwrap();
    std::fs::remove_dir_all(parent).unwrap();
    std::fs::write(parent, b"").unwrap();
    let first = bring(&archive, &v, &space, None);
    answers(&v, &first);
    assert_eq!(first.memory_bytes(), held.memory_bytes());
    assert_eq!(paid(&archive), before);
    v.put(key, &[vector(3, &[1., 0.])], &clock()).unwrap();
    for held in [&first, &held] {
        let set = bring(&archive, &v, &space, Some(held));
        assert_eq!(set.vectors(), 3);
        answers(&v, &set);
    }
    std::fs::remove_file(parent).unwrap();
    v.put(key, &[vector(4, &[1., 0.])], &clock()).unwrap();
    let written = bring(&archive, &v, &space, Some(&first));
    assert_eq!(written.vectors(), 4);
    assert!(file.exists());
    answers(&v, &bring(&archive, &v, &space, None));
}

/// A read of `vectors.db` that ends part way, as a deadline ends one, leaves
/// the file with the set it held, for an append and for a whole build.
#[test]
fn an_interrupted_build_leaves_the_previous_search_file() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/2/document/unit";
    let space = Space::from(key);
    v.put(key, &[vector(1, &[1., 0.])], &clock()).unwrap();
    bring(&archive, &v, &space, None);
    let file = inode(&archive);
    // `damage` leaves a row that cannot be read after one that can.
    let interrupted = |v: &Vectors, damage: &str, mend: &str| {
        v.conn.execute_batch(damage).unwrap();
        let built = SearchFile::of(&archive, &v.archive_id().unwrap(), &space).bring(v, None);
        assert!(built.is_err());
        // `inode` also checks that no part of a new file is left.
        assert_eq!(inode(&archive), file);
        v.conn.execute_batch(mend).unwrap();
    };
    v.put(key, &[vector(2, &[0., 1.])], &clock()).unwrap();
    interrupted(
        &v,
        "INSERT INTO vectors.vector(text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at)
         VALUES (x'09', 'local/test/2/document/unit', 0, 6000, 3, zeroblob(12), 0)",
        "DELETE FROM vectors.vector WHERE text_hash = x'09'",
    );
    // The next start appends to the set the file still holds.
    let set = bring(&archive, &v, &space, None);
    assert_eq!((set.vectors(), set.revision), (2, 2));
    assert_eq!(inode(&archive), file);

    let before = std::fs::read(search_file(&archive)).unwrap();
    v.fail(key, &[3; 32], "refused", &clock()).unwrap();
    v.put(key, &[vector(4, &[1., 0.])], &clock()).unwrap();
    // The new row is no whole change, so every row is read, and the second
    // does not have the first one's length.
    interrupted(
        &v,
        "UPDATE vectors.vector SET dims = 3, vector = zeroblob(12) WHERE id = 1",
        "UPDATE vectors.vector SET dims = 2, vector = x'0000803f00000000' WHERE id = 1",
    );
    let after = std::fs::read(search_file(&archive)).unwrap();
    assert_eq!(after[..before.len()], before);
    let set = bring(&archive, &v, &space, None);
    assert_eq!((set.vectors(), set.revision), (3, 4));
    assert_ne!(inode(&archive), file);
    let near = set.similarity(&[1., 0.]).unwrap();
    assert_eq!(
        [1, 2, 3, 4].map(|hash| near.of(&v, &[hash; 32]).unwrap()),
        [Some(1.), Some(0.), None, Some(1.)]
    );
}

#[test]
fn a_provider_call_counts_its_free_tokens_once_and_costs_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let (_archive, _lock, mut v) = store(dir.path());
    let day = |day: i8| {
        polylogue_model::WallClock::fixed(
            jiff::civil::date(2026, 3, day)
                .to_zoned(jiff::tz::TimeZone::UTC)
                .unwrap()
                .timestamp(),
        )
    };
    let march = day(1).now_ms();
    let call = |model: &str, tokens: u64, reported: bool| ProviderCall {
        provider: "voyage".into(),
        model: model.into(),
        query: false,
        inputs: 1,
        tokens,
        reported,
        // 100 free tokens, then $0.02 a million tokens.
        free_allowance: 100,
        pico_usd_per_token: 20_000,
    };
    // A request is stored with what it bought, in one transaction.
    v.put_bought(
        "voyage/lite/2/document/unit",
        &[vector(1, &[1., 0.])],
        Some(&call("lite", 60, true)),
        &day(2),
    )
    .unwrap();
    v.record_call(&call("lite", 60, false), &day(3)).unwrap();
    v.put_bought_query_vector(
        "voyage/large/2/query/unit",
        "river",
        &[1., 0.],
        Some(&call("large", 7, true)),
        &day(4),
    )
    .unwrap();
    assert_eq!(
        v.sent(march).unwrap(),
        [
            ModelSent {
                provider: "voyage".into(),
                model: "large".into(),
                tokens: 7,
                free_tokens: 7,
                month_calls: 1,
                month_tokens: 7,
                month_cost_nusd: 0,
            },
            // 60 free, then 40 free and 20 at 20 nano-dollars each.
            ModelSent {
                provider: "voyage".into(),
                model: "lite".into(),
                tokens: 120,
                free_tokens: 100,
                month_calls: 2,
                month_tokens: 120,
                month_cost_nusd: 400,
            },
        ]
    );
    // The next month counts nothing of this one, and the tokens sent stay.
    let april = march + 31 * 86_400_000;
    let later = v.sent(april).unwrap();
    assert_eq!(
        later
            .iter()
            .map(|sent| (sent.tokens, sent.month_calls, sent.month_cost_nusd))
            .collect::<Vec<_>>(),
        [(7, 0, 0), (120, 0, 0)]
    );
    // A put that conflicts with a stored vector stores neither it nor its call.
    assert!(
        v.put_bought(
            "voyage/lite/2/document/unit",
            &[vector(1, &[0., 1.])],
            Some(&call("lite", 5, true)),
            &day(5),
        )
        .is_err()
    );
    assert_eq!(v.sent(march).unwrap()[1].tokens, 120);
}

#[test]
fn provider_totals_follow_committed_calls_across_handles_without_rescanning_history() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, writer) = store(dir.path());
    writer
        .conn
        .execute_batch(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<10000)
             INSERT INTO vectors.provider_call
             SELECT x, 'test', x, -1, 'synthetic', 'small', 'document', 1, 1, 1, 1, 0 FROM n;",
        )
        .unwrap();
    let old = Vectors::snapshot(&archive, 256).unwrap();
    assert_eq!(old.sent(0).unwrap()[0].tokens, 10000);

    // An independent writer commits between the account read and the
    // purchase. Only two of the next five tokens can still be free.
    let call = ProviderCall {
        provider: "synthetic".into(),
        model: "small".into(),
        query: true,
        inputs: 1,
        tokens: 5,
        reported: true,
        free_allowance: 10007,
        pico_usd_per_token: 20000,
    };
    let other = Vectors::writer(&archive, 256).unwrap();
    other.record_call(&call, &clock()).unwrap();
    // Even a small fraction of the history would exceed this work bound.
    let sent = |v: &Vectors| {
        let (sent, steps) = crate::fixture::steps(&v.conn, |_| v.sent(0).unwrap());
        assert!(steps < 2_000, "{steps} steps");
        sent
    };
    let (recorded, steps) =
        crate::fixture::steps(&writer.conn, |_| writer.record_call(&call, &clock()));
    recorded.unwrap();
    assert!(steps < 2_000, "{steps} steps");
    let latest = Vectors::snapshot(&archive, 256).unwrap();
    let expected = ModelSent {
        provider: "synthetic".into(),
        model: "small".into(),
        tokens: 10010,
        free_tokens: 10007,
        month_calls: 2,
        month_tokens: 10,
        month_cost_nusd: 60,
    };
    assert_eq!(sent(&latest), std::slice::from_ref(&expected));
    assert_eq!(old.sent(0).unwrap()[0].tokens, 10000);
    assert_eq!(sent(&writer), std::slice::from_ref(&expected));
    // A cold read after reopening derives the same totals from the archive.
    drop((latest, old, other, writer, archive, _lock));
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let cold = Vectors::snapshot(&archive, 256).unwrap();
    assert_eq!(cold.sent(0).unwrap(), [expected]);
}

#[test]
fn a_large_page_checks_only_its_own_refusals_and_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let (_archive, _lock, mut v) = store(dir.path());
    let key = "synthetic/small/2/document/unit";
    v.conn.execute_batch(
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<10000)
         INSERT INTO vectors.vector_failure
         SELECT CAST(printf('%032d',x) AS BLOB), 'synthetic/small/2/document/unit', 'refused', 0 FROM n;",
    ).unwrap();
    v.fail(key, &[1; 32], "refused", &clock()).unwrap();
    v.put(key, &[vector(2, &[1., 0.])], &clock()).unwrap();
    let (rejected, steps) =
        crate::fixture::steps(&v.conn, |_| v.rejected(key, &[&[1; 32], &[2; 32]]).unwrap());
    assert_eq!(rejected, HashSet::from([vec![1; 32]]));
    assert!(steps < 2_000, "{steps} steps");
    let mut hashes: Vec<&[u8]> = vec![&[0; 32]; 1024];
    hashes.extend([&[1u8; 32][..], &[2u8; 32][..]]);
    assert_eq!(
        v.rejected(key, &hashes).unwrap(),
        HashSet::from([vec![1; 32]])
    );
    assert_eq!(
        v.stored_chunks(key, &hashes).unwrap(),
        HashMap::from([(vec![2; 32], HashSet::from([0]))])
    );
}

#[test]
fn a_failed_charge_count_never_publishes_partial_totals() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, writer) = store(dir.path());
    writer
        .conn
        .execute_batch(
            "INSERT INTO vectors.provider_call VALUES
            (1, 'test', 1, 0, 'a', 'small', 'query', 1, 9223372036854775807, 1, 0, 0),
            (2, 'test', 2, 0, 'b', 'small', 'query', 1, 2, 1, 0, 0);",
        )
        .unwrap();
    let old = Vectors::snapshot(&archive, 256).unwrap();
    let before = old.sent(0).unwrap();
    assert_eq!((before[0].tokens, before[1].tokens), (i64::MAX, 2));
    writer
        .conn
        .execute_batch(
            "INSERT INTO vectors.provider_call VALUES
            (3, 'test', 3, 0, 'b', 'small', 'query', 1, 2, 1, 0, 0),
            (4, 'test', 4, 0, 'a', 'small', 'query', 1, 1, 1, 0, 0);",
        )
        .unwrap();
    for _ in 0..2 {
        assert!(writer.sent(0).unwrap_err().to_string().contains("overflow"));
        assert_eq!(old.sent(0).unwrap(), before);
    }
}
