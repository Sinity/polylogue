//! The space several keys form, the compact search form and its file, and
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

const SERIES: &str = "voyage/voyage-4*/{dims}/document/unit";

fn series() -> Vec<String> {
    ["voyage-4-large", "voyage-4", "voyage-4-lite"]
        .map(|model| format!("voyage/{model}/"))
        .to_vec()
}

#[test]
fn the_keys_of_one_space_rank_together_and_a_new_key_joins_them() {
    let dir = tempfile::tempdir().unwrap();
    let (_archive, _lock, mut v) = store(dir.path());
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
    let loaded = Arc::new(v.load(&space).unwrap());
    assert_eq!((loaded.vectors(), loaded.revision), (2, 2));
    let near = loaded.similarity(&[1., 0.]).unwrap();
    assert_eq!(
        [near.of(&[1; 32]), near.of(&[2; 32]), near.of(&[3; 32])],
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
    let extended = Arc::new(v.bring(&loaded.in_space(&grown)).unwrap());
    assert_eq!(
        (extended.vectors(), extended.rows_read, extended.revision),
        (3, 1, 3)
    );
    let score = extended
        .similarity(&[1., 0.])
        .unwrap()
        .of(&[5; 32])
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

#[test]
fn a_snapshot_older_than_a_set_sees_its_first_records() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/2/document/unit";
    v.put(key, &[vector(1, &[1., 0.])], &clock()).unwrap();
    let older = Vectors::snapshot(&archive, 256).unwrap();
    assert_eq!(older.revision(key).unwrap(), 1);
    v.put(key, &[vector(2, &[0., 1.]), vector(3, &[1., 0.])], &clock())
        .unwrap();
    let newest = v.load(key).unwrap();
    assert_eq!(newest.vectors(), 3);
    let part = Arc::new(older.bring(&newest).unwrap());
    assert_eq!((part.vectors(), part.revision, part.rows_read), (1, 1, 0));
    let near = part.similarity(&[1., 0.]).unwrap();
    assert_eq!([near.of(&[1; 32]), near.of(&[3; 32])], [Some(1.), None]);
    // A part is never extended in place: the newer snapshot reads its own.
    let again = v.bring(&part).unwrap();
    assert_eq!((again.vectors(), again.rows_read), (3, 3));
}

#[test]
fn only_the_first_values_are_scanned_and_the_rescore_reads_them_all() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    texts(&archive, &[&[1; 32], &[2; 32]]);
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let dims = SEARCH_DIMS + 2;
    let key = format!("local/test/{dims}/document/unit");
    // Two vectors alike in their first values; the last two tell them apart.
    let with_tail = |tail: [f32; 2]| {
        let mut values = vec![0.02; SEARCH_DIMS];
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
    assert_eq!((loaded.dims, loaded.search_dims()), (dims, SEARCH_DIMS));
    let near = loaded.similarity(&two).unwrap();
    let (first, second) = (near.of(&[1; 32]).unwrap(), near.of(&[2; 32]).unwrap());
    assert!((first - second).abs() < 1e-3, "{first} and {second} tie");
    assert!((second - 1.0).abs() < 0.02, "{second}");
    near.rescore(&store).unwrap();
    let exact: f32 = one.iter().zip(&two).map(|(a, b)| a * b).sum();
    assert!((near.of(&[1; 32]).unwrap() - exact).abs() < 1e-5);
    assert!((near.of(&[2; 32]).unwrap() - 1.0).abs() < 1e-5);
    assert!(exact < 0.9);
}

#[test]
fn the_search_file_follows_the_store_and_a_torn_or_foreign_one_reads_as_absent() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/3/document/unit";
    let space = Space::from(key);
    let id = v.archive_id().unwrap();
    let mut file = SearchFile::of(&archive, &id, &space);
    assert!(file.read(&space).unwrap().is_none());
    v.put(
        key,
        &[
            vector(1, &[1., 0., 0.]),
            vector(2, &[0., 1., 0.]),
            Vector {
                text_hash: vec![2; 32],
                chunk: 1,
                values: unit(&[0.9, 0.1, 0.0]),
            },
        ],
        &clock(),
    )
    .unwrap();
    let loaded = v.load(&space).unwrap();
    file.save(&loaded).unwrap();
    let path = archive.paths.index_dir().join("vectors");
    let name = std::fs::read_dir(&path)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let length = || std::fs::metadata(&name).unwrap().len();
    let first = length();

    // Another handle reads what the store held, without reading the store.
    let scores = |set: LoadedVectors| {
        let near = Arc::new(set).similarity(&unit(&[1.0, 0.05, 0.0])).unwrap();
        [1u8, 2, 3].map(|hash| near.of(&[hash; 32]))
    };
    let mut reopened = SearchFile::of(&archive, &id, &space);
    let read = reopened.read(&space).unwrap().unwrap();
    assert_eq!(
        (read.vectors(), read.revision, read.dims, read.rows_read),
        (3, 3, 3, 0)
    );
    assert_eq!(scores(read.clone()), scores(loaded));

    // Rows stored since are read from the store and appended to the file.
    v.put(key, &[vector(3, &[0., 0., 1.])], &clock()).unwrap();
    let extended = v.bring(&read).unwrap();
    assert_eq!((extended.vectors(), extended.rows_read), (4, 1));
    reopened.save(&extended).unwrap();
    assert_eq!(length(), first + (first - 104) / 3);
    let mut third = SearchFile::of(&archive, &id, &space);
    let read = third.read(&space).unwrap().unwrap();
    assert_eq!((read.vectors(), read.revision), (4, 4));
    assert_eq!(scores(read.clone()), scores(extended));

    // A store whose rows changed in place is a different set: the file is
    // written whole again and holds the new value.
    v.conn
        .execute(
            "UPDATE vectors.vector SET vector = ?1 WHERE text_hash = ?2",
            params![
                [0f32, 0., 1.]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
                [1u8; 32]
            ],
        )
        .unwrap();
    raise_revision(&v.conn, key, 1).unwrap();
    let replaced = v.bring(&read).unwrap();
    assert_eq!((replaced.vectors(), replaced.rows_read), (4, 4));
    third.save(&replaced).unwrap();
    let read = SearchFile::of(&archive, &id, &space)
        .read(&space)
        .unwrap()
        .unwrap();
    let near = Arc::new(read).similarity(&[0., 0., 1.]).unwrap();
    assert_eq!(near.of(&[1; 32]), Some(1.));

    // The store is put back from an older copy: it holds less than the
    // file and at an earlier revision. The file is written again from it.
    v.conn
        .execute_batch(&format!(
            "DELETE FROM vectors.vector WHERE text_hash = x'{}';
             UPDATE vectors.key_revision SET revision = 2 WHERE embedding_key = '{key}';",
            "03".repeat(32)
        ))
        .unwrap();
    let mut stale = SearchFile::of(&archive, &id, &space);
    let held = stale.read(&space).unwrap().unwrap();
    assert_eq!((held.vectors(), held.revision), (4, 5));
    let replaced = v.bring(&held).unwrap();
    assert_eq!((replaced.vectors(), replaced.revision), (3, 2));
    stale.save(&replaced).unwrap();
    let read = SearchFile::of(&archive, &id, &space)
        .read(&space)
        .unwrap()
        .unwrap();
    assert_eq!((read.vectors(), read.revision), (3, 2));

    // A file of another archive, and one cut short, are no file.
    assert!(
        SearchFile::of(&archive, "another archive", &space)
            .read(&space)
            .unwrap()
            .is_none()
    );
    let whole = std::fs::read(&name).unwrap();
    std::fs::write(&name, &whole[..whole.len() - 1]).unwrap();
    assert!(
        SearchFile::of(&archive, &id, &space)
            .read(&space)
            .unwrap()
            .is_none()
    );
    // The next save writes it whole.
    let mut rewritten = SearchFile::of(&archive, &id, &space);
    assert!(rewritten.read(&space).unwrap().is_none());
    rewritten.save(&replaced).unwrap();
    assert_eq!(std::fs::read(&name).unwrap(), whole);
}

/// A set mapped from the search file and extended by later rows scores as
/// one read from the store alone, also where a text's best chunk is in the
/// file and where it came later.
#[test]
fn a_mapped_set_extended_from_the_store_scores_as_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock, mut v) = store(dir.path());
    let key = "local/test/3/document/unit";
    let space = Space::from(key);
    let id = v.archive_id().unwrap();
    let chunk = |hash: u8, chunk, values: &[f32]| Vector {
        text_hash: vec![hash; 32],
        chunk,
        values: unit(values),
    };
    let first = [
        chunk(1, 0, &[0.1, 1., 0.]),
        chunk(2, 0, &[1., 0.1, 0.]),
        chunk(3, 0, &[0., 0., 1.]),
    ];
    v.put(key, &first, &clock()).unwrap();
    SearchFile::of(&archive, &id, &space)
        .save(&v.load(&space).unwrap())
        .unwrap();
    let later = [
        chunk(1, 1, &[1., 0., 0.]),
        chunk(2, 1, &[0., 1., 0.]),
        chunk(4, 0, &[1., 1., 0.]),
    ];
    v.put(key, &later, &clock()).unwrap();

    let mapped = SearchFile::of(&archive, &id, &space)
        .read(&space)
        .unwrap()
        .unwrap();
    let extended = v.bring(&mapped).unwrap();
    assert_eq!((extended.vectors(), extended.rows_read), (6, 3));
    let scores = |set: LoadedVectors| {
        let near = Arc::new(set).similarity(&[1., 0., 0.]).unwrap();
        [1u8, 2, 3, 4, 5].map(|hash| near.of(&[hash; 32]))
    };
    let shown = scores(extended);
    assert_eq!(shown, scores(v.load(&space).unwrap()));
    for (score, expected) in shown.into_iter().zip([
        Some(1.),
        Some(1. / 1.01_f32.sqrt()),
        Some(0.),
        Some(0.5_f32.sqrt()),
        None,
    ]) {
        match (score, expected) {
            (Some(score), Some(expected)) => assert!((score - expected).abs() < 0.01),
            other => assert_eq!(other, (None, None)),
        }
    }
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
             SELECT x, -1, 'synthetic', 'small', 'document', 1, 1, 1, 1, 0 FROM n;",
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
            (1, 0, 'a', 'small', 'query', 1, 9223372036854775807, 1, 0, 0),
            (2, 0, 'b', 'small', 'query', 1, 2, 1, 0, 0);",
        )
        .unwrap();
    let old = Vectors::snapshot(&archive, 256).unwrap();
    let before = old.sent(0).unwrap();
    assert_eq!((before[0].tokens, before[1].tokens), (i64::MAX, 2));
    writer
        .conn
        .execute_batch(
            "INSERT INTO vectors.provider_call VALUES
            (3, 0, 'b', 'small', 'query', 1, 2, 1, 0, 0),
            (4, 0, 'a', 'small', 'query', 1, 1, 1, 0, 0);",
        )
        .unwrap();
    for _ in 0..2 {
        assert!(writer.sent(0).unwrap_err().to_string().contains("overflow"));
        assert_eq!(old.sent(0).unwrap(), before);
    }
}
