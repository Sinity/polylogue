//! Output search after mutations against a clean index of the surviving texts.
use super::*;
use proptest::prelude::*;
use rusqlite::Connection;

mod growth;

const WORDS: &[&str] = &[
    "amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "harbor", "Łódź", "straße",
    "ambient", "cedars",
];

/// Index all texts, then remove the suffix to exercise live BM25 totals.
fn index(texts: &[String], removed: &[String]) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    let write = |n: usize, text: Option<&String>| {
        crate::text_rows::write_entries(
            &conn,
            crate::search::files::OUTPUT,
            [(
                n as i64 + 1,
                text.map(|text| polylogue_model::text::fold(text))
                    .as_deref(),
            )],
        )
        .unwrap();
    };
    for (n, text) in texts.iter().chain(removed).enumerate() {
        write(n, Some(text));
    }
    for n in texts.len()..texts.len() + removed.len() {
        write(n, None);
    }
    conn
}

#[test]
fn nested_output_alternatives_count_every_matching_phrase() {
    let texts = [
        "Łódź ΟΔΟΣ delta naïve".into(),
        "e\u{301}tude delta ΟΔΟΣ delta".into(),
        "amber amber amber amber".into(),
        "amber étude x y".into(),
    ];
    for removed in [vec![], vec!["amber".into()]] {
        let conn = index(&texts, &removed);
        // All four live outputs have equal length. Each matched word
        // occurs in two, so all IDFs floor to 1e-6.
        // Two delta hits contribute 1.375, étude contributes one more.
        let flat = ranked(&conn, r#""delta" AND "étude""#, None);
        assert_eq!(flat, [(2, -2.375e-6)]);
        for other in ["zzz", "Lódź naïve"] {
            let nested = format!(r#""amber" OR ("delta" AND ("étude" OR "{other}"))"#);
            let result = ranked(&conn, &nested, None);
            // Dropping étude would let four repetitions of amber win
            // the excerpt instead of the two delta hits and étude.
            assert_eq!(
                result.first(),
                flat.first(),
                "{} {nested} {removed:?}",
                rusqlite::version()
            );
        }
    }
}

#[test]
fn publishing_mixed_output_changes_counts_only_the_final_entries() {
    let conn = index(&["amber birch".into(), "cedar".into()], &[]);
    let file = crate::search::files::OUTPUT;
    crate::text_rows::write_entries(
        &conn,
        file,
        [
            (1, Some("delta")),
            (2, None),
            (3, Some("ember fjord")),
            (1, Some("grove harbor birch")),
        ],
    )
    .unwrap();
    let totals: (i64, i64) = conn
        .query_row(
            &format!("SELECT entries,tokens FROM {file}.search_file"),
            [],
            |r| <(_, _)>::try_from(r),
        )
        .unwrap();
    assert_eq!(totals, (2, 5));
    assert!(ranked(&conn, "delta", None).is_empty());
    assert_eq!(ranked(&conn, "grove", None)[0].0, 1);
}

fn ranked(conn: &Connection, expression: &str, limit: Option<i64>) -> Vec<(i64, f64)> {
    let limit = limit.map(|limit| limit.to_string());
    conn.prepare(&format!(
        "SELECT text_id, rank FROM ({}) ORDER BY rank, text_id",
        ranked_texts("?1", expression, None, limit.as_deref())
    ))
    .unwrap()
    .query_map([expression], |row| Ok((row.get(0)?, row.get(1)?)))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

/// Probe every other text by key. The scope limits membership, while
/// phrase weights and average length still refer to the full population.
fn scoped(conn: &Connection, expression: &str) -> Vec<(i64, f64)> {
    let hits = ranked_texts("?1", expression, Some("eligible"), None);
    conn.prepare(&format!(
        "WITH eligible AS (SELECT rowid AS text_id FROM output.output_fts WHERE rowid % 2 = 1)
         SELECT * FROM ({hits}) ORDER BY rank, text_id"
    ))
    .unwrap()
    .query_map([expression], |r| Ok((r.get(0)?, r.get(1)?)))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

/// FTS5's own ranking over one plain table of the same texts: the
/// independent oracle.
fn one_table(texts: &[String], expression: &str) -> Vec<(i64, f64)> {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE VIRTUAL TABLE t USING fts5(body, content='', contentless_delete=1,
                                           tokenize='unicode61 remove_diacritics 2')",
    )
    .unwrap();
    for (n, text) in texts.iter().enumerate() {
        conn.execute(
            "INSERT INTO t(rowid, body) VALUES (?1, ?2)",
            rusqlite::params![n as i64 + 1, polylogue_model::text::fold(text)],
        )
        .unwrap();
    }
    conn.prepare("SELECT rowid, bm25(t) FROM t WHERE t MATCH ?1 ORDER BY bm25(t), rowid")
        .unwrap()
        .query_map([expression], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn texts() -> impl Strategy<Value = Vec<String>> {
    prop::collection::vec(
        prop::collection::vec(prop::sample::select(WORDS), 0..12).prop_map(|words| words.join(" ")),
        1..40,
    )
}

/// An FTS5 expression as the query compiler writes one: phrases, prefixes,
/// and terms joined by AND, OR or NOT.
fn expression() -> impl Strategy<Value = String> {
    let term = (
        prop::collection::vec(prop::sample::select(WORDS), 1..3),
        any::<bool>(),
    )
        .prop_map(|(words, prefix)| {
            let mut text = words.join(" ");
            if prefix {
                text.truncate(text.char_indices().nth(3).map_or(text.len(), |(at, _)| at));
                text.push('*');
            }
            polylogue_model::text::fts_phrase(&text).expect("a word")
        });
    (
        prop::collection::vec(term, 1..4),
        prop::sample::select(&[" AND ", " OR ", " NOT "][..]),
    )
        .prop_map(|(terms, join)| terms.join(join))
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

    #[test]
    fn ranks_after_deletion_equal_a_clean_index(
        texts in texts(),
        removed in prop::collection::vec(
            prop::collection::vec(prop::sample::select(WORDS), 0..12).prop_map(|words| words.join(" ")),
            0..8,
        ),
        expression in expression(),
        limit in 1i64..8,
    ) {
        let conn = index(&texts, &removed);
        let expected = ranked(&conn, &expression, None);
        let best = ranked(&conn, &expression, Some(limit));
        let scoped = scoped(&conn, &expression);
        let odd = expected.iter().copied().filter(|(id, _)| id % 2 == 1).collect::<Vec<_>>();
        prop_assert_eq!(scoped, odd);
        prop_assert_eq!(&best[..], &expected[..best.len()]);
        // Equal to FTS5's own ranking over one table of the texts that
        // remain, written once.
        let oracle = one_table(&texts, &expression);
        prop_assert_eq!(
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            oracle.iter().map(|(id, _)| *id).collect::<Vec<_>>()
        );
        for ((_, rank), (_, own)) in expected.iter().zip(&oracle) {
            prop_assert!((rank - own).abs() <= 1e-12 * own.abs().max(1.0), "{} vs {}", rank, own);
        }
    }
}

#[test]
fn an_output_prefix_can_skip_lengths_only_after_stronger_hits_fill_it() {
    let texts = (0..4096)
        .map(|i| match i {
            40..=149 => "amber amber amber".to_owned(),
            4080.. => "amber amber amber amber".to_owned(),
            // The frequency alone cannot rule out these repeated hits.
            _ => format!("{}amber amber amber", "birch ".repeat(i % 36)),
        })
        .collect::<Vec<_>>();
    let conn = index(&texts, &["amber amber".into()]);
    let all = ranked(&conn, "amber", None);
    for expression in ["amber", "amb*", r#""amber amber""#] {
        let exact = ranked(&conn, expression, None);
        for n in [1, 101, 102, 126, 127, 4096, 8193] {
            assert_eq!(
                ranked(&conn, expression, Some(n)),
                &exact[..exact.len().min(n as usize)]
            );
        }
    }
    let costs = |sql: String| {
        let start = std::time::Instant::now();
        let (found, steps) = crate::fixture::steps(&conn, |_| {
            conn.prepare(&sql)
                .unwrap()
                .query_map(["amber"], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)?))
                })
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
        });
        assert_eq!(found, &all[..102]);
        eprintln!("Output prefix {steps} steps {:?}", start.elapsed());
        steps
    };
    let direct = costs(format!(
        "{} ORDER BY rank,text_id LIMIT 102",
        ranked_texts("?1", "amber", None, None)
    ));
    let bounded = costs(ranked_texts("?1", "amber", None, Some("102")));
    assert!(bounded < direct, "{bounded} vs {direct}");
}
