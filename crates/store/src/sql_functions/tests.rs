use super::*;

fn random_value(conn: &Connection, key: &str, seed: &str) -> i64 {
    conn.query_row("SELECT pl_random(?1, ?2)", [key, seed], |r| r.get(0))
        .unwrap()
}

#[test]
fn seeded_random_values_repeat_across_calls_and_connections() {
    let first = Connection::open_in_memory().unwrap();
    let second = Connection::open_in_memory().unwrap();
    register(&first).unwrap();
    register(&second).unwrap();
    for key in ["", "session:abc", "é😀", "9007199254740993"] {
        for seed in ["0", "7", "18446744073709551615"] {
            let value = random_value(&first, key, seed);
            assert_eq!(value, random_value(&first, key, seed));
            assert_eq!(value, random_value(&second, key, seed));
        }
    }
}

#[test]
fn seeded_random_keeps_opaque_key_spellings_and_large_integer_ids_distinct() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    let keys = [
        "1",
        "01",
        "1.0",
        "1e0",
        "+1",
        "9007199254740992",
        "9007199254740993",
        "9223372036854775807",
        "9223372036854775808",
        "18446744073709551615",
        "18446744073709551616",
        "session:1",
        "session:1\0suffix",
    ];
    let values: std::collections::BTreeSet<_> = keys
        .iter()
        .map(|key| random_value(&conn, key, "7"))
        .collect();
    assert_eq!(values.len(), keys.len());
}

#[test]
fn seeded_random_numeric_row_keys_use_the_same_decimal_text_identity() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    for key in [i64::MIN, -1, 0, 1, 9007199254740993, i64::MAX] {
        let numeric: i64 = conn
            .query_row(
                "SELECT pl_random(CAST(?1 AS TEXT), '18446744073709551615')",
                [key],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            numeric,
            random_value(&conn, &key.to_string(), "18446744073709551615")
        );
    }
}

#[test]
fn seeded_random_order_depends_on_seed_and_keys_instead_of_insertion_order() {
    let keys: Vec<_> = (0..32).map(|n| format!("session:{n:02}")).collect();
    let make_conn = |reverse: bool| {
        let conn = Connection::open_in_memory().unwrap();
        register(&conn).unwrap();
        conn.execute_batch("CREATE TABLE item(key TEXT NOT NULL)")
            .unwrap();
        for n in 0..keys.len() {
            let n = if reverse { keys.len() - 1 - n } else { n };
            conn.execute("INSERT INTO item(key) VALUES (?1)", [&keys[n]])
                .unwrap();
        }
        conn
    };
    let order = |conn: &Connection, seed: &str| {
        conn.prepare("SELECT key FROM item ORDER BY pl_random(key, ?1), key")
            .unwrap()
            .query_map([seed], |r| r.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    };
    let forward = make_conn(false);
    let reverse = make_conn(true);
    let first = order(&forward, "7");
    let changed = order(&forward, "8");
    assert_eq!(first, order(&forward, "7"));
    assert_eq!(first, order(&reverse, "7"));
    assert_eq!(changed, order(&reverse, "8"));
    assert_ne!(first, changed);
    assert_ne!(first, keys);
    assert_ne!(changed, keys);
}

#[test]
fn seeded_random_refuses_seeds_outside_unsigned_decimal_range() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    for seed in ["", "-1", "1.5", "18446744073709551616", "seed"] {
        assert!(
            conn.query_row("SELECT pl_random('session:1', ?1)", [seed], |r| {
                r.get::<_, Option<i64>>(0)
            })
            .is_err(),
            "seed {seed:?}"
        );
    }
}

#[test]
fn functions_read_compressed_text_and_percentiles() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    let packed = zstd::bulk::compress("Łódź café".as_bytes(), 3).unwrap();
    let (text, key): (String, String) = conn
        .query_row("SELECT pl_text(?1), pl_key(pl_text(?1))", [&packed], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(text, "Łódź café");
    assert_eq!(key, "lodz cafe");
    let (p90, p50, empty): (f64, f64, Option<f64>) = conn
        .query_row(
            "SELECT (SELECT pl_percentile(column1, 90) FROM (VALUES (1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(NULL))),
                    (SELECT pl_percentile(column1, 50) FROM (VALUES (3),(1),(2))),
                    (SELECT pl_percentile(column1, 50) FROM (VALUES (NULL)))",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap();
    assert_eq!((p90, p50, empty), (9.0, 2.0, None));
}

/// Nearest rank is the exact integer `ceil(p * n / 100)`: a float product
/// such as 0.07 * 100 = 7.000000000000001 must not round up a rank.
#[test]
fn percentiles_take_the_exact_nearest_rank() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    conn.execute_batch("CREATE TABLE v(x INTEGER)").unwrap();
    for n in 1..=100_i64 {
        conn.execute("INSERT INTO v VALUES (?1)", [n]).unwrap();
        for p in 0..=100_i64 {
            let rank = ((p * n) as u64).div_ceil(100).max(1) as i64;
            let (float, integer): (f64, i64) = conn
                .query_row(
                    "SELECT pl_percentile(x, ?1), pl_integer_percentile(x, ?1) FROM v",
                    [p],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert_eq!((float, integer), (rank as f64, rank), "p{p} of {n} rows");
        }
    }
}

/// A fractional percentile is a percentile, not an error: p7.5 of 40
/// rows is rank 3, and of 10 rows rank 1.
#[test]
fn a_fractional_percentile_takes_its_nearest_rank() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    conn.execute_batch("CREATE TABLE v(x INTEGER)").unwrap();
    for n in 1..=40_i64 {
        conn.execute("INSERT INTO v VALUES (?1)", [n]).unwrap();
        let (float, integer): (f64, i64) = conn
            .query_row(
                "SELECT pl_percentile(x, 7.5), pl_integer_percentile(x, 7.5) FROM v",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        let rank = ((75 * n) as u64).div_ceil(1000).max(1) as i64;
        assert_eq!((float, integer), (rank as f64, rank), "p7.5 of {n} rows");
    }
}

/// A percentile outside 0 to 100 is refused, as the shared language's
/// nearest rank refuses it; it is never clamped to the nearest end.
#[test]
fn a_percentile_outside_zero_to_one_hundred_is_refused() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    conn.execute_batch("CREATE TABLE v(x INTEGER); INSERT INTO v VALUES (1), (2)")
        .unwrap();
    for p in ["101", "-1", "100.5", "-0.5"] {
        for function in ["pl_percentile", "pl_integer_percentile"] {
            let result = conn.query_row(&format!("SELECT {function}(x, {p}) FROM v"), [], |r| {
                r.get::<_, Option<f64>>(0)
            });
            assert!(result.is_err(), "{function}(x, {p}) answered {result:?}");
        }
    }
}

mod calendar;

mod numeric;

mod references;

#[test]
fn glob_patterns_keep_case_unicode_and_sql_pattern_characters_literal() {
    let conn = Connection::open_in_memory().unwrap();
    register(&conn).unwrap();
    for (text, pattern, expected) in [
        ("terminal.start", "terminal.*", true),
        ("Terminal.start", "terminal.*", false),
        ("Żółć/😀/end", "Ż*😀*end", true),
        ("żółć/😀/end", "Ż*😀*end", false),
        ("a%b_c\\d", "*%*_c\\d", true),
        ("axbyc\\d", "*%*_c\\d", false),
        ("abc", "a**c", true),
        ("abc", "a*b*c*d", false),
        ("", "*", true),
        ("", "", true),
    ] {
        let actual: bool = conn
            .query_row("SELECT pl_glob(?1,?2)", [text, pattern], |row| row.get(0))
            .unwrap();
        assert_eq!(actual, expected, "{text:?} {pattern:?}");
    }
    for (text, pattern) in [(None, Some("*")), (Some("text"), None), (None, None)] {
        let value: Option<bool> = conn
            .query_row(
                "SELECT pl_glob(?1,?2)",
                rusqlite::params![text, pattern],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(value, None);
    }
}

#[test]
fn command_substrings_keep_unicode_lowercase_and_sql_nulls() {
    let c = Connection::open_in_memory().unwrap();
    register(&c).unwrap();
    for text in [
        None,
        Some(""),
        Some("git status"),
        Some("GIT STATUS"),
        Some("x\0Git STatUs"),
        Some("ΔΟΣ"),
        Some("ΔΟΣΧ"),
        Some("İK"),
        Some("café"),
    ] {
        for needle in [
            "",
            "it",
            "git status",
            "s",
            "οσ",
            "ος",
            "k",
            "i\u{307}",
            "cafe",
            "café",
            "\0git",
        ] {
            let got = c
                .query_row(
                    "SELECT pl_contains_lower(?1,?2)",
                    rusqlite::params![text, needle],
                    |r| r.get::<_, Option<bool>>(0),
                )
                .unwrap();
            assert_eq!(
                got,
                text.map(|s| s.to_lowercase().contains(needle)),
                "{text:?} {needle:?}"
            );
        }
    }
}
