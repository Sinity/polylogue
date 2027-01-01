//! The prose index against FTS5 over the same texts, and against the rows
//! it follows.
use super::*;
use crate::fault;
use crate::fixture::writer::{WriterArchive, message_in};
use crate::search::{SnippetIndex, matching_rows};
use polylogue_model::{Block, Message, Role, Session, SessionId, SessionKind};
use polylogue_query::search::SnippetTerms;
use proptest::prelude::*;
use rusqlite::Connection;

const WORDS: &[&str] = &[
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "Łódź",
    "straße",
    "ambient",
    "cedars",
    "naïve",
    "ΟΔΟΣ",
    "x86_64",
    "日本語",
    "e\u{301}tude",
    "don't",
];

/// An entry numbered `n` holding `text`.
fn entry(n: i64, text: &str) -> Entry {
    Entry {
        kind: Kind::Text,
        block: n,
        message: n,
        session: n % 5,
        at: (n % 7 != 0).then_some(n * 10),
        at_until: None,
        own: true,
        eligible: true,
        folded: polylogue_model::text::fold(text),
    }
}

/// A connection searching an index in memory, and its writer.
fn searched() -> (Connection, Writer) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let prose = Prose::open(&format!(":memory:test-{n}"), None).unwrap();
    let conn = Connection::open_in_memory().unwrap();
    table::attach(&conn, prose.clone()).unwrap();
    (conn, Writer::new(prose).unwrap())
}

fn found(conn: &Connection, expression: &str, narrowed: &str) -> Vec<(i64, f64)> {
    conn.prepare(&format!(
        "SELECT block, rank FROM prose(?1) WHERE true {narrowed} ORDER BY rank, block"
    ))
    .unwrap()
    .query_map([expression], |row| Ok((row.get(0)?, row.get(1)?)))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

/// SQLite 3.53.2 finds the second row but reports only the two delta
/// instances to bm25(), losing étude inside the nested OR.
#[test]
fn a_matching_alternative_inside_a_conjunction_contributes_to_rank() {
    let (conn, mut writer) = searched();
    let texts = [
        (0, "Łódź ΟΔΟΣ delta naïve".to_owned()),
        (1, "e\u{301}tude delta ΟΔΟΣ delta".to_owned()),
    ];
    for (n, text) in &texts {
        writer
            .replace(Owner::Block(*n), &[entry(*n, text)])
            .unwrap();
        writer.commit(2, None).unwrap();
    }
    let either =
        SnippetTerms::Any(vec![word("e\u{301}tude".into()), word("Lódź naïve".into())].into());
    let both = SnippetTerms::All(vec![word("delta".into()), either].into());
    let terms = SnippetTerms::Any(vec![word("amber".into()), both].into());
    let expression = terms.fts(SnippetIndex::Prose).unwrap();
    // Both rows have four words and both IDFs floor to 1e-6.
    // Delta contributes 2 * 2.2 / 3.2 = 1.375, étude contributes 1.
    assert_eq!(found(&conn, &expression, ""), [(1, -2.375e-6)]);
    assert_eq!(expected(&texts, &terms, &expression), [(1, -2.375e-6)]);
}

fn keys(text: &str) -> Vec<String> {
    polylogue_model::text::tokens(text)
        .into_iter()
        .map(|(start, end)| polylogue_model::text::key(&text[start..end]))
        .collect()
}

/// Score the generated tree directly, counting overlapping windows in
/// the original texts. Add in phrase order, even across nested groups.
fn score(term: &SnippetTerms, docs: &[Vec<String>], row: usize, total: &mut f64) -> bool {
    match term {
        SnippetTerms::All(parts) => {
            let before = *total;
            if parts.iter().all(|part| score(part, docs, row, total)) {
                true
            } else {
                // A failed conjunction contributes nothing to an enclosing OR.
                *total = before;
                false
            }
        }
        SnippetTerms::Any(parts) => {
            let mut matched = false;
            for part in parts.iter() {
                matched |= score(part, docs, row, total);
            }
            matched
        }
        SnippetTerms::Word { text, .. } => {
            let phrase = keys(text);
            let (last, first) = phrase.split_last().unwrap();
            let frequency = |doc: &[String]| {
                doc.windows(phrase.len())
                    .filter(|window| {
                        let (word, preceding) = window.split_last().unwrap();
                        preceding == first
                            && if text.ends_with('*') {
                                word.starts_with(last.as_str())
                            } else {
                                word == last
                            }
                    })
                    .count()
            };
            let f = frequency(&docs[row]) as f64;
            if f == 0.0 {
                return false;
            }
            let n = docs.len() as f64;
            let hits = docs.iter().filter(|doc| frequency(doc) > 0).count() as f64;
            let idf = ((n - hits + 0.5) / (hits + 0.5)).ln();
            let weight = if idf <= 0.0 { 1e-6 } else { idf };
            let average = docs.iter().map(Vec::len).sum::<usize>() as f64 / n;
            let norm = 1.2 * (0.25 + 0.75 * docs[row].len() as f64 / average);
            *total += weight * (f * 2.2 / (f + norm));
            true
        }
    }
}

/// FTS5 decides membership only. The row ids index the final texts.
fn expected(texts: &[(i64, String)], terms: &SnippetTerms, expression: &str) -> Vec<(i64, f64)> {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE VIRTUAL TABLE t USING fts5(body, tokenize='unicode61 remove_diacritics 2')",
    )
    .unwrap();
    for (n, text) in texts {
        conn.execute(
            "INSERT INTO t(rowid, body) VALUES (?1, ?2)",
            rusqlite::params![n, polylogue_model::text::fold(text)],
        )
        .unwrap();
    }
    let docs: Vec<_> = texts.iter().map(|(_, text)| keys(text)).collect();
    let mut hits: Vec<_> = conn
        .prepare("SELECT rowid FROM t WHERE t MATCH ?1")
        .unwrap()
        .query_map([expression], |row| row.get::<_, i64>(0))
        .unwrap()
        .map(|id| {
            let id = id.unwrap();
            let mut total = 0.0;
            assert!(score(terms, &docs, id as usize, &mut total), "{expression}");
            (id, -total)
        })
        .collect();
    hits.sort_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)));
    hits
}

fn text() -> impl Strategy<Value = String> {
    (
        prop::collection::vec(prop::sample::select(WORDS), 0..12),
        prop::sample::select(&[" ", "-", ", ", "\n"][..]),
    )
        .prop_map(|(words, between)| words.join(between))
}

fn word(text: String) -> SnippetTerms {
    SnippetTerms::Word {
        text,
        index: SnippetIndex::Prose,
    }
}

/// An expression as the query compiler writes one.
fn expression() -> impl Strategy<Value = SnippetTerms> {
    let term = (
        prop::collection::vec(prop::sample::select(WORDS), 1..4),
        prop::option::of(1usize..4),
    )
        .prop_map(|(words, prefix)| {
            let mut text = words.join(" ");
            if let Some(cut) = prefix {
                let last = words.last().expect("a word");
                let kept: String = last.chars().take(cut).collect();
                text.truncate(text.len() - last.len());
                text.push_str(&kept);
                text.push('*');
            }
            word(text)
        });
    term.prop_recursive(3, 8, 3, |inner| {
        (
            prop::collection::vec(inner, 2..4),
            prop::sample::select(&[true, false][..]),
        )
            .prop_map(|(parts, all)| {
                if all {
                    SnippetTerms::All(parts.into())
                } else {
                    SnippetTerms::Any(parts.into())
                }
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// Whatever was written before, in however many commits, a search
    /// finds the FTS5 matches and ranks them by BM25 over the final texts.
    #[test]
    fn fts5_matches_and_bm25_ranks_over_the_texts_present(
        before in prop::collection::vec(text(), 0..20),
        texts in prop::collection::vec(text(), 1..40),
        commit_every in 1usize..15,
        expressions in prop::collection::vec(expression(), 1..6),
    ) {
        let (conn, mut writer) = searched();
        // Texts later replaced or, past the last kept one, removed.
        for (n, text) in before.iter().enumerate() {
            let n = n as i64 * 2;
            writer.replace(Owner::Block(n), &[entry(n, text)]).unwrap();
        }
        writer.commit(1, None).unwrap();
        for n in 0..before.len() as i64 {
            writer.replace(Owner::Block(n * 2), &[]).unwrap();
        }
        let texts: Vec<_> = texts
            .into_iter()
            .enumerate()
            .map(|(n, text)| (n as i64, text))
            .collect();
        for (written, (n, text)) in texts.iter().enumerate() {
            writer.replace(Owner::Block(*n), &[entry(*n, text)]).unwrap();
            if written % commit_every == 0 {
                writer.commit(2, None).unwrap();
            }
        }
        writer.commit(3, None).unwrap();
        for terms in &expressions {
            let expression = terms.fts(SnippetIndex::Prose).unwrap();
            let expected = expected(&texts, terms, &expression);
            let got = found(&conn, &expression, "");
            prop_assert_eq!(&got, &expected, "{}", expression);
            // A condition selects among the matches and changes no rank.
            let narrowed = found(&conn, &expression, "AND session = 3 AND at > 100");
            let kept: Vec<_> = expected
                .into_iter()
                .filter(|(n, _)| n % 5 == 3 && n % 7 != 0 && n * 10 > 100)
                .collect();
            prop_assert_eq!(narrowed, kept);
        }
    }
}

/// An entry replaced by the first write after the index is opened again is
/// gone, also when that write starts a merge of what was there before: of
/// two segments, the smaller lost an entry in the last commit before.
#[test]
fn a_replacement_that_is_the_first_write_of_a_reopened_index_survives_a_merge() {
    let (conn, mut writer) = searched();
    let prose = Arc::clone(&writer.prose);
    // The process ended before it merged anything.
    writer
        .writer
        .set_merge_policy(Box::new(tantivy::indexer::NoMergePolicy));
    for (commit, blocks) in [(1, 0..4), (2, 10..13)] {
        for n in blocks {
            writer
                .replace(Owner::Block(n), &[entry(n, "amber")])
                .unwrap();
        }
        writer.commit(commit, None).unwrap();
    }
    writer.replace(Owner::Block(10), &[]).unwrap();
    writer.commit(3, None).unwrap();
    drop(writer);

    let mut writer = Writer::new(prose).unwrap();
    writer
        .replace(Owner::Block(11), &[entry(11, "birch")])
        .unwrap();
    writer.commit(4, None).unwrap();
    writer.writer.wait_merging_threads().unwrap();
    let blocks = |expression| -> Vec<i64> {
        let mut blocks: Vec<_> = found(&conn, expression, "")
            .into_iter()
            .map(|(block, _)| block)
            .collect();
        blocks.sort_unstable();
        blocks
    };
    assert_eq!(blocks("\"amber\""), [0, 1, 2, 3, 12]);
    assert_eq!(blocks("\"birch\""), [11]);
}

/// Long fields have lossy field norms. Merging segments with deleted
/// entries must not change any score, even below the page boundary.
#[test]
fn live_lengths_and_postings_survive_a_merge_with_deletes() {
    let (conn, mut writer) = searched();
    writer
        .writer
        .set_merge_policy(Box::new(tantivy::indexer::NoMergePolicy));
    for n in 0..96 {
        let mut text = "common ".repeat(53 + (n as usize * 97) % 521);
        if n % 11 == 0 {
            text.push_str("rare ");
        }
        if n % 5 == 0 {
            text.push_str("rare ");
        }
        writer.replace(Owner::Block(n), &[entry(n, &text)]).unwrap();
        if n % 32 == 31 {
            writer.commit(n as u64, None).unwrap();
        }
    }
    let expressions = [
        r#""common""#,
        r#""rare" AND "common""#,
        r#""common" AND "rare""#,
        r#""common" OR "rare""#,
        r#""rare" OR "rare""#,
        r#""absent" AND "rare""#,
        r#""common rare""#,
        r#""rar"*"#,
    ];
    let read = || expressions.map(|e| found(&conn, e, ""));
    let original = read();
    for n in (0..96).step_by(7) {
        writer.replace(Owner::Block(n), &[]).unwrap();
    }
    writer.commit(100, None).unwrap();
    let live = read();
    assert_eq!(live[0].len(), 82);
    assert_ne!(original[0][0].1, live[0][0].1);
    assert_eq!(live[1], live[2]);
    assert!(live[5].is_empty());
    let segments = writer.prose.index.searchable_segment_ids().unwrap();
    assert!(segments.len() >= 3);
    writer.writer.merge(&segments).wait().unwrap();
    writer.writer.wait_merging_threads().unwrap();
    assert_eq!(read(), live);
}

/// More than two ordered batches, with ties across all three segments.
/// Exercise both residual SQL filters and the virtual table's IN filter.
#[test]
fn ranked_refills_keep_the_exact_order_after_filters() {
    let (conn, mut writer) = searched();
    writer
        .writer
        .set_merge_policy(Box::new(tantivy::indexer::NoMergePolicy));
    for n in 0..1200 {
        let text = if n % 23 == 0 { "amber amber" } else { "amber" };
        writer.replace(Owner::Block(n), &[entry(n, text)]).unwrap();
        if n % 400 == 399 {
            writer.commit(n as u64, None).unwrap();
        }
    }
    for n in (0..1200).step_by(19) {
        writer.replace(Owner::Block(n), &[]).unwrap();
    }
    writer.commit(1201, None).unwrap();
    let mut ids: Vec<_> = (0..1200)
        .filter(|n| n % 19 != 0 && n % 5 != 2 && n % 3 != 1)
        .collect();
    ids.sort_by_key(|n| (n % 23 != 0, *n));
    let hits = found(
        &conn,
        r#""amber""#,
        " AND session IN (0,1,3,4) AND block%3 != 1",
    );
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), ids);
}

/// The best entries come first whatever SQL asks of them besides, and a set
/// of values keeps the entries that have one of them.
#[test]
fn a_limit_keeps_the_best_and_a_set_keeps_its_own() {
    let (conn, mut writer) = searched();
    for n in 0..60 {
        // Three relevances, many ties.
        let text = "walrus ".repeat(1 + n as usize % 3);
        writer.replace(Owner::Block(n), &[entry(n, &text)]).unwrap();
        if n % 25 == 0 {
            writer.commit(1, None).unwrap();
        }
    }
    writer.commit(1, None).unwrap();
    let rows = |sql: &str| -> Vec<i64> {
        conn.prepare(sql)
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    let mut all: Vec<(f64, i64)> = found(&conn, "\"walrus\"", "")
        .into_iter()
        .map(|(block, rank)| (rank, block))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let best: Vec<i64> = all.iter().map(|(_, block)| *block).collect();
    assert_eq!(
        rows("SELECT block FROM prose('\"walrus\"') ORDER BY rank, block LIMIT 7"),
        best[..7]
    );
    let chosen: Vec<i64> = best.into_iter().filter(|n| [3, 4, 5].contains(n)).collect();
    assert_eq!(
        rows(
            "SELECT block FROM prose('\"walrus\"')
             WHERE message IN (SELECT value FROM json_each('[5,4,3,900]')) ORDER BY rank, block"
        ),
        chosen
    );
    assert_eq!(
        rows(
            "SELECT block FROM prose('\"walrus\"') WHERE session IN (1, 2) AND block < 8 ORDER BY block"
        ),
        [1, 2, 6, 7]
    );
}

const SESSION: &str = "claude-code:searched";

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

fn said(session: &str, id: &str, at: i64, text: &str) -> Message {
    message_in(
        session,
        &format!("claude-code:{id}"),
        Role::User,
        at,
        vec![Block::Text { text: text.into() }],
    )
}

/// The messages found by `word`, by their IDs.
fn messages(fixture: &WriterArchive, word: &str) -> Vec<String> {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    conn.prepare(&format!(
        "SELECT m.id FROM ({}) h JOIN message m ON m.pk = h.message ORDER BY m.id",
        matching_rows(SnippetIndex::Prose, "?1")
    ))
    .unwrap()
    .query_map([word], |row| row.get(0))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

/// Every entry, by the message it is of: its time, session and whether the
/// session shows it.
fn facts(fixture: &WriterArchive) -> Vec<(String, Option<i64>, String, bool)> {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    conn.prepare(
        "SELECT m.id, h.at, s.id, h.own FROM prose(NULL) h JOIN message m ON m.pk = h.message
         JOIN session s ON s.pk = h.session ORDER BY m.id",
    )
    .unwrap()
    .query_map([], |row| {
        Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
    })
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

#[test]
fn entries_follow_changed_moved_and_removed_messages() {
    let mut fixture = WriterArchive::new();
    fixture.write_from(
        "input",
        session(SESSION),
        vec![
            said(SESSION, "a", 1_000, "walrus first"),
            said(SESSION, "b", 2_000, "walrus second"),
            said(SESSION, "c", 3_000, "walrus third"),
        ],
    );
    assert_eq!(
        messages(&fixture, "walrus"),
        ["claude-code:a", "claude-code:b", "claude-code:c"]
    );
    // One message says something else at another time, and one is gone.
    fixture.reparse_session(
        "input",
        session(SESSION),
        vec![
            said(SESSION, "a", 1_000, "walrus first"),
            said(SESSION, "b", 9_000, "narwhal second"),
        ],
    );
    assert_eq!(messages(&fixture, "walrus"), ["claude-code:a"]);
    assert_eq!(messages(&fixture, "narwhal"), ["claude-code:b"]);
    let expected = |id: &str, at| {
        (
            format!("claude-code:{id}"),
            Some(at),
            SESSION.to_owned(),
            true,
        )
    };
    assert_eq!(
        facts(&fixture),
        [expected("a", 1_000), expected("b", 9_000)]
    );
}

/// A fact of a message can change without its text: the entry follows it.
#[test]
fn entries_follow_a_message_whose_facts_change() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session(SESSION),
        vec![said(SESSION, "a", 1_000, "walrus tusk")],
    );
    let (writer, archive, _lock, _dir) = fixture.into_parts();
    drop(writer);
    let index = crate::archive::open_write(&archive.index_db(), 16).unwrap();
    for change in [
        "UPDATE message SET at = 5000",
        "UPDATE message SET on_active_path = 0",
        "UPDATE message SET written_by = 'harness'",
    ] {
        index.execute(change, []).unwrap();
        assert_eq!(
            crate::text_rows::index_pending(&index).unwrap(),
            1,
            "{change}"
        );
        assert_eq!(crate::text_rows::index_pending(&index).unwrap(), 0);
    }
    let row: (i64, bool, bool) = index
        .query_row("SELECT at, own, eligible FROM prose('\"tusk\"')", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert_eq!(row, (5_000, false, false));
}

/// The entries are committed before the queue rows they answer leave: a
/// crash between the two writes the same entries again.
#[test]
fn a_crash_between_the_two_commits_is_completed_at_the_next_start() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session(SESSION),
        vec![said(SESSION, "a", 1_000, "walrus tusk")],
    );
    let (writer, archive, _lock, _dir) = fixture.into_parts();
    drop(writer);
    let index = crate::archive::open_write(&archive.index_db(), 16).unwrap();
    let waiting = |index: &Connection| -> i64 {
        index
            .query_row("SELECT count(*) FROM prose_pending", [], |r| r.get(0))
            .unwrap()
    };
    index.execute("UPDATE message SET at = 5000", []).unwrap();
    let prose = crate::search::files::prose(&index).unwrap().unwrap();
    {
        // The process dies with the entries committed and nothing settled.
        let mut writer = Writer::new(prose.clone()).unwrap();
        let changes = queue::pending(&index, 1 << 20, i64::MIN, i64::MAX).unwrap();
        let mut written = queue::Written::default();
        queue::write(&mut writer, changes, &mut written).unwrap();
        assert_eq!(
            queue::commit(&mut writer, &mut written, None)
                .unwrap()
                .len(),
            1
        );
    }
    assert_eq!(waiting(&index), 1);
    queue::verify(&index, &prose).unwrap();
    assert_eq!(crate::text_rows::index_pending(&index).unwrap(), 1);
    assert_eq!(waiting(&index), 0);
    assert_eq!(found(&index, "\"tusk\"", "AND at = 5000").len(), 1);
    assert_eq!(found(&index, "\"tusk\"", "").len(), 1);

    // An index that lost its last commits is not served with entries of
    // rows it no longer has.
    index
        .execute(
            "UPDATE meta SET value = '0' WHERE key = 'commit_number'",
            [],
        )
        .unwrap();
    assert!(queue::verify(&index, &prose).is_err());
}

/// A search runs while entries are committed and segments merge, and one
/// that has pinned its entries reads the same ones to its end.
#[test]
fn searches_read_one_commit_while_others_and_merges_replace_it() {
    let dir = tempfile::tempdir().unwrap();
    create(dir.path()).unwrap();
    let prose = Prose::open("", Some(dir.path())).unwrap();
    let mut writer = Writer::new(prose.clone()).unwrap();
    for n in 0..50 {
        writer
            .replace(Owner::Block(n), &[entry(n, "walrus")])
            .unwrap();
    }
    writer.commit(1, None).unwrap();
    let count = |conn: &Connection| -> i64 {
        conn.query_row("SELECT count(*) FROM prose('\"walrus\"')", [], |r| r.get(0))
            .unwrap()
    };
    let call = |conn: &Connection, name: &str| {
        conn.query_row(&format!("SELECT {name}()"), [], |_| Ok(()))
            .unwrap();
    };
    let pinned = Connection::open_in_memory().unwrap();
    table::attach(&pinned, prose.clone()).unwrap();
    call(&pinned, "pl_prose_pin");
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let conn = Connection::open_in_memory().unwrap();
                table::attach(&conn, prose.clone()).unwrap();
                let mut last = 0;
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    call(&conn, "pl_prose_pin");
                    let first = count(&conn);
                    assert_eq!(count(&conn), first);
                    assert!(first >= last, "{first} after {last}");
                    last = first;
                }
            });
        }
        // Each commit makes a segment, so merges run throughout.
        for n in 50..250 {
            writer
                .replace(Owner::Block(n), &[entry(n, "walrus")])
                .unwrap();
            writer
                .replace(Owner::Block(n % 50), &[entry(n % 50, "walrus again")])
                .unwrap();
            writer.commit(n as u64, None).unwrap();
            assert_eq!(count(&pinned), 50);
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    call(&pinned, "pl_prose_release");
    assert_eq!(count(&pinned), 250);
    assert_eq!(found(&pinned, "\"walrus again\"", "").len(), 50);
}

/// An entry whose block changed since is no hit until it is written again,
/// so a search names no row that is gone.
#[test]
fn a_hit_whose_block_is_gone_is_left_out_before_its_entry_is() {
    fault::clear();
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session(SESSION),
        vec![
            said(SESSION, "a", 1_000, "walrus first"),
            said(SESSION, "b", 2_000, "walrus second"),
        ],
    );
    let (writer, archive, _lock, _dir) = fixture.into_parts();
    drop(writer);
    let index = crate::archive::open_write(&archive.index_db(), 16).unwrap();
    index.pragma_update(None, "foreign_keys", false).unwrap();
    index
        .execute(
            "DELETE FROM block WHERE message_pk = (SELECT pk FROM message WHERE id = 'claude-code:b')",
            [],
        )
        .unwrap();
    let hits = |index: &Connection| -> i64 {
        index
            .query_row(
                &format!(
                    "SELECT count(*) FROM ({})",
                    crate::search::prose_hits(Kind::Text, "'\"walrus\"'", "", false, None)
                ),
                [],
                |r| r.get(0),
            )
            .unwrap()
    };
    assert_eq!(found(&index, "\"walrus\"", "").len(), 2);
    assert_eq!(hits(&index), 1);
    // A change that leaves the facts as they are keeps the hit.
    index.execute("UPDATE message SET at = at + 1", []).unwrap();
    index.execute("UPDATE message SET at = at - 1", []).unwrap();
    assert_eq!(hits(&index), 1);
    assert_eq!(crate::text_rows::index_pending(&index).unwrap(), 2);
    assert_eq!(hits(&index), 1);
    assert_eq!(found(&index, "\"walrus\"", "").len(), 1);
    // A new block can get the number of a removed one, in the same message:
    // the old entry says nothing of its text.
    index
        .execute_batch(
            "CREATE TEMP TABLE was AS SELECT * FROM block;
             DELETE FROM block;
             UPDATE temp.was SET kind = 'thinking';",
        )
        .unwrap();
    let columns: String = index
        .query_row(
            "SELECT group_concat(name) FROM pragma_table_info('block')",
            [],
            |r| r.get(0),
        )
        .unwrap();
    index
        .execute_batch(&format!(
            "INSERT INTO main.block({columns}) SELECT {columns} FROM temp.was"
        ))
        .unwrap();
    assert_eq!(found(&index, "\"walrus\"", "").len(), 1);
    assert_eq!(hits(&index), 0);
}

#[test]
fn posting_owners_and_positions_survive_incremental_delivery_and_rebuild() {
    use crate::fixture::writer::result_block;
    use crate::search::files;
    use polylogue_model::ToolOutcome;

    let mut fixture = WriterArchive::new();
    for (id, at, prose, output) in [
        ("a", 1000, "amber sun", "coral sea"),
        ("b", 2000, "cedar sky", "pearl bay"),
    ] {
        let mut message = said(SESSION, id, at, prose);
        message
            .blocks
            .push(result_block(id, ToolOutcome::Ok, output));
        fixture.write_session(session(SESSION), vec![message]);
    }
    let (writer, archive, _lock, _dir) = fixture.into_parts();
    drop(writer);
    let path = archive.index_db();
    let conn = crate::archive::open_write(&path, 16).unwrap();
    let hits = |prose: bool, phrase: &str| {
        let source = if prose {
            "prose(?1) h JOIN message m ON m.pk=h.message".to_owned()
        } else {
            format!(
                "({}) h JOIN block b ON b.text_id=h.text_id AND b.role=2 JOIN message m ON m.pk=b.message_pk",
                crate::search::matching_texts("?1", phrase)
            )
        };
        conn.prepare(&format!("SELECT m.id FROM {source} ORDER BY m.id"))
            .unwrap()
            .query_map([format!("\"{phrase}\"")], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    };
    let expected = || {
        for (prose, word, phrase, other) in [
            (true, "amber", "amber sun", "cedar sky"),
            (false, "coral", "coral sea", "pearl bay"),
        ] {
            assert_eq!(hits(prose, word), ["claude-code:a"]);
            assert_eq!(hits(prose, phrase), ["claude-code:a"]);
            assert_eq!(hits(prose, other), ["claude-code:b"]);
        }
    };
    let rows = || {
        ["search prose", "search output_fts"]
            .map(|table| crate::index_rows::rows(&path, table).unwrap())
    };
    expected();
    let clean = rows();
    let mut detected = Vec::new();
    for (swap, bodies) in [
        (
            true,
            [("cedar sky", "pearl bay"), ("amber sun", "coral sea")],
        ),
        (
            false,
            [("sun amber", "sea coral"), ("cedar sky", "pearl bay")],
        ),
    ] {
        // Change only the postings. Every entry still has two tokens and
        // every term still occurs once, in exactly one entry.
        let mut writer = Writer::new(files::prose(&conn).unwrap().unwrap()).unwrap();
        for (id, (prose, output)) in ["claude-code:a", "claude-code:b"].into_iter().zip(bodies) {
            let (block, text): (i64, i64) = conn.query_row(
                "SELECT p.pk,o.text_id FROM message m JOIN block p ON p.message_pk=m.pk AND p.kind='text'
                 JOIN block o ON o.message_pk=m.pk AND o.role=2 WHERE m.id=?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            ).unwrap();
            let mut entry = queue::block(&conn, block).unwrap().unwrap();
            entry.folded = prose.into();
            writer.replace(Owner::Block(block), &[entry]).unwrap();
            crate::text_rows::write_entries(&conn, files::OUTPUT, [(text, Some(output))]).unwrap();
        }
        writer.commit(0, None).unwrap();
        drop(writer);
        for (prose, word, phrase) in [(true, "amber", "amber sun"), (false, "coral", "coral sea")] {
            if swap {
                assert_eq!(hits(prose, word), ["claude-code:b"]);
            } else {
                assert_eq!(hits(prose, word), ["claude-code:a"]);
                assert!(hits(prose, phrase).is_empty());
            }
        }
        let changed = rows();
        detected.push([clean[0] != changed[0], clean[1] != changed[1]]);
    }
    conn.execute(
        "ATTACH ?1 AS authored",
        [archive.paths.authored_db().to_str().unwrap()],
    )
    .unwrap();
    files::replace(&conn).unwrap();
    files::refill(&conn).unwrap();
    crate::text_rows::index_pending(&conn).unwrap();
    expected();
    assert_eq!(rows(), clean);
    assert_eq!(detected, [[true, true], [true, true]]);
}

#[test]
fn long_prose_words_distinguish_exact_hits_prefixes_and_counts() {
    for stem in ["a".repeat(32768), "界".repeat(10922), "normal".to_owned()] {
        let mut fixture = WriterArchive::new();
        let x = format!("{stem}界x");
        let y = format!("{stem}界y");
        fixture.write_session(
            session(SESSION),
            vec![
                said(SESSION, "a", 1000, &format!("first {x} second {y}")),
                said(SESSION, "b", 2000, &format!("first {y} second {x}tra")),
                said(SESSION, "c", 3000, &stem),
            ],
        );
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        for (term, prefix, ids) in [
            (stem.clone(), false, vec!["claude-code:c"]),
            (
                stem.clone(),
                true,
                vec!["claude-code:a", "claude-code:b", "claude-code:c"],
            ),
            (x.clone(), false, vec!["claude-code:a"]),
            (x.clone(), true, vec!["claude-code:a", "claude-code:b"]),
            (format!("first {y}"), true, vec!["claude-code:b"]),
            (format!("{x} second"), false, vec!["claude-code:a"]),
            (format!("{stem}界z"), true, vec![]),
        ] {
            let expression = format!("\"{term}\"{}", if prefix { "*" } else { "" });
            let actual = conn
                .prepare(
                    "SELECT m.id FROM prose(?1) p JOIN message m ON p.message=m.pk ORDER BY m.id",
                )
                .unwrap()
                .query_map([&expression], |r| r.get::<_, String>(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap();
            assert_eq!(actual, ids, "{} bytes, prefix={prefix}", term.len());
            let count: i64 = conn
                .query_row("SELECT count(*) FROM prose(?1)", [&expression], |r| {
                    r.get(0)
                })
                .unwrap();
            assert_eq!(count as usize, ids.len());
        }
    }
}

/// Only weaker rows remain once the first batch is full. A SQL filter
/// can still reject that whole batch and request the next one.
#[test]
fn weaker_prose_hits_can_fill_a_later_page_in_time_order() {
    let (conn, mut writer) = searched();
    for n in 0..4096 {
        let text = if n < 128 { "amber amber" } else { "amber" };
        writer.replace(Owner::Block(n), &[entry(n, text)]).unwrap();
    }
    writer.commit(1, None).unwrap();
    let mut statement = conn.prepare(
        r#"SELECT block FROM prose('"amber"') WHERE block>=0 AND block+0>=?1 ORDER BY rank, at DESC, block LIMIT 10"#
    ).unwrap();
    for start in [0, 128] {
        let expected = (start..if start == 0 { 128 } else { 4096 })
            .rev()
            .filter(|n| n % 7 != 0)
            .take(10)
            .collect::<Vec<i64>>();
        let ids = statement
            .query_map([start], |row| row.get::<_, i64>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(ids, expected);
    }
}
