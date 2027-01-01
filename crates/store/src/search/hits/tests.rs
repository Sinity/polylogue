use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block};
use polylogue_model::{Message, Role, Session, SessionId, SessionKind, ToolOutcome};

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

/// A message `id` (a full ID) in `session` at `at` ms holding the tool output
/// `text`.
fn said(session: &str, id: &str, at: i64, text: &str) -> Message {
    message_in(
        session,
        id,
        Role::User,
        at,
        vec![result_block(id, ToolOutcome::Ok, text)],
    )
}

fn scope_drives(reader: &Reader<'_>, fts: &str, wanted: &str) -> bool {
    let scope = scope_ctes(false);
    reader
        .search_driver(
            &format!("WITH RECURSIVE {scope} SELECT DISTINCT block FROM eligible"),
            &[
                crate::SqlValue::Text(fts.into()),
                crate::SqlValue::Text(wanted.into()),
            ],
            SnippetIndex::Output,
            fts,
            false,
            || Ok(false),
        )
        .unwrap()
        == SearchDriver::Scope
}

#[test]
fn scoped_snippets_read_the_in_scope_blocks_once() {
    let mut work = Vec::new();
    for count in [64, 256] {
        let mut fixture = WriterArchive::new();
        let scoped = "claude-code:scoped-bodies";
        fixture.write_session(
            session(scoped),
            (0..count)
                .map(|i| {
                    said(
                        scoped,
                        &format!("claude-code:body-{i:04}"),
                        i,
                        &format!("needle body {i:04}"),
                    )
                })
                .collect(),
        );
        let outside = "claude-code:outside-scope";
        fixture.write_session(
            session(outside),
            (0..257)
                .map(|i| {
                    said(
                        outside,
                        &format!("claude-code:outside-{i}"),
                        1_000,
                        "needle outside filler",
                    )
                })
                .collect(),
        );
        let session = fixture.session_pk(scoped);
        let terms = [polylogue_query::search::SnippetTerms::Word {
            text: "needle".into(),
            index: SnippetIndex::Output,
        }];
        let mut measured = Vec::new();
        for analyzed in [false, true] {
            if analyzed {
                crate::archive::open_write(&fixture.archive.index_db(), 1024)
                    .unwrap()
                    .execute_batch("ANALYZE")
                    .unwrap();
            }
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let conn = reader.conn().unwrap();
            assert!(scope_drives(
                &reader,
                "needle",
                &serde_json::to_string(&[(0, session, true)]).unwrap()
            ));
            let (snippets, steps) = crate::fixture::steps(conn, |_| {
                reader
                    .snippets(
                        &[SnippetQuery {
                            index: SnippetIndex::Output,
                            terms: &terms,
                        }],
                        &[HitScope::Session(session)],
                    )
                    .unwrap()
            });
            measured.push(steps);
            let snippet = snippets[0].as_ref().unwrap();
            assert_eq!(
                snippet.message,
                format!("claude-code:body-{:04}", count - 1)
            );
            assert_eq!(snippet.text, format!("needle body {:04}", count - 1));
        }
        work.push(measured);
    }
    for analyzed in 0..2 {
        assert!(
            work[1][analyzed] < work[0][analyzed] * 7,
            "four times the scoped blocks should not repeat the scope for each matching text: {work:?}"
        );
    }
}

#[test]
fn shared_text_reference_fanout_and_rare_text_choose_different_plans() {
    let mut fixture = WriterArchive::new();
    let id = "claude-code:fanout-scope";
    let mut own: Vec<_> = (0..301)
        .map(|i| said(id, &format!("claude-code:own-{i}"), 1_000, "needle shared"))
        .collect();
    own.push(said(id, "claude-code:rare", 1_000, "actuallyrare body"));
    fixture.write_session(session(id), own);
    let root = fixture.session_pk(id);
    // Other sessions whose messages all hold the same text: one stored
    // text that many blocks name. The planner counts blocks, so group them
    // into sessions of 1,000 instead of building one session per reference.
    let shared = |sessions: std::ops::Range<usize>| {
        sessions
            .map(|n| {
                let id = format!("claude-code:many-{n}");
                let messages = (0..1_000)
                    .map(|i| said(&id, &format!("{id}-m{i}"), 1_000, "needle shared"))
                    .collect();
                (session(&id), messages)
            })
            .collect::<Vec<_>>()
    };
    fixture.write_many(shared(0..1));
    let text: i64 = fixture.rows(
        "SELECT text_id FROM block b JOIN message m ON m.pk=b.message_pk WHERE m.id='claude-code:own-0'",
    )[0]["text_id"]
        .as_i64()
        .unwrap();
    let wanted = serde_json::to_string(&[(0, root, true)]).unwrap();
    {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        assert!(!scope_drives(&reader, "needle", &wanted));
    }
    fixture.write_many(shared(1..20));
    let write = crate::archive::open_write(&fixture.archive.index_db(), 1024).unwrap();
    for analyzed in [false, true] {
        if analyzed {
            write.execute_batch("ANALYZE").unwrap();
        }
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        assert_eq!(
            conn.query_row(
                &format!(
                    "SELECT count(*) FROM ({})",
                    crate::search::matching_texts("'needle'", "needle")
                ),
                [],
                |r| r.get::<_, u64>(0)
            )
            .unwrap(),
            1
        );
        assert_eq!(
            conn.query_row("SELECT count(*) FROM block WHERE text_id=?1", [text], |r| r
                .get::<_, u64>(0))
                .unwrap(),
            20_301
        );
        assert!(scope_drives(&reader, "needle", &wanted));
        assert!(!scope_drives(&reader, "actuallyrare", &wanted));
        let terms = [polylogue_query::search::SnippetTerms::Word {
            text: "needle".into(),
            index: SnippetIndex::Output,
        }];
        let snippets = reader
            .snippets(
                &[SnippetQuery {
                    index: SnippetIndex::Output,
                    terms: &terms,
                }],
                &[HitScope::Session(root)],
            )
            .unwrap();
        assert_eq!(snippets[0].as_ref().unwrap().text, "needle shared");
        assert_eq!(snippets[0].as_ref().unwrap().message, "claude-code:own-0");
    }
}

#[test]
fn common_output_postings_decide_before_the_block_index() {
    let count = (SMALL_SCOPE + 1) * SCOPE_ADVANTAGE;
    let mut fixture = WriterArchive::new();
    let id = "claude-code:distinct";
    let mut messages: Vec<_> = (0..count)
        .map(|n| {
            said(
                id,
                &format!("claude-code:item-{n}"),
                n as i64,
                &format!("common edge item{n}"),
            )
        })
        .collect();
    messages.push(said(id, "claude-code:last", 0, "common"));
    fixture.write_session(session(id), messages);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let scope = format!("SELECT 1 FROM block LIMIT {}", SMALL_SCOPE + 1);
    let driver = |word| {
        reader
            .search_driver(&scope, &[], SnippetIndex::Output, word, false, || Ok(false))
            .unwrap()
    };
    // Exactly the bound must exhaust the expansion and drive by index.
    assert_eq!(driver("edge"), SearchDriver::Index);
    let (plan, steps) = crate::fixture::steps(conn, |_| driver("common"));
    assert_eq!(plan, SearchDriver::Scope);
    // Compare the entire decision to just the old occurrence probe.
    let (_, seeks) = crate::fixture::steps(conn, |_| {
        let sql = format!(
            "SELECT 1 FROM ({}) h CROSS JOIN block b INDEXED BY block_text ON b.text_id=h.text_id LIMIT ?2",
            matching_texts("?1", "common")
        );
        let mut probe = conn.prepare(&sql).unwrap();
        let mut rows = probe.query(params!["common", count + 1]).unwrap();
        while rows.next().unwrap().is_some() {}
    });
    eprintln!("Output planner steps {seeks} occurrence probe, {steps} whole decision");
    assert!(steps < seeks, "{steps} vs {seeks}");
}
