use super::*;

fn turns(keys: &[&str]) -> Vec<Turn> {
    keys.iter()
        .enumerate()
        .map(|(i, key)| Turn {
            prompt_pk: i as i64,
            prompt_id: format!("m{i}"),
            key: (*key).to_owned(),
            replies: Vec::new(),
        })
        .collect()
}

fn refs(turns: &[Turn]) -> Vec<&Turn> {
    turns.iter().collect()
}

#[test]
fn a_prompt_repeated_in_either_route_is_never_paired() {
    let captured = turns(&["plan it", "continue", "continue", "thanks"]);
    let exported = turns(&["plan it", "continue", "thanks"]);
    assert_eq!(paired(&refs(&captured), &refs(&exported)), [(0, 0), (3, 2)]);
    let captured = turns(&["plan it", "continue", "thanks"]);
    let exported = turns(&["plan it", "continue", "continue", "thanks"]);
    assert_eq!(paired(&refs(&captured), &refs(&exported)), [(0, 0), (2, 3)]);
}

#[test]
fn pairs_keep_one_order_in_both_routes() {
    let captured = turns(&["a", "b", "c", "d"]);
    let exported = turns(&["b", "a", "c", "", "d"]);
    assert_eq!(
        paired(&refs(&captured), &refs(&exported)),
        [(1, 0), (2, 2), (3, 4)]
    );
}

#[test]
fn empty_prompts_are_never_paired() {
    assert!(paired(&refs(&turns(&[""])), &refs(&turns(&[""]))).is_empty());
}

#[test]
fn hermes_leaves_repeated_or_different_messages_unpaired() {
    fn candidates(messages: &[(&str, &[(&'static str, i64)])]) -> Vec<DuplicateCandidate> {
        messages
            .iter()
            .enumerate()
            .map(|(i, (role, pieces))| DuplicateCandidate {
                pk: i as i64,
                id: i.to_string(),
                text: Some(TextMessage {
                    role: role.to_string(),
                    pieces: pieces.to_vec(),
                }),
            })
            .collect()
    }
    let db = candidates(&[
        ("user", &[("text", 1)]),
        ("user", &[("text", 8)]),
        ("user", &[("text", 8)]),
        ("assistant", &[("thinking", 2), ("text", 3)]),
        ("assistant", &[("text", 4)]),
    ]);
    let snapshot = candidates(&[
        ("user", &[("text", 1)]),
        ("user", &[("text", 8)]),
        ("assistant", &[("text", 3), ("thinking", 2)]),
        ("assistant", &[("text", 4)]),
        ("user", &[("text", 9)]),
    ]);
    assert_eq!(hermes_pairs(&snapshot, &db), [(0, 0), (3, 4)]);
}

/// SQLite page reads, rather than preparation callbacks or elapsed time.
#[allow(unsafe_code)]
fn page_reads(conn: &Connection) -> i32 {
    let (mut current, mut peak) = (0, 0);
    // SAFETY: this connection owns the handle throughout this status read.
    let result = unsafe {
        rusqlite::ffi::sqlite3_db_status(
            conn.handle(),
            rusqlite::ffi::SQLITE_DBSTATUS_CACHE_MISS,
            &mut current,
            &mut peak,
            1,
        )
    };
    assert_eq!(result, rusqlite::ffi::SQLITE_OK);
    current
}

#[test]
fn unmarked_sessions_do_not_read_all_message_rows_and_marks_without_capture_clear() {
    use crate::fixture::writer::{WriterArchive, message_in};
    use polylogue_model::{Role, Session, SessionId, SessionKind};
    // Two sessions of 256 prompts each, every row large enough that their
    // rows exceed the reading connection's cache: a 2 KB production record
    // stays on the message row.
    let mut fixture = WriterArchive::new();
    let kept = "x".repeat(2048);
    fixture.write_many(
        ["gemini:withdrawn", "gemini:other"]
            .into_iter()
            .map(|id| {
                let messages = (1..=256)
                    .map(|i| {
                        let mut m = message_in(id, &format!("{id}-{i}"), Role::User, i, vec![]);
                        m.production.phase = Some(kept.clone());
                        m
                    })
                    .collect();
                (
                    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
                    messages,
                )
            })
            .collect(),
    );
    let sessions = ["gemini:withdrawn", "gemini:other"].map(|id| fixture.session_pk(id));
    let conn = crate::archive::open_read(&fixture.archive.index_db()).unwrap();
    conn.pragma_update(None, "cache_size", -64).unwrap();
    conn.execute_batch("PRAGMA shrink_memory").unwrap();
    page_reads(&conn);
    // Independent old access path: identical rows, without the sparse index.
    let old: HashMap<i64, String> = conn
        .prepare(
            "SELECT pk,duplicate_of FROM message INDEXED BY message_session
         WHERE session_pk=?1 AND duplicate_of IS NOT NULL",
        )
        .unwrap()
        .query_map([sessions[0]], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let old_reads = page_reads(&conn);
    assert!(old.is_empty());
    conn.execute_batch("PRAGMA shrink_memory").unwrap();
    page_reads(&conn);
    let changes = |session| compute(&conn, session).unwrap().0;
    assert!(changes(sessions[0]).is_empty());
    let current_reads = page_reads(&conn);
    assert!(
        old_reads > 128,
        "fixture must exceed its SQLite cache: {old_reads}"
    );
    assert!(
        current_reads * 8 < old_reads,
        "old={old_reads}, current={current_reads}"
    );

    let index = crate::archive::open_write(&fixture.archive.index_db(), 64).unwrap();
    let marked: Vec<i64> = index
        .prepare("SELECT pk FROM message WHERE session_pk=?1 ORDER BY pk LIMIT 2")
        .unwrap()
        .query_map([sessions[0]], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    index.execute("UPDATE message SET duplicate_of='gemini:original',duplicate_reason='capture' WHERE pk IN (?1,?2)",params![marked[0],marked[1]]).unwrap();
    index
        .execute(
            "UPDATE message SET duplicate_of='gemini:elsewhere' WHERE session_pk=?1",
            [sessions[1]],
        )
        .unwrap();
    // No current capture membership remains, but its old marks must be cleared.
    let expected: Vec<_> = marked.iter().map(|pk| (*pk, None)).collect();
    assert_eq!(changes(sessions[0]), expected);
    let tx = index.unchecked_transaction().unwrap();
    apply(&tx, &expected).unwrap();
    tx.commit().unwrap();
    assert!(changes(sessions[0]).is_empty());
    let remaining: i64 = index
        .query_row(
            "SELECT count(*) FROM message WHERE session_pk=?1 AND duplicate_of IS NOT NULL",
            [sessions[1]],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        remaining, 256,
        "clearing one session preserves the other's marks"
    );
}

mod routes {
    use crate::fixture::writer::{WriterArchive, message_in};
    use polylogue_model::{Block, MessageRow, Output, Role, Session, SessionId, SessionKind};

    const SESSION: &str = "gemini:routes";

    fn session() -> Session {
        Session::new(SessionId::parse(SESSION).unwrap(), SessionKind::Main)
    }

    /// One turn under message IDs that start with `prefix`.
    fn turn(prefix: &str) -> Vec<polylogue_model::Message> {
        let text = |t: &str| vec![Block::Text { text: t.into() }];
        vec![
            message_in(
                SESSION,
                &format!("{SESSION}-{prefix}-prompt"),
                Role::User,
                1,
                text("How do tides form?"),
            ),
            message_in(
                SESSION,
                &format!("{SESSION}-{prefix}-reply"),
                Role::Assistant,
                2,
                text("The moon's gravity pulls the oceans."),
            ),
        ]
    }

    fn capture(f: &mut WriterArchive, input: &str, prefix: &str, page_text: bool) {
        f.write_output(
            input,
            "browser-capture",
            &format!("/p/{input}"),
            Output {
                sessions: vec![session()],
                messages: turn(prefix)
                    .into_iter()
                    .enumerate()
                    .map(|(n, message)| MessageRow {
                        response: None,
                        page_text,
                        id_kind: polylogue_model::IdKind::Native,
                        offset: n as u64,
                        end: n as u64 + 1,
                        message,
                        attributes: Default::default(),
                    })
                    .collect(),
                ..Default::default()
            },
            2,
        );
    }

    fn marks(f: &WriterArchive) -> Vec<(String, String)> {
        f.rows("SELECT id, duplicate_of FROM message WHERE duplicate_of IS NOT NULL ORDER BY id")
            .into_iter()
            .map(|r| {
                (
                    r["id"]
                        .as_str()
                        .unwrap()
                        .strip_prefix("gemini:routes-")
                        .unwrap()
                        .to_owned(),
                    r["duplicate_of"]
                        .as_str()
                        .unwrap()
                        .strip_prefix("gemini:routes-")
                        .unwrap()
                        .to_owned(),
                )
            })
            .collect()
    }

    fn pairs(of: &[(&str, &str)]) -> Vec<(String, String)> {
        of.iter().map(|(a, b)| ((*a).into(), (*b).into())).collect()
    }

    #[test]
    fn a_data_call_capture_is_shown_over_its_takeout_copy() {
        for capture_first in [false, true] {
            let mut f = WriterArchive::new();
            if capture_first {
                capture(&mut f, "capture", "data", false);
            }
            f.write_export_from("export", "gemini-app", session(), turn("takeout"));
            if !capture_first {
                capture(&mut f, "capture", "data", false);
            }
            assert_eq!(
                marks(&f),
                pairs(&[
                    ("takeout-prompt", "data-prompt"),
                    ("takeout-reply", "data-reply")
                ])
            );
        }
    }

    #[test]
    fn page_text_turns_name_their_data_call_counterparts() {
        let mut f = WriterArchive::new();
        capture(&mut f, "page", "page", true);
        capture(&mut f, "data", "data", false);
        assert_eq!(
            marks(&f),
            pairs(&[("page-prompt", "data-prompt"), ("page-reply", "data-reply")])
        );
    }

    #[test]
    fn a_page_text_capture_still_yields_to_the_takeout_copy() {
        let mut f = WriterArchive::new();
        f.write_export_from("export", "gemini-app", session(), turn("takeout"));
        capture(&mut f, "page", "page", true);
        assert_eq!(
            marks(&f),
            pairs(&[
                ("page-prompt", "takeout-prompt"),
                ("page-reply", "takeout-reply")
            ])
        );
    }

    #[test]
    fn the_sources_own_record_stays_shown_over_a_data_call_capture() {
        let mut f = WriterArchive::new();
        f.write_from("live", session(), turn("record"));
        capture(&mut f, "capture", "data", false);
        assert_eq!(
            marks(&f),
            pairs(&[
                ("data-prompt", "record-prompt"),
                ("data-reply", "record-reply")
            ])
        );
    }

    #[test]
    fn all_three_routes_show_the_data_call_turn() {
        let mut f = WriterArchive::new();
        f.write_export_from("export", "gemini-app", session(), turn("takeout"));
        capture(&mut f, "page", "page", true);
        capture(&mut f, "data", "data", false);
        assert_eq!(
            marks(&f),
            pairs(&[
                ("page-prompt", "data-prompt"),
                ("page-reply", "data-reply"),
                ("takeout-prompt", "data-prompt"),
                ("takeout-reply", "data-reply"),
            ])
        );
    }
}
