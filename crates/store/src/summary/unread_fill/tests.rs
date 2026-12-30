use super::*;
use crate::fixture::writer::{WriterArchive, message};
use polylogue_model::{Block, Message, Role};

fn said(session: &str, name: &str, at: i64) -> Message {
    let text = vec![Block::Text { text: name.into() }];
    message(name, session, Role::User, at, text)
}

fn count(w: &WriterArchive, sql: &str) -> i64 {
    crate::archive::open_read(&w.archive.index_db())
        .unwrap()
        .scalar(sql, [])
        .unwrap()
}

const LINES: &str = "SELECT count(*) FROM transcript_line";

/// A fill stopped halfway goes on after the restart, and its end gives the
/// rows of an index that was served throughout.
#[test]
fn a_fill_stopped_halfway_ends_with_the_rows_of_a_served_index() {
    let write = |w: &mut WriterArchive, names: &[&str]| {
        // More sessions and distinct relations than a test range. A
        // repeated parent names the same relation in both steps.
        for session in ["s", "t", "u", "v", "w"] {
            if session != "s" {
                w.links.push(crate::fixture::writer::link(
                    polylogue_model::LinkKind::Spawn,
                    "claude-code:s",
                    &format!("claude-code:{session}"),
                ));
            }
            let messages = names
                .iter()
                .enumerate()
                .map(|(n, name)| said(session, name, 1_000 * n as i64))
                .collect();
            w.write(session, messages);
        }
        w.writer.flush().unwrap();
    };
    let mut filled = WriterArchive::unread();
    write(&mut filled, &["one", "two"]);
    filled.restart_unread();
    write(&mut filled, &["three"]);
    assert_eq!(filled.writer.summarize().unwrap(), 0);
    assert_eq!(count(&filled, LINES), 0);
    let index = crate::archive::open_read(&filled.archive.index_db()).unwrap();
    assert!(!finished(&index).unwrap());

    filled.writer.index_filled();
    filled.writer.summarize().unwrap();
    assert!(finished(&index).unwrap());
    let mut served = WriterArchive::new();
    write(&mut served, &["one", "two"]);
    write(&mut served, &["three"]);
    served.writer.summarize().unwrap();
    let compared =
        crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
            .unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

/// An index that starts serving before its fill ended has every index
/// reads name, and still gets its transcripts when the fill ends.
#[test]
fn a_served_index_has_the_indexes_reads_name() {
    use crate::fixture::writer::event;
    use polylogue_model::{Precision, Timestamp};

    for resume_without_periods in [false, true] {
        let mut w = WriterArchive::unread();
        let mut interval = said("s", "one", 1_000);
        interval.at_precision = Some(Precision::Bounded);
        interval.at_until = Timestamp::from_unix_ms(1_500);
        let mut marker = event("claude-code:s", "sample", 2_000, None);
        marker.at_precision = Some(Precision::Bounded);
        marker.at_until = Timestamp::from_unix_ms(2_500);
        w.events = vec![marker];
        w.write("s", vec![interval, said("s", "two", 3_000)]);
        w.writer.flush().unwrap();
        let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
        assert_eq!(missing_indexes(&index).unwrap(), DEFERRED_INDEXES);
        if resume_without_periods {
            Connection::open(w.archive.index_db())
                .unwrap()
                .execute_batch("DROP INDEX message_period; DROP INDEX event_period;")
                .unwrap();
        }
        w.restart();
        assert_eq!(missing_indexes(&index).unwrap(), [""; 0]);
        w.writer.index_filled();
        w.writer.summarize().unwrap();
        assert!(count(&w, LINES) > 0);
        for table in ["message", "event"] {
            let sql = format!(
                "SELECT count(*) FROM {table} INDEXED BY {table}_period
                 WHERE at_until IS NOT NULL AND at_until - at = 500"
            );
            assert_eq!(count(&w, &sql), 1);
        }
    }
}

/// The end of a fill composes in several transactions. Stopped after any of
/// them, with more stated before it goes on, it ends with the rows of an
/// index that was served throughout.
#[test]
fn an_end_stopped_at_any_step_goes_on_from_there() {
    let first: Vec<String> = (0..20).map(|n| format!("m{n}")).collect();
    let later = ["m3", "m19", "later"];
    let write = |w: &mut WriterArchive, names: &[&str]| {
        for session in ["s", "t"] {
            let messages: Vec<_> = names
                .iter()
                .enumerate()
                .map(|(n, name)| said(session, &format!("{session}-{name}"), 1_000 * n as i64))
                .collect();
            let after = messages[messages.len() / 2].id.to_string();
            // Cross a commit boundary within the event pass as well.
            // A restart may find only a prefix of the projections.
            w.events = (0..8)
                .map(|n| {
                    crate::fixture::writer::event(
                        &format!("claude-code:{session}"),
                        names[0],
                        500 + n,
                        Some(&after),
                    )
                })
                .collect();
            w.write(session, messages);
        }
        w.writer.flush().unwrap();
    };
    let first: Vec<&str> = first.iter().map(String::as_str).collect();
    let mut served = WriterArchive::new();
    write(&mut served, &first);
    write(&mut served, &later);
    served.writer.summarize().unwrap();
    let mut stopped = 0;
    loop {
        let mut filled = WriterArchive::unread();
        write(&mut filled, &first);
        crate::fault::arm(
            "write.fill_step",
            "",
            crate::fault::Action::Fail,
            stopped,
            1,
        );
        filled.writer.index_filled();
        let ended = filled.writer.flush().unwrap().errors.is_empty();
        crate::fault::clear();
        filled.restart_unread();
        write(&mut filled, &later);
        filled.writer.index_filled();
        filled.writer.summarize().unwrap();
        let compared =
            crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
                .unwrap();
        assert!(
            compared.differences.is_empty(),
            "stopped at step {stopped}: {:?}",
            compared.differences
        );
        if ended {
            break;
        }
        stopped += 1;
    }
    // Names, at least two ranges of messages and one of events, and the rest.
    assert!(stopped >= 6, "{stopped} steps");
}

/// What a stopped composition committed is not composed again: however
/// often it is stopped, it takes the steps of one that was not, and the
/// one that failed.
#[test]
fn a_stopped_composition_repeats_no_finished_range() {
    let steps = |stops: &[u32]| {
        let mut filled = WriterArchive::unread();
        let messages = (0..40)
            .map(|n| said("s", &format!("m{n}"), 1_000 * n))
            .collect();
        filled.write("s", messages);
        filled.writer.flush().unwrap();
        let mut begun = 0;
        for skip in stops {
            crate::fault::clear();
            crate::fault::arm("write.fill_step", "", crate::fault::Action::Fail, *skip, 1);
            filled.writer.index_filled();
            assert!(!filled.writer.flush().unwrap().errors.is_empty());
            begun += skip;
            crate::fault::clear();
            filled.restart_unread();
        }
        crate::fault::arm(
            "write.fill_step",
            "",
            crate::fault::Action::Record,
            0,
            u32::MAX,
        );
        filled.writer.index_filled();
        filled.writer.summarize().unwrap();
        let last = crate::fault::recorded("write.fill_step").len() as u32;
        crate::fault::clear();
        assert_eq!(count(&filled, "SELECT count(*) FROM message"), 40);
        begun + last
    };
    let whole = steps(&[]);
    assert!(whole >= 6, "{whole} steps");
    assert_eq!(steps(&[4]), whole);
    assert_eq!(steps(&[3, 2]), whole);
}

/// A later range may contain both old statements and new messages.
/// Tied and decreasing times must still inherit the prefix maximum.
#[test]
fn repeated_sources_in_a_fill_share_their_rows_and_keep_their_order() {
    use crate::fixture::writer::sid;
    use polylogue_model::{Session, SessionKind};
    let write = |archive: &mut WriterArchive| {
        for source in ["first", "second", "third"] {
            let session = Session::new(sid("s"), SessionKind::Main);
            let mut rows = vec![
                said("s", "a", 100),
                said("s", "b", 90),
                said("s", "c", 100),
                said("s", "d", 105),
            ];
            rows.push(said("s", source, 80));
            // The same four events straddle ranges and occur again in
            // later inputs, next to one distinct event per input.
            archive.events = ["a", "b", "c", "d", source]
                .map(|kind| crate::fixture::writer::event("claude-code:s", kind, 120, None))
                .into();
            archive.write_from_underived(source, session, rows);
        }
        archive.writer.flush().unwrap();
    };
    let mut filled = WriterArchive::unread();
    write(&mut filled);
    filled.writer.index_filled();
    filled.writer.summarize().unwrap();
    assert_eq!(count(&filled, "SELECT count(*) FROM message"), 7);
    assert_eq!(count(&filled, "SELECT count(*) FROM event_parse"), 15);
    assert_eq!(count(&filled, "SELECT count(*) FROM event"), 7);
    assert_eq!(
        count(
            &filled,
            "SELECT count(*) FROM message_parse WHERE order_time=100"
        ),
        9
    );
    assert_eq!(
        count(
            &filled,
            "SELECT count(*) FROM message_parse WHERE order_time=105"
        ),
        6
    );
    let mut served = WriterArchive::new();
    write(&mut served);
    served.writer.summarize().unwrap();
    let compared =
        crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
            .unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

/// The hook lines two recorders wrote of one event, with an ID and without,
/// are one event however the index was made.
#[test]
fn a_fill_shows_an_event_two_recorders_wrote_once() {
    let write = |archive: &mut WriterArchive, source: &str, id: Option<&str>| {
        archive.events = ["again", "other"]
            .map(|prompt| {
                let mut line = crate::fixture::writer::event(
                    "claude-code:s",
                    "hook_user_prompt_submit",
                    1_000,
                    None,
                );
                line.data = serde_json::json!({ "prompt": prompt });
                if let Some(id) = id {
                    line.data["event_id"] = format!("{id}-{prompt}").into();
                }
                line
            })
            .into();
        let session = polylogue_model::Session::new(
            crate::fixture::writer::sid("s"),
            polylogue_model::SessionKind::Main,
        );
        archive.write_from_underived(source, session, vec![said("s", "one", 500)]);
        archive.writer.flush().unwrap();
    };
    crate::writer::session_rows::set_events_per_page(1);
    let mut served = WriterArchive::new();
    write(&mut served, "with", Some("a"));
    write(&mut served, "without", None);
    served.writer.summarize().unwrap();
    // Two pages of hook names. Stop before committing the second. If a
    // recorder adds a line matching the first page, reconsider that page.
    for late in [false, true] {
        let mut filled = WriterArchive::unread();
        write(&mut filled, "with", Some("a"));
        if !late {
            write(&mut filled, "without", None);
        }
        crate::fault::arm("write.fill_step", "", crate::fault::Action::Fail, 1, 1);
        filled.writer.index_filled();
        assert!(!filled.writer.flush().unwrap().errors.is_empty());
        crate::fault::clear();
        filled.restart_unread();
        let db = crate::archive::open_read(&filled.archive.index_db()).unwrap();
        assert!(matches!(naming_after(&db).unwrap(), Some(n) if n > 0));
        if late {
            write(&mut filled, "without", None);
            assert_eq!(naming_after(&db).unwrap(), Some(0));
        }
        drop(db);
        filled.writer.index_filled();
        filled.writer.summarize().unwrap();
        assert_eq!(count(&filled, "SELECT count(*) FROM event_parse"), 4);
        assert_eq!(count(&filled, "SELECT count(*) FROM event"), 2);
        let compared =
            crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
                .unwrap();
        assert!(
            compared.differences.is_empty(),
            "{:?}",
            compared.differences
        );
    }
}

/// Whichever range owns an event, it must see both the direct statement
/// and the one renamed by a session binding in the other range.
#[test]
fn an_event_shared_across_ranges_keeps_both_sources_after_renaming() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    for order in [["s", "copy"], ["copy", "s"]] {
        let mut w = WriterArchive::unread();
        for name in order {
            let mut session = Session::new(sid(name), SessionKind::Main);
            if name == "s" {
                session.aliases.push(sid("copy"));
            }
            w.events = (0..6)
                .map(|at| event(&format!("claude-code:{name}"), "sample", at, None))
                .collect();
            w.write_from_underived(name, session, vec![]);
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w.writer.index_filled();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w.writer.summarize().unwrap();
        assert_eq!(
            count(
                &w,
                "SELECT count(*) FROM event_parse WHERE shown_as IS NOT NULL"
            ),
            6
        );
        assert_eq!(count(&w, "SELECT count(*) FROM event"), 6);
        assert_eq!(
            count(
                &w,
                "SELECT count(*) FROM event e JOIN event_parse p ON coalesce(p.shown_as,p.event_id)=e.id"
            ),
            12
        );
    }
}

/// A first transcript crosses both cursor and staging boundaries, including
/// mixed blocks and calls. Its events come from the fold, while a serving
/// writer lays out the same units independently at composition.
#[test]
fn the_first_transcript_shares_the_fold_across_pages() {
    use crate::fixture::writer::{bash, event, prose};
    let write = |w: &mut WriterArchive| {
        let mut messages = Vec::new();
        for n in 0..300 {
            let at = 1_000 + i64::from(n) * 100;
            let mut prompt = prose("s", n, at, "a question");
            prompt[0].blocks.push(Block::Text {
                text: format!("part {n}"),
            });
            messages.extend(prompt);
            messages.extend(bash("s", n, at + 10, "cargo test", n % 3 != 0, "details"));
            w.events
                .push(event("claude-code:s", "sample", at + 20, None));
            let mut boundary = event("claude-code:s", "microcompaction", at + 21, None);
            boundary.data = serde_json::to_value(polylogue_model::MicrocompactionBoundary {
                removed_calls: vec![format!("t{n}")],
                ..Default::default()
            })
            .unwrap();
            w.events.push(boundary);
        }
        w.write_underived("s", messages);
        assert!(w.writer.flush().unwrap().errors.is_empty());
    };
    let mut filled = WriterArchive::unread();
    write(&mut filled);
    let before = super::super::lines::counted::now();
    filled.writer.index_filled();
    filled.writer.summarize().unwrap();
    let after = super::super::lines::counted::now();
    assert_eq!(after[0] - before[0], 0, "separate transcript event reads");
    assert_eq!(after[1] - before[1], 1_500, "each visible unit once");
    assert_eq!(count(&filled, LINES), 2_700);
    let mut served = WriterArchive::new();
    write(&mut served);
    served.writer.summarize().unwrap();
    let compared =
        crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
            .unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

/// Check work, not just row equality. A stopped transaction may repeat,
/// but a restart before publication must not revisit settled names.
#[test]
fn settlement_resumes_after_committed_links_documents_and_sessions() {
    use crate::fault::{self, Action};
    use polylogue_model::{Document, DocumentId, DocumentPurpose, DocumentRow, LinkKind, Output};

    fn populate(w: &mut WriterArchive) {
        let mut output = Output::default();
        for (i, id) in ["a", "b", "c", "d", "e"].into_iter().enumerate() {
            if id != "a" {
                w.links.push(crate::fixture::writer::link(
                    LinkKind::Spawn,
                    "claude-code:a",
                    &format!("claude-code:{id}"),
                ));
            }
            w.write(id, vec![said(id, id, 1000)]);
            let mut document = Document::new(
                DocumentId::parse(&format!("claude-ai:{id}")).unwrap(),
                DocumentPurpose::Context,
            );
            document.blocks.push(Block::Text { text: id.into() });
            output.documents.push(DocumentRow {
                document,
                offset: i as u64,
                end: i as u64 + 1,
            });
        }
        w.write_output("docs", "claude-ai", "docs", output, 5);
        w.writer.flush().unwrap();
    }

    // Four links, five documents, five sessions. Interrupt in each kind
    // (three names per test transaction), then after the final commit.
    for (point, skip, remaining) in [
        ("write.fill_name", 3, 11),
        ("write.fill_name", 7, 8),
        ("write.fill_name", 13, 2),
        ("write.fill_settled", 0, 0),
    ] {
        let mut filled = WriterArchive::unread();
        populate(&mut filled);
        fault::arm(point, "", Action::Fail, skip, 1);
        filled.writer.index_filled();
        assert!(!filled.writer.flush().unwrap().errors.is_empty());
        fault::clear();
        let db = crate::archive::open_read(&filled.archive.index_db()).unwrap();
        assert!(!finished(&db).unwrap());
        drop(db);
        filled.restart_unread();
        let mut served = WriterArchive::new();
        populate(&mut served);
        // Insert before the checkpoint. The ordinary update composes both
        // new names. Resuming by row count would shift the remaining range.
        if remaining == 2 {
            for w in [&mut served, &mut filled] {
                w.links.push(crate::fixture::writer::link(
                    LinkKind::Spawn,
                    "claude-code:0",
                    "claude-code:a",
                ));
                w.write("0", vec![said("0", "new", 2000)]);
            }
        }
        served.writer.summarize().unwrap();
        // Count visits even when reapplying a key would write nothing.
        fault::arm("write.fill_name", "", Action::Record, 0, u32::MAX);
        filled.writer.index_filled();
        filled.writer.summarize().unwrap();
        assert_eq!(fault::recorded("write.fill_name").len(), remaining);
        fault::clear();
        let compared =
            crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
                .unwrap();
        assert!(
            compared.differences.is_empty(),
            "{:?}",
            compared.differences
        );
    }
}

#[test]
fn restored_objects_use_the_last_step_and_the_whole_trigger() {
    let tables = "CREATE TABLE rows(k INTEGER, v TEXT); CREATE TABLE seen(v TEXT);";
    let declared = crate::schema::laid_out(&[
        tables,
        "CREATE INDEX by_value ON rows(k);
         CREATE TRIGGER remember AFTER INSERT ON rows BEGIN INSERT INTO seen VALUES ('old'); END;",
        "DROP INDEX by_value; DROP TRIGGER remember;
         CREATE INDEX by_value ON rows(v) WHERE v <> ';';
         CREATE TRIGGER remember AFTER INSERT ON rows BEGIN
           INSERT INTO seen VALUES ('before;'); INSERT INTO seen VALUES (new.v); END;",
    ])
    .unwrap();
    let resumed = crate::schema::laid_out(&[tables]).unwrap();
    restore_indexes(&resumed, &declared, &["by_value"]).unwrap();
    restore(&resumed, &declared, "trigger", "remember").unwrap();
    resumed
        .execute_batch("INSERT INTO rows VALUES (1, 'kept')")
        .unwrap();
    let column: String = resumed
        .scalar("SELECT name FROM pragma_index_info('by_value')", [])
        .unwrap();
    assert_eq!(column, "v");
    let values: String = resumed
        .scalar("SELECT group_concat(v, ' ' ORDER BY rowid) FROM seen", [])
        .unwrap();
    assert_eq!(values, "before; kept");
}

#[test]
fn checking_deferred_indexes_visits_unrelated_schema_objects_once() {
    fn check(extra: usize) -> u64 {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE sample(n INTEGER); CREATE TEMP TABLE shadow(n INTEGER);
                            CREATE INDEX temp.message_time ON shadow(n);",
        )
        .unwrap();
        for n in 0..extra {
            conn.execute_batch(&format!("CREATE INDEX unrelated_{n} ON sample(n)"))
                .unwrap();
        }
        conn.execute_batch(
            "CREATE INDEX event_time ON sample(n);
                            CREATE INDEX event_period ON sample(n);",
        )
        .unwrap();
        let (missing, steps) = crate::fixture::steps(&conn, |db| missing_indexes(db).unwrap());
        assert!(missing.contains(&"message_time"));
        assert!(missing.contains(&"message_period"));
        assert!(!missing.contains(&"event_time"));
        assert!(!missing.contains(&"event_period"));
        steps
    }
    let base = check(0);
    let more = check(100);
    // One sequential schema pass costs a handful of VM steps per object.
    // Repeating it for each missing index costs dozens per object.
    assert!(more - base < 2_000, "{base} to {more}");
}
