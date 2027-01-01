use super::*;
use polylogue_testkit::{ClaudeHome, claude_user};

pub(super) fn continuation_refuses_the_pre_logical_session_compiler(w: &WriterArchive) {
    let text = "sessions | sort by id";
    let mut request = ask(text);
    request.page_size = Some(1);
    let first = run_q(w, request).unwrap();
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let request = ask(text);
    let opts = execution_options(&reader, &request, 1).unwrap();
    let query_id = polylogue_query::compile(text, &opts).unwrap().query_id();
    let seal = CursorSeal::new(reader.cursor_key().unwrap());
    let mut cursor = page::open(
        first["next"].as_str().unwrap(),
        &seal,
        query_id,
        &reader.read_position().unwrap(),
        reader.index_identity().unwrap(),
        &opts,
    )
    .unwrap();
    let mut current = ask(text);
    current.page_size = Some(1);
    current.cursor = first["next"].as_str();
    let continued = run_q(w, current).unwrap();
    assert_eq!(continued["outcome"], "rows");
    assert_eq!(continued["rows"].as_array().unwrap().len(), 1);

    // This is an authentic predecessor cursor, not an invalid signature.
    cursor
        .context
        .versions
        .insert("compiler".into(), "shared-query-v4".into());
    let legacy = seal.seal(&cursor).unwrap().as_str().to_owned();
    let mut resumed = ask(text);
    resumed.page_size = Some(1);
    resumed.cursor = Some(&legacy);
    assert_eq!(run_q(w, resumed).unwrap_err().code(), "stale_cursor");
}

pub(super) fn count_execution_plans_do_not_change_page_cursor_binding(w: &WriterArchive) {
    let mut request = ask("messages where chrono");
    request.page_size = Some(1);
    let first = run_q(w, request).unwrap();
    let mut request = ask("messages where chrono");
    request.page_size = Some(1);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = execution_options(&reader, &request, 1).unwrap();
    let query_id = reader
        .prepare_query_plan(request.text, &opts)
        .unwrap()
        .query_id();
    let seal = CursorSeal::new(reader.cursor_key().unwrap());
    let cursor = page::open(
        first["next"].as_str().unwrap(),
        &seal,
        query_id,
        &reader.read_position().unwrap(),
        reader.index_identity().unwrap(),
        &opts,
    )
    .unwrap();
    opts.clock = cursor.context.clock.clone();
    opts.random_seed = Some(cursor.context.random_seed);
    let mut program = polylogue_store::query::compile(request.text, &opts).unwrap();
    page::place(&cursor, &program, &opts, false).unwrap();
    // Execution-plan spelling does not define the query's identity.
    program.statements =
        polylogue_store::query::Statements::derived("SELECT 1 AS _pk WHERE 0".into(), None, None);
    page::place(&cursor, &program, &opts, false).unwrap();
    let other = reader
        .prepare_query_plan("messages where chrono | limit 1", &opts)
        .unwrap();
    assert_ne!(query_id, other.query_id());
}

fn page(home: &ClaudeHome, cursor: Option<&str>) -> Result<Value, Failure> {
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let mut request = ask("sessions | sort by id");
    request.page_size = Some(2);
    request.cursor = cursor;
    run(&reader, request)
}

#[test]
fn writes_between_pages_neither_refuse_nor_repeat_rows() {
    let home = ClaudeHome::new();
    for session in ["a", "b", "c"] {
        home.append(
            &format!("{session}.jsonl"),
            &claude_user(&format!("{session}1"), session, "synthetic prompt"),
        );
    }
    let (mut engine, _lock) = home.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let first = page(&home, None).unwrap();
    assert_eq!(first["count"], 3);
    assert_eq!(first["rows"][0]["id"], "claude-code:a");
    assert_eq!(first["rows"][1]["id"], "claude-code:b");
    let cursor = first["next"].as_str().unwrap();
    // One session sorts before the cursor, one after it.
    home.append("aa.jsonl", &claude_user("aa1", "aa", "new earlier prompt"));
    home.append("d.jsonl", &claude_user("d1", "d", "new later prompt"));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let second = page(&home, Some(cursor)).unwrap();
    assert_eq!(second["count"], 5);
    let ids: Vec<&str> = second["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["claude-code:c", "claude-code:d"]);
    assert!(second["next"].is_null());
}

pub(super) fn pages_cover_every_shape_and_allow_new_page_sizes_and_the_original_clock(
    w: &WriterArchive,
) {
    for query in [
        "kind:* | sort by id",
        "kind:*",
        "messages | sort by model desc",
        "messages | distinct",
        "tool_calls | group by action | count",
        "sessions where exists tool_calls(action:shell) | matches",
        "sessions where exists tool_calls(action:shell) | matches | sort by step.command desc",
        "sessions where seq(action:shell -> action:shell) | matches",
    ] {
        let mut request = ask(query);
        request.page_size = Some(2);
        let first = run_q(w, request).unwrap();
        let count = first["count"].as_u64().unwrap();
        let mut rows = first["rows"].as_array().unwrap().clone();
        let mut cursor = first["next"].as_str().map(str::to_owned);
        let mut size = 1;
        while let Some(next) = cursor {
            let mut request = ask(query);
            request.cursor = Some(&next);
            request.page_size = Some(size);
            size += 1;
            std::sync::Arc::make_mut(&mut request.context).clock.now = request
                .context
                .clock
                .now
                .checked_add(jiff::SignedDuration::from_millis(DAY))
                .unwrap();
            let page = run_q(w, request).unwrap();
            assert_eq!(page["count"], count, "{query}");
            assert_eq!(page["resolved"], first["resolved"], "{query}");
            rows.extend(page["rows"].as_array().unwrap().iter().cloned());
            cursor = page["next"].as_str().map(str::to_owned);
        }
        assert_eq!(rows.len() as u64, count, "{query}");
        assert_eq!(
            rows,
            run_q(
                w,
                QueryRequest {
                    page_size: Some(count.max(1)),
                    ..ask(query)
                }
            )
            .unwrap()["rows"]
                .as_array()
                .unwrap()
                .clone(),
            "{query}"
        );
    }
}

pub(super) fn continuation_binds_fields_zone_day_and_options(w: &WriterArchive) {
    let mut first = ask("kind:*");
    first.page_size = Some(1);
    let result = run_q(w, first).unwrap();
    let cursor = result["next"].as_str().unwrap();
    let fields = vec!["id".to_owned()];
    for changed in [
        "fields",
        "caller",
        "zone",
        "day-start",
        "embeddings",
        "why",
        "selection",
    ] {
        let mut request = ask("kind:*");
        request.cursor = Some(cursor);
        match changed {
            "fields" => request.fields = &fields,
            "caller" => request.session = Some("claude-code:different-caller".into()),
            "zone" => {
                std::sync::Arc::make_mut(&mut request.context).clock.day =
                    fixture_clock(0, "Europe/Warsaw", 0).day
            }
            "day-start" => {
                std::sync::Arc::make_mut(&mut request.context).clock.day = DaySetting::new(
                    request.context.clock.day.zone().clone(),
                    jiff::civil::Time::constant(4, 0, 0, 0),
                )
                .unwrap();
            }
            "embeddings" => request.embeddings = true,
            "why" => request.why = true,
            "selection" => request.text = "kind:* | limit 4",
            _ => unreachable!(),
        }
        assert_eq!(
            run_q(w, request).unwrap_err().code(),
            if matches!(changed, "zone" | "day-start") {
                "stale_cursor"
            } else {
                "invalid_query"
            },
            "{changed}"
        );
    }
}

#[test]
fn edits_continue_after_the_last_row_and_rebuilds_retire_the_cursor() {
    for rebuild in [false, true] {
        let home = ClaudeHome::new();
        for session in ["a", "b", "c"] {
            home.append(
                &format!("{session}.jsonl"),
                &claude_user(&format!("{session}1"), session, "before"),
            );
        }
        let (mut engine, lock) = home.engine(64 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let first = page(&home, None).unwrap();
        let cursor = first["next"].as_str().unwrap();
        if rebuild {
            drop(engine);
            drop(lock);
            polylogue_testkit::delete_index(&home.root);
            let (mut reopened, _lock) = home.engine(64 << 20);
            let rebuilt = reopened.run_until_idle().unwrap();
            assert!(rebuilt.errors.is_empty(), "{:?}", rebuilt.errors);
            // A cursor from an earlier index instance is `stale_cursor`
            // (docs/query.md, Paging, Refusals).
            assert_eq!(
                page(&home, Some(cursor)).unwrap_err().code(),
                "stale_cursor"
            );
            assert_eq!(page(&home, None).unwrap()["rows"][0]["id"], "claude-code:a");
        } else {
            std::fs::write(
                home.file("b.jsonl"),
                claude_user("b1", "b", "after exact rewrite"),
            )
            .unwrap();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
            assert_eq!(
                page(&home, Some(cursor)).unwrap()["rows"][0]["id"],
                "claude-code:c"
            );
        }
    }
}

#[test]
fn daemon_reopen_preserves_cursor_key_and_continues_the_page() {
    let home = ClaudeHome::new();
    for session in ["a", "b", "c"] {
        home.append(
            &format!("{session}.jsonl"),
            &claude_user(&format!("{session}1"), session, "synthetic prompt"),
        );
    }
    let (mut engine, lock) = home.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let first = page(&home, None).unwrap();
    let cursor = first["next"].as_str().unwrap();
    drop(engine);
    drop(lock);
    let (mut reopened, _lock) = home.engine(64 << 20);
    assert!(reopened.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        page(&home, Some(cursor)).unwrap()["rows"][0]["id"],
        "claude-code:c"
    );
}

fn fixture_query(
    fixture: &WriterArchive,
    text: &str,
    cursor: Option<&str>,
    size: u64,
) -> Result<Value, Failure> {
    let pool = fixture.reads().unwrap();
    let mut request = ask(text);
    request.cursor = cursor;
    request.page_size = Some(size);
    run(&pool.reader().unwrap(), request)
}

/// Sessions `a`, `b` and `c`, one prompt each.
fn three_sessions() -> Vec<(Session, Vec<Message>)> {
    ["a", "b", "c"]
        .into_iter()
        .map(|name| {
            let id = format!("claude-code:{name}");
            let prompt = msg(
                &id,
                &format!("claude-code:{name}1"),
                Role::User,
                &format!("derived {name}"),
                None,
            );
            (session(&id), vec![prompt])
        })
        .collect()
}

#[test]
fn derived_rows_between_pages_continue_the_pages_and_report_each_session_once() {
    // The sessions' rows are written while the summary worker is held, so
    // their summaries are derived between the two pages.
    let mut fixture = WriterArchive::new();
    let pause = fixture.writer.sender().pause_summary_for_test();
    for (session, messages) in three_sessions() {
        let input = format!("input-{}", session.id.native().as_str());
        fixture.write_from_underived(&input, session, messages);
    }
    pause.wait().unwrap();
    let first = fixture_query(&fixture, "sessions | sort by id", None, 1).unwrap();
    let page_cursor = first["next"].as_str().unwrap().to_owned();
    let change_cursor = first["read_position"]["cursor"]
        .as_str()
        .unwrap()
        .to_owned();
    pause.release();
    fixture.writer.summarize().unwrap();
    assert_eq!(
        fixture_query(&fixture, "sessions | sort by id", Some(&page_cursor), 1).unwrap()["rows"][0]
            ["id"],
        "claude-code:b"
    );
    let changes = fixture_query(
        &fixture,
        &format!("feed where after:{change_cursor}"),
        None,
        100,
    )
    .unwrap();
    assert_eq!(changes["count"], 3);
    assert!(
        changes["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["kind"] == "session")
    );
    let current = fixture_query(&fixture, "sessions | sort by id", None, 100).unwrap();
    assert_eq!(current["rows"][0]["title"], "derived a");
    let finished = changes["read_position"].clone();
    assert_eq!(fixture.writer.summarize().unwrap(), 0);
    let after = fixture_query(
        &fixture,
        &format!("feed where after:{}", finished["cursor"].as_str().unwrap()),
        None,
        100,
    )
    .unwrap();
    assert_eq!(after["count"], 0);
    assert_eq!(after["read_position"], finished);
}

#[test]
fn search_text_committed_between_pages_continues_without_reporting_a_session_edit() {
    let mut fixture = WriterArchive::new();
    for (session, messages) in three_sessions() {
        fixture.write_session(session, messages);
    }
    let first = fixture_query(&fixture, "sessions | sort by id", None, 1).unwrap();
    // Search work queued for text already stored, as a re-parse queues it,
    // with no change to any session's records. The writer's search threads
    // settle the queue on their own schedule, so the queued state between
    // the pages is made directly in the index's queue; the writer settles it.
    let queued = polylogue_store::archive::open_write(
        &fixture.archive.index_db(),
        polylogue_store::archive::cache::SETUP,
    )
    .unwrap()
    .execute(
        "INSERT INTO prose_pending(owner, change, replaced)
         SELECT pk * 2, 1, 0 FROM block WHERE text_id IS NOT NULL AND kind = 'text' LIMIT 1",
        [],
    )
    .unwrap();
    assert_eq!(queued, 1);
    fixture.writer.finish_search().unwrap();
    assert_eq!(
        fixture_query(&fixture, "sessions | sort by id", first["next"].as_str(), 1).unwrap()["rows"]
            [0]["id"],
        "claude-code:b"
    );
    let changes = fixture_query(
        &fixture,
        &format!(
            "feed where after:{}",
            first["read_position"]["cursor"].as_str().unwrap()
        ),
        None,
        100,
    )
    .unwrap();
    assert_eq!(
        changes["count"], 0,
        "index availability did not edit session records"
    );
    assert!(
        changes["read_position"]["index"].as_i64().unwrap()
            > first["read_position"]["index"].as_i64().unwrap()
    );
    fixture.writer.finish_search().unwrap();
    assert_eq!(
        fixture_query(&fixture, "sessions", None, 100).unwrap()["read_position"],
        changes["read_position"]
    );
}

pub(super) fn random_selection_count_rows_and_pages_use_one_resolved_seed(w: &WriterArchive) {
    for query in [
        "kind:* | sort by random | limit 6 | where origin:claude-code",
        "kind:* | group by origin | count | sort by random",
        "feed | sort by random",
    ] {
        let mut request = ask(query);
        request.page_size = Some(1);
        let first = run_q(w, request).unwrap();
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let request = ask(query);
        let options = execution_options(&reader, &request, 0).unwrap();
        let query_id = polylogue_query::compile(query, &options)
            .unwrap()
            .query_id();
        let seal = CursorSeal::new(reader.cursor_key().unwrap());
        let seed = page::open(
            first["next"].as_str().unwrap(),
            &seal,
            query_id,
            &reader.read_position().unwrap(),
            reader.index_identity().unwrap(),
            &options,
        )
        .unwrap()
        .context
        .random_seed;
        let reference = query.replace("random", &format!("random({seed})"));
        let expected = q(w, &reference);
        assert_eq!(first["count"], expected["count"], "{query}");
        let mut rows = first["rows"].as_array().unwrap().clone();
        let mut cursor = first["next"].as_str().map(str::to_owned);
        while let Some(next) = cursor {
            let mut request = ask(query);
            request.cursor = Some(&next);
            request.page_size = Some(2);
            let page = run_q(w, request).unwrap();
            assert_eq!(page["count"], expected["count"], "{query}");
            rows.extend(page["rows"].as_array().unwrap().iter().cloned());
            cursor = page["next"].as_str().map(str::to_owned);
        }
        assert_eq!(
            rows,
            expected["rows"].as_array().unwrap().clone(),
            "{query}"
        );
    }
}

#[test]
fn near_ranked_pages_continue_like_any_other() {
    let w = morrow();
    let s = similarity(&w, "%agent-a7f3%");
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&s));
    let text = "kind:* similar:\"synthetic ranking\"";
    let mut whole = ask(text);
    whole.page_size = Some(100);
    whole.embeddings = true;
    whole.near = Some(&near);
    let expected = run_q(&w, whole).unwrap();
    assert_eq!(expected["count"], 8);
    let mut first = ask(text);
    first.page_size = Some(3);
    first.embeddings = true;
    first.near = Some(&near);
    let first = run_q(&w, first).unwrap();
    let mut rows = first["rows"].as_array().unwrap().clone();
    let mut cursor = first["next"].as_str().map(str::to_owned);
    while let Some(next) = cursor {
        let mut request = ask(text);
        request.page_size = Some(3);
        request.embeddings = true;
        request.near = Some(&near);
        request.cursor = Some(&next);
        let page = run_q(&w, request).unwrap();
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert_eq!(&rows, expected["rows"].as_array().unwrap());
}

pub(super) fn page_cursor_carries_no_query_or_caller_text_and_rejects_other_shapes(
    w: &WriterArchive,
) {
    use base64::Engine as _;

    let text = "sessions where title:\"opaque private marker\" OR kind:*";
    let mut request = ask(text);
    request.page_size = Some(1);
    request.session = Some("claude-code:private-caller-marker".into());
    let first = run_q(w, request).unwrap();
    let cursor = first["next"].as_str().unwrap();
    let bytes: Vec<u8> = cursor
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    let encoded = String::from_utf8_lossy(&bytes);
    assert!(!encoded.contains(text));
    assert!(!encoded.contains("private marker"));
    assert!(!encoded.contains("private-caller-marker"));
    let old = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(br#"{"offset":1,"now":0,"query":"old"}"#);
    let mut request = ask("sessions");
    request.cursor = Some(&old);
    assert_eq!(run_q(w, request).unwrap_err().code(), "invalid_query");
}

/// Each page of `text` by `size`, read now, continuing after `cursor`.
fn next_page(w: &WriterArchive, text: &str, size: u64, cursor: Option<&str>) -> Value {
    let mut request = ask(text);
    request.page_size = Some(size);
    request.cursor = cursor;
    run_q(w, request).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

/// The `id` of each row: a session's or a message's.
fn row_ids(v: &Value) -> Vec<String> {
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_owned())
        .collect()
}

/// Sessions written between pages, one sorting before every row and one
/// after, in each order (time, a number, a random order) and page sizes
/// 1, 2 and 7: every row there on the first page appears exactly once, no
/// new row that sorts before the last row shown appears, and each page
/// counts the rows there now.
#[test]
fn rows_written_between_pages_continue_after_the_last_row_shown() {
    for text in [
        "sessions where kind:*",
        "sessions where kind:* | sort by messages desc",
        "sessions where kind:* | sort by random(5)",
        "messages where active:*",
        "messages where active:* | sort by at desc",
    ] {
        for size in [1, 2, 7] {
            let mut w = morrow();
            let before = row_ids(&next_page(&w, text, 1 << 40, None));
            let first = next_page(&w, text, size, None);
            let mut shown = row_ids(&first);
            assert!(first["next"].is_string(), "{text} by {size}: {first}");
            let mut cursor = first["next"].as_str().unwrap().to_owned();
            for (name, day, messages) in [("new-early", -5, 9), ("new-late", 20, 1)] {
                let id = format!("claude-code:{name}");
                let new = (0..messages)
                    .map(|n| {
                        msg(
                            &id,
                            &format!("claude-code:{name}-{n}"),
                            Role::User,
                            "new",
                            at(day, 9),
                        )
                    })
                    .collect();
                w.write_session(
                    session_with(&id, SessionKind::Main, None, None, at(day, 9)),
                    new,
                );
            }
            let now = row_ids(&next_page(&w, text, 1 << 40, None));
            let last_shown = now.iter().position(|id| Some(id) == shown.last()).unwrap();
            loop {
                let page = next_page(&w, text, size, Some(&cursor));
                assert_eq!(page["count"], now.len() as u64, "{text} by {size}");
                shown.extend(row_ids(&page));
                match page["next"].as_str() {
                    Some(next) => cursor = next.to_owned(),
                    None => break,
                }
            }
            for id in &before {
                let times = shown.iter().filter(|s| *s == id).count();
                assert_eq!(times, 1, "{text} by {size}: {id} shown {times} times");
            }
            for id in now[..last_shown].iter().filter(|id| !before.contains(id)) {
                assert!(
                    !shown.contains(id),
                    "{text} by {size}: {id} sorts before the last row shown"
                );
            }
        }
    }
}

/// A session that sorts after the last row shown and changes between pages
/// moves before the cursor: reading on cannot show it, so the next page
/// says the archive changed and names it. Every session whose order
/// values stayed is still shown exactly once, and a page read on while
/// nothing changed carries no such note.
#[test]
fn a_session_moved_before_the_cursor_is_named_on_the_next_page() {
    let text = "sessions where kind:*";
    let note = |page: &Value| -> Option<String> {
        page["notes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .find(|note| note.starts_with("the archive changed since the first page"))
            .map(str::to_owned)
    };
    let mut w = morrow();
    let before = row_ids(&next_page(&w, text, 1 << 40, None));
    assert!(before.len() > 3, "{before:?}");
    let first = next_page(&w, text, 1, None);
    let cursor = first["next"].as_str().unwrap().to_owned();
    assert_eq!(note(&next_page(&w, text, 1, Some(&cursor))), None);
    // The oldest session gains the newest message.
    let moved = before.last().unwrap().clone();
    w.write_session(
        session_with(&moved, SessionKind::Main, None, None, at(-30, 9)),
        vec![msg(
            &moved,
            &format!("{moved}-late"),
            Role::User,
            "late",
            at(30, 9),
        )],
    );
    assert_eq!(
        row_ids(&next_page(&w, text, 1 << 40, None)).first(),
        Some(&moved)
    );
    let mut shown = row_ids(&first);
    let mut cursor = Some(cursor);
    let mut notes = vec![];
    while let Some(after) = cursor {
        let page = next_page(&w, text, 1, Some(&after));
        shown.extend(row_ids(&page));
        notes.extend(note(&page));
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert!(!shown.contains(&moved), "{shown:?}");
    for id in before.iter().filter(|id| **id != moved) {
        assert_eq!(
            shown.iter().filter(|s| *s == id).count(),
            1,
            "{id}: {shown:?}"
        );
    }
    assert!(!notes.is_empty());
    for note in &notes {
        assert!(note.ends_with(&format!(": {moved}")), "{note}");
    }
}

/// The note that a session moved before the cursor, for a page sorted by
/// title. A title is an authored annotation, which changes no indexed
/// session, so the cursor's authored position is what shows the change.
fn moved_note(page: &Value) -> Option<String> {
    page["notes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .find(|note| note.starts_with("the archive changed since the first page"))
        .map(str::to_owned)
}

#[test]
fn a_session_retitled_before_the_cursor_is_named_on_the_next_page() {
    let text = "sessions where kind:* | sort by title";
    let w = morrow();
    let before = row_ids(&next_page(&w, text, 1 << 40, None));
    assert!(before.len() > 3, "{before:?}");
    let first = next_page(&w, text, 1, None);
    let cursor = first["next"].as_str().unwrap().to_owned();
    let moved = before.last().unwrap().clone();
    w.note(
        "title",
        None,
        Some("!first by title"),
        &format!("session:{moved}"),
    );
    assert_eq!(
        row_ids(&next_page(&w, text, 1 << 40, None)).first(),
        Some(&moved)
    );
    let page = next_page(&w, text, 1, Some(&cursor));
    assert!(!row_ids(&page).contains(&moved));
    let note = moved_note(&page).expect("a note naming the retitled session");
    assert!(note.ends_with(&format!(": {moved}")), "{note}");
}

/// A listing in message time cannot reorder: it says nothing about the
/// archive changing between its pages.
#[test]
fn a_message_listing_in_time_order_has_no_moved_note() {
    let text = "messages";
    let mut w = morrow();
    let first = next_page(&w, text, 1, None);
    let cursor = first["next"].as_str().unwrap().to_owned();
    let session = row_ids(&q(&w, "sessions")).last().unwrap().clone();
    w.write_session(
        session_with(&session, SessionKind::Main, None, None, at(-30, 9)),
        vec![msg(
            &session,
            &format!("{session}-late"),
            Role::User,
            "late",
            at(30, 9),
        )],
    );
    assert_eq!(moved_note(&next_page(&w, text, 1, Some(&cursor))), None);
}

/// Pages of a query with relative times, each requested a little later
/// and across midnight, concatenate to the answer at the first page's
/// time: the cursor carries the time the first page resolved.
pub(super) fn pages_of_relative_times_keep_the_first_pages_clock(w: &WriterArchive) {
    // 2026-10-02 23:00 UTC.
    let first_now = OCT1 + DAY + 11 * 3_600_000;
    for text in [
        "since:7d",
        "messages where since:3d",
        "messages where at:today",
        "messages where at:yesterday",
        "tool_calls where since:7d",
    ] {
        let mut whole = ask(text);
        std::sync::Arc::make_mut(&mut whole.context).clock.now =
            jiff::Timestamp::from_millisecond(first_now).unwrap();
        whole.page_size = Some(1000);
        let whole = run_q(w, whole).unwrap();
        let mut rows = vec![];
        let mut cursor: Option<String> = None;
        let mut now = first_now;
        loop {
            let mut request = ask(text);
            std::sync::Arc::make_mut(&mut request.context).clock.now =
                jiff::Timestamp::from_millisecond(now).unwrap();
            request.page_size = Some(1);
            request.cursor = cursor.as_deref();
            let page = run_q(w, request).unwrap();
            assert_eq!(page["count"], whole["count"], "{text}");
            rows.extend(page["rows"].as_array().unwrap().iter().cloned());
            cursor = page["next"].as_str().map(str::to_owned);
            if cursor.is_none() {
                break;
            }
            now += 2 * 3_600_000;
        }
        assert_eq!(&rows, whole["rows"].as_array().unwrap(), "{text}");
    }
}

pub(super) fn continuation_refuses_changed_captured_ranking_inputs(w: &WriterArchive) {
    let mut request = ask("messages | sort by id");
    request.page_size = Some(1);
    request.ranking_identity = Some("synthetic-provider:vectors-a".into());
    let first = run_q(w, request).unwrap();
    let cursor = first["next"].as_str().unwrap();
    let mut same = ask("messages | sort by id");
    same.page_size = Some(1);
    same.cursor = Some(cursor);
    same.ranking_identity = Some("synthetic-provider:vectors-a".into());
    let continued = run_q(w, same).unwrap();
    assert_eq!(continued["outcome"], "rows");
    assert_eq!(continued["rows"].as_array().unwrap().len(), 1);
    let mut changed = ask("messages | sort by id");
    changed.page_size = Some(1);
    changed.cursor = Some(cursor);
    changed.ranking_identity = Some("synthetic-provider:vectors-b".into());
    assert_eq!(run_q(w, changed).unwrap_err().code(), "stale_cursor");
}

/// Vectors stored between pages, as the embedding fill stores them, change
/// neither a ranked listing's later pages nor their acceptance: a cursor
/// ranks the vectors its first page ranked.
#[test]
fn ranked_pages_continue_over_the_vectors_the_first_page_ranked() {
    let w = morrow();
    let first_vectors = vectors_for(&w, |session| session.contains("0002-4000"));
    let text = "messages where similar:\"synthetic ranking\"";
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&first_vectors));
    let mut whole = ask(text);
    whole.page_size = Some(1000);
    whole.embeddings = true;
    whole.near = Some(&near);
    let expected = run_q(&w, whole).unwrap();
    let mut first = ask(text);
    first.page_size = Some(2);
    first.embeddings = true;
    first.near = Some(&near);
    let first = run_q(&w, first).unwrap();
    let mut rows = first["rows"].as_array().unwrap().clone();
    let mut cursor = first["next"].as_str().map(str::to_owned);
    // Every other text gains a vector, loaded fresh for each later page.
    let newer = vectors_for(&w, |_| true);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        first_vectors
            .pinned(&reader, &newer.pin())
            .unwrap()
            .is_none()
    );
    assert_eq!(
        newer
            .pinned(&reader, &first_vectors.pin())
            .unwrap()
            .unwrap()
            .pin(),
        first_vectors.pin()
    );
    assert!(cursor.is_some(), "the listing must exercise continuation");
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&newer));
    while let Some(next) = cursor {
        let mut request = ask(text);
        request.page_size = Some(2);
        request.embeddings = true;
        request.near = Some(&near);
        request.cursor = Some(&next);
        let page = run_q(&w, request).unwrap_or_else(|f| panic!("{} {}", f.code(), f.message));
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert_eq!(&rows, expected["rows"].as_array().unwrap());
}

/// Every page of a `similar:` listing of `size` rows ranked through `near`,
/// with each later page ranked through `later`.
fn ranked_listing(
    w: &WriterArchive,
    size: u64,
    near: &NearFn<'_>,
    later: &NearFn<'_>,
) -> Vec<Value> {
    let text = "kind:* similar:\"synthetic ranking\"";
    let mut rows = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let mut request = ask(text);
        request.page_size = Some(size);
        request.embeddings = true;
        request.near = Some(if cursor.is_some() { later } else { near });
        request.cursor = cursor.as_deref();
        let page = run_q(w, request).unwrap_or_else(|f| panic!("{} {}", f.code(), f.message));
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        match page["next"].as_str() {
            Some(next) => cursor = Some(next.to_owned()),
            None => return rows,
        }
    }
}

/// A first page listed while the query vector could not be had continues in
/// that unranked order after the provider recovers, so no newly ranked row
/// moves before the cursor; a new listing uses the recovered ranking.
#[test]
fn a_degraded_first_page_keeps_its_order_after_the_provider_recovers() {
    let w = morrow();
    let s = similarity(&w, "%agent-a7f3%");
    let failing = |_: &str, _| {
        Err(polylogue_store::StoreError::Refused(
            polylogue_model::Reason::EmbeddingCallsOff {},
        ))
    };
    let working = |_: &str, _| Ok(std::sync::Arc::clone(&s));
    let degraded = ranked_listing(&w, 100, &failing, &failing);
    let ranked = ranked_listing(&w, 100, &working, &working);
    assert_eq!(degraded.len(), ranked.len());
    assert_ne!(degraded, ranked, "the ranking must reorder the listing");
    assert_eq!(ranked_listing(&w, 3, &failing, &working), degraded);
    assert_eq!(ranked_listing(&w, 3, &working, &working), ranked);
}

/// An empty answer names the one condition whose removal alone gives rows,
/// with those rows' count and, for `since:`, the latest time that matches;
/// a condition whose removal leaves it empty is not named.
pub(super) fn an_empty_answer_names_the_condition_that_emptied_it(w: &WriterArchive) {
    let matching = q(w, "sessions where origin:claude-code")["count"].clone();
    let empty = q(w, "sessions where origin:claude-code since:2030-01-01");
    assert_eq!(empty["outcome"], "empty", "{empty}");
    let emptied = empty["emptied_by"].as_array().unwrap();
    assert_eq!(emptied.len(), 1, "{empty}");
    assert_eq!(emptied[0]["clause"], "since:\"2030-01-01\"");
    assert_eq!(emptied[0]["matches"], matching);
    // The nearest bound matches: the latest physical activity among the
    // rows the other condition keeps.
    let nearest = emptied[0]["nearest"].as_str().unwrap();
    let at_nearest = q(
        w,
        &format!("sessions where origin:claude-code since:{nearest}"),
    );
    assert!(at_nearest["count"].as_u64().unwrap() > 0, "{at_nearest}");
    assert!(
        empty["notes"].as_array().unwrap().iter().any(|note| note
            .as_str()
            .unwrap()
            .starts_with("since:\"2030-01-01\" emptied")),
        "{empty}"
    );
    assert!(
        q(w, "sessions where origin:claude-code")
            .get("emptied_by")
            .is_none()
    );
}

/// A single tagged transcript crosses four full 256-row pages. The tag
/// belongs only to it, and its last message is the sole row on page five.
#[test]
fn an_authored_tag_selects_the_whole_long_session() {
    let id = "claude-code:long-transcript";
    let messages = (0..1025)
        .map(|i| {
            msg(
                id,
                &format!("claude-code:line-{i:04}"),
                Role::User,
                "line",
                Some(OCT1 + i),
            )
        })
        .collect();
    let w = written(vec![
        (session(id), messages),
        (
            session("claude-code:other"),
            vec![msg(
                "claude-code:other",
                "claude-code:excluded",
                Role::User,
                "other",
                Some(OCT1),
            )],
        ),
    ]);
    w.note(
        "tag",
        Some("review"),
        None,
        "session:claude-code:long-transcript",
    );
    assert_eq!(row_ids(&q(&w, "tag:review")), [id]);
    let mut cursor = None;
    for (first, last, len) in [
        ("0000", "0255", 256),
        ("0256", "0511", 256),
        ("0512", "0767", 256),
        ("0768", "1023", 256),
        ("1024", "1024", 1),
    ] {
        let page = next_page(
            &w,
            "tag:review | messages | sort by id",
            256,
            cursor.as_deref(),
        );
        let ids = row_ids(&page);
        assert_eq!(page["count"], 1025);
        assert_eq!(ids.len(), len);
        assert_eq!(ids[0], format!("claude-code:line-{first}"));
        assert_eq!(ids[len - 1], format!("claude-code:line-{last}"));
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert!(cursor.is_none());
}
