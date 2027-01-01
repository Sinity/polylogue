use super::*;
use polylogue_store::fault::{self, Action};
use std::time::{Duration, Instant};

#[test]
fn search_publication_separates_pinned_and_fresh_counts_before_settlement() {
    let mut archive = WriterArchive::new();
    // Settle earlier work before holding the one synthetic posting.
    archive.write("a", vec![prompt("a", "curlewnest settled")]);
    archive.writer.finish_search().unwrap();
    fault::clear();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    let summary = archive.writer.sender().pause_summary_for_test();
    archive.write_underived("b", vec![prompt("b", "curlewnest pending")]);
    summary.wait().unwrap();
    let pool = archive.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let text = "messages where curlewnest | sort by id";
    let before = run(&pinned, ask(text)).unwrap();
    assert_page(&before, &["claude-code:a"]);
    let before_search = pinned.search_position().unwrap();
    let non_search = pinned
        .prepare_query_selection(
            "messages | sort by id",
            &execution_options(&pinned, &ask(text), 0).unwrap(),
        )
        .unwrap();
    assert_eq!(
        pinned.query_count(non_search.program()).unwrap().unwrap().0,
        2
    );

    fault::arm("search.before_queue", "", Action::Hold, 0, 1);
    let (fresh, pinned_again) = std::thread::scope(|scope| {
        let finish = scope.spawn(|| archive.writer.finish_search());
        let release = fault::ReleaseOnDrop;
        fault::wait_held();
        let after = pool.reader().unwrap();
        assert_eq!(
            pinned.read_position().unwrap().index,
            after.read_position().unwrap().index,
        );
        assert_eq!(after.status().unwrap().search_pending, 1);
        assert_ne!(after.search_position().unwrap(), before_search);
        assert_eq!(pinned.search_position().unwrap(), before_search);
        assert_eq!(after.counted_query(non_search.program()).unwrap(), Some(2));
        let fresh = run(&after, ask(text)).unwrap();
        let pinned_again = run(&pinned, ask(text)).unwrap();
        drop(release);
        finish.join().unwrap().unwrap();
        (fresh, pinned_again)
    });
    fault::clear();
    assert_page(&fresh, &["claude-code:a", "claude-code:b"]);
    assert_page(&pinned_again, &["claude-code:a"]);
    assert_page(
        &run(&pool.reader().unwrap(), ask(text)).unwrap(),
        &["claude-code:a", "claude-code:b"],
    );
    summary.release();
}

#[test]
fn removing_postings_cannot_cross_a_read_opening_between_files() {
    let mut archive = WriterArchive::new();
    archive.write("a", vec![prompt("a", "bitternroost")]);
    let pool = archive.reads().unwrap();
    let text = "messages where bitternroost | sort by id";
    fault::clear();
    let index = archive.archive.index_db().canonicalize().unwrap();
    fault::arm(
        "search.before_pin",
        index.to_str().unwrap(),
        Action::Hold,
        0,
        1,
    );
    fault::arm("search.waiting_for_snapshot", "", Action::Record, 0, 1);
    std::thread::scope(|scope| {
        let reading = scope.spawn(|| {
            let reader = pool.reader().unwrap();
            let result = run(&reader, ask(text)).unwrap();
            (result, reader.status().unwrap().search_pending)
        });
        let release = fault::ReleaseOnDrop;
        fault::wait_held();
        // This only reparses stored bytes and therefore need not take the
        // snapshot lock. The later shard publish needs it.
        let (send, reparsed) = std::sync::mpsc::sync_channel(1);
        let writer = &mut archive;
        scope.spawn(move || {
            writer.reparse_session_underived("input-a", session("claude-code:a"), vec![]);
            send.send(()).ok();
        });
        reparsed.recv_timeout(Duration::from_secs(10)).unwrap();
        fault::wait_recorded("search.waiting_for_snapshot");
        drop(release);
        let (page, pending) = reading.join().unwrap();
        assert_page(&page, &["claude-code:a"]);
        assert_eq!(pending, 0);
    });
    archive.writer.finish_search().unwrap();
    fault::clear();
    assert_page(&run(&pool.reader().unwrap(), ask(text)).unwrap(), &[]);
}

#[test]
fn search_continuation_through_the_socket_keeps_the_first_pages_exactness() {
    use crate::test_daemon::{self, Call};

    let mut daemon = test_daemon::start_with_sources_and_workers(
        "curlewnest first",
        &|home| {
            std::fs::write(
                home.join(".claude/projects/-p/s2.jsonl"),
                polylogue_testkit::claude_user("u2", "s2", "curlewnest second"),
            )
            .unwrap();
        },
        1,
        1,
    );
    daemon.pause_notices();
    let address = crate::client::Address::for_test(daemon.daemon.archive.paths());
    let listing = |selection: &str, cursor: Option<&str>| {
        let mut call = Call::new(
            "rows",
            json!({"selection":selection,"page_size":1,"fields":["id"]}),
        )
        .cursor(cursor);
        call.request.deadline = command_surface::Deadline::None;
        crate::test_answers::listing(crate::client::call(&address.socket, &call.request).unwrap())
    };
    let ordered = "sessions where curlewnest | sort by id";
    let ranked = "sessions where curlewnest";
    let ordinary = crate::test_answers::ok(listing(ordered, None));
    assert_eq!(ordinary["count"], 2);
    assert_eq!(ordinary["count_exact"], true);
    let mut save = Call::new(
        "rows",
        json!({"selection":ordered,"all":true,"steps":[{"verb":"save"}]}),
    );
    save.request.deadline = command_surface::Deadline::None;
    let result =
        crate::test_answers::step(crate::client::call(&address.socket, &save.request).unwrap());
    let crate::protocol::line::StepAnswer::Saved(saved) = result else {
        panic!("expected a saved result");
    };
    assert_eq!(saved.saved_rows.rows, 2);
    fault::clear();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    let commits = daemon.daemon.writer().completion_commits();
    std::fs::write(
        daemon.home.join(".claude/projects/-p/s3.jsonl"),
        polylogue_testkit::claude_user("u3", "s3", "curlewnest third"),
    )
    .unwrap();
    let end = Instant::now() + Duration::from_secs(10);
    while daemon
        .daemon
        .reads
        .reader()
        .unwrap()
        .status()
        .unwrap()
        .search_pending
        == 0
    {
        commits
            .recv_timeout(end.saturating_duration_since(Instant::now()))
            .unwrap();
    }

    // The third row is already committed. Only searches can miss it.
    // wait_for would flush search as well as summaries.
    while daemon.daemon.writer().summaries_pending().unwrap() != 0 {
        commits
            .recv_timeout(end.saturating_duration_since(Instant::now()))
            .unwrap();
    }
    let plain = crate::test_answers::ok(listing("messages where role:user | sort by id", None));
    assert_eq!(plain["count"], 3);
    assert_eq!(plain["count_exact"], true);
    assert!(plain["next"].is_string());

    let (first, _) = crate::test_answers::degraded(listing(ordered, None));
    let (ranked_first, _) = crate::test_answers::degraded(listing(ranked, None));
    let derived_cursors = [
        "sessions where curlewnest | first 2 | sort by id",
        "sessions where curlewnest | first 2 | fields id as label | sort by label",
    ]
    .map(|query| {
        let (first, _) = crate::test_answers::degraded(listing(query, None));
        (query, first["next"].as_str().unwrap().to_owned())
    });
    assert_ids(&first, &["claude-code:s1"]);
    assert_eq!(first["count"], 2);
    assert_eq!(first["count_exact"], false);
    assert!(first["next"].is_string());
    assert!(ranked_first["next"].is_string());

    daemon.daemon.writer().finish_search().unwrap();
    fault::clear();
    daemon.wait_for(|status| status["store"]["search_pending"] == 0);
    let continued = crate::test_answers::ok(listing(ordered, first["next"].as_str()));
    assert_ids(&continued, &["claude-code:s2"]);
    assert_eq!(continued["count"], 2);
    assert_eq!(continued["count_exact"], false);
    assert_eq!(continued["resolved"]["run"], first["resolved"]["run"]);
    assert_ne!(
        continued["read_position"]["search"],
        first["read_position"]["search"]
    );
    let third = crate::test_answers::ok(listing(ordered, continued["next"].as_str()));
    assert_ids(&third, &["claude-code:s3"]);
    assert_eq!(third["count_exact"], false);
    let latest = crate::test_answers::ok(listing(ordered, None));
    assert_eq!(latest["count"], 3);
    assert_eq!(latest["count_exact"], true);
    let original_exact = crate::test_answers::ok(listing(ordered, ordinary["next"].as_str()));
    assert_eq!(original_exact["count"], 2);
    assert_eq!(original_exact["count_exact"], true);
    let kept = crate::test_answers::ok(listing(&saved.saved_rows.result, None));
    assert_eq!(kept["count"], 2);
    let kept_again =
        crate::test_answers::ok(listing(&saved.saved_rows.result, kept["next"].as_str()));
    assert_ids(&kept_again, &["claude-code:s2"]);
    let failure = listing(ranked, ranked_first["next"].as_str());
    assert_eq!(
        failure.failure().unwrap().code.as_deref(),
        Some("stale_cursor")
    );
    for (query, cursor) in derived_cursors {
        let answer = listing(query, Some(&cursor));
        assert_eq!(
            answer.failure().and_then(|failure| failure.code.as_deref()),
            Some("stale_cursor"),
            "{query}: {answer:?}",
        );
    }
    let mcp = crate::mcp::tests::structured_call_as(
        daemon.daemon.archive.paths(),
        "rows",
        json!({"selection":ordered,"page_size":1,"fields":["id"]})
            .as_object()
            .unwrap()
            .clone(),
        "search-publication-current",
    );
    let mcp = crate::test_answers::ok(crate::test_answers::listing(mcp));
    assert_eq!(mcp["rows"], latest["rows"]);
    assert_eq!(mcp["count"], latest["count"]);
    assert_eq!(mcp["count_exact"], latest["count_exact"]);
    assert_eq!(
        mcp["read_position"]["search"],
        latest["read_position"]["search"]
    );
}

fn prompt(session: &str, text: &str) -> Message {
    let session_id = format!("claude-code:{session}");
    msg(&session_id, &session_id, Role::User, text, None)
}

fn assert_page(page: &Value, ids: &[&str]) {
    assert_ids(page, ids);
    assert_eq!(page["count"], ids.len() as u64);
}

#[track_caller]
fn assert_ids(page: &Value, ids: &[&str]) {
    let actual = page["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(actual, ids);
}
