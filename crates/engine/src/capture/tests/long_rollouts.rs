//! Appends to a rollout over 4 MiB: the end alone is compared at each, and
//! both sides are checked whole on growth, idle or the fixed time limit.

use super::*;
use polylogue_testkit::ClaudeHome;
use std::io::Write as _;

const INPUT: &str = "codex:rollout:long@test-machine";
const END: u64 = read::OWNED_APPEND_TAIL_BYTES;

fn answer(id: &str, text: &str) -> String {
    format!(
        "{{\"type\":\"response_item\",\"payload\":{{\"id\":\"{id}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{text}\"}}]}}}}\n"
    )
}

struct Long {
    home: ClaudeHome,
    running: Option<(crate::Engine, polylogue_store::ArchiveLock)>,
    path: PathBuf,
    /// What the file holds.
    bytes: String,
}

impl Long {
    /// A rollout of about 5 MiB, no part of which occurs twice, stored.
    fn stored() -> Self {
        let home = ClaudeHome::new();
        let sessions = home.home.join(".codex/sessions");
        std::fs::create_dir_all(&sessions).unwrap();
        let mut bytes = String::from("{\"type\":\"session_meta\",\"payload\":{\"id\":\"long\"}}\n");
        let mut n = 0;
        while bytes.len() < 5 << 20 {
            let mut random = [0; 2048];
            blake3::Hasher::new()
                .update(&u64::to_le_bytes(n))
                .finalize_xof()
                .fill(&mut random);
            let text: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
            bytes.push_str(&answer(&format!("m{n}"), &text));
            n += 1;
        }
        let path = sessions.join("rollout-long.jsonl");
        std::fs::write(&path, &bytes).unwrap();
        let mut long = Self {
            running: Some(engine_of(&home)),
            home,
            path,
            bytes,
        };
        assert_eq!(long.pass().bytes_stored, long.length());
        long
    }

    fn length(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn engine(&mut self) -> &mut crate::Engine {
        &mut self.running.as_mut().unwrap().0
    }

    fn look(&mut self) -> Report {
        self.engine().run_until_idle().unwrap()
    }

    fn pass(&mut self) -> Report {
        let report = self.look();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        report
    }

    fn append(&mut self, more: &str) {
        self.bytes.push_str(more);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .unwrap()
            .write_all(more.as_bytes())
            .unwrap();
    }

    /// Changes one byte near the start, in place and to the same length.
    fn edit(&mut self, from: char, to: char) {
        use std::os::unix::fs::FileExt as _;
        let at = self.bytes.find(&format!("\"m1{from}")).unwrap() + 3;
        self.bytes.replace_range(at..=at, &to.to_string());
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&self.path)
            .unwrap();
        file.write_all_at(to.to_string().as_bytes(), at as u64)
            .unwrap();
    }

    fn restart(&mut self) {
        self.running = None;
        self.running = Some(engine_of(&self.home));
    }

    /// Expire the original timer. The ordinary capture step must notice
    /// it and queue the comparison itself.
    fn time_passes(&mut self) {
        let path = self.path.clone();
        let capture = &mut self.engine().capture;
        let due = Instant::now();
        let PrefixProof::Provisional(_, timer) =
            &mut capture.locations.get_mut(&path).unwrap().comparison
        else {
            panic!("a pending comparison")
        };
        timer.due = due;
        assert!(capture.wakes_at().is_some_and(|wake| wake <= due));
    }

    fn due_at(&mut self) -> Option<Instant> {
        let path = self.path.clone();
        self.engine().capture.locations[&path]
            .comparison
            .deadline()
            .map(|check| check.due)
    }

    fn chains(&self) -> i64 {
        self.home.count(&format!(
            "SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input = '{INPUT}'"
        ))
    }

    /// Whether the archive says of the newest revision that only the end
    /// before it was compared.
    fn end_only(&self) -> bool {
        self.home.count(&format!(
            "SELECT coalesce(compared_length < length AND agreed IS NULL, 0) AS n FROM inputs.revision
             WHERE input = '{INPUT}' ORDER BY number DESC LIMIT 1"
        )) == 1
    }

    /// How many revisions `status --verify` says were not compared whole.
    fn marked(&mut self) -> u64 {
        let engine = self.engine();
        let found =
            polylogue_store::verify::verify(&engine.reads, &engine.blobs, None, &mut |_| Ok(()))
                .unwrap();
        assert!(found.problems.is_empty(), "{:?}", found.problems);
        found.counts.end_only_revisions
    }

    /// Whether the newest chain holds what the file does.
    fn holds_the_file(&mut self) -> bool {
        self.input_holds_file(INPUT)
    }

    fn input_holds_file(&mut self, input: &str) -> bool {
        let engine = self.engine();
        let reader = engine.reads.reader().unwrap();
        let newest = reader.latest_chain(input).unwrap().unwrap();
        let stored = reader
            .stored_range(input, newest.chain, 0, newest.stored, &engine.blobs)
            .unwrap();
        drop(reader);
        stored == self.bytes.as_bytes()
    }
}

#[test]
fn an_append_is_routed_once_but_only_its_header_can_name_the_input() {
    use super::scheduling::{admit, offer_one};
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    long.pass();
    let due = long.due_at().unwrap();
    let path = long.path.clone();
    let mut report = Report::default();

    // A longer file on the same inode, but a different rollout. Discovery
    // can offer it under the old ID without reading the first record.
    long.bytes = long.bytes.replacen(r#""long""#, r#""next""#, 1);
    long.bytes.push_str(&answer("a1", "two"));
    std::fs::write(&path, &long.bytes).unwrap();
    let engine = long.engine();
    admit(&mut engine.capture, &path, "codex", true, &mut report);
    let (candidate, _) = offer_one(&mut engine.capture);
    assert_eq!(candidate.input.id, INPUT);
    assert!(candidate.end_only.is_some());
    let captured = candidate.run(&engine.worker_context(), engine.pool.shared());
    assert_eq!(captured.times.prefix_bytes, 0);
    assert!(captured.reached.is_none());
    engine.capture.stored_file(captured, &mut report);
    assert_eq!(
        engine.capture.locations[&path]
            .comparison
            .deadline()
            .unwrap()
            .due,
        due
    );
    let (redirected, _) = offer_one(&mut engine.capture);
    let next = "codex:rollout:next@test-machine";
    assert_eq!(redirected.input.id, next);
    assert!(redirected.end_only.is_none());
    assert!(engine.capture.in_flight.contains_key(next));
    assert!(!engine.capture.in_flight.contains_key(INPUT));
    let captured = redirected.run(&engine.worker_context(), engine.pool.shared());
    engine.capture.stored_file(captured, &mut report);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.inputs_changed, 1);
    assert_eq!(engine.capture.locations[&path].input_id, next);
    assert!(matches!(
        engine.capture.locations[&path].comparison,
        PrefixProof::Whole(_)
    ));
    assert!(!engine.capture.to_compare.contains(&path));
    // The new input can share unchanged chunks with the original.
    assert!(long.input_holds_file(next));
    assert!(long.end_only(), "the old input's debt is still recorded");
}

#[test]
fn an_incomplete_or_rotated_header_cannot_clear_a_pending_comparison() {
    use super::scheduling::{admit, offer_one};
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    long.pass();
    let due = long.due_at().unwrap();
    let path = long.path.clone();
    let mut report = Report::default();
    let partial = format!("{}{{", " ".repeat(long.bytes.len()));
    std::fs::write(&path, &partial).unwrap();
    let engine = long.engine();
    for rotate in [false, true] {
        admit(&mut engine.capture, &path, "codex", true, &mut report);
        let (candidate, _) = offer_one(&mut engine.capture);
        assert!(candidate.end_only.is_some());
        if rotate {
            let other = path.with_file_name("new");
            std::fs::write(&other, r#"{"id":"other"}"#).unwrap();
            std::fs::rename(other, &path).unwrap();
        }
        let captured = candidate.run(&engine.worker_context(), engine.pool.shared());
        assert_eq!(captured.result.is_err(), rotate);
        assert!(captured.reached.is_none());
        engine.capture.stored_file(captured, &mut report);
        assert_eq!(
            engine.capture.locations[&path]
                .comparison
                .deadline()
                .unwrap()
                .due,
            due
        );
        assert_eq!(engine.capture.locations[&path].input_id, INPUT);
        assert!(engine.capture.waiting.by_key.is_empty());
    }
    assert!(report.errors.is_empty());
    assert_eq!(report.bytes_stored, 0);
    assert!(long.end_only());
}

#[test]
fn a_changed_tail_reopens_the_rollout_for_a_whole_comparison() {
    let mut long = Long::stored();
    let last = long.bytes.len() - 64;
    assert!(long.bytes.as_bytes()[last].is_ascii_hexdigit());
    let new = if long.bytes.as_bytes()[last] == b'a' {
        "b"
    } else {
        "a"
    };
    long.bytes.replace_range(last..=last, new);
    std::fs::write(&long.path, &long.bytes).unwrap();
    long.append(&answer("a0", "after edit"));
    let report = long.pass();
    assert!(report.file_capture.provider_prefix_bytes > END);
    assert_eq!(long.chains(), 2);
    assert!(long.holds_the_file());
    assert!(!long.end_only());
}

#[test]
fn the_first_provisional_append_bounds_a_stream_of_new_commits() {
    let first = Instant::now();
    let mut rollout = ComparisonDeadline::first(first, true);
    let mut location = ComparisonDeadline::first(first, false);
    for minute in 1..=61 {
        let at = first + Duration::from_secs(minute * 60);
        rollout.appended(at);
        location.appended(at);
        assert_eq!(
            rollout.due,
            first + Duration::from_secs((minute + 5).min(60) * 60)
        );
        assert_eq!(location.due, first + Duration::from_secs(300));
    }
    for elapsed in [300, 301] {
        let mut idle = ComparisonDeadline::first(first, true);
        idle.appended(first + Duration::from_secs(elapsed));
        assert_eq!(idle.due, first + Duration::from_secs(300));
    }
}

#[test]
fn an_already_observed_length_cannot_buy_more_idle_time() {
    use super::scheduling::{admit, offer_one};
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    long.pass();
    long.append(&answer("a1", "two"));
    let path = long.path.clone();
    let mut report = Report::default();
    let engine = long.engine();
    let before = engine.capture.locations[&path]
        .comparison
        .deadline()
        .unwrap();
    admit(&mut engine.capture, &path, "codex", true, &mut report);
    let (work, _) = offer_one(&mut engine.capture);
    let captured = work.run(&engine.worker_context(), engine.pool.shared());
    assert!(captured.provisional_at.is_some());
    // Simulate the same committed length reaching discovery before the
    // worker's reply. The notification cannot count as another append.
    let length = captured.reached.unwrap().length;
    engine.capture.locations.get_mut(&path).unwrap().stored = length;
    engine.capture.stored_file(captured, &mut report);
    assert_eq!(
        engine.capture.locations[&path]
            .comparison
            .deadline()
            .unwrap(),
        before
    );
    assert!(report.errors.is_empty());
    assert!(long.end_only());
}

#[test]
fn an_append_reply_cannot_reopen_an_expired_or_reloaded_proof() {
    use super::scheduling::{admit, offer_one};
    let mut long = Long::stored();
    let path = long.path.clone();
    for reload in [false, true] {
        long.append(&answer(if reload { "a2" } else { "a0" }, "one"));
        long.pass();
        long.append(&answer(if reload { "a3" } else { "a1" }, "two"));
        let mut report = Report::default();
        let engine = long.engine();
        admit(&mut engine.capture, &path, "codex", true, &mut report);
        let (work, _) = offer_one(&mut engine.capture);
        let captured = work.run(&engine.worker_context(), engine.pool.shared());
        assert!(captured.provisional_at.is_some());
        if reload {
            // The same path is known again without a proof in this run.
            engine.capture.locations.get_mut(&path).unwrap().comparison = PrefixProof::Unknown;
        } else {
            long.time_passes();
        }
        let capture = &mut long.engine().capture;
        capture.compare_due_files();
        capture.stored_file(captured, &mut report);
        assert!(report.errors.is_empty());
        assert!(matches!(
            capture.locations[&path].comparison,
            PrefixProof::Due
        ));
        assert!(capture.changed.contains(&path));
        assert!(!capture.to_compare.contains(&path));
        assert_eq!(
            long.pass().file_capture.provider_prefix_bytes,
            long.length()
        );
        assert!(!long.end_only());
    }
}

#[test]
fn continuous_appends_extend_idle_but_never_the_first_rollouts_limit() {
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    let mut total = long.pass();
    assert_eq!(total.prefix_bytes_by_origin["codex"], END);
    let work = total.file_capture;
    assert_eq!(work.provider_prefix_bytes, END);
    assert_eq!(work.prefix_encoded_bytes, 0);
    assert!(long.end_only());
    let path = long.path.clone();
    let mut due = long.due_at().unwrap();
    let limit = long.engine().capture.locations[&path]
        .comparison
        .deadline()
        .unwrap()
        .limit;
    assert_eq!(limit, due + (ROLLOUT_LIMIT - COMPARE_IDLE));
    assert!(due <= Instant::now() + COMPARE_IDLE);
    assert!(long.engine().capture.wakes_at().unwrap() <= due);
    for n in 1..5 {
        long.append(&answer(&format!("a{n}"), "more"));
        let report = long.pass();
        assert_eq!(report.file_capture.provider_prefix_bytes, END);
        assert_eq!(report.file_capture.prefix_stored_bytes, END);
        total.add(report);
        assert_eq!(total.prefix_bytes_by_origin["codex"], (n + 1) * END);
        let next = long.engine().capture.locations[&path]
            .comparison
            .deadline()
            .unwrap();
        assert!(next.due > due);
        assert_eq!(next.limit, limit);
        due = next.due;
        // A watcher echo and a scan of unchanged facts add no time.
        long.engine().capture.changed.insert(path.clone());
        long.pass();
        assert_eq!(
            long.engine().capture.locations[&path]
                .comparison
                .deadline()
                .unwrap(),
            next
        );
    }

    // One more append arrives as the time comes.
    long.time_passes();
    let stored = long.length();
    long.append(&answer("a5", "last"));
    let work = long.pass().file_capture;
    assert_eq!(work.provider_prefix_bytes, stored);
    assert!(work.prefix_encoded_bytes > 0, "the archive is checked too");
    assert_eq!(long.due_at(), None);
    assert!(!long.end_only());
    assert_eq!(long.chains(), 1);
    assert!(long.holds_the_file());
}

#[test]
fn a_partial_record_longer_than_the_tail_starts_before_the_comparison() {
    let mut long = Long::stored();
    let record = answer("partial", &"x".repeat(8192));
    let (beginning, remainder) = record.split_at(record.len() - 10);
    long.append(beginning);
    long.pass();
    long.append(remainder);
    let work = long.pass();
    assert_eq!(work.file_capture.provider_prefix_bytes, END);
    assert_eq!(work.file_capture.prefix_stored_bytes, END);
    assert!(work.prefix_bytes_by_origin["codex"] > END);
    assert_eq!(long.chains(), 1);
    assert!(long.holds_the_file());
}

#[test]
fn a_long_rollout_at_rest_is_compared_whole_without_an_event() {
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    long.pass();
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, 0);
    assert!(long.engine().capture.quiet());
    long.time_passes();
    // No watch event, no requested walk. Start from idle as the daemon
    // does when its wait for the next comparison ends.
    let mut report = Report::default();
    long.engine()
        .drive(&mut report, None, crate::Engine::quiet)
        .unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.file_capture.provider_prefix_bytes, long.length());
    assert!(report.file_capture.prefix_encoded_bytes > 0);
    assert_eq!(report.bytes_stored, 0);
    assert!(!long.end_only());
    assert_eq!(long.due_at(), None);
    let again = long.pass().file_capture;
    assert_eq!(again.provider_prefix_bytes, 0, "and only once");
}

#[test]
fn a_quarter_of_growth_compares_a_long_rollout_whole() {
    let mut long = Long::stored();
    let whole = long.length();
    long.append(&answer("a0", "first"));
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, END);

    // Arrange for the closing newline to reach the quarter exactly.
    let target = whole + whole.div_ceil(4);
    let padding = (target - long.length()) as usize - answer("a1", "").len();
    let last = answer("a1", &"x".repeat(padding));
    long.append(last.strip_suffix('\n').unwrap());
    assert_eq!(long.length(), target - 1);
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, END);
    long.append("\n");
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, target - 1);
    assert!(!long.end_only());
}

/// Archiving before the deadline gives capture another copy to compare.
/// Neither a turn boundary nor a matching tail settles the pending prefix.
#[test]
fn archiving_a_rollout_compares_its_provisional_prefix_before_the_deadline() {
    for compressed in [false, true] {
        let mut long = Long::stored();
        if compressed {
            long.edit('1', '9');
        }
        long.append("{\"type\":\"event_msg\",\"payload\":{\"type\":\"task_complete\"}}\n");
        long.pass();
        assert!(long.end_only());
        assert!(long.due_at().is_some());

        let archive = long.home.home.join(".codex/archived_sessions");
        std::fs::create_dir_all(&archive).unwrap();
        let moved = archive.join("rollout-long.jsonl");
        if compressed {
            let bytes = zstd::stream::encode_all(long.bytes.as_bytes(), 1).unwrap();
            std::fs::write(moved.with_extension("jsonl.zst"), bytes).unwrap();
            std::fs::remove_file(&long.path).unwrap();
        } else {
            std::fs::rename(&long.path, moved).unwrap();
        }
        let work = long.pass().file_capture;
        assert!(work.provider_prefix_bytes > 0);
        assert!(long.holds_the_file());
        assert!(!long.end_only());
        if compressed {
            assert_eq!(long.chains(), 2);
            assert_eq!(long.marked(), 1, "the mixed revision stays provisional");
        } else {
            assert_eq!(work.provider_prefix_bytes, long.length());
            assert!(work.prefix_encoded_bytes > 0);
            assert_eq!(long.chains(), 1);
            assert_eq!(long.marked(), 0);
        }
    }
}

/// An early edit that comes with an append is taken for an append at first.
/// The archive says that it was not compared whole, and the whole
/// comparison stores the file as rewritten.
#[test]
fn a_rewrite_before_the_end_is_found_when_time_passes_or_after_a_restart() {
    for restarts in [false, true] {
        let mut long = Long::stored();
        long.edit('1', '9');
        let more = answer("a0", "one");
        long.append(&more);
        assert_eq!(long.pass().bytes_stored, more.len() as u64);
        assert_eq!(long.chains(), 1);
        assert!(long.end_only());
        assert!(!long.holds_the_file());
        if restarts {
            long.restart();
        } else {
            long.time_passes();
        }
        long.pass();
        assert_eq!(long.chains(), 2, "restarts: {restarts}");
        assert!(long.holds_the_file());
        assert!(!long.end_only());
        assert_eq!(long.marked(), 1, "the mixed version stays marked");
    }
}

#[test]
fn a_rewrite_changed_back_is_compared_with_what_was_stored() {
    // Before the whole comparison: the file is what the archive holds.
    let mut long = Long::stored();
    long.edit('1', '9');
    long.append(&answer("a0", "one"));
    long.pass();
    long.edit('9', '1');
    long.pass();
    assert_eq!(long.chains(), 1);
    assert!(!long.end_only());
    assert!(long.holds_the_file());

    // After it: the file returns to the version stored first.
    long.edit('1', '9');
    long.append(&answer("a1", "two"));
    long.pass();
    long.time_passes();
    long.pass();
    assert_eq!(long.chains(), 2);
    long.edit('9', '1');
    let report = long.pass();
    assert_eq!(report.bytes_stored, 0);
    let mixed = "SELECT count(*) AS n FROM inputs.revision
         WHERE compared_length < length AND agreed IS NULL";
    assert_eq!(
        long.home.count(mixed),
        0,
        "a file held exactly that version"
    );
}

#[test]
fn damage_to_stored_bytes_is_reported_by_the_whole_comparison() {
    for restarts in [false, true] {
        let mut long = Long::stored();
        let number = long.home.count(&format!(
            "SELECT min(number) AS n FROM inputs.chain WHERE input='{INPUT}'"
        ));
        let engine = long.engine();
        let chain = engine.archive.stored_chain(INPUT, number, 5 << 20).unwrap();
        let first = &chain.extents().unwrap()[0];
        let segment = engine.blobs.root().join(first.segment());
        let mut bytes = std::fs::read(&segment).unwrap();
        bytes[first.stored_end() as usize - 1] ^= 1;
        std::fs::write(&segment, bytes).unwrap();

        long.append(&answer("a0", "one"));
        long.pass();
        if restarts {
            long.restart();
        } else {
            long.time_passes();
        }
        let report = long.look();
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(long.end_only(), "not taken for compared");
        // Later appends are not accepted over the damage.
        long.append(&answer("a1", "two"));
        let report = long.look();
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert_eq!(report.bytes_stored, 0);
    }
}

#[test]
fn a_rollout_gone_before_its_whole_comparison_stays_marked() {
    let mut long = Long::stored();
    long.append(&answer("a0", "one"));
    long.pass();
    std::fs::remove_file(&long.path).unwrap();
    long.time_passes();
    long.pass();
    long.restart();
    let report = long.pass();
    assert_eq!(report.file_capture.provider_prefix_bytes, 0);
    assert!(long.end_only());

    std::fs::write(&long.path, &long.bytes).unwrap();
    let report = long.pass();
    assert_eq!(report.file_capture.provider_prefix_bytes, long.length());
    assert!(!long.end_only());
}

#[test]
fn a_truncated_replaced_or_copied_long_rollout_is_compared_whole() {
    let mut long = Long::stored();
    // Another copy of the input stores more of it than this file had.
    let copy = long.path.with_file_name("rollout-copy.jsonl");
    let more = answer("a0", "one");
    std::fs::write(&copy, long.bytes.clone() + &more).unwrap();
    let report = long.pass();
    assert_eq!(report.file_capture.provider_prefix_bytes, long.length());
    assert_eq!(report.bytes_stored, more.len() as u64);
    std::fs::remove_file(&copy).unwrap();
    long.append(&more);
    long.append(&answer("a1", "two"));
    let stored = long.length() - answer("a1", "two").len() as u64;
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, stored);

    // Truncated, then longer than before under another inode.
    let keep = long.bytes.len() - more.len();
    long.bytes.truncate(keep);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&long.path)
        .unwrap()
        .set_len(keep as u64)
        .unwrap();
    assert!(long.pass().file_capture.provider_prefix_bytes >= keep as u64);
    assert_eq!(long.chains(), 1);
    long.bytes.push_str(&answer("a1", "two"));
    let new = long.path.with_file_name("new");
    std::fs::write(&new, &long.bytes).unwrap();
    std::fs::rename(&new, &long.path).unwrap();
    assert!(long.pass().file_capture.provider_prefix_bytes >= long.length() - more.len() as u64);
    assert!(!long.end_only());
}

/// The local file a record names is collected although the record came in
/// two appends, each with only the end before it compared.
#[test]
fn a_record_split_between_appends_of_a_long_rollout_keeps_its_local_file() {
    let mut long = Long::stored();
    let image = long.home.dir.path().join("kept.png");
    std::fs::write(&image, b"an image").unwrap();
    let row = serde_json::json!({"type": "event_msg", "payload": {
        "type": "user_message", "message": "x".repeat(200_000), "local_images": [image]
    }});
    let row = format!("{row}\n");
    let (head, rest) = row.split_at(row.len() - 10);
    let files = "SELECT count(*) AS n FROM inputs.input WHERE origin = 'codex-local-file'";
    long.append(head);
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, END);
    assert_eq!(long.home.count(files), 0);
    long.append(rest);
    assert_eq!(long.pass().file_capture.provider_prefix_bytes, END);
    assert_eq!(long.home.count(files), 1);
}
