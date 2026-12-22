use super::*;
use crate::ReadPool;
use crate::fixture::writer::WriterArchive as TestArchive;
use crate::staging::{PreparedBatch, StoredInput};
use polylogue_model::{
    Json, LinkKind, MessageId, MessageRow, PromptKind, RecordOutcome, Role, Route, SessionKind,
    TitleSource, Usage,
};
use std::sync::mpsc::TryRecvError;

impl WriterSender {
    /// Replaces one chain's parsed rows in one index transaction and waits
    /// for its commit, as a replacement's `end` does.
    pub(crate) fn replace_chain(
        &self,
        input: InputKey,
        chain: i64,
        length: u64,
        parse: Replacement,
    ) -> Result<u64> {
        let (reply, wait) = sync_channel(1);
        self.send_chain(input, chain, length, parse, reply)?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)?
    }
}

mod annotations;
mod append_cost;
mod arrival_orders;
mod batches;
mod build_upkeep;
mod capture_commits;
mod empty_source;
mod event_statements;
mod extent_checkpoint;
mod hook_catch_up;
mod index_writer;
mod input_events;
mod items;
mod message_statements;
mod one_fact_cuts;
mod parallel_summaries;
mod parent_order;
mod recompute;
mod relationships;
mod routes;
mod saved;
mod scoped;
mod session_order;
mod session_summaries;
mod sparse_block_selection;
mod status_totals;
mod stopping;
mod storage_failures;
mod stored_replay;
mod stored_values;
mod summary_folds;
mod tool_durations;
mod unreported_derive_failures;
mod usage_range;
mod whole_session_memory;
mod writer_measurement;
mod written_text;

/// Wait for commit without forcing the outer transaction to commit.
fn commit_unit(writer: &Writer, batch: Batch) -> Result<()> {
    let item = crate::staging::PreparedBatch::new(batch, Vec::new());
    let answers = writer
        .enqueue_group(vec![item], Waits::Nobody)?
        .recv()
        .unwrap();
    answers.into_iter().next().unwrap().map(|_| ())
}

impl TestArchive {
    /// Close every handle before changing the index, then take a fresh lock.
    fn reopen_after(self, change: impl FnOnce(&std::path::Path)) -> Self {
        let (mut writer, archive, lock, dir) = self.into_parts();
        writer.stop();
        drop(writer);
        let root = archive.root.clone();
        let index = archive.paths.index_db();
        let summary_work = archive.summary_work_kib();
        let log = archive.index_log_limit();
        let catalog = archive.state.prices.catalog.clone();
        drop(archive);
        drop(lock);
        change(&index);
        // Another test spawning a process can briefly inherit the lock
        // until exec closes the descriptor.
        let (archive, lock, _) = loop {
            match Archive::open_with_prepared_index(&root, None, catalog.clone(), |_| {}) {
                Err(StoreError::Locked { .. }) => {
                    std::thread::sleep(std::time::Duration::from_millis(10))
                }
                opened => break opened.unwrap(),
            }
        };
        Self::start(
            dir,
            archive
                .with_summary_work_kib(summary_work)
                .with_index_log_limit(log),
            lock,
        )
    }

    fn reopened_without_index(self) -> Self {
        self.reopen_after(|index| {
            std::fs::remove_file(index).unwrap();
            for suffix in ["-wal", "-shm"] {
                let mut name = index.as_os_str().to_owned();
                name.push(suffix);
                if let Err(error) = std::fs::remove_file(name) {
                    assert_eq!(error.kind(), std::io::ErrorKind::NotFound, "{error}");
                }
            }
        })
    }

    fn commit_reading(&self, batch: Batch, bytes: &[u8]) -> Result<(StoredInput, Batch)> {
        self.commit_readings([(batch, self.archive.prepare_bytes(bytes)?)])?
            .pop()
            .ok_or_else(|| StoreError::internal("no source receipt"))
    }

    /// Wait for this reading's own result. No implicit summary or search flush.
    fn store_reading(&self, mut batch: Batch, bytes: Option<&[u8]>) -> Result<StoredInput> {
        let original = if let Some(bytes) = bytes {
            let (stored, parse) = self.commit_reading(batch, bytes)?;
            if parse.parse.is_empty() {
                return Ok(stored);
            }
            batch = parse;
            Some(stored)
        } else {
            assert!(matches!(batch.change, Change::Reparse { .. }));
            batch.observation = None;
            None
        };
        let committed = self
            .writer
            .store_group(vec![PreparedBatch::new(batch, vec![])])?
            .pop()
            .expect("one reading")?;
        Ok(original.unwrap_or(committed.stored))
    }

    /// Return the parse at the raw acknowledgment boundary, before queueing it.
    fn commit_source(&self, batch: Batch, bytes: &[u8]) -> Result<Batch> {
        self.commit_reading(batch, bytes).map(|(_, parse)| parse)
    }
}

// Each synthetic writer reading occupies the test's declared 100-byte chunk.
const SOURCE_RECORD: [u8; 100] = [b'r'; 100];

/// A new archive and its writers: the open leaves an empty index in WAL,
/// where a reader keeps its snapshot while the writer commits
/// (docs/architecture.md, Durability).
fn test_archive() -> TestArchive {
    TestArchive::new()
}

fn retained_bytes(w: &TestArchive, input: &str) -> Vec<u8> {
    let (head, chain) = w.archive.open_latest_chain(input).unwrap().unwrap();
    chain
        .read_range(&w.archive.blobs().unwrap(), 0, head.stored)
        .unwrap()
}

fn sid(n: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{n}")).unwrap()
}

fn text_message(id: &str, session: &str, role: Role, text: &str, stop: Option<&str>) -> Message {
    Message {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        id: MessageId::parse(&format!("claude-code:{id}")).unwrap(),
        session: sid(session),
        parent: None,
        role,
        at: Timestamp::from_unix_ms(1_000),
        model: None,
        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
        blocks: vec![Block::Text { text: text.into() }],
        usage: Usage::default(),
        stop_reason: stop.map(Into::into),
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    }
}

/// A Hermes path marker has no opinion about messages supplied only by
/// snapshots. An equal database row is enough to change that answer.
#[test]
fn active_path_follows_the_selected_statement_of_an_unchanged_message() {
    let w = test_archive();
    let session = SessionId::parse("hermes:s").unwrap();
    let mut message = text_message("a", "s", Role::User, "unchanged", None);
    message.id = MessageId::parse("hermes:a").unwrap();
    message.session = session.clone();
    let mut snapshot = batch(
        "snapshot",
        Route::Capture,
        0,
        vec![row(10, message.clone())],
        &[],
    );
    snapshot.input.format = "hermes-snapshot".into();
    snapshot.parse[0]
        .output
        .sessions
        .push(Session::new(session.clone(), SessionKind::Main));
    w.store_reading(snapshot, Some(&SOURCE_RECORD)).unwrap();

    let mut database = batch("database", Route::Live, 0, vec![], &[]);
    database.input.format = "hermes".into();
    database.parse[0]
        .output
        .sessions
        .push(Session::new(session.clone(), SessionKind::Main));
    database.parse[0].output.events.push(
        polylogue_model::Event {
            session: Some(session),
            kind: "active_path_empty".into(),
            after: None,
            at: Timestamp::from_unix_ms(2_000),
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            range: Some((0, 100)),
            data: Json::Null,
        }
        .into(),
    );
    w.store_reading(database, Some(&SOURCE_RECORD)).unwrap();

    let selected = || {
        w.writer.summarize().unwrap();
        let conn = Connection::open(w.archive.index_db()).unwrap();
        conn.query_row(
            "SELECT i.origin,m.on_active_path FROM message m
             JOIN message_parse p ON p.pk=m.statement_pk JOIN input_key i ON i.pk=p.input_pk
             WHERE m.id='hermes:a'",
            [],
            |row| <(String, Option<i64>)>::try_from(row),
        )
        .unwrap()
    };
    assert_eq!(selected(), ("hermes-snapshot".to_owned(), None));
    let mut appended = batch("database", Route::Live, 100, vec![row(110, message)], &[]);
    appended.input.format = "hermes".into();
    w.store_reading(appended, Some(&[b'x'; 100])).unwrap();
    assert_eq!(selected(), ("hermes".to_owned(), Some(0)));
}

fn counts(n: u64) -> RecordCounts {
    let mut a = RecordCounts {
        records: n,
        ..RecordCounts::default()
    };
    for _ in 0..n {
        a.add("user", &RecordOutcome::Used);
    }
    a
}

fn batch(input: &str, route: Route, start: u64, rows: Vec<MessageRow>, sessions: &[&str]) -> Batch {
    let n = rows.len() as u64;
    Batch {
        input: InputKey {
            id: input.into(),
            format: "claude-code".into(),
            route,
        },
        change: if start == 0 {
            Change::First
        } else {
            Change::Appended { from: start }
        },
        observation: Some(Observation {
            machine: "m".into(),
            host: "h".into(),
            path: format!("/p/{input}"),
            path_bytes: format!("/p/{input}").into_bytes(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: None,
        blobs: vec![],
        length: start + 100,
        parse: vec![{
            let mut step = ParsePart::new(
                Output {
                    sessions: sessions
                        .iter()
                        .map(|s| Session::new(sid(s), SessionKind::Main))
                        .collect(),
                    messages: rows,
                    ..Output::default()
                },
                counts(n),
                start..start + 100,
                true,
            );
            step.parse_version = "synthetic=1".into();
            step
        }],
        capture_read: None,
        release: InFlight::default(),
    }
}

/// An input ID that sorts before `other` among inputs whose messages share
/// an order time: by the digest of the ID the session order holds
/// (docs/sessions.md, messages), not by the ID's text.
fn input_sorting_before(other: &str, stem: &str) -> String {
    let digest = |id: &str| blake3::hash(id.as_bytes()).as_bytes()[..16].to_vec();
    (0..)
        .map(|n| format!("{stem}-{n}"))
        .find(|id| digest(id) < digest(other))
        .expect("some name sorts first")
}

fn row(offset: u64, message: Message) -> MessageRow {
    MessageRow {
        response: None,
        page_text: false,
        id_kind: polylogue_model::IdKind::Native,
        offset,
        end: offset,
        message,
        attributes: Default::default(),
    }
}

fn texts(w: &TestArchive, session: &str) -> Vec<String> {
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    r.messages(&sid(session), false)
        .unwrap()
        .iter()
        .map(Message::text)
        .collect()
}

#[test]
fn messages_read_back_in_order_and_unchanged() {
    let w = test_archive();
    let a = text_message("a", "s", Role::User, "hello", None);
    let b = text_message("b", "s", Role::Assistant, "hi", Some("end_turn"));
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![row(50, b.clone()), row(10, a.clone())],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let pool = ReadPool::open(&w.archive).unwrap();
    let got = pool.reader().unwrap().messages(&sid("s"), false).unwrap();
    assert_eq!(got, vec![a, b]);
}

#[test]
fn the_same_record_sent_longer_replaces_itself() {
    let w = test_archive();
    let short = text_message("r", "s", Role::Assistant, "part", None);
    let long = text_message("r", "s", Role::Assistant, "part and more", Some("end_turn"));
    w.store_reading(
        batch("i1", Route::Live, 0, vec![row(0, short)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        batch("i1", Route::Live, 100, vec![row(0, long)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(texts(&w, "s"), ["part and more"]);
}

#[test]
fn within_one_input_the_earliest_record_wins() {
    let w = test_archive();
    let first = text_message("u", "s", Role::User, "original", None);
    let dup = text_message("u", "s", Role::User, "conflicting duplicate", None);
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![row(10, first), row(90, dup)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(texts(&w, "s"), ["original"]);
}

/// docs/sessions.md, one conversation through several routes: a finished
/// reading wins over an in-progress one of the same route.
#[test]
fn within_a_route_a_finished_version_beats_an_open_one_whichever_comes_first() {
    for order in [[0, 1], [1, 0]] {
        let w = test_archive();
        let open = text_message("r", "s", Role::Assistant, "open", None);
        let done = text_message("r", "s", Role::Assistant, "done", Some("end_turn"));
        let batches = [
            batch("a", Route::Live, 0, vec![row(0, open)], &["s"]),
            batch("b", Route::Live, 0, vec![row(0, done)], &["s"]),
        ];
        for i in order {
            w.store_reading(batches[i].clone(), Some(&SOURCE_RECORD))
                .unwrap();
        }
        w.writer.flush().unwrap();
        assert_eq!(texts(&w, "s"), ["done"], "order {order:?}");
    }
}

#[test]
fn a_winning_version_from_another_session_moves_the_message_with_its_blocks() {
    let w = test_archive();
    let mut open = text_message("r", "first", Role::Assistant, "open", None);
    open.blocks.push(Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some("t1".into()),
        tool: Some("Bash".into()),
        action: polylogue_model::ToolAction::Shell,
        input: Json::Null,
        command: Some("ls".into()),
        path: None,
    });
    let done = text_message("r", "second", Role::Assistant, "done", Some("end_turn"));
    w.store_reading(
        batch("a", Route::Live, 0, vec![row(0, open)], &["first"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        batch("b", Route::Live, 0, vec![row(0, done)], &["second"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert!(texts(&w, "first").is_empty());
    assert_eq!(texts(&w, "second"), ["done"]);
}

#[test]
fn a_tool_result_pairs_with_its_call_in_either_order() {
    for result_first in [false, true] {
        let w = test_archive();
        let mut call = text_message("c", "s", Role::Assistant, "", Some("tool_use"));
        call.blocks = vec![Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some("t1".into()),
            tool: Some("Bash".into()),
            action: polylogue_model::ToolAction::Shell,
            input: Json::Null,
            command: Some("cargo test".into()),
            path: None,
        }];
        let mut result = text_message("r", "s", Role::User, "", None);
        result.blocks = vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("t1".into()),
            outcome: ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(101)),
            },
            output: Some("test failed".into()),
            data: None,
            attachments: vec![],
            output_file: None,
        }];
        let (first, second) = if result_first {
            (result, call)
        } else {
            (call, result)
        };
        w.store_reading(
            batch("i", Route::Live, 0, vec![row(0, first)], &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        w.store_reading(
            batch("i", Route::Live, 100, vec![row(100, second)], &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        w.writer.summarize().unwrap();
        let pool = ReadPool::open(&w.archive).unwrap();
        let r = pool.reader().unwrap();
        let rows = r
            .query(
                "SELECT outcome, exit_code, result_message_id IS NOT NULL AS paired FROM tool_call",
                &[],
            )
            .unwrap();
        assert_eq!(
            rows,
            vec![serde_json::json!({"outcome": "error", "exit_code": 101, "paired": 1})],
            "result_first {result_first}"
        );
        let hits = r
            .query(
                "SELECT COUNT(*) AS n FROM tool_call_trigram WHERE tool_call_trigram MATCH '\"car\" AND \"arg\" AND \"rgo\"'",
                &[],
            )
            .unwrap();
        assert_eq!(hits[0]["n"], 1);
        items::assert_matches_rows(&w, "s");
    }
}

#[test]
fn prose_and_tool_output_are_searchable_once_a_build_ends() {
    let w = test_archive();
    let mut m = text_message("a", "s", Role::User, "find the walrus", None);
    m.blocks.push(Block::ToolResult {
        reported_duration_ms: None,
        call_id: None,
        outcome: ToolOutcome::Ok,
        output: Some("compiler said narwhal".into()),
        data: None,
        attachments: vec![],
        output_file: None,
    });
    w.store_reading(
        batch("i", Route::Live, 0, vec![row(0, m)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let n = |sql: &str| r.query(sql, &[]).unwrap()[0]["n"].clone();
    assert_eq!(
        n(&format!(
            "SELECT count(*) AS n FROM ({})",
            crate::search::matching_texts(crate::search::SnippetIndex::Prose, "'walrus'")
        )),
        1
    );
    assert_eq!(
        n(&format!(
            "SELECT count(*) AS n FROM ({})",
            crate::search::matching_texts(crate::search::SnippetIndex::Output, "'narwhal'")
        )),
        1
    );
    assert_eq!(
        n(&format!(
            "SELECT count(*) AS n FROM ({})",
            crate::search::matching_texts(crate::search::SnippetIndex::Prose, "'narwhal'")
        )),
        0
    );
}

/// After a first build, new text reaches the search index from the search
/// thread, without a flush, shortly after it commits; `status` counts it as
/// pending until then. Settling it is a commit readers are told of, so the
/// test reads again only after each cue (a reader of the status snapshot
/// would otherwise keep the pending count).
#[test]
fn the_search_thread_indexes_live_writes_without_a_flush() {
    let w = test_archive();
    w.writer
        .send(
            w.commit_source(
                batch(
                    "i",
                    Route::Live,
                    0,
                    vec![row(0, text_message("a", "s", Role::User, "first", None))],
                    &["s"],
                ),
                &SOURCE_RECORD,
            )
            .unwrap(),
        )
        .unwrap();
    w.writer.summarize().unwrap(); // ends the first build
    let commits = w.writer.completion_commits();
    w.writer
        .send(
            w.commit_source(
                batch(
                    "j",
                    Route::Live,
                    0,
                    vec![row(
                        0,
                        text_message("b", "t", Role::User, "the okapi grazes", None),
                    )],
                    &["t"],
                ),
                &SOURCE_RECORD,
            )
            .unwrap(),
        )
        .unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let r = pool.reader().unwrap();
        let hits = r
            .query(
                &format!(
                    "SELECT count(*) AS n FROM ({})",
                    crate::search::matching_texts(crate::search::SnippetIndex::Prose, "'okapi'")
                ),
                &[],
            )
            .unwrap()[0]["n"]
            .clone();
        // The hit and the queue are two facts: the summary worker can queue
        // search text after the search thread's write, so wait for both.
        // Emptying the queue is a commit, so the wait sees the last change.
        if hits == 1 && r.status(&[]).unwrap().search_pending == 0 {
            break;
        }
        drop(r);
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if commits.recv_timeout(left).is_err() {
            let report = w
                .writer
                .flush()
                .expect("collect writer error after search failed to progress");
            panic!(
                "the live write's search text did not become searchable with an empty search queue: {report:?}"
            );
        }
    }
}

#[test]
fn session_facts_merge_and_a_pending_link_finds_its_child() {
    let w = test_archive();
    let mut b1 = batch("i", Route::Live, 0, vec![], &[]);
    let p = b1.parse.first_mut().unwrap();
    let mut s = Session::new(sid("parent"), SessionKind::Main);
    s.offer_cwd("/a");
    p.output.sessions = vec![s.clone()];
    p.output.links = vec![Link {
        kind: LinkKind::Spawn,
        copies_prefix: false,
        reason: None,
        parent: sid("parent"),
        child: sid("agent-1"),
        branch_point: None,
        call_id: Some("toolu_1".into()),
        evidence: "agent_progress".into(),
    }];
    w.store_reading(b1, Some(&SOURCE_RECORD)).unwrap();
    let mut b2 = batch("j", Route::Live, 0, vec![], &[]);
    let p = b2.parse.first_mut().unwrap();
    s.offer_cwd("/b");
    s.offer_title("named", TitleSource::Custom);
    p.output.sessions = vec![s, Session::new(sid("agent-1"), SessionKind::Subagent)];
    p.output.links = vec![Link {
        kind: LinkKind::Spawn,
        copies_prefix: false,
        reason: None,
        parent: sid("parent"),
        child: sid("agent-1"),
        branch_point: None,
        call_id: None,
        evidence: "agentId".into(),
    }];
    w.store_reading(b2, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let parent = r.session(&sid("parent")).unwrap().unwrap();
    assert_eq!(parent.cwd, ["/a", "/b"]);
    assert_eq!(parent.title.unwrap().text, "named");
    let link = r
        .query(
            "SELECT EXISTS(SELECT 1 FROM session c WHERE c.id=child_id) AS resolved, spawning_call FROM session_link",
            &[],
        )
        .unwrap();
    assert_eq!(
        link,
        vec![serde_json::json!({"resolved": 1, "spawning_call": "toolu_1"})]
    );
}

#[test]
fn copied_messages_are_stored_once_and_read_logically() {
    let w = test_archive();
    // The parent's own file.
    let a = text_message("a", "parent", Role::User, "first", None);
    w.store_reading(
        batch(
            "parent-file",
            Route::Live,
            0,
            vec![row(0, a.clone())],
            &["parent"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    // The child's file repeats the parent's message, then adds its own.
    let b = text_message("b", "child", Role::User, "second", None);
    let mut child = batch(
        "child-file",
        Route::Live,
        0,
        vec![row(0, a), row(50, b)],
        &["parent", "child"],
    );
    child.parse.first_mut().unwrap().output.links = vec![Link {
        kind: LinkKind::Resume,
        copies_prefix: true,
        reason: None,
        parent: sid("parent"),
        child: sid("child"),
        branch_point: None,
        call_id: None,
        evidence: "sessionId".into(),
    }];
    child.parse[0]
        .output
        .copies
        .push(polylogue_model::CopyObservation::Source {
            run: polylogue_model::CopyRun {
                parent: sid("parent"),
                child: sid("child"),
                mode: polylogue_model::CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        });
    w.store_reading(child, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let n = r.query("SELECT COUNT(*) AS n FROM message", &[]).unwrap();
    assert_eq!(n[0]["n"], 2);
    let physical: Vec<_> = r
        .messages(&sid("child"), false)
        .unwrap()
        .iter()
        .map(Message::text)
        .collect();
    let logical: Vec<_> = r
        .messages(&sid("child"), true)
        .unwrap()
        .iter()
        .map(Message::text)
        .collect();
    assert_eq!(physical, ["second"]);
    assert_eq!(logical, ["first", "second"]);
}

#[test]
fn a_step_whose_counts_do_not_add_up_is_refused_alone() {
    let w = test_archive();
    let good = batch(
        "good",
        Route::Live,
        0,
        vec![row(0, text_message("g", "s", Role::User, "ok", None))],
        &["s"],
    );
    let mut bad = batch(
        "bad",
        Route::Live,
        0,
        vec![row(0, text_message("x", "t", Role::User, "x", None))],
        &["t"],
    );
    bad.parse.first_mut().unwrap().counts.records = 5;
    w.store_reading(good, Some(&SOURCE_RECORD)).unwrap();
    let bad = w.commit_source(bad, &SOURCE_RECORD).unwrap();
    assert!(matches!(w.writer.send(bad), Err(StoreError::Counts(_))));
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(texts(&w, "s"), ["ok"]);
    assert!(texts(&w, "t").is_empty());
}

#[test]
fn acknowledged_ranges_survive_reopen_and_reparse_without_another_revision() {
    let w = test_archive();
    for (start, end, bytes, text) in [(0, 4, b"abc\n", "abc"), (4, 8, b"def\n", "def")] {
        assert_eq!(w.next_byte("input-s"), start);
        let mut message = row(start, text_message(text, "s", Role::User, text, None));
        message.end = end;
        let mut part = batch("input-s", Route::Live, start, vec![message], &["s"]);
        part.length = end;
        part.parse[0].parsed_upto = end;
        let receipt = w.store_reading(part, Some(bytes)).unwrap();
        assert_eq!(receipt.length, end);
        let reader = w.reads().unwrap();
        let state = reader
            .reader()
            .unwrap()
            .chain_state(&receipt.input, receipt.chain)
            .unwrap();
        assert_eq!(state.parsed_to(), end);
    }
    assert_eq!(texts(&w, "s"), ["abc", "def"]);
    let mut w = w.reopen_after(|_| {});
    assert_eq!(retained_bytes(&w, "input-s"), b"abc\ndef\n");
    assert_eq!(
        w.rows(
            "SELECT chain_offset AS start, chain_offset+length AS end
                FROM inputs.extent ORDER BY chain_offset"
        ),
        [
            serde_json::json!({"start":0,"end":4}),
            serde_json::json!({"start":4,"end":8})
        ]
    );
    let before = w.head("input-s").unwrap();
    assert_eq!((before.revision, before.stored), (2, 8));
    w.reparse_session(
        "input-s",
        Session::new(sid("s"), SessionKind::Main),
        vec![text_message(
            "replacement",
            "s",
            Role::User,
            "revised",
            None,
        )],
    );
    assert_eq!(texts(&w, "s"), ["revised"]);
    let after = w.head("input-s").unwrap();
    assert_eq!(
        (after.revision, after.chain, after.stored),
        (2, before.chain, 8)
    );
    assert_eq!(retained_bytes(&w, "input-s"), b"abc\ndef\n");
}

#[test]
fn reparse_and_append_follow_a_rewrite_admitted_without_a_parse() {
    use crate::fixture::writer::{SourceStep, prose, seen};
    let mut w = test_archive();
    w.write("s", prose("s", 1, 1000, "first"));
    let first = w.head("input-s").unwrap();
    let rewritten = w.store_step(SourceStep {
        input: "input-s",
        format: "claude-code",
        change: Change::Rewritten,
        observation: Some(seen("m", "/p/s", 2)),
        bytes: b"other\n",
        length: 6,
    });
    assert_ne!(rewritten.chain, first.chain);
    w.reparse_session(
        "input-s",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 1, 1000, "revised"),
    );
    w.write("s", prose("s", 2, 2000, "appended"));
    let head = w.head("input-s").unwrap();
    assert_eq!((head.chain, head.stored), (rewritten.chain, 8));
    assert_eq!(retained_bytes(&w, "input-s"), b"other\nr\n");
    assert_eq!(texts(&w, "s"), ["revised", "appended"]);
}

#[test]
fn revisions_extents_and_parse_state_follow_appends() {
    let w = test_archive();
    let mut b1 = batch("i", Route::Live, 0, vec![], &[]);
    let file1 = w.archive.prepare_bytes(b"line one\n".as_slice()).unwrap();
    b1.length = 9;
    b1.parse.first_mut().unwrap().parsed_upto = 9;
    let mut b2 = batch("i", Route::Live, 9, vec![], &[]);
    let file2 = w
        .archive
        .prepare_bytes(b"line two\npartial".as_slice())
        .unwrap();
    b2.length = 25;
    b2.parse.first_mut().unwrap().parsed_upto = 18;
    b2.parse.first_mut().unwrap().at_end = false;
    let group = w.commit_readings([(b1, file1), (b2, file2)]).unwrap();
    for (_, parse) in group {
        w.writer.send(parse).unwrap();
    }
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let revs = r
        .query(
            "SELECT number, chain, kind, length FROM inputs.revision ORDER BY number",
            &[],
        )
        .unwrap();
    assert_eq!(
        revs,
        vec![
            serde_json::json!({"number": 1, "chain": 1, "kind": "first", "length": 9}),
            serde_json::json!({"number": 2, "chain": 1, "kind": "appended", "length": 25}),
        ]
    );
    let ext = r
        .query(
            "SELECT chain_offset, length FROM inputs.extent ORDER BY chain_offset",
            &[],
        )
        .unwrap();
    assert_eq!(
        ext,
        vec![
            serde_json::json!({"chain_offset": 0, "length": 9}),
            serde_json::json!({"chain_offset": 9, "length": 16}),
        ]
    );
    let known = r.known_inputs("m").unwrap();
    assert_eq!(known.len(), 1);
    assert_eq!(known[0].stored, 25);
    let state = r
        .chain_state(&known[0].input_id, known[0].chain.unwrap())
        .unwrap();
    assert_eq!(state.parsed_to(), 18);
    // An incomplete chunk still has work: the parser saw 18 of 25 bytes.
    assert_eq!(state.seen_to(), 18);
}

#[test]
fn waiting_at_eof_does_not_hide_a_stored_append_without_parse_progress() {
    let w = test_archive();
    let mut first = batch("i", Route::Live, 0, vec![], &[]);
    first.length = 12;
    let parse = first.parse.first_mut().unwrap();
    parse.parsed_upto = 5;
    parse.at_end = true;
    let first = w.store_reading(first, Some(b"line\npartial")).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    {
        let reader = pool.reader().unwrap();
        let waiting = &reader.known_inputs("m").unwrap()[0];
        let state = reader
            .chain_state(&waiting.input_id, waiting.chain.unwrap())
            .unwrap();
        assert_eq!((state.parsed_to(), state.seen_to()), (5, 12));
    }

    w.store_step(crate::fixture::writer::SourceStep {
        input: &first.input,
        format: "claude-code",
        change: Change::Appended { from: first.length },
        observation: Some(crate::fixture::writer::seen("m", "/p/i", 1)),
        bytes: b"rest",
        length: first.length + 4,
    });
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let reader = pool.reader().unwrap();
    let known = reader.known_inputs("m").unwrap();
    assert_eq!(known[0].stored, 16);
    let state = reader
        .chain_state(&known[0].input_id, known[0].chain.unwrap())
        .unwrap();
    assert_eq!(state.parsed_to(), 5);
    assert_eq!(
        state.seen_to(),
        12,
        "the end-of-file check covered only twelve bytes"
    );
}

#[test]
fn a_compaction_restating_its_main_session_never_takes_the_message_from_it() {
    // A compaction file restates its main session rather than recording a
    // conversation of its own, so a restatement that differs is not shown as
    // the compaction's own message: whichever file is read first, the message
    // stays in the main session with the main session's record. A spawned
    // conversation's own differing copy is the other case
    // (`arrival_orders::a_message_two_conversations_state_differently_shows_each_its_own_source`).
    for main_first in [true, false] {
        let w = test_archive();
        let original = text_message("h1", "s", Role::User, "original", None);
        let copy = text_message("h1", "agent-c", Role::User, "copy", None);
        let main = batch("main", Route::Live, 0, vec![row(0, original)], &["s"]);
        let mut spawned = batch("spawned", Route::Live, 0, vec![row(0, copy)], &[]);
        if let Some(p) = spawned.parse.first_mut() {
            p.output.sessions = vec![Session::new(sid("agent-c"), SessionKind::Compaction)];
        }
        let (first, second) = if main_first {
            (main, spawned)
        } else {
            (spawned, main)
        };
        w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
        w.store_reading(second, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(texts(&w, "s"), ["original"], "main first: {main_first}");
        assert!(texts(&w, "agent-c").is_empty(), "main first: {main_first}");
    }
}

#[test]
fn a_release_runs_once_when_its_batch_is_dropped() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    let released = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&released);
    let mut b = batch("a", Route::Live, 0, vec![], &[]);
    b.release = InFlight::new(move || {
        counter.fetch_add(7, Ordering::SeqCst);
    });
    let copy = b.clone();
    drop(copy);
    assert_eq!(released.load(Ordering::SeqCst), 0, "a clone holds nothing");
    // The writer keeps a batch until its transaction commits, then drops it.
    let w = test_archive();
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    assert_eq!(released.load(Ordering::SeqCst), 7);
}

fn session_in(id: &str, cwd: &str, repo: Option<&str>) -> Session {
    let mut s = Session::new(sid(id), SessionKind::Main);
    s.offer_cwd(cwd);
    s.repo = repo.map(Into::into);
    s
}

fn lookup_batch(input: &str, path: &str, remote: Option<&str>, root: &str) -> Batch {
    let mut b = batch(input, Route::Live, 0, vec![], &[]);
    b.input.format = "polylogue-repo-lookup".into();
    let p = b.parse.first_mut().unwrap();
    p.output.repo_lookups.push(polylogue_model::RepoLookup {
        path: path.into(),
        remote: remote.map(Into::into),
        root_commits: vec![root.into()],
    });
    p.counts = counts(1);
    b
}

fn repo_of(w: &TestArchive, session: &str) -> (Option<String>, Option<String>) {
    // Repository attribution is derived.
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let rows = pool
        .reader()
        .unwrap()
        .query(
            "SELECT repo, repo_root FROM session WHERE id = ?1",
            &[crate::SqlValue::Text(sid(session).to_string())],
        )
        .unwrap();
    let s = |k: &str| rows[0][k].as_str().map(str::to_owned);
    (s("repo"), s("repo_root"))
}

#[test]
fn sessions_take_the_repository_of_the_nearest_lookup_above_their_cwd() {
    let w = test_archive();
    let mut b = batch("i1", Route::Live, 0, vec![], &[]);
    let out = &mut b.parse.first_mut().unwrap().output;
    out.sessions
        .push(session_in("deep", "/work/outer/inner/src", None));
    out.sessions
        .push(session_in("outer", "/work/outer/docs", None));
    out.sessions
        .push(session_in("near", "/work/outer-sibling", None));
    out.sessions
        .push(session_in("own", "/work/outer", Some("git@host:o/own.git")));
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    // The lookup arrives after its sessions: the writer joins them then.
    w.store_reading(
        lookup_batch("l1", "/work/outer", Some("https://host/o/outer.git"), "r1"),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(
        repo_of(&w, "deep"),
        (Some("https://host/o/outer.git".into()), Some("r1".into()))
    );
    // A path prefix that is not a whole component is another directory.
    assert_eq!(repo_of(&w, "near"), (None, None));
    // The session's own record names its repository; the root still joins.
    assert_eq!(
        repo_of(&w, "own"),
        (Some("git@host:o/own.git".into()), Some("r1".into()))
    );
    // A nested repository is nearer than the outer one.
    w.store_reading(
        lookup_batch("l2", "/work/outer/inner", None, "r2"),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    // It has no remote, so the outer remote no longer describes the session.
    assert_eq!(repo_of(&w, "deep"), (None, Some("r2".into())));
    assert_eq!(
        repo_of(&w, "outer"),
        (Some("https://host/o/outer.git".into()), Some("r1".into()))
    );
    // A session written after its lookup joins as it is written.
    let mut b = batch("i2", Route::Live, 0, vec![], &[]);
    let out = &mut b.parse.first_mut().unwrap().output;
    out.sessions.push(session_in("late", "/work/outer/x", None));
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    assert_eq!(
        repo_of(&w, "late"),
        (Some("https://host/o/outer.git".into()), Some("r1".into()))
    );
}

fn call_message(id: &str, call: &str) -> Message {
    let mut m = text_message(id, "s", Role::Assistant, "", None);
    m.blocks = vec![Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(call.into()),
        tool: Some("Bash".into()),
        action: polylogue_model::ToolAction::Shell,
        input: Json::Null,
        command: Some("cargo test".into()),
        path: None,
    }];
    m
}

/// A call whose source does not name its tool is stored with no tool, not
/// with a word a real tool could have: `tool:unknown` cannot match it, and
/// the session's tool counts leave it out (plnext-sjuf.48).
#[test]
fn a_tool_the_source_does_not_name_is_stored_as_unknown() {
    let w = test_archive();
    let mut unnamed = call_message("unnamed", "c1");
    if let Block::ToolCall { tool, .. } = &mut unnamed.blocks[0] {
        *tool = None;
    }
    let named = call_message("named", "c2");
    w.store_reading(
        batch(
            "calls",
            Route::Live,
            0,
            vec![row(1, unnamed), row(2, named)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(
        r.query("SELECT tool FROM tool_call ORDER BY tool", &[])
            .unwrap(),
        vec![
            serde_json::json!({"tool": null}),
            serde_json::json!({"tool": "Bash"})
        ]
    );
    assert_eq!(
        r.query(
            "SELECT value, count FROM session_field_count WHERE field = 'tool'",
            &[]
        )
        .unwrap(),
        vec![serde_json::json!({"value": "Bash", "count": 1})]
    );
}

/// A title and its source, and a tool result's message and block, are
/// each stored as one fact: present whole or absent whole, and read back as
/// written (plnext-sjuf.59).
#[test]
fn titles_and_tool_results_are_stored_whole_or_not_at_all() {
    let w = test_archive();
    let mut result = text_message("result", "s", Role::User, "", None);
    result.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("answered".into()),
        outcome: ToolOutcome::Ok,
        output: Some("done".into()),
        data: None,
        attachments: Vec::new(),
        output_file: None,
    }];
    let mut b = batch(
        "titles",
        Route::Live,
        0,
        vec![
            row(1, call_message("answered-call", "answered")),
            row(2, call_message("open-call", "open")),
            row(3, result),
        ],
        &["s", "untitled"],
    );
    b.parse[0].output.sessions[0].title = Some(polylogue_model::Title {
        text: "a stated title".into(),
        source: polylogue_model::TitleSource::Generated,
    });
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let title = |id: &str| r.session(&sid(id)).unwrap().unwrap().title;
    assert_eq!(
        title("s"),
        Some(polylogue_model::Title {
            text: "a stated title".into(),
            source: polylogue_model::TitleSource::Generated,
        })
    );
    assert_eq!(title("untitled"), None);
    assert_eq!(
        r.query(
            "SELECT call_id, result_message_id, result_position FROM tool_call ORDER BY call_id",
            &[]
        )
        .unwrap(),
        vec![
            serde_json::json!({"call_id": "answered", "result_message_id": "claude-code:result", "result_position": 0}),
            serde_json::json!({"call_id": "open", "result_message_id": null, "result_position": null}),
        ]
    );
    drop(r);
    drop(pool);
    // Half of either fact is refused by the index itself.
    let index = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    assert!(
        index
            .execute(
                "UPDATE session SET title_source = NULL WHERE title IS NOT NULL",
                []
            )
            .is_err()
    );
    assert!(
        index
            .execute(
                "UPDATE tool_call SET result_position = NULL WHERE call_id = 'answered'",
                []
            )
            .is_err()
    );
}

fn reasons(w: &TestArchive) -> Vec<(String, String)> {
    // Outcome reasons of calls left behind are read from the rows.
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .query(
            &crate::fixture::writer::calls_with_reasons("t.call_id"),
            &[],
        )
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["call_id"].as_str().unwrap().to_owned(),
                r["outcome_reason"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn a_call_the_session_went_past_without_a_result_will_never_get_one() {
    let w = test_archive();
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![row(10, call_message("a", "c1"))],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    // The last response's call may still be answered.
    assert_eq!(reasons(&w), [("c1".into(), "no_result".into())]);
    let later = vec![row(20, call_message("b", "c2"))];
    w.store_reading(
        batch("i1", Route::Live, 100, later, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_eq!(
        reasons(&w),
        [
            ("c1".into(), "passed_without_result".into()),
            ("c2".into(), "no_result".into())
        ]
    );
}

#[test]
fn pairing_a_call_again_keeps_its_reason() {
    let w = test_archive();
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![
                row(10, call_message("a", "c1")),
                row(20, call_message("b", "c2")),
            ],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let summarized: Vec<(String, String)> = vec![
        ("c1".into(), "passed_without_result".into()),
        ("c2".into(), "no_result".into()),
    ];
    assert_eq!(reasons(&w), summarized);
    // Another input states only that c1 has no result. Composition pairs
    // the call again; with no summary run in between, its reason stays.
    let mut notice = batch("i2", Route::Live, 0, Vec::new(), &["s"]);
    notice.parse[0]
        .output
        .background
        .push(polylogue_model::batch::BackgroundUpdate {
            turn_id: None,
            result_at: None,
            result_at_evidence: Default::default(),
            reported_duration_ms: None,
            session: sid("s"),
            task_id: "synthetic-process".into(),
            call_id: Some("c1".into()),
            outcome: ToolOutcome::NoResult,
            output_file: None,
        });
    w.store_reading(notice, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(reasons(&w), summarized);
    // The summary, run again, reaches the same reasons.
    w.writer.flush().unwrap();
    assert_eq!(reasons(&w), summarized);
}

/// A call's reason has one owner. Composition writes the call's row and
/// nothing else changes it; the reason of a call no result answers is read
/// from the rows after it. A reading replaced by one that changes another
/// message composes the session again: the unanswered call's row and its
/// reason stay as they were, before any summary runs and after.
#[test]
fn a_replaced_reading_leaves_an_unanswered_calls_row_and_reason_as_they_were() {
    let w = test_archive();
    let rows = |text: &str| {
        vec![
            row(10, call_message("a", "c1")),
            row(20, call_message("b", "c2")),
            row(
                30,
                text_message("t", "s", Role::Assistant, text, Some("end_turn")),
            ),
        ]
    };
    let receipt = w
        .store_reading(
            batch("i1", Route::Live, 0, rows("first words"), &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    w.writer.flush().unwrap();
    let stored = |w: &TestArchive| {
        ReadPool::open(&w.archive)
            .unwrap()
            .reader()
            .unwrap()
            .query(
                "SELECT call_id, outcome, outcome_reason FROM tool_call ORDER BY call_id",
                &[],
            )
            .unwrap()
    };
    let expected: Vec<(String, String)> = vec![
        ("c1".into(), "passed_without_result".into()),
        ("c2".into(), "passed_without_result".into()),
    ];
    assert_eq!(reasons(&w), expected);
    let before = stored(&w);
    let mut replacement = batch("i1", Route::Live, 0, rows("other words"), &["s"]);
    let mut parse = Replacement::new().unwrap();
    parse.push(replacement.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(replacement.input, receipt.chain, receipt.length, parse)
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(stored(&w), before);
    assert_eq!(reasons(&w), expected);
    w.writer.flush().unwrap();
    assert_eq!(stored(&w), before);
    assert_eq!(reasons(&w), expected);
}

#[test]
fn dropping_the_writer_drains_accepted_work_with_sender_clones_alive() {
    let w = test_archive();
    let queued = w
        .commit_source(
            batch(
                "shutdown",
                Route::Live,
                0,
                vec![row(
                    0,
                    text_message("kept", "s", Role::User, "stored before stop", None),
                )],
                &["s"],
            ),
            &SOURCE_RECORD,
        )
        .unwrap();
    let (writer, archive, _lock, _dir) = w.into_parts();
    let sender = writer.sender();
    sender.send(queued).unwrap();
    let crate::writer::SubmitOutcome::Committing(received) = sender
        .archive()
        .try_submit(crate::writer::CheckedRequest {
            request: crate::fixture::authored::operator_request(
                crate::user_writes::new_request_id(),
                polylogue_model::user::UserWrite::SetSetting {
                    key: "browser.actions".into(),
                    value: "on".into(),
                    machine: None,
                },
            ),
            scope: None,
            preparation: None,
            parent: None,
        })
        .unwrap()
    else {
        panic!("the user queue has room")
    };
    let (done, stopped) = sync_channel(1);
    let thread = std::thread::spawn(move || {
        drop(writer);
        done.send(()).unwrap();
    });
    stopped
        .recv()
        .expect("writer drop waited for stored senders");
    thread.join().unwrap();
    assert!(received.recv().unwrap().is_ok());
    assert!(matches!(sender.summarize(), Err(StoreError::WriterGone)));
    let reads = ReadPool::open(&archive).unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(
        reader.messages(&sid("s"), false).unwrap()[0].text(),
        "stored before stop"
    );
    assert_eq!(
        reader.setting_value("browser.actions", "").unwrap(),
        Some(polylogue_model::settings::Value::Boolean(true))
    );
}

#[test]
fn source_arrival_order_does_not_change_message_order_or_derived_title() {
    let view = |inputs: [&str; 2]| {
        let w = test_archive();
        for input in inputs {
            let rows = if input == "input-a" {
                vec![
                    row(
                        0,
                        text_message("earlier", "s1", Role::User, "First question", None),
                    ),
                    row(
                        10,
                        text_message("shared", "s1", Role::User, "Shared question", None),
                    ),
                ]
            } else {
                vec![
                    row(
                        0,
                        text_message("shared", "s1", Role::User, "Shared question", None),
                    ),
                    row(
                        10,
                        text_message("later", "s1", Role::User, "Later question", None),
                    ),
                ]
            };
            w.store_reading(
                batch(input, Route::Live, 0, rows, &["s1"]),
                Some(&SOURCE_RECORD),
            )
            .unwrap();
            w.writer.flush().unwrap();
        }
        w.writer.summarize().unwrap();
        let reads = ReadPool::open(&w.archive).unwrap();
        let r = reads.reader().unwrap();
        let messages = r
            .messages(&sid("s1"), false)
            .unwrap()
            .into_iter()
            .map(|m| m.id.to_string())
            .collect::<Vec<_>>();
        let title = r
            .query(
                "SELECT prompt_title FROM session WHERE id = 'claude-code:s1'",
                &[],
            )
            .unwrap();
        (messages, title)
    };
    let forward = view(["input-a", "input-z"]);
    let reversed = view(["input-z", "input-a"]);
    assert_eq!(forward, reversed);
    assert_eq!(
        forward.0,
        [
            "claude-code:earlier",
            "claude-code:shared",
            "claude-code:later"
        ]
    );
    assert_eq!(forward.1[0]["prompt_title"], "First question");
}

mod restating;

mod content_ids;

mod name_binding;

mod array_order;

mod record_order;

mod metadata;

mod observation_order;

mod parse_positions;

mod authorship;

mod hash_order;

mod documents;

mod search_settles;

/// User writes commit on the authored writer, not behind the index writer's
/// queue: one submitted while the index writer is held inside a batch, with
/// more batches queued behind it, commits before the index writer goes on.
#[test]
fn a_user_write_goes_ahead_of_queued_batches() {
    let w = test_archive();
    let sender = w.writer.sender();
    // The writer stops inside batch `a` (its release runs after `a`
    // commits) until the gate opens.
    let (entered, inside) = sync_channel(1);
    let (open, gate) = sync_channel::<()>(1);
    let mut a = w
        .commit_source(batch("a", Route::Live, 0, vec![], &[]), &SOURCE_RECORD)
        .unwrap();
    let queued_batches: Vec<_> = ["b", "c", "d", "e", "f"]
        .into_iter()
        .map(|name| {
            w.commit_source(batch(name, Route::Live, 0, vec![], &[]), &SOURCE_RECORD)
                .unwrap()
        })
        .collect();
    a.release = InFlight::new(move || {
        entered.send(()).unwrap();
        gate.recv().unwrap();
    });
    sender.send(a).unwrap();
    inside.recv().unwrap();
    // The source bytes already exist; parsed batches fill the queue behind it
    // (it has room for them, so each send returns once queued).
    for parse in queued_batches {
        sender.send(parse).unwrap();
    }
    let crate::writer::SubmitOutcome::Committing(user) = sender
        .archive()
        .try_submit(crate::writer::CheckedRequest {
            request: crate::fixture::authored::operator_request(
                crate::user_writes::new_request_id(),
                polylogue_model::user::UserWrite::SetSetting {
                    key: "browser.actions".into(),
                    value: "on".into(),
                    machine: None,
                },
            ),
            scope: None,
            preparation: None,
            parent: None,
        })
        .unwrap()
    else {
        panic!("the user queue has room")
    };
    let answer = user.recv_timeout(std::time::Duration::from_secs(30));
    open.send(()).unwrap();
    assert!(
        matches!(answer, Ok(Ok(_))),
        "the user write must commit while the index writer is held: {answer:?}"
    );
    let authored = Connection::open(w.archive.paths.authored_db()).unwrap();
    let value: Option<bool> = authored
        .query_row(
            "SELECT json_extract(value,'$.value.value') FROM annotation WHERE kind='setting' AND key='browser.actions'",
            [],
            |r| r.get(0),
        )
        .optional()
        .unwrap();
    assert_eq!(value, Some(true));
    assert!(w.writer.flush().unwrap().errors.is_empty());
}

mod attachments;
mod reparse;

mod segments;
#[test]
fn parse_positions_and_rows_commit_atomically_during_build() {
    let w = test_archive();
    let index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    index.execute_batch("CREATE TRIGGER refuse_position BEFORE INSERT ON parse_state BEGIN SELECT RAISE(ABORT,'position write failed'); END;").unwrap();
    let parsed = || {
        batch(
            "atomic-position",
            Route::Live,
            0,
            vec![MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: 0,
                end: 100,
                message: text_message(
                    "atomic-message",
                    "atomic-session",
                    Role::User,
                    "committed text",
                    None,
                ),
                attributes: Default::default(),
            }],
            &["atomic-session"],
        )
    };
    let parsed = w.commit_source(parsed(), &SOURCE_RECORD).unwrap();
    w.writer.send(parsed.clone()).unwrap();
    assert!(!w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.status(&[]).unwrap().messages, 0);
    let progress = reader.latest_chain("atomic-position").unwrap().unwrap();
    assert_eq!(progress.state, polylogue_model::chain::ChainState::Unparsed);
    drop(reader);
    index.execute_batch("DROP TRIGGER refuse_position").unwrap();
    w.writer.send(parsed).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let reader = pool.reader().unwrap();
    assert_eq!(reader.status(&[]).unwrap().messages, 1);
    let text: i64 = index.query_row(
        "SELECT t.id FROM text t JOIN block b ON b.text_id=t.id JOIN message m ON m.pk=b.message_pk",
        [], |r| r.get(0),
    ).unwrap();
    assert_eq!(
        crate::text_rows::read(&index, text).unwrap(),
        "committed text"
    );
    assert_eq!(
        reader
            .latest_chain("atomic-position")
            .unwrap()
            .unwrap()
            .state
            .parsed_to(),
        100
    );
}

#[test]
fn recorded_message_sessions_preserve_ambiguity_after_shown_row_deduplication() {
    let w = test_archive();
    for (input, session, text) in [
        ("a", "first", "earlier body"),
        ("b", "second", "later body"),
    ] {
        w.store_reading(
            batch(
                input,
                Route::Live,
                0,
                vec![row(
                    0,
                    text_message(
                        "same-native-id",
                        session,
                        Role::Assistant,
                        text,
                        Some("end_turn"),
                    ),
                )],
                &[session],
            ),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    }
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let reads = ReadPool::open(&w.archive).unwrap();
    let reader = reads.reader().unwrap();
    let id = MessageId::parse("claude-code:same-native-id").unwrap();
    assert!(reader.message_commit(&id).unwrap().is_some());
    let mut sessions = Vec::new();
    reader
        .visit_message_sessions(&id, |session| {
            sessions.push(session);
            Ok(std::ops::ControlFlow::Continue(()))
        })
        .unwrap();
    assert_eq!(sessions, [sid("first"), sid("second")]);
    let mut visits = 0;
    reader
        .visit_message_sessions(&id, |_| {
            visits += 1;
            Ok(std::ops::ControlFlow::Break(()))
        })
        .unwrap();
    assert_eq!(visits, 1);
    let mut absent = false;
    reader
        .visit_message_sessions(&MessageId::parse("claude-code:absent").unwrap(), |_| {
            absent = true;
            Ok(std::ops::ControlFlow::Continue(()))
        })
        .unwrap();
    assert!(!absent);
}

#[test]
fn a_refused_reading_in_a_group_of_independent_inputs_costs_only_itself() {
    let w = test_archive();
    let mut group = Vec::new();
    for (input, session, text, byte) in [
        ("refused-group-input", "refused", "refused body", b'a'),
        ("accepted-group-input", "accepted", "accepted body", b'b'),
    ] {
        let parse = batch(
            input,
            Route::Live,
            0,
            vec![row(
                0,
                text_message(
                    &format!("{session}-message"),
                    session,
                    Role::User,
                    text,
                    None,
                ),
            )],
            &[session],
        );
        let file = w.archive.prepare_bytes([byte; 100].as_slice()).unwrap();
        group.push((parse, file));
    }
    let group = w
        .commit_readings(group)
        .unwrap()
        .into_iter()
        .map(|(_, parse)| PreparedBatch::new(parse, vec![]))
        .collect();
    crate::fault::arm(
        "write.input",
        "refused-group-input",
        crate::fault::Action::Fail,
        0,
        64,
    );
    let results = w.writer.store_group(group).unwrap();
    assert_eq!(results.len(), 2);
    assert!(
        matches!(&results[0], Err(error) if error.to_string().contains("injected fault at write.input")),
        "{results:?}"
    );
    assert_eq!(
        results[1]
            .as_ref()
            .map(|committed| committed.stored.input.as_str())
            .ok(),
        Some("accepted-group-input"),
        "{results:?}"
    );
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert!(texts(&w, "refused").is_empty());
    assert_eq!(texts(&w, "accepted"), ["accepted body"]);
}

#[test]
fn a_user_write_wakes_an_idle_writer_while_the_bulk_queue_lock_is_held() {
    let w = test_archive();
    let sender = w.writer.sender();
    // A bulk sender holding the queue's lock (as one waiting for room does)
    // must not stop a user write from waking the idle writer.
    let held = sender.index.bulk.lock().unwrap();
    let (done, finished) = sync_channel(1);
    std::thread::spawn({
        let sender = sender.clone();
        move || {
            let outcome = sender
                .archive()
                .user(crate::fixture::authored::operator_request(
                    crate::user_writes::new_request_id(),
                    polylogue_model::user::UserWrite::SetSetting {
                        key: "browser.actions".into(),
                        value: "on".into(),
                        machine: None,
                    },
                ));
            done.send(outcome.is_ok()).unwrap();
        }
    });
    // Bounds a hang only; a woken writer commits a setting in milliseconds.
    let committed = finished.recv_timeout(std::time::Duration::from_secs(30));
    drop(held);
    assert_eq!(committed, Ok(true));
}

/// A session whose chain is still being parsed is not summarized after
/// every parse batch: the summary worker leaves it until the parse reaches
/// the end of the stored bytes (or a few seconds pass), then folds it once.
/// A caller that waits for every summary (`derive`) takes it at once.
#[test]
fn a_session_mid_parse_waits_for_its_chain_before_its_summary() {
    let w = test_archive();
    let mut first = batch(
        "long",
        Route::Live,
        0,
        vec![row(
            1,
            text_message("a", "s", Role::User, "first part", None),
        )],
        &["s"],
    );
    first.parse[0].at_end = false;
    w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let waiting = |pool: &ReadPool| {
        pool.reader()
            .unwrap()
            .query(
                "SELECT d.waiting_since IS NOT NULL AS waiting FROM summary_pending d
                 JOIN session s ON s.pk = d.session_pk WHERE s.id = 'claude-code:s'",
                &[],
            )
            .unwrap()
    };
    assert_eq!(waiting(&pool), [serde_json::json!({"waiting": 1})]);
    // The parse reaches the end of the stored bytes: the session is settled
    // and summarized without a caller asking.
    let mut rest = batch(
        "long",
        Route::Live,
        100,
        vec![row(
            110,
            text_message("b", "s", Role::User, "last part", None),
        )],
        &["s"],
    );
    rest.parse[0].at_end = true;
    w.store_reading(rest, Some(&SOURCE_RECORD)).unwrap();
    let started = std::time::Instant::now();
    while w.writer.summaries_pending().unwrap() > 0 {
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "a settled session was not summarized"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(waiting(&pool).is_empty());
}
