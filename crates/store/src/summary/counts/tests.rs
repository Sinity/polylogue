use super::*;
use crate::fixture::writer::{WriterArchive, event, message, message_in, result_block};
use polylogue_model::{
    Block, ErrorReason, Message, MessageId, MessageRow, PromptKind, Role, Session, SessionId,
    SessionKind, ToolAction, ToolOutcome,
};

/// A call of `tool` with `action`, as a parser states it.
fn call_block(call_id: &str, tool: &str, action: ToolAction, run_by_script: bool) -> Block {
    Block::ToolCall {
        written_text: None,
        run_by_script,
        call_id: Some(call_id.into()),
        tool: Some(tool.into()),
        action,
        input: Json::Null,
        command: None,
        path: None,
    }
}

fn text(text: &str) -> Block {
    Block::Text { text: text.into() }
}

/// Check the published counts against independent SQL recounts.
fn check_stored(conn: &rusqlite::Connection, pk: i64) -> Value {
    let c = compute(conn, pk).unwrap();
    let stored = read(conn, pk, true).unwrap();
    assert_eq!(
        serde_json::to_value(&c).unwrap(),
        serde_json::to_value(stored).unwrap()
    );
    crate::sql_functions::register(conn).unwrap();
    for (_, column) in crate::session_sql::COUNT_FIELDS {
        let computed: Option<i64> = conn
            .query_row(
                &format!(
                    "SELECT {} FROM session s WHERE pk=?1",
                    crate::session_sql::compute_count("s", column)
                ),
                [pk],
                |r| r.get(0),
            )
            .unwrap();
        let stored: Option<i64> = conn
            .query_row(
                &format!("SELECT {column} FROM session WHERE pk=?1"),
                [pk],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stored, computed, "{column}");
    }
    c
}

#[test]
fn stored_counts_match_the_shown_path_and_action_population() {
    let mut f = WriterArchive::new();
    // human -> command -> model -> harness is the active path, its leaf
    // marked; `off-path` branches from the model's message.
    let parented = |mut m: Message, parent: Option<&str>| {
        m.parent = parent.map(|p| MessageId::parse(&format!("claude-code:counts-{p}")).unwrap());
        m
    };
    let mut command = message("command", "counts", Role::User, 2, vec![text("/help")]);
    command.prompt_kind = Some(PromptKind::Command);
    let model = message(
        "model",
        "counts",
        Role::Assistant,
        3,
        vec![
            Block::Thinking {
                summary: None,
                text: Some("thinking".into()),
                signature: None,
                redacted: false,
            },
            text("three four five"),
            call_block("exec", "exec", ToolAction::Code, false),
            call_block("unknown", "unknown", ToolAction::Other, false),
        ],
    );
    // A command the code cell ran, recorded after the cell and before its
    // result: the cell counts through it.
    let ran = message(
        "ran",
        "counts",
        Role::Assistant,
        3,
        vec![call_block("shell", "shell", ToolAction::Shell, true)],
    );
    let failed = ToolOutcome::Error {
        reason: Some(ErrorReason::ExitCode(1)),
    };
    let mut harness = message(
        "harness",
        "counts",
        Role::User,
        4,
        vec![
            text("not authored prose"),
            result_block("exec", failed.clone(), "failed"),
            result_block("shell", failed.clone(), "failed"),
            result_block("unknown", failed, "failed"),
        ],
    );
    harness.prompt_kind = Some(PromptKind::Harness);
    let off = message(
        "off-path",
        "counts",
        Role::Assistant,
        5,
        vec![text("off path")],
    );
    f.events = vec![event(
        "claude-code:counts",
        "active_leaf",
        6,
        Some("claude-code:counts-harness"),
    )];
    f.write(
        "counts",
        vec![
            parented(
                message("human", "counts", Role::User, 1, vec![text("one two")]),
                None,
            ),
            parented(command, Some("human")),
            parented(model, Some("command")),
            parented(ran, Some("model")),
            parented(harness, Some("ran")),
            parented(off, Some("model")),
        ],
    );
    let conn = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    let c = check_stored(&conn, f.session_pk("claude-code:counts"));
    assert_eq!(
        (
            c.messages,
            c.human_prompts,
            c.human_commands,
            c.words,
            c.human_words,
            c.model_words,
            c.thinking_messages,
            c.tool_calls,
            c.errors
        ),
        // The model's words include its thinking's one word.
        (5, 1, 1, 7, 3, 4, 1, 2, 2)
    );
}

#[test]
fn stored_counts_leave_out_a_captured_turn_the_export_repeats() {
    let mut f = WriterArchive::new();
    let session = || {
        Session::new(
            SessionId::parse("gemini:counted").unwrap(),
            SessionKind::Main,
        )
    };
    let turn = |prompt: &str, reply: &str| {
        vec![
            message_in(
                "gemini:counted",
                prompt,
                Role::User,
                1,
                vec![text("a question")],
            ),
            message_in(
                "gemini:counted",
                reply,
                Role::Assistant,
                2,
                vec![text("an answer here")],
            ),
        ]
    };
    f.write_from(
        "export",
        session(),
        turn("gemini:counted-prompt", "gemini:counted-reply"),
    );
    // The page capture holds the same turn under its own message IDs.
    let captured = turn(
        "gemini:counted-captured-prompt",
        "gemini:counted-captured-reply",
    );
    f.write_output(
        "capture",
        "browser-capture",
        "/p/capture",
        polylogue_model::Output {
            sessions: vec![session()],
            messages: captured
                .into_iter()
                .enumerate()
                .map(|(n, message)| MessageRow {
                    response: None,
                    page_text: false,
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
    assert_eq!(
        f.rows("SELECT id, duplicate_of FROM message WHERE duplicate_of IS NOT NULL ORDER BY id"),
        [
            serde_json::json!({"id": "gemini:counted-captured-prompt", "duplicate_of": "gemini:counted-prompt"}),
            serde_json::json!({"id": "gemini:counted-captured-reply", "duplicate_of": "gemini:counted-reply"}),
        ]
    );
    let conn = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    let c = check_stored(&conn, f.session_pk("gemini:counted"));
    assert_eq!(
        (
            c.messages,
            c.human_prompts,
            c.words,
            c.human_words,
            c.model_words
        ),
        (2, 1, 5, 2, 3)
    );
}

/// The stored counts of `session` and the full recompute over its rows.
fn stored_and_recomputed(w: &crate::fixture::writer::WriterArchive, session: &str) -> (Json, Json) {
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let pk: i64 = conn
        .query_row(
            "SELECT pk FROM session WHERE id = ?1",
            [format!("claude-code:{session}")],
            |r| r.get(0),
        )
        .unwrap();
    let stored = serde_json::to_value(read(conn, pk, true).unwrap()).unwrap();
    let recomputed = serde_json::to_value(compute(conn, pk).unwrap()).unwrap();
    (stored, recomputed)
}

use polylogue_model::Json;

#[test]
fn append_update_equals_full_recompute() {
    use crate::fixture::writer::{WriterArchive, bash, message, prose, sid};
    use polylogue_model::{Block, Event, Output, Role, Session, SessionKind, TimeQuality};
    let mut w = WriterArchive::new();
    let mut seen = Vec::new();
    let mut check = |w: &WriterArchive, stage: &str| {
        let (stored, recomputed) = stored_and_recomputed(w, "s");
        assert_eq!(stored, recomputed, "{stage}");
        seen.push(stored);
    };
    let answer = |n: u32, at: i64, text: &str| {
        message(
            &format!("a{n}"),
            "s",
            Role::Assistant,
            at,
            vec![
                Block::Thinking {
                    summary: None,
                    text: Some("considering".into()),
                    signature: None,
                    redacted: false,
                },
                Block::Text { text: text.into() },
            ],
        )
    };
    // Appends: a prompt, an answer with thinking, a call without its result.
    w.write("s", prose("s", 1, 1_000, "one two three"));
    check(&w, "first prompt");
    w.write("s", vec![answer(1, 2_000, "four five")]);
    check(&w, "append");
    let mut call = bash("s", 1, 3_000, "cargo test", false, "exit 101");
    let result = call.pop().unwrap();
    w.write("s", call);
    check(&w, "call without result");
    // A late result: the call's outcome changes in a later transaction.
    w.write("s", vec![result]);
    check(&w, "late result");
    // A compaction and a new active-path marker: every message but the
    // marked leaf leaves the path in the derive step.
    let event = |kind: &str, after: Option<&str>| Event {
        session: Some(sid("s")),
        kind: kind.into(),
        at: None,
        at_quality: TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: after.map(|id| polylogue_model::MessageId::parse(id).unwrap()),
        range: None,
        data: if kind == "compaction" {
            serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap()
        } else {
            Json::Null
        },
    };
    let start = w.next_byte("input-s");
    w.write_output(
        "input-s",
        "claude-code",
        "/p/s",
        Output {
            sessions: vec![Session::new(sid("s"), SessionKind::Main)],
            events: vec![
                event("compaction", None),
                event("active_leaf", Some("claude-code:s-a1")),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        2,
    );
    assert_eq!(w.next_byte("input-s"), start + 3);
    w.writer.summarize().unwrap();
    check(&w, "compaction and new marker");
    // A rewrite: a snapshot replaces the answer's text.
    w.write_snapshot("s", vec![answer(1, 2_000, "a longer replacement answer")]);
    check(&w, "rewrite");
    // A new input states the same session's prompt again.
    w.write_from(
        "input-copy",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 1, 1_000, "one two three"),
    );
    check(&w, "new input");
    w.write_from(
        "input-copy",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 9, 9_000, "a prompt only the copy has"),
    );
    check(&w, "append to the new input");
    // The stages changed the counts, so agreement is not of unchanged values.
    seen.dedup();
    assert!(seen.len() >= 6, "{seen:?}");
}

#[test]
fn recomputing_counts_reuses_queries_and_binds_each_session() {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        Session::new(SessionId::parse("codex:first").unwrap(), SessionKind::Main),
        vec![message_in(
            "codex:first",
            "codex:first-human",
            Role::User,
            1,
            vec![text("one two")],
        )],
    );
    let mut compaction = event("codex:second", "compaction", 4, None);
    // A compaction states its boundary, here with nothing known of it.
    compaction.data = serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap();
    fixture.events = vec![compaction];
    fixture.write_session(
        Session::new(SessionId::parse("codex:second").unwrap(), SessionKind::Main),
        vec![
            message_in(
                "codex:second",
                "codex:second-human",
                Role::User,
                1,
                vec![text("one two three")],
            ),
            message_in(
                "codex:second",
                "codex:second-model",
                Role::Assistant,
                2,
                vec![
                    text("four five six seven"),
                    crate::fixture::writer::shell_block("call", "false"),
                ],
            ),
            message_in(
                "codex:second",
                "codex:second-result",
                Role::User,
                3,
                vec![result_block(
                    "call",
                    ToolOutcome::Error {
                        reason: Some(ErrorReason::ExitCode(1)),
                    },
                    "",
                )],
            ),
        ],
    );
    let (first, second) = (
        fixture.session_pk("codex:first"),
        fixture.session_pk("codex:second"),
    );
    let mut connection = crate::archive::open_write(&fixture.archive.index_db(), 64).unwrap();
    connection.flush_prepared_statement_cache();
    let preparations = Arc::new(AtomicU64::new(0));
    let observed = preparations.clone();
    // SQLite authorizes a query while compiling it, not on cached execution.
    connection
        .authorizer(Some(move |context: AuthContext<'_>| {
            if matches!(context.action, AuthAction::Select) {
                observed.fetch_add(1, Ordering::Relaxed);
            }
            Authorization::Allow
        }))
        .unwrap();
    assert_eq!(
        compute(&connection, first).unwrap(),
        Value {
            messages: 1,
            human_prompts: 1,
            words: 2,
            human_words: 2,
            ..Default::default()
        }
    );
    let cold = preparations.load(Ordering::Relaxed);
    assert!(cold > 0, "the authorizer must observe a cold query");
    assert_eq!(
        compute(&connection, second).unwrap(),
        // The prompt, the model's call and the tool's result.
        Value {
            messages: 3,
            human_prompts: 1,
            words: 7,
            human_words: 3,
            model_words: 4,
            compactions: 1,
            tool_calls: 1,
            errors: 1,
            ..Default::default()
        }
    );
    assert_eq!(compute(&connection, first).unwrap().messages, 1);
    assert_eq!(
        preparations.load(Ordering::Relaxed),
        cold,
        "recomputing another session prepared the same SQL again"
    );
    connection
        .authorizer(None::<fn(AuthContext<'_>) -> Authorization>)
        .unwrap();
}
