//! Small archives written row by row through the real writer, for the
//! query language's tests in this crate and in the daemon: `morrow()`
//! borrows the Morrow example's session numbering but not its figures (the
//! examples themselves run on the real archive), `worked()` is one session
//! that claims, tests, commits and closes, and `logical_work()` relates
//! sessions in different directories and days.

use super::writer::{WriterArchive, event, link, message_in, result_block};
use polylogue_model::{
    Block, ErrorReason, LinkKind, Message, PromptKind, Role, Session, SessionId, SessionKind,
    ToolAction, ToolOutcome, Usage,
};
use serde_json::Value;

pub const DAY: i64 = 86_400_000;
/// 2026-10-01T12:00Z.
pub const OCT1: i64 = 1_790_856_000_000;

pub fn at(day: i64, hour: i64) -> Option<i64> {
    Some(OCT1 + (day - 1) * DAY + (hour - 12) * 3_600_000)
}

/// A main session `id` (a full session ID) with no other stated facts.
pub fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

/// A session with the facts its source states: kind, working directory,
/// repository and start time (ms).
pub fn session_with(
    id: &str,
    kind: SessionKind,
    cwd: Option<&str>,
    repo: Option<&str>,
    started: Option<i64>,
) -> Session {
    let mut s = Session::new(SessionId::parse(id).unwrap(), kind);
    // A source names a repository as that of a directory.
    s.cwd = cwd
        .map(str::to_owned)
        .or_else(|| repo.map(|repo| format!("/checkouts/{repo}")))
        .into_iter()
        .collect();
    s.repo = repo.map(str::to_owned);
    s.started = started.and_then(polylogue_model::Timestamp::from_unix_ms);
    if s.started.is_some() {
        s.started_quality = polylogue_model::TimeQuality::Intrinsic;
        s.started_precision = Some(polylogue_model::Precision::Instant);
    }
    s
}

/// A message of `session` (a full ID) under the full message ID `id`
/// holding `text`; `at` in ms, `None` for a message its source does not time.
pub fn msg(session: &str, id: &str, role: Role, text: &str, at: Option<i64>) -> Message {
    let mut m = message_in(
        session,
        id,
        role,
        at.unwrap_or(0),
        vec![Block::Text { text: text.into() }],
    );
    if at.is_none() {
        m.at = None;
        m.at_quality = polylogue_model::TimeQuality::Unknown;
        m.at_precision = None;
    }
    m
}

/// A model with a catalog price of 250 nano-USD an input token.
pub const HAIKU: &str = "claude-3-haiku-20240307";
/// The catalog's input price of `model`, nano-USD a token.
pub fn input_nusd(model: &str) -> i64 {
    match model {
        HAIKU => 250,
        "claude-opus-5-5" => 4_000,
        other => panic!("no test price for {other}"),
    }
}

/// `m` answered by `model` with input tokens that cost exactly `nusd` at the
/// catalog's price and no output tokens: a known API-equivalent cost.
pub fn priced(mut m: Message, model: &str, nusd: i64) -> Message {
    let rate = input_nusd(model);
    assert_eq!(nusd % rate, 0, "{nusd} is not a whole number of tokens");
    m.model = Some(model.into());
    m.usage = Usage {
        input: Some((nusd / rate) as u64),
        output: Some(0),
        ..Usage::default()
    };
    m
}

/// A tool call's block, as a parser makes it: a call with a command is a
/// shell call, one with a path a file edit.
pub fn call_block(call_id: &str, tool: &str, command: Option<&str>, path: Option<&str>) -> Block {
    Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(call_id.into()),
        tool: Some(tool.into()),
        action: if command.is_some() {
            ToolAction::Shell
        } else if path.is_some() {
            ToolAction::FileEdit
        } else {
            ToolAction::Other
        },
        input: Value::Null,
        command: command.map(Into::into),
        path: path.map(Into::into),
    }
}

/// A tool's outcome: success, or failure with the exit code.
pub fn outcome(exit: Option<i64>) -> ToolOutcome {
    match exit {
        None | Some(0) => ToolOutcome::Ok,
        Some(code) => ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(code)),
        },
    }
}

/// The harness's message carrying `results` (call ID, outcome, output) for
/// the calls of the message `call_message` (a full ID) at `at`.
pub fn results(
    session: &str,
    call_message: &str,
    at: Option<i64>,
    results: Vec<(String, ToolOutcome, &str)>,
) -> Message {
    let mut m = msg(session, &format!("{call_message}-r"), Role::User, "", at);
    m.prompt_kind = Some(PromptKind::Harness);
    m.blocks = results
        .into_iter()
        .map(|(id, outcome, output)| result_block(&id, outcome, output))
        .collect();
    m
}

/// An assistant message `id` making one call, of `tool` with its command
/// and path, and the harness's message with its result, both at `at`. The
/// call's response is priced at zero so its session's cost stays known.
pub fn call_turn(
    session: &str,
    id: &str,
    at: Option<i64>,
    (tool, command, path): (&str, Option<&str>, Option<&str>),
    exit: Option<i64>,
    output: &str,
) -> Vec<Message> {
    let mut call = msg(session, id, Role::Assistant, "", at);
    call.blocks = vec![call_block(&format!("{id}-c"), tool, command, path)];
    vec![
        priced(call, HAIKU, 0),
        results(
            session,
            id,
            at,
            vec![(format!("{id}-c"), outcome(exit), output)],
        ),
    ]
}

/// An archive of `sessions`, each written through the real writer.
pub fn written(sessions: Vec<(Session, Vec<Message>)>) -> WriterArchive {
    let mut fx = WriterArchive::new();
    fx.write_many(sessions);
    fx
}

/// A message ID in its session's origin, as every stored message has.
pub fn scoped(session: &str, native_id: &str) -> String {
    use polylogue_model::{MessageId, NativeId};
    MessageId::new(
        SessionId::parse(session).unwrap().origin().clone(),
        NativeId::new(native_id).unwrap(),
    )
    .to_string()
}

/// Sessions #1–#8 numbered as in the example's FACTS table, with hand-chosen
/// figures that differ from it. Costs come from priced usage under the
/// built-in catalog; tool calls are blocks of their messages, answered by
/// the harness's result messages.
pub fn morrow() -> WriterArchive {
    let mut fx = WriterArchive::new();
    let cc = |n: u8| format!("claude-code:7f3a2c10-000{n}-4000-8000-00000000000{n}");
    let ids: Vec<String> = (1..=4).map(cc).collect();
    let cwd = Some("/home/op/morrow");

    // #1 claude-code, Oct 1, cost 1.26, 3 prompts, 6 calls.
    let mut m1 = vec![];
    for i in 0..3 {
        m1.push(msg(
            &ids[0],
            &scoped(&ids[0], &format!("m1p{i}")),
            Role::User,
            "please fix the parser",
            at(1, 9 + i),
        ));
        let id = scoped(&ids[0], &format!("m1a{i}"));
        let mut answer = msg(&ids[0], &id, Role::Assistant, "done", at(1, 9 + i));
        for j in 0..2 {
            answer.blocks.push(call_block(
                &format!("{id}-{j}"),
                "Bash",
                Some("cargo build"),
                None,
            ));
        }
        m1.push(priced(answer, HAIKU, 420_000_000));
        m1.push(results(
            &ids[0],
            &id,
            at(1, 9 + i),
            (0..2)
                .map(|j| (format!("{id}-{j}"), ToolOutcome::Ok, "ok"))
                .collect(),
        ));
    }
    fx.write_session(
        session_with(&ids[0], SessionKind::Main, cwd, None, at(1, 9)),
        m1,
    );
    // #2 claude-code, Oct 2, cost 2.85, chrono decision, a failing cargo
    // test, then an edit and a passing test; the answer making the last
    // call is the session's last response.
    let mut m2 = vec![];
    for (n, text, hour) in [
        (0, "let's use chrono, not time", 9),
        (1, "now run the tests", 10),
        (2, "ship it", 11),
    ] {
        m2.push(msg(
            &ids[1],
            &scoped(&ids[1], &format!("m2p{n}")),
            Role::User,
            text,
            at(2, hour),
        ));
    }
    m2.extend(call_turn(
        &ids[1],
        &scoped(&ids[1], "m2c0"),
        at(2, 10),
        ("Bash", Some("cargo test"), None),
        Some(101),
        "test failed: weekday_offset",
    ));
    m2.extend(call_turn(
        &ids[1],
        &scoped(&ids[1], "m2c1"),
        at(2, 11),
        ("Edit", None, Some("src/date.rs")),
        None,
        "",
    ));
    let a2 = scoped(&ids[1], "m2a0");
    let mut answer = msg(
        &ids[1],
        &a2,
        Role::Assistant,
        "Switching to chrono.",
        at(2, 12),
    );
    answer.blocks.push(call_block(
        &format!("{a2}-c"),
        "Bash",
        Some("cargo test"),
        None,
    ));
    m2.push(priced(answer, HAIKU, 2_850_000_000));
    m2.push(results(
        &ids[1],
        &a2,
        at(2, 12),
        vec![(format!("{a2}-c"), ToolOutcome::Ok, "ok")],
    ));
    fx.write_session(
        session_with(&ids[1], SessionKind::Main, cwd, None, at(2, 9)),
        m2,
    );
    // #3 subagent of #2, Oct 2, uses claude-opus-5-5, cost 0.16.
    fx.links.push(link(LinkKind::Spawn, &ids[1], &ids[2]));
    fx.write_session(
        session_with(&ids[2], SessionKind::Subagent, None, None, at(2, 13)),
        vec![priced(
            msg(
                &ids[2],
                &scoped(&ids[2], "m3a0"),
                Role::Assistant,
                "searched the docs for chrono",
                at(2, 13),
            ),
            "claude-opus-5-5",
            160_000_000,
        )],
    );
    // #4 claude-code, Oct 3, resumes #2, cost 1.59, compacted at 11:00.
    let mut m4: Vec<Message> = (0..3)
        .map(|i| {
            msg(
                &ids[3],
                &scoped(&ids[3], &format!("m4p{i}")),
                Role::User,
                "continue",
                at(3, 9 + i),
            )
        })
        .collect();
    let a4 = scoped(&ids[3], "m4a0");
    let mut answer = msg(&ids[3], &a4, Role::Assistant, "continuing", at(3, 10));
    answer.blocks.push(call_block(
        &format!("{a4}-c"),
        "Bash",
        Some("cargo clippy"),
        None,
    ));
    m4.push(priced(answer, HAIKU, 1_590_000_000));
    m4.push(results(
        &ids[3],
        &a4,
        at(3, 10),
        vec![(format!("{a4}-c"), outcome(Some(1)), "warning")],
    ));
    fx.links.push(link(LinkKind::Resume, &ids[1], &ids[3]));
    let mut compaction = event(&ids[3], "compaction", at(3, 11).unwrap(), None);
    compaction.data = serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap();
    fx.events.push(compaction);
    fx.write_session(
        session_with(&ids[3], SessionKind::Main, cwd, None, at(3, 9)),
        m4,
    );
    // #5, #6 codex in morrow; #6 forks #5. Neither answer names a priced
    // model, so their costs are unknown.
    let (c5, c6) = (
        "codex:01a20000-0005-7000-8000-000000000005",
        "codex:01a20000-0006-7000-8000-000000000006",
    );
    fx.write_session(
        session_with(
            c5,
            SessionKind::Main,
            None,
            Some("https://github.com/op/morrow"),
            at(5, 9),
        ),
        vec![msg(
            c5,
            &scoped(c5, "m5a0"),
            Role::Assistant,
            "codex answer five",
            at(5, 9),
        )],
    );
    fx.links.push(link(LinkKind::Fork, c5, c6));
    fx.write_session(
        session_with(c6, SessionKind::Main, None, Some("op/morrow"), at(6, 9)),
        vec![msg(
            c6,
            &scoped(c6, "m6a0"),
            Role::Assistant,
            "codex answer six",
            at(6, 9),
        )],
    );
    // #7 chatgpt with an abandoned branch: the active leaf is the first
    // prompt, and the edited prompt and its answer lie off the path; #8
    // claude-ai, no model.
    let c7 = "chatgpt:abc-7";
    let first = scoped(c7, "m7p0");
    let edited = scoped(c7, "m7p1");
    let mut abandoned = msg(
        c7,
        &scoped(c7, "m7a1"),
        Role::Assistant,
        "abandoned",
        at(4, 9),
    );
    abandoned.parent = Some(polylogue_model::MessageId::parse(&edited).unwrap());
    fx.events
        .push(event(c7, "active_leaf", at(4, 10).unwrap(), Some(&first)));
    fx.write_session(
        session_with(c7, SessionKind::Main, None, None, at(4, 9)),
        vec![
            msg(c7, &first, Role::User, "dates", at(4, 9)),
            msg(c7, &edited, Role::User, "edited dates", at(4, 9)),
            abandoned,
        ],
    );
    let c8 = "claude-ai:abc-8";
    fx.write_session(
        session_with(c8, SessionKind::Main, None, None, at(7, 9)),
        vec![msg(
            c8,
            &scoped(c8, "m8p0"),
            Role::User,
            "Shorter, and mention chrono.",
            at(7, 9),
        )],
    );

    fx.note(
        "tag",
        Some("project:morrow"),
        None,
        &format!("session:{}", ids[1]),
    );
    fx.note("tag", Some("research"), None, "session:chatgpt:abc-7");
    fx.note(
        "decision",
        None,
        Some("decided: chrono, not time"),
        &format!("message:{}", scoped(&ids[1], "m2p0")),
    );
    fx
}

/// A session that claims a Bead, fails then passes its tests, commits and
/// closes the Bead; derived into its task and commit links.
pub fn worked() -> WriterArchive {
    let mut fx = WriterArchive::new();
    let s = "claude-code:w1";
    let calls: [(&str, Option<i64>, &str, i64); 5] = [
        ("bd update demo-7 --claim", None, "", 0),
        ("cargo test -p store", Some(1), "FAILED", 1),
        ("cargo test -p store", None, "ok", 2),
        ("git commit -m fix", None, "[main 0123abcd] fix", 3),
        ("bd close demo-7", None, "", 4),
    ];
    let mut messages = vec![];
    for (n, (command, exit, output, minute)) in calls.into_iter().enumerate() {
        messages.extend(call_turn(
            s,
            &format!("claude-code:w1a{n}"),
            at(2, 12).map(|t| t + minute * 60_000),
            ("Bash", Some(command), None),
            exit,
            output,
        ));
    }
    fx.write_session(session(s), messages);
    fx
}

/// Related sessions have different directories and dates. Logical listings must
/// find the work where it occurred, not just where the root began.
pub fn logical_work() -> WriterArchive {
    let mut fx = WriterArchive::new();
    let links = [
        ("codex:work-root", "codex:work-child", LinkKind::Spawn),
        (
            "codex:work-child",
            "codex:work-continuation",
            LinkKind::Continuation,
        ),
        (
            "codex:work-continuation",
            "codex:work-resume",
            LinkKind::Resume,
        ),
        ("codex:work-resume", "codex:work-fork", LinkKind::Fork),
        (
            "codex:work-root",
            "codex:work-reference",
            LinkKind::Reference,
        ),
    ];
    for (id, kind, cwd, day) in [
        ("codex:work-root", SessionKind::Main, "/w/a", 1),
        ("codex:work-child", SessionKind::Subagent, "/w/b", 2),
        ("codex:work-continuation", SessionKind::Main, "/w/c", 3),
        ("codex:work-resume", SessionKind::Main, "/w/d", 4),
        ("codex:work-fork", SessionKind::Subagent, "/w/e", 5),
        ("codex:work-reference", SessionKind::Main, "/w/f", 6),
    ] {
        // Each child's write states its link to its parent.
        fx.links
            .extend(links.iter().filter(|(_, child, _)| *child == id).map(
                |(parent, child, kind)| {
                    let mut link = link(*kind, parent, child);
                    // A reference states why: here a mention.
                    if *kind == LinkKind::Reference {
                        link.reason = Some(polylogue_model::ReferenceReason::Mention);
                    }
                    link
                },
            ));
        // A known cost: one input token of a priced model.
        let response = priced(
            msg(
                id,
                &scoped(id, &format!("response-{day}")),
                Role::Assistant,
                if day == 5 {
                    "forkneedle completed"
                } else {
                    "work completed"
                },
                at(day, 10),
            ),
            HAIKU,
            250,
        );
        fx.write_session(
            session_with(id, kind, Some(cwd), None, at(day, 9)),
            vec![response],
        );
    }
    fx
}

/// Similarities for `similar:` computed from stored vectors: the texts of the
/// sessions whose ID is `LIKE like` lie along the query, every other text
/// across it.
pub fn similarity(w: &WriterArchive, like: &str) -> std::sync::Arc<crate::vectors::Similarity> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            "SELECT hex(t.hash) AS h, EXISTS (SELECT 1 FROM block b JOIN session s ON s.pk = b.session_pk
                 WHERE b.text_id = t.id AND s.id LIKE ?1) AS near FROM text t",
            &[crate::SqlValue::Text(like.into())],
        )
        .unwrap();
    let vectors: Vec<crate::vectors::Vector> = rows
        .iter()
        .map(|r| {
            let hex = r["h"].as_str().unwrap();
            let text_hash = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            let near = r["near"].as_i64() == Some(1);
            crate::vectors::Vector {
                text_hash,
                chunk: 0,
                values: if near { vec![1.0, 0.0] } else { vec![0.0, 1.0] },
            }
        })
        .collect();
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &vectors,
            &polylogue_model::WallClock::new(jiff::Timestamp::now),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap())
}

/// Similarities for `similar:` from vectors stored for the prose of the
/// sessions `has_vector` accepts (by session ID); other texts have none.
pub fn vectors_for(
    w: &WriterArchive,
    has_vector: impl Fn(&str) -> bool,
) -> std::sync::Arc<crate::vectors::Similarity> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let texts = reader
        .query(
            "SELECT DISTINCT hex(t.hash) AS h, s.id AS session FROM text t \
             JOIN block b ON b.text_id = t.id JOIN session s ON s.pk = b.session_pk \
             WHERE b.kind = 'text'",
            &[],
        )
        .unwrap();
    let mut vectors: Vec<crate::vectors::Vector> = vec![];
    for row in &texts {
        if !has_vector(row["session"].as_str().unwrap_or_default()) {
            continue;
        }
        let hex = row["h"].as_str().unwrap();
        let text_hash: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        if vectors.iter().any(|v| v.text_hash == text_hash) {
            continue;
        }
        // A text's vector depends on the text alone, so storing it again for
        // another selection stores the same vector.
        let angle = f32::from(u16::from_le_bytes([text_hash[0], text_hash[1]])) / 64.0;
        vectors.push(crate::vectors::Vector {
            text_hash,
            chunk: 0,
            values: vec![angle.cos(), angle.sin()],
        });
    }
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &vectors,
            &polylogue_model::WallClock::new(jiff::Timestamp::now),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap())
}

/// The `id` column of each row, shortened to the session's number.
pub fn ids(v: &Value) -> Vec<String> {
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let id = r["session"].as_str().or(r["id"].as_str()).unwrap_or("");
            short(id)
        })
        .collect()
}

pub fn short(id: &str) -> String {
    let n = match id {
        s if s.contains("0001-4000") => "#1",
        s if s.contains("0002-4000") => "#2",
        s if s.contains("0003-4000") => "#3",
        s if s.contains("0004-4000") => "#4",
        s if s.contains("0005-7000") => "#5",
        s if s.contains("0006-7000") => "#6",
        "chatgpt:abc-7" => "#7",
        "claude-ai:abc-8" => "#8",
        other => other,
    };
    n.to_owned()
}
