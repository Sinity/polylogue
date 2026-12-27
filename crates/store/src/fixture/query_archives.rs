//! Small sets of parsed facts for exercising writer and query contracts.

use super::writer::{WriterArchive, message_in, result_block};
use polylogue_model::{
    Block, ErrorReason, Message, PromptKind, Role, Session, SessionId, SessionKind, ToolAction,
    ToolOutcome, Usage,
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

/// A session with the facts its source states: kind, working directory and
/// start time (ms). With no directory, `repo` puts it in a checkout of that
/// remote.
pub fn session_with(
    id: &str,
    kind: SessionKind,
    cwd: Option<&str>,
    repo: Option<&str>,
    started: Option<i64>,
) -> Session {
    let mut s = Session::new(SessionId::parse(id).unwrap(), kind);
    s.cwd = cwd
        .map(str::to_owned)
        .or_else(|| repo.map(super::writer::checkout_of))
        .into_iter()
        .collect();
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
