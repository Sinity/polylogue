//! How the entries of a Codex thread's history are named that have no ID of
//! their own, or are two messages.
//!
//! The history of a thread says of some entries only when they ran and in
//! which turn: the client that supplied it does not know what they are.
//! Another file can hold what one of them was. Neither gives an ID, and the
//! place of an entry in the list can be another one in a later history. So
//! both names begin with the entry's [stamp](stamp), by which an entry is
//! found again, and end with its place among those that share it.

/// The format of a thread's history, and of the calls decoded from what a
/// history could not name.
pub const HISTORY_SCHEMA: &str = "codex-typed-history/1";
pub const CALLS_SCHEMA: &str = "codex-mcp-observed/1";

const UNSUPPORTED: &str = "/unsupported:";
const CALL: &str = "/mcp:";
const RESULT: &str = "/result";
const UNKNOWN: &str = "-";

/// What tells an entry without an ID from others: its turn and both its
/// times, in milliseconds as the history gives them.
pub fn stamp(turn: Option<&str>, started: Option<i64>, completed: Option<i64>) -> String {
    let time = |time: Option<i64>| time.map_or_else(|| UNKNOWN.to_owned(), |time| time.to_string());
    format!(
        "{}/{}:{}",
        turn.unwrap_or(UNKNOWN),
        time(started),
        time(completed)
    )
}

/// What a stamp says of the entry's turn and start, which do not change once
/// it has begun, and whether it has ended. `None` for one without a start.
pub fn begun(stamp: &str) -> Option<(&str, bool)> {
    let (begun, completed) = stamp.rsplit_once(':')?;
    let (_, started) = begun.rsplit_once('/')?;
    (started != UNKNOWN).then_some((begun, completed != UNKNOWN))
}

/// The name of the `n`th entry with this stamp whose kind nobody supplied.
pub fn unsupported(stamp: &str, n: u64) -> String {
    format!("{stamp}{UNSUPPORTED}{n}")
}

/// The IDs of all [`unsupported`] entries with one stamp, as text sorts.
pub fn unsupported_with(stamp: &str) -> std::ops::Range<String> {
    let entries = format!("{stamp}{UNSUPPORTED}");
    // The character after the colon that the names go on from.
    let end = format!("{};", entries.trim_end_matches(':'));
    entries..end
}

/// The name of a call decoded from an entry with this stamp: `content`
/// stands for what it holds, `n` for its place among equal ones.
pub fn call(stamp: &str, content: &str, n: u64) -> String {
    format!("{stamp}{CALL}{content}:{n}")
}

/// The name of a call's result, which is one entry with the call.
pub fn result(call: &str) -> String {
    format!("{call}{RESULT}")
}

/// The ID of the call in the ID of its [`result`].
pub fn call_of_result(id: &str) -> Option<&str> {
    id.strip_suffix(RESULT)
}

/// The stamp in the ID of an [`unsupported`] entry, with the session before
/// it.
pub fn stamp_of_unsupported(id: &str) -> Option<&str> {
    Some(id.rsplit_once(UNSUPPORTED)?.0)
}

/// The stamp in the ID of a decoded [`call`], with the session before it.
pub fn stamp_of_call(id: &str) -> Option<&str> {
    Some(id.rsplit_once(CALL)?.0)
}
