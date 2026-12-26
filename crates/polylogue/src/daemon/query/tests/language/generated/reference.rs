//! What a generated query means, worked out directly over the generated
//! rows: a value nobody knows makes a condition unknown (neither it nor
//! its `NOT` matches), defaults are bound once from the top-level
//! conditions, and rows come in each unit's default order.

use std::cmp::Reverse;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

pub const ORIGINS: [&str; 3] = ["claude-code", "codex", "chatgpt"];
pub const REPOS: [&str; 3] = ["op/morrow", "https://github.com/op/morrow", "op/kestrel"];
pub const REPO_NAMES: [&str; 2] = ["morrow", "kestrel"];
/// Two models the built-in price catalog prices (250 and 4 000 nano-USD an
/// input token), so a response's stated cost comes from its usage.
pub const MODELS: [&str; 2] = ["claude-3-haiku-20240307", "claude-opus-5-5"];
pub const WORDS: [&str; 9] = [
    "ParSER", "parse", "chrono", "walrus", "date", "fix", "Żółw", "Naïve", "你好",
];
pub const COMMANDS: [&str; 3] = ["cargo test", "cargo build", "git status"];
/// Role and author.
pub const SPEAKERS: [(&str, &str); 4] = [
    ("user", "human"),
    ("assistant", "model"),
    ("user", "harness"),
    ("user", "unknown"),
];
/// Tool and action.
pub const TOOLS: [(&str, &str); 3] = [
    ("Bash", "shell"),
    ("Edit", "file_edit"),
    ("Read", "file_read"),
];
pub const OUTCOMES: [&str; 3] = ["ok", "error", "unknown"];
/// Message costs and query thresholds, in tenths of a dollar.
pub const COSTS: [i64; 3] = [2, 7, 13];
pub const TENTH_DOLLAR: i64 = 100_000_000;
/// 2026-10-01T00:00Z; generated times fall in the three days after it.
pub const FIRST_DAY: i64 = 1_790_812_800_000;
pub const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;

#[derive(Debug, Clone)]
pub struct Rows {
    pub sessions: Vec<SessionRow>,
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub origin: &'static str,
    pub subagent: bool,
    pub repo: Option<&'static str>,
    pub messages: Vec<MessageRow>,
}

#[derive(Debug, Clone)]
pub struct MessageRow {
    pub speaker: (&'static str, &'static str),
    pub model: Option<&'static str>,
    pub cost: Option<i64>,
    pub at: Option<i64>,
    pub text: Option<String>,
    /// On the active path: `Some(false)` is an abandoned branch.
    pub path: Option<bool>,
    pub calls: Vec<CallRow>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallRow {
    pub tool: (&'static str, &'static str),
    pub command: Option<&'static str>,
    pub outcome: &'static str,
    pub exit_code: Option<i64>,
    pub at: Option<i64>,
}

pub fn session_id(rows: &Rows, i: usize) -> String {
    format!("{}:g{i:02}", rows.sessions[i].origin)
}

/// A message ID in its session's origin, as every stored message has.
pub fn message_id(rows: &Rows, i: usize, j: usize) -> String {
    format!("{}:g{i:02}m{j:02}", rows.sessions[i].origin)
}

/// A tool call as its result row shows it: its message, tool, command,
/// outcome, exit code and time. Calls alike in all of these are alike to every
/// condition the generator writes.
pub fn call_key(
    message: &str,
    tool: &str,
    command: Option<&str>,
    outcome: &str,
    exit_code: Option<i64>,
    at: Option<i64>,
) -> String {
    format!("{message} {tool} {command:?} {outcome} {exit_code:?} {at:?}")
}

impl SessionRow {
    pub fn started(&self) -> Option<i64> {
        self.messages.iter().filter_map(|m| m.at).min()
    }

    pub fn last_active(&self) -> Option<i64> {
        self.messages.iter().filter_map(|m| m.at).max()
    }

    /// Messages not on an abandoned branch: the session's own.
    fn own(&self) -> impl Iterator<Item = &MessageRow> {
        self.messages.iter().filter(|m| m.path != Some(false))
    }

    fn own_calls(&self) -> impl Iterator<Item = &CallRow> {
        self.own().flat_map(|m| m.calls.iter())
    }

    /// The sum of the known costs of the session's responses, on and off the
    /// active path (docs/measures.md, populations); unknown when none is known.
    pub fn cost(&self) -> Option<i64> {
        let known: Vec<i64> = self.messages.iter().filter_map(|m| m.cost).collect();
        (!known.is_empty()).then(|| known.iter().sum())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriState {
    Yes,
    No,
    Unknown,
}

impl TriState {
    fn of(b: bool) -> Self {
        if b { TriState::Yes } else { TriState::No }
    }

    fn known(value: Option<bool>) -> Self {
        value.map_or(TriState::Unknown, TriState::of)
    }

    fn not(self) -> Self {
        match self {
            TriState::Yes => TriState::No,
            TriState::No => TriState::Yes,
            TriState::Unknown => TriState::Unknown,
        }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (TriState::No, _) | (_, TriState::No) => TriState::No,
            (TriState::Yes, TriState::Yes) => TriState::Yes,
            _ => TriState::Unknown,
        }
    }

    fn or(self, other: Self) -> Self {
        self.not().and(other.not()).not()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Sessions,
    Messages,
    ToolCalls,
}

impl Unit {
    pub const ALL: [Unit; 3] = [Unit::Sessions, Unit::Messages, Unit::ToolCalls];

    pub fn name(self) -> &'static str {
        match self {
            Unit::Sessions => "sessions",
            Unit::Messages => "messages",
            Unit::ToolCalls => "tool_calls",
        }
    }

    /// A top-level condition that names every default field of the unit,
    /// so conditions combined after it are compared over one source.
    pub fn every_row(self) -> &'static str {
        match self {
            Unit::Sessions => "kind:*",
            Unit::Messages => "active:*",
            Unit::ToolCalls => "action:*",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Cond {
    Leaf(Leaf),
    And(Box<Cond>, Box<Cond>),
    Or(Box<Cond>, Box<Cond>),
    Not(Box<Cond>),
}

/// One field condition. Session conditions first, then message
/// conditions, then tool call conditions.
#[derive(Debug, Clone)]
pub enum Leaf {
    Origin(&'static str),
    EitherOrigin(&'static str, &'static str),
    Subagent(bool),
    Repo(&'static str),
    RepoUnknown,
    Model(&'static str),
    ModelUnknown,
    CostAbove(i64),
    CostBelow(i64),
    CostUnknown,
    MessagesAtLeast(usize),
    ToolCallsAbove(usize),
    ErrorsAtLeast(usize),
    Has(&'static str),
    StartedBefore(i64),
    StartedFrom(i64),
    StartedUnknown,
    ExistsCall(Box<Cond>),

    Role(&'static str),
    WrittenBy(&'static str),
    MessageModel(&'static str),
    MessageModelUnknown,
    MessageCostAbove(i64),
    MessageCostUnknown,
    AtBefore(i64),
    Since(i64),
    Until(i64),
    AtUnknown,
    WordsAtLeast(usize),
    Word(&'static str),
    Abandoned,
    PathUnknown,
    SessionOrigin(&'static str),

    Tool(&'static str),
    Action(&'static str),
    Outcome(&'static str),
    ExitZero,
    ExitNonzero,
    ExitUnknown,
    Command(&'static str),
    CommandUnknown,
    CallAtBefore(i64),
    CallAtUnknown,
    CallSessionOrigin(&'static str),
}

fn dollars(tenths: i64) -> String {
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// Day `d` of October 2026, as the query writes it.
fn day(d: i64) -> String {
    format!("2026-10-{d:02}")
}

pub fn day_start(d: i64) -> i64 {
    FIRST_DAY + (d - 1) * DAY
}

/// Search terms over the generator's alphabet. Phrases have adjacent
/// words in order, and a trailing star on a bare word matches a prefix.
fn matches_term(text: &str, term: &str) -> bool {
    fn words(text: &str) -> Vec<String> {
        let folded: String = text
            .nfd()
            .filter(|c| !is_combining_mark(*c))
            .flat_map(char::to_lowercase)
            .map(|c| match c {
                'ł' => 'l',
                _ => c,
            })
            .collect();
        folded
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .map(str::to_owned)
            .collect()
    }

    let text = words(text);
    let term_words = words(term);
    if term.ends_with('*') {
        text.iter().any(|word| word.starts_with(&term_words[0]))
    } else {
        text.windows(term_words.len())
            .any(|window| window == term_words)
    }
}

impl Leaf {
    pub fn text(&self) -> String {
        match self {
            Leaf::Origin(o) => format!("origin:{o}"),
            Leaf::SessionOrigin(o) | Leaf::CallSessionOrigin(o) => format!("session.origin:{o}"),
            Leaf::EitherOrigin(a, b) => format!("origin:({a}|{b})"),
            Leaf::Subagent(true) => "kind:subagent".into(),
            Leaf::Subagent(false) => "kind:main".into(),
            Leaf::Repo(r) => format!("repo:{r}"),
            Leaf::RepoUnknown => "repo:unknown".into(),
            Leaf::Model(m) | Leaf::MessageModel(m) => format!("model:{m}"),
            Leaf::ModelUnknown | Leaf::MessageModelUnknown => "model:unknown".into(),
            Leaf::CostAbove(t) | Leaf::MessageCostAbove(t) => format!("cost > {}", dollars(*t)),
            Leaf::CostBelow(t) => format!("cost < {}", dollars(*t)),
            Leaf::CostUnknown | Leaf::MessageCostUnknown => "cost:unknown".into(),
            Leaf::MessagesAtLeast(n) => format!("messages >= {n}"),
            Leaf::ToolCallsAbove(n) => format!("tool_calls > {n}"),
            Leaf::ErrorsAtLeast(n) => format!("errors >= {n}"),
            Leaf::Has(h) => format!("has:{h}"),
            Leaf::StartedBefore(d) => format!("started < {}", day(*d)),
            Leaf::StartedFrom(d) => format!("started >= {}", day(*d)),
            Leaf::StartedUnknown => "started:unknown".into(),
            Leaf::ExistsCall(c) => format!("exists tool_calls({})", c.text()),
            Leaf::Role(r) => format!("role:{r}"),
            Leaf::WrittenBy(w) => format!("written_by:{w}"),
            Leaf::AtBefore(d) | Leaf::CallAtBefore(d) => format!("at < {}", day(*d)),
            Leaf::Since(d) => format!("since:{}T00:00:00.000Z", day(*d)),
            Leaf::Until(d) => format!("until:{}T00:00:00.000Z", day(*d)),
            Leaf::AtUnknown | Leaf::CallAtUnknown => "at:unknown".into(),
            Leaf::WordsAtLeast(n) => format!("words >= {n}"),
            Leaf::Word(w) => (*w).to_owned(),
            Leaf::Abandoned => "active:false".into(),
            Leaf::PathUnknown => "active:unknown".into(),
            Leaf::Tool(t) => format!("tool:{t}"),
            Leaf::Action(a) => format!("action:{a}"),
            Leaf::Outcome(o) => format!("outcome:{o}"),
            Leaf::ExitZero => "exit_code = 0".into(),
            Leaf::ExitNonzero => "exit_code != 0".into(),
            Leaf::ExitUnknown => "exit_code:unknown".into(),
            Leaf::Command(c) => format!("command:\"{c}\""),
            Leaf::CommandUnknown => "command:unknown".into(),
        }
    }

    /// The condition selecting the rows this one is unknown for, when the
    /// field has one.
    pub fn unknown_form(&self) -> Option<Leaf> {
        Some(match self {
            Leaf::Repo(_) => Leaf::RepoUnknown,
            Leaf::Model(_) => Leaf::ModelUnknown,
            Leaf::CostAbove(_) | Leaf::CostBelow(_) => Leaf::CostUnknown,
            Leaf::StartedBefore(_) | Leaf::StartedFrom(_) => Leaf::StartedUnknown,
            Leaf::WrittenBy(w) if *w != "unknown" => Leaf::WrittenBy("unknown"),
            Leaf::MessageModel(_) => Leaf::MessageModelUnknown,
            Leaf::MessageCostAbove(_) => Leaf::MessageCostUnknown,
            Leaf::AtBefore(_) | Leaf::Since(_) | Leaf::Until(_) => Leaf::AtUnknown,
            Leaf::Outcome(o) if *o != "unknown" => Leaf::Outcome("unknown"),
            Leaf::ExitZero | Leaf::ExitNonzero => Leaf::ExitUnknown,
            Leaf::Command(_) => Leaf::CommandUnknown,
            Leaf::CallAtBefore(_) => Leaf::CallAtUnknown,
            Leaf::Abandoned => Leaf::PathUnknown,
            _ => return None,
        })
    }
}

impl Cond {
    pub fn text(&self) -> String {
        match self {
            Cond::Leaf(l) => l.text(),
            Cond::And(a, b) => format!("({} AND {})", a.text(), b.text()),
            Cond::Or(a, b) => format!("({} OR {})", a.text(), b.text()),
            Cond::Not(a) => format!("NOT ({})", a.text()),
        }
    }

    /// The conditions joined to the rest by AND, parentheses flattened.
    fn top_level(&self) -> Vec<&Leaf> {
        match self {
            Cond::Leaf(l) => vec![l],
            Cond::And(a, b) => [a.top_level(), b.top_level()].concat(),
            _ => vec![],
        }
    }

    /// A search word among the top-level conditions: the rows are then
    /// ranked by relevance.
    pub fn ranks(&self) -> bool {
        self.top_level().iter().any(|l| matches!(l, Leaf::Word(_)))
    }

    fn eval(&self, rows: &Rows, row: Row) -> TriState {
        match self {
            Cond::Leaf(l) => l.eval(rows, row),
            Cond::And(a, b) => a.eval(rows, row).and(b.eval(rows, row)),
            Cond::Or(a, b) => a.eval(rows, row).or(b.eval(rows, row)),
            Cond::Not(a) => a.eval(rows, row).not(),
        }
    }
}

/// A row of one unit, by its place in the generated rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Row {
    Session(usize),
    Message(usize, usize),
    Call(usize, usize, usize),
}

impl Leaf {
    fn eval(&self, rows: &Rows, row: Row) -> TriState {
        let session = match row {
            Row::Session(i) | Row::Message(i, _) | Row::Call(i, _, _) => &rows.sessions[i],
        };
        let message = match row {
            Row::Message(i, j) | Row::Call(i, j, _) => Some(&rows.sessions[i].messages[j]),
            Row::Session(_) => None,
        };
        let call = match row {
            Row::Call(i, j, k) => Some(&rows.sessions[i].messages[j].calls[k]),
            _ => None,
        };
        let m = || message.expect("a message condition on a message row");
        let c = || call.expect("a tool call condition on a tool call row");
        let any_model = session.messages.iter().any(|m| m.model.is_some());
        match self {
            Leaf::Origin(o) | Leaf::SessionOrigin(o) | Leaf::CallSessionOrigin(o) => {
                TriState::of(session.origin == *o)
            }
            Leaf::EitherOrigin(a, b) => TriState::of(session.origin == *a || session.origin == *b),
            Leaf::Subagent(s) => TriState::of(session.subagent == *s),
            Leaf::Repo(name) => TriState::known(session.repo.map(|r| {
                let r = r.trim_end_matches('/').to_lowercase();
                r == *name
                    || r.ends_with(&format!("/{name}"))
                    || r.ends_with(&format!("/{name}.git"))
            })),
            Leaf::RepoUnknown => TriState::of(session.repo.is_none()),
            Leaf::Model(name) => TriState::known(
                any_model.then(|| session.messages.iter().any(|m| m.model == Some(*name))),
            ),
            Leaf::ModelUnknown => TriState::of(!any_model),
            Leaf::CostAbove(t) => TriState::known(session.cost().map(|c| c > t * TENTH_DOLLAR)),
            Leaf::CostBelow(t) => TriState::known(session.cost().map(|c| c < t * TENTH_DOLLAR)),
            Leaf::CostUnknown => TriState::of(session.cost().is_none()),
            Leaf::MessagesAtLeast(n) => TriState::of(session.own().count() >= *n),
            Leaf::ToolCallsAbove(n) => TriState::of(session.own_calls().count() > *n),
            Leaf::ErrorsAtLeast(n) => {
                TriState::of(session.own_calls().filter(|c| c.outcome == "error").count() >= *n)
            }
            Leaf::Has(what) => {
                let mut calls = session.own().flat_map(|m| m.calls.iter());
                TriState::of(match *what {
                    "errors" => calls.any(|c| c.outcome == "error"),
                    "tool_calls" => calls.next().is_some(),
                    "branches" => session.messages.iter().any(|m| m.path == Some(false)),
                    other => unreachable!("has:{other} is not generated"),
                })
            }
            Leaf::StartedBefore(d) => TriState::known(session.started().map(|t| t < day_start(*d))),
            Leaf::StartedFrom(d) => TriState::known(session.started().map(|t| t >= day_start(*d))),
            Leaf::StartedUnknown => TriState::of(session.started().is_none()),
            Leaf::ExistsCall(inner) => {
                let Row::Session(i) = row else {
                    unreachable!("exists is generated on sessions")
                };
                let mut found = TriState::No;
                for (j, m) in session.messages.iter().enumerate() {
                    if m.path == Some(false) {
                        continue;
                    }
                    for k in 0..m.calls.len() {
                        found = found.or(inner.eval(rows, Row::Call(i, j, k)));
                    }
                }
                found
            }
            Leaf::Role(r) => TriState::of(m().speaker.0 == *r),
            Leaf::WrittenBy(w) => {
                let stored = m().speaker.1;
                if *w == "unknown" {
                    TriState::of(stored == "unknown")
                } else if stored == "unknown" {
                    TriState::Unknown
                } else {
                    TriState::of(stored == *w)
                }
            }
            Leaf::MessageModel(name) => TriState::known(m().model.map(|x| x == *name)),
            Leaf::MessageModelUnknown => TriState::of(m().model.is_none()),
            Leaf::MessageCostAbove(t) => TriState::known(m().cost.map(|c| c > t * TENTH_DOLLAR)),
            Leaf::MessageCostUnknown => TriState::of(m().cost.is_none()),
            Leaf::AtBefore(d) => TriState::known(m().at.map(|t| t < day_start(*d))),
            // The shared time rules include the start and exclude the ending instant.
            Leaf::Since(d) => TriState::known(m().at.map(|t| t >= day_start(*d))),
            Leaf::Until(d) => TriState::known(m().at.map(|t| t < day_start(*d))),
            Leaf::AtUnknown => TriState::of(m().at.is_none()),
            Leaf::WordsAtLeast(n) => TriState::of(
                m().text
                    .as_deref()
                    .map_or(0, |t| t.split_whitespace().count())
                    >= *n,
            ),
            // Unknown authorship remains searchable alongside human/model prose.
            Leaf::Word(w) => TriState::of(
                matches!(m().speaker.1, "human" | "model" | "unknown")
                    && m().text.as_deref().is_some_and(|t| matches_term(t, w)),
            ),
            // An unknown path is neither on nor off the path.
            Leaf::Abandoned => m().path.map_or(TriState::Unknown, |on| TriState::of(!on)),
            Leaf::PathUnknown => TriState::of(m().path.is_none()),
            Leaf::Tool(t) => TriState::of(c().tool.0 == *t),
            Leaf::Action(a) => TriState::of(c().tool.1 == *a),
            Leaf::Outcome(o) => {
                let stored = c().outcome;
                if *o == "unknown" {
                    TriState::of(stored == "unknown")
                } else if stored == "unknown" {
                    TriState::Unknown
                } else {
                    TriState::of(stored == *o)
                }
            }
            Leaf::ExitZero => TriState::known(c().exit_code.map(|e| e == 0)),
            Leaf::ExitNonzero => TriState::known(c().exit_code.map(|e| e != 0)),
            Leaf::ExitUnknown => TriState::of(c().exit_code.is_none()),
            Leaf::Command(part) => TriState::known(c().command.map(|x| x.contains(part))),
            Leaf::CommandUnknown => TriState::of(c().command.is_none()),
            // The query descriptor reads the parent message's own time. The
            // separately cached call clock is kept only in displayed row keys.
            Leaf::CallAtBefore(d) => TriState::known(m().at.map(|t| t < day_start(*d))),
            Leaf::CallAtUnknown => TriState::of(m().at.is_none()),
        }
    }
}

/// Every row of the unit the unit's defaults keep, given the top-level
/// conditions, in the unit's default order.
fn source(rows: &Rows, unit: Unit, cond: Option<&Cond>) -> Vec<Row> {
    let top = cond.map(Cond::top_level).unwrap_or_default();
    let names_active = top
        .iter()
        .any(|l| matches!(l, Leaf::Abandoned | Leaf::PathUnknown));
    let sessions = rows.sessions.iter().enumerate();
    match unit {
        Unit::Sessions => {
            // These generated sessions have no relationship evidence. Each
            // is its own logical root, including an unlinked subagent.
            let mut out: Vec<(usize, &SessionRow)> = sessions.collect();
            // Newest activity first, unknown last, then the ID, highest first.
            out.sort_by_key(|(i, s)| {
                (
                    s.last_active().is_none(),
                    Reverse(s.last_active()),
                    Reverse(session_id(rows, *i)),
                )
            });
            out.into_iter().map(|(i, _)| Row::Session(i)).collect()
        }
        Unit::Messages => {
            let mut out = vec![];
            // The fixture writes one input per session. Equal message times
            // use transcript order: the latest time seen through this row,
            // then the input digest and the position within that input.
            for (i, s) in sessions {
                let input = blake3::hash(format!("input-g{i:02}").as_bytes());
                let digest: [u8; 16] = input.as_bytes()[..16].try_into().unwrap();
                let mut latest = None;
                for (j, m) in s.messages.iter().enumerate() {
                    latest = latest.max(m.at);
                    if names_active || m.path != Some(false) {
                        let key = (
                            m.at.is_none(),
                            m.at,
                            latest,
                            digest,
                            j,
                            message_id(rows, i, j),
                        );
                        out.push((key, Row::Message(i, j)));
                    }
                }
            }
            out.sort_by(|(a, _), (b, _)| a.cmp(b));
            out.into_iter().map(|(_, row)| row).collect()
        }
        Unit::ToolCalls => {
            let mut out = vec![];
            for (i, s) in sessions {
                for (j, m) in s.messages.iter().enumerate() {
                    if m.path == Some(false) {
                        continue;
                    }
                    for (k, c) in m.calls.iter().enumerate() {
                        out.push((c.at, Row::Call(i, j, k)));
                    }
                }
            }
            // Oldest first, unknown last, then the message ID and the
            // call's place in it.
            out.sort_by_key(|(at, row)| {
                let Row::Call(i, j, k) = row else {
                    unreachable!()
                };
                (at.is_none(), *at, message_id(rows, *i, *j), *k)
            });
            out.into_iter().map(|(_, row)| row).collect()
        }
    }
}

/// The rows `unit where cond` returns, in order.
pub fn answer(rows: &Rows, unit: Unit, cond: &Cond) -> Vec<Row> {
    source(rows, unit, Some(cond))
        .into_iter()
        .filter(|row| cond.eval(rows, *row) == TriState::Yes)
        .collect()
}

/// Whether `cond` holds for one row.
pub fn evaluate(rows: &Rows, cond: &Cond, row: Row) -> TriState {
    cond.eval(rows, row)
}

/// A row as the result rows name it: a session or message ID, or a
/// tool call's [`call_key`].
pub fn key(rows: &Rows, row: Row) -> String {
    match row {
        Row::Session(i) => session_id(rows, i),
        Row::Message(i, j) => message_id(rows, i, j),
        Row::Call(i, j, k) => {
            let c = &rows.sessions[i].messages[j].calls[k];
            call_key(
                &message_id(rows, i, j),
                c.tool.0,
                c.command,
                c.outcome,
                c.exit_code,
                c.at,
            )
        }
    }
}
