//! Properties of the query language over generated archives. Each archive
//! is written row by row from generated rows, with unknown values in every
//! field that can lack one; generated conditions run through the real
//! compiler and reader, and [`reference`] says what each one means.

use super::*;
use proptest::prelude::*;
use proptest::strategy::{Union, ValueTree};
use proptest::test_runner::{FileFailurePersistence, RngSeed, TestRunner};
use reference::{
    COMMANDS, COSTS, CallRow, Cond, FIRST_DAY, HOUR, Leaf, MODELS, MessageRow, ORIGINS, OUTCOMES,
    REPO_NAMES, REPOS, Row, Rows, SPEAKERS, SessionRow, TENTH_DOLLAR, TOOLS, TriState, Unit, WORDS,
};
use std::cell::RefCell;
use std::collections::BTreeSet;

mod reference;

fn config(cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases,
        // Seeds of past failures are kept beside this file; cargo runs
        // unit tests from the package directory.
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(
            "src/daemon/query/tests/generated/regressions.txt",
        ))),
        ..ProptestConfig::default()
    }
}

fn query_config() -> ProptestConfig {
    ProptestConfig {
        rng_seed: RngSeed::Fixed(42),
        ..config(48)
    }
}

/// A time on one of the three generated days, six hours apart, so equal
/// times are common; sometimes unknown.
fn time() -> impl Strategy<Value = Option<i64>> {
    prop::option::weighted(0.85, (0i64..12).prop_map(|n| FIRST_DAY + n * 6 * HOUR))
}

fn call_row() -> impl Strategy<Value = CallRow> {
    (
        0..TOOLS.len(),
        0..COMMANDS.len(),
        0..OUTCOMES.len(),
        prop::option::of(prop::sample::select(vec![0i64, 1, 101])),
        time(),
    )
        .prop_map(|(tool, command, outcome, exit_code, at)| CallRow {
            tool: TOOLS[tool],
            command: (TOOLS[tool].1 == "shell").then_some(COMMANDS[command]),
            outcome: OUTCOMES[outcome],
            exit_code,
            at,
        })
}

fn message_row() -> impl Strategy<Value = MessageRow> {
    (
        0..SPEAKERS.len(),
        prop::option::of(0..MODELS.len()),
        prop::option::of(0..COSTS.len()),
        time(),
        prop::option::of(prop::collection::vec(0..WORDS.len(), 1..4)),
        prop_oneof![6 => Just(None), 1 => Just(Some(false)), 1 => Just(Some(true))],
        prop_oneof![
            3 => prop::collection::vec(call_row(), 0..3),
            1 => call_row().prop_map(|call| vec![call.clone(), call]),
        ],
    )
        .prop_map(|(speaker, model, cost, at, words, path, calls)| {
            let model_wrote = SPEAKERS[speaker].1 == "model";
            MessageRow {
                speaker: SPEAKERS[speaker],
                model: model.filter(|_| model_wrote).map(|m| MODELS[m]),
                cost: cost
                    .filter(|_| model_wrote)
                    .map(|c| COSTS[c] * TENTH_DOLLAR),
                at,
                text: words.map(|w| w.iter().map(|i| WORDS[*i]).collect::<Vec<_>>().join(" ")),
                path,
                calls: if model_wrote { calls } else { vec![] },
            }
        })
}

fn session_row() -> impl Strategy<Value = SessionRow> {
    (
        0..ORIGINS.len(),
        prop::bool::weighted(0.2),
        prop::option::of(0..REPOS.len()),
        prop::collection::vec(message_row(), 1..5),
    )
        .prop_map(|(origin, subagent, repo, messages)| SessionRow {
            origin: ORIGINS[origin],
            subagent,
            repo: repo.map(|r| REPOS[r]),
            messages,
        })
}

fn rows() -> impl Strategy<Value = Rows> {
    prop::collection::vec(session_row(), 1..7).prop_map(|sessions| writer_shaped(Rows { sessions }))
}

/// `rows` as the writer can record them. A cost is stated only for a
/// response naming a priced model (it comes from the response's usage); a
/// call's time is its message's; a call that succeeded has no exit code and
/// one that failed a nonzero one, or none; and a session's path is either
/// unknown for every message, empty, or a prefix of its messages ending at
/// the active leaf, with every later message on an abandoned branch.
fn writer_shaped(mut rows: Rows) -> Rows {
    for session in &mut rows.sessions {
        for m in &mut session.messages {
            if m.model.is_none() {
                m.cost = None;
            }
            for c in &mut m.calls {
                c.at = m.at;
                c.exit_code = match (c.outcome, c.exit_code) {
                    ("error", Some(0)) => Some(1),
                    ("error", code) => code,
                    _ => None,
                };
            }
        }
        if session.messages.iter().any(|m| m.path.is_some()) {
            let leaf = session.messages.iter().rposition(|m| m.path == Some(true));
            for (j, m) in session.messages.iter_mut().enumerate() {
                m.path = Some(leaf.is_some_and(|leaf| j <= leaf));
            }
        }
    }
    rows
}

fn unit() -> impl Strategy<Value = Unit> {
    prop::sample::select(Unit::ALL.to_vec())
}

fn leaf(unit: Unit) -> BoxedStrategy<Leaf> {
    let origin = || prop::sample::select(ORIGINS.to_vec());
    let threshold = || prop::sample::select(COSTS.to_vec());
    let day = || 1i64..5;
    let choices: Vec<BoxedStrategy<Leaf>> = match unit {
        Unit::Sessions => vec![
            origin().prop_map(Leaf::Origin).boxed(),
            (origin(), origin())
                .prop_map(|(a, b)| Leaf::EitherOrigin(a, b))
                .boxed(),
            any::<bool>().prop_map(Leaf::Subagent).boxed(),
            prop::sample::select(REPO_NAMES.to_vec())
                .prop_map(Leaf::Repo)
                .boxed(),
            Just(Leaf::RepoUnknown).boxed(),
            prop::sample::select(MODELS.to_vec())
                .prop_map(Leaf::Model)
                .boxed(),
            Just(Leaf::ModelUnknown).boxed(),
            threshold().prop_map(Leaf::CostAbove).boxed(),
            threshold().prop_map(Leaf::CostBelow).boxed(),
            Just(Leaf::CostUnknown).boxed(),
            (0usize..5).prop_map(Leaf::MessagesAtLeast).boxed(),
            (0usize..3).prop_map(Leaf::ToolCallsAbove).boxed(),
            (1usize..3).prop_map(Leaf::ErrorsAtLeast).boxed(),
            prop::sample::select(vec!["errors", "tool_calls", "branches"])
                .prop_map(Leaf::Has)
                .boxed(),
            day().prop_map(Leaf::StartedBefore).boxed(),
            day().prop_map(Leaf::StartedFrom).boxed(),
            Just(Leaf::StartedUnknown).boxed(),
            cond(Unit::ToolCalls)
                .prop_map(|c| Leaf::ExistsCall(Box::new(c)))
                .boxed(),
        ],
        Unit::Messages => vec![
            prop::sample::select(vec!["user", "assistant"])
                .prop_map(Leaf::Role)
                .boxed(),
            prop::sample::select(vec!["human", "model", "harness", "unknown"])
                .prop_map(Leaf::WrittenBy)
                .boxed(),
            prop::sample::select(MODELS.to_vec())
                .prop_map(Leaf::MessageModel)
                .boxed(),
            Just(Leaf::MessageModelUnknown).boxed(),
            threshold().prop_map(Leaf::MessageCostAbove).boxed(),
            Just(Leaf::MessageCostUnknown).boxed(),
            day().prop_map(Leaf::AtBefore).boxed(),
            day().prop_map(Leaf::Since).boxed(),
            day().prop_map(Leaf::Until).boxed(),
            Just(Leaf::AtUnknown).boxed(),
            (0usize..4).prop_map(Leaf::WordsAtLeast).boxed(),
            prop::sample::select(vec![
                "parser",
                "parse",
                "chrono",
                "walrus",
                "date",
                "fix",
                "żółw",
                "zolw",
                "naive",
                "你好",
                "par*",
                "\"naive zolw\"",
            ])
            .prop_map(Leaf::Word)
            .boxed(),
            Just(Leaf::Abandoned).boxed(),
            origin().prop_map(Leaf::SessionOrigin).boxed(),
        ],
        Unit::ToolCalls => vec![
            prop::sample::select(TOOLS.iter().map(|t| t.0).collect::<Vec<_>>())
                .prop_map(Leaf::Tool)
                .boxed(),
            prop::sample::select(TOOLS.iter().map(|t| t.1).collect::<Vec<_>>())
                .prop_map(Leaf::Action)
                .boxed(),
            prop::sample::select(OUTCOMES.to_vec())
                .prop_map(Leaf::Outcome)
                .boxed(),
            Just(Leaf::ExitZero).boxed(),
            Just(Leaf::ExitNonzero).boxed(),
            Just(Leaf::ExitUnknown).boxed(),
            // Three characters or more search the trigram index; fewer
            // compare the text.
            prop::sample::select(vec!["cargo te", "git", "go"])
                .prop_map(Leaf::Command)
                .boxed(),
            Just(Leaf::CommandUnknown).boxed(),
            day().prop_map(Leaf::CallAtBefore).boxed(),
            Just(Leaf::CallAtUnknown).boxed(),
            origin().prop_map(Leaf::CallSessionOrigin).boxed(),
        ],
    };
    Union::new(choices).boxed()
}

/// A condition over `unit`: fields joined by AND, OR and NOT, three deep.
fn cond(unit: Unit) -> BoxedStrategy<Cond> {
    leaf(unit)
        .prop_map(Cond::Leaf)
        .prop_recursive(3, 12, 2, |inner| {
            prop_oneof![
                (inner.clone(), inner.clone())
                    .prop_map(|(a, b)| Cond::And(Box::new(a), Box::new(b))),
                (inner.clone(), inner.clone())
                    .prop_map(|(a, b)| Cond::Or(Box::new(a), Box::new(b))),
                inner.prop_map(|a| Cond::Not(Box::new(a))),
            ]
        })
        .boxed()
}

fn unit_and_cond() -> impl Strategy<Value = (Unit, Cond)> {
    unit().prop_flat_map(|u| (Just(u), cond(u)))
}

fn unit_and_conds() -> impl Strategy<Value = (Unit, Cond, Cond)> {
    unit().prop_flat_map(|u| (Just(u), cond(u), cond(u)))
}

#[derive(Debug, Clone, Copy)]
enum Order {
    Default,
    Id,
    Relevance,
}

#[derive(Debug)]
struct QueryCase {
    rows: Rows,
    unit: Unit,
    condition: Cond,
    order: Order,
}

fn query_cases() -> impl Strategy<Value = QueryCase> {
    let general = (rows(), unit_and_cond()).prop_map(|(rows, (unit, condition))| QueryCase {
        order: if condition.ranks() {
            Order::Id
        } else {
            Order::Default
        },
        rows,
        unit,
        condition,
    });
    let bounds = (
        prop::sample::select(COSTS.to_vec()),
        1usize..5,
        1i64..4,
        0..4,
    )
        .prop_map(|(cost, count, day, field)| {
            let (unit, leaf) = match field {
                0 => (Unit::Messages, Leaf::MessageCostAbove(cost)),
                1 => (Unit::Sessions, Leaf::MessagesAtLeast(count)),
                2 => (Unit::Messages, Leaf::Since(day)),
                _ => (Unit::Messages, Leaf::Until(day)),
            };
            let count = if field >= 2 { count.max(2) } else { count };
            let messages = (0..count)
                .map(|i| MessageRow {
                    speaker: ("assistant", "model"),
                    model: Some(MODELS[0]),
                    cost: Some(cost * TENTH_DOLLAR),
                    at: Some(reference::day_start(day) + i as i64 - 1),
                    text: None,
                    path: None,
                    calls: vec![],
                })
                .collect();
            QueryCase {
                rows: Rows {
                    sessions: vec![generated_session(messages)],
                },
                unit,
                condition: Cond::Leaf(leaf),
                order: Order::Default,
            }
        });
    let text = (
        prop::sample::select(vec![
            ("parser", "ParSER", "parse"),
            ("żółw", "Żółw", "walrus"),
            ("naive", "Naïve", "walrus"),
            ("你好", "你好", "walrus"),
            ("pars*", "ParSER", "sparse"),
            ("\"naive zolw\"", "Naïve Żółw", "Żółw Naïve"),
        ]),
        1usize..4,
        any::<bool>(),
    )
        .prop_map(|((term, matching, other), extra_words, short_first)| {
            let start = FIRST_DAY;
            let mut bodies = [
                (
                    format!("{matching}{}", " date".repeat(extra_words)),
                    start + 1,
                ),
                (matching.to_owned(), start),
                (other.to_owned(), start + 2),
            ];
            if short_first {
                bodies.swap(0, 1);
            }
            let messages = bodies
                .into_iter()
                .map(|(text, at)| MessageRow {
                    speaker: ("user", "human"),
                    model: None,
                    cost: None,
                    at: Some(at),
                    text: Some(text),
                    path: None,
                    calls: vec![],
                })
                .collect();
            QueryCase {
                rows: Rows {
                    sessions: vec![generated_session(messages)],
                },
                unit: Unit::Messages,
                condition: Cond::Leaf(Leaf::Word(term)),
                order: Order::Relevance,
            }
        });
    let repeated = call_row().prop_map(|call| {
        let tool = call.tool.0;
        let session = |calls| {
            generated_session(vec![MessageRow {
                speaker: ("assistant", "model"),
                model: None,
                cost: None,
                at: None,
                text: None,
                path: None,
                calls,
            }])
        };
        QueryCase {
            rows: Rows {
                sessions: vec![
                    session(vec![call.clone(), call.clone()]),
                    session(vec![call]),
                ],
            },
            unit: Unit::ToolCalls,
            condition: Cond::Leaf(Leaf::Tool(tool)),
            order: Order::Default,
        }
    });
    prop_oneof![8 => general, 4 => bounds, 6 => text, 2 => repeated].prop_map(|mut case| {
        case.rows = writer_shaped(case.rows);
        case
    })
}

fn generated_session(messages: Vec<MessageRow>) -> SessionRow {
    SessionRow {
        origin: "claude-code",
        subagent: false,
        repo: None,
        messages,
    }
}

impl QueryCase {
    fn query(&self) -> String {
        let sort = if matches!(self.order, Order::Id) {
            " | sort by id"
        } else {
            ""
        };
        format!("{} where {}{sort}", self.unit.name(), self.condition.text())
    }

    fn expected(&self) -> Vec<String> {
        let mut found = reference::answer(&self.rows, self.unit, &self.condition);
        if matches!(self.order, Order::Relevance) {
            // Each matching message contains the term exactly once. BM25
            // then ranks the shorter message first, regardless of corpus size.
            found.sort_by_key(|row| {
                let Row::Message(i, j) = *row else {
                    unreachable!()
                };
                self.rows.sessions[i].messages[j]
                    .text
                    .as_deref()
                    .unwrap()
                    .split_whitespace()
                    .count()
            });
        }
        let keys = reference_keys(&self.rows, &found);
        if matches!(self.order, Order::Id) {
            sorted(keys)
        } else {
            keys
        }
    }
}

#[test]
fn generated_cases_include_query_boundaries() {
    let mut runner = TestRunner::new(ProptestConfig {
        failure_persistence: None,
        ..query_config()
    });
    let seen = RefCell::new(BTreeSet::new());
    runner
        .run(&query_cases(), |case| {
            let Cond::Leaf(leaf) = &case.condition else {
                return Ok(());
            };
            let mut seen = seen.borrow_mut();
            let messages = &case.rows.sessions[0].messages;
            match leaf {
                Leaf::MessageCostAbove(cost)
                    if messages.iter().any(|m| m.cost == Some(cost * TENTH_DOLLAR)) =>
                {
                    seen.insert("cost equal to threshold");
                }
                Leaf::MessagesAtLeast(count)
                    if messages.iter().filter(|m| m.path != Some(false)).count() == *count =>
                {
                    seen.insert("message count equal to threshold");
                }
                Leaf::Since(day) | Leaf::Until(day)
                    if messages
                        .iter()
                        .any(|m| m.at == Some(reference::day_start(*day))) =>
                {
                    seen.insert(if matches!(leaf, Leaf::Since(_)) {
                        "since boundary"
                    } else {
                        "until boundary"
                    });
                }
                Leaf::Word(term) if matches!(case.order, Order::Relevance) => {
                    let expected = case.expected();
                    if expected.len() != 2
                        || expected.contains(&reference::message_id(&case.rows, 0, 2))
                    {
                        return Ok(());
                    }
                    let matching_text =
                        || messages.iter().take(2).filter_map(|m| m.text.as_deref());
                    if matching_text().any(|text| !text.is_ascii()) {
                        seen.insert("non-ASCII match");
                    }
                    if !term.chars().any(char::is_uppercase)
                        && matching_text().any(|text| text.chars().any(char::is_uppercase))
                    {
                        seen.insert("mixed-case match");
                    }
                    if term.ends_with('*') {
                        seen.insert("prefix match");
                    }
                    if term.starts_with('"') {
                        seen.insert("phrase match");
                    }
                    if expected != sorted(expected.clone()) {
                        seen.insert("relevance before ID");
                    }
                }
                Leaf::Tool(_) if case.rows.sessions.len() == 2 => {
                    if let Some(first) = messages.first()
                        && let [a, b] = first.calls.as_slice()
                        && a == b
                        && case.rows.sessions[1]
                            .messages
                            .first()
                            .is_some_and(|m| m.calls.as_slice() == std::slice::from_ref(a))
                    {
                        seen.insert("repeated call within and across sessions");
                    }
                }
                _ => {}
            }
            Ok(())
        })
        .unwrap();
    let mut seen = seen.into_inner();
    let offsets = super::composition::offset_cases();
    for _ in 0..32 {
        let (_, _, utc, local, offset) = offsets.new_tree(&mut runner).unwrap().current();
        if utc[..10] != local[..10] {
            seen.insert(offset);
        }
    }
    assert_eq!(
        seen,
        BTreeSet::from([
            "+05:30",
            "+05:45",
            "-03:30",
            "cost equal to threshold",
            "message count equal to threshold",
            "since boundary",
            "until boundary",
            "non-ASCII match",
            "mixed-case match",
            "prefix match",
            "phrase match",
            "relevance before ID",
            "repeated call within and across sessions",
        ])
    );
}

/// The generated rows written into an archive through the writer, sessions
/// and messages in the order `order` gives: each `(i, j)` appends session
/// `i`'s next message to its input, so every message keeps its place in
/// session order while sessions interleave as `order` says.
fn write(rows: &Rows, order: &[(usize, usize)]) -> TestArchive {
    let mut fx = WriterArchive::new();
    let mut next = vec![0usize; rows.sessions.len()];
    for &(i, _) in order {
        let s = &rows.sessions[i];
        let j = next[i];
        if j >= s.messages.len() {
            continue;
        }
        next[i] += 1;
        let id = reference::session_id(rows, i);
        let kind = if s.subagent {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        // A known path is stated by a marker: the active leaf, after which
        // each message's parent is the one before it, or an empty path.
        let paths: Vec<Option<bool>> = s.messages.iter().map(|m| m.path).collect();
        let leaf = paths.iter().rposition(|p| *p == Some(true));
        if j == 0 && paths.iter().all(|p| *p == Some(false)) {
            fx.events
                .push(event(&id, "active_path_empty", FIRST_DAY, None));
        }
        if Some(j) == leaf {
            fx.events.push(event(
                &id,
                "active_leaf",
                FIRST_DAY,
                Some(&reference::message_id(rows, i, j)),
            ));
        }
        let message = generated_message(rows, i, j, leaf.is_some());
        fx.write_session(
            session_with(&id, kind, None, s.repo, s.started()),
            vec![message],
        );
    }
    TestArchive { fx }
}

/// Message `j` of session `i` as a parser states it: its speaker's role and
/// prompt kind, its text, usage that costs its stated cost under its
/// model, and each call followed by its result (none when the outcome is
/// unknown).
fn generated_message(rows: &Rows, i: usize, j: usize, chained: bool) -> Message {
    let m = &rows.sessions[i].messages[j];
    let session = reference::session_id(rows, i);
    let id = reference::message_id(rows, i, j);
    let role = if m.speaker.0 == "assistant" {
        Role::Assistant
    } else {
        Role::User
    };
    let mut message = msg(&session, &id, role, "", m.at);
    message.prompt_kind = match m.speaker.1 {
        "human" => Some(PromptKind::Prose),
        "harness" => Some(PromptKind::Harness),
        _ => None,
    };
    message.blocks = m
        .text
        .iter()
        .map(|text| Block::Text { text: text.clone() })
        .collect();
    if chained && j > 0 {
        message.parent = Some(
            polylogue_model::MessageId::parse(&reference::message_id(rows, i, j - 1)).unwrap(),
        );
    }
    message.model = m.model.map(str::to_owned);
    if let (Some(model), Some(cost)) = (m.model, m.cost) {
        message = priced(message, model, cost);
    }
    for (k, c) in m.calls.iter().enumerate() {
        let call_id = format!("{id}-{k}");
        message.blocks.push(Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some(call_id.clone()),
            tool: Some(c.tool.0.into()),
            action: <ToolAction as polylogue_model::StoredName>::from_name(c.tool.1).unwrap(),
            input: Value::Null,
            command: c.command.map(Into::into),
            path: None,
        });
        let outcome = match c.outcome {
            "ok" => Some(ToolOutcome::Ok),
            "error" => Some(ToolOutcome::Error {
                reason: c.exit_code.map(ErrorReason::ExitCode),
            }),
            _ => None,
        };
        if let Some(outcome) = outcome {
            message.blocks.push(result_block(&call_id, outcome, "done"));
        }
    }
    message
}

/// Every session, then every message of each, in the order generated.
/// A session without messages appears once, as `(i, 0)`.
fn written_order(rows: &Rows) -> Vec<(usize, usize)> {
    rows.sessions
        .iter()
        .enumerate()
        .flat_map(|(i, s)| (0..s.messages.len().max(1)).map(move |j| (i, j)))
        .collect()
}

/// The generated rows written into an archive, each session in one write.
fn build(rows: &Rows) -> TestArchive {
    let mut fx = WriterArchive::new();
    fx.write_sessions_with_events(rows.sessions.iter().enumerate().map(|(i, s)| {
        let id = reference::session_id(rows, i);
        let kind = if s.subagent {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        let leaf = s.messages.iter().rposition(|m| m.path == Some(true));
        let mut events = Vec::new();
        if !s.messages.is_empty() && s.messages.iter().all(|m| m.path == Some(false)) {
            events.push(event(&id, "active_path_empty", FIRST_DAY, None));
        }
        if let Some(leaf) = leaf {
            events.push(event(
                &id,
                "active_leaf",
                FIRST_DAY,
                Some(&reference::message_id(rows, i, leaf)),
            ));
        }
        let messages = (0..s.messages.len())
            .map(|j| generated_message(rows, i, j, leaf.is_some()))
            .collect();
        (
            session_with(&id, kind, None, s.repo, s.started()),
            messages,
            events,
        )
    }));
    TestArchive { fx }
}

/// Runs a query for its whole answer.
fn all(w: &TestArchive, text: &str) -> Value {
    all_through(&w.fx.reads().unwrap().reader().unwrap(), text)
}

/// [`all`] through a reader the caller keeps for several queries.
fn all_through(reader: &Reader<'_>, text: &str) -> Value {
    let mut request = ask(text);
    request.page_size = Some(1 << 40);
    run(reader, request).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

fn result_rows(v: &Value) -> Vec<Value> {
    v["rows"].as_array().cloned().unwrap_or_default()
}

/// Each result row as [`reference::key`] names it.
fn keys(unit: Unit, v: &Value) -> Vec<String> {
    result_rows(v)
        .iter()
        .map(|r| match unit {
            Unit::Sessions | Unit::Messages => r["id"].as_str().unwrap_or_default().to_owned(),
            Unit::ToolCalls => reference::call_key(
                r["message"].as_str().unwrap_or_default(),
                r["tool"].as_str().unwrap_or_default(),
                r["command"].as_str(),
                r["outcome"].as_str().unwrap_or_default(),
                r["exit_code"].as_i64(),
                r["at"]
                    .as_str()
                    .and_then(polylogue_model::Timestamp::parse_rfc3339)
                    .map(polylogue_model::Timestamp::unix_ms),
            ),
        })
        .collect()
}

#[test]
fn generated_call_keys_preserve_distinct_time_conditions() {
    let mut w = morrow();
    let s = "claude-code:call-times";
    // A file read with no result in an untimed response and in one at the
    // first generated day: a call's time is its message's.
    let read = |id: &str, at: Option<i64>| {
        let mut m = msg(s, id, Role::Assistant, "", at);
        m.blocks = vec![Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some(format!("{id}-c")),
            tool: Some("Read".into()),
            action: ToolAction::FileRead,
            input: Value::Null,
            command: None,
            path: None,
        }];
        m
    };
    w.fx.write_session(
        session(s),
        [None, Some(FIRST_DAY)]
            .into_iter()
            .enumerate()
            .map(|(index, at)| read(&format!("claude-code:call-times-{index}"), at))
            .collect(),
    );
    let query = "tool_calls where session:claude-code:call-times";
    assert_eq!(all(&w, query)["count"], 2);
    let unknown = keys(Unit::ToolCalls, &all(&w, &format!("{query} at:unknown")));
    let known = keys(
        Unit::ToolCalls,
        &all(&w, &format!("{query} NOT at:unknown")),
    );
    assert_eq!(unknown.len(), 1);
    assert_eq!(known.len(), 1);
    assert_ne!(unknown, known);
    for condition in ["at < 2026-10-02", "NOT (at >= 2026-10-02)"] {
        assert_eq!(
            keys(Unit::ToolCalls, &all(&w, &format!("{query} {condition}"))),
            known,
            "{condition}: the call's time is its message's"
        );
    }
    // A call whose result arrives two days later is still timed by its
    // own message, for the condition and the displayed time alike.
    let opposing = "claude-code:call-times-opposing";
    let result = results(
        s,
        opposing,
        Some(FIRST_DAY + 2 * DAY),
        vec![(format!("{opposing}-c"), ToolOutcome::Ok, "read")],
    );
    w.fx.write_session(session(s), vec![read(opposing, Some(FIRST_DAY)), result]);
    let matching = all(&w, &format!("{query} at < 2026-10-02"));
    assert_eq!(matching["count"], 2);
    let opposing = matching["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["message"] == opposing)
        .unwrap();
    assert_eq!(
        opposing["at"]
            .as_str()
            .and_then(polylogue_model::Timestamp::parse_rfc3339)
            .map(polylogue_model::Timestamp::unix_ms),
        Some(FIRST_DAY),
        "the result's later time does not move the call"
    );
}

fn reference_keys(rows: &Rows, found: &[Row]) -> Vec<String> {
    found.iter().map(|r| reference::key(rows, *r)).collect()
}

fn sorted(mut keys: Vec<String>) -> Vec<String> {
    keys.sort();
    keys
}

/// `UNIT where <every row> <conditions>`: the unit's rows with no default
/// left, so conditions combined after it are compared over one source.
fn over(unit: Unit, conditions: &str) -> String {
    format!("{} where {} {conditions}", unit.name(), unit.every_row())
}

/// Every row of the unit with no default left, by key.
fn every_row(rows: &Rows, unit: Unit) -> Vec<(String, Row)> {
    let mut out = vec![];
    for (i, s) in rows.sessions.iter().enumerate() {
        match unit {
            Unit::Sessions => out.push(Row::Session(i)),
            Unit::Messages => out.extend((0..s.messages.len()).map(|j| Row::Message(i, j))),
            Unit::ToolCalls => {
                for (j, m) in s.messages.iter().enumerate() {
                    if m.path != Some(false) {
                        out.extend((0..m.calls.len()).map(|k| Row::Call(i, j, k)));
                    }
                }
            }
        }
    }
    out.into_iter()
        .map(|row| (reference::key(rows, row), row))
        .collect()
}

#[test]
fn harness_without_prompt_kind_is_false_for_prose_beside_unknown_fields() {
    let rows = Rows {
        sessions: vec![SessionRow {
            origin: "claude-code",
            subagent: false,
            repo: None,
            messages: vec![MessageRow {
                speaker: ("user", "harness"),
                model: None,
                cost: None,
                at: None,
                text: Some("walrus".into()),
                path: None,
                calls: vec![],
            }],
        }],
    };
    let w = build(&rows);
    for condition in [
        "walrus",
        "(model:claude-3-haiku-20240307 AND walrus) OR parser",
        "model:claude-3-haiku-20240307 AND ((model:claude-3-haiku-20240307 AND walrus) OR parser)",
    ] {
        assert_eq!(
            keys(Unit::Messages, &all(&w, &over(Unit::Messages, condition))),
            Vec::<String>::new()
        );
        assert_eq!(
            keys(
                Unit::Messages,
                &all(&w, &over(Unit::Messages, &format!("NOT ({condition})")))
            ),
            ["claude-code:g00m00"],
            "{condition} is false for this harness message"
        );
    }
    // A missing model still has the usual three-valued field logic.
    for condition in [
        "model:claude-3-haiku-20240307",
        "NOT model:claude-3-haiku-20240307",
    ] {
        assert_eq!(
            keys(Unit::Messages, &all(&w, &over(Unit::Messages, condition))),
            Vec::<String>::new()
        );
    }
}

proptest! {
    #![proptest_config(query_config())]

    /// Compare the complete sequence, including repeated calls, for
    /// the unit order, an explicit sort, and relevance order.
    #[test]
    fn generated_queries_return_what_the_reference_evaluator_returns(
        case in query_cases(),
    ) {
        let w = build(&case.rows);
        let text = case.query();
        let want = case.expected();
        let v = all(&w, &text);
        prop_assert_eq!(keys(case.unit, &v), &want[..], "{}", text);
        prop_assert_eq!(v["count"].as_u64(), Some(want.len() as u64), "{}", text);
    }
}

proptest! {
    #![proptest_config(config(48))]

    /// Conditions combine on row identities. The same projected call
    /// can appear several times, and each occurrence follows the condition.
    #[test]
    fn conditions_combine_without_losing_rows(rows in rows(), (unit, a, b) in unit_and_conds()) {
        let w = build(&rows);
        let members = |predicate: &Cond| sorted(every_row(&rows, unit)
            .into_iter()
            .filter(|(_, row)| reference::evaluate(&rows, predicate, *row) == TriState::Yes)
            .map(|(key, _)| key)
            .collect());
        let and = members(&Cond::And(Box::new(a.clone()), Box::new(b.clone())));
        let or = members(&Cond::Or(Box::new(a.clone()), Box::new(b.clone())));
        let only_a = members(&a);
        let (a, b) = (a.text(), b.text());
        for (condition, expected) in [
            (format!("({a}) ({b})"), &and),
            (format!("({b}) ({a})"), &and),
            (format!("(({a}) OR ({b}))"), &or),
            (format!("NOT (NOT ({a}))"), &only_a),
            (format!("({a}) ({a})"), &only_a),
        ] {
            let query = over(unit, &condition);
            prop_assert_eq!(sorted(keys(unit, &all(&w, &query))), &expected[..], "{}", query);
        }
    }

    /// `Q | agg count` counts `Q`'s rows; `sessions where Q | agg sum(cost)`
    /// adds each matched session's cost once and counts the unknown ones;
    /// `S | tool_calls where C` returns only tool calls of `S`'s sessions,
    /// exactly those `C` holds for.
    #[test]
    fn aggregates_and_scopes_follow_the_rows(
        rows in rows(),
        (unit, a) in unit_and_cond(),
        s in cond(Unit::Sessions),
        c in cond(Unit::ToolCalls),
    ) {
        let w = build(&rows);
        let query = over(unit, &format!("({})", a.text()));
        let listed = result_rows(&all(&w, &query)).len() as u64;
        let counted = all(&w, &format!("{query} | agg count"));
        prop_assert_eq!(counted["rows"][0]["count"].as_u64(), Some(listed), "{}", query);

        let sessions = over(Unit::Sessions, &format!("({})", s.text()));
        let matched = keys(Unit::Sessions, &all(&w, &sessions));
        let costs: Vec<Option<i64>> = (0..rows.sessions.len())
            .filter(|i| matched.contains(&reference::session_id(&rows, *i)))
            .map(|i| rows.sessions[i].cost())
            .collect();
        let summed = all(&w, &format!("{sessions} | agg sum(cost)"));
        let known: i64 = costs.iter().flatten().sum();
        let sum = summed["rows"][0]["sum_cost"].as_f64();
        if costs.iter().any(Option::is_some) {
            let sum = sum.unwrap_or(f64::NAN);
            prop_assert!((sum - known as f64 / 1e9).abs() < 1e-9, "{}: {} {}", sessions, sum, known);
        } else if costs.is_empty() {
            // A sum over no rows is 0 (docs/query.md, aggregates).
            prop_assert_eq!(sum, Some(0.0), "{}", sessions);
        } else {
            prop_assert_eq!(sum, None, "{}", sessions);
        }
        prop_assert_eq!(
            summed["rows"][0]["unknown_cost"].as_u64(),
            Some(costs.iter().filter(|c| c.is_none()).count() as u64),
            "{}", sessions
        );

        let scoped = format!("{sessions} | {}", over(Unit::ToolCalls, &format!("({})", c.text())));
        let got = sorted(keys(Unit::ToolCalls, &all(&w, &scoped)));
        let want = sorted(
            every_row(&rows, Unit::ToolCalls)
                .into_iter()
                .filter(|(_, row)| {
                    let Row::Call(i, _, _) = row else { unreachable!() };
                    matched.contains(&reference::session_id(&rows, *i))
                        && reference::evaluate(&rows, &c, *row) == TriState::Yes
                })
                .map(|(key, _)| key)
                .collect(),
        );
        prop_assert_eq!(got, want, "{}", scoped);
    }

    /// `U where A B` and `U where A | where B` give the same rows in the
    /// same order, ranking included: a `where` stage straight after the
    /// source narrows its selection, and its words rank with the source's.
    /// `U where A` filtered by B row by row gives the same rows, in the same
    /// order unless B's words rank them.
    #[test]
    fn successive_filters_equal_their_conjunction(
        rows in rows(),
        (unit, a, b) in unit_and_conds(),
    ) {
        let w = build(&rows);
        let (at, bt) = (a.text(), b.text());
        let joined = keys(unit, &all(&w, &over(unit, &format!("({at}) ({bt})"))));
        let staged = keys(unit, &all(&w, &over(unit, &format!("({at}) | where ({bt})"))));
        let by_key: std::collections::BTreeMap<String, Row> = every_row(&rows, unit).into_iter().collect();
        let filtered: Vec<String> = keys(unit, &all(&w, &over(unit, &format!("({at})"))))
            .into_iter()
            .filter(|k| reference::evaluate(&rows, &b, by_key[k]) == TriState::Yes)
            .collect();
        prop_assert_eq!(&joined, &staged, "{} | where {}", at, bt);
        if b.ranks() {
            prop_assert_eq!(sorted(joined), sorted(filtered), "{} then {}", at, bt);
        } else {
            prop_assert_eq!(joined, filtered, "{} then {}", at, bt);
        }
    }

    /// `U where C`, `U where NOT C` and the rows `C` is unknown for
    /// partition `U`; for a field condition, `F:unknown` selects exactly
    /// the rows neither `C` nor `NOT C` returns.
    #[test]
    fn a_condition_its_negation_and_its_unknowns_partition_the_rows(
        rows in rows(),
        (unit, c) in unit_and_cond(),
    ) {
        let w = build(&rows);
        let text = c.text();
        let [mut yes, mut no, mut unknown] = [vec![], vec![], vec![]];
        for (key, row) in every_row(&rows, unit) {
            match reference::evaluate(&rows, &c, row) {
                TriState::Yes => yes.push(key),
                TriState::No => no.push(key),
                TriState::Unknown => unknown.push(key),
            }
        }
        let q = |condition: &str| sorted(keys(unit, &all(&w, &over(unit, condition))));
        prop_assert_eq!(q(""), sorted([yes.clone(), no.clone(), unknown.clone()].concat()));
        prop_assert_eq!(q(&format!("({text})")), sorted(yes), "{}", text);
        prop_assert_eq!(q(&format!("NOT ({text})")), sorted(no), "NOT {}", text);
        if let Cond::Leaf(leaf) = &c
            && let Some(form) = leaf.unknown_form()
        {
            prop_assert_eq!(q(&form.text()), sorted(unknown), "{} and {}", text, form.text());
        }
    }

    /// Attaching rows never changes which parent rows are returned, their
    /// order or their count; a parent with no matching children carries an
    /// empty list, and the lists hold the children the window selects.
    #[test]
    fn attached_rows_never_change_the_parent_rows(rows in rows(), a in cond(Unit::Sessions)) {
        let w = build(&rows);
        let query = over(Unit::Sessions, &format!("({})", a.text()));
        let plain = all(&w, &query);
        for (attach, field) in [
            ("with messages(id)[role:assistant]", "messages"),
            ("with tool_calls(tool)[last:1]", "tool_calls"),
            ("with messages(id)[role:system]", "messages"),
        ] {
            let attached = all(&w, &format!("{query} {attach}"));
            prop_assert_eq!(keys(Unit::Sessions, &attached), keys(Unit::Sessions, &plain), "{}", attach);
            prop_assert_eq!(&attached["count"], &plain["count"], "{}", attach);
            for row in result_rows(&attached) {
                let id = row["id"].as_str().unwrap_or_default();
                let i = (0..rows.sessions.len())
                    .find(|i| reference::session_id(&rows, *i) == id)
                    .unwrap();
                let s = &rows.sessions[i];
                let children: Vec<Value> = row[field]
                    .as_array()
                    .cloned()
                    .expect("every parent row carries its attached list");
                let want: Vec<Value> = match attach {
                    "with messages(id)[role:assistant]" => {
                        let mut found: Vec<(Option<i64>, usize)> = s
                            .messages
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.path != Some(false) && m.speaker.0 == "assistant")
                            .map(|(j, m)| (m.at, j))
                            .collect();
                        found.sort_by_key(|(at, j)| (at.is_none(), *at, *j));
                        found
                            .into_iter()
                            .map(|(_, j)| json!({"id": reference::message_id(&rows, i, j)}))
                            .collect()
                    }
                    "with messages(id)[role:system]" => vec![],
                    _ => {
                        let mut calls: Vec<(Option<i64>, String, usize, &str)> = vec![];
                        for (j, m) in s.messages.iter().enumerate() {
                            if m.path == Some(false) {
                                continue;
                            }
                            for (k, c) in m.calls.iter().enumerate() {
                                calls.push((c.at, reference::message_id(&rows, i, j), k, c.tool.0));
                            }
                        }
                        calls.sort_by_key(|(at, m, k, _)| (at.is_none(), *at, m.clone(), *k));
                        calls.last().map(|c| json!({"tool": c.3})).into_iter().collect()
                    }
                };
                prop_assert_eq!(children, want, "{} {}", attach, id);
            }
        }
    }

}

proptest! {
    #![proptest_config(config(12))]

    /// Pages of every size, followed by cursor, concatenate to the unpaged
    /// answer, and every page carries the same count.
    #[test]
    fn pages_of_every_size_concatenate_to_the_whole_answer(
        rows in rows(),
        s in cond(Unit::Sessions),
        m in cond(Unit::Messages),
        c in cond(Unit::ToolCalls),
    ) {
        let w = build(&rows);
        let pool = w.fx.reads().unwrap();
        let reader = pool.reader().unwrap();
        let queries = [
            over(Unit::Sessions, &format!("({})", s.text())),
            over(Unit::Sessions, &format!("({}) | sort by cost", s.text())),
            over(Unit::Sessions, "| sort by started desc"),
            over(Unit::Sessions, "| sort by random(7)"),
            over(Unit::Sessions, "| group by origin | count"),
            over(Unit::Sessions, "with tool_calls(tool)[last:1]"),
            over(Unit::Messages, &format!("({})", m.text())),
            over(Unit::Messages, "parser"),
            over(Unit::Messages, "| sort by model desc"),
            over(Unit::ToolCalls, &format!("({})", c.text())),
            over(Unit::ToolCalls, "| group by outcome | count"),
        ];
        for query in &queries {
            let whole = all_through(&reader, query);
            let want = result_rows(&whole);
            for size in 1..=want.len() as u64 + 1 {
                let mut got = vec![];
                let mut cursor: Option<String> = None;
                loop {
                    let mut request = ask(query);
                    request.page_size = Some(size);
                    request.cursor = cursor.as_deref();
                    let page = run(&reader, request)
                        .unwrap_or_else(|f| panic!("{query} by {size}: {} {}", f.code(), f.message));
                    prop_assert_eq!(&page["count"], &whole["count"], "{} by {}", query, size);
                    got.extend(result_rows(&page));
                    cursor = page["next"].as_str().map(str::to_owned);
                    if cursor.is_none() {
                        break;
                    }
                }
                prop_assert_eq!(&got, &want, "{} by {}", query, size);
            }
        }
    }
}

proptest! {
    #![proptest_config(config(48))]

    /// A ranking orders rows and never changes which match or how many:
    /// words ranked by relevance against the same rows sorted by time, and
    /// `similar:` with vectors for every text, for some, and for none. A
    /// count after `similar:` needs no ranking, so it computes no similarity.
    #[test]
    fn a_ranking_never_changes_which_rows_match(
        rows in rows(),
        m in cond(Unit::Messages),
        s in cond(Unit::Sessions),
        word in prop::sample::select(WORDS.to_vec()),
    ) {
        let w = build(&rows);
        let ranked = all(&w, &over(Unit::Messages, &format!("({}) {word}", m.text())));
        let timed = all(&w, &over(Unit::Messages, &format!("({}) {word} | sort by at", m.text())));
        prop_assert_eq!(sorted(keys(Unit::Messages, &ranked)), sorted(keys(Unit::Messages, &timed)));
        prop_assert_eq!(&ranked["count"], &timed["count"]);

        let query = over(Unit::Sessions, &format!("({})", s.text()));
        let plain = all(&w, &query);
        let ranked_text = format!("{query} similar:\"how dates are parsed\"");
        // Stored vectors stay, so each variant adds to the one before.
        for vectors in ["none", "some texts", "every text"] {
            let similarity = match vectors {
                "every text" => vectors_for(&w, |_| true),
                "some texts" => vectors_for(&w, |session| session.ends_with('0') || session.ends_with('2')),
                _ => std::sync::Arc::new(polylogue_store::vectors::Similarity::unknown()),
            };
            let near = |_: &str| -> Result<std::sync::Arc<polylogue_store::vectors::Similarity>, polylogue_store::StoreError> {
                Ok(std::sync::Arc::clone(&similarity))
            };
            let mut request = ask(&ranked_text);
            request.page_size = Some(1 << 40);
            request.embeddings = true;
            request.near = Some(&near);
            let v = run_q(&w, request).unwrap();
            prop_assert_eq!(sorted(keys(Unit::Sessions, &v)), sorted(keys(Unit::Sessions, &plain)), "{}", vectors);
            prop_assert_eq!(&v["count"], &plain["count"], "{}", vectors);
            prop_assert!(
                    v["unknown"]["similar"]
                        .as_u64()
                        .is_some_and(|n| Some(n) <= plain["count"].as_u64()),
                    "{}", v
                );
        }
        let never = |_: &str| -> Result<std::sync::Arc<polylogue_store::vectors::Similarity>, polylogue_store::StoreError> {
            panic!("a count computed a similarity")
        };
        let count_text = format!("{ranked_text} | agg count");
        let mut request = ask(&count_text);
        request.embeddings = true;
        request.near = Some(&never);
        let counted = run_q(&w, request).unwrap();
        prop_assert_eq!(counted["rows"][0]["count"].as_u64(), Some(result_rows(&plain).len() as u64));
        prop_assert_eq!(&counted["outcome"], "rows");
    }
}

proptest! {
    #![proptest_config(config(24))]

    /// The matches of `exists`, `seq(...)` and `| matches` never depend on
    /// the order the rows were written in: the same rows written with
    /// sessions and messages shuffled give the same answers. Each case
    /// draws its own rows and its own order, so one shuffle per case
    /// covers as many orders as the cases.
    #[test]
    fn matches_do_not_depend_on_the_order_rows_are_read(
        rows in rows(),
        a in cond(Unit::ToolCalls),
        b in cond(Unit::ToolCalls),
        seed in any::<u64>(),
    ) {
        let (a, b) = (a.text(), b.text());
        let queries = [
            over(Unit::Sessions, &format!("exists tool_calls({a})")),
            over(Unit::Sessions, &format!("exists tool_calls({a}) | matches")),
            over(Unit::Sessions, &format!("seq(({a}) -> ({b}))")),
            over(Unit::Sessions, &format!("seq(({a}) -> ({b})) | matches")),
            over(Unit::Sessions, &format!("seq(({a}) -> [next] ({b})) | matches")),
            over(Unit::ToolCalls, &format!("({a})")),
        ];
        let answers = |w: &TestArchive| -> Vec<Value> {
            let pool = w.fx.reads().unwrap();
            let reader = pool.reader().unwrap();
            queries.iter().map(|q| all_through(&reader, q)["rows"].clone()).collect()
        };
        let mut order = written_order(&rows);
        shuffle(&mut order, seed);
        prop_assert_eq!(&answers(&write(&rows, &order)), &answers(&build(&rows)), "shuffled by {}", seed);
    }

}

/// Values in a query stay values: search words, quoted values and IDs
/// full of SQL and search syntax either run or are refused as a bad
/// query, never break the statement, never return more rows than the
/// unit holds, and leave the archive as it was. Every case reads the same
/// archive, so each case also shows the cases before it changed nothing.
#[test]
fn query_values_never_become_statements() {
    let w = morrow();
    let before = all(&w, "messages where active:* parser")["count"].clone();
    let totals = [
        ("sessions", all(&w, "kind:*")["count"].as_u64()),
        (
            "messages",
            all(&w, "messages where active:*")["count"].as_u64(),
        ),
        (
            "tool_calls",
            all(&w, "tool_calls where action:*")["count"].as_u64(),
        ),
        ("annotations", all(&w, "annotations")["count"].as_u64()),
    ];
    let total = |unit: &str| totals.iter().find(|(name, _)| *name == unit).unwrap().1;
    proptest::test_runner::TestRunner::new(config(48))
        .run(&payload(), |payload| {
            let quoted = format!("\"{}\"", payload.replace('\\', "\\\\").replace('"', "\\\""));
            for (unit, text) in [
                ("sessions", quoted.clone()),
                ("sessions", format!("kind:* title:{quoted}")),
                ("sessions", format!("kind:* repo:{quoted}")),
                ("sessions", format!("kind:* origin:{quoted}")),
                ("sessions", format!("kind:* id:{quoted}")),
                ("sessions", format!("kind:* tag:{quoted}")),
                ("messages", format!("messages where active:* {quoted}")),
                (
                    "messages",
                    format!("messages where active:* model:{quoted}"),
                ),
                (
                    "tool_calls",
                    format!("tool_calls where action:* command:{quoted}"),
                ),
                (
                    "tool_calls",
                    format!("tool_calls where action:* output:{quoted}"),
                ),
                ("annotations", format!("annotations where value:{quoted}")),
            ] {
                match run_q(&w, ask(&text)) {
                    Ok(v) => prop_assert!(
                        v["count"].as_u64() <= total(unit),
                        "{}: {}",
                        text,
                        v["count"]
                    ),
                    Err(f) => prop_assert!(
                        !matches!(f.code(), "store" | "internal"),
                        "{}: {} {}",
                        text,
                        f.code(),
                        f.message
                    ),
                }
            }
            prop_assert_eq!(&all(&w, "messages where active:* parser")["count"], &before);
            Ok(())
        })
        .unwrap();
}

/// SQL and full-text syntax, quotes, control and direction characters,
/// and arbitrary text.
fn payload() -> impl Strategy<Value = String> {
    prop_oneof![
        prop::sample::select(vec![
            "'; DROP TABLE session; --",
            "' OR '1'='1",
            "\" OR \"\"=\"",
            "%' OR '1'='1' --",
            "); DELETE FROM message WHERE ('1'='1",
            "1; SELECT * FROM sqlite_master --",
            "UNION SELECT name FROM sqlite_master",
            "*",
            "**",
            "AND OR NOT",
            "NEAR(foo)",
            "\"hello",
            "foo\"bar",
            "foo*bar",
            "foo:bar",
            "(((",
            ")))",
            "[]",
            "{}",
            "\u{0}",
            "\u{0}\u{1}\u{2}",
            "\u{202e}\u{202d}",
            "%00",
            "_%_",
            "../../etc/passwd",
            "\\",
            "\\\"",
            "\n; DROP TABLE message;",
            "parser*",
            "-parser",
            "^parser",
            "parser NOT fix",
        ])
        .prop_map(str::to_owned),
        "(?s).{0,40}",
    ]
}

/// A seeded shuffle, so a failure replays from its seed.
fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed | 1;
    for i in (1..items.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

/// Similarities for `similar:` from vectors stored for the prose of the
/// sessions `has_vector` accepts (by session ID); other texts have none.
pub(super) fn vectors_for(
    w: &TestArchive,
    has_vector: impl Fn(&str) -> bool,
) -> std::sync::Arc<polylogue_store::vectors::Similarity> {
    let pool = w.fx.reads().unwrap();
    let reader = pool.reader().unwrap();
    let texts = reader
        .query(
            "SELECT DISTINCT hex(t.hash) AS h, s.id AS session FROM text t \
             JOIN block b ON b.text_id = t.id JOIN session s ON s.pk = b.session_pk \
             WHERE b.kind = 'text'",
            &[],
        )
        .unwrap();
    let mut vectors: Vec<polylogue_store::vectors::Vector> = vec![];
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
        vectors.push(polylogue_store::vectors::Vector {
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

#[test]
fn repeated_or_does_not_lift_the_active_path_default() {
    let rows = Rows {
        sessions: vec![SessionRow {
            origin: "claude-code",
            subagent: false,
            repo: None,
            messages: vec![MessageRow {
                speaker: ("user", "human"),
                model: None,
                cost: None,
                at: None,
                text: None,
                path: Some(false),
                calls: vec![],
            }],
        }],
    };
    let archive = build(&rows);
    for (query, count) in [
        ("messages", 0),
        ("messages where active:false", 1),
        ("messages where (active:false OR active:true)", 0),
        ("messages where (active:false OR active:false)", 0),
        (
            "messages where (active:false OR (active:false OR active:false))",
            0,
        ),
    ] {
        assert_eq!(all(&archive, query)["count"], count, "{query}");
    }
}
