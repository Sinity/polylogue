//! What parsing takes as an input grows (docs/testing.md): by how many
//! records it has, how long a text is and how much a value nests. The
//! expected facts come from the generator, which writes each record's wire
//! form and what it says side by side.

use polylogue_growth::{ALLOCATED, Control, Fails, Family, Growth, INSTRUCTIONS, Work};
use polylogue_model::Block;
use polylogue_sources::ParseStep;
use std::path::Path;

const LINEAR: &[(&str, Growth)] = &[(INSTRUCTIONS, Growth::Linear), (ALLOCATED, Growth::Linear)];

/// Text on the wire, and the same text read.
const ESCAPED: (&str, &str) = (
    r#"say \"no\" to C:\\temp\n\u00e9t\u00e9 \ud83d\ude00 ż; "#,
    "say \"no\" to C:\\temp\nété 😀 ż; ",
);

/// What a message states: its ID, text and bytes.
type Fact = (String, String, (u64, u64));

/// An input and what it says.
#[derive(Default)]
struct Input {
    bytes: Vec<u8>,
    facts: Vec<Fact>,
    unreadable: u64,
    /// The bytes that are whole records.
    whole: u64,
}

impl Input {
    fn line(&mut self, record: &str) -> (u64, u64) {
        let start = self.bytes.len() as u64;
        self.bytes.extend(record.as_bytes());
        let end = self.bytes.len() as u64;
        self.bytes.push(b'\n');
        self.whole = end + 1;
        (start, end)
    }

    /// Ends the input as a live one ends: a record that cannot be read, a
    /// whole one, and the first half of another.
    fn cut(mut self, record: impl Fn(u64) -> (String, String, String)) -> Self {
        self.line(r#"{"type":"user","uuid":"#);
        self.unreadable = 1;
        self.add(record(1_000_000));
        self.bytes.extend(br#"{"type":"user","uuid":"never","#);
        self
    }

    fn add(&mut self, (wire, id, text): (String, String, String)) {
        let range = self.line(&wire);
        self.facts.push((id, text, range));
    }
}

fn claude_code_record(n: u64) -> (String, String, String) {
    let (wire, read) = ESCAPED;
    let record = format!(
        r#"{{"type":"user","uuid":"u{n}","sessionId":"s","timestamp":"2026-03-03T08:00:00Z","message":{{"role":"user","content":"{n} {wire}"}}}}"#
    );
    (record, format!("claude-code:u{n}"), format!("{n} {read}"))
}

fn claude_code(records: u64) -> Input {
    let mut input = Input::default();
    (0..records).for_each(|n| input.add(claude_code_record(n)));
    input.cut(claude_code_record)
}

fn parse(origin: &str, path: &str, bytes: &[u8]) -> Vec<ParseStep> {
    let origin = polylogue_sources::origin::by_name(origin).unwrap();
    let parser = (origin.open)(Path::new(path)).unwrap();
    parser.steps(None, bytes, 0, false).unwrap().0
}

fn parse_claude_code(bytes: &[u8]) -> Vec<ParseStep> {
    parse("claude-code", "/home/op/.claude/projects/-p/s.jsonl", bytes)
}

fn check(work: &mut Work, steps: &[ParseStep], input: &Input) {
    let read: Vec<Fact> = steps
        .iter()
        .flat_map(|step| &step.output.messages)
        .map(|row| {
            let text = row.message.blocks.iter().map(|block| match block {
                Block::Text { text } => text.as_str(),
                other => panic!("a text is read as {other:?}"),
            });
            (
                row.message.id.to_string(),
                text.collect(),
                (row.offset, row.end),
            )
        })
        .collect();
    work.answer(&read, &input.facts);
    let unreadable: u64 = steps
        .iter()
        .flat_map(|step| step.counts.unreadable.values())
        .sum();
    work.answer(&unreadable, &input.unreadable);
    let consumed: u64 = steps.iter().map(|step| step.consumed).sum();
    work.answer(&consumed, &input.whole);
}

#[test]
fn claude_code_records() {
    let family = Family {
        name: "parse.claude-code",
        size: "records",
        costs: LINEAR,
    };
    family.check(
        |size, work| {
            let input = claude_code(size);
            let steps = work.measure(|| parse_claude_code(&input.bytes));
            check(work, &steps, &input);
        },
        &[
            Control {
                name: "copies what is before each record to find where it starts",
                fails: Fails::Grows(ALLOCATED),
                run: &|size, work| {
                    let input = claude_code(size);
                    let steps = work.measure(|| {
                        for (_, _, (start, _)) in &input.facts {
                            std::hint::black_box(input.bytes[..*start as usize].to_vec());
                        }
                        parse_claude_code(&input.bytes)
                    });
                    check(work, &steps, &input);
                },
            },
            Control {
                name: "decodes each record twice",
                fails: Fails::CostsMore(ALLOCATED),
                run: &|size, work| {
                    let input = claude_code(size);
                    let steps = work.measure(|| {
                        std::hint::black_box(parse_claude_code(&input.bytes));
                        parse_claude_code(&input.bytes)
                    });
                    check(work, &steps, &input);
                },
            },
            Control {
                name: "takes the cut record for a whole one",
                fails: Fails::Answers,
                run: &|size, work| {
                    let input = claude_code(size);
                    let mut bytes = input.bytes.clone();
                    bytes.push(b'\n');
                    let steps = work.measure(|| parse_claude_code(&bytes));
                    check(work, &steps, &input);
                },
            },
        ],
    );
}

/// One message whose text is `size` times the escaped phrase.
fn long_text(size: u64) -> Input {
    let (wire, read) = ESCAPED;
    let (wire, read) = (wire.repeat(size as usize), read.repeat(size as usize));
    let mut input = Input::default();
    input.add((
        format!(
            r#"{{"type":"user","uuid":"long","sessionId":"s","timestamp":"2026-03-03T08:00:00Z","message":{{"role":"user","content":"{wire}"}}}}"#
        ),
        "claude-code:long".into(),
        read,
    ));
    input
}

#[test]
fn one_long_escaped_text() {
    let family = Family {
        name: "parse.text",
        size: "repeated phrases in one text",
        costs: LINEAR,
    };
    let run = |size, work: &mut Work| {
        let input = long_text(size);
        let steps = work.measure(|| parse_claude_code(&input.bytes));
        check(work, &steps, &input);
    };
    family.check(
        run,
        &[Control {
            name: "copies the text read so far at each escape",
            fails: Fails::Grows(ALLOCATED),
            run: &|size, work| {
                let input = long_text(size);
                let steps = work.measure(|| {
                    let phrase = ESCAPED.0.len();
                    for end in 0..size as usize {
                        std::hint::black_box(input.bytes[..end * phrase].to_vec());
                    }
                    parse_claude_code(&input.bytes)
                });
                check(work, &steps, &input);
            },
        }],
    );
}

/// A tool call whose input holds `branches` values, each inside `depth` objects:
/// a record is read to 128 levels (docs/capture.md).
fn nested_call(branches: u64, depth: usize) -> (String, String) {
    let branch = |n| format!("{}{n}{}", r#"{"in":"#.repeat(depth), "}".repeat(depth));
    let branches: Vec<_> = (0..branches).map(branch).collect();
    let value = format!(r#"{{"all":[{}]}}"#, branches.join(","));
    let record = format!(
        r#"{{"type":"assistant","uuid":"a","sessionId":"s","timestamp":"2026-03-03T08:00:00Z","message":{{"id":"m","role":"assistant","model":"model","content":[{{"type":"tool_use","id":"call","name":"Tool","input":{value}}}]}}}}"#
    );
    (record + "\n", value)
}

/// Keep width fixed across the JSON nesting boundary. An invalid line
/// consumes its own bytes without moving the next message's source range.
#[test]
fn depth_and_empty_text_leave_the_next_record_at_its_real_offset() {
    for depth in [0, 1, 32, 96, 128] {
        let (record, value) = nested_call(1, depth);
        let empty = r#"{"type":"user","uuid":"empty","sessionId":"s","message":{"role":"user","content":""}}"#;
        let (tail, id, _) = claude_code_record(7);
        let prefix = format!("{record}\n{empty}\n");
        let bytes = format!("{prefix}{tail}\n");
        let steps = parse_claude_code(bytes.as_bytes());
        let step = &steps[0];
        let messages = &step.output.messages;
        let empty_row = &messages[usize::from(depth < 128)];
        assert_eq!(empty_row.message.id.to_string(), "claude-code:empty");
        assert_eq!(empty_row.message.at, None);
        assert!(empty_row.message.text().is_empty());
        assert_eq!(
            (empty_row.offset, empty_row.end),
            (record.len() as u64 + 1, prefix.len() as u64 - 1)
        );
        let last = messages.last().unwrap();
        assert_eq!(last.message.id.to_string(), id);
        assert_eq!(
            (last.offset, last.end),
            (prefix.len() as u64, (bytes.len() - 1) as u64)
        );
        assert_eq!(step.consumed, bytes.len() as u64);
        let bad = step.counts.unreadable.values().sum::<u64>();
        assert_eq!(bad, u64::from(depth == 128));
        if depth < 128 {
            let Block::ToolCall { input, .. } = &messages[0].message.blocks[0] else {
                panic!("missing nested call")
            };
            assert_eq!(input.to_string(), value);
            assert_eq!(
                (messages[0].offset, messages[0].end),
                (0, (record.len() - 1) as u64)
            );
        }
    }
}

#[test]
fn one_nested_value() {
    let family = Family {
        name: "parse.nesting",
        size: "branches of 50 levels in one tool input",
        costs: LINEAR,
    };
    let check = |work: &mut Work, steps: &[ParseStep], value: &str| {
        let Block::ToolCall { input, .. } = &steps[0].output.messages[0].message.blocks[0] else {
            panic!("a tool call is read as another block")
        };
        // Written back, the value is the bytes that were read.
        work.answer(&input.to_string().as_str(), &value);
    };
    family.check(
        |size, work| {
            let (record, value) = nested_call(size, 50);
            let steps = work.measure(|| parse_claude_code(record.as_bytes()));
            check(work, &steps, &value);
        },
        &[Control {
            name: "copies the rest of the value at each branch",
            fails: Fails::Grows(ALLOCATED),
            run: &|size, work| {
                let (record, value) = nested_call(size, 50);
                let steps = work.measure(|| {
                    let branch = value.len() / size as usize;
                    for n in 0..size as usize {
                        std::hint::black_box(value.as_bytes()[n * branch..].to_vec());
                    }
                    parse_claude_code(record.as_bytes())
                });
                check(work, &steps, &value);
            },
        }],
    );
}

/// The session a prompt is of, and its bytes.
type Prompt = (String, (u64, u64));

/// Codex's prompt log: another dialect of lines, which states events.
fn codex_history(records: u64) -> (Vec<u8>, Vec<Prompt>) {
    let mut bytes = Vec::new();
    let mut facts = Vec::new();
    for n in 0..records {
        let start = bytes.len() as u64;
        let session = format!("019a0000-0000-7000-8000-{n:012}");
        let record = format!(
            r#"{{"session_id":"{session}","ts":1772359200,"text":"{}"}}"#,
            ESCAPED.0
        );
        bytes.extend(record.as_bytes());
        facts.push((format!("codex:{session}"), (start, bytes.len() as u64)));
        bytes.push(b'\n');
    }
    (bytes, facts)
}

#[test]
fn codex_history_records() {
    let family = Family {
        name: "parse.codex-history",
        size: "records",
        costs: LINEAR,
    };
    let read = |bytes: &[u8]| parse("codex", "/home/op/.codex/history.jsonl", bytes);
    let check = |work: &mut Work, steps: &[ParseStep], facts: &[Prompt]| {
        let read: Vec<_> = steps
            .iter()
            .flat_map(|step| &step.output.events)
            .map(|row| {
                let session = row.event.session.as_ref().map(ToString::to_string);
                (
                    session.unwrap_or_default(),
                    row.event.range.unwrap_or_default(),
                )
            })
            .collect();
        work.answer(&read.as_slice(), &facts);
    };
    family.check(
        |size, work| {
            let (bytes, facts) = codex_history(size);
            let steps = work.measure(|| read(&bytes));
            check(work, &steps, &facts);
        },
        &[
            Control {
                name: "looks each session up in the list of those before it",
                fails: Fails::Grows(ALLOCATED),
                run: &|size, work| {
                    let (bytes, facts) = codex_history(size);
                    let steps = work.measure(|| {
                        for at in 0..facts.len() {
                            std::hint::black_box(facts[..at].to_vec());
                        }
                        read(&bytes)
                    });
                    check(work, &steps, &facts);
                },
            },
            Control {
                name: "leaves the last record out",
                fails: Fails::Answers,
                run: &|size, work| {
                    let (bytes, facts) = codex_history(size);
                    let last = facts[facts.len() - 1].1.0 as usize;
                    let steps = work.measure(|| read(&bytes[..last]));
                    check(work, &steps, &facts);
                },
            },
        ],
    );
}
