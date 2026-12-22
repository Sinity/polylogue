use super::*;
use crate::parse::{Parse, ParseStep};
use polylogue_model::{Block, CopyMode, CopyRun, Message, PrefixSource, Role, Session};
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Settles a run of steps over one chain in order, as the engine does.
pub(crate) fn settled(steps: &[ParseStep]) -> Vec<ParseStep> {
    let mut names = ChainNames::new(NoEarlierRows);
    let mut base = 0;
    steps
        .iter()
        .cloned()
        .map(|mut step| {
            if step.repeats_whole_conversations {
                settle(&mut step.output, &mut NoEarlierRows).unwrap();
            } else {
                names
                    .settle_from(&mut step.output, base + step.start)
                    .unwrap();
            }
            base += step.consumed;
            step
        })
        .collect()
}

/// What a run of settled steps leaves in the index for one chain, compared
/// as values: a row at an offset replaces the one there before, session
/// facts merge in order, links and copies are a set.
#[derive(Debug, PartialEq)]
struct Parsed {
    messages: BTreeMap<(u64, String), Json>,
    events: BTreeMap<(u64, u64, String), Json>,
    aliases: BTreeMap<String, Json>,
    sessions: BTreeMap<String, Json>,
    links: std::collections::BTreeSet<String>,
    copies: std::collections::BTreeSet<String>,
    background: Vec<Json>,
}

fn parsed(steps: &[ParseStep]) -> Parsed {
    let mut sessions: BTreeMap<String, Session> = BTreeMap::new();
    let mut parsed = Parsed {
        messages: BTreeMap::new(),
        events: BTreeMap::new(),
        aliases: BTreeMap::new(),
        sessions: BTreeMap::new(),
        links: Default::default(),
        copies: Default::default(),
        background: Vec::new(),
    };
    for step in steps {
        let out = &step.output;
        // A message sent again at its offset, longer, replaces the earlier
        // row: keyed by its start, not its ID.
        for row in &out.messages {
            parsed
                .messages
                .retain(|(offset, _), _| *offset != row.offset);
            parsed.messages.insert(
                (row.offset, row.message.id.to_string()),
                serde_json::to_value(row).unwrap(),
            );
        }
        for event in &out.events {
            let (start, end) = event.event.range.unwrap_or_default();
            parsed.events.insert(
                (start, end, event.event.kind.clone()),
                serde_json::to_value(event).unwrap(),
            );
        }
        for alias in &out.aliases {
            parsed.aliases.insert(
                alias.name.to_string(),
                serde_json::to_value(&alias.target).unwrap(),
            );
        }
        for session in &out.sessions {
            match sessions.get_mut(&session.id.to_string()) {
                Some(stated) => stated.merge(session),
                None => {
                    sessions.insert(session.id.to_string(), session.clone());
                }
            }
        }
        for link in &out.links {
            parsed.links.insert(serde_json::to_string(link).unwrap());
        }
        for copy in &out.copies {
            parsed.copies.insert(serde_json::to_string(copy).unwrap());
        }
        for update in &out.background {
            parsed
                .background
                .push(serde_json::to_value(update).unwrap());
        }
    }
    parsed.sessions = sessions
        .into_iter()
        .map(|(id, s)| (id, serde_json::to_value(s).unwrap()))
        .collect();
    parsed
}

/// Parses `bytes` in steps ending at `cuts`, carrying the parser state as
/// JSON between them, as appends to a growing file are parsed.
fn parse_in_steps(parser: &Parse, bytes: &[u8], cuts: &[usize]) -> Vec<ParseStep> {
    let mut steps = Vec::new();
    let mut state: Option<Json> = None;
    let mut done = 0usize;
    for &cut in cuts.iter().chain(std::iter::once(&bytes.len())) {
        if cut < done {
            continue;
        }
        let ([step], next) = parser
            .steps(state.as_ref(), &bytes[done..cut], done as u64, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        done += step.consumed as usize;
        state = Some(serde_json::from_slice(&serde_json::to_vec(&next).unwrap()).unwrap());
        steps.push(step);
    }
    steps
}

/// The golden inputs of every origin read one record per line.
fn line_goldens() -> Vec<(String, PathBuf, Vec<u8>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sources");
    let mut cases = Vec::new();
    for origin in std::fs::read_dir(&root).unwrap() {
        let origin = origin.unwrap().path();
        let name = origin.file_name().unwrap().to_string_lossy().into_owned();
        let Some(spec) = crate::origin::by_name(&name) else {
            continue;
        };
        for case in std::fs::read_dir(&origin).unwrap() {
            let case = case.unwrap().path();
            let Ok(path) = std::fs::read_to_string(case.join("path")) else {
                continue;
            };
            let path = PathBuf::from(path.trim());
            let Some(input) = std::fs::read_dir(&case)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.file_stem().is_some_and(|s| s == "input"))
            else {
                continue;
            };
            if matches!((spec.open)(&path), Some(Parse::Lines(_))) {
                cases.push((name.clone(), path, std::fs::read(input).unwrap()));
            }
        }
    }
    cases.sort();
    assert!(
        cases.iter().any(|(origin, ..)| origin == "claude-code")
            && cases.iter().any(|(origin, ..)| origin == "codex")
            && cases.iter().any(|(origin, ..)| origin == "grok-cli"),
        "the goldens of the line origins are found"
    );
    cases
}

fn open(origin: &str, path: &Path) -> Parse {
    (crate::origin::by_name(origin).unwrap().open)(path).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    /// docs/architecture.md, Parsers: a chain parsed in pieces gives the
    /// reading it gives parsed at once, for every line origin's goldens.
    #[test]
    fn any_division_into_steps_gives_the_one_step_reading(
        cuts in proptest::collection::vec(0.0f64..1.0, 0..6),
    ) {
        for (origin, path, bytes) in line_goldens() {
            let parser = open(&origin, &path);
            let whole = parsed(&settled(&parse_in_steps(&parser, &bytes, &[])));
            let mut cuts: Vec<usize> =
                cuts.iter().map(|f| (f * bytes.len() as f64) as usize).collect();
            cuts.sort_unstable();
            let divided = parsed(&settled(&parse_in_steps(&parser, &bytes, &cuts)));
            prop_assert_eq!(&divided, &whole, "{} {} cut at {:?}", origin, path.display(), cuts);
        }
    }

    /// docs/archive.md, Parses: what a parser makes of a record depends
    /// only on the bytes up to the end of that record.
    #[test]
    fn a_prefix_reading_is_the_rows_of_the_whole_reading_that_end_within_it(
        cut in 0.0f64..1.0,
    ) {
        for (origin, path, bytes) in line_goldens() {
            let parser = open(&origin, &path);
            let ([whole], _) = parser.steps(None, &bytes, 0, false).map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
        .unwrap();
            let cut = (cut * bytes.len() as f64) as usize;
            let ([prefix], _) = parser.steps(None, &bytes[..cut], 0, false).map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
        .unwrap();
            let within = |step: &ParseStep| ranged_rows(step, prefix.consumed);
            prop_assert_eq!(
                within(&prefix),
                within(&whole),
                "{} {} prefix of {} bytes",
                origin,
                path.display(),
                cut
            );
        }
    }
}

#[test]
fn repeated_content_keeps_its_occurrence_at_each_line_boundary() {
    let cases: [(&str, &str, &[u8], &[&str]); 3] = [
        (
            "claude-code",
            ".claude/projects/p/s5.jsonl",
            include_bytes!("fixtures/claude-code.jsonl"),
            &["0", "1", "2"],
        ),
        (
            "codex",
            ".codex/sessions/2026/03/02/rollout-2026-03-02T10-00-00-019a0000-0000-7000-8000-000000000060.jsonl",
            include_bytes!("fixtures/codex.jsonl"),
            &["0", "0", "1", "1", "2"],
        ),
        (
            "grok-cli",
            ".grok/sessions/%2Fwork%2Fproject/repeat/chat_history.jsonl",
            include_bytes!("fixtures/grok-cli.jsonl"),
            &["0", "0", "1", "1", "2"],
        ),
    ];
    for (origin, path, bytes, expected_occurrences) in cases {
        let parser = open(origin, Path::new(path));
        let steps = settled(&parse_in_steps(&parser, bytes, &[]));
        let occurrences = steps
            .iter()
            .flat_map(|step| &step.output.messages)
            .filter(|row| row.id_kind == polylogue_model::IdKind::Content)
            .map(|row| row.message.id.native().as_str().rsplit_once('-').unwrap().1)
            .collect::<Vec<_>>();
        assert_eq!(occurrences, expected_occurrences, "{origin}");

        let whole = parsed(&steps);
        let ends: Vec<usize> = (1..bytes.len())
            .filter(|&i| bytes[i - 1] == b'\n')
            .collect();
        for cuts in ends.iter().map(|&end| vec![end]).chain([ends.clone()]) {
            let divided = parsed(&settled(&parse_in_steps(&parser, bytes, &cuts)));
            assert_eq!(divided, whole, "{origin} cut at {cuts:?}");
        }
    }
}

/// The rows a step holds that end within `end`, as values.
fn ranged_rows(step: &ParseStep, end: u64) -> Vec<Json> {
    let out = &step.output;
    let mut rows = Vec::new();
    rows.extend(
        out.messages
            .iter()
            .filter(|row| row.end <= end)
            .map(|row| serde_json::to_value(row).unwrap()),
    );
    rows.extend(
        out.events
            .iter()
            .filter(|row| row.event.range.is_some_and(|(_, e)| e <= end))
            .map(|event| serde_json::to_value(event).unwrap()),
    );
    rows.extend(
        out.aliases
            .iter()
            .filter(|alias| alias.end <= end)
            .map(|alias| serde_json::to_value(alias).unwrap()),
    );
    rows.extend(
        out.documents
            .iter()
            .filter(|row| row.end <= end)
            .map(|row| serde_json::to_value(row).unwrap()),
    );
    rows
}

/// Some sources write a name as several fields. Form the allowed references
/// from the original records independently of the parser's rows.
fn scoped_names(
    origin: &str,
    path: &Path,
    text: &str,
) -> Option<std::collections::BTreeSet<String>> {
    let mut records = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Json>(line).unwrap());
    let mut names = std::collections::BTreeSet::new();
    match origin {
        "shell-assistant" => {
            for record in records {
                let frame = &record["frame"];
                // Each frame refers to the request of this exact attempt.
                names.insert(format!(
                    "{}:{}:{}:{}:0",
                    record["scope"].as_str().unwrap(),
                    frame["session"].as_str().unwrap(),
                    frame["turn"].as_str().unwrap(),
                    frame["attempt"].as_str().unwrap(),
                ));
            }
        }
        // A step is numbered within the conversation its directory names.
        "antigravity" if path.ends_with("logs/transcript_full.jsonl") => {
            let conversation = path.iter().rev().nth(3).unwrap().to_str().unwrap();
            for record in records {
                let step = record["step_index"].as_u64().unwrap();
                names.insert(format!("{conversation}:step-{step}"));
            }
        }
        "pi" => {
            let header = records.next().unwrap();
            let session = header["id"].as_str().unwrap();
            for entry in records {
                for key in ["id", "parentId"] {
                    if let Some(id) = entry[key].as_str() {
                        names.insert(format!("{session}:{id}"));
                    }
                }
            }
        }
        _ => return None,
    }
    Some(names)
}

/// docs/architecture.md, Parsers: a parent, a placement, a link's branch
/// point and an alias's target are written by the name the source used, or
/// for a content-named message by its content and position: never by
/// something a parser looked up or remembered.
#[test]
fn rows_carry_names_as_the_source_writes_them() {
    for (origin, path, bytes) in line_goldens() {
        let parser = open(&origin, &path);
        let ([step], _) = parser
            .steps(None, &bytes, 0, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        let out = &step.output;
        let text = String::from_utf8_lossy(&bytes);
        let scoped = scoped_names(&origin, &path, &text);
        let named = out.aliases.iter().map(|alias| &alias.name);
        let written = out
            .messages
            .iter()
            .filter_map(|row| row.message.parent.as_ref())
            .chain(out.events.iter().filter_map(|row| row.event.after.as_ref()))
            .chain(
                out.links
                    .iter()
                    .filter_map(|link| link.branch_point.as_ref()),
            )
            .chain(out.aliases.iter().filter_map(|alias| alias.target.as_ref()))
            .chain(named);
        for id in written {
            let native = id.native().as_str();
            let written = match &scoped {
                Some(names) => id.origin().as_str() == origin && names.contains(native),
                None => content_ids::as_written(id).is_some() || text.contains(native),
            };
            assert!(
                written,
                "{origin} {}: {id} is not a name the input writes",
                path.display()
            );
        }
    }
}

fn session() -> SessionId {
    SessionId::parse("grok-cli:s").unwrap()
}

fn content_row(text: &str, position: u64) -> MessageRow {
    let blocks = vec![Block::Text { text: text.into() }];
    let id = content_ids::named(&session(), Role::User, &blocks, position).unwrap();
    let message = Message {
        id,
        session: session(),
        parent: None,
        role: Role::User,
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        model: None,
        prompt_kind: None,
        blocks,
        usage: Default::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    };
    MessageRow {
        offset: position,
        end: position + 1,
        id_kind: polylogue_model::IdKind::Content,
        page_text: false,
        response: None,
        message,
        attributes: Default::default(),
    }
}

fn step_of(rows: Vec<MessageRow>) -> ParseStep {
    ParseStep::whole(
        Output {
            messages: rows,
            ..Output::default()
        },
        Default::default(),
        0,
    )
}

fn ids(steps: &[ParseStep]) -> Vec<String> {
    settled(steps)
        .iter()
        .flat_map(|step| &step.output.messages)
        .map(|row| row.message.id.native().as_str().to_owned())
        .collect()
}

/// docs/archive.md, Parses: equal messages are numbered in order across
/// the chain, however its records divide into steps, and removing an
/// earlier copy gives the later one the lower number (`A X A` → `X A`).
#[test]
fn equal_content_named_messages_are_numbered_in_chain_order() {
    let at_once = ids(&[step_of(vec![
        content_row("A", 0),
        content_row("X", 1),
        content_row("A", 2),
    ])]);
    let in_steps = ids(&[
        step_of(vec![content_row("A", 0)]),
        step_of(vec![content_row("X", 1), content_row("A", 2)]),
    ]);
    assert_eq!(at_once, in_steps);
    assert!(at_once[0].ends_with("-0") && at_once[2].ends_with("-1"));
    assert_eq!(
        at_once[0][..at_once[0].len() - 2],
        at_once[2][..at_once[2].len() - 2]
    );
    let rewritten = ids(&[step_of(vec![content_row("X", 0), content_row("A", 1)])]);
    assert_eq!(rewritten, [at_once[1].clone(), at_once[0].clone()]);
}

/// A reference written as a content name and position names the message
/// settled from it, in its own step or an earlier one.
#[test]
fn a_reference_to_a_content_named_message_follows_its_number() {
    let first = content_row("A", 0);
    let second = content_row("A", 5);
    let mut child = content_row("B", 9);
    child.message.parent = Some(second.message.id.clone());
    let steps = settled(&[step_of(vec![first, second]), step_of(vec![child])]);
    let parent = steps[1].output.messages[0].message.parent.clone().unwrap();
    assert_eq!(parent, steps[0].output.messages[1].message.id);
    assert!(parent.native().as_str().ends_with("-1"));
}

#[test]
fn copy_members_rebind_only_in_their_original_reading() {
    let original = content_row("A", 5);
    let written = original.message.id.clone();
    let mut observed = step_of(Vec::new());
    let run = CopyRun {
        parent: session(),
        child: SessionId::parse("grok-cli:copy").unwrap(),
        source: None,
        mode: CopyMode::Listed,
    };
    let member = |run, position| CopyObservation::Member {
        run,
        message: written.clone(),
        position,
        agreeing_blocks: None,
    };
    let transport = member(
        run.clone().map_source(|_| {
            Some(PrefixSource {
                input: "other-reading".into(),
                chain: 1,
                parse_version: "fixture=1".into(),
            })
        }),
        [7, 3],
    );
    observed.output.copies = vec![member(run.clone(), [10, 0]), transport.clone()];

    let steps = settled(&[step_of(vec![content_row("A", 0), original]), observed]);
    assert_eq!(
        steps[1].output.copies,
        [
            CopyObservation::Member {
                run,
                message: steps[0].output.messages[1].message.id.clone(),
                position: [10, 0],
                agreeing_blocks: None,
            },
            transport,
        ]
    );
}

#[test]
fn claude_sidechains_keep_their_sessions_when_parsed_in_pieces() {
    let bytes =
        include_bytes!("../../../../examples/sources/claude-code/two-sidechains/input.jsonl");
    let parser = open(
        "claude-code",
        Path::new(".claude/projects/p/two-sidechains.jsonl"),
    );
    let whole = parsed(&settled(&parse_in_steps(&parser, bytes, &[])));
    for cut in 0..=bytes.len() {
        let divided = parsed(&settled(&parse_in_steps(&parser, bytes, &[cut])));
        assert_eq!(divided, whole, "cut at {cut}");
    }
}

/// docs/architecture.md, Parsers: settlement renames only names the parser
/// typed as content names. A provider's own ID spelled like one, a reference
/// to it, and source text in an event that looks like a message reference
/// are kept as the source wrote them.
#[test]
fn source_ids_and_text_that_look_like_content_names_are_kept() {
    let parser = crate::codex::open(Path::new("rollout-fixture.jsonl")).unwrap();
    let native = "native~user-0000000000000000@5";
    let literal = format!("codex:{native}");
    let records = [
        serde_json::json!({"type": "session_meta",
            "payload": {"id": "fixture-thread", "instructions": literal}}),
        serde_json::json!({"type": "response_item", "payload": {
            "type": "message", "id": native, "role": "user",
            "content": [{"type": "input_text", "text": "hello"}]}}),
    ];
    let bytes: String = records.iter().map(|r| format!("{r}\n")).collect();
    let ([step], _) = parser
        .steps(None, bytes.as_bytes(), 0, false)
        .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
        .unwrap();
    let mut step = settled(&[step]).remove(0);
    let [row] = step.output.messages.as_slice() else {
        panic!("one message")
    };
    assert_eq!(row.message.id.native().as_str(), native);
    let meta = step
        .output
        .events
        .iter()
        .find(|row| row.event.kind == "session_meta")
        .unwrap();
    assert_eq!(meta.event.data["instructions"], literal.as_str());

    // A later step that names the native message as a parent keeps it too.
    let mut child = content_row("B", 9);
    child.message.parent = Some(row.message.id.clone());
    step.output.messages = vec![child];
    let mut names = ChainNames::new(NoEarlierRows);
    names.settle(&mut step.output).unwrap();
    assert_eq!(
        step.output.messages[0]
            .message
            .parent
            .as_ref()
            .unwrap()
            .native()
            .as_str(),
        native
    );
}
