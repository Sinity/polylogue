//! Proptest strategies for activities and schedules, written from the cases
//! that break the stored view: parent links and forks, sidechains, equal
//! times and times out of file order, split responses, tool results in the
//! next record and later, error results, copied prefixes exact, edited and
//! cut short, chained resumes, compactions, non-ASCII text; and for
//! schedules files above the chunk size, cuts inside a line and inside a
//! multi-byte character, any arrival order, restarts and rebuilds.
//!
//! An activity is built from a stream of choices, each a small number where
//! zero is the simplest case, so shrinking a failure gives a smaller
//! activity.

use polylogue_testkit::File;
use polylogue_testkit::activity::{
    Activity, ActivityPart, Body, Change, ChangeHow, Copy, HarnessEntry, ResponseRecord,
    ToolResult, Transcript,
};
use polylogue_testkit::schedule::{Interruption, Schedule, ScheduleStep, is_export, is_rollout};
use polylogue_testkit::view::RolloutView;
use proptest::prelude::*;
use serde_json::json;

/// Words of generated text, some of them outside ASCII and some with
/// characters of three and four bytes.
const WORDS: &[&str] = &[
    "parse",
    "the",
    "dates",
    "grün",
    "naïve",
    "日本語",
    "🙂",
    "ß",
    "Ωmega",
    "ok",
    "réglé",
    "tests",
    "fails",
    "again",
];
const COMMANDS: &[&str] = &["cargo test", "cargo build", "ls src", "git status"];
const DIRECTORIES: &[&str] = &["/home/op/morrow", "/home/op/kestrel"];
/// 2026-03-01T10:00:00Z.
const START: i64 = 1_772_359_200_000;

/// Activities of one to three sessions and up to two resumes.
pub fn activity() -> impl Strategy<Value = Activity> {
    prop::collection::vec(any::<u8>(), 0..512).prop_map(|choices| build(&mut Choices::new(choices)))
}

/// An activity with its Claude Code files and a schedule for them.
pub fn delivered_activity() -> impl Strategy<Value = (Activity, Vec<File>, Schedule)> {
    activity().prop_flat_map(|activity| {
        let files = activity.claude_code_files();
        let schedule = schedule(&files);
        (Just(activity), Just(files), schedule)
    })
}

#[derive(Debug, Clone)]
pub struct Providers {
    pub rollouts: Vec<RolloutView>,
    pub conversations: usize,
    pub newer: bool,
}

/// An activity's Claude Code files beside Codex rollouts and sometimes a
/// ChatGPT export, a newer one restating its conversations, and a
/// Claude.ai export, with a schedule for them all: the exports are
/// imported in any order among the other files.
pub fn delivered_files() -> impl Strategy<Value = (Vec<File>, Schedule, Providers)> {
    (
        activity(),
        prop::collection::vec(any::<u8>(), 0..96),
        prop_oneof![Just(0usize), 2usize..24],
        (any::<bool>(), any::<bool>()),
    )
        .prop_flat_map(|(activity, choices, conversations, (newer, claude_ai))| {
            let mut files = activity.claude_code_files();
            let (sources, rollouts) = rollouts(&mut Choices::new(choices));
            files.extend(sources);
            if conversations > 0 {
                files.push(polylogue_testkit::schedule::chatgpt_export(
                    "conversations.json",
                    conversations,
                ));
                if newer {
                    files.push(polylogue_testkit::schedule::newer_chatgpt_export(
                        "conversations-later.json",
                        conversations,
                    ));
                }
                if claude_ai {
                    files.push(polylogue_testkit::schedule::claude_ai_export(
                        "claude-conversations.json",
                        conversations.min(4),
                    ));
                }
            }
            if conversations % 2 == 1 {
                files.push(polylogue_testkit::schedule::gemini_document("document"));
            }
            let schedule = schedule(&files);
            (
                Just(files),
                schedule,
                Just(Providers {
                    rollouts,
                    conversations,
                    newer,
                }),
            )
        })
}

/// One to three Codex rollouts of one to four turns: a prompt, sometimes
/// reasoning, up to two tool calls whose outputs come at once or after the
/// next call, an answer and a token count. A later rollout is sometimes a
/// subagent its parent spawned, or one forked from an earlier rollout that
/// begins with a copy of part of that rollout's history.
fn rollouts(choices: &mut Choices) -> (Vec<File>, Vec<RolloutView>) {
    let mut expected = Vec::<RolloutView>::new();
    let mut answer_positions = Vec::<Vec<usize>>::new();
    let count = 1 + choices.below(3);
    let mut written: Vec<(String, Vec<String>)> = Vec::new();
    for n in 0..count {
        let thread = format!("019a0000-0000-7000-8000-{:012}", n + 1);
        let at = |i: usize| {
            jiff::Timestamp::from_millisecond(START + (n * 100 + i) as i64 * 1_000)
                .expect("a time")
                .to_string()
        };
        let mut meta = json!({"id": thread, "source": "cli", "cli_version": "0.160.0",
            "cwd": choices.pick(DIRECTORIES)});
        // 0: its own thread; 1: spawned by an earlier one; 2: forked from
        // an earlier one with a copy of its history.
        let parent = if n > 0 { choices.below(3) } else { 0 };
        let mut copied = Vec::new();
        let mut model = RolloutView {
            session: format!("codex:{thread}"),
            ..Default::default()
        };
        let mut positions = Vec::new();
        if parent > 0 {
            let source = choices.below(n);
            // A copied prefix here has one physical origin.
            let source = if parent == 2 && !expected[source].inherited.is_empty() {
                0
            } else {
                source
            };
            let (from, lines) = &written[source];
            meta["source"] = json!({"subagent": {"thread_spawn": {
                "parent_thread_id": from, "depth": 1}}});
            meta["parent_thread_id"] = json!(from);
            meta["thread_source"] = json!("subagent");
            if parent == 2 {
                // The copy holds the source's records after its header, as
                // they were written.
                let take = 1 + choices.below(lines.len() - 1);
                copied = lines[1..=take].to_vec();
                model.inherited = expected[source]
                    .own
                    .iter()
                    .zip(&answer_positions[source])
                    .take_while(|(_, pos)| **pos <= take)
                    .map(|((id, _), _)| id.clone())
                    .collect();
                meta["forked_from_id"] = json!(from);
                meta["subagent_history_start_ordinal"] = json!(take + 2);
            }
        }
        let mut lines = vec![format!(
            "{}\n",
            json!({"timestamp": at(0), "ordinal": 1, "type": "session_meta", "payload": meta})
        )];
        lines.extend(copied);
        let mut records = vec![("turn_context", json!({"model": "gpt-6.1-sol"}))];
        let mut item = 0;
        let mut id = |kind: &str| {
            item += 1;
            format!("{kind}-{n}-{item}")
        };
        let mut total = 0u64;
        for _ in 0..1 + choices.below(4) {
            records.push((
                "response_item",
                json!({"type": "message", "id": id("u"), "role": "user",
                    "content": [{"type": "input_text", "text": choices.text()}]}),
            ));
            if choices.one_in(2) {
                records.push((
                    "response_item",
                    json!({"type": "reasoning", "id": id("r"),
                        "summary": [{"type": "summary_text", "text": choices.text()}]}),
                ));
            }
            let mut delayed = Vec::new();
            for _ in 0..choices.below(3) {
                let call = id("call");
                records.push((
                    "response_item",
                    json!({"type": "function_call", "id": id("f"), "call_id": call,
                        "name": "shell", "arguments": json!({"command": choices.pick(COMMANDS)}).to_string()}),
                ));
                let output = (
                    "response_item",
                    json!({"type": "function_call_output", "id": id("o"), "call_id": call,
                        "output": choices.text()}),
                );
                if choices.one_in(3) {
                    delayed.push(output);
                } else {
                    records.push(output);
                }
            }
            records.extend(delayed);
            let answer = id("a");
            let text = choices.text();
            positions.push(lines.len() + records.len());
            model.own.push((format!("codex:{answer}"), text.clone()));
            records.push((
                "response_item",
                json!({"type": "message", "id": answer, "role": "assistant",
                    "content": [{"type": "output_text", "text": text}]}),
            ));
            let last = (lines.len() + records.len()) as u64;
            total += last;
            model.usage.push((10 * last, last));
            records.push((
                "event_msg",
                json!({"type": "token_count", "rate_limits": null, "info": {
                    "total_token_usage": {"input_tokens": 10 * total, "cached_input_tokens": 0,
                        "output_tokens": total, "reasoning_output_tokens": 0,
                        "total_tokens": 11 * total},
                    "last_token_usage": {"input_tokens": 10 * last, "cached_input_tokens": 0,
                        "output_tokens": last, "reasoning_output_tokens": 0, "total_tokens": 11 * last}}}),
            ));
            if model.own.len() == 1 {
                model.kept.push(vec![format!("codex:{answer}")]);
                records.push(("compacted", json!({"replacement_history":[{"id":answer, "type":"message", "role":"assistant"}]})));
            }
        }
        expected.push(model);
        answer_positions.push(positions);
        for (kind, payload) in records {
            let i = lines.len();
            lines.push(format!(
                "{}\n",
                json!({"timestamp": at(i), "ordinal": i + 1, "type": kind, "payload": payload})
            ));
        }
        written.push((thread, lines));
    }
    let files = written
        .into_iter()
        .enumerate()
        .map(|(n, (thread, lines))| File {
            path: format!(
                ".codex/sessions/2026/03/0{}/rollout-2026-03-0{}T10-00-00-{thread}.jsonl",
                n + 1,
                n + 1
            )
            .into(),
            bytes: lines.concat().into_bytes(),
        })
        .collect();
    (files, expected)
}

/// A schedule for `files`. Each watched file is written whole or cut at up
/// to two bytes anywhere (half of them inside a multi-byte character, where
/// the file has one), the pieces of all files in any order that keeps each
/// file's pieces in order. A piece is written and stored; or written and
/// left for the next step; or half of it is written and the rest arrives
/// while the file's parse is under way; or its store is interrupted at a
/// commit; or its first parse fails once. After a piece comes sometimes a
/// restart, a rebuild, an older parser version, a new index built while the
/// piece is captured, the file cut back and written again, the file
/// written again as a new one, and, once it is complete, the file gone or
/// (a Codex rollout) replaced by its compressed form. An export is
/// imported at any point, sometimes with its parse interrupted after its
/// first delivery. The chunk is either larger than any file or small
/// enough that most files take several parts.
pub fn schedule(files: &[File]) -> impl Strategy<Value = Schedule> + use<> {
    let lens: Vec<usize> = files.iter().map(|f| f.bytes.len()).collect();
    let watched: Vec<bool> = files.iter().map(|f| !is_export(f)).collect();
    let rollout: Vec<bool> = files.iter().map(is_rollout).collect();
    let document: Vec<bool> = files
        .iter()
        .map(polylogue_testkit::schedule::is_document)
        .collect();
    let cuts = files
        .iter()
        .map(|file| {
            // A document is written whole: part of one is not its bytes.
            if is_export(file) || polylogue_testkit::schedule::is_document(file) {
                return Just(Vec::new()).boxed();
            }
            // The bytes that continue a character: a cut there splits it.
            let inside: Vec<usize> = (0..file.bytes.len())
                .filter(|&i| file.bytes[i] & 0xC0 == 0x80)
                .collect();
            let anywhere = (0..=file.bytes.len()).boxed();
            let cut = if inside.is_empty() {
                anywhere
            } else {
                prop_oneof![anywhere, prop::sample::select(inside)].boxed()
            };
            prop::collection::vec(cut, 0..=2).boxed()
        })
        .collect::<Vec<_>>();
    let exports = watched.iter().filter(|watched| !**watched).count();
    (
        cuts,
        prop_oneof![Just(polylogue_testkit::schedule::WHOLE_FILES), 128u64..2048],
        prop::collection::vec((any::<prop::sample::Index>(), any::<bool>()), exports),
        // Writes to a tool database, where the files include a rollout.
        prop::collection::vec(
            (any::<prop::sample::Index>(), 1u8..4),
            if rollout.contains(&true) { 0..3 } else { 0..1 },
        ),
    )
        .prop_flat_map(move |(cuts, chunk, imports, databases)| {
            let mut pieces = Vec::new();
            for (file, mut ends) in cuts.into_iter().enumerate() {
                if !watched[file] {
                    continue;
                }
                ends.push(lens[file]);
                ends.sort_unstable();
                ends.dedup();
                pieces.extend(ends.into_iter().map(|end| (file, end)));
            }
            let n = pieces.len();
            (
                Just(pieces).prop_shuffle(),
                prop::collection::vec((0u8..20, 0u8..19), n),
                Just(chunk),
                Just((imports, databases)),
                Just((
                    lens.clone(),
                    watched.clone(),
                    rollout.clone(),
                    document.clone(),
                )),
            )
        })
        .prop_map(
            |(shuffled, hows, chunk, (imports, databases), (lens, watched, rollout, document))| {
                // A shuffle may put a file's later piece before an earlier one;
                // the k-th write of a file takes its k-th end.
                let mut ends: Vec<Vec<usize>> = vec![Vec::new(); lens.len()];
                for (file, end) in &shuffled {
                    ends[*file].push(*end);
                }
                for list in &mut ends {
                    list.sort_unstable();
                }
                let mut taken = vec![0; ends.len()];
                let mut steps = Vec::new();
                for ((file, _), (how, after)) in shuffled.iter().zip(hows) {
                    let file = *file;
                    let end = ends[file][taken[file]];
                    let from = taken[file].checked_sub(1).map_or(0, |k| ends[file][k]);
                    taken[file] += 1;
                    let complete = end == lens[file];
                    // A document is only ever written whole and stored.
                    let (how, after) = if document[file] {
                        (0, if matches!(after, 13 | 14) { 0 } else { after })
                    } else {
                        (how, after)
                    };
                    let write = ScheduleStep::Write { file, end };
                    let half = ScheduleStep::Write {
                        file,
                        end: from + (end - from) / 2,
                    };
                    match how {
                        5 => steps.push(write),
                        6 | 7 => steps.extend([
                            ScheduleStep::Write {
                                file,
                                end: from + (end - from) / 2,
                            },
                            ScheduleStep::WriteDuringParse { file, end },
                        ]),
                        8..=10 => steps.extend([
                            write,
                            ScheduleStep::Interrupted {
                                at: match how {
                                    8 => Interruption::BeforeArchive,
                                    9 => Interruption::AfterArchive,
                                    _ => Interruption::Index,
                                },
                            },
                        ]),
                        11 => steps.extend([write, ScheduleStep::FailsOnce, ScheduleStep::Store]),
                        12 => steps.extend([half, ScheduleStep::GivesWay { file, end }]),
                        13 => steps.extend([
                            half,
                            ScheduleStep::TruncateDuringParse {
                                file,
                                end: from + (end - from) / 4,
                            },
                            write,
                            ScheduleStep::Store,
                        ]),
                        14 => steps.extend([
                            half,
                            ScheduleStep::RecreateDuringParse { file },
                            write,
                            ScheduleStep::Store,
                        ]),
                        15 => steps.extend([
                            half,
                            ScheduleStep::Store,
                            ScheduleStep::WriteDuringReparse { file, end },
                        ]),
                        16 => steps.extend([
                            half,
                            ScheduleStep::Store,
                            ScheduleStep::WriteDuringNewIndex { file, end },
                        ]),
                        17 => steps.extend([
                            half,
                            ScheduleStep::StopsDuringParse { file, end },
                            ScheduleStep::Store,
                        ]),
                        18 => steps.extend([write, ScheduleStep::Unreadable { file }]),
                        19 => steps.extend([
                            write,
                            ScheduleStep::Store,
                            ScheduleStep::NewIndexFailsOnce,
                        ]),
                        _ => steps.extend([write, ScheduleStep::Store]),
                    }
                    match after {
                        17 => steps.push(ScheduleStep::FutureTime { file }),
                        9 => steps.push(ScheduleStep::Restart),
                        10 => steps.push(ScheduleStep::Rebuild),
                        11 => steps.push(ScheduleStep::OlderParser),
                        12 => {
                            // The new index is built while the piece is
                            // captured and parsed.
                            if steps.last() == Some(&ScheduleStep::Store) {
                                steps.pop();
                            }
                            steps.push(ScheduleStep::NewIndex);
                        }
                        13 if end > 0 => steps.extend([
                            ScheduleStep::Truncate {
                                file,
                                end: from + (end - from) / 2,
                            },
                            ScheduleStep::Store,
                            write,
                            ScheduleStep::Store,
                        ]),
                        14 => steps.extend([ScheduleStep::Recreate { file }, ScheduleStep::Store]),
                        15 if complete => steps.push(ScheduleStep::Remove { file }),
                        16 if complete && rollout[file] => {
                            steps.push(ScheduleStep::Compress { file })
                        }
                        _ => {}
                    }
                }
                let exports = (0..lens.len()).filter(|file| !watched[*file]);
                for (file, (at, interrupted)) in exports.zip(imports) {
                    steps.insert(
                        at.index(steps.len() + 1),
                        ScheduleStep::Import { file, interrupted },
                    );
                }
                for (at, rows) in databases {
                    steps.insert(at.index(steps.len() + 1), ScheduleStep::Database { rows });
                }
                Schedule { chunk, steps }
            },
        )
}

/// Reads choices in order; past the end every choice is zero.
struct Choices {
    values: Vec<u8>,
    next: usize,
}

impl Choices {
    fn new(values: Vec<u8>) -> Self {
        Self { values, next: 0 }
    }

    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        let value = self.values.get(self.next).copied().unwrap_or(0);
        self.next += 1;
        value as usize % n.max(1)
    }

    /// True one time in `n`.
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == n - 1
    }

    fn pick<'a>(&mut self, list: &[&'a str]) -> &'a str {
        list[self.below(list.len())]
    }

    fn text(&mut self) -> String {
        let n = 1 + self.below(4);
        (0..n)
            .map(|_| self.pick(WORDS))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Names and times as an activity is built.
struct Builder<'c> {
    choices: &'c mut Choices,
    records: u32,
    calls: u32,
}

impl Builder<'_> {
    /// A record uuid. IDs are scrambled so their order is not file order.
    fn uuid(&mut self) -> String {
        self.records += 1;
        let scrambled = self.records.wrapping_mul(2_654_435_761);
        format!("{scrambled:08x}-0000-4000-8000-{:012x}", self.records)
    }

    fn call_id(&mut self) -> String {
        self.calls += 1;
        format!("toolu_{:04}", self.calls)
    }

    /// The next time of a session: the same as the last, later, or earlier.
    fn time(&mut self, last: &mut i64) -> i64 {
        *last += match self.choices.below(5) {
            0 | 1 => 0,
            2 => 1_000,
            3 => 90_000,
            _ => -30_000,
        };
        *last
    }
}

/// Where a session's next entries attach.
struct Ends {
    /// The last record of each earlier main entry, oldest first.
    main: Vec<String>,
    side: Option<String>,
    clock: i64,
}

fn build(choices: &mut Choices) -> Activity {
    let mut b = Builder {
        choices,
        records: 0,
        calls: 0,
    };
    let mut activity = Activity::default();
    let originals = 1 + b.choices.below(3);
    for n in 0..originals {
        let cwd = b.choices.pick(DIRECTORIES);
        let mut transcript = Transcript::new(&session_id(n), cwd);
        let mut ends = Ends {
            main: Vec::new(),
            side: None,
            clock: START + n as i64 * 3_600_000,
        };
        let turns = 1 + b.choices.below(4);
        for _ in 0..turns {
            turn(&mut b, &mut transcript, &mut ends);
        }
        activity.sessions.push(transcript);
    }
    let resumes = b.choices.below(3);
    for n in 0..resumes {
        let from = b.choices.below(activity.sessions.len());
        let source = activity.lines(from);
        // Whole entries, and none from the first sidechain entry on.
        let copyable = source
            .iter()
            .take_while(|line| !line.entry.sidechain)
            .count();
        if copyable == 0 {
            continue;
        }
        let lines = 1 + b.choices.below(copyable);
        let changeable: Vec<usize> = source[..lines]
            .iter()
            .enumerate()
            .filter(|(_, line)| line.change.is_none() && changeable(line.entry))
            .map(|(i, _)| i)
            .collect();
        let change = match b.choices.below(3) {
            1 if !changeable.is_empty() => Some(ChangeHow::Edited),
            2 if !changeable.is_empty() => Some(ChangeHow::CutShort),
            _ => None,
        }
        .map(|how| Change {
            line: changeable[b.choices.below(changeable.len())],
            how,
        });
        let last = source[lines - 1].entry;
        let clock = source[..lines]
            .iter()
            .map(|line| line.entry.at)
            .max()
            .unwrap_or(START);
        let cwd = activity.sessions[from].cwd.clone();
        let mut transcript = Transcript::new(&session_id(originals + n), &cwd);
        transcript.copy = Some(Copy {
            from,
            lines,
            change,
        });
        let mut ends = Ends {
            main: vec![last.last_record().to_owned()],
            side: None,
            clock: clock + 86_400_000,
        };
        let turns = 1 + b.choices.below(2);
        for _ in 0..turns {
            turn(&mut b, &mut transcript, &mut ends);
        }
        activity.sessions.push(transcript);
    }
    activity
}

fn session_id(n: usize) -> String {
    format!("5e551000-0000-4000-8000-{:012x}", n + 1)
}

/// A one-record response with a text part of at least two characters: what
/// a copy can catch in progress.
fn changeable(entry: &HarnessEntry) -> bool {
    match &entry.body {
        Body::Response { records, .. } => {
            records.len() == 1
                && records[0]
                    .parts
                    .iter()
                    .find_map(|part| match part {
                        ActivityPart::Text(text) => Some(text.chars().count() >= 2),
                        _ => None,
                    })
                    .unwrap_or(false)
        }
        _ => false,
    }
}

/// A prompt and what follows it: a response, perhaps split, perhaps with
/// calls whose results come next and a closing response. Sometimes the turn
/// is a sidechain, forks from an earlier entry, or follows a compaction.
fn turn(b: &mut Builder<'_>, transcript: &mut Transcript, ends: &mut Ends) {
    let sidechain = b.choices.one_in(5);
    let mut parent = if sidechain {
        ends.side.clone()
    } else if ends.main.len() >= 2 && b.choices.one_in(4) {
        // A fork: a reply to an entry that already has one.
        let n = b.choices.below(ends.main.len() - 1);
        Some(ends.main[n].clone())
    } else {
        ends.main.last().cloned()
    };
    let mut entry = |b: &mut Builder<'_>, parent: &mut Option<String>, uuid: String, body: Body| {
        let at = b.time(&mut ends.clock);
        let entry = HarnessEntry {
            uuid,
            parent: parent.clone(),
            at,
            sidechain,
            body,
        };
        *parent = Some(entry.last_record().to_owned());
        transcript.entries.push(entry);
    };
    if !sidechain && parent.is_some() && b.choices.one_in(6) {
        let boundary = b.uuid();
        let uuid = b.uuid();
        let summary = format!("Summary: {}", b.choices.text());
        entry(b, &mut parent, uuid, Body::Compaction { boundary, summary });
    }
    let uuid = b.uuid();
    let prompt = b.choices.text();
    entry(b, &mut parent, uuid, Body::Prompt(prompt));
    let (records, calls) = response(b, true);
    let uuid = records[0].uuid.clone();
    entry(
        b,
        &mut parent,
        uuid.clone(),
        Body::Response {
            key: format!("msg_{uuid}"),
            records,
        },
    );
    if !calls.is_empty() {
        let results: Vec<ToolResult> = calls
            .iter()
            .map(|call| {
                let output = b.choices.text();
                if b.choices.one_in(3) {
                    ToolResult::error(call, &output)
                } else {
                    ToolResult::ok(call, &output)
                }
            })
            .collect();
        if b.choices.one_in(2) {
            for result in results {
                let uuid = b.uuid();
                entry(b, &mut parent, uuid, Body::Results(vec![result]));
            }
        } else {
            let uuid = b.uuid();
            entry(b, &mut parent, uuid, Body::Results(results));
        }
        let (records, _) = response(b, false);
        let uuid = records[0].uuid.clone();
        entry(
            b,
            &mut parent,
            uuid.clone(),
            Body::Response {
                key: format!("msg_{uuid}"),
                records,
            },
        );
    }
    let last = parent.expect("a turn writes entries");
    if sidechain {
        ends.side = Some(last);
    } else {
        ends.main.push(last);
    }
}

/// A response's records and its call IDs: one to three records, each with
/// a part or two, calls only when `calls` allows them.
fn response(b: &mut Builder<'_>, calls: bool) -> (Vec<ResponseRecord>, Vec<String>) {
    let count = if b.choices.one_in(3) {
        2 + b.choices.below(2)
    } else {
        1
    };
    let mut ids = Vec::new();
    let records = (0..count)
        .map(|_| {
            let mut parts = Vec::new();
            if b.choices.one_in(4) {
                parts.push(ActivityPart::Thinking(b.choices.text()));
            }
            let kinds = 1 + b.choices.below(2);
            for _ in 0..kinds {
                if calls && b.choices.one_in(2) {
                    let id = b.call_id();
                    let command = b.choices.pick(COMMANDS);
                    parts.push(ActivityPart::call(&id, command));
                    ids.push(id);
                } else {
                    parts.push(ActivityPart::Text(b.choices.text()));
                }
            }
            ResponseRecord {
                uuid: b.uuid(),
                parts,
            }
        })
        .collect();
    (records, ids)
}

#[cfg(test)]
mod tests;
