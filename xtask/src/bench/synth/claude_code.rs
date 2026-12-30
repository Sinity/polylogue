//! Claude Code sessions written through the testkit's [`Activity`] encoder:
//! one file per session under `.claude/projects/<project>/`, a resume
//! beginning with a copy of its parent's file, and a subagent in
//! `<parent>/subagents/agent-<id>.jsonl` with the `.meta.json` that names
//! the call that started it.
use super::sequence::{Outcome, Step};
use super::{Component, Input, Kind, Origin, Out, Plan, Rng, Session, text};
use crate::bench::sample::Part;
use polylogue_testkit::activity::{ActivityPart, Body, ResponseRecord, ToolResult};
use polylogue_testkit::{Activity, Transcript};
use serde_json::json;
use std::collections::BTreeMap;

/// The origin Claude Code's side files, such as a subagent's
/// `.meta.json`, are walked and indexed under.
const SIDE_FILES: &str = "claude-code-side";

const PROJECTS: &[&str] = &[
    "atlas", "beacon", "cinder", "delta", "ember", "fjord", "grove", "heron", "iris", "juniper",
    "kestrel", "lumen",
];

pub(super) fn write(plan: &Plan, component: &Component, out: &mut Out) -> Result<(), String> {
    let mut rng = Rng::new(
        plan.seed,
        &format!("claude-code/{}", component.sessions[0].native),
    );
    let cwd = format!(
        "/home/op/work/{}",
        PROJECTS[rng.below(PROJECTS.len() as u64) as usize]
    );
    let mean = plan.tool_output_mean[&Origin::ClaudeCode];
    let mut activity = Activity::default();
    let mut calls: Vec<Vec<String>> = Vec::new();
    for session in &component.sessions {
        let (transcript, ids, unanswered) = transcript(plan, &activity, session, &cwd, mean);
        out.unanswered(Origin::ClaudeCode, unanswered);
        activity.sessions.push(transcript);
        calls.push(ids);
    }
    let project = cwd.replace('/', "-");
    let mut spawned: BTreeMap<usize, usize> = BTreeMap::new();
    for (file, session) in activity
        .claude_code_files()
        .into_iter()
        .zip(&component.sessions)
    {
        let input = |s: &Session| Input {
            origin: Origin::ClaudeCode.name(),
            walked: Origin::ClaudeCode.name(),
            at_ms: s.start_ms,
            part: Part::Body,
        };
        if session.kind != Kind::Subagent {
            let rel = format!("home/{}", file.path.display());
            out.put(&rel, &file.bytes, false, input(session))?;
            continue;
        }
        let parent_index = session.parent.expect("a subagent has a parent");
        let parent = &component.sessions[parent_index];
        let dir = format!(
            "home/.claude/projects/{project}/{}/subagents",
            parent.native
        );
        out.put(
            &format!("{dir}/{}.jsonl", session.native),
            &file.bytes,
            false,
            input(session),
        )?;
        // The spawn link names the parent's call; a parent without calls
        // still states one, as a call outside the transcript would.
        let ordinal = spawned.entry(parent_index).or_default();
        let call = match calls[parent_index].as_slice() {
            [] => format!("toolu_spawn_{}", &session.native[6..]),
            ids => ids[*ordinal % ids.len()].clone(),
        };
        *ordinal += 1;
        let meta = json!({"agentType": "general-purpose", "description": "Survey the module",
                          "toolUseId": call});
        out.put(
            &format!("{dir}/{}.meta.json", session.native),
            meta.to_string().as_bytes(),
            false,
            Input {
                origin: SIDE_FILES,
                walked: SIDE_FILES,
                ..input(session)
            },
        )?;
    }
    Ok(())
}

/// A session's transcript, the IDs of its calls, and how many of its calling
/// steps no message answers.
fn transcript(
    plan: &Plan,
    activity: &Activity,
    s: &Session,
    cwd: &str,
    mean: u64,
) -> (Transcript, Vec<String>, u64) {
    let mut rng = Rng::new(plan.seed, &format!("claude-code/text/{}", s.native));
    let (mut transcript, mut parent) = match (s.kind, s.parent) {
        (Kind::Resume, Some(from)) => {
            let copied = activity.lines(from);
            let last = copied.last().map(|l| l.entry.last_record().to_owned());
            (
                Transcript::resuming(&s.native, cwd, from, copied.len()),
                last,
            )
        }
        _ => (Transcript::new(&s.native, cwd), None),
    };
    let sidechain = s.kind == Kind::Subagent;
    let draws = plan.steps(Origin::ClaudeCode);
    let rounds = draws.calling(s.tool_calls, (s.messages - 1 - s.compactions) / 2);
    let texts = s.messages - s.compactions - 2 * rounds;
    let steps = draws.order(&mut rng, texts, rounds, s.compactions);
    // Each round has one call, the rest go to rounds at random.
    let mut per_round = vec![1u64; rounds as usize];
    for _ in rounds..s.tool_calls {
        per_round[rng.below(rounds) as usize] += 1;
    }
    let mut texts = draws.texts(&mut rng, s.text_bytes, &steps).into_iter();
    let mut text = |rng: &mut Rng| text::prose(rng, texts.next().unwrap_or(0) as usize);
    let mut at = s.start_ms;
    let uuid = |rng: &mut Rng| rng.uuid('4');
    let mut call_ids = Vec::new();
    let mut unanswered = 0;
    let mut rounds = per_round.into_iter();
    for step in steps {
        let id = uuid(&mut rng);
        at += draws.gap(&mut rng, step, 88_000);
        let body = match step {
            Step::Prompt => Body::Prompt(text(&mut rng)),
            Step::Response => {
                let words = text(&mut rng);
                Body::Response {
                    key: format!("msg_{}", rng.hex(24)),
                    records: vec![response_record(&mut rng, &id, words, Vec::new())],
                }
            }
            Step::Compaction => Body::Compaction {
                boundary: uuid(&mut rng),
                summary: text(&mut rng),
            },
            Step::Call => {
                let calls: Vec<String> = (0..rounds.next().unwrap_or(1))
                    .map(|_| format!("toolu_{}", rng.hex(24)))
                    .collect();
                let parts = calls
                    .iter()
                    .map(|c| {
                        let action = draws.action(&mut rng);
                        let bytes = draws.input_bytes(&mut rng);
                        match text::tool(&mut rng, action, bytes) {
                            Some((name, input)) => ActivityPart::Tool {
                                id: c.clone(),
                                name: name.into(),
                                input,
                            },
                            // Bash stores the command twice, in the input and as a separate field.
                            None => ActivityPart::call(
                                c,
                                &text::command(&mut rng, bytes.saturating_sub(160) / 2),
                            ),
                        }
                    })
                    .collect();
                let words = text(&mut rng);
                let response = Body::Response {
                    key: format!("msg_{}", rng.hex(24)),
                    records: vec![response_record(&mut rng, &id, words, parts)],
                };
                let entry = transcript.push(&id, parent.as_deref(), at, response);
                entry.sidechain = sidechain;
                parent = Some(entry.last_record().to_owned());
                at += draws.duration(&mut rng, 88_000);
                let results: Vec<ToolResult> = calls
                    .iter()
                    .filter_map(|c| {
                        let size = draws.output_bytes(&mut rng, mean);
                        let output = text::prose(&mut rng, size);
                        match draws.outcome(&mut rng) {
                            Outcome::Unanswered => None,
                            Outcome::Error => Some(ToolResult::error(c, &output)),
                            Outcome::Unstated if rng.below(20) == 0 => {
                                Some(ToolResult::error(c, &output))
                            }
                            Outcome::Ok | Outcome::Unstated => Some(ToolResult::ok(c, &output)),
                        }
                    })
                    .collect();
                call_ids.extend(calls);
                if results.is_empty() {
                    unanswered += 1;
                    continue;
                }
                let id = uuid(&mut rng);
                let entry = transcript.push(&id, parent.as_deref(), at, Body::Results(results));
                entry.sidechain = sidechain;
                parent = Some(entry.last_record().to_owned());
                continue;
            }
        };
        let entry = transcript.push(&id, parent.as_deref(), at, body);
        entry.sidechain = sidechain;
        parent = Some(entry.last_record().to_owned());
    }
    (transcript, call_ids, unanswered)
}

/// One record of a response: its text, split off as thinking in some
/// responses, then its calls.
fn response_record(
    rng: &mut Rng,
    uuid: &str,
    words: String,
    calls: Vec<ActivityPart>,
) -> ResponseRecord {
    let mut parts = Vec::new();
    if words.len() > 40 && rng.below(10) < 4 {
        let cut = words.len() * 3 / 10;
        parts.push(ActivityPart::Thinking(words[..cut].to_owned()));
        parts.push(ActivityPart::Text(words[cut..].to_owned()));
    } else if !words.is_empty() || calls.is_empty() {
        parts.push(ActivityPart::Text(words));
    }
    parts.extend(calls);
    ResponseRecord {
        uuid: uuid.to_owned(),
        parts,
    }
}
