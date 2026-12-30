//! Codex rollouts as Codex writes them: `sessions/YYYY/MM/DD/
//! rollout-<time>-<thread>.jsonl`, or `.jsonl.zst` when compressed. Each
//! line is `{timestamp, type, payload}`: a `session_meta` header, a
//! `turn_context`, `response_item` messages, function calls and their
//! outputs (each one item), `event_msg` token counts after each response,
//! and `compacted` records.
use super::sequence::{Outcome, Step, Steps};
use super::{Component, Input, Kind, Origin, Out, Plan, Rng, Session, civil, text, timestamp};
use crate::bench::sample::Part;
use serde_json::{Value, json};

pub(super) fn write(plan: &Plan, component: &Component, out: &mut Out) -> Result<(), String> {
    let mean = plan.tool_output_mean[&Origin::Codex];
    let steps = plan.steps(Origin::Codex);
    for session in &component.sessions {
        let parent = session
            .parent
            .map(|p| component.sessions[p].native.as_str());
        let mut rng = Rng::new(plan.seed, &format!("codex/{}", session.native));
        let (bytes, unanswered) = rollout(&mut rng, session, parent, mean, steps);
        out.unanswered(Origin::Codex, unanswered);
        let compress = rng.unit() < plan.codex_zstd;
        let ((y, mo, d), h, mi, s, _) = civil(session.start_ms);
        let rel = format!(
            "home/.codex/sessions/{y:04}/{mo:02}/{d:02}/rollout-{y:04}-{mo:02}-{d:02}T{h:02}-{mi:02}-{s:02}-{}.jsonl{}",
            session.native,
            if compress { ".zst" } else { "" }
        );
        out.put(
            &rel,
            &bytes,
            compress,
            Input {
                origin: Origin::Codex.name(),
                walked: if compress {
                    "codex-compressed"
                } else {
                    "codex"
                },
                at_ms: session.start_ms,
                part: Part::Body,
            },
        )?;
    }
    Ok(())
}

/// A thread's rollout and how many of its calls it leaves unanswered.
fn rollout(
    rng: &mut Rng,
    s: &Session,
    parent: Option<&str>,
    mean: u64,
    draws: Steps<'_>,
) -> (Vec<u8>, u64) {
    let mut lines = Vec::new();
    let mut at = s.start_ms;
    let mut line = |at: i64, ty: &str, payload: Value| {
        lines.extend(
            json!({"timestamp": timestamp(at), "type": ty, "payload": payload})
                .to_string()
                .as_bytes(),
        );
        lines.push(b'\n');
    };
    let mut meta = json!({
        "id": s.native, "timestamp": timestamp(at), "cwd": "/home/op/work/codex",
        "originator": "codex-tui", "cli_version": "0.162.1", "source": "cli",
        "model_provider": "openai", "base_instructions": {"text": "You are a coding agent."},
    });
    match (s.kind, parent) {
        (Kind::Fork, Some(parent)) => meta["forked_from_id"] = json!(parent),
        (Kind::Spawn, Some(parent)) => {
            meta["thread_source"] = json!("subagent");
            meta["parent_thread_id"] = json!(parent);
        }
        _ => {}
    }
    line(at, "session_meta", meta);
    line(
        at,
        "turn_context",
        json!({"cwd": "/home/op/work/codex", "model": "gpt-6.1-sol"}),
    );
    let texts = s.messages - 2 * s.tool_calls;
    let steps = draws.order(rng, texts, s.tool_calls, s.compactions);
    let spoken: Vec<Step> = steps
        .iter()
        .copied()
        .filter(|step| matches!(step, Step::Prompt | Step::Response))
        .collect();
    let mut sizes = draws.texts(rng, s.text_bytes, &spoken).into_iter();
    let (mut input_tokens, mut output_tokens) = (0u64, 0u64);
    let mut unanswered = 0;
    for step in steps {
        at += draws.gap(rng, step, 60_000);
        match step {
            Step::Prompt | Step::Response => {
                let words = text::prose(rng, sizes.next().unwrap_or(0) as usize);
                let id = format!("msg_{}", rng.hex(24));
                if step == Step::Prompt {
                    input_tokens += words.len() as u64 / 4 + 1;
                    line(
                        at,
                        "response_item",
                        json!({"type": "message", "id": id, "role": "user",
                        "content": [{"type": "input_text", "text": words}]}),
                    );
                } else {
                    let tokens = words.len() as u64 / 4 + 1;
                    output_tokens += tokens;
                    line(
                        at,
                        "response_item",
                        json!({"type": "message", "id": id, "role": "assistant",
                        "content": [{"type": "output_text", "text": words}]}),
                    );
                    let counts = |input: u64, output: u64| {
                        json!({"input_tokens": input,
                        "cached_input_tokens": 0, "output_tokens": output,
                        "reasoning_output_tokens": 0, "total_tokens": input + output})
                    };
                    line(
                        at,
                        "event_msg",
                        json!({"type": "token_count", "rate_limits": null,
                        "info": {"total_token_usage": counts(input_tokens, output_tokens),
                                 "last_token_usage": counts(input_tokens, tokens)}}),
                    );
                }
            }
            Step::Call => {
                let call = format!("call_{}", rng.hex(24));
                let bytes = draws.command_bytes(rng);
                let arguments = json!({"cmd": text::command(rng, bytes)}).to_string();
                line(
                    at,
                    "response_item",
                    json!({"type": "function_call", "id": format!("fc_{}", rng.hex(24)),
                    "name": "exec_command", "arguments": arguments, "call_id": call}),
                );
                at += draws.duration(rng, 1_000);
                let size = draws.output_bytes(rng, mean);
                // The lines Codex puts before a command's output.
                let head = match draws.outcome(rng) {
                    Outcome::Unanswered => {
                        unanswered += 1;
                        continue;
                    }
                    Outcome::Unstated => "",
                    Outcome::Ok => "Process exited with code 0\nOutput:\n",
                    Outcome::Error => "Process exited with code 1\nOutput:\n",
                };
                let output = format!(
                    "{head}{}",
                    text::prose(rng, size.saturating_sub(head.len()))
                );
                input_tokens += output.len() as u64 / 4 + 1;
                line(
                    at,
                    "response_item",
                    json!({"type": "function_call_output", "call_id": call,
                    "output": output}),
                );
            }
            Step::Compaction => {
                let summary = text::prose(rng, 200);
                line(at, "compacted", json!({"message": summary}));
            }
        }
    }
    (lines, unanswered)
}
