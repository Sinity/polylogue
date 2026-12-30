//! TraceLab stores a model response, its preceding prompts and its tools
//! together in one round. The public format omits the contents of all three.
use super::{
    Input, Origin, Out, Part, Plan, Rng,
    sequence::{Outcome, Step},
    timestamp,
};
use serde_json::json;
use std::io::{BufWriter, Write};

pub(super) fn write(plan: &Plan, out: &mut Out) -> Result<(), String> {
    let origin = Origin::TraceLab;
    let sessions = plan
        .components
        .iter()
        .filter(|c| c.origin == origin)
        .flat_map(|c| &c.sessions);
    let Some(at_ms) = sessions.clone().map(|s| s.start_ms).max() else {
        return Ok(());
    };
    let rel = "exports/tracelab.jsonl";
    let failed = |e: std::io::Error| format!("{rel}: {e}");
    let mut file = BufWriter::new(std::fs::File::create(out.path(rel)?).map_err(failed)?);
    let draws = plan.steps(origin);
    let mut logical = 0;
    for s in sessions {
        let mut rng = Rng::new(plan.seed, &format!("tracelab/{}", s.native));
        let calling = draws.calling(s.tool_calls, s.messages - s.tool_calls - 1);
        let mut counts = vec![1u64; calling as usize];
        for _ in calling..s.tool_calls {
            counts[rng.below(calling) as usize] += 1;
        }
        let mut counts = counts.into_iter();
        let texts = s.messages - s.tool_calls - calling;
        let mut order = draws.order(&mut rng, texts, calling, 0);
        // Every round needs an assistant. Keep the last call if there is
        // one and put trailing prompts before it. A lone prompt becomes a response.
        if let Some(last) = order.iter().rposition(|step| *step != Step::Prompt) {
            order[last..].rotate_left(1);
        } else {
            *order.last_mut().unwrap() = Step::Response;
        }
        // Omitted prose is not indexed as text, but a reasoning event
        // leaves a thinking block. Draw where those markers belong.
        let answers = order
            .iter()
            .copied()
            .filter(|s| *s != Step::Prompt)
            .collect::<Vec<_>>();
        let mut reasoning = draws.texts(&mut rng, s.text_bytes, &answers).into_iter();
        let mut at = s.start_ms;
        let mut events = Vec::new();
        for step in order {
            at += draws.gap(&mut rng, step, 88_000);
            if step != Step::Prompt && reasoning.next().unwrap() > 0 {
                events.push(json!({"event_type":"reasoning","timestamp":timestamp(at)}));
            }
            let mut tools = Vec::new();
            match step {
                Step::Prompt => {
                    events.push(json!({"event_type": "user_message", "timestamp": timestamp(at)}));
                    continue;
                }
                Step::Response => {
                    events.push(json!({"event_type":"text","timestamp":timestamp(at)}))
                }
                Step::Compaction => unreachable!("TraceLab has no compactions"),
                Step::Call => {
                    let started = timestamp(at);
                    for i in 0..counts.next().unwrap() {
                        events.push(
                            json!({"event_type":"tool_call","timestamp":started,"tool_index":i}),
                        );
                        let name = match draws.action(&mut rng) {
                            "shell" => "Bash",
                            "file_read" => "Read",
                            "file_write" => "Write",
                            "file_edit" => "Edit",
                            "search" => "Grep",
                            "web" => "WebFetch",
                            "code" => "code_execution",
                            "subagent" => "Agent",
                            "mcp" => "mcp__test__tool",
                            _ => "Other",
                        };
                        let mut tool = json!({"tool_index":i,"tool_call_id":format!("call_{}", rng.hex(24)),"tool_name":name});
                        if name == "Bash" {
                            let bytes = draws.command_bytes(&mut rng);
                            if bytes > 0 {
                                tool["command_skeleton"] =
                                    json!(super::text::command(&mut rng, bytes));
                            }
                        }
                        let outcome = draws.outcome(&mut rng);
                        if outcome == Outcome::Unanswered {
                            out.unanswered(origin, 1);
                        } else {
                            at += draws.duration(&mut rng, 20_000);
                            tool["result_at"] = json!(timestamp(at));
                            tool["is_error"] = json!(outcome == Outcome::Error);
                        }
                        tools.push(tool);
                    }
                }
            }
            let round = json!({"session_id":s.native,"round_id":rng.uuid('4'), "timing_events":events, "tools":tools});
            let mut line = serde_json::to_vec(&round).map_err(|e| e.to_string())?;
            line.push(b'\n');
            out.take(line.len() as u64)?;
            logical += line.len() as u64;
            file.write_all(&line).map_err(failed)?;
            events.clear();
        }
    }
    file.flush().map_err(failed)?;
    out.record(
        rel,
        logical,
        false,
        Input {
            origin: origin.name(),
            walked: origin.name(),
            at_ms,
            part: Part::Export,
        },
    )
}
