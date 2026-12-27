//! Hook spool events as `polylogue internal hook` writes them: one
//! `<pid>.ndjson` per harness process under the state home's
//! `polylogue/hooks/`, a line per hook invocation naming the harness's own
//! session ID.
use super::{HOOK_SPOOL, Input, Origin, Out, Plan, Rng, Session, text};
use crate::bench::sample::Part;
use serde_json::json;

/// The events of one session, in order: a start, then prompts, tool calls
/// and stops in turn, and an end when there are at least two.
pub(super) fn write(
    plan: &Plan,
    origin: Origin,
    session: &Session,
    pids: &mut u64,
    out: &mut Out,
) -> Result<(), String> {
    if session.events == 0 || origin == Origin::ChatGpt {
        return Ok(());
    }
    *pids += 1;
    let pid = 100_000 + *pids;
    let mut rng = Rng::new(plan.seed, &format!("hooks/{}", session.native));
    let boot = rng.uuid('4');
    let cwd = "/home/op/work/hooks";
    let mut at_ms = session.start_ms;
    let mut lines = Vec::new();
    let cycle = ["UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"];
    for n in 0..session.events {
        let event = match n {
            0 => "SessionStart",
            n if n + 1 == session.events && n > 0 => "SessionEnd",
            n => cycle[((n - 1) % 4) as usize],
        };
        at_ms += 500 + rng.below(30_000) as i64;
        let mut payload =
            json!({"cwd": cwd, "hook_event_name": event, "session_id": session.native});
        match event {
            "SessionStart" => payload["source"] = json!("startup"),
            "UserPromptSubmit" => payload["prompt"] = json!(text::prose(&mut rng, 60)),
            "PreToolUse" | "PostToolUse" => {
                payload["tool_name"] = json!("Bash");
                payload["tool_input"] = json!({"command": text::command(&mut rng, 0)});
            }
            "SessionEnd" => payload["reason"] = json!("other"),
            _ => {}
        }
        let line = json!({
            "at_ns": format!("{}", i128::from(at_ms) * 1_000_000), "boot_id": boot,
            "harness_pid": pid, "harness_start": 600_000 + *pids, "provider": origin.name(),
            "session_id": session.native, "event": event, "event_id": rng.uuid('7'),
            "payload": payload,
        });
        lines.extend(line.to_string().as_bytes());
        lines.push(b'\n');
    }
    out.put(
        &format!("home/.local/state/polylogue/hooks/{pid}.ndjson"),
        &lines,
        false,
        Input {
            origin: HOOK_SPOOL,
            walked: HOOK_SPOOL,
            at_ms: session.start_ms,
            part: Part::Body,
        },
    )
}
