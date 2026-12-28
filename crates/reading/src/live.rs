//! The live view of a session (`read --view live`): its state, what it
//! waits on, its open call, task and peers, and its process tree, the
//! harness first with each child's command, times and tool call.
use crate::Error;
use polylogue_model::Timestamp;
use polylogue_model::live::LiveState;
use polylogue_model::read::{Card, LiveCard, Process, RunningCall, ValueState};
use polylogue_store::{LiveDetail, ProcessRow, Reader};

#[cfg(test)]
mod tests;

/// The live card of `session` at `now`.
pub(super) fn card(
    reader: &Reader<'_>,
    session: &polylogue_model::SessionId,
    now: Timestamp,
) -> Result<Card, Error> {
    let detail = reader
        .live_detail(&session.to_string(), now.unix_ms())?
        .ok_or_else(|| Error::not_found(format!("no session {session}")))?;
    let mut card = observed(&detail, now);
    if card.state == LiveState::Ended && detail.facts.ended_at.is_some() {
        card.ended_because = reader
            .latest_session_event(session, "registry_hosted_ended")?
            .and_then(|event| event.data.get("detail")?.as_str().map(str::to_owned));
    }
    Ok(Card::Live(Box::new(card)))
}

fn known_or(value: Option<String>, reason: &str) -> ValueState<String> {
    value.map_or_else(
        || ValueState::Unknown {
            reason: Some(reason.into()),
        },
        ValueState::known,
    )
}

fn instant(ms: Option<i64>) -> Option<Timestamp> {
    ms.and_then(Timestamp::from_unix_ms)
}

/// A session's live detail as its card.
pub(crate) fn observed(detail: &LiveDetail, now: Timestamp) -> LiveCard {
    let (view, facts) = (&detail.view, &detail.facts);
    LiveCard {
        at: now,
        state: view.state,
        since: instant(view.since),
        process_alive: view.process_alive,
        process_gone_at: instant(facts.root_gone_at),
        ended_because: None,
        harness_says: facts.harness_status.as_ref().map(|said| said.word.clone()),
        waiting_on: view.waiting_on,
        stall: view.stall,
        call: facts.open_call.as_ref().map(|call| RunningCall {
            tool: call.tool.clone(),
            since: instant(Some(call.at)),
        }),
        task: known_or(facts.task.clone(), "no stated task"),
        peers: detail.peers.clone(),
        processes: detail.processes.iter().map(process).collect(),
    }
}

fn process(p: &ProcessRow) -> Process {
    Process {
        role: p.role.clone(),
        pid: p.pid,
        parent: p.parent_pid,
        command: match p.argv.as_deref() {
            Some(args) if !args.is_empty() => ValueState::known(args.join(" ")),
            _ => known_or(p.comm.clone(), "no command recorded"),
        },
        started_at: instant(p.started_at),
        ended_at: instant(p.ended_at),
        // Only an exit the watcher saw is an end.
        exit_seen: p.ended_at.is_some()
            && !matches!(
                p.ended_by.as_deref(),
                Some("harness_exited" | "session_ended")
            ),
        tool_call: p.tool_call.clone(),
        cwd: p.cwd.clone(),
        used: match &p.used {
            Ok(used) => ValueState::known(used.clone()),
            Err(reason) => ValueState::Unavailable {
                reason: reason.clone(),
            },
        },
    }
}
