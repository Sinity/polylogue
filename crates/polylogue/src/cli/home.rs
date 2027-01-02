//! Bare invocation on a terminal. The status snapshot supplies attention
//! and coverage. Only the displayed session page owns terminal row numbers.
use super::run_line;
use crate::client::Address;
use crate::protocol::{
    line::LineAnswer,
    query::Rows,
    status::{Answer, RunningSessions, SourceWalks},
};
use command_surface::{Deadline, LatencyClass, RunnableRequest};
use polylogue_model::live::LiveState;
use polylogue_render::{commands::shell_line, cut, terminal::inline};
use serde_json::json;
use std::process::ExitCode;
use std::time::Instant;

pub(crate) fn run(client: &crate::config::Client) -> ExitCode {
    let started = Instant::now();
    crate::row_numbers::invalidate(&client.paths, &client.archive);
    let daemon = Address::of(&client.paths, &client.archive);
    let status = RunnableRequest::new(
        "status",
        json!({}),
        polylogue_store::user_writes::new_request_id(),
    );
    let reply = run_line::call(&daemon, &status).unwrap_or_else(command_surface::Answer::error);
    if reply.is_error() {
        return super::fail_answer(
            client.output,
            false,
            &reply.with_note(shell_line(["help", "daemon"])),
        );
    }
    let status = match super::status_answer(&reply) {
        Ok(status) => status,
        Err(error) => {
            return super::fail_with(
                client.output,
                false,
                &crate::protocol::protocol_mismatch("status", error),
                &[],
            );
        }
    };
    let recent = recent(&daemon, started);
    let text = render(
        &status,
        recent.as_ref().map_err(String::as_str),
        run_line::terminal_width(),
        client.clock.now().as_millisecond(),
    );
    print!("{text}");
    if let Ok(rows) = recent {
        run_line::remember(client, "sessions", &rows);
    }
    ExitCode::from(reply.exit_code())
}

/// Spend only what is left of the status deadline. A busy index should
/// never make opening the terminal wait for a normal search timeout.
fn recent(daemon: &Address, started: Instant) -> Result<Rows, String> {
    let budget = crate::commands::deadlines()
        .get(LatencyClass::Status)
        .expect("status has a deadline");
    let remaining = budget.saturating_sub(started.elapsed()).as_millis() as u64;
    if remaining == 0 {
        return Err("status used the available time".into());
    }
    let mut request = RunnableRequest::new(
        "rows",
        json!({"selection":"sessions", "page_size":4}),
        polylogue_store::user_writes::new_request_id(),
    );
    request.deadline = Deadline::Milliseconds(remaining);
    let answer =
        crate::client::call(&daemon.socket, &request).map_err(|error| error.to_string())?;
    let LineAnswer::Listing(list) = run_line::decoded(&answer).map_err(|error| error.message)?
    else {
        return Err("expected a session listing".into());
    };
    let mut rows = list.into_rows().map_err(|error| error.message)?;
    if let command_surface::Outcome::Degraded { missing, .. } = &answer.outcome
        && rows.incomplete.is_empty()
    {
        rows.incomplete.clone_from(missing);
    }
    if rows.references.as_ref().map_or(0, Vec::len) != rows.rows.len() {
        return Err("missing session references".into());
    }
    Ok(rows)
}

fn capture(status: &Answer) -> Option<String> {
    use polylogue_model::capture::Accessibility;
    let Some(source) = &status.sources else {
        return Some("Live capture unknown".into());
    };
    if !source.watching {
        return Some("Live capture off".into());
    }
    match &source.walks {
        SourceWalks::NotObserved => Some("Live capture awaiting its first check".into()),
        SourceWalks::Unavailable { error } => Some(format!("Source checks unavailable · {error}")),
        SourceWalks::Observed { machines } => {
            machines.iter().flat_map(|m| &m.roots).find_map(|root| {
                let state = match root.status {
                    Accessibility::Unavailable => "unavailable",
                    Accessibility::Incomplete => "incomplete",
                    _ if root.error.is_some() => "watch error",
                    _ => return None,
                };
                Some(format!("Source {state} · {}", root.path))
            })
        }
    }
}

pub(super) fn render(
    status: &Answer,
    recent: Result<&Rows, &str>,
    width: usize,
    now: i64,
) -> String {
    let mut lines = Vec::new();
    let mut line = |text: String| lines.push(cut(&inline(&text), width, true));
    line(format!("polylogue   {}", status.headline.in_a_line()));
    if let Some(message) = capture(status) {
        line(message);
    }
    if let Some(reason) = &status.writes_held {
        line(format!("Write restriction · {reason}"));
    }
    if let Some(message) = &status.pending_writes.codex_unreachable {
        line(format!("Codex unavailable · {message}"));
    }
    let empty = status.caught_up
        && recent.is_ok_and(|rows| {
            rows.rows.is_empty() && rows.incomplete.is_empty() && rows.next.is_none()
        });
    let mut waiting = false;
    match &status.running {
        Some(
            running @ RunningSessions::Measured {
                sessions,
                waiting: count,
            },
        ) if !sessions.is_empty() => {
            line(running.line(now));
            waiting = *count > 0;
            let attention = sessions.iter().filter_map(|session| {
                let need = if session.state == LiveState::Waiting {
                    format!(
                        "Needs {}",
                        session.waiting_on.map_or("input", |on| on.as_str())
                    )
                } else {
                    format!("Stalled · {}", session.stall?.as_str().replace('_', " "))
                };
                Some(format!("  {need} · {}", session.session))
            });
            attention.take(2).for_each(&mut line);
        }
        Some(RunningSessions::Unavailable { .. }) | None => {
            line("Live sessions unavailable".into())
        }
        _ => {}
    }
    line(String::new());
    match recent {
        Err(reason) => line(format!("Recent conversations unavailable · {reason}")),
        Ok(rows) => {
            if let Some(reason) = rows.incomplete.first() {
                line(format!("Partial results · {reason}"));
            }
            if rows.rows.is_empty() {
                line(if empty {
                    "No visible conversations yet".into()
                } else {
                    "No conversations available yet · indexing may still be in progress".into()
                });
            } else {
                line("Recent conversations · last activity".into());
            }
            for (i, row) in rows.rows.iter().enumerate() {
                let field = |key: &str| {
                    row.get(key)
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                };
                let when = field("last_active")
                    .and_then(|at| at.get(..10))
                    .unwrap_or("undated");
                let title = field("title").or_else(|| field("id")).unwrap_or("Untitled");
                let project = field("repo").or_else(|| field("origin")).unwrap_or("");
                let context = if width >= 55 {
                    format!("{}  ", cut(&inline(project), 16, true))
                } else {
                    String::new()
                };
                line(format!("  @{}  {when:<10}  {context}{title}", i + 1));
            }
        }
    }
    // Preserve complete commands even on narrow terminals and when the
    // selected archive is a long path. Only descriptive text may be cut.
    lines.push(String::new());
    let mut action = |label: &str, words: &[&str]| {
        lines.push(format!("{label:<8}{}", inline(&shell_line(words))));
    };
    if status.writes_held.is_some() {
        action("Why", &["help", "accept-writes"]);
    }
    if waiting {
        action("Review", &["waiting", "pick", "read"]);
    }
    if recent.is_ok_and(|rows| !rows.rows.is_empty()) {
        action("Open", &["@1", "read"]);
    }
    if empty {
        action("Import", &["help", "import"]);
    } else {
        action("Browse", &["sessions", "pick", "read"]);
    }
    action("Health", &["status", "--details"]);
    lines.push(String::new());
    lines.join("\n")
}
