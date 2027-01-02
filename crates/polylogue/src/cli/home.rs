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
use polylogue_render::{commands::shell_line, results::wrap_text, terminal::inline};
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
        run_line::remember(client, &rows.read_as, &rows, &[]);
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
        json!(crate::protocol::line::Rows::recent(4)),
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
    // Titles are compacted by Conversation. Faults often end with the
    // actionable reason after a long path, so keep the entire diagnostic.
    let mut line = |text: String| {
        let safe = inline(&text);
        lines.extend(wrap_text(&safe, width).into_iter().map(str::to_owned));
    };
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
        && status
            .store
            .as_ref()
            .is_some_and(|s| s.figures.sessions_physical == 0)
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
                } else if status.caught_up {
                    "No results for Recent".into()
                } else {
                    "No results yet · indexing may still be in progress".into()
                });
            } else {
                let sessions = rows.unit == "sessions"
                    && rows.shape == polylogue_query::Shape::Rows
                    && rows.references.is_some()
                    && rows.rows.iter().all(|row| row.contains_key("title"));
                line(
                    if sessions {
                        "Recent conversations"
                    } else {
                        "Recent"
                    }
                    .into(),
                );
                let mut text = Vec::new();
                polylogue_render::results::listing(&json!(rows), false, Some(width), &mut text)
                    .expect("writing to a byte vector");
                for part in String::from_utf8_lossy(&text).lines() {
                    line(part.to_owned());
                }
            }
        }
    }
    // Preserve complete commands even on narrow terminals and when the
    // selected archive is a long path. Let the terminal soft-wrap them.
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
    if recent.is_ok_and(|rows| rows.references.as_ref().is_some_and(|ids| !ids.is_empty())) {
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
