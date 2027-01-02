//! The brief of a session, its takeover, and the index of several sessions
//! named together.

use super::directory::{FAILED_CALLS, failed_calls, prompt_item};
use super::fit::{Fitter, Item, Quote};
use super::notes::{day, note_item, operator_notes, unjudged_other_annotations};
use super::{BriefContext, PreparedBrief, delivered, first_line};
use polylogue_model::annotation::AnnotationKind;
use polylogue_model::user::LeftOut;
use polylogue_model::{DeliveryEvent, Reference, SessionId, Timestamp};
use polylogue_render::commands::shell_line;
use polylogue_render::terminal::escape;
use polylogue_store::StoreError;
use polylogue_store::selection::ProviderPage;
use std::fmt::Write as _;

/// One line per session: last activity, title, reference, then harness,
/// directory and live state.
pub(super) fn index(
    brief: &BriefContext<'_, '_>,
    sessions: &[SessionId],
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader,
        delivery_id,
        context,
        ..
    } = *brief;
    let zone = context.clock.day.zone();
    let now = context.clock.now.as_millisecond();
    let mut items = Vec::with_capacity(sessions.len());
    for session in sessions {
        reader.check()?;
        let id = session.to_string();
        let line = match reader.session_header(session)? {
            None => missing_session(session),
            Some((found, title)) => {
                let live = reader.live_state(&id, now)?;
                let last = live
                    .as_ref()
                    .and_then(|live| live.last_active_at)
                    .and_then(Timestamp::from_unix_ms);
                format!(
                    "{}  {}  session:{id}  {}, {}, {}",
                    day(last, zone),
                    title.as_deref().unwrap_or("untitled"),
                    session.origin(),
                    found.cwd.last().map_or("directory unknown", String::as_str),
                    live.map_or("state unknown", |live| live.view.state.as_str()),
                )
            }
        };
        items.push(Item::new(line, vec![format!("session:{id}")]));
    }
    let mut fit = Fitter::new(
        budget,
        format!(
            "{}Polylogue index of {} sessions named together{}\n",
            first_line("session index", delivery_id),
            sessions.len(),
            delivered(delivery_id)
        ),
    );
    fit.section(
        &format!(
            "Last activity (in {}), title, session, harness, directory, live state now:",
            context.clock.day.zone_name()
        ),
        items,
        "sessions",
        &shell_line(["REF", "brief"]),
    );
    fit.finish(
        DeliveryEvent::SessionBrief,
        &format!("\n`{}` for any of these.", shell_line(["REF", "brief"])),
    )
}

pub(crate) fn missing_session(session: &SessionId) -> String {
    let mut text = format!("session {session} is not in the archive (yet)");
    if let Some(origin) = polylogue_sources::origin::by_name(session.origin().as_str())
        && origin.web.is_some()
    {
        write!(
            text,
            "; capture it with `{}`",
            shell_line(["import", origin.name])
        )
        .expect("writing to a String");
    }
    text
}

/// What continuing a session's work needs.
pub(super) fn takeover(
    brief: &BriefContext<'_, '_>,
    asked: &SessionId,
    follow_continuations: bool,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader,
        delivery_id,
        context,
        ..
    } = *brief;
    let zone = context.clock.day.zone();
    let successor = if follow_continuations {
        reader.latest_continuation(asked)?
    } else {
        None
    };
    let session = successor.as_ref().unwrap_or(asked);
    let id = session.to_string();
    let reference = Reference::Session(session.clone());
    let Some((s, title)) = reader.session_header(session)? else {
        return Ok(PreparedBrief {
            event: DeliveryEvent::SessionBrief,
            text: escape(&missing_session(session)),
            refs: vec![reference.to_string()],
            left_out: Vec::new(),
            search_summary: None,
            empty: false,
            next: None,
        });
    };
    let mut fit = Fitter::new(
        budget,
        format!(
            "{}{}{}\n",
            first_line("takeover", delivery_id),
            polylogue_model::delivery::takeover_title(session),
            delivered(delivery_id)
        ),
    );
    fit.refs.push(reference.to_string());
    let prompts = fit
        .read(reader, "operator prompts", || reader.prompts(&id))
        .unwrap_or_default();
    let ancestors = fit.read(reader, "recorded ancestry", || {
        reader.session_ancestors(session)
    });
    let ancestry_known = ancestors.is_some();
    let mut note_targets: Vec<_> = ancestors
        .into_iter()
        .flatten()
        .map(Reference::Session)
        .collect();
    note_targets.push(reference.clone());
    let summary = fit
        .read(reader, "last exchange and files", || {
            reader.session_summary(session)
        })
        .flatten();
    if let Some(answer) = summary.as_ref().and_then(|s| s.last_answer.as_ref()) {
        note_targets.push(Reference::Message(answer.message.clone()));
    }
    // Finish the operator's notes before discretionary counts and summaries.
    // A partial ancestry or an unread note cannot establish a missing goal.
    let notes = fit.read(reader, "operator notes", || {
        let (mut goals, mut others) = (Vec::new(), Vec::new());
        for note in operator_notes(reader, note_targets, None, context)? {
            let item = note_item(reader, &note, true, context)?;
            if note.fact.kind == AnnotationKind::Goal {
                goals.push(item);
            } else {
                others.push(item);
            }
        }
        Ok((goals, others))
    });
    let no_goal = ancestry_known && notes.as_ref().is_some_and(|(goals, _)| goals.is_empty());
    let no_notes = notes.as_ref().is_some_and(|(_, notes)| notes.is_empty());
    let (goals, notes) = notes.unwrap_or_default();
    let messages = fit.read(reader, "session messages", || {
        let selected = reader.select_messages(session, true)?;
        Ok((selected.len()?, selected.parents().issues.clone()))
    });
    let elsewhere = fit
        .read(reader, "messages shown elsewhere", || {
            reader.shown_elsewhere(session)
        })
        .unwrap_or_default();
    let others = fit.read(reader, "annotations by other authors", || {
        unjudged_other_annotations(reader, std::slice::from_ref(&reference), context)
    });
    let open_items = fit
        .read(reader, "open items", || reader.open_items(&id))
        .flatten()
        .unwrap_or_default();
    let state = fit
        .read(reader, "session state", || {
            reader.live_state(&id, context.clock.now.as_millisecond())
        })
        .flatten();

    let page = fit.read(reader, "provider page", || reader.provider_page(session));

    let mut header = std::mem::take(&mut fit.header);
    let mut line = |text: std::fmt::Arguments<'_>| {
        writeln!(header, "{text}").expect("writing to a String");
    };
    if session != asked {
        line(format_args!("Continuation of session {asked}."));
        fit.refs.push(format!("session:{asked}"));
    }
    if let Some(title) = title {
        line(format_args!("Title: {title}"));
    }
    if let Some(cwd) = s.cwd.last() {
        line(format_args!("Working directory: {cwd}"));
    }
    line(format_args!(
        "Session state: {}",
        state
            .as_ref()
            .map_or("unknown", |live| live.view.state.as_str())
    ));
    if let Some(ProviderPage::Known(url)) = page {
        line(format_args!("Provider conversation: {url}"));
    }
    if let Some((count, _)) = &messages {
        line(format_args!("Messages available: {count}"));
    }
    if let Some(said) = elsewhere.sentence() {
        line(format_args!("{said}."));
    }
    for issue in messages.iter().flat_map(|(_, issues)| issues) {
        line(format_args!("Parents incomplete: {issue}"));
        fit.left_out.push(LeftOut {
            item: "inherited session content".into(),
            reason: issue.to_string(),
        });
    }
    if open_items.any() {
        line(format_args!(
            "Left open: {}.",
            open_items.phrases().join("; ")
        ));
    }
    fit.header = header;

    if let Some(others @ 1..) = others {
        let about = serde_json::to_string(&reference.to_string()).expect("reference serializes");
        fit.unjudged(
            others,
            &polylogue_render::commands::shell_line([format!(
                "annotations where NOT author:operator judged:unknown about:{about}"
            )]),
        );
    }
    let absent = |what: &str| format!("{what}: none recorded");
    if no_goal {
        fit.pointers
            .push("Goal: no eligible authored goal is recorded".into());
    }
    if s.instructions.is_none() {
        fit.pointers.push(absent("Recorded instructions"));
    }
    if no_notes {
        fit.pointers.push(absent("Notes from the operator on it"));
    }
    for (what, recorded) in [
        (
            "The latest model answer",
            summary.as_ref().map(|s| s.last_answer.is_some()),
        ),
        (
            "Recent changed files",
            summary.as_ref().map(|s| s.files_changed > 0),
        ),
        (
            "Failed calls in the latest exchange",
            summary.as_ref().map(|s| !s.failed_calls.is_empty()),
        ),
    ] {
        match recorded {
            Some(true) => {}
            Some(false) => fit.pointers.push(absent(what)),
            None => fit.pointers.push(format!(
                "{what}: not available (session summary unavailable)"
            )),
        }
    }
    let pull = shell_line([&id.to_string(), "read"]);
    fit.section("Recorded goal:", goals, "goal", &pull);
    fit.section(
        "Instructions recorded at the session's start:",
        s.instructions.map(|text| {
            Item::new(reference.to_string(), vec![reference.to_string()]).quoting(Quote {
                text,
                pull: pull.clone(),
                ..Quote::default()
            })
        }),
        "recorded instructions",
        &pull,
    );
    fit.section(
        "Notes on it the operator wrote or accepted:",
        notes,
        "operator notes",
        &pull,
    );
    fit.section(
        &format!(
            "Times are in {}.\nThe operator's prompts in it, oldest first:",
            context.clock.day.zone_name()
        ),
        prompts.into_iter().map(|p| prompt_item(p, zone)),
        "operator prompts",
        &pull,
    );
    if let Some(summary) = summary {
        fit.section(
            "The latest model answer:",
            summary.last_answer.map(|answer| {
                let answered = Reference::Message(answer.message).to_string();
                Item::new(answered.clone(), vec![answered.clone()]).quoting(Quote {
                    text: answer.text,
                    pull: shell_line([&answered.to_string(), "read"]),
                    ..Quote::default()
                })
            }),
            "last answer",
            &pull,
        );
        fit.section(
            "Calls without a recorded result:",
            summary.unfinished_calls.into_iter().map(|call| {
                let call = call.to_string();
                Item::new(call.clone(), vec![call])
            }),
            "unfinished calls",
            &pull,
        );
        if summary.files_changed > 0 {
            fit.section(
                &format!(
                    "Recent files its calls changed ({} in all):",
                    summary.files_changed
                ),
                summary
                    .recent_files
                    .into_iter()
                    .map(|file| Item::new(file, vec![reference.to_string()])),
                "changed files",
                &format!("{pull} --view changes"),
            );
        }
        fit.section(
            FAILED_CALLS,
            failed_calls(summary.failed_calls),
            "failed tool calls",
            &pull,
        );
    }
    fit.finish(
        DeliveryEvent::SessionBrief,
        &format!("\nThe full session: `{pull}`; its dialogue: `{pull} --view dialogue`; its changes: `{pull} --view changes`."),
    )
}
