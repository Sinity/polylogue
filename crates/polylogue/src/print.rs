//! Answers as text for a person: query results as tables (numbered for
//! `@N`), measurements, sessions, briefs, notes and resume plans. Each
//! command names its printer in the command table; `--json` prints the
//! answer itself.

use crate::protocol;
use command_surface::TextStyle;
use polylogue_render::shell_quote;
use serde::Serialize;
use serde_json::Value;
use std::fmt::Write as _;

/// The serde name of a unit variant (`awaiting_approval`).
fn name_of(value: &impl Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(Value::String(name)) => name,
        _ => String::new(),
    }
}

/// The answer as indented JSON: commands without a text view.
pub fn json<T: Serialize>(answer: &T, _style: TextStyle) -> String {
    let value = serde_json::to_value(answer).expect("typed answer serializes");
    format!("{}\n", polylogue_render::terminal::json(&value, true))
}

/// A query's rows as a table, or a measurement in its
/// own text view.
pub fn query(answer: &protocol::query::Answer, style: TextStyle) -> String {
    listing(answer, style, None)
}

/// A query's answer for `via`: off the command line rows start with their
/// references, not the terminal's `@N` row numbers.
fn query_for(
    answer: &protocol::query::Answer,
    style: TextStyle,
    via: command_surface::Via,
) -> String {
    use protocol::query::Answer;
    if via != command_surface::Via::Cli
        && let Answer::Rows(found) = answer
    {
        let data = serde_json::to_value(found).expect("query rows serialize");
        let mut out = Vec::new();
        polylogue_render::results::referenced(&data, &mut out).expect("writing to a byte vector");
        return String::from_utf8_lossy(&out).into_owned();
    }
    listing(answer, style, None)
}

/// Only a listing remembered by this terminal can offer row numbers.
pub(crate) fn listing(
    answer: &protocol::query::Answer,
    style: TextStyle,
    width: Option<usize>,
) -> String {
    use protocol::query::Answer;
    match answer {
        Answer::PagedMeasure(measure) => measurement(
            &measure.measure,
            &measure.data,
            &measure.resolved.context.clock.day.zone,
        ),
        Answer::Measure(measure) => measurement(
            &measure.measure,
            &measure.data,
            &measure.resolved.context.clock.day.zone,
        ),
        Answer::Rows(found) => {
            let data = serde_json::to_value(found).expect("query rows serialize");
            let mut out = Vec::new();
            polylogue_render::results::listing(&data, style == TextStyle::Ansi, width, &mut out)
                .expect("writing to a byte vector");
            String::from_utf8_lossy(&out).into_owned()
        }
    }
}

/// A measurement in its measure's text view.
/// Measure data is JSON: each measure declares its own shape.
/// Its local times are in the answer's day zone; a zone this machine
/// cannot load leaves the data as it came, never shown in another zone.
fn measurement(what: &str, data: &Value, zone: &str) -> String {
    match crate::daemon::measure::find(what) {
        None => polylogue_render::measures::json(data),
        Some((measure, _)) => match jiff::tz::TimeZone::get(zone) {
            Ok(zone) => {
                use crate::daemon::measure::Text;
                use polylogue_render::measures as text;
                match measure.text {
                    Text::Json => text::json(data),
                    Text::Responses => text::responses(data, &zone),
                    Text::Failing => text::failing(data, &zone),
                    Text::Usage => text::usage(data),
                    Text::Outlook => text::outlook(data),
                    Text::Quota => text::quota(data),
                }
            }
            Err(error) => {
                let mut out = polylogue_render::measures::json(data);
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                writeln!(
                    out,
                    "{}",
                    polylogue_render::terminal::escape(&format!(
                        "the day zone {zone} cannot be loaded here ({error}); the measure is shown as its data"
                    ))
                ).expect("writing to a String");
                out
            }
        },
    }
}

/// Ready calls in the shared footer form of `via` (`next: LABEL: CALL`).
fn next_lines(via: command_surface::Via, next: Vec<command_surface::Next>) -> String {
    if next.is_empty() {
        return String::new();
    }
    let shown = command_surface::Answer::<Value> {
        outcome: command_surface::Outcome::Empty(Value::Null),
        envelope: command_surface::Envelope {
            next,
            ..Default::default()
        },
    };
    crate::commands::declarations()
        .render_footer(via, &shown)
        .trim_start_matches('\n')
        .to_owned()
}

/// Use model-facing Markdown only for the MCP channel. Over MCP the page
/// ends with the call that reads the next page; the command line prints
/// its `continue:` line apart from the page.
pub(crate) fn read(page: &polylogue_model::read::ReadPage, via: command_surface::Via) -> String {
    let mut bytes = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        polylogue_render::Format::Markdown,
        polylogue_render::EncodeOptions {
            commands: Some(crate::commands::declarations()),
            via,
            model_facing: via == command_surface::Via::Mcp,
            ..Default::default()
        },
        &mut bytes,
    )
    .expect("typed read document writes to a byte vector");
    let mut text = String::from_utf8(bytes).expect("read encoder writes UTF-8");
    if via == command_surface::Via::Mcp
        && let Some(next) = &page.document.footer.next
    {
        if !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&next_lines(
            via,
            vec![command_surface::Next {
                label: protocol::query::paging::NEXT.into(),
                request: next.request.clone(),
            }],
        ));
    }
    text
}

mod discovery;
pub(crate) use discovery::{DiscoveryView, discovery};

/// A line: its listing, or each step's reply in order with the failed and
/// skipped steps named, then the lines that take its writes back.
pub fn line(answer: &protocol::line::LineAnswer, style: TextStyle) -> String {
    line_for(answer, style, command_surface::Via::Cli)
}

pub(crate) fn line_for(
    answer: &protocol::line::LineAnswer,
    style: TextStyle,
    via: command_surface::Via,
) -> String {
    let target = if via == command_surface::Via::Mcp {
        crate::actions::Target::Mcp
    } else {
        crate::actions::Target::Unbound
    };
    line_at(answer, style, via, target)
}

pub(crate) fn local_line(
    client: &crate::config::Client,
    answer: &protocol::line::LineAnswer,
    style: TextStyle,
) -> String {
    line_at(
        answer,
        style,
        command_surface::Via::Cli,
        crate::actions::Target::local(client),
    )
}

pub(crate) fn line_at(
    answer: &protocol::line::LineAnswer,
    style: TextStyle,
    via: command_surface::Via,
    target: crate::actions::Target<'_>,
) -> String {
    use protocol::line::{LineAnswer, StepOutcome};
    let steps = match answer {
        LineAnswer::Listing(found) => return query_for(found, style, via),
        LineAnswer::Discovery(found) => return discovery(found, DiscoveryView::References),
        LineAnswer::Explained(explanation) => return explained(explanation, via),
        LineAnswer::Steps(steps) => &steps.steps,
    };
    let mut out = String::new();
    let mut undo = Vec::new();
    for step in steps {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        match &step.outcome {
            StepOutcome::Done { reply, undo: lines }
            | StepOutcome::StoppedEarly {
                reply, undo: lines, ..
            } => {
                out.push_str(&step_reply(reply, &step.verb, style, via));
                undo.extend(lines);
            }
            StepOutcome::Failed { .. } => out.push_str(&step_ended(&step.verb, "failed")),
            StepOutcome::NotRun => out.push_str(&step_ended(&step.verb, "not run")),
            StepOutcome::WouldDo { would, refusal } => {
                writeln!(out, "{}", polylogue_render::terminal::escape(would))
                    .expect("writing to a String");
                if let Some(refusal) = refusal {
                    out.push_str(&failure(
                        &command_surface::Answer::error(refusal.clone()),
                        style == TextStyle::Ansi,
                    ));
                }
            }
        }
    }
    for request in undo {
        writeln!(
            out,
            "undo: {}",
            polylogue_render::terminal::escape(&target.render(request))
        )
        .expect("writing to a String");
    }
    out
}

/// Keep examples and shell selections copyable by wrapping only prose.
pub(crate) fn prose(out: &mut String, line: &str) {
    for (i, part) in polylogue_render::results::wrap_text(line, 76)
        .iter()
        .enumerate()
    {
        if i > 0 {
            out.push_str("    ");
        }
        out.push_str(part);
        out.push('\n');
    }
}

/// The daemon's reading of a line: what each step would do, and the
/// selection's plan.
pub(crate) fn explained(
    explained: &crate::protocol::line::LineExplanation,
    via: command_surface::Via,
) -> String {
    let mut text = format!("scope:      {} (preview only)\n", explained.form.as_str());
    if let Some(name) = &explained.saved_query {
        text.push_str(&format!(
            "read as:    saved query {}, rule 5\n",
            polylogue_render::terminal::escape(name)
        ));
    }
    if let Some(plan) = &explained.plan {
        let selection = &plan["explanation"];
        let program = &selection["program"];
        if let Some(read_as) = program["read_as"].as_str() {
            prose(
                &mut text,
                &format!(
                    "matches:    {}",
                    polylogue_render::terminal::escape(read_as)
                ),
            );
        }
        let order = &selection["order"];
        let sort = match order.as_str().or_else(|| order["ranked"].as_str()) {
            Some("relevance") => "text relevance",
            Some("similarity") => "semantic similarity",
            Some("fused") => "combined text and similarity ranks",
            Some("sorted") => "set by the query transforms",
            Some("default") => "unit default",
            _ => "saved result order",
        };
        let label = if selection["parsed"]["transforms"]
            .as_array()
            .is_some_and(|steps| !steps.is_empty())
        {
            "base order:"
        } else {
            "order:"
        };
        writeln!(text, "{label:<12}{sort}").unwrap();
        for condition in selection["why"]["defaults"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(clause) = condition["clause"].as_str() {
                prose(&mut text, &polylogue_render::terminal::escape(clause));
            }
        }
        for issue in program["incomplete"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            prose(
                &mut text,
                &format!("incomplete: {}", polylogue_render::terminal::escape(issue)),
            );
        }
    }
    for (index, step) in explained.steps.iter().enumerate() {
        text.push_str(&format!(
            "step {}:     {} ({})\n",
            index + 1,
            polylogue_render::terminal::escape(&step.would),
            step.access.as_str()
        ));
    }
    for session in &explained.sessions {
        text.push_str(&session_steps(session));
    }
    if explained.plan.is_some() {
        text.push_str(if via == command_surface::Via::Mcp {
            "Full plan and SQL: repeat with format set to json.\n"
        } else {
            "Full plan and SQL: repeat with --json --explain.\n"
        });
    }
    text
}

/// How far each step has one session, with the positions compared.
fn session_steps(steps: &polylogue_store::read::SessionSteps) -> String {
    use polylogue_render::terminal::escape;
    let mut text = format!("session:    {}, ", escape(&steps.session));
    if steps.behind.is_empty() {
        text.push_str("up to date\n");
    } else {
        let behind: Vec<&str> = steps.behind.iter().map(|step| step.as_str()).collect();
        text.push_str(&format!("waits for {}\n", behind.join(", ")));
    }
    for file in &steps.files {
        let on_disk = file
            .on_disk
            .map_or_else(String::new, |length| format!("{length} bytes on disk, "));
        text.push_str(&format!(
            "  file:     {}: {on_disk}{} stored, {} looked at, {} in whole records ({})\n",
            escape(&file.path),
            file.stored,
            file.seen_to,
            file.parsed_to,
            file.state.as_str()
        ));
    }
    if steps.texts_waiting > 0 {
        text.push_str(&format!(
            "  search:   {} texts not searchable yet\n",
            steps.texts_waiting
        ));
    }
    if let Some(place) = &steps.place {
        let time = |at: Option<polylogue_model::Timestamp>| {
            at.map_or_else(|| "no time".to_owned(), |at| at.to_string())
        };
        text.push_str(&format!(
            "  listed:   as {} at {}; last active {} at {}\n",
            escape(&place.root),
            time(place.listed_at),
            escape(&place.latest),
            time(place.latest_at)
        ));
    }
    text
}

/// The line for a step that gave no reply.
pub(crate) fn step_ended(verb: &str, how: &str) -> String {
    format!("{} {how}\n", polylogue_render::terminal::escape(verb))
}

/// One finished step's reply as text; the MCP text of a step is this too.
pub(crate) fn step_reply(
    reply: &protocol::line::StepAnswer,
    verb: &str,
    style: TextStyle,
    via: command_surface::Via,
) -> String {
    use protocol::line::StepAnswer;
    match reply {
        StepAnswer::Read(page) => read(page, via),
        StepAnswer::Streamed(_) | StepAnswer::Followed(_) => String::new(),
        StepAnswer::Brief(prepared) => brief(prepared, style),
        StepAnswer::Resume(found) => resume_for(found, via),
        StepAnswer::Saved(report) => saved(report, style),
        StepAnswer::Sent(report) => sent(report, style),
        StepAnswer::Acted(acted) => acted.iter().map(|one| act(one, style)).collect(),
        StepAnswer::WroteEach(report) => wrote_each(report, verb),
        StepAnswer::Revised(report) => revised(report),
        StepAnswer::Wrote(outcome) => wrote(outcome, verb),
        StepAnswer::Sheet(rows) => sheet(rows, via),
        StepAnswer::Annotated {
            outcome,
            accepted,
            refused,
        } => {
            let mut out = outcome
                .as_ref()
                .map(|value| wrote(value, verb))
                .unwrap_or_default();
            writeln!(
                out,
                "{} accepted, {} refused",
                accepted.len(),
                refused.len()
            )
            .expect("writing to String is infallible");
            for issue in refused {
                writeln!(
                    out,
                    "line {}: {}",
                    issue.line,
                    polylogue_render::terminal::escape(&issue.reason)
                )
                .expect("writing to String is infallible");
            }
            out
        }
        StepAnswer::Attachment(page) => json(page, style),
    }
}

/// The questions, what the rows hold, and one line to complete per answer.
fn sheet(sheet: &protocol::line::Sheet, via: command_surface::Via) -> String {
    use polylogue_render::terminal::escape;
    let mut out = String::new();
    for field in &sheet.fields {
        let evidence = if field.evidence {
            "; link what it rests on as evidence"
        } else {
            ""
        };
        writeln!(
            out,
            "{} ({}{evidence})\n  {}",
            escape(&field.name),
            escape(&field.takes),
            escape(&field.instruction)
        )
        .expect("writing to a String");
    }
    writeln!(
        out,
        "\n{} of {} rows still need your answer; {} here",
        sheet.left,
        sheet.selected,
        sheet.rows.len()
    )
    .expect("writing to a String");
    if let Some(page) = &sheet.reading {
        out.push('\n');
        out.push_str(&read(page, via));
    }
    if sheet.rows.is_empty() {
        return out;
    }
    out.push_str(
        "\nComplete these lines for fill, or replace value by cannot_say with the reason; the same sheet then gives the next rows.\n",
    );
    for row in &sheet.rows {
        for answer in &row.answers {
            writeln!(
                out,
                "# {} answered {} {}",
                escape(&answer.author),
                escape(&answer.field),
                escape(&answer.value.to_string())
            )
            .expect("writing to a String");
        }
        for field in &row.fields {
            let line = serde_json::json!({"target": row.target, "field": field, "value": null});
            writeln!(out, "{line}").expect("writing to a String");
        }
    }
    out
}

/// One annotation write: what it wrote, or that it repeated an earlier one.
fn wrote(outcome: &polylogue_model::user::UserOutcome, verb: &str) -> String {
    let id = polylogue_render::terminal::escape(&outcome.id);
    if outcome.repeat {
        format!("{verb}: repeat of {id}; no new writes\n")
    } else {
        format!("{verb}: wrote {id}\n")
    }
}

fn revised(report: &polylogue_model::user::ReviseOutcome) -> String {
    use polylogue_render::terminal::escape;
    let mut out = String::new();
    if report.repeat {
        out.push_str("repeat; no new writes\n");
    }
    let suffix = if report.written == 1 { "" } else { "s" };
    writeln!(
        out,
        "wrote {} revision{suffix}; earlier revisions kept",
        report.written
    )
    .expect("writing to a String");
    for stale in &report.refused {
        writeln!(
            out,
            "conflict: {} is no longer current; current: {}",
            escape(&stale.reference),
            stale
                .current
                .iter()
                .map(|reference| escape(reference))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .expect("writing to a String");
    }
    out
}

fn wrote_each(report: &polylogue_model::user::AssertQueryOutcome, verb: &str) -> String {
    let mut out = String::new();
    let written_suffix = if report.written == 1 { "" } else { "s" };
    if verb == "tag" {
        writeln!(out, "tagged {} row{written_suffix}", report.written)
            .expect("writing to a String");
    } else {
        writeln!(out, "wrote {} annotation{written_suffix}", report.written)
            .expect("writing to a String");
    }
    if report.repeat {
        out.push_str("repeat; no new writes\n");
    }
    if !report.already.is_empty() {
        writeln!(
            out,
            "already tagged: {}",
            report
                .already
                .iter()
                .map(|reference| polylogue_render::terminal::escape(reference))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .expect("writing to a String");
    }
    out
}

pub fn saved(report: &protocol::line::SaveReport, _style: TextStyle) -> String {
    let mut text = String::new();
    if let Some(saved) = &report.saved {
        let description = if saved.new_revision && !report.repeat {
            "runs again each time you use it"
        } else {
            "same query; no new revision"
        };
        writeln!(
            text,
            "saved   query:{} (revision {}): {description}",
            saved.name, saved.revision
        )
        .expect("writing to a String");
    }
    write!(
        text,
        "rows    {} ({} rows, {})",
        report.saved_rows.result, report.saved_rows.rows, report.saved_rows.at
    )
    .expect("writing to a String");
    if let Some(saved) = &report.saved {
        write!(text, ", now result:{}", saved.name).expect("writing to a String");
    }
    text.push('\n');
    if let Some(evidence) = &report.saved_rows.registration {
        writeln!(text, "{evidence}").expect("writing to String is infallible");
    }
    if let Some(watch) = &report.watch {
        if watch.new_rule && !report.repeat {
            writeln!(
                text,
                "watch   notices when a row starts matching query:{}",
                watch.name
            )
            .expect("writing to a String");
        } else {
            writeln!(text, "watch   unchanged for query:{}", watch.name)
                .expect("writing to a String");
        }
    }
    polylogue_render::terminal::escape(&text)
}

/// A prepared brief, of a directory, a session or search words.
pub fn brief(answer: &crate::brief::BriefReply, _style: TextStyle) -> String {
    polylogue_render::terminal::escape(&answer.prepared.text)
}

/// What came of one act on one session, without its undo line.
fn act_report(out: &mut String, report: &protocol::acts::ActReport) {
    use protocol::acts::{Act, ActOutcome::*};
    let session = &report.session;
    let mut line = match (report.act, &report.briefed_from) {
        (Act::Message, _) => {
            let action = match report.outcome {
                Delivered => "sent to",
                InConversation => "seen in the conversation of",
                Started => "started a run for",
                Prepared | Queued => "held message for",
                NotSent => "could not send to",
                Unknown => "could not confirm delivery to",
                Cancelled => "cancelled message to",
            };
            format!("{action} {session}")
        }
        (Act::Answer, _) => format!("answered {}", report.request.as_deref().unwrap_or_default()),
        (Act::Interrupt, _) => format!("interrupted {session}"),
        (Act::Start, None) => format!("started {session}"),
        (Act::Start, Some(source)) => format!("continued {source} in {session}"),
    };
    line.push_str(&format!(
        " (delivery:{}): {}",
        report.delivery,
        name_of(&report.outcome)
    ));
    if let Some(channel) = &report.channel {
        line.push_str(&format!(" through {}", name_of(channel)));
    }
    if let Some(role) = &report.role {
        line.push_str(&format!(", a new instance of the role {role}"));
    }
    if let Some(at) = &report.at {
        line.push_str(&format!(", from {at}"));
    }
    if let Some(cancellation) = &report.cancellation {
        line.push_str(&format!(
            "; no matching permission option (offered: {})",
            if cancellation.options.is_empty() {
                "none".into()
            } else {
                cancellation.options.join(", ")
            }
        ));
    }
    if let Some(reason) = &report.reason {
        line.push_str(&format!("; {reason}"));
    }
    if let Some(note) = &report.note {
        line.push_str(&format!("; {note}"));
    }
    writeln!(out, "{line}").expect("writing to a String");
    match (
        report.stop_source.as_ref().map(|answer| &answer.outcome),
        &report.briefed_from,
    ) {
        (Some(command_surface::Outcome::Ok(stopped)), _) => act_report(out, stopped),
        (Some(command_surface::Outcome::Error(error)), Some(source)) => {
            writeln!(out, "interrupting {source} failed: {}", error.message)
                .expect("writing to a String");
        }
        _ => {}
    }
}

/// A web chat's turn, held as a chat action.
fn chat_turn(out: &mut String, answer: &protocol::browser::ChatAnswer) {
    let turn = serde_json::to_value(answer).expect("typed answer serializes");
    let turn = polylogue_render::terminal::json(&turn, false);
    writeln!(out, "web chat turn: {turn}").expect("writing to a String");
}

/// `send`: each session reached and each skipped, with its line.
pub fn sent(report: &protocol::acts::SendReport, _style: TextStyle) -> String {
    use protocol::acts::SendTarget;
    let mut out = String::new();
    for reached in &report.reached {
        match reached {
            SendTarget::Session(sent) => {
                for one in &sent.deliveries {
                    act_report(&mut out, one);
                }
                if let Some(message) = &sent.message {
                    writeln!(out, "message annotation:{message}").expect("writing to a String");
                }
                if let Some(one) = sent.deliveries.first() {
                    writeln!(out, "undo: {}", one.undo).expect("writing to a String");
                }
            }
            SendTarget::WebChat(answer) => chat_turn(&mut out, answer),
        }
    }
    for skipped in &report.skipped {
        let reason = match skipped.reason {
            protocol::acts::SkipReason::SessionMissing => "session missing",
            protocol::acts::SkipReason::SessionNotRunning { state } => state.as_str(),
        };
        writeln!(
            out,
            "skipped {} ({reason}): {}",
            skipped.session, skipped.line
        )
        .expect("writing to a String");
    }
    polylogue_render::terminal::escape(&out)
}

/// What `start`, `answer`, `interrupt` or `resume --in` did to one session.
pub fn writes_accepted(accepted: &protocol::status::WritesAccepted, _style: TextStyle) -> String {
    if accepted.were_held {
        "this archive now accepts authored writes\n".into()
    } else {
        "this archive already accepted authored writes\n".into()
    }
}

pub fn act(acted: &protocol::acts::ActReply, _style: TextStyle) -> String {
    use protocol::acts::ActReply;
    let mut out = String::new();
    match acted {
        ActReply::Session(report) => {
            act_report(&mut out, report);
            writeln!(out, "undo: {}", report.undo).expect("writing to a String");
        }
        ActReply::WebChat(answer) => chat_turn(&mut out, answer),
    }
    polylogue_render::terminal::escape(&out)
}

/// `internal mail-claim`: the deliveries a hook took.
pub fn claimed(claimed: &protocol::acts::ClaimedDeliveries, _style: TextStyle) -> String {
    let mut out = String::new();
    for delivery in &claimed.deliveries {
        writeln!(out, "delivery:{}\n{}", delivery.id, delivery.text).expect("writing to a String");
    }
    polylogue_render::terminal::escape(&out)
}

/// `internal permission`: the decision given ahead, if any applies.
pub fn decided(decided: &protocol::acts::PermissionDecision, _style: TextStyle) -> String {
    let mut out = match &decided.decision {
        Some(decision) => decision.clone(),
        None => "no decision given ahead".to_owned(),
    };
    if let Some(text) = &decided.text {
        write!(out, ": {text}").expect("writing to a String");
    }
    if let Some(delivery) = &decided.delivery {
        write!(out, " (delivery:{delivery})").expect("writing to a String");
    }
    out.push('\n');
    polylogue_render::terminal::escape(&out)
}

/// `continue`: the sessions worth resuming here, or one session's plan.
pub fn resume(answer: &protocol::resume::Answer, _style: TextStyle) -> String {
    resume_for(answer, command_surface::Via::Cli)
}

fn resume_for(answer: &protocol::resume::Answer, via: command_surface::Via) -> String {
    polylogue_render::terminal::escape(&match answer {
        protocol::resume::Answer::Sessions(sessions) => resumable(sessions, via),
        protocol::resume::Answer::Plan(found) => plan(found),
    })
}

fn resumable(page: &crate::resume::CandidatePage, via: command_surface::Via) -> String {
    let mut out = String::new();
    for entry in &page.sessions {
        writeln!(
            out,
            "{}  {}  {}\n    {}",
            entry
                .session
                .last_activity
                .map(|at| at.to_string())
                .unwrap_or_default(),
            entry.session.id,
            entry.session.title.as_deref().unwrap_or_default(),
            entry.reasons.join("; ")
        )
        .expect("writing to a String");
    }
    if let Some(next) = &page.next {
        if via == command_surface::Via::Cli {
            writeln!(out, "next: {}", crate::protocol::person_line(&next.request))
                .expect("writing to a String");
        } else {
            out.push_str(&next_lines(
                via,
                vec![command_surface::Next {
                    label: protocol::query::paging::NEXT.into(),
                    request: next.request.clone(),
                }],
            ));
        }
    }
    out
}

/// A command line as a shell would run it, in its directory.
pub(crate) fn command_line(command: &crate::resume::Command) -> String {
    let line = if command.program == "polylogue" {
        polylogue_render::commands::shell_line(&command.args)
    } else {
        std::iter::once(&command.program)
            .chain(&command.args)
            .map(|arg| shell_quote(arg))
            .collect::<Vec<_>>()
            .join(" ")
    };
    match &command.cwd {
        Some(dir) => format!("cd {} && {line}", shell_quote(dir)),
        None => line,
    }
}

/// Why a harness resume cannot run here: it runs only in the directory the
/// session recorded, never in another one.
pub(crate) const DIRECTORY_UNKNOWN: &str =
    "directory_unknown: the session recorded no directory to resume in";

fn plan(found: &crate::resume::Plan) -> String {
    let mut out = String::new();
    if let Some(harness) = &found.harness_command {
        let line = match harness.cwd {
            Some(_) => command_line(harness),
            None => DIRECTORY_UNKNOWN.to_owned(),
        };
        writeln!(out, "harness command:    {line}").expect("writing to a String");
    }
    writeln!(
        out,
        "with context:       {}",
        command_line(&found.context_assisted)
    )
    .expect("writing to a String");
    out
}

/// `import`: stored paths or the provider job.
pub fn import(answer: &protocol::import::Answer, style: TextStyle) -> String {
    match answer {
        protocol::import::Answer::Page(answer) => line(answer, style),
        protocol::import::Answer::Files(report) => {
            if report.imported.is_empty() && report.already_stored.is_empty() {
                return json(report, style);
            }
            let (new, known) = if report.dry_run {
                ("would store", "would reuse bytes")
            } else {
                ("stored", "already stored")
            };
            let mut out = String::new();
            for (paths, label) in [(&report.imported, new), (&report.already_stored, known)] {
                for path in paths {
                    writeln!(out, "{label}: {}", path.display()).expect("writing to a String");
                }
            }
            for pack in &report.packs {
                let mut say = |line: String| {
                    writeln!(out, "  {line}").expect("writing to a String");
                };
                say(format!("pack {}", pack.pack));
                say(format!("holds {}", counted(&pack.records)));
                if !pack.outcomes.is_empty() {
                    say(format!("records {}", counted(&pack.outcomes)));
                }
                for left_out in &pack.omissions {
                    say(format!("left out by its exporter: {left_out}"));
                }
            }
            polylogue_render::terminal::escape(&out)
        }
        protocol::import::Answer::Provider(job) => import_job_answer(job, style),
    }
}

fn counted(counts: &std::collections::BTreeMap<String, u64>) -> String {
    let counts = counts.iter().map(|(name, count)| format!("{count} {name}"));
    counts.collect::<Vec<_>>().join(", ")
}

/// `dev pack`: the file, what it holds and what it lacks.
pub fn pack(written: &protocol::pack::Written, _: TextStyle) -> String {
    let mut out = format!(
        "wrote {}: {} bytes\n  pack {}\n  holds {}\n",
        written.file.display(),
        written.bytes,
        written.pack,
        counted(&written.records)
    );
    for left_out in &written.omissions {
        writeln!(out, "  left out by an earlier exporter: {left_out}")
            .expect("writing to a String");
    }
    polylogue_render::terminal::escape(&out)
}

/// `import PROVIDER`: the job's line.
pub fn import_job_answer(answer: &protocol::browser::ImportJobAnswer, _: TextStyle) -> String {
    let protocol::browser::ImportJobAnswer::Current(current) = answer;
    polylogue_render::terminal::escape(&import_jobs_text(
        current.job.as_deref().map_or(&[], std::slice::from_ref),
    ))
}

fn import_jobs_text(jobs: &[crate::browser::import_job::JobSummary]) -> String {
    if jobs.is_empty() {
        return "no import jobs\n".into();
    }
    let mut out = String::new();
    for job in jobs {
        writeln!(
            out,
            "{}  {}  {}  listed {}, captured {}, unchanged {}, failed {}  {}",
            job.id,
            job.provider,
            name_of(&job.status),
            job.listed,
            job.captured,
            job.unchanged,
            job.failed,
            job.updated_at.as_deref().unwrap_or_default()
        )
        .expect("writing to a String");
        if let Some(detail) = &job.detail {
            writeln!(out, "    {detail}").expect("writing to a String");
        }
    }
    out
}

/// The table owns row notes and incomplete parts. The envelope also
/// carries coverage gaps that were never in the table.
pub(crate) fn shows_note(line: &protocol::line::LineAnswer, note: &str) -> bool {
    use protocol::line::LineAnswer;
    let listing = match line {
        LineAnswer::Listing(listing) => Some(listing.as_ref()),
        LineAnswer::Discovery(found) => {
            if found.missing.iter().any(|gap| gap == note) {
                return true;
            }
            found.content.as_deref()
        }
        LineAnswer::Steps(_) | LineAnswer::Explained(_) => None,
    };
    matches!(listing, Some(protocol::query::Answer::Rows(rows))
        if rows.incomplete.iter().chain(&rows.notes).any(|shown|shown==note)
        && (matches!(line,LineAnswer::Listing(_)) || !rows.rows.is_empty() || !rows.incomplete.is_empty()))
}

/// An answer's failure line and the shared footer (position, hint,
/// correction, candidates, missing coverage, left out, notes and next calls)
/// for `via`. An agent's failure line is the shared `failure_line`, which
/// names the kind and the product code, so an agent can branch on it; the
/// rest is the shared renderer's, which escapes control and bidirectional
/// characters in the fields it prints. Lines written here are escaped here.
///
/// On the command line a request is shown as the line a person types
/// ([`crate::protocol::person_line`]), and a candidate with several lines
/// keeps one entry per line.
pub(crate) fn answer_diagnostics(
    answer: &command_surface::Answer<Value>,
    via: command_surface::Via,
    style: DiagnosticStyle,
    rendered: Option<&protocol::line::LineAnswer>,
) -> String {
    use polylogue_render::terminal::escape;
    let cli = matches!(style, DiagnosticStyle::Cli);
    let mut shown = command_surface::Answer::<Value> {
        outcome: command_surface::Outcome::Empty(Value::Null),
        envelope: answer.envelope.clone(),
    };
    let mut text = String::new();
    let unseen = |note: &String| !rendered.is_some_and(|line| shows_note(line, note));
    shown.envelope.notes.retain(unseen);
    // Keep navigation and explanations in the machine envelope. The
    // model needs one usable direction in text, including on the last page.
    if matches!(
        rendered,
        Some(protocol::line::LineAnswer::Listing(_) | protocol::line::LineAnswer::Discovery(_))
    ) {
        use protocol::query::paging;
        let next = &mut shown.envelope.next;
        let direction = [paging::NEXT, paging::PREVIOUS]
            .into_iter()
            .find(|label| paging::call(next, label).is_some());
        if let Some(direction) = direction {
            next.retain(|call| !paging::is_paging(&call.label) || call.label == direction);
        }
    }
    let mut candidate_lines = String::new();
    if let Some(failure) = answer.failure() {
        match style {
            DiagnosticStyle::Agent => {
                text.push_str(&command_surface::failure_line("error", failure))
            }
            DiagnosticStyle::Cli => {
                let code = escape(failure.code.as_deref().unwrap_or(failure.kind.name()));
                writeln!(text, "{code}: {}", escape(&failure.message))
                    .expect("writing to a String");
            }
        }
        let mut failure = failure.clone();
        if cli && failure.candidates().iter().any(|c| c.contains('\n')) {
            for candidate in failure.candidates() {
                writeln!(candidate_lines, "  {}", escape(candidate)).expect("writing to a String");
            }
            failure = failure.with_candidates(vec![]);
        }
        if cli && let Some(command_surface::Suggestion::Request(request)) = failure.suggestion() {
            let line = crate::protocol::person_line(request);
            failure = failure.with_suggestion(command_surface::Suggestion::Query(line));
        }
        shown.outcome = command_surface::Outcome::Error(failure);
    }
    if let command_surface::Outcome::Degraded { missing, .. } = &answer.outcome {
        let gaps: Vec<_> = missing
            .iter()
            .filter(|note| unseen(note))
            .cloned()
            .collect();
        if gaps.is_empty() {
            text.push_str("Partial results.\n");
        } else {
            shown.outcome = command_surface::Outcome::Degraded {
                value: Value::Null,
                missing: gaps,
            };
        }
    }
    let next = if cli {
        std::mem::take(&mut shown.envelope.next)
    } else {
        Vec::new()
    };
    let footer = crate::commands::declarations().render_footer(via, &shown);
    text.push_str(&candidate_lines);
    text.push_str(&footer);
    if cli {
        for next in &next {
            writeln!(
                text,
                "next: {}: {}",
                escape(&next.label),
                escape(&crate::protocol::person_line(&next.request))
            )
            .expect("writing to a String");
        }
    }
    text
}

/// How a failure line reads: `error (code): message` for a model, and
/// `code: message` under the command line's `polylogue:` prefix.
#[derive(Clone, Copy)]
pub(crate) enum DiagnosticStyle {
    Agent,
    Cli,
}

/// A suggested request already offered as a next call needs only one rendering.
pub(crate) fn separate_suggestion<'a>(
    failure: &'a command_surface::Failure,
    next: &[command_surface::Next],
) -> Option<&'a command_surface::Suggestion> {
    failure.suggestion().filter(|suggestion| !matches!(suggestion, command_surface::Suggestion::Request(call) if next.iter().any(|offer| &offer.request == call)))
}

/// A failure with every correction, next line and note carried by its reply,
/// in the command line's style: each line under the `polylogue:` prefix, the
/// first one emphasized.
pub(crate) fn failure(answer: &command_surface::Answer<Value>, color: bool) -> String {
    let text = answer_diagnostics(
        answer,
        command_surface::Via::Cli,
        DiagnosticStyle::Cli,
        None,
    );
    let mut lines = text.lines();
    let mut out = String::new();
    if let Some(first) = lines.next() {
        out.push_str(&polylogue_render::terminal::heading(
            &format!("polylogue: {first}\n"),
            color,
        ));
    }
    for line in lines {
        writeln!(out, "polylogue: {line}").expect("writing to a String");
    }
    out
}

/// How much of a listing was shown and the calls that page through it, as
/// the shared footer gives them, under the `polylogue:` prefix: the next
/// page and every other call the answer offers.
pub(crate) fn paging(answer: &command_surface::Answer<Value>, color: bool, saved: bool) -> String {
    use protocol::query::paging;
    let mut shortcuts = Vec::new();
    let shown = command_surface::Answer::<Value> {
        outcome: command_surface::Outcome::Empty(Value::Null),
        envelope: command_surface::Envelope {
            count: answer.envelope.count,
            shown: answer.envelope.shown,
            next: answer
                .envelope
                .next
                .iter()
                .filter(|n| {
                    if saved && paging::is_paging(&n.label) {
                        if crate::row_numbers::listing_page(&n.request).is_some() {
                            match n.label.as_str() {
                                paging::NEXT => shortcuts.push("@next"),
                                paging::PREVIOUS => shortcuts.push("@prev"),
                                _ => {}
                            }
                        }
                        return false;
                    }
                    !matches!(
                        n.label.as_str(),
                        paging::EXPLAIN | paging::EXPLAIN_FROM_FIRST | paging::UNEXPLAIN
                    )
                })
                .cloned()
                .collect(),
            ..Default::default()
        },
    };
    let text = answer_diagnostics(
        &shown,
        command_surface::Via::Cli,
        DiagnosticStyle::Cli,
        None,
    );
    let mut out = String::new();
    for line in text.lines() {
        out.push_str(&polylogue_render::terminal::heading(
            &format!("polylogue: {line}\n"),
            color,
        ));
    }
    if !shortcuts.is_empty() {
        let lines = shortcuts
            .into_iter()
            .map(|word| polylogue_render::commands::shell_line([word]))
            .collect::<Vec<_>>()
            .join(" · ");
        writeln!(
            out,
            "polylogue: {}",
            polylogue_render::terminal::inline(&lines)
        )
        .expect("writing to a String");
    }
    out
}

/// One escaped diagnostic for local and remote CLI failures. JSON uses its own encoder.
pub(crate) fn diagnostic(
    kind: &str,
    message: &str,
    suggestion: Option<&str>,
    color: bool,
) -> String {
    let label = if kind.is_empty() {
        format!("polylogue: {message}\n")
    } else {
        format!("polylogue: {kind}: {message}\n")
    };
    let mut text = polylogue_render::terminal::heading(&label, color);
    if let Some(suggestion) = suggestion {
        text.push_str(&polylogue_render::terminal::escape(&format!(
            "polylogue: try: {suggestion}"
        )));
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests;

/// What `daemon --until-idle` did, for a person.
pub fn idle_summary(summary: &polylogue_engine::RunSummary) -> String {
    let work = &summary.work;
    let mut out = format!(
        "idle after working {} time{} and {} import{} ({:.1} s of loop work)\n",
        summary.times_idle,
        if summary.times_idle == 1 { "" } else { "s" },
        summary.imports,
        if summary.imports == 1 { "" } else { "s" },
        work.seconds,
    );
    for (name, n) in [
        ("full scans", work.full_scans),
        ("inputs seen", work.inputs_seen),
        ("inputs changed", work.inputs_changed),
        ("bytes read", work.bytes_read),
        ("bytes stored", work.bytes_stored),
        ("messages written", work.messages_written),
        ("sessions derived", work.sessions_summarized),
    ] {
        writeln!(out, "  {name:<17} {n}").expect("writing to a String");
    }
    for root in &work.unreadable_roots {
        writeln!(
            out,
            "  unreadable: {}",
            polylogue_render::terminal::escape(&root.display().to_string())
        )
        .expect("writing to a String");
    }
    for error in &work.errors {
        writeln!(
            out,
            "  error: {}",
            polylogue_render::terminal::escape(&error.to_string())
        )
        .expect("writing to a String");
    }
    out
}

/// The archive verification counts, then each problem.
pub fn verification(found: &polylogue_store::verify::Verification, _style: TextStyle) -> String {
    let counts = &found.counts;
    let mut out = format!(
        "{} inputs, {} revisions, {} extents, {} observations, {} blobs ({} bytes)\n",
        counts.inputs,
        counts.revisions,
        counts.extents,
        counts.observations,
        counts.blobs,
        counts.blob_bytes
    );
    if let Some(r) = &found.recovery {
        writeln!(out, "recovery {}: {} packs, {} external originals, {} bodies, {} requests, {} annotations, {} deliveries, {} purchases, {} vectors, {} query vectors",
            if r.complete { "complete" } else { "incomplete" }, r.packs, r.originals, r.bodies, r.requests, r.annotations, r.deliveries, r.purchases, r.vectors, r.query_vectors)
            .expect("writing to a String");
    }
    if counts.end_only_revisions > 0 {
        writeln!(
            out,
            "revisions not yet compared whole with their file: {}",
            counts.end_only_revisions
        )
        .expect("writing to a String");
    }
    writeln!(
        out,
        "blobs checked: {} ({} bytes, {} stored), {} with problems",
        found.blobs.checked, found.blobs.bytes, found.blobs.stored_bytes, found.blobs.mismatched
    )
    .expect("writing to a String");
    out.push_str("not looked for: bodies named only by files inside tool results\n");
    let timing = &found.timings;
    writeln!(
        out,
        "elapsed: rows {} ms, database pages {} ms, blob checks {} ms",
        timing.rows_ms, timing.databases_ms, timing.blobs_ms
    )
    .expect("writing to a String");
    for format in &found.formats {
        writeln!(
            out,
            "  {:<28} {:>8} inputs {:>9} revisions {:>14} bytes",
            format.format, format.inputs, format.revisions, format.revision_bytes
        )
        .expect("writing to a String");
    }
    let classes = |counts: &[polylogue_store::verify::ClassCount]| {
        counts
            .iter()
            .map(|class| format!("{} {}", class.class, class.count))
            .collect::<Vec<_>>()
            .join(", ")
    };
    writeln!(out, "observations: {}", classes(&found.observation_classes))
        .expect("writing to a String");
    writeln!(out, "revisions: {}", classes(&found.revision_kinds)).expect("writing to a String");
    for database in &found.databases {
        writeln!(
            out,
            "{}: {} ({} ms)",
            polylogue_render::terminal::escape(&database.file),
            polylogue_render::terminal::escape(&database.result.join("; ")),
            database.elapsed_ms
        )
        .expect("writing to a String");
    }
    if let Some(manifest) = &found.manifest {
        writeln!(
            out,
            "manifest: {} revisions hashed from {} bytes",
            manifest.revisions, manifest.bytes_read
        )
        .expect("writing to a String");
    }
    if found.problems.is_empty() {
        out.push_str("no problems\n");
    }
    if let Some(ms) = timing.manifest_ms {
        writeln!(out, "manifest elapsed: {ms} ms").expect("writing to a String");
    }
    for problem in &found.problems {
        let kind = name_of(&problem.kind);
        writeln!(
            out,
            "{kind}: {}: {}",
            polylogue_render::terminal::escape(&problem.subject),
            polylogue_render::terminal::escape(&problem.detail)
        )
        .expect("writing to a String");
    }
    out
}
