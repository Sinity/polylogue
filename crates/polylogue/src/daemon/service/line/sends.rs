//! Only a newly authored line can send. Reading stored Markdown, replaying
//! source material and rendering a quotation never enter this path.
use super::*;
use crate::protocol::steps::SendStep;
use polylogue_model::Author;

struct Marker {
    address: String,
    message: String,
    occurrence: usize,
}

fn markers(text: &str) -> Vec<Marker> {
    let mut result = Vec::new();
    for line in polylogue_model::markdown::marker_lines(text) {
        let Some((address, body)) = line.head.strip_prefix("@[").and_then(|s| s.split_once(']'))
        else {
            continue;
        };
        if !body.is_empty() && !body.starts_with(char::is_whitespace) {
            continue;
        }
        let mut message = body.trim_start().to_owned();
        if !line.continuation.is_empty() {
            if !message.is_empty() {
                message.push('\n');
            }
            message.push_str(&line.continuation);
        }
        result.push(Marker {
            address: address.trim().into(),
            message,
            occurrence: line.occurrence,
        });
    }
    result
}

fn authored(step: &Step) -> Option<&str> {
    match step {
        Step::Note(step) if !matches!(step.kind.as_deref(), Some("prompt" | "member")) => {
            Some(&step.text)
        }
        Step::Edit(step) => step.text.as_deref(),
        Step::Send(step) => Some(&step.text),
        _ => None,
    }
}

pub(crate) fn acts(step: &Step) -> bool {
    authored(step).is_some_and(|text| !markers(text).is_empty())
}

pub(crate) fn needs_act(steps: &serde_json::Value) -> bool {
    steps.as_array().is_some_and(|steps| {
        steps
            .iter()
            .any(|raw| serde_json::from_value::<Step>(raw.clone()).is_ok_and(|step| acts(&step)))
    })
}

pub(super) fn run(step: Step, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
    let Some(text) = authored(&step) else {
        return step.run(selection, call);
    };
    let sends = markers(text);
    if sends.is_empty() {
        return step.run(selection, call);
    }
    let author = &call.invocation.authorship;
    if !matches!(
        author.author,
        Author::Operator | Author::Agent(_) | Author::AgentOrigin(_)
    ) || !matches!(
        author.via,
        Channel::Cli | Channel::Mcp | Channel::Web | Channel::Desktop | Channel::Extension
    ) {
        return Err(Failure::bad_request(
            "a bracketed send requires text authored by the operator or an agent",
        ));
    }
    let mut done = step.run(selection, call)?;
    let call = &Call {
        after_write: done.position.or(call.after_write),
        ..*call
    };
    let mut problems = Vec::new();
    if let Err(error) = send_new(&mut done, call, sends, &mut problems) {
        problems.push(format!(
            "could not determine or deliver new sends: {}",
            error.message
        ));
    }
    if !problems.is_empty() {
        match &mut done.answer.outcome {
            Outcome::Degraded { missing, .. } => missing.extend(problems),
            Outcome::Ok(_) | Outcome::Empty(_) => {
                done.answer.outcome = Outcome::Degraded {
                    value: done.answer.value().expect("completed write").clone(),
                    missing: problems,
                };
            }
            Outcome::Error(_) | Outcome::ErrorAfter { .. } => unreachable!("checked write"),
        }
    }
    Ok(done)
}

fn send_new(
    done: &mut StepDone,
    call: &Call<'_>,
    mut sends: Vec<Marker>,
    problems: &mut Vec<String>,
) -> Result<(), Failure> {
    let Some(reply) = done.answer.value() else {
        return Ok(());
    };
    let revision = match reply {
        StepAnswer::Wrote(write) => write.id.clone(),
        StepAnswer::WroteEach(write) if write.written > 0 => write
            .id
            .clone()
            .ok_or_else(|| Failure::internal("written annotation has no identity"))?,
        StepAnswer::Revised(write) if write.written > 0 => {
            // Use the accepted bases even on retry, when the current text
            // already includes the new markers.
            let reader = call.reader()?;
            let accepted = call
                .accepted_line
                .ok_or_else(|| Failure::internal("edit has no accepted line"))?;
            let result = accepted
                .receipt(&reader, call)?
                .ok_or_else(|| Failure::internal("edit has no committed bases"))?;
            let UserWrite::ReviseAnnotations { bases, .. } = result.request.write else {
                return Err(Failure::internal("edit was not a revision"));
            };
            for base in bases {
                let previous = reader
                    .annotation(&base)?
                    .ok_or_else(|| Failure::not_found(format!("no annotation {base}")))?;
                for old in markers(previous.fact.text().unwrap_or_default()) {
                    sends.retain(|m| {
                        m.address != old.address
                            || m.message != old.message
                            || m.occurrence != old.occurrence
                    });
                }
            }
            write.id.clone()
        }
        StepAnswer::Sent(report) if !report.reached.is_empty() => call.request_id.to_owned(),
        _ => return Ok(()),
    };
    for marker in sends {
        let key = canonical_json::canonical_hash(
            "polylogue-authored-send",
            &(
                &revision,
                &marker.address,
                &marker.message,
                marker.occurrence,
            ),
        )
        .map_err(Failure::internal)?;
        let id = format!("marker-{}", key.to_hex());
        let one = Call {
            request_id: &id,
            ..*call
        };
        match deliver(&one, &marker) {
            Ok(reply) => {
                if let Some(report) = reply.value() {
                    done.answer
                        .envelope
                        .notes
                        .push(crate::cli::print::sent(report, TextStyle::Plain));
                }
                if let Outcome::Degraded { missing, .. } = &reply.outcome {
                    problems.extend_from_slice(missing);
                }
                if let Some(error) = reply.failure() {
                    problems.push(format!("send to {}: {}", marker.address, error.message));
                }
                done.answer.envelope.notes.extend(reply.envelope.notes);
            }
            Err(error) => problems.push(format!("send to {}: {}", marker.address, error.message)),
        }
    }
    Ok(())
}

fn deliver(
    call: &Call<'_>,
    marker: &Marker,
) -> Result<Answer<crate::protocol::acts::SendReport>, Failure> {
    let address = marker.address.as_str();
    if address.is_empty() || marker.message.trim().is_empty() {
        return Err(Failure::bad_request(
            "a send needs an address and a message",
        ));
    }
    let (target, running_only) = if member_alias(address).is_some() {
        // Keep the spelling until the ordinary send has checked for an
        // earlier acceptance. A changed alias must never redirect a retry.
        (address.to_owned(), false)
    } else if let Some(reference) = named(address) {
        let Reference::Session(session) = whole_session(reference, &call.reader()?)? else {
            return Err(Failure::bad_request("a send reference must name a session"));
        };
        (session.to_string(), false)
    } else {
        // A query never gains authority to resume a session, even if just
        // one session matches. The send path records its resolved recipients.
        if address.starts_with("role:") {
            return Err(Failure::bad_request(
                "a send needs a session, member or sessions query",
            ));
        }
        (address.to_owned(), true)
    };
    verbs::act::send(
        &SendStep {
            text: marker.message.clone(),
            ..SendStep::default()
        },
        &[target],
        call,
        running_only,
    )
}
