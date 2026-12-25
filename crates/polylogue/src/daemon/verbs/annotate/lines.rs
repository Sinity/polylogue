//! New statements, with authorship supplied only by the accepting channel.
use super::*;
use crate::protocol::{line::LineRefusal, steps::ImportLinesStep};

pub(crate) struct ImportLines;

#[derive(Default)]
struct Batch {
    annotations: Vec<NewAnnotation>,
    accepted: Vec<usize>,
    refused: Vec<LineRefusal>,
}

/// One line's statement. A link to `line:N` is to the record an earlier
/// line of the same input becomes; `written` gives that record.
fn statement(
    text: &str,
    written: &dyn Fn(usize) -> Option<String>,
) -> Result<NewAnnotation, String> {
    let mut statement: NewAnnotation = if text.contains("\"line:") {
        let mut value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let links = value
            .get_mut("links")
            .and_then(|links| links.as_array_mut());
        for reference in links
            .into_iter()
            .flatten()
            .filter_map(|link| link.get_mut("reference"))
        {
            let Some(number) = reference
                .as_str()
                .and_then(|reference| reference.strip_prefix("line:"))
            else {
                continue;
            };
            let record = number.parse().ok().and_then(written).ok_or_else(|| {
                format!("line:{number} is no earlier line of this input that can be written")
            })?;
            *reference = record.into();
        }
        serde_json::from_value(value)
    } else {
        serde_json::from_str(text)
    }
    .map_err(|e| e.to_string())?;
    // A record of a study that names nothing else is about the study, as a
    // note on it is.
    if !statement
        .links
        .iter()
        .any(|link| link.role == LinkRole::About)
        && let Some(study) = statement.links.iter().find(|link| {
            link.role == LinkRole::Scope && matches!(link.reference, Reference::Study(_))
        })
    {
        let reference = study.reference.clone();
        statement.links.push(NewAnnotationLink {
            role: LinkRole::About,
            reference,
        });
    }
    polylogue_store::annotations::check_statement(&statement).map_err(|e| e.to_string())?;
    Ok(statement)
}

/// What one line of an input gives.
pub(super) enum Input {
    Text(String),
    Statement(Result<NewAnnotation, String>),
}

pub(super) type Read = (usize, Input);

fn read(input: &str) -> Vec<Read> {
    input
        .lines()
        .enumerate()
        .filter(|(_, text)| !text.trim().is_empty())
        .map(|(index, text)| (index + 1, Input::Text(text.to_owned())))
        .collect()
}

/// Sorts the statements that can be written from the ones that cannot.
fn check(read: Vec<Read>, call: &Call<'_>) -> Result<Batch, Failure> {
    let reader = call.reader()?;
    let mut batch = Batch::default();
    for (line, input) in read {
        // The writer numbers the records of a request from 1.
        let written = |earlier: usize| {
            let at = batch.accepted.iter().position(|line| *line == earlier)?;
            let id = format!("{}.{}", call.request_id, at + 1);
            Some(format!("annotation:{id}@{id}"))
        };
        let read = match input {
            Input::Text(text) => statement(&text, &written),
            Input::Statement(read) => read,
        };
        let statement = match read {
            Ok(statement) => statement,
            Err(reason) => {
                batch.refused.push(LineRefusal { line, reason });
                continue;
            }
        };
        // A field can be defined earlier in this same batch; its answers
        // are then checked when the batch is written.
        let defined_here = batch
            .annotations
            .iter()
            .any(|earlier| earlier.kind == AnnotationKind::Field && earlier.key == statement.key);
        if statement.kind == AnnotationKind::Value
            && !defined_here
            && let Err(error) = reader.check_answer(&statement)
        {
            match error {
                polylogue_store::StoreError::Refused(reason) => {
                    batch.refused.push(LineRefusal {
                        line,
                        reason: reason.to_string(),
                    });
                    continue;
                }
                other => return Err(other.into()),
            }
        }
        batch.accepted.push(line);
        batch.annotations.push(statement);
    }
    Ok(batch)
}

/// Writes the good statements in one request and names the bad ones.
pub(super) fn write_checked(read: Vec<Read>, call: &Call<'_>) -> Result<StepDone, Failure> {
    let Batch {
        annotations,
        accepted,
        refused,
    } = check(read, call)?;
    if annotations.is_empty() {
        return Ok(command_surface::Answer::empty(StepAnswer::Annotated {
            outcome: None,
            accepted,
            refused,
        })
        .into());
    }
    let mut done = write_once(call, |_| {
        Ok(UserWrite::Assert {
            annotations: annotations.clone(),
        })
    })?;
    done.answer = done.answer.map(|answer| {
        let StepAnswer::Wrote(outcome) = answer else {
            unreachable!("an assertion produces one write receipt")
        };
        StepAnswer::Annotated {
            outcome: Some(outcome),
            accepted,
            refused,
        }
    });
    Ok(done)
}

/// What [`write_checked`] would do with these `things`.
pub(super) fn would_write(
    read: Vec<Read>,
    things: &str,
    call: &Call<'_>,
) -> Result<String, Failure> {
    let batch = check(read, call)?;
    Ok(format!(
        "would submit {} {things} in one request, refusing {} invalid lines",
        batch.accepted.len(),
        batch.refused.len()
    ))
}

impl Verb for ImportLines {
    type Step = ImportLinesStep;
    const ROWS: RowRule = RowRule::Any;
    fn run(step: ImportLinesStep, _: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        write_checked(read(&step.lines), call)
    }
    fn would(step: &ImportLinesStep, _: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        would_write(read(&step.lines), "annotation lines", call)
    }
}
