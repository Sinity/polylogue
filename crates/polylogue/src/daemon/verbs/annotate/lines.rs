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

fn statement(text: &str) -> Result<NewAnnotation, String> {
    let statement: NewAnnotation = serde_json::from_str(text).map_err(|e| e.to_string())?;
    polylogue_store::annotations::check_statement(&statement).map_err(|e| e.to_string())?;
    Ok(statement)
}

fn parse(input: &str) -> Batch {
    let mut batch = Batch::default();
    for (index, text) in input.lines().enumerate() {
        if text.trim().is_empty() {
            continue;
        }
        let line = index + 1;
        match statement(text) {
            Ok(row) => {
                batch.accepted.push(line);
                batch.annotations.push(row);
            }
            Err(reason) => batch.refused.push(LineRefusal { line, reason }),
        }
    }
    batch
}

impl Verb for ImportLines {
    type Step = ImportLinesStep;
    const NAME: &'static str = "import-lines";
    const ROWS: RowRule = RowRule::Any;
    const ACCESS: ToolAccess = ToolAccess::Write;
    fn run(step: ImportLinesStep, _: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let Batch {
            annotations,
            accepted,
            refused,
        } = parse(&step.lines);
        if annotations.is_empty() {
            return Ok(command_surface::Answer::empty(StepAnswer::Annotated {
                outcome: None,
                accepted,
                refused,
            })
            .into());
        }
        let mut done = write_once(call, |_, _| {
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
    fn would(step: &ImportLinesStep, _: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        let batch = parse(&step.lines);
        Ok(format!(
            "would submit {} annotation lines in one request, refusing {} invalid lines",
            batch.accepted.len(),
            batch.refused.len()
        ))
    }
}
