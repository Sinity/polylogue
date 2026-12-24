//! Fields and answers: `field` words a question asked of rows, `set`
//! answers it for the selected rows, `sheet` hands out the rows its caller
//! has not answered yet, and `fill` takes many answers back
//! (docs/studies.md, Fields and values).
use super::lines::write_checked;
use super::*;
use crate::daemon::verbs::{LineSubject, read};
use crate::protocol::line::{OtherAnswer, Sheet as SheetAnswer, SheetField, SheetRow};
use crate::protocol::steps::{FieldStep, FillStep, ReadStep, SetStep, SheetStep};
use polylogue_model::annotation::fields::Field as Definition;

fn answer(
    field: &str,
    value: Option<Value>,
    cannot_say: Option<String>,
    why: Option<String>,
    evidence: &[String],
) -> Result<NewAnnotation, String> {
    let value = match (value.filter(|value| !value.is_null()), cannot_say) {
        (Some(value), None) => match why {
            Some(why) => serde_json::json!({"value": value, "rationale": why}),
            None => serde_json::json!({"value": value}),
        },
        (None, Some(reason)) if why.is_none() => serde_json::json!({"abstain": reason}),
        (None, Some(_)) => return Err("cannot_say already says why".into()),
        _ => return Err("give a value, or cannot_say with the reason there is none".into()),
    };
    Ok(NewAnnotation {
        kind: AnnotationKind::Value,
        key: Some(field.to_owned()),
        value: Some(value),
        valid_until: None,
        links: evidence
            .iter()
            .map(|reference| {
                Ok(NewAnnotationLink {
                    role: LinkRole::Evidence,
                    reference: Reference::parse(reference).map_err(|error| error.to_string())?,
                })
            })
            .collect::<Result<_, String>>()?,
    })
}

/// The rows as answers name them, each once.
fn answered_rows(
    rows: &[Reference],
    reader: &polylogue_store::Reader<'_>,
) -> Result<Vec<Reference>, Failure> {
    let mut seen = std::collections::BTreeSet::new();
    let mut named = Vec::with_capacity(rows.len());
    for row in rows {
        let row = reader.answered_row(row.clone())?;
        if seen.insert(row.clone()) {
            named.push(row);
        }
    }
    Ok(named)
}

pub(crate) struct Set;

fn set(step: &SetStep) -> Result<NewAnnotation, Failure> {
    let (field, value) = match step.answer.split_once('=') {
        Some((field, value)) => (field, Some(Value::String(value.to_owned()))),
        None => (step.answer.as_str(), None),
    };
    answer(
        field.trim(),
        value,
        step.cannot_say.clone(),
        step.why.clone(),
        &step.evidence,
    )
    .map_err(|problem| {
        Failure::bad_request(format!(
            "set takes FIELD=VALUE, or FIELD --cannot-say REASON: {problem}"
        ))
    })
}

impl Verb for Set {
    type Step = SetStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: SetStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let reader = call.reader()?;
        let rows = answered_rows(selection.references()?, &reader)?;
        drop(reader);
        let selection = Selection {
            given: selection.given.clone(),
            resolved: Some(rows),
            query: selection.query.clone(),
            retained: None,
        };
        each(set(&step)?, &selection, call)
    }
    fn would(step: &SetStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        set(step)?;
        Ok(format!(
            "would answer {} for {}",
            step.answer,
            selection.described()
        ))
    }
}

pub(crate) struct Fill;

/// One answer of a `fill`.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AnswerLine {
    target: String,
    field: String,
    #[serde(default)]
    value: Option<Value>,
    #[serde(default)]
    cannot_say: Option<String>,
    #[serde(default)]
    why: Option<String>,
    #[serde(default)]
    evidence: Vec<String>,
}

fn statement(
    line: AnswerLine,
    reader: &polylogue_store::Reader<'_>,
) -> Result<NewAnnotation, String> {
    let mut statement = answer(
        &line.field,
        line.value,
        line.cannot_say,
        line.why,
        &line.evidence,
    )?;
    let target = Reference::parse(&line.target).map_err(|error| error.to_string())?;
    statement.links.push(NewAnnotationLink {
        role: LinkRole::About,
        reference: reader
            .answered_row(target)
            .map_err(|error| error.to_string())?,
    });
    Ok(statement)
}

/// The answers with their line numbers, each read or refused by itself.
fn answers(step: &FillStep, call: &Call<'_>) -> Result<Vec<super::lines::Read>, Failure> {
    let reader = call.reader()?;
    let read = |line: serde_json::Result<AnswerLine>| {
        super::lines::Input::Statement(
            line.map_err(|error| error.to_string())
                .and_then(|line| statement(line, &reader)),
        )
    };
    Ok(step
        .lines
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| (index + 1, read(serde_json::from_str(line))))
        .collect())
}

impl Verb for Fill {
    type Step = FillStep;
    const ROWS: RowRule = RowRule::Any;
    fn run(step: FillStep, _: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        write_checked(answers(&step, call)?, call)
    }
    fn would(step: &FillStep, _: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        super::lines::would_write(answers(step, call)?, "answers", call)
    }
}

pub(crate) struct Field;

/// The definition a `field` step gives, over the `current` one: what the
/// step does not say stays as it is.
fn definition(step: &FieldStep, current: Option<&Definition>) -> Result<Value, Failure> {
    let mut value = match current {
        Some(current) => serde_json::to_value(current).map_err(Failure::internal)?,
        None => serde_json::json!({}),
    };
    let fields = value.as_object_mut().expect("a definition is an object");
    fields.remove("meaning");
    // Another type takes other answers.
    if step.value_type.is_some()
        && step.value_type.as_deref() != fields.get("type").and_then(Value::as_str)
    {
        for name in ["values", "minimum", "maximum"] {
            fields.remove(name);
        }
    }
    let mut put = |name: &str, given: Option<Value>| {
        if let Some(given) = given {
            fields.insert(name.into(), given);
        }
    };
    let number = |text: &Option<String>| {
        text.as_deref()
            .map(|text| {
                serde_json::from_str::<serde_json::Number>(text)
                    .map(Value::Number)
                    .map_err(|error| {
                        Failure::bad_value(format!("{text:?} is not a number: {error}"))
                    })
            })
            .transpose()
    };
    let list = |items: &Vec<String>| (!items.is_empty()).then(|| Value::from(items.clone()));
    put("instruction", step.instruction.clone().map(Value::from));
    put("type", step.value_type.clone().map(Value::from));
    put("values", list(&step.values));
    put("on", list(&step.on));
    put("minimum", number(&step.minimum)?);
    put("maximum", number(&step.maximum)?);
    put("evidence", step.needs_evidence.then_some(Value::Bool(true)));
    put("meaning", step.meaning.clone().map(Value::from));
    for (name, option) in [
        ("instruction", "the instruction its answers follow"),
        ("type", "--type"),
        ("on", "--on UNIT"),
    ] {
        if !fields.contains_key(name) {
            return Err(Failure::bad_request(format!(
                "a new field needs {option}: field GROUP/NAME 'INSTRUCTION' --type enum --values a,b --on sessions"
            )));
        }
    }
    Ok(value)
}

impl Verb for Field {
    type Step = FieldStep;
    const ROWS: RowRule = RowRule::Any;
    fn run(step: FieldStep, _: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        write_once(call, |reader| {
            let current = reader.field(&step.name)?;
            Ok(UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Field,
                    key: Some(step.name.clone()),
                    value: Some(definition(&step, current.as_ref())?),
                    valid_until: None,
                    links: vec![],
                }],
            })
        })
    }
    fn would(step: &FieldStep, _: &Selection, call: &Call<'_>) -> Result<String, Failure> {
        let current = call.reader()?.field(&step.name)?;
        definition(step, current.as_ref())?;
        Ok(match current {
            Some(_) => format!("would word the field {} anew", step.name),
            None => format!("would define the field {}", step.name),
        })
    }
}

pub(crate) struct Sheet;

/// Rows one sheet hands out unless told otherwise.
const ROWS_OF_A_SHEET: usize = 20;

/// A part of the rows, as `K/N`: the same rows for everyone who asks.
fn part(text: &str) -> Result<(u64, u64), Failure> {
    text.split_once('/')
        .and_then(|(part, of)| Some((part.trim().parse().ok()?, of.trim().parse().ok()?)))
        .filter(|(part, of)| (1..=*of).contains(part))
        .ok_or_else(|| {
            Failure::bad_value(format!(
                "--part {text}: a part is K/N, as in 2/5 for the second of five"
            ))
        })
}

fn in_part(target: &Reference, (part, of): (u64, u64)) -> bool {
    let hash = polylogue_model::BlobHash::of(target.to_string().as_bytes()).0;
    let number = u64::from_le_bytes(hash[..8].try_into().expect("a hash has eight bytes"));
    number % of == part - 1
}

impl Verb for Sheet {
    type Step = SheetStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: SheetStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        let part = step.part.as_deref().map(part).transpose()?;
        let author = call.invocation.authorship.author.to_string();
        let reader = call.reader()?;
        if step.fields.is_empty() {
            return Err(Failure::bad_request(
                "sheet needs the fields to answer: sheet --fields GROUP/NAME",
            ));
        }
        let mut fields = Vec::with_capacity(step.fields.len());
        for name in &step.fields {
            let field = reader.field(name)?.ok_or_else(|| {
                Failure::refusal(polylogue_model::Reason::UnknownAnswerField { name: name.clone() })
            })?;
            fields.push((name.clone(), field));
        }
        let mut targets = answered_rows(selection.references()?, &reader)?;
        if let Some(part) = part {
            targets.retain(|target| in_part(target, part));
        }
        let selected = targets.len();
        let limit = step.limit.map_or(ROWS_OF_A_SHEET, |limit| limit.get());
        let mut rows = Vec::new();
        let mut chosen = Vec::new();
        let mut left = 0;
        for target in targets {
            let missing = reader.unanswered(&fields, &target, &author)?;
            if missing.is_empty() {
                continue;
            }
            left += 1;
            if chosen.len() == limit {
                continue;
            }
            let answers = if step.with_answers {
                reader
                    .answers(&step.fields, &target)?
                    .into_iter()
                    .filter(|answer| answer.author != author)
                    .map(|answer| OtherAnswer {
                        field: answer.field,
                        author: answer.author,
                        value: answer.value,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            rows.push(SheetRow {
                target: target.to_string(),
                fields: missing,
                answers,
            });
            chosen.push(target);
        }
        drop(reader);
        let mut sheet = SheetAnswer {
            fields: fields
                .into_iter()
                .map(|(name, field)| SheetField {
                    name,
                    takes: field.takes(),
                    instruction: field.instruction,
                    evidence: field.evidence,
                })
                .collect(),
            rows,
            left,
            selected,
            reading: None,
        };
        if chosen.is_empty() {
            return Ok(command_surface::Answer::empty(StepAnswer::Sheet(Box::new(sheet))).into());
        }
        // What others said of a row, in fields or notes, would steer the answer.
        let material = ReadStep {
            options: polylogue_model::read::ReadOptions {
                view: step.view.unwrap_or_default(),
                hide: vec!["annotations".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        // Answers are asked for only of rows that the page holds.
        loop {
            let handed_out = Selection {
                given: LineSubject::References(chosen.clone()),
                resolved: Some(chosen.clone()),
                query: None,
                retained: None,
            };
            let done = <read::Read as Verb>::run(material.clone(), &handed_out, call)?;
            let mut goes_on = false;
            let answer = done.answer.map(|reading| {
                if let StepAnswer::Read(page) = reading {
                    goes_on = page.document.footer.next.is_some();
                    sheet.reading = Some(page);
                }
            });
            if goes_on && chosen.len() > 1 {
                let fewer = chosen.len() * 2 / 3;
                chosen.truncate(fewer);
                sheet.rows.truncate(fewer);
                continue;
            }
            return Ok(answer.map(|()| StepAnswer::Sheet(Box::new(sheet))).into());
        }
    }
}
