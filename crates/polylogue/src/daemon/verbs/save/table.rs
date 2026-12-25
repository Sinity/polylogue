//! `save --table`: a table a program outside made, kept like a result of a
//! query, with the program's hash and what it read
//! (docs/saved-queries.md, Tables from outside).
use super::{SaveStep, StepDone, handlers, reply};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use polylogue_model::saved_result::{Origin, Program};
use polylogue_model::{Reference, Timestamp};
use polylogue_query::ast::Unit;
use polylogue_query::{ColKind, Column};
use serde_json::{Map, Value, json};

/// The column that names the row a line is about.
const TARGET: &str = "target";

pub(super) struct Table {
    origin: Origin,
    columns: Vec<Column>,
    pub(super) rows: Vec<Map<String, Value>>,
    about: Option<About>,
}

/// The rows of the archive the lines are about: their unit and identities.
type About = (Unit, Vec<Vec<Value>>);

fn bad(problem: impl std::fmt::Display) -> Failure {
    Failure::bad_value(format!("save --table: {problem}"))
}

/// The unit a reference names a row of, and the row's identity in it.
fn identity(target: &Reference) -> Option<(Unit, Vec<Value>)> {
    Some(match target {
        Reference::Session(id) => (Unit::Sessions, vec![id.to_string().into()]),
        Reference::Message(id) => (Unit::Messages, vec![id.to_string().into()]),
        Reference::Document(id) => (Unit::Documents, vec![id.to_string().into()]),
        Reference::Block { message, n } => {
            (Unit::Blocks, vec![message.to_string().into(), (*n).into()])
        }
        _ => return None,
    })
}

fn kind(value: &Value) -> Option<ColKind> {
    match value {
        Value::Null => None,
        Value::Bool(_) => Some(ColKind::Bool),
        Value::Number(_) => Some(ColKind::Number),
        Value::String(_) => Some(ColKind::Text),
        Value::Array(_) | Value::Object(_) => Some(ColKind::Json),
    }
}

impl Table {
    pub(super) fn read(
        step: &SaveStep,
        text: &str,
        reader: &polylogue_store::Reader<'_>,
    ) -> Result<Self, Failure> {
        if step.watch || step.denominator.is_some() || !step.arms.is_empty() || step.places() {
            return Err(bad(
                "a table takes a name, --program and --input, no other option",
            ));
        }
        if let Some(name) = &step.name
            && !polylogue_model::annotation::policy::valid_saved_name(name)
        {
            return Err(bad(format!("{name:?} is not a name for a result")));
        }
        let program: Program = step
            .program
            .as_deref()
            .ok_or_else(|| bad("name the program that made it: --program FILE"))?
            .parse()
            .map_err(bad)?;
        let inputs = step
            .input
            .iter()
            .map(|input| {
                let mut reference = Reference::parse(input).map_err(bad)?;
                // The name goes to a newer result later; the table was made
                // from this one.
                if let Reference::Result { id, row: None } = &mut reference {
                    *id = reader.saved_result_id(id)?;
                }
                if matches!(
                    reference,
                    Reference::Result { row: None, .. }
                        | Reference::Query { .. }
                        | Reference::Run(_)
                ) {
                    Ok(reference)
                } else {
                    Err(bad(format!("{input} is not a result:, query: or run:")))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut columns: Vec<(String, Option<ColKind>)> = Vec::new();
        let mut rows = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let row: Map<String, Value> = serde_json::from_str(line)
                .map_err(|error| bad(format!("line {}: {error}", index + 1)))?;
            for (name, value) in &row {
                let given = kind(value);
                match columns.iter_mut().find(|(known, _)| known == name) {
                    None => columns.push((name.clone(), given)),
                    Some((_, known @ None)) => *known = given,
                    Some((_, Some(known))) if given.is_some_and(|given| given != *known) => {
                        return Err(bad(format!(
                            "line {}: {name:?} holds another type than in the lines before",
                            index + 1
                        )));
                    }
                    Some(_) => {}
                }
            }
            rows.push(row);
        }
        let about = Self::about(&mut rows, reader)?;
        // Rows named by one ID carry it, so that they join on it.
        if let Some((_, ids)) = &about
            && ids.iter().all(|id| id.len() == 1)
            && !columns.iter().any(|(name, _)| name == "id")
        {
            for (row, id) in rows.iter_mut().zip(ids) {
                row.insert("id".into(), id[0].clone());
            }
            columns.insert(0, ("id".into(), Some(ColKind::Text)));
        }
        Ok(Self {
            origin: Origin { program, inputs },
            columns: columns
                .into_iter()
                .map(|(name, kind)| Column {
                    name,
                    kind: kind.unwrap_or(ColKind::Text),
                    reference: None,
                })
                .collect(),
            rows,
            about,
        })
    }

    /// The rows the lines are about, when each line names one of one unit.
    fn about(
        rows: &mut [Map<String, Value>],
        reader: &polylogue_store::Reader<'_>,
    ) -> Result<Option<About>, Failure> {
        let mut found: Option<About> = None;
        if !rows.iter().any(|row| row.contains_key(TARGET)) {
            return Ok(None);
        }
        for (index, row) in rows.iter_mut().enumerate() {
            let named = row
                .get(TARGET)
                .and_then(Value::as_str)
                .ok_or_else(|| bad(format!("row {}: no target, and others have one", index + 1)))?;
            let target = Reference::parse(named).map_err(bad)?;
            let target = reader.answered_row(target)?;
            let (unit, id) = identity(&target).ok_or_else(|| {
                bad(format!(
                    "row {}: {named} is not a session, message, document, block or tool call",
                    index + 1
                ))
            })?;
            row.insert(TARGET.into(), target.to_string().into());
            let (first, ids) = found.get_or_insert_with(|| (unit, Vec::new()));
            if *first != unit {
                return Err(bad(format!(
                    "row {}: a target of {}, and earlier ones of {}",
                    index + 1,
                    unit.name(),
                    first.name()
                )));
            }
            ids.push(id);
        }
        Ok(found)
    }

    /// The body a saved result is stored from, as a query's reply gives it.
    fn body(self) -> (Value, Origin) {
        let (unit, shape, identities) = match self.about {
            Some((unit, ids)) => (unit, "rows", Some(ids)),
            None => (Unit::Results, "groups", None),
        };
        let mut body = json!({
            "unit": unit.name(),
            "shape": shape,
            "columns": self.columns,
            "rows": self.rows,
            "output_metadata": {"basis": {
                format!("program {}", self.origin.program.name): self.origin.program.blake3,
            }},
        });
        if let Some(ids) = identities {
            body["identities"] = json!(ids);
        }
        (body, self.origin)
    }
}

pub(super) fn save(step: &SaveStep, call: &Call<'_>) -> Result<StepDone, Failure> {
    let accepted = call
        .accepted_line
        .ok_or_else(|| Failure::internal("Save has no accepted line"))?;
    let reader = call.reader()?;
    if let Some(receipt) = accepted.receipt(&reader, call)? {
        return reply(command_surface::Answer::ok(receipt.committed), call, None);
    }
    let table = Table::read(step, step.table.as_deref().unwrap_or_default(), &reader)?;
    let (body, origin) = table.body();
    let position = crate::daemon::query::read_position(&reader)?;
    let now: Timestamp = call.context()?.clock.now.into();
    let scope = reader.scope_token();
    drop(reader);
    let write = polylogue_model::user::Save {
        name: step.name.clone(),
        query: String::new(),
        denominator: None,
        rows_json: body.to_string(),
        read_position: json!({"now": now, "position": position}).to_string(),
        origin: Some(origin),
        watch: None,
        outcomes: None,
    };
    reply(handlers::submit_save(write, scope, call), call, None)
}
