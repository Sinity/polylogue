//! One SSE batch of change references, prepared before delivery.
use super::Failure;
use polylogue_model::ReadPosition;
use polylogue_query::Options;
use polylogue_store::Reader;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};

/// Positions on event lines stay at the previous completed batch. Only
/// `Complete` gives a new position, after every preceding line.
#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Line {
    Begin {
        position: Option<String>,
        index_instance: String,
        replacement: bool,
        index_instance_changed: bool,
    },
    Change {
        position: Option<String>,
        component: Component,
        change: Value,
    },
    Complete {
        position: String,
        count: u64,
        replacement: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Component {
    Archive,
    Index,
}

fn write(file: &mut File, line: Line) -> Result<(), Failure> {
    let name = match &line {
        Line::Begin { .. } => "begin",
        Line::Change { .. } => "record",
        Line::Complete { .. } => "complete",
    };
    crate::protocol::stream::event(file, name, &line).map_err(Failure::io)
}

fn check_change(
    change: &Value,
    component: Component,
    target: &ReadPosition,
) -> Result<(), Failure> {
    let kind = change["kind"].as_str();
    let allowed = match component {
        Component::Archive => matches!(kind, Some("annotation" | "delivery")),
        Component::Index => matches!(kind, Some("session" | "removed")),
    };
    let bound = match component {
        // Annotations and deliveries are counted by authored.db's commits.
        Component::Archive => target.authored,
        Component::Index => target.index,
    };
    if !allowed
        || !change["ref"].as_str().is_some_and(|s| !s.is_empty())
        || !change["seq"].as_i64().is_some_and(|n| n >= 0 && n <= bound)
    {
        return Err(Failure::new(
            polylogue_model::Code::Internal,
            "a change reference is outside its declared component or view",
        ));
    }
    Ok(())
}

/// Prepare every row before delivery, releasing the reader before network writes.
pub(crate) fn prepare_with(
    reader: &Reader<'_>,
    after: Option<&str>,
    clock: &query_language::time::Clock,
    mut file: File,
) -> Result<File, Failure> {
    let previous = after
        .map(|s| {
            ReadPosition::parse(s).ok_or_else(|| {
                Failure::bad_value(
                    "after takes a position INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES",
                )
            })
        })
        .transpose()?;
    let target = reader.read_position()?;
    let index_instance_changed = previous
        .as_ref()
        .is_some_and(|p| p.index_instance != target.index_instance);
    let replacement = previous.is_none() || index_instance_changed;
    // The archive's numbers survive an index rebuild; the index's own do not.
    if previous.as_ref().is_some_and(|p| {
        (!index_instance_changed && p.index > target.index)
            || p.inputs > target.inputs
            || p.authored > target.authored
            || p.queries > target.queries
    }) {
        return Err(Failure::bad_request(
            "the change position is ahead of the archive",
        ));
    }
    let position = previous.as_ref().map(ToString::to_string);
    write(
        &mut file,
        Line::Begin {
            position: position.clone(),
            index_instance: target.index_instance.clone(),
            replacement,
            index_instance_changed,
        },
    )?;
    // Archive local order is meaningful only within authored.db. Index-side
    // references follow as a separate component, never a combined chronology.
    // Annotations and deliveries are numbered by authored.db's commits, which
    // an index rebuild leaves as they are, so the archive component continues
    // from the position's authored part; only a first read lists them all.
    // The index component is replaced whole when the index was rebuilt.
    let components = [
        (
            Component::Archive,
            "(kind:annotation OR kind:delivery)",
            previous.is_none(),
        ),
        (
            Component::Index,
            if replacement {
                "kind:session"
            } else {
                "(kind:session OR kind:removed)"
            },
            replacement,
        ),
    ];
    let mut count = 0_u64;
    for (component, condition, whole) in components {
        let after = if whole {
            String::new()
        } else {
            format!(
                " AND after:{}",
                position.as_deref().expect("delta has a prior position")
            )
        };
        let text = format!("feed where {condition}{after} | sort by seq, kind, ref");
        // This fixed internal query has neither saved sources nor kept
        // results, so compilation need not load either archive-wide catalog.
        let opts = Options {
            clock: clock.clone(),
            origins: Vec::new(),
            page_size: None,
            random_seed: Some(0),
            embeddings: false,
            self_session: None,
            here: None,
            seen_marks_of: None,
            saved: Default::default(),
            fields: Vec::new(),
            saved_results: Default::default(),
            provider_catalog: None,
        };
        let program = polylogue_store::query::compile(&text, &opts)?;
        reader.visit_query_values(
            &program,
            None,
            |change| -> Result<std::ops::ControlFlow<()>, Failure> {
                check_change(&change, component, &target)?;
                count = count
                    .checked_add(1)
                    .ok_or_else(|| Failure::io("change count exhausted"))?;
                write(
                    &mut file,
                    Line::Change {
                        position: position.clone(),
                        component,
                        change,
                    },
                )?;
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )?;
    }
    write(
        &mut file,
        Line::Complete {
            position: target.to_string(),
            count,
            replacement,
        },
    )?;
    file.flush().map_err(Failure::io)?;
    file.seek(SeekFrom::Start(0)).map_err(Failure::io)?;
    Ok(file)
}

#[cfg(test)]
mod tests;
