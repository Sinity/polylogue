//! `save --arms`: the rows of a result dealt to the arms of an experiment
//! (docs/studies.md, Experiments).
use super::SaveStep;
use crate::daemon::Failure;
use polylogue_model::saved_result::{ARM, ASSIGNMENT};
use polylogue_query::{ColKind, Column, SavedResultSource};
use serde_json::{Value, json};

/// The seed of a line that names none.
const SEED: u64 = 1;

pub(super) fn check(step: &SaveStep) -> Result<(), Failure> {
    let arms = &step.arms;
    if arms.is_empty() {
        return if step.seed.is_some() || step.within.is_some() {
            Err(Failure::bad_request(
                "save --seed and --within deal the rows to arms: save NAME --arms A,B",
            ))
        } else {
            Ok(())
        };
    }
    let distinct: std::collections::BTreeSet<_> = arms.iter().collect();
    if arms.len() < 2
        || distinct.len() != arms.len()
        || !arms
            .iter()
            .all(|arm| polylogue_model::annotation::policy::valid_saved_name(arm))
    {
        return Err(Failure::bad_value(
            "save --arms takes two or more different names of lowercase letters, digits and hyphens",
        ));
    }
    Ok(())
}

/// Gives every kept row its arm. The rows of each block stand in the order
/// of a hash of the seed and the row's identity, and the arms are dealt
/// along the blocks in turn: the row and the seed decide, nobody picks, and
/// the arms differ by one row at most in every block and in the whole.
pub(crate) fn deal(step: &SaveStep, kept: &mut Value) -> Result<(), Failure> {
    if step.arms.is_empty() {
        return Ok(());
    }
    let refused = |problem: &str| Failure::bad_request(format!("save --arms: {problem}"));
    let seed = step.seed.unwrap_or(SEED);
    let columns: Vec<Column> =
        serde_json::from_value(kept["columns"].clone()).map_err(Failure::internal)?;
    if columns.iter().any(|column| column.name == ARM) {
        return Err(refused("the rows already have a column `arm`"));
    }
    if let Some(within) = &step.within
        && !columns.iter().any(|column| column.name == *within)
    {
        return Err(refused(&format!(
            "the rows have no column {within}; keep it with --fields id,{within}"
        )));
    }
    let identities = kept["identities"]
        .as_array()
        .ok_or_else(|| refused("only rows can be dealt, not groups or a summary"))?;
    let rows = kept["rows"]
        .as_array()
        .ok_or_else(|| Failure::internal("a kept result has no rows"))?;
    let mut order: Vec<(String, [u8; 32], usize)> = identities
        .iter()
        .zip(rows)
        .enumerate()
        .map(|(at, (identity, row))| {
            let block = step
                .within
                .as_ref()
                .map_or_else(String::new, |within| row[within].to_string());
            let mut hash = blake3::Hasher::new();
            hash.update(b"polylogue-arms-v1\0");
            hash.update(&seed.to_le_bytes());
            hash.update(identity.to_string().as_bytes());
            (block, *hash.finalize().as_bytes(), at)
        })
        .collect();
    order.sort();
    for (turn, (_, _, at)) in order.into_iter().enumerate() {
        kept["rows"][at][ARM] = json!(step.arms[turn % step.arms.len()]);
    }
    let arm = Column {
        name: ARM.into(),
        kind: ColKind::Text,
        reference: None,
    };
    let declared = SavedResultSource::summary_output(std::slice::from_ref(&arm)).fields;
    kept["columns"]
        .as_array_mut()
        .ok_or_else(|| Failure::internal("a kept result has no columns"))?
        .push(json!(arm));
    let metadata = &mut kept["output_metadata"];
    if let Some(fields) = metadata["rows"]["fields"].as_array_mut() {
        fields.extend(declared.iter().map(|field| json!(field)));
    }
    let mut said = format!("{} by seed {seed}", step.arms.join(", "));
    if let Some(within) = &step.within {
        said.push_str(&format!(" within {within}"));
    }
    metadata["basis"][ASSIGNMENT] = json!(said);
    Ok(())
}
