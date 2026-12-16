//! Classifies exact matches from a replay of the original converter.
//! The caller proves the replay against the frozen carrier bytes before using
//! its selection. This step decides which of those matches have a replacement
//! in the ordinary original reading.

use polylogue_model::{BlobHash, Event, Json};
use polylogue_sources::hook_spool;
use polylogue_store::archive::writer::HookCarrierSelection;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, stdin, stdout};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Match {
    carrier: BlobHash,
    carrier_start: u64,
    original_path: String,
    original_start: u64,
    original: String,
    converted: String,
}

pub(super) fn run() -> Result<(), Box<dyn Error>> {
    let mut inputs = BTreeMap::new();
    let mut selected = 0u64;
    let mut retained = BTreeMap::new();
    for line in stdin().lock().lines() {
        let row: Match = serde_json::from_str(&line?)?;
        let end = row
            .carrier_start
            .checked_add(row.converted.len() as u64)
            .ok_or("carrier range overflows")?;
        let (last_end, excluded): &mut (u64, Vec<[u64; 2]>) =
            inputs.entry(row.carrier).or_default();
        if row.carrier_start != *last_end || !row.converted.ends_with('\n') {
            return Err("converter stream is missing an exact carrier record".into());
        }
        *last_end = end;
        match replacement(&row) {
            Ok(()) => {
                selected += 1;
                if let Some(last) = excluded.last_mut()
                    && last[1] == row.carrier_start
                {
                    last[1] = end;
                } else {
                    excluded.push([row.carrier_start, end]);
                }
            }
            Err(reason) => *retained.entry(reason).or_insert(0u64) += 1,
        }
    }
    let selection: Vec<_> = inputs
        .into_iter()
        .filter(|(_, (_, excluded))| !excluded.is_empty())
        .map(|(input, (_, excluded_ranges))| HookCarrierSelection {
            input,
            excluded_ranges,
        })
        .collect();
    eprintln!("{selected} replaced records, retained {retained:?}");
    serde_json::to_writer(stdout().lock(), &selection)?;
    Ok(())
}

fn replacement(row: &Match) -> Result<(), &'static str> {
    let original = event(
        Path::new(&row.original_path),
        &row.original,
        row.original_start,
        true,
    );
    let converted = event(
        Path::new("carrier.ndjson"),
        &row.converted,
        row.carrier_start,
        false,
    );
    let Some(mut converted) = converted else {
        // No visible event is lost by retaining the record's diagnostics.
        return Err("carrier has no event");
    };
    let Some(mut original) = original else {
        return Err("original has no event");
    };
    if original.session != converted.session || original.kind != converted.kind {
        return Err("changed session or kind");
    }
    if original.at.is_none() && converted.at.is_some() {
        return Err("time only available on carrier");
    }
    // The exact converter replay is the witness connecting these records.
    // Prefer the original clock to the converter's computed at_ns wrapper.
    // A payload's own at_ns field is source data and needs separate review.
    // Retention counts use fixed reasons, never excerpts of a source record.
    let Ok(source) = serde_json::from_str::<Json>(&row.original) else {
        return Err("unreadable original");
    };
    if source.pointer("/payload/at_ns").is_some() && original.data != converted.data {
        return Err("payload time changed");
    }
    if let Some(map) = original.data.as_object_mut() {
        map.remove("at_ns");
    }
    if let Some(map) = converted.data.as_object_mut() {
        map.remove("at_ns");
    }
    if original.data != converted.data {
        return Err("changed event data");
    }
    Ok(())
}

fn event(path: &Path, body: &str, offset: u64, original: bool) -> Option<Event> {
    let parser = hook_spool::open_archived(path, original, Default::default())?;
    let (steps, _) = parser.steps(None, body.as_bytes(), offset, true).ok()?;
    let [step] = steps.as_slice() else {
        return None;
    };
    let [event] = step.output.events.as_slice() else {
        return None;
    };
    (step.counts.records == 1).then(|| event.event.clone())
}
