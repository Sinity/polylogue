//! Offline promotion of the hook compaction's archived original maps.
//! Metadata validation can run without opening an archive at all.

#[path = "restore_hook_originals/maps.rs"]
mod maps;
#[path = "restore_hook_originals/selection.rs"]
mod selection;

use polylogue_store::Archive;
use polylogue_store::archive::writer::{
    ArchiveWriter, HookCarrierSelection, HookCompaction, HookOriginal,
};
use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [check, maps] if check == "--check" => run(Path::new(maps), None),
        [restore, maps, archive] if restore == "--restore" => {
            run(Path::new(maps), Some(Path::new(archive)))
        }
        [replace, maps, selection, archive] if replace == "--replace" => {
            replace_compaction(Path::new(maps), Path::new(selection), Path::new(archive))
        }
        [select] if select == "--select" => selection::run(),
        _ => Err("usage: restore_hook_originals --check MAPS | --restore MAPS ARCHIVE_HOME | --select | --replace MAPS CARRIER_SELECTION COPIED_ARCHIVE_HOME".into()),
    }
}

fn replace_compaction(maps: &Path, selection: &Path, root: &Path) -> Result<(), Box<dyn Error>> {
    let (expected_inputs, expected_sightings) = maps::counts(maps)?;
    let carriers: Vec<HookCarrierSelection> =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(selection)?))?;
    let mut rows = maps::originals(maps)?;
    let mut sightings = 0;
    let mut complete = false;
    let originals = std::iter::from_fn(move || {
        if let Some(row) = rows.next() {
            return Some(
                row.inspect(|original| {
                    sightings += original.observations.len();
                })
                .map_err(|error| polylogue_store::StoreError::Invalid(error.to_string())),
            );
        }
        if !std::mem::replace(&mut complete, true) && sightings != expected_sightings {
            return Some(Err(polylogue_store::StoreError::Invalid(format!(
                "map has {sightings} observations, expected {expected_sightings}"
            ))));
        }
        None
    });
    if !polylogue_store::paths::HomePaths::of(root)
        .inputs_db()
        .is_file()
    {
        return Err(format!("{} has no input catalog", root.display()).into());
    }
    let (archive, _lock) = Archive::open_or_create(root)?;
    let writer = ArchiveWriter::start(&archive, Default::default())?;
    let committed = writer.sender().replace_hook_compaction(HookCompaction {
        originals: Box::new(originals),
        original_count: expected_inputs,
        carriers,
    })?;
    println!(
        "inputs commit {}: {:?}",
        committed.position.inputs, committed.outcome
    );
    Ok(())
}

fn run(maps: &Path, target: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let expected = maps::counts(maps)?;
    let originals = maps::originals(maps)?;
    let archive = target
        .map(|root| {
            if !polylogue_store::paths::HomePaths::of(root)
                .inputs_db()
                .is_file()
            {
                return Err(format!("{} has no input catalog", root.display()).into());
            }
            Ok::<_, Box<dyn Error>>(Archive::open_or_create(root)?)
        })
        .transpose()?;
    let writer = archive
        .as_ref()
        .map(|(archive, _lock)| ArchiveWriter::start(archive, Default::default()))
        .transpose()?;
    let mut batch = Vec::with_capacity(512);
    let mut restored = 0;
    let mut inputs = 0;
    let mut observations = 0;
    for original in originals {
        let original = original?;
        observations += original.observations.len();
        inputs += 1;
        if let Some(writer) = &writer {
            batch.push(original);
            if batch.len() == batch.capacity() {
                restored += restore(writer, &mut batch)?;
            }
        }
    }
    if (inputs, observations) != expected {
        return Err(format!(
            "map row counts differ from membership: {inputs} inputs, {observations} observations"
        )
        .into());
    }
    if let Some(writer) = &writer
        && !batch.is_empty()
    {
        restored += restore(writer, &mut batch)?;
    }
    println!("{inputs} original inputs, {observations} observations, {restored} newly restored");
    Ok(())
}

fn restore(
    writer: &ArchiveWriter,
    batch: &mut Vec<HookOriginal>,
) -> polylogue_store::Result<usize> {
    let group = std::mem::replace(batch, Vec::with_capacity(batch.capacity()));
    let committed = writer.sender().restore_hook_originals(group)?;
    Ok(committed
        .outcome
        .iter()
        .filter(|row| !row.already_stored)
        .count())
}
