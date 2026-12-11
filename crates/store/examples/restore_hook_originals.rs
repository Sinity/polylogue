//! Offline promotion of the hook compaction's archived original maps.
//! Metadata validation can run without opening an archive at all.

#[path = "restore_hook_originals/maps.rs"]
mod maps;

use polylogue_store::Archive;
use polylogue_store::archive::writer::{ArchiveWriter, HookOriginal};
use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [check, maps] if check == "--check" => run(Path::new(maps), None),
        [restore, maps, archive] if restore == "--restore" => {
            run(Path::new(maps), Some(Path::new(archive)))
        }
        _ => Err("usage: restore_hook_originals --check MAPS | --restore MAPS ARCHIVE_HOME".into()),
    }
}

fn run(maps: &Path, target: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let expected = maps::counts(maps)?;
    let originals = maps::originals(maps)?;
    let archive = target
        .map(|root| {
            if !Archive::at(root).paths().inputs_db().is_file() {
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
