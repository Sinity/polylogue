//! Validate the complete immutable package before any source or authored write.
use super::*;
use polylogue_model::bundle::{Counts, InventoryRecord, MemberKind, Record};
use std::collections::{BTreeMap, BTreeSet};

fn reader(member: &PendingMember) -> std::io::Result<impl Read + use<>> {
    let Received::Prepared(bytes) = &member.body else {
        return Err(std::io::Error::other(
            "a bundle's records and inventory must be plain files",
        ));
    };
    bytes.reader().map_err(std::io::Error::other)
}

fn verify(
    member: &PendingMember,
    file: &polylogue_model::bundle::FileDescriptor,
) -> std::io::Result<()> {
    // Deferred members have already been hashed in full. Their receiving
    // read must agree again before the archive can take them.
    let identity = if matches!(member.body, Received::Prepared(_)) {
        let mut hash = blake3::Hasher::new();
        let size = std::io::copy(&mut reader(member)?, &mut hash)?;
        (polylogue_model::BlobHash(*hash.finalize().as_bytes()), size)
    } else {
        member.identity()
    };
    if identity != (file.hash, file.size) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "bundle member {} differs from its declared hash or size",
                file.path
            ),
        ));
    }
    Ok(())
}
fn stage_record(
    items: &mut polylogue_store::export_items::ExportItems,
    range: std::ops::Range<u64>,
    mut record: Record,
) -> Result<(), String> {
    if let Record::Annotation(annotation) = &mut record {
        annotation.annotation = annotation
            .annotation
            .canonicalized()
            .map_err(|error| error.to_string())?;
    }
    if let Record::Authored(authored) = &record {
        polylogue_store::authored_records::validate(&authored.prepared)
            .map_err(|error| error.to_string())?;
    }
    let Some(reference) = record.reference() else {
        return Err("a bundle contains a second manifest".into());
    };
    let mut key = format!("{}:{}", record.commit().unwrap_or(0), reference);
    if let Record::TextFragment(fragment) = &record {
        // A span is shared by source versions and independent declarations.
        // Keep distinct stated totals and provenance in receiving accounting.
        let raw = serde_json::to_vec(&record).map_err(|error| error.to_string())?;
        key.push_str(&format!(
            ":{}:{}",
            fragment.fragment.content_key(),
            polylogue_model::BlobHash::of(&raw)
        ));
    }
    if let Some(previous) = items.source_item(&key).map_err(|error| error.to_string())? {
        let previous: Record =
            serde_json::from_reader(previous.reader).map_err(|error| error.to_string())?;
        match (&mut record, previous) {
            (Record::Event(current), Record::Event(previous))
                if current.event == previous.event
                    && current.identity.id == previous.identity.id =>
            {
                current.identity.sources.extend(previous.identity.sources);
                current.identity.sources.sort();
                current.identity.sources.dedup();
            }
            (current, previous) if *current == previous => {}
            _ => return Err(format!("bundle has conflicting records for {key}")),
        }
    }
    let raw = serde_json::to_vec(&record).map_err(|error| error.to_string())?;
    items
        .push(range, key.as_bytes().to_vec(), Some(&key), &raw)
        .map_err(|error| error.to_string())
}
fn count(counts: &mut Counts, record: &Record) {
    match record {
        Record::Session(_) => counts.sessions += 1,
        Record::Message(_) => counts.messages += 1,
        Record::Event(_) => counts.events += 1,
        Record::Document(_) => counts.documents += 1,
        Record::Link(_) => counts.links += 1,
        Record::Authored(_) => counts.authored += 1,
        Record::Annotation(_) => counts.annotations += 1,
        Record::TextFragment(_) => counts.text_fragments += 1,
        Record::Alternate(_) => counts.alternates += 1,
        Record::AlternatePart(_) => counts.alternate_parts += 1,
        Record::Blob(_) => counts.blobs += 1,
        Record::Manifest(_) => {}
    }
}

pub(super) fn preflight(members: &mut [PendingMember]) -> std::io::Result<()> {
    let is_bundle_member = |member: &PendingMember| {
        member
            .origin
            .is_some_and(|origin| origin.name == polylogue_sources::polylogue_bundle::ORIGIN)
    };
    let mut primary = Vec::new();
    for (index, member) in members
        .iter()
        .enumerate()
        .filter(|(_, member)| is_bundle_member(member))
    {
        if let Some(manifest) = polylogue_sources::polylogue_bundle::manifest(reader(member)?) {
            primary.push((index, manifest));
        }
    }
    if primary.is_empty() && members.iter().any(is_bundle_member) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "a bundle is missing its primary manifest",
        ));
    }
    if primary.is_empty() {
        return Ok(());
    }
    // A captured blob might itself contain a bundle. Its enclosing
    // manifest decides its role before any nested primary is considered.
    primary.sort_by_key(|(index, _)| members[*index].path.components().count());
    let names: BTreeMap<_, _> = members
        .iter()
        .enumerate()
        .map(|(index, member)| (member.path.clone(), index))
        .collect();
    let mut claimed = BTreeSet::new();
    for (primary, manifest) in primary {
        if claimed.contains(&primary) {
            continue;
        }
        let manifest = manifest
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        let root = members[primary]
            .path
            .parent()
            .unwrap_or(Path::new(""))
            .to_path_buf();
        let mut records = vec![primary];
        // Keep the role with the verified member. Neither the primary nor
        // the inventory can supply a body, even if a record names its hash.
        let mut listed = BTreeMap::from([(primary, None)]);
        if let Some(inventory) = &manifest.inventory {
            let inventory_index = *names.get(&root.join(&inventory.path)).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "bundle inventory is missing",
                )
            })?;
            verify(&members[inventory_index], inventory)?;
            if listed.insert(inventory_index, None).is_some() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "the primary manifest cannot also be its inventory",
                ));
            }
            members[inventory_index].keep();
            let input = std::io::BufReader::new(reader(&members[inventory_index])?);
            for entry in serde_json::Deserializer::from_reader(input).into_iter::<InventoryRecord>()
            {
                let entry = entry.map_err(std::io::Error::other)?;
                entry.file.validate().map_err(|error| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
                })?;
                let index = *names.get(&root.join(&entry.file.path)).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("bundle member {} is missing", entry.file.path),
                    )
                })?;
                if listed.insert(index, Some(entry.kind)).is_some() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "bundle inventory repeats a member or lists its primary/inventory",
                    ));
                }
                verify(&members[index], &entry.file)?;
                if entry.kind == MemberKind::Records {
                    records.push(index);
                    members[index].origin = polylogue_sources::origin::by_name(
                        polylogue_sources::polylogue_bundle::ORIGIN,
                    );
                } else {
                    members[index].keep();
                }
            }
        }
        let mut staged =
            polylogue_store::export_items::ExportItems::new().map_err(std::io::Error::other)?;
        for index in records {
            let mut first = index == primary;
            let mut reader = std::io::BufReader::new(reader(&members[index])?);
            polylogue_sources::polylogue_bundle::visit(&mut reader, |range, record, _| {
                if first {
                    first = false;
                    if matches!(record, Record::Manifest(_)) {
                        return Ok(());
                    }
                    return Err("bundle primary does not start with its manifest".into());
                }
                if matches!(record, Record::Alternate(_) | Record::AlternatePart(_)) {
                    return Err(
                        "bundle alternate restoration requires the historical alternate import"
                            .into(),
                    );
                }
                if let Record::Blob(blob) = &record {
                    let member = *names
                        .get(&root.join(&blob.file.path))
                        .ok_or_else(|| format!("bundle blob {} is missing", blob.file.path))?;
                    match listed.get(&member) {
                        Some(Some(MemberKind::Blob)) => {
                            // Inventory verification already read all bytes.
                            if members[member].identity() != (blob.file.hash, blob.file.size) {
                                return Err("bundle blob differs from its verified member".into());
                            }
                        }
                        None if manifest.inventory.is_none() => {
                            // A single records file can declare its bodies directly.
                            // Treat them as opaque bytes even if another reader
                            // recognizes the file's content.
                            verify(&members[member], &blob.file).map_err(|e| e.to_string())?;
                            members[member].keep();
                            listed.insert(member, Some(MemberKind::Blob));
                        }
                        Some(_) => return Err("bundle blob names a non-blob member".into()),
                        None => {
                            return Err("bundle blob is absent from its pinned inventory".into());
                        }
                    }
                }
                stage_record(&mut staged, range, record)
            })
            .map_err(std::io::Error::other)?;
        }
        let mut actual = Counts::default();
        while let Some(item) = staged.next_item().map_err(std::io::Error::other)? {
            let record: Record =
                serde_json::from_reader(item.reader).map_err(std::io::Error::other)?;
            count(&mut actual, &record);
        }
        if actual != manifest.counts {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bundle record counts differ from the manifest",
            ));
        }
        for (index, member) in members.iter().enumerate() {
            let container = |member: &PendingMember| {
                member
                    .in_container
                    .as_ref()
                    .map(|container| container.container)
            };
            if member.path.starts_with(&root)
                && container(member) == container(&members[primary])
                && !listed.contains_key(&index)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("bundle member {} is not declared", member.path.display()),
                ));
            }
        }
        claimed.extend(listed.into_keys());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
