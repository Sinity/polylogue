//! Client-owned, staged directory delivery of read records.
use polylogue_model::bundle::Format;
use polylogue_model::{BlobHash, SessionId, bundle::*, read::*};
use polylogue_store::export_items::{ExportItems, Order};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
#[error("{message}; staged bundle kept at {staging}")]
pub struct Error {
    pub message: String,
    pub staging: PathBuf,
}
type Result<T> = std::result::Result<T, Error>;
/// A step inside the staging directory; [`Bundle::error`] adds where it is.
type Staged<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug)]
pub struct Summary {
    pub destination: PathBuf,
    pub counts: Counts,
    pub previous: Option<PathBuf>,
}

/// The staging directory is kept on every unsuccessful path, including
/// disconnect/drop. Only publication transfers its ownership to the destination.
pub struct Bundle {
    destination: PathBuf,
    staging: PathBuf,
    /// The reading's header as the stream opened it, without the snapshot
    /// and options, which the manifest records.
    header: ReadHeader,
    manifest: Manifest,
    format: Format,
    items: ExportItems,
    received: Counts,
    failed: bool,
    frames: u64,
}

fn parent_of(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

impl Bundle {
    pub fn new(destination: &Path, mut header: ReadHeader, format: Format) -> Result<Self> {
        let parent = parent_of(destination);
        let staging = tempfile::Builder::new()
            .prefix(".polylogue-bundle-")
            .tempdir_in(parent)
            .map_err(|e| Error {
                message: e.to_string(),
                staging: parent.to_owned(),
            })?
            .keep();
        let opening = header.snapshot.take().zip(header.options.take());
        let build = || -> Staged<(ExportItems, Manifest)> {
            let (snapshot, options) =
                opening.ok_or("the read stream's header has no snapshot or options")?;
            let manifest = Manifest::from_snapshot(
                *snapshot,
                Counts::default(),
                Flags {
                    format,
                    // The CLI's bundles always carry the blobs their
                    // records name.
                    with_blobs: true,
                    read: *options,
                },
                None,
            );
            manifest.validate()?;
            check_destination(destination)?;
            let internal = staging.join("_staging");
            fs::create_dir(&internal)?;
            let mut opened = File::create(internal.join("begin.json"))?;
            serde_json::to_writer(&mut opened, &header)?;
            opened.sync_all()?;
            let items = ExportItems::in_directory(&internal)?;
            Ok((items, manifest))
        };
        let (items, manifest) = build().map_err(|error| Error {
            message: error.to_string(),
            staging: staging.clone(),
        })?;
        Ok(Self {
            destination: destination.to_owned(),
            staging,
            header,
            manifest,
            format,
            items,
            received: Counts::default(),
            failed: false,
            frames: 0,
        })
    }
    #[cfg(test)]
    pub fn staging(&self) -> &Path {
        &self.staging
    }
    pub fn error(&mut self, message: impl ToString) -> Error {
        self.failed = true;
        let mut message = message.to_string();
        if let Err(error) = self.items.checkpoint() {
            message.push_str(&format!("; staging checkpoint failed: {error}"));
        }
        Error {
            message,
            staging: self.staging.clone(),
        }
    }
    pub fn push(&mut self, item: ReadRecord) -> Result<()> {
        if self.failed {
            return Err(self.error("bundle delivery already failed"));
        }
        self.accept(item).map_err(|error| self.error(error))
    }
    /// Stages a record, joined with what an earlier one said under the same
    /// reference.
    fn accept(&mut self, item: ReadRecord) -> Staged<()> {
        self.frames += 1;
        let (mut record, mut parts) = match item {
            ReadRecord::Original { record, parts } => (*record, parts),
            presentation @ ReadRecord::Presentation { .. } => {
                if presentation.parts().is_empty() {
                    return Err("empty presentation transfer".into());
                }
                return self.stage(&presentation, None);
            }
        };
        record.validate()?;
        self.received.count_output(&record)?;
        let reference = record.reference().expect("non-manifest").to_owned();
        let previous = self.items.source_item(&reference)?;
        if let Some(previous) = previous {
            let previous: ReadRecord = serde_json::from_reader(previous.reader)?;
            let ReadRecord::Original {
                record: previous,
                parts: previous_parts,
            } = previous
            else {
                return Err("the staging identity names a presentation".into());
            };
            match (&mut record, &*previous) {
                (Record::Message(new), Record::Message(old))
                    if new.commit == old.commit
                        && new.owner == old.owner
                        && new.order == old.order =>
                {
                    let merged = old.block_selection().merge(
                        &old.message,
                        &new.block_selection(),
                        &new.message,
                    )?;
                    let Some((message, block_selection)) = merged else {
                        return Err("conflicting message source versions".into());
                    };
                    new.message = message;
                    new.source_version = block_selection.source_version;
                    new.block_count = block_selection.block_count;
                    new.block_ordinals = block_selection.block_ordinals;
                    new.copied_for.extend(old.copied_for.iter().cloned());
                    new.copied_for.sort();
                    new.copied_for.dedup();
                    let mut merged = previous_parts;
                    for part in parts {
                        if !merged.contains(&part) {
                            merged.push(part);
                        }
                    }
                    merged.sort_by_key(|part| match part {
                        ReadPart::Header(_) => (0, 0),
                        ReadPart::Item(item) => (1, item.source.block.unwrap_or(0)),
                        ReadPart::Footer(_) => (2, 0),
                    });
                    parts = merged;
                }
                (new, old) if *new == *old && parts == previous_parts => return Ok(()),
                _ => return Err("conflicting duplicate bundle reference".into()),
            }
        }
        self.stage(
            &ReadRecord::Original {
                record: Box::new(record),
                parts,
            },
            Some(&reference),
        )
    }
    fn stage(&mut self, item: &ReadRecord, reference: Option<&str>) -> Staged<()> {
        let bytes = serde_json::to_vec(item)?;
        let key = if let Some(record) = item.record() {
            order_key(record)
        } else {
            let mut key = u64::MAX.to_be_bytes().to_vec();
            key.extend_from_slice(&self.frames.to_be_bytes());
            key
        };
        let mut alternate = group(item).into_bytes();
        alternate.push(0);
        alternate.extend_from_slice(&key);
        self.items
            .push_grouped(0..bytes.len() as u64, key, alternate, reference, &bytes)?;
        Ok(())
    }
    /// Chunks are contiguous per hash; each descriptor is checked at finish.
    pub fn blob_chunk(&mut self, hash: BlobHash, offset: u64, bytes: &[u8]) -> Result<()> {
        if self.failed {
            return Err(self.error("unexpected blob bytes"));
        }
        let path = self.staging.join("blobs").join(hash.to_string());
        fs::create_dir_all(path.parent().expect("blob parent")).map_err(|e| self.error(e))?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| self.error(e))?;
        if file.metadata().map_err(|e| self.error(e))?.len() != offset {
            return Err(self.error("noncontiguous blob chunk"));
        }
        file.write_all(bytes).map_err(|e| self.error(e))
    }
    pub fn finish(mut self, footer: ReadFooter) -> Result<Summary> {
        if self.failed {
            return Err(self.error("bundle delivery already failed"));
        }
        if footer.counts != self.received {
            return Err(self.error("final read counts differ from received records"));
        }
        if footer.next.is_some() {
            return Err(self.error("read completed with a continuation"));
        }
        let counts = self
            .write_members(&footer)
            .map_err(|error| self.error(error))?;
        let Self {
            destination,
            staging,
            items,
            ..
        } = self;
        match publish(&destination, &staging, items) {
            Ok(replaced) => Ok(Summary {
                destination,
                counts,
                previous: replaced.then_some(staging),
            }),
            Err(error) => Err(Error {
                message: error.to_string(),
                staging,
            }),
        }
    }
    fn next(&mut self) -> Staged<Option<ReadRecord>> {
        let Some(item) = self.items.next_item()? else {
            return Ok(None);
        };
        Ok(Some(serde_json::from_reader(item.reader)?))
    }
    fn write_members(&mut self, footer: &ReadFooter) -> Staged<Counts> {
        let mut inventory = File::create(self.staging.join("members.jsonl"))?;
        let counts = self.write_blob_members(&mut inventory)?;
        self.manifest.counts = counts;
        self.manifest.coverage = footer.coverage.clone();
        if self.format != Format::Jsonl {
            self.write_grouped_members(&mut inventory, footer)?;
        }
        self.finish_members(&inventory)?;
        Ok(counts)
    }

    /// Counts the records and checks each blob's bytes against its
    /// descriptor, listing each blob in the inventory; a rendered bundle's
    /// `records.jsonl` is written in the same pass.
    fn write_blob_members(&mut self, inventory: &mut File) -> Staged<Counts> {
        let mut counts = Counts::default();
        let mut records = if matches!(self.format, Format::Markdown | Format::Html) {
            Some(File::create(self.staging.join("records.jsonl"))?)
        } else {
            None
        };
        self.items.reset(Order::Primary)?;
        while let Some(item) = self.next()? {
            if let Some(record) = item.record() {
                counts.count_output(record)?;
                if let Some(records) = &mut records {
                    line(records, record)?;
                }
            }
            if let Some(Record::Blob(blob)) = item.record() {
                let expected = format!("blobs/{}", blob.file.hash);
                if blob.file.path != expected {
                    return Err("unexpected blob path".into());
                }
                let described = describe(&self.staging, &expected)?;
                if described != blob.file {
                    return Err("blob bytes do not match descriptor".into());
                }
                line(
                    inventory,
                    &InventoryRecord {
                        kind: MemberKind::Blob,
                        reference: Some(blob.reference.clone()),
                        file: described,
                    },
                )?;
            }
        }
        if self.staging.join("blobs").exists() {
            for entry in fs::read_dir(self.staging.join("blobs"))? {
                let entry = entry?;
                let Ok(name) = entry.file_name().into_string() else {
                    return Err("blob name is not UTF-8".into());
                };
                let reference = format!("blob:{name}");
                if !entry.file_type()?.is_file() || self.items.source_item(&reference)?.is_none() {
                    return Err("blob bytes have no stored descriptor".into());
                }
            }
        }
        if let Some(records) = records {
            // Listed only once every blob is verified.
            records.sync_all()?;
            line(
                inventory,
                &InventoryRecord {
                    kind: MemberKind::Records,
                    reference: None,
                    file: describe(&self.staging, "records.jsonl")?,
                },
            )?;
        }
        Ok(counts)
    }

    /// One member per session or group: its records as JSON, or its page as
    /// Markdown or HTML with an index page linking them.
    fn write_grouped_members(&mut self, inventory: &mut File, footer: &ReadFooter) -> Staged<()> {
        {
            self.items.reset(Order::Grouped)?;
            let mut pending = self.next()?;
            let rendered = matches!(self.format, Format::Markdown | Format::Html);
            let mut index = if rendered {
                Some(File::create(self.staging.join(
                    if self.format == Format::Html {
                        "index.html"
                    } else {
                        "index.md"
                    },
                ))?)
            } else {
                None
            };
            if let Some(index) = &mut index {
                index.write_all(if self.format == Format::Html {
                    b"<!doctype html><meta charset=\"utf-8\"><ul>"
                } else {
                    b"# Sessions\n\n"
                })?;
            }
            while let Some(first) = pending.take() {
                if self.format == Format::Json && first.record().is_none() {
                    pending = self.next()?;
                    continue;
                }
                let name = group(&first);
                let records_path = format!("{name}.json");
                let absolute = self.staging.join(&records_path);
                fs::create_dir_all(absolute.parent().expect("member parent"))?;
                let mut file = if rendered {
                    None
                } else {
                    Some(File::create(absolute)?)
                };
                if let Some(file) = &mut file {
                    file.write_all(b"[")?;
                }
                let mut rendered_file = if rendered {
                    Some(File::create(self.staging.join(format!(
                        "{name}.{}",
                        if self.format == Format::Html {
                            "html"
                        } else {
                            "md"
                        }
                    )))?)
                } else {
                    None
                };
                // JSON groups have no encoder, so they need no header.
                let mut target = None;
                let mut encoder = match rendered_file.as_mut() {
                    None => None,
                    Some(file) => {
                        let mut header = first
                            .parts()
                            .iter()
                            .find_map(|part| {
                                if let ReadPart::Header(header) = part {
                                    Some(header.clone())
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| self.header.clone());
                        header.target = reference(&first).to_owned();
                        let session_record = if let Some(id) = first.record().and_then(session_id) {
                            self.items
                                .source_item(&format!("session:{id}"))?
                                .map(|item| serde_json::from_reader::<_, ReadRecord>(item.reader))
                                .transpose()?
                        } else {
                            None
                        };
                        if let Some(Record::Session(s)) =
                            session_record.as_ref().and_then(ReadRecord::record)
                        {
                            header.kind = HeaderKind::Session {
                                session: Box::new(s.session.clone()),
                            };
                            header.target = s.reference.clone();
                            header.title = s
                                .session
                                .title
                                .as_ref()
                                .map(|t| ValueState::known(t.text.clone()))
                                .unwrap_or_default();
                        }
                        target = Some(header.target.clone());
                        Some(polylogue_render::Encoder::new(
                            &header,
                            if self.format == Format::Html {
                                polylogue_render::Format::Html
                            } else {
                                polylogue_render::Format::Markdown
                            },
                            polylogue_render::EncodeOptions {
                                commands: Some(crate::commands::declarations()),
                                standalone_html: true,
                                ..Default::default()
                            },
                            file,
                        )?)
                    }
                };
                let mut current = Some(first);
                let mut separator = false;
                while let Some(item) = current.take() {
                    if let (Some(file), Some(record)) = (&mut file, item.record()) {
                        if separator {
                            file.write_all(b",")?;
                        }
                        serde_json::to_writer(file, record)?;
                    }
                    separator |= item.record().is_some();
                    if let Some(encoder) = &mut encoder {
                        for part in item.parts() {
                            if let ReadPart::Item(item) = part {
                                encoder.push(item)?;
                            }
                        }
                    }
                    let next = self.next()?;
                    match next {
                        Some(next) if group(&next) == name => current = Some(next),
                        other => pending = other,
                    }
                }
                if let Some(encoder) = encoder {
                    encoder.finish(&ReadFooter {
                        counts: Default::default(),
                        ..footer.clone()
                    })?;
                }
                if let Some(mut file) = file {
                    file.write_all(b"]\n")?;
                    file.sync_all()?;
                    line(
                        inventory,
                        &InventoryRecord {
                            kind: MemberKind::Records,
                            reference: None,
                            file: describe(&self.staging, &records_path)?,
                        },
                    )?;
                }
                if let Some(file) = rendered_file {
                    file.sync_all()?;
                    let path = format!(
                        "{name}.{}",
                        if self.format == Format::Html {
                            "html"
                        } else {
                            "md"
                        }
                    );
                    line(
                        inventory,
                        &InventoryRecord {
                            kind: MemberKind::Rendered,
                            reference: target.take(),
                            file: describe(&self.staging, &path)?,
                        },
                    )?;
                    if let Some(index) = &mut index {
                        if self.format == Format::Html {
                            writeln!(index, "<li><a href=\"{path}\">{path}</a></li>")?;
                        } else {
                            writeln!(index, "- [{path}]({path})")?;
                        }
                    }
                }
            }
            if let Some(mut index) = index {
                let path = if self.format == Format::Html {
                    index.write_all(b"</ul>\n")?;
                    "index.html"
                } else {
                    "index.md"
                };
                index.sync_all()?;
                line(
                    inventory,
                    &InventoryRecord {
                        kind: MemberKind::Rendered,
                        reference: None,
                        file: describe(&self.staging, path)?,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// The inventory and the primary member: `manifest.json`, or for JSON
    /// lines `records.jsonl` with the manifest first.
    fn finish_members(&mut self, inventory: &File) -> Staged<()> {
        inventory.sync_all()?;
        self.manifest.inventory = Some(describe(&self.staging, "members.jsonl")?);
        self.manifest.validate()?;
        let primary_path = if self.format == Format::Jsonl {
            "records.jsonl"
        } else {
            "manifest.json"
        };
        let mut primary = File::create(self.staging.join(primary_path))?;
        line(
            &mut primary,
            &Record::Manifest(Box::new(self.manifest.clone())),
        )?;
        if self.format == Format::Jsonl {
            self.items.reset(Order::Primary)?;
            while let Some(item) = self.next()? {
                if let Some(record) = item.record() {
                    line(&mut primary, record)?;
                }
            }
        }
        primary.sync_all()?;
        sync_directories(&self.staging)
    }
}

/// Puts the staged bundle at its destination in one rename, and says whether
/// it replaced one; the replaced bundle is then at the staging path. A
/// rename that could not be made durable is undone.
fn publish(destination: &Path, staging: &Path, items: ExportItems) -> Staged<bool> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    items.close()?;
    fs::remove_dir_all(staging.join("_staging"))?;
    File::open(staging)?.sync_all()?;
    check_destination(destination)?;
    let parent = File::open(parent_of(destination))?;
    let replacing = destination.exists();
    let flags = if replacing {
        RenameFlags::EXCHANGE
    } else {
        RenameFlags::NOREPLACE
    };
    renameat_with(CWD, staging, CWD, destination, flags)?;
    if let Err(error) = parent.sync_all() {
        if let Err(rollback) = renameat_with(CWD, destination, CWD, staging, flags) {
            return Err(format!("published directory sync failed: {error}; rollback failed: {rollback}; inspect destination and staging").into());
        }
        return Err(error.into());
    }
    Ok(replacing)
}

fn line(file: &mut File, value: &impl serde::Serialize) -> Staged<()> {
    serde_json::to_writer(&mut *file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}
/// Records follow their commit order, and a session's messages follow their
/// reading order within one commit, not the alphabet of their IDs.
fn order_key(record: &Record) -> Vec<u8> {
    let mut key = record.commit().unwrap_or(u64::MAX).to_be_bytes().to_vec();
    if let Record::Message(message) = record {
        key.extend_from_slice(message.owner.to_string().as_bytes());
        key.push(0);
        key.extend_from_slice(&message.order.to_be_bytes());
    }
    key.extend_from_slice(record.reference().unwrap_or("").as_bytes());
    key
}
fn session_id(record: &Record) -> Option<&SessionId> {
    match record {
        Record::Session(r) => Some(&r.session.id),
        Record::Message(r) => Some(&r.owner),
        Record::Event(r) => r.event.session.as_ref(),
        Record::Link(r) => Some(&r.link.child),
        _ => None,
    }
}
fn reference(item: &ReadRecord) -> &str {
    if let Some(record) = item.record() {
        return record.reference().unwrap_or("");
    }
    item.parts()
        .iter()
        .find_map(|part| {
            if let ReadPart::Item(item) = part {
                Some(item.source.reference.as_str())
            } else {
                None
            }
        })
        .unwrap_or("presentation")
}
fn group(item: &ReadRecord) -> String {
    let session = item.record().and_then(session_id).or_else(|| {
        item.parts().iter().find_map(|part| {
            if let ReadPart::Item(item) = part {
                item.source.source_session.as_ref()
            } else {
                None
            }
        })
    });
    session.map(session_path).unwrap_or_else(|| {
        format!(
            "_records/{}",
            blake3::hash(reference(item).as_bytes()).to_hex()
        )
    })
}
fn session_path(id: &SessionId) -> String {
    let mut name = crate::file_names::encode(id.native().as_str());
    if name.len() > 180 {
        name = format!(
            "~{}",
            blake3::hash(id.native().as_str().as_bytes()).to_hex()
        );
    }
    let origin = id.origin().as_str();
    let origin = if origin.len() > 180 {
        format!("~{}", blake3::hash(origin.as_bytes()).to_hex())
    } else {
        origin.to_owned()
    };
    format!("{origin}/{name}")
}
fn describe(root: &Path, path: &str) -> Staged<FileDescriptor> {
    let mut file = File::open(root.join(path))?;
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0; 65536];
    let mut size = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        size += n as u64;
    }
    Ok(FileDescriptor {
        path: path.into(),
        hash: BlobHash::parse(hash.finalize().to_hex().as_ref())?,
        size,
    })
}
fn sync_directories(root: &Path) -> Staged<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            sync_directories(&entry.path())?;
        }
    }
    File::open(root)?.sync_all()?;
    Ok(())
}
fn check_destination(path: &Path) -> Staged<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(meta) => {
            if !meta.is_dir() || meta.file_type().is_symlink() {
                return Err("destination must be a bundle directory".into());
            }
            if fs::read_dir(path)?.next().is_none() {
                return Ok(());
            }
            let file = File::open(path.join("manifest.json"))
                .or_else(|error| match error.kind() {
                    io::ErrorKind::NotFound => File::open(path.join("records.jsonl")),
                    _ => Err(error),
                })
                .map_err(|error| match error.kind() {
                    io::ErrorKind::NotFound => {
                        "destination is not a current bundle directory".into()
                    }
                    _ => Box::<dyn std::error::Error + Send + Sync>::from(error),
                })?;
            polylogue_sources::polylogue_bundle::manifest(file)
                .ok_or("destination has no manifest")??;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
