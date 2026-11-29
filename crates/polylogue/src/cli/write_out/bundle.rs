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
    snapshot: ReadSnapshot,
    options: ReadOptions,
    format: Format,
    with_blobs: bool,
    items: Option<ExportItems>,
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
    pub fn new(
        destination: &Path,
        mut header: ReadHeader,
        format: Format,
        with_blobs: bool,
    ) -> Result<Self> {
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
        let build = || -> std::result::Result<(ExportItems, ReadSnapshot, ReadOptions), String> {
            let (snapshot, options) =
                opening.ok_or("the read stream's header has no snapshot or options")?;
            options.validate().map_err(|e| e.to_string())?;
            Manifest::from_snapshot(
                (*snapshot).clone(),
                Counts::default(),
                Flags {
                    format,
                    with_blobs,
                    read: (*options).clone(),
                },
                None,
            )
            .validate()
            .map_err(|e| e.to_string())?;
            check_destination(destination)?;
            let internal = staging.join("_staging");
            fs::create_dir(&internal).map_err(string)?;
            let mut opened = File::create(internal.join("begin.json")).map_err(string)?;
            serde_json::to_writer(&mut opened, &header).map_err(string)?;
            opened.sync_all().map_err(string)?;
            let items = ExportItems::in_directory(&internal).map_err(|e| e.to_string())?;
            Ok((items, *snapshot, *options))
        };
        let (items, snapshot, options) = build().map_err(|message| Error {
            message,
            staging: staging.clone(),
        })?;
        Ok(Self {
            destination: destination.to_owned(),
            staging,
            header,
            snapshot,
            options,
            format,
            with_blobs,
            items: Some(items),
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
        if let Some(items) = &mut self.items
            && let Err(error) = items.checkpoint()
        {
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
        self.frames += 1;
        let (mut record, mut parts) = match item {
            ReadRecord::Original { record, parts } => (*record, parts),
            presentation @ ReadRecord::Presentation { .. } => {
                if presentation.parts().is_empty() {
                    return Err(self.error("empty presentation transfer"));
                }
                return self.stage(&presentation, None);
            }
        };
        record.validate().map_err(|e| self.error(e))?;
        if matches!(record, Record::Manifest(_)) {
            return Err(self.error("manifest inside record stream"));
        }
        increment(&mut self.received, &record);
        let reference = record.reference().expect("non-manifest").to_owned();
        let previous = self
            .items
            .as_ref()
            .expect("open staging")
            .source_item(&reference)
            .map_err(|e| self.error(e))?;
        if let Some(previous) = previous {
            let previous: ReadRecord =
                serde_json::from_reader(previous.reader).map_err(|e| self.error(e))?;
            let ReadRecord::Original {
                record: previous,
                parts: previous_parts,
            } = previous
            else {
                return Err(self.error("the staging identity names a presentation"));
            };
            match (&mut record, &*previous) {
                (Record::Message(new), Record::Message(old))
                    if new.commit == old.commit && new.order == old.order =>
                {
                    let merged = old
                        .block_selection()
                        .merge(&old.message, &new.block_selection(), &new.message)
                        .map_err(|e| self.error(e))?;
                    let Some((message, block_selection)) = merged else {
                        return Err(self.error("conflicting message source versions"));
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
                _ => return Err(self.error("conflicting duplicate bundle reference")),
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
    fn stage(&mut self, item: &ReadRecord, reference: Option<&str>) -> Result<()> {
        let bytes = serde_json::to_vec(item).map_err(|e| self.error(e))?;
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
            .as_mut()
            .expect("open staging")
            .push_ordered(0..bytes.len() as u64, key, alternate, reference, &bytes)
            .map_err(|e| self.error(e))
    }
    /// Chunks are contiguous per hash; each descriptor is checked at finish.
    pub fn blob_chunk(&mut self, hash: BlobHash, offset: u64, bytes: &[u8]) -> Result<()> {
        if !self.with_blobs || self.failed {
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
        let written = self.write_members(&footer).map_err(|e| self.error(e))?;
        self.items
            .take()
            .expect("open staging")
            .close()
            .map_err(|e| self.error(e))?;
        fs::remove_dir_all(self.staging.join("_staging")).map_err(|e| self.error(e))?;
        File::open(&self.staging)
            .and_then(|f| f.sync_all())
            .map_err(|e| self.error(e))?;
        check_destination(&self.destination).map_err(|e| self.error(e))?;
        let parent = parent_of(&self.destination);
        let parent_file = File::open(parent).map_err(|e| self.error(e))?;
        let replacing = self.destination.exists();
        if replacing {
            rustix::fs::renameat_with(
                rustix::fs::CWD,
                &self.staging,
                rustix::fs::CWD,
                &self.destination,
                rustix::fs::RenameFlags::EXCHANGE,
            )
            .map_err(|e| self.error(e))?;
            if let Err(error) = parent_file.sync_all() {
                if let Err(rollback) = rustix::fs::renameat_with(
                    rustix::fs::CWD,
                    &self.staging,
                    rustix::fs::CWD,
                    &self.destination,
                    rustix::fs::RenameFlags::EXCHANGE,
                ) {
                    return Err(self.error(format!("published directory sync failed: {error}; rollback failed: {rollback}; inspect destination and staging")));
                }
                return Err(self.error(error));
            }
            // The previous complete bundle remains recoverable at staging.
        } else {
            rustix::fs::renameat_with(
                rustix::fs::CWD,
                &self.staging,
                rustix::fs::CWD,
                &self.destination,
                rustix::fs::RenameFlags::NOREPLACE,
            )
            .map_err(|e| self.error(e))?;
            if let Err(error) = parent_file.sync_all() {
                if let Err(rollback) = fs::rename(&self.destination, &self.staging) {
                    return Err(self.error(format!("published directory sync failed: {error}; rollback failed: {rollback}; inspect destination and staging")));
                }
                return Err(self.error(error));
            }
        }
        Ok(Summary {
            destination: self.destination,
            counts: written,
            previous: replacing.then_some(self.staging),
        })
    }
    fn next(&mut self) -> std::result::Result<Option<ReadRecord>, String> {
        self.items
            .as_mut()
            .expect("open staging")
            .next_item()
            .map_err(|e| e.to_string())?
            .map(|i| serde_json::from_reader(i.reader).map_err(|e| e.to_string()))
            .transpose()
    }
    fn write_members(&mut self, footer: &ReadFooter) -> std::result::Result<Counts, String> {
        let mut inventory = File::create(self.staging.join("members.jsonl")).map_err(string)?;
        let counts = self.write_blob_members(&mut inventory)?;
        let mut manifest = Manifest::from_snapshot(
            self.snapshot.clone(),
            counts.clone(),
            Flags {
                format: self.format,
                with_blobs: self.with_blobs,
                read: self.options.clone(),
            },
            None,
        );
        manifest.coverage = footer.coverage.clone();
        if matches!(self.format, Format::Markdown | Format::Html) {
            self.write_records_member(&mut inventory)?;
        }
        if self.format != Format::Jsonl {
            self.write_grouped_members(&mut inventory, footer)?;
        }
        self.finish_members(inventory, manifest, counts)
    }

    /// Counts the records and checks each blob's bytes against its
    /// descriptor, listing each blob in the inventory.
    fn write_blob_members(&mut self, inventory: &mut File) -> std::result::Result<Counts, String> {
        let mut counts = Counts::default();
        self.items
            .as_mut()
            .expect("open staging")
            .reset(Order::Primary)
            .map_err(string)?;
        while let Some(item) = self.next()? {
            if let Some(record) = item.record() {
                increment(&mut counts, record);
            }
            if let Some(Record::Blob(blob)) = item.record() {
                if !self.with_blobs {
                    return Err("blob descriptor without with_blobs".into());
                }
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
            for entry in fs::read_dir(self.staging.join("blobs")).map_err(string)? {
                let entry = entry.map_err(string)?;
                let name = entry
                    .file_name()
                    .into_string()
                    .map_err(|_| "invalid blob name")?;
                let reference = format!("blob:{name}");
                if !entry.file_type().map_err(string)?.is_file()
                    || self
                        .items
                        .as_ref()
                        .expect("open staging")
                        .source_item(&reference)
                        .map_err(string)?
                        .is_none()
                {
                    return Err("blob bytes have no stored descriptor".into());
                }
            }
        }
        Ok(counts)
    }

    /// `records.jsonl` beside a rendered bundle's pages.
    fn write_records_member(&mut self, inventory: &mut File) -> std::result::Result<(), String> {
        let mut records = File::create(self.staging.join("records.jsonl")).map_err(string)?;
        self.items
            .as_mut()
            .expect("open staging")
            .reset(Order::Primary)
            .map_err(string)?;
        while let Some(item) = self.next()? {
            if let Some(record) = item.record() {
                line(&mut records, record)?;
            }
        }
        records.sync_all().map_err(string)?;
        line(
            inventory,
            &InventoryRecord {
                kind: MemberKind::Records,
                reference: None,
                file: describe(&self.staging, "records.jsonl")?,
            },
        )
    }

    /// One member per session or group: its records as JSON, or its page as
    /// Markdown or HTML with an index page linking them.
    fn write_grouped_members(
        &mut self,
        inventory: &mut File,
        footer: &ReadFooter,
    ) -> std::result::Result<(), String> {
        {
            self.items
                .as_mut()
                .expect("open staging")
                .reset(Order::Alternate)
                .map_err(string)?;
            let mut pending = self.next()?;
            let rendered = matches!(self.format, Format::Markdown | Format::Html);
            let mut index = if rendered {
                Some(
                    File::create(self.staging.join(if self.format == Format::Html {
                        "index.html"
                    } else {
                        "index.md"
                    }))
                    .map_err(string)?,
                )
            } else {
                None
            };
            if let Some(index) = &mut index {
                index
                    .write_all(if self.format == Format::Html {
                        b"<!doctype html><meta charset=\"utf-8\"><ul>"
                    } else {
                        b"# Sessions\n\n"
                    })
                    .map_err(string)?;
            }
            while let Some(first) = pending.take() {
                if self.format == Format::Json && first.record().is_none() {
                    pending = self.next()?;
                    continue;
                }
                let name = group(&first);
                let records_path = format!("{name}.json");
                let absolute = self.staging.join(&records_path);
                fs::create_dir_all(absolute.parent().expect("member parent")).map_err(string)?;
                let mut file = if rendered {
                    None
                } else {
                    Some(File::create(absolute).map_err(string)?)
                };
                if let Some(file) = &mut file {
                    file.write_all(b"[").map_err(string)?;
                }
                let mut rendered_file = if rendered {
                    Some(
                        File::create(self.staging.join(format!(
                            "{name}.{}",
                            if self.format == Format::Html {
                                "html"
                            } else {
                                "md"
                            }
                        )))
                        .map_err(string)?,
                    )
                } else {
                    None
                };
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
                        .as_ref()
                        .expect("open staging")
                        .source_item(&format!("session:{id}"))
                        .map_err(string)?
                        .map(|item| {
                            serde_json::from_reader::<_, ReadRecord>(item.reader).map_err(string)
                        })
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
                let mut encoder = rendered_file
                    .as_mut()
                    .map(|file| {
                        polylogue_render::Encoder::new(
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
                        )
                    })
                    .transpose()
                    .map_err(string)?;
                let mut current = Some(first);
                let mut separator = false;
                while let Some(item) = current.take() {
                    if let (Some(file), Some(record)) = (&mut file, item.record()) {
                        if separator {
                            file.write_all(b",").map_err(string)?;
                        }
                        serde_json::to_writer(file, record).map_err(string)?;
                    }
                    separator |= item.record().is_some();
                    if let Some(encoder) = &mut encoder {
                        for part in item.parts() {
                            if let ReadPart::Item(item) = part {
                                encoder.push(item).map_err(string)?;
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
                    encoder
                        .finish(&ReadFooter {
                            counts: Default::default(),
                            ..footer.clone()
                        })
                        .map_err(string)?;
                }
                if let Some(mut file) = file {
                    file.write_all(b"]\n").map_err(string)?;
                    file.sync_all().map_err(string)?;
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
                    file.sync_all().map_err(string)?;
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
                            reference: Some(header.target.clone()),
                            file: describe(&self.staging, &path)?,
                        },
                    )?;
                    if let Some(index) = &mut index {
                        if self.format == Format::Html {
                            writeln!(index, "<li><a href=\"{path}\">{path}</a></li>")
                                .map_err(string)?;
                        } else {
                            writeln!(index, "- [{path}]({path})").map_err(string)?;
                        }
                    }
                }
            }
            if let Some(mut index) = index {
                let path = if self.format == Format::Html {
                    index.write_all(b"</ul>\n").map_err(string)?;
                    "index.html"
                } else {
                    "index.md"
                };
                index.sync_all().map_err(string)?;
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
    fn finish_members(
        &mut self,
        inventory: File,
        mut manifest: Manifest,
        counts: Counts,
    ) -> std::result::Result<Counts, String> {
        inventory.sync_all().map_err(string)?;
        manifest.inventory = Some(describe(&self.staging, "members.jsonl")?);
        manifest.validate().map_err(string)?;
        let primary_path = if self.format == Format::Jsonl {
            "records.jsonl"
        } else {
            "manifest.json"
        };
        let mut primary = File::create(self.staging.join(primary_path)).map_err(string)?;
        line(&mut primary, &Record::Manifest(Box::new(manifest)))?;
        if self.format == Format::Jsonl {
            self.items
                .as_mut()
                .expect("open staging")
                .reset(Order::Primary)
                .map_err(string)?;
            while let Some(item) = self.next()? {
                if let Some(record) = item.record() {
                    line(&mut primary, record)?;
                }
            }
        }
        primary.sync_all().map_err(string)?;
        sync_directories(&self.staging)?;
        Ok(counts)
    }
}
fn string(e: impl ToString) -> String {
    e.to_string()
}
fn line(file: &mut File, value: &impl serde::Serialize) -> std::result::Result<(), String> {
    serde_json::to_writer(&mut *file, value).map_err(string)?;
    file.write_all(b"\n").map_err(string)
}
/// Records follow their commit order, and a session's messages follow their
/// reading order within one commit, not the alphabet of their IDs.
fn order_key(record: &Record) -> Vec<u8> {
    let mut key = record.commit().unwrap_or(u64::MAX).to_be_bytes().to_vec();
    if let Record::Message(message) = record {
        key.extend_from_slice(message.message.session.to_string().as_bytes());
        key.push(0);
        key.extend_from_slice(&message.order.to_be_bytes());
    }
    key.extend_from_slice(record.reference().unwrap_or("").as_bytes());
    key
}
fn session_id(record: &Record) -> Option<&SessionId> {
    match record {
        Record::Session(r) => Some(&r.session.id),
        Record::Message(r) => Some(&r.message.session),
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
    let mut name = String::new();
    for byte in id.native().as_str().bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') {
            name.push(char::from(byte));
        } else {
            name.push_str(&format!("%{byte:02X}"));
        }
    }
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
fn increment(counts: &mut Counts, record: &Record) {
    match record {
        Record::Manifest(_) => {}
        Record::Session(_) => counts.sessions += 1,
        Record::Message(_) => counts.messages += 1,
        Record::Document(_) => counts.documents += 1,
        Record::Event(_) => counts.events += 1,
        Record::Link(_) => counts.links += 1,
        Record::Authored(_) => counts.authored += 1,
        Record::Annotation(_) => counts.annotations += 1,
        Record::Alternate(_) => counts.alternates += 1,
        Record::AlternatePart(_) => counts.alternate_parts += 1,
        Record::TextFragment(_) => counts.text_fragments += 1,
        Record::Blob(_) => counts.blobs += 1,
    }
}
fn describe(root: &Path, path: &str) -> std::result::Result<FileDescriptor, String> {
    let mut file = File::open(root.join(path)).map_err(string)?;
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0; 65536];
    let mut size = 0;
    loop {
        let n = file.read(&mut buffer).map_err(string)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        size += n as u64;
    }
    Ok(FileDescriptor {
        path: path.into(),
        hash: BlobHash::parse(hash.finalize().to_hex().as_ref()).map_err(string)?,
        size,
    })
}
fn sync_directories(root: &Path) -> std::result::Result<(), String> {
    for entry in fs::read_dir(root).map_err(string)? {
        let entry = entry.map_err(string)?;
        if entry.file_type().map_err(string)?.is_dir() {
            sync_directories(&entry.path())?;
        }
    }
    File::open(root).map_err(string)?.sync_all().map_err(string)
}
fn check_destination(path: &Path) -> std::result::Result<(), String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(string(e)),
        Ok(meta) => {
            if !meta.is_dir() || meta.file_type().is_symlink() {
                return Err("destination must be a bundle directory".into());
            }
            if fs::read_dir(path).map_err(string)?.next().is_none() {
                return Ok(());
            }
            let file = File::open(path.join("manifest.json"))
                .or_else(|_| File::open(path.join("records.jsonl")))
                .map_err(|_| "destination is not a current bundle directory".to_owned())?;
            let record: Record = serde_json::Deserializer::from_reader(file)
                .into_iter()
                .next()
                .ok_or("empty bundle")?
                .map_err(string)?;
            let Record::Manifest(manifest) = record else {
                return Err("destination has no manifest".into());
            };
            manifest.validate().map_err(string)
        }
    }
}

#[cfg(test)]
mod tests;
