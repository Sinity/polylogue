//! Local blob availability is fixed before packing. A replacement opens a
//! snapshot only if it actually consults the catalog, and drops it before
//! handing the spool to the writer.
use super::*;

#[derive(Default)]
pub(super) struct Snapshot {
    archive: Option<Connection>,
    known: HashMap<BlobHash, Option<u64>>,
}

impl Snapshot {
    pub(super) fn pending<'a>(
        &mut self,
        files: impl IntoIterator<Item = &'a crate::staging::PreparedBytes>,
    ) {
        self.known.extend(
            files
                .into_iter()
                .map(|file| (file.hash(), Some(file.len()))),
        );
    }

    pub(super) fn available(
        &mut self,
        writer: Option<&WriterSender>,
        hash: BlobHash,
    ) -> Result<Option<u64>> {
        if let Some(size) = self.known.get(&hash) {
            return Ok(*size);
        }
        let Some(writer) = writer else {
            return Ok(None);
        };
        if self.archive.is_none() {
            let archive = open_archive_reads(&writer.index.location)?;
            archive.execute_batch("BEGIN")?;
            let through = crate::source::commit_number(&archive, ArchiveSchema::Inputs)?;
            let commits = writer.archive.commit_reader();
            let required = Position::default().with(ArchiveSchema::Inputs, through);
            if !commits.position().index_covers(&required) {
                let follow = commits.subscribe(|| {});
                wait_for_commit(&commits, &follow, writer.index.location.stop(), required)?;
            }
            self.archive = Some(archive);
        }
        let found = size(self.archive.as_ref().unwrap(), hash)?;
        self.known.insert(hash, found);
        Ok(found)
    }
}

pub(super) fn size(archive: &Connection, hash: BlobHash) -> Result<Option<u64>> {
    archive
        .prepare_cached("SELECT length FROM inputs.blob WHERE hash=?1")?
        .query_row([hash.0.as_slice()], |row| row.get::<_, i64>(0))
        .optional()?
        .map(|size| {
            u64::try_from(size)
                .map_err(|error| StoreError::stored(0, format!("negative blob size: {error}")))
        })
        .transpose()
}

pub(super) fn resolve(
    blocks: &mut [Block],
    available: &mut impl FnMut(BlobHash) -> Result<Option<u64>>,
    faults: &mut std::collections::BTreeMap<String, u64>,
) -> Result<()> {
    for attachment in blocks.iter_mut().flat_map(Block::attachments_mut) {
        if let Some(failure) = attachment.failure {
            *faults.entry(failure.describe().to_owned()).or_default() += 1;
        }
        if let Some(hash) = attachment.blob {
            match available(hash)? {
                Some(length) => attachment.size = Some(length),
                None => attachment.blob = None,
            }
        }
    }
    Ok(())
}
