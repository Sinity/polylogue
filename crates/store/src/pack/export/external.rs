//! Keep every acquisition in the pack. Only a blob actually restored from
//! ordinary sources may supply its bytes, even if the two captures chunked
//! an otherwise identical file differently.
use super::{Export, Record};
use crate::pack::External;
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use std::sync::Arc;

impl Export<'_> {
    pub(super) fn external(
        &mut self,
        source: &HomePaths,
        restored: &HomePaths,
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let ordinary = Connection::open_in_memory()?;
        crate::source::attach(&ordinary, restored, &[ArchiveSchema::Inputs])?;
        ordinary.execute_batch("BEGIN")?;
        if let Some(problem) =
            crate::schema::archive_file::check(&ordinary, &crate::schema::INPUTS)?
        {
            return Err(StoreError::Conflict(problem));
        }
        let id = "SELECT value FROM inputs.meta WHERE key='archive_id'";
        if ordinary.scalar::<String>(id, [])? == self.inputs.scalar::<String>(id, [])?
            || ordinary.exists("SELECT EXISTS(SELECT 1 FROM inputs.pack)", [])?
        {
            return Err(StoreError::Conflict(
                "external-from needs a separate home populated from ordinary sources without packs"
                    .into(),
            ));
        }
        let ordinary_blobs = restored.blobs();
        let source_blobs = Arc::new(source.blobs());
        // One current version per input. Do not rely on an older version
        // a long-lived receiver happened to capture before a rewrite.
        let mut revisions = ordinary.prepare(
            "SELECT i.id, i.origin, r.chain, r.length FROM inputs.input i
             JOIN inputs.revision r ON r.input=i.id AND r.number=(
                 SELECT max(number) FROM inputs.revision WHERE input=i.id)
             WHERE r.length>0 ORDER BY i.id",
        )?;
        let mut revisions = revisions.query([])?;
        self.scratch
            .execute_batch("CREATE TABLE candidate(hash BLOB PRIMARY KEY) STRICT, WITHOUT ROWID")?;
        while let Some(row) = revisions.next()? {
            check()?;
            let (input, origin, chain, length): (String, String, i64, u64) =
                (row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?);
            if !self.inputs.exists(
                "SELECT EXISTS(SELECT 1 FROM inputs.input i JOIN inputs.revision r ON r.input=i.id
                 WHERE i.id=?1 AND i.origin=?2 AND r.length=?3)",
                params![input, origin, length],
            )? {
                continue;
            }
            self.scratch.execute("DELETE FROM candidate", [])?;
            let mut chain_extents = ordinary.prepare_cached(
                "SELECT e.chain_offset,e.blob,e.blob_offset,e.length,b.length
                 FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
                 WHERE e.input=?1 AND e.chain=?2 ORDER BY e.chain_offset",
            )?;
            let mut extents = chain_extents.query(params![input, chain])?;
            let mut offset = 0;
            let mut needed = false;
            while let Some(extent) = extents.next()? {
                let blob = BlobHash(extent.get(1)?);
                let bytes: u64 = extent.get(3)?;
                // A slice alone does not establish custody of a whole blob.
                if extent.get::<_, u64>(0)? != offset
                    || extent.get::<_, u64>(2)? != 0
                    || bytes != extent.get::<_, u64>(4)?
                    || bytes > length - offset
                {
                    break;
                }
                offset += bytes;
                if self.holds("named", blob)?
                    && !self.holds("carried", blob)?
                    && !self.holds("supplied", blob)?
                {
                    self.mark("candidate", blob)?;
                    needed = true;
                }
            }
            if !needed || offset != length {
                continue;
            }
            // A delta commonly names only a few new blobs. Only read an
            // entire ordinary revision when it can supply one of them.
            drop(extents);
            let mut extents = chain_extents.query(params![input, chain])?;
            let mut digest = blake3::Hasher::new();
            while let Some(extent) = extents.next()? {
                let blob = BlobHash(extent.get(1)?);
                let bytes: u64 = extent.get(3)?;
                ordinary_blobs.verify_plain::<StoreError>(
                    &hashed_blobs::Hash(blob.0),
                    bytes,
                    |part| {
                        check()?;
                        digest.update(part);
                        Ok(())
                    },
                )?;
            }
            let original = External {
                required: true,
                input,
                origin,
                length,
                hash: Some(BlobHash(*digest.finalize().as_bytes())),
                reason: "restored from ordinary sources".into(),
            };
            if original.present(self.inputs, source, &source_blobs)? {
                self.scratch
                    .execute("INSERT INTO supplied SELECT hash FROM candidate", [])?;
                self.put_new(&Record::External(original))?;
            }
        }
        Ok(())
    }
}
