//! A request resolves against one selected index and one published source cut.
//! Its authored facts come from its own transaction, which stays open while
//! the independent query writer commits immutable prerequisites.
use super::*;
use std::os::unix::fs::MetadataExt;

pub(super) struct Source {
    conn: Connection,
    files: Arc<super::super::index_build::IndexFiles>,
}

#[derive(Clone)]
pub(super) struct Selection {
    scope: crate::ReadScopeToken,
    identity: (u64, u64),
}

impl Selection {
    // Index installation need not reset the access scope.
    pub(super) fn check(&self, archive: &Archive) -> Result<()> {
        scoped::require_current(archive, Some(&self.scope))?;
        let metadata = std::fs::metadata(archive.index_db())?;
        if self.identity != (metadata.dev(), metadata.ino()) {
            return Err(StoreError::ScopeChanged);
        }
        Ok(())
    }
}

impl Source {
    pub(super) fn open(archive: &Archive) -> Result<Self> {
        let files = archive.index_files_at(&archive.served_index()?)?;
        let conn = archive.open_index_connection(&files.path)?;
        crate::source::attach(
            &conn,
            &archive.paths,
            &[
                ArchiveSchema::Inputs,
                ArchiveSchema::Authored,
                ArchiveSchema::Queries,
            ],
        )?;
        Ok(Self { conn, files })
    }

    pub(super) fn pin(
        &self,
        archive: &Archive,
        scope: Option<&crate::ReadScopeToken>,
    ) -> Result<(Selection, rusqlite::Transaction<'_>)> {
        let selected = Selection {
            scope: match scope {
                Some(scope) => scope.clone(),
                None => archive.scope_token()?,
            },
            identity: self.files.identity,
        };
        let tx = self.conn.unchecked_transaction()?;
        let _shared = crate::snapshot_lock::wait_shared(archive, || {
            selected.scope.check()?;
            std::thread::sleep(std::time::Duration::from_millis(1));
            Ok(())
        })?;
        selected.check(archive)?;
        // BEGIN DEFERRED alone leaves every database unpinned. The published
        // authored view proves result dependencies predate this request.
        tx.prepare_cached(
            "SELECT (SELECT count(*) FROM main.meta), (SELECT count(*) FROM inputs.meta),
                    (SELECT count(*) FROM authored.meta), (SELECT count(*) FROM queries.meta)",
        )?
        .query_row([], |_| Ok(()))?;
        Ok((selected, tx))
    }
}
