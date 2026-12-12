//! A saved query's objects are stored before the assertion that names them.
//! The private preflight orders the proposals and writes nothing else.
use super::*;
use polylogue_model::annotation::AnnotationKind;

impl WriterThread {
    pub(super) fn preflight_saved(
        &mut self,
        index: &Connection,
        request: &UserRequest,
        preparation: Option<&crate::user_writes::PreparationContext>,
        scope: Option<&crate::ReadScopeToken>,
    ) -> Result<Option<crate::ReadScopeToken>> {
        let needed = match &request.write {
            UserWrite::ReviseAnnotations { bases, .. } => match bases.first() {
                Some(base) => self.conn.prepare_cached(
                    "SELECT 1 FROM authored.annotation WHERE id=?1 AND root=?2 AND kind='saved_query'"
                )?.exists(rusqlite::params![base.revision, base.root])?,
                None => false,
            },
            UserWrite::Save(save) => save.name.is_some(),
            UserWrite::Assert { annotations } => annotations
                .iter()
                .any(|statement| statement.kind == AnnotationKind::SavedQuery),
            UserWrite::AssertQuery { annotation, .. } => {
                annotation.kind == AnnotationKind::SavedQuery
            }
            _ => false,
        };
        if !needed {
            return Ok(None);
        }
        if crate::authored_records::known_request(index, request)?.is_some() {
            return Ok(None);
        }
        let selected = match scope {
            Some(scope) => scope.clone(),
            None => self.shared.location.scope_token()?,
        };
        scoped::require_current(&self.shared.location, Some(&selected))?;
        let mut provisional = crate::selection::ProvisionalQueries::default();
        // References resolve against one snapshot of the index, as in the
        // real write.
        let source_snapshot =
            rusqlite::Transaction::new_unchecked(index, rusqlite::TransactionBehavior::Deferred)?;
        // A savepoint on this writer's own connection, always rolled back,
        // before the real write of the same request on this thread.
        let next = i64::try_from(self.position()?.authored)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| StoreError::internal("authored position overflow"))?;
        let prepared = crate::authored_records::trial(&self.conn, |authored| {
            crate::user_writes::apply_resolving(
                authored,
                &source_snapshot,
                request,
                next,
                crate::user_writes::Preparation::preflight(preparation, &mut provisional),
            )?;
            super::query_objects::PreparedObjects::validate(authored, selected, provisional)
        })?;
        drop(source_snapshot);
        // No SQLite statement, transaction or borrowed source body survives
        // this boundary. Only validated owned question requirements remain.
        ArchiveSender(Arc::clone(&self.shared))
            .write_prepared_objects(prepared)
            .map(Some)
    }
}
