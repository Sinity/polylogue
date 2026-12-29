//! Requests and assertions a bundle carried, restored with their recorded
//! effects through the same writer as every other write; nothing in them is
//! resolved or run again.
use super::*;
use polylogue_model::annotation::AnnotationFact;
use polylogue_model::authored::{ImportAttribution, PreparedRequest};

impl ArchiveSender {
    /// Restores a request a bundle carried without resolving its intent again.
    #[cfg(any(test, feature = "fixture"))]
    pub fn restore_authored(&self, prepared: PreparedRequest) -> Result<UserOutcome> {
        let restored = self.restored(Group::RestoredRequest(Box::new(prepared)))?;
        Ok(restored.outcome)
    }

    /// Restores an assertion and its separately observed import unchanged.
    #[cfg(any(test, feature = "fixture"))]
    pub fn restore_annotation(
        &self,
        fact: AnnotationFact,
        import: Option<ImportAttribution>,
    ) -> Result<UserOutcome> {
        let fact = Box::new(fact);
        let restored = self.restored(Group::RestoredAnnotation { fact, import })?;
        Ok(restored.outcome)
    }

    /// Commits one of the two restorations.
    pub fn restored(&self, group: Group) -> Result<Committed<UserOutcome>> {
        let committed = self.commit(group)?;
        let Outcome::Restored(outcome) = committed.outcome else {
            return Err(StoreError::internal(
                "a restoration did not store authored rows",
            ));
        };
        Ok(Committed {
            position: committed.position,
            outcome,
        })
    }
}

fn stored_annotation(conn: &Connection, fact: &AnnotationFact) -> Result<bool> {
    let Some(known) = crate::annotations::get(conn, &fact.id)? else {
        return Ok(false);
    };
    if known.fact != *fact {
        return Err(StoreError::Conflict(fact.id.clone()));
    }
    Ok(true)
}

impl WriterThread {
    pub(super) fn restore_request(
        &mut self,
        prepared: PreparedRequest,
    ) -> Result<Committed<UserOutcome>> {
        if crate::authored_records::already_restored(&self.conn, &prepared)? {
            let mut outcome = prepared.outcome;
            outcome.repeat = true;
            return Ok(Committed {
                position: self.position()?,
                outcome,
            });
        }
        let tx = self.begin()?;
        let counter = self.bump(&tx)?;
        let outcome = crate::authored_records::restore(&tx, &prepared, counter)?;
        let position = self.commit(tx, counter, crate::completion::CommittedParts::AUTHORED)?;
        Ok(Committed { position, outcome })
    }

    pub(super) fn restore_annotation(
        &mut self,
        fact: AnnotationFact,
        import: Option<ImportAttribution>,
    ) -> Result<Committed<UserOutcome>> {
        let fact = crate::annotations::canonical_fact(&fact)?;
        let mut outcome = UserOutcome {
            id: fact.id.clone(),
            repeat: false,
        };
        outcome.repeat = stored_annotation(&self.conn, &fact)?;
        if outcome.repeat
            && match &import {
                None => true,
                Some(import) => {
                    crate::annotations::imports::contains(&self.conn, &fact.id, import)?
                }
            }
        {
            return Ok(Committed {
                position: self.position()?,
                outcome,
            });
        }
        let tx = self.begin()?;
        let counter = self.bump(&tx)?;
        if !outcome.repeat {
            crate::annotations::apply(&tx, std::slice::from_ref(&fact), counter)?;
        }
        if let Some(import) = &import {
            crate::annotations::imports::record(&tx, &fact.id, import, counter)?;
        }
        let position = self.commit(tx, counter, crate::completion::CommittedParts::AUTHORED)?;
        Ok(Committed { position, outcome })
    }
}
