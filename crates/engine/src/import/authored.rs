//! Authored records a bundle carried are restored unchanged; their intent is
//! never resolved or run again.
use polylogue_model::bundle::{AuthoredRecord, Record};
use polylogue_model::user::UserOutcome;
use polylogue_store::archive::writer::{ArchiveSender, Committed, Group, Outcome};
use polylogue_store::{Result, StoreError};

pub(super) enum ImportedRecord {
    Vector(Box<polylogue_model::bundle::VectorRecord>),
    Request(Box<AuthoredRecord>),
    Annotation(Box<polylogue_model::annotation::AnnotationRecord>),
}
impl ImportedRecord {
    pub(super) fn restore(
        self,
        writer: &ArchiveSender,
        archive: &polylogue_store::archive::Archive,
        vectors: &mut Option<polylogue_store::vectors::Vectors>,
    ) -> Result<Option<Committed<UserOutcome>>> {
        let group = match self {
            Self::Vector(record) => {
                use polylogue_store::vectors::{VectorRestoreOutcome, Vectors};
                let store = match vectors {
                    Some(store) => store,
                    None => vectors.insert(Vectors::writer(archive, 1024)?),
                };
                return match store.import_vector(&record)? {
                    VectorRestoreOutcome::Stored | VectorRestoreOutcome::Present => Ok(None),
                    VectorRestoreOutcome::Refused(reason) => Err(StoreError::Conflict(format!(
                        "{} ({reason})",
                        record.reference
                    ))),
                };
            }
            Self::Request(record) => Group::RestoredRequest(Box::new(record.prepared)),
            Self::Annotation(record) => Group::RestoredAnnotation {
                fact: Box::new(record.annotation),
                import: None,
            },
        };
        let committed = writer.commit(group)?;
        let Outcome::Restored(outcome) = committed.outcome else {
            return Err(StoreError::internal(
                "a restoration did not store authored rows",
            ));
        };
        Ok(Some(Committed {
            position: committed.position,
            outcome,
        }))
    }
}

pub(super) fn read_effects(
    reader: impl std::io::Read,
    mut apply: impl FnMut(ImportedRecord) -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    let mut reader = std::io::BufReader::new(reader);
    polylogue_sources::polylogue_bundle::visit(&mut reader, |_, record, _| {
        match record {
            Record::Vector(record) => apply(ImportedRecord::Vector(record))?,
            Record::Authored(record) => apply(ImportedRecord::Request(record))?,
            Record::Annotation(record) => apply(ImportedRecord::Annotation(record))?,
            _ => {}
        }
        Ok(())
    })
    .map(|_| ())
    .map_err(|error| error.to_string())
}
