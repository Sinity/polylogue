//! Authored records a bundle carried are restored unchanged; their intent is
//! never resolved or run again.
use polylogue_model::bundle::{AuthoredRecord, Record};
use polylogue_model::user::UserOutcome;
use polylogue_store::archive::writer::{ArchiveSender, Committed, Group, Outcome};
use polylogue_store::{Result, StoreError};

pub(super) enum ImportedAuthoredRecord {
    Request(Box<AuthoredRecord>),
    Annotation(Box<polylogue_model::annotation::AnnotationRecord>),
}
impl ImportedAuthoredRecord {
    pub(super) fn restore(self, writer: &ArchiveSender) -> Result<Committed<UserOutcome>> {
        let group = match self {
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
        Ok(Committed {
            position: committed.position,
            outcome,
        })
    }
}

pub(super) fn read_authored_log(
    reader: impl std::io::Read,
    mut apply: impl FnMut(ImportedAuthoredRecord) -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    let mut reader = std::io::BufReader::new(reader);
    polylogue_sources::polylogue_bundle::visit(&mut reader, |_, record, _| {
        match record {
            Record::Authored(record) => apply(ImportedAuthoredRecord::Request(record))?,
            Record::Annotation(record) => apply(ImportedAuthoredRecord::Annotation(record))?,
            _ => {}
        }
        Ok(())
    })
    .map(|_| ())
    .map_err(|error| error.to_string())
}
