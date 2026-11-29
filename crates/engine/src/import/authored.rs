//! Authored records a bundle carried are restored unchanged; their intent is
//! never resolved or run again.
use polylogue_model::bundle::{AuthoredRecord, Record};

pub(super) enum ImportedAuthoredRecord {
    Request(Box<AuthoredRecord>),
    Annotation(Box<polylogue_model::annotation::AnnotationRecord>),
}
impl ImportedAuthoredRecord {
    pub(super) fn restore(
        self,
        writer: &polylogue_store::Writer,
    ) -> polylogue_store::Result<polylogue_model::user::UserOutcome> {
        match self {
            Self::Request(record) => writer.archive().restore_authored(record.prepared),
            Self::Annotation(record) => {
                writer.archive().restore_annotation(record.annotation, None)
            }
        }
    }
}

pub(super) fn read_authored_log(
    reader: impl std::io::Read,
    mut apply: impl FnMut(ImportedAuthoredRecord) -> Result<(), String>,
) -> Result<(), String> {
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
