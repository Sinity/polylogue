//! Replay an annotation-only input committed before selections became typed.
//! Import already restored the annotations. Never run its query or write them again.
use polylogue_model::{
    Author, BlobHash, ReadPosition, Reference, Timestamp,
    bundle::{BundleSelection, Counts, Flags, Format, Manifest, ReadSnapshot, Record},
};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(
    tag = "record",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum Header {
    Manifest {
        format: String,
        version: u32,
        query: String,
        query_text: String,
        ran_at: Timestamp,
        read_position: ReadPosition,
        counts: Counts,
        flags: Flags,
        enabled_alternates: Vec<String>,
        author: Author,
    },
}

pub(super) fn convert(bytes: &[u8]) -> Option<Manifest> {
    let Header::Manifest {
        format,
        version,
        query,
        query_text,
        ran_at,
        read_position,
        counts,
        flags,
        enabled_alternates,
        author,
    } = serde_json::from_slice(bytes).ok()?;
    let annotations = Counts {
        annotations: counts.annotations,
        ..Counts::default()
    };
    if format != polylogue_model::bundle::FORMAT
        || version != 2
        || counts != annotations
        || flags.format != Format::Jsonl
        || flags.with_blobs
        || !enabled_alternates.is_empty()
    {
        return None;
    }
    let identity = Reference::parse(&query).ok()?.query_id()?;
    Some(Manifest::from_snapshot(
        ReadSnapshot {
            selection: BundleSelection::Query {
                query: BlobHash(identity.0),
            },
            selector: query_text,
            execution: None,
            ran_at,
            read_position,
            missing: Vec::new(),
            enabled_alternates,
            author,
            notes: Vec::new(),
            incomplete: Vec::new(),
        },
        counts,
        flags,
        None,
    ))
}

/// At archive upgrade or pack admission only, validate the entire annotation
/// stream before installing a current header. Leave other bundles alone after
/// the first record. No assertion from a pack substitutes for the bytes.
pub fn migrate_header(reader: impl std::io::Read) -> Result<Option<Vec<u8>>, String> {
    let mut normalized = None;
    let mut remaining = 0;

    let result = crate::export::scan_array_or_values(reader, |_, raw| {
        let bytes = raw.get().as_bytes();
        if normalized.is_none() {
            if serde_json::from_slice::<Record>(bytes).is_ok() {
                return Err(String::new());
            }
            let manifest = convert(bytes).ok_or("invalid archived bundle manifest")?;
            manifest.validate().map_err(|e| e.to_string())?;
            remaining = manifest.counts.annotations;
            normalized = Some(
                serde_json::to_vec(&Record::Manifest(Box::new(manifest)))
                    .map_err(|e| e.to_string())?,
            );
            return Ok(());
        }
        let record: Record = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        record.validate().map_err(|e| e.to_string())?;
        if !matches!(record, Record::Annotation(_)) {
            return Err("expected only archived annotations".into());
        }
        remaining = remaining
            .checked_sub(1)
            .ok_or("archived annotation count mismatch")?;
        Ok(())
    });
    // Malformed or empty record members stay as they arrived. The ordinary
    // parser reports them. A storage error must abort the transaction.
    match result {
        Err(crate::export::ScanError::Input(error)) => Err(error.to_string()),
        Ok(_) if remaining == 0 => Ok(normalized),
        _ => Ok(None),
    }
}
