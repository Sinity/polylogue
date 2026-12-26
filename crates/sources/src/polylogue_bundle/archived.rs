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

pub(super) fn decode(bytes: &[u8]) -> Result<Record, serde_json::Error> {
    serde_json::from_slice(bytes).or_else(|error| {
        convert(bytes)
            .map(|manifest| Record::Manifest(Box::new(manifest)))
            .ok_or(error)
    })
}
