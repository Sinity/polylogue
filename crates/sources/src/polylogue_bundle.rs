//! Current bundle records, framed one record at a time.
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("polylogue-bundle", 5);
/// The bundle record format, versioned where the model defines it.
pub const FORMAT: crate::origin::ParserPart =
    crate::origin::ParserPart::new("bundle-format", polylogue_model::bundle::VERSION);

pub const ORIGIN: &str = "polylogue-bundle";
mod archived;
use crate::RecordOutcome;
use crate::document::Sink;
use crate::export::{ExportParser, ExportState, ItemSink, ScanError, ScanStats};
use crate::parse::{Parse, ParseStep};
use polylogue_model::{
    CopyObservation,
    bundle::{Manifest, Record},
};
use std::ops::Range;
use std::path::Path;

/// Stream source record values, or an inventory-named array of record values.
/// Only one record is buffered; the manifest and inventory are validated by ingress.
pub fn visit(
    reader: &mut dyn std::io::BufRead,
    accept: impl FnMut(Range<u64>, Record, &[u8]) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    visit_records(reader, |bytes| serde_json::from_slice(bytes), accept)
}

fn visit_records(
    reader: &mut dyn std::io::BufRead,
    mut decode: impl FnMut(&[u8]) -> Result<Record, serde_json::Error>,
    mut accept: impl FnMut(Range<u64>, Record, &[u8]) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut malformed = None;
    crate::export::scan_array_or_values(reader, |range, raw| {
        let decoded = decode(raw.get().as_bytes())
            .map_err(ScanError::json)
            .and_then(|record| {
                record.validate().map_err(ScanError::malformed)?;
                Ok(record)
            });
        match decoded {
            Ok(record) => accept(range, record, raw.get().as_bytes()),
            Err(error) => {
                malformed = Some(error);
                Err(String::new())
            }
        }
    })
    .map_err(|error| match error {
        ScanError::Callback(error) => malformed.unwrap_or(ScanError::Callback(error)),
        other => other,
    })
}

/// Recognize the manifest envelope before decoding its versioned body.
/// An unsupported or invalid primary remains a bundle refusal.
pub fn manifest(reader: impl std::io::Read) -> Option<Result<Manifest, String>> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Envelope {
        record: String,
        data: Box<serde_json::value::RawValue>,
    }
    #[derive(serde::Deserialize)]
    struct Version {
        format: String,
        version: u32,
    }
    let mut stream = serde_json::Deserializer::from_reader(std::io::BufReader::new(reader))
        .into_iter::<Envelope>();
    let first = stream.next()?.ok()?;
    if first.record != "manifest" {
        return None;
    }
    Some((|| {
        let header: Version =
            serde_json::from_str(first.data.get()).map_err(|error| error.to_string())?;
        Manifest::check_version(&header.format, header.version)
            .map_err(|error| error.to_string())?;
        let manifest: Manifest =
            serde_json::from_str(first.data.get()).map_err(|error| error.to_string())?;
        manifest.validate().map_err(|error| error.to_string())?;
        Ok(manifest)
    })())
}
pub fn recognize(_: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    use serde::de::{IgnoredAny, MapAccess, Visitor};
    struct Header<'a>(&'a mut bool, &'a mut bool);
    struct Data<'a>(&'a mut bool);
    impl<'de> Visitor<'de> for Data<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a bundle manifest type field")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<String>()? {
                if key == "format" {
                    *self.0 = map.next_value::<String>()? == polylogue_model::bundle::FORMAT;
                    return Ok(());
                }
                map.next_value::<IgnoredAny>()?;
            }
            Ok(())
        }
    }
    impl<'de> serde::de::DeserializeSeed<'de> for Data<'_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> Visitor<'de> for Header<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a bundle manifest record")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<String>()? {
                if key == "record" {
                    *self.0 = map.next_value::<String>()? == "manifest";
                } else if key == "data" {
                    map.next_value_seed(Data(&mut *self.1))?;
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
                if *self.0 && *self.1 {
                    return Ok(());
                }
            }
            Ok(())
        }
    }
    let (mut tag, mut format) = (false, false);
    // Recognition reads a prefix. A truncated body after both identifying
    // fields must still reach the bundle parser for a proper refusal.
    serde::Deserializer::deserialize_map(
        &mut serde_json::Deserializer::from_slice(head),
        Header(&mut tag, &mut format),
    )
    .ok();
    tag && format
}
pub fn open(_: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Bundle)))
}
struct Bundle;
fn activity_at(raw: &[u8]) -> Option<i64> {
    // Only the time is read; the rest of the record is skipped.
    #[derive(serde::Deserialize)]
    struct Timed {
        at: Option<polylogue_model::Timestamp>,
    }
    #[derive(serde::Deserialize)]
    struct Data {
        message: Option<Timed>,
        event: Option<Timed>,
    }
    #[derive(serde::Deserialize)]
    struct Item {
        record: String,
        data: Data,
    }
    let item = serde_json::from_slice::<Item>(raw).ok()?;
    let timed = match item.record.as_str() {
        "message" => item.data.message,
        "event" => item.data.event,
        _ => None,
    };
    timed?.at.map(|at| at.unix_ms())
}

impl ExportParser for Bundle {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        // An archive can hold a bundle of annotations written before
        // selections had types. Its header is read as today's.
        let mut first = true;
        let mut archived = None;
        let decode = |bytes: &[u8]| {
            use serde::de::Error as _;
            let decoded = serde_json::from_slice(bytes);
            if std::mem::take(&mut first) {
                return decoded.or_else(|error| {
                    let manifest = archived::convert(bytes).ok_or(error)?;
                    archived = Some(manifest.counts.annotations);
                    Ok(Record::Manifest(Box::new(manifest)))
                });
            }
            match decoded {
                Ok(Record::Annotation(_)) | Err(_) => decoded,
                Ok(_) if archived.is_some() => Err(serde_json::Error::custom(
                    "expected only archived annotations",
                )),
                Ok(_) => decoded,
            }
        };
        let stats = visit_records(reader, decode, |range, record, raw| {
            let mut order = Vec::new();
            if matches!(record, Record::Manifest(_)) {
                order.push(0);
            } else {
                order.push(1);
                order.extend_from_slice(&record.commit().unwrap_or(0).to_be_bytes());
                if let Some(reference) = record.reference() {
                    order.extend_from_slice(reference.as_bytes());
                }
            }
            item.push(
                range,
                crate::export::ItemOrder {
                    sort: order,
                    newest_at: activity_at(raw),
                    replace: None,
                },
                raw,
            )
        })?;
        if archived.is_some_and(|count| stats.elements - 1 != count) {
            return Err(ScanError::malformed("archived annotation count mismatch"));
        }
        Ok(stats)
    }
    fn begin(&mut self, _: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        Ok(None)
    }
    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let record = archived::decode(bytes).map_err(|error| error.to_string())?;
        let kind = match record {
            Record::Manifest(_) => "manifest",
            Record::Session(record) => {
                for copy in record.copy_sources {
                    sink.out.copies.push(CopyObservation::Source {
                        run: copy.run.map_source(Some),
                        expected_members: copy.expected_members,
                    });
                }
                sink.out.sessions.push(record.session);
                "session"
            }
            Record::Message(record) => {
                for copy in record.copied_for {
                    sink.out.copies.push(CopyObservation::Member {
                        run: copy.run.map_source(Some),
                        message: record.message.id.clone(),
                        position: copy.position,
                        agreeing_blocks: copy.agreeing_blocks,
                    });
                }
                sink.push_message(
                    polylogue_model::IdKind::Native,
                    record.message.stated().into_owned(),
                )
                .attributes = polylogue_model::MessageAttributes {
                    owner: Some(record.owner),
                    declared_injections: record
                        .injections
                        .into_iter()
                        .map(|injection| injection.into_declared())
                        .collect(),
                    order: Some(record.order),
                    block_selection: Some(polylogue_model::bundle::ShownBlocks {
                        source_version: record.source_version,
                        block_count: record.block_count,
                        block_ordinals: record.block_ordinals,
                    }),
                    ..Default::default()
                };
                "message"
            }
            Record::TextFragment(_) => {
                sink.records.record(
                    "text_fragment",
                    &RecordOutcome::skipped("a text fragment, which no reader uses"),
                );
                return Ok(());
            }
            Record::Event(record) => {
                // An imported event is named by its exported identity; the
                // empty range at the item's start stands for no source
                // range of its own.
                let mut event = record.event;
                event.range = Some((0, 0));
                forget_unrecorded_eviction(&mut event);
                sink.push_event_row(polylogue_model::EventRow {
                    imported: Some(record.identity),
                    ..event.into()
                });
                "event"
            }
            Record::Document(record) => {
                let mut document = record.document;
                for file in document
                    .blocks
                    .iter_mut()
                    .flat_map(polylogue_model::Block::attachments_mut)
                {
                    *file = file.stated();
                }
                sink.push_document(document);
                "document"
            }
            Record::Link(record) => {
                let mut link = record.link;
                link.copies_prefix = record.recorded_copy;
                sink.out.links.push(link);
                "link"
            }
            Record::Authored(_) | Record::Annotation(_) | Record::Vector(_) => {
                sink.records.record(
                    "authored",
                    &RecordOutcome::skipped("historical state restored by import"),
                );
                return Ok(());
            }
            Record::Blob(_) => "blob",
        };
        sink.records.record(kind, &RecordOutcome::Used);
        Ok(())
    }
}

/// Bundles used to write an empty list of evicted messages for every
/// compaction whose source records no such list, and no source has ever
/// recorded an empty one: in a bundle it says "not recorded".
fn forget_unrecorded_eviction(event: &mut polylogue_model::Event) {
    if event.kind == "compaction"
        && let Some(evicted) = event.data.get_mut("evicted")
        && evicted.as_array().is_some_and(Vec::is_empty)
    {
        *evicted = serde_json::Value::Null;
    }
}

#[cfg(test)]
mod tests;
