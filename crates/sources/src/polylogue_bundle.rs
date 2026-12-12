//! Current bundle records, framed one record at a time.
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("polylogue-bundle", 1);
/// The bundle record format, versioned where the model defines it.
pub const FORMAT: crate::origin::ParserPart =
    crate::origin::ParserPart::new("bundle-format", polylogue_model::bundle::VERSION);

pub const ORIGIN: &str = "polylogue-bundle";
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
    mut accept: impl FnMut(Range<u64>, Record, &[u8]) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let (first, prefix) = crate::export::peek_first_byte(reader)?;
    let input = std::io::Read::chain(std::io::Cursor::new(prefix), reader);
    let mut one = |range, raw: &serde_json::value::RawValue| {
        let record: Record = serde_json::from_str(raw.get()).map_err(|error| error.to_string())?;
        record.validate().map_err(|error| error.to_string())?;
        accept(range, record, raw.get().as_bytes())
    };
    if first == Some(b'[') {
        return crate::export::scan(input, one);
    }
    let mut stream = serde_json::Deserializer::from_reader(input)
        .into_iter::<Box<serde_json::value::RawValue>>();
    let mut stats = ScanStats::default();
    while let Some(raw) = stream.next() {
        let raw = raw.map_err(ScanError::Malformed)?;
        let end = stream.byte_offset() as u64;
        one(end - raw.get().len() as u64..end, &raw).map_err(ScanError::Callback)?;
        stats.elements += 1;
        stats.peak_element_bytes = stats.peak_element_bytes.max(raw.get().len());
    }
    Ok(stats)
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
    let _ = serde::Deserializer::deserialize_map(
        &mut serde_json::Deserializer::from_slice(head),
        Header(&mut tag, &mut format),
    );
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
        visit(reader, |range, record, raw| {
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
        })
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
        let record: Record = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        let at = sink.position();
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
                sink.out.messages.push(polylogue_model::MessageRow {
                    response: None,
                    page_text: false,
                    id_kind: polylogue_model::IdKind::Native,
                    offset: at,
                    end: at,
                    message: record.message,
                    attributes: polylogue_model::MessageAttributes {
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
                    },
                });
                "message"
            }
            Record::TextFragment(record) => {
                sink.out
                    .fragments
                    .push(polylogue_model::batch::FragmentRow {
                        offset: at,
                        end: at,
                        record: *record,
                    });
                "text_fragment"
            }
            Record::Event(record) => {
                let mut event = record.event;
                event.range = Some((at, at));
                sink.out.events.push(polylogue_model::EventRow {
                    imported: Some(record.identity),
                    ..event.into()
                });
                "event"
            }
            Record::Document(record) => {
                sink.out.documents.push(polylogue_model::DocumentRow {
                    offset: at,
                    end: at,
                    document: record.document,
                });
                "document"
            }
            Record::Link(record) => {
                let mut link = record.link;
                link.copies_prefix = record.recorded_copy;
                sink.out.links.push(link);
                "link"
            }
            Record::Authored(_)
            | Record::Annotation(_)
            | Record::Alternate(_)
            | Record::AlternatePart(_) => {
                let kind = match record {
                    Record::Alternate(_) => "alternate",
                    Record::AlternatePart(_) => "alternate_part",
                    _ => "authored",
                };
                sink.records.record(
                    kind,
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

#[cfg(test)]
mod tests;
