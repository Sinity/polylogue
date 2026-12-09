//! Hermes's verification ledger contains observations, not conversation turns.

use super::{Event, Json, Parse, Sink};
use crate::RecordOutcome;
use crate::export::scan_row_dump;
use crate::export::{ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::row_dump::Line;
use polylogue_model::JsonExt;
use std::path::Path;

pub(super) fn recognize(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name == "verification_evidence.db.jsonl")
}

pub(super) fn open() -> Parse {
    Parse::Export(Box::new(Verification::default()))
}

#[derive(Default)]
struct Verification {
    version: Option<Json>,
}

impl ExportParser for Verification {
    fn newest_time(&self) -> fn(&[u8]) -> Option<i64> {
        // The ledger holds observations, not conversation turns.
        |_| None
    }

    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        self.version = None;
        scan_row_dump(reader, |range, _, raw| {
            items.push(range.clone(), range.start.to_be_bytes().to_vec(), None, raw)
        })
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let line = Line::of(&value);
        let (table, row) = match line {
            Ok(Line::Row { table, row }) => (table, Some(row)),
            Ok(Line::Gone { table }) => (table, None),
            _ => (value.str("t").unwrap_or("export"), None),
        };
        if table == "meta"
            && let Some(row) = row.filter(|row| row["key"] == "schema_version")
        {
            self.version = Some(row["value"].clone());
        }
        let deletion = matches!(line, Ok(Line::Gone { .. }));
        if deletion && table == "meta" {
            // Hermes schema 1 has only its schema-version meta row. A deleted
            // or opaque meta key cannot show the schema of later rows.
            self.version = None;
        }
        let (kind, time) = if deletion {
            ("hermes_verification_row_deleted", None)
        } else if matches!(line, Ok(Line::Schema { .. })) {
            // This is metadata about how the rows were read, not a provider record.
            ("hermes_verification_export", None)
        } else if self.version.as_ref().and_then(Json::as_str) != Some("1") {
            sink.records.record(
                table,
                &RecordOutcome::unreadable(
                    "a Hermes verification schema version this reader does not read (it reads version 1); the rows are kept",
                ),
            );
            return Ok(());
        } else {
            match table {
                "verification_events" => ("hermes_verification_event", Some("created_at")),
                "verification_state" => ("hermes_verification_state", Some("last_edit_at")),
                "meta" => {
                    sink.records.record(table, &RecordOutcome::Used);
                    return Ok(());
                }
                _ => {
                    sink.records.record(
                        table,
                        &RecordOutcome::skipped("unrecognized Hermes verification table"),
                    );
                    return Ok(());
                }
            }
        };
        if time.is_some() && row.is_none() {
            sink.records.record(
                table,
                &RecordOutcome::unreadable("verification row is not an object"),
            );
            return Ok(());
        }
        let field_value = time.zip(row).and_then(|(field, row)| row.get(field));
        let at = field_value.and_then(crate::time::rfc3339);
        if let Some(field) = time
            && field_value.is_some_and(|v| !v.is_null())
            && at.is_none()
        {
            sink.out.push_event({ let (at,time_accuracy)=crate::time::parts(None); Event {
                session: None, kind: "hermes_import_diagnostic".into(),
 at, at_quality:time_accuracy.quality, at_precision:time_accuracy.precision, at_until:time_accuracy.until, after: None, range: None,
                data: serde_json::json!({"field":field,"reason":"verification RFC3339 time unreadable; time remains unknown"}),
            } });
        }
        // Preserve status, exit code and changed_paths_json as supplied. Missing
        // or future values do not become a tool outcome or an empty path list.
        sink.records.record(table, &RecordOutcome::Used);
        sink.out.push_event({
            let (at, time_accuracy) = crate::time::parts(at);
            Event {
                session: None,
                kind: kind.into(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: None,
                data: value,
            }
        });
        Ok(())
    }
}
