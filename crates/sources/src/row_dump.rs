//! Tool-database row dumps: the line format the store writes for every
//! captured SQLite database, the one reader of that format every database
//! parser uses ([`Line`]), and the parser for dumps whose origin has no
//! domain parser, which emits only counts and field shapes. The archive owns
//! original rows.
use crate::fields::{ExpectedType as T, Fields, Rule};
use crate::lines::NoState;
use crate::parse::{Parse, ParseStep, Parser};
use crate::{Record, RecordOutcome, Records};
use polylogue_model::Json;
use polylogue_model::JsonExt;

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("row-dump", 1);

pub fn open() -> Parse {
    Parse::Lines(Box::new(RowDump))
}

pub(crate) struct RowDump;

/// The outcome of a deleted row for a parser that keeps no record of the
/// deletion.
pub(crate) const GONE_SKIPPED: &str =
    "row deleted in the tool; its last value stays in the stored row dump";

pub(crate) fn key(value: &Json) -> Option<String> {
    Some(format!("{}\0{}", value.str("t")?, value.get("k")?))
}

/// The first step of a dump whose rows are read in another order than they
/// were written: it counts the rows a later line of the same key replaced.
pub(crate) fn superseded<'a>(
    rows: impl IntoIterator<Item = (&'a str, u64)>,
    length: u64,
    repeats_whole_conversations: bool,
) -> Result<ParseStep, String> {
    let mut records = Records::default();
    let outcome = RecordOutcome::skipped("superseded row stays in the stored input");
    for (table, count) in rows {
        for _ in 0..count {
            records.record(table, &outcome);
        }
    }
    let counts = records.finish().map_err(|error| error.to_string())?;
    Ok(ParseStep {
        repeats_whole_conversations,
        ..ParseStep::whole(Default::default(), counts, length)
    })
}

/// Observes the tables a schema line describes.
pub(crate) fn observe_schema(
    records: &mut Records,
    schema: &serde_json::Map<String, Json>,
    metadata: Option<&serde_json::Map<String, Json>>,
) {
    for (table, definition) in schema {
        records.unknown_table_schema(table, definition);
    }
    for (table, metadata) in metadata.into_iter().flatten() {
        records.table_metadata(table, metadata);
    }
}

/// One line of a row dump.
pub(crate) enum Line<'a> {
    /// The header the store writes when a database's schema changes: each
    /// table's SQL and, when it was read, each table's column metadata.
    Schema {
        schema: &'a serde_json::Map<String, Json>,
        metadata: Option<&'a serde_json::Map<String, Json>>,
    },
    /// A row gone from the database.
    Gone { table: &'a str },
    /// A row's columns.
    Row { table: &'a str, row: &'a Json },
}

impl<'a> Line<'a> {
    /// The line's shape, or why it is not a readable row-dump line.
    pub(crate) fn of(value: &'a Json) -> Result<Self, &'static str> {
        if let Some(schema) = value.get("schema") {
            let schema = schema
                .as_object()
                .ok_or("row-dump schema is not an object")?;
            let metadata = match value.get("table_metadata") {
                None => None,
                Some(metadata) => Some(
                    metadata
                        .as_object()
                        .ok_or("row-dump table metadata is not an object")?,
                ),
            };
            return Ok(Self::Schema { schema, metadata });
        }
        let table = value
            .text("t")
            .ok_or("row-dump record has no table identifier")?;
        if let Some(gone) = value.get("gone") {
            return if gone == &Json::Bool(true) {
                Ok(Self::Gone { table })
            } else {
                Err("row-dump gone marker is not true")
            };
        }
        let row = value
            .get("r")
            .filter(|row| row.is_object())
            .ok_or("row-dump record has no row object")?;
        Ok(Self::Row { table, row })
    }

    /// [`Line::of`], with the line's framing fields checked against the
    /// declarations below. An unreadable line comes back as its outcome.
    pub(crate) fn read(value: &'a Json, records: &mut Records) -> Result<Self, RecordOutcome> {
        let line = Self::of(value);
        match &line {
            Ok(Self::Gone { .. }) => records.fields("gone", value, &GONE),
            Ok(Self::Row { table, .. }) => {
                records.unknown_table_row_wrapper(table, value, &ROW_ENVELOPE)
            }
            _ if value.get("schema").is_some() => records.fields(
                "schema",
                &crate::fields::header(value, &["schema", "table_metadata"]),
                &HEADER,
            ),
            _ => records.fields("row", value, &INVALID),
        }
        line.map_err(RecordOutcome::unreadable)
    }
}

/// The header line the store writes when a database's schema changes.
static HEADER: Fields = Fields::new(
    "schema_header",
    &[
        ("db", Rule::Read(T::String)),
        ("at_ms", Rule::Read(T::Number)),
        ("schema", Rule::Read(T::Object)),
        ("table_metadata", Rule::Read(T::Object)),
        (
            "source",
            Rule::Kept("the database file's identity; stays with the stored rows"),
        ),
    ],
);
/// A row line as the store writes it: table, key, the row's columns, when
/// the snapshot was read, and how the columns are encoded.
static ROW_ENVELOPE: Fields = Fields::new(
    "row_wrapper",
    &[
        ("t", Rule::Read(T::String)),
        (
            "k",
            Rule::ReadWhole("the row's key: its primary-key values, or its rowid"),
        ),
        ("r", Rule::Read(T::Object)),
        ("at_ms", Rule::Read(T::Number)),
        ("encoding", Rule::Read(T::String)),
    ],
);
/// A line saying a row is gone from the database.
static GONE: Fields = Fields::new(
    "gone",
    &[
        ("t", Rule::Read(T::String)),
        (
            "k",
            Rule::ReadWhole("the row's key: its primary-key values, or its rowid"),
        ),
        ("gone", Rule::Read(T::Boolean)),
        ("at_ms", Rule::Read(T::Number)),
    ],
);
static INVALID: Fields = Fields::new("record", &[]);

impl Parser for RowDump {
    type ParserState = NoState;
    fn kind(&self, value: &Json) -> String {
        if value.get("schema").is_some() {
            "schema"
        } else if value.get("gone").is_some() {
            "gone"
        } else {
            "row"
        }
        .into()
    }
    fn parse_record(
        &self,
        _: &mut NoState,
        _: Record<'_>,
        value: &Json,
        _: &mut crate::parse::Output,
        records: &mut Records,
    ) -> RecordOutcome {
        match Line::read(value, records) {
            Ok(Line::Schema { schema, metadata }) => {
                observe_schema(records, schema, metadata);
                RecordOutcome::Used
            }
            Ok(Line::Gone { .. }) => RecordOutcome::skipped(GONE_SKIPPED),
            Ok(Line::Row { table, row }) => {
                records.unknown_table("row", table, row);
                RecordOutcome::skipped("tool table has no domain parser")
            }
            Err(outcome) => {
                // Column metadata beside an unreadable schema is still observed.
                if let Some(tables) = value.get("table_metadata").and_then(Json::as_object) {
                    for (table, metadata) in tables {
                        records.table_metadata(table, metadata);
                    }
                }
                outcome
            }
        }
    }
}

#[cfg(test)]
mod tests;
