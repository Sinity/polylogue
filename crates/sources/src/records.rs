//! Record and wire-field counts shared by line and document parsers.
//!
//! Its output is versioned by [`crate::parse::PART`].

use crate::fields::{Fields, Found, Source};
use polylogue_model::{CountMismatch, Json, RecordCounts, RecordOutcome};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// A parse step's record counts. Parsers supply record outcomes and field
/// declarations; only the framework can finish and expose the counts.
#[derive(Default, Clone)]
pub struct Records {
    counts: RecordCounts,
    /// Line inputs count their records while splitting them. Document parsers discover
    /// their records while walking the document instead.
    line_count_supplied: bool,
    field_checks: u64,
    wire_origin: Option<&'static str>,
    /// Where the record being read ends in its input, when records are read
    /// one by one.
    end: Option<u64>,
    /// What the records of each scope held, by each declaration that read
    /// them, in the order first used.
    found: BTreeMap<Scope, Vec<(&'static Fields, Found)>>,
}

/// What names the fields of a record beside their paths.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Scope {
    kind: Cow<'static, str>,
    table: Option<String>,
}

impl Records {
    pub(crate) fn lines(records: u64) -> Self {
        Self {
            counts: RecordCounts {
                records,
                ..RecordCounts::default()
            },
            line_count_supplied: true,
            ..Self::default()
        }
    }

    /// The records that follow end at `end` of their input.
    pub(crate) fn read_to(&mut self, end: u64) {
        self.end = Some(end);
    }

    /// Counts one record. For a document this also counts it as read;
    /// splitting lines has already counted the records read.
    pub fn record(&mut self, kind: &str, outcome: &RecordOutcome) {
        if !self.line_count_supplied {
            self.counts.records += 1;
        }
        self.counts.add(kind, outcome);
    }

    /// A field disagrees with other evidence. The enclosing record still counts once.
    pub(crate) fn field_fault(&mut self, kind: &str, reason: &str) {
        *self
            .counts
            .field_faults
            .entry(format!("{kind}: {reason}"))
            .or_default() += 1;
    }

    /// A key the record repeats: JSON readers keep only its last value, so
    /// the earlier values are leaves nothing read. The bytes stay stored.
    pub(crate) fn repeated_key(&mut self, kind: &str, path: &str) {
        self.counts
            .unread(kind, &format!("{path} (repeated key; earlier value)"));
    }

    /// Compares one record with its declaration in one walk.
    pub fn fields(&mut self, kind: &str, value: &Json, declared: &'static Fields) {
        self.account(kind, value, declared, None, false);
    }

    /// Distinguishes the fields of an embedded provider payload from the
    /// enclosing format's declarations and its other providers.
    pub(crate) fn set_wire_origin(&mut self, origin: Option<&'static str>) {
        self.wire_origin = origin;
    }

    fn account(
        &mut self,
        kind: &str,
        value: &Json,
        declared: &'static Fields,
        table: Option<&str>,
        unknown: bool,
    ) {
        self.field_checks += 1;
        let public = declared.kind(kind);
        let scope = Scope {
            kind: match self.wire_origin {
                Some(origin) => Cow::Owned([origin, ":", public].concat()),
                None => Cow::Borrowed(public),
            },
            table: table.map(str::to_owned),
        };
        let read = self.found.entry(scope).or_default();
        let at = read
            .iter()
            .position(|(known, _)| std::ptr::eq(*known, declared))
            .unwrap_or_else(|| {
                read.push((declared, Found::default()));
                read.len() - 1
            });
        let source = Source {
            end: self.end,
            unknown_table: unknown,
        };
        let counts = &mut self.counts;
        read[at]
            .1
            .walk(value, declared, source, |path| counts.unread(kind, path));
    }

    /// Source database table names are schema identifiers. Row scalar bodies
    /// remain absent from these derived observations.
    pub(crate) fn unknown_table(&mut self, kind: &str, table: &str, row: &Json) {
        static ROW: Fields = Fields::new(
            "row",
            &[(
                "",
                crate::fields::Rule::Read(crate::fields::ExpectedType::Object),
            )],
        );
        self.account(kind, row, &ROW, Some(table), true);
    }

    /// The row body has its own table-column scope. Framing leaves are observed
    /// separately, against the row dump's envelope declaration, so a new
    /// header field cannot disappear behind that walk.
    pub(crate) fn unknown_table_row_wrapper(
        &mut self,
        table: &str,
        record: &Json,
        envelope: &'static Fields,
    ) {
        self.account(
            "row envelope",
            &crate::fields::header(record, &["r"]),
            envelope,
            Some(table),
            false,
        );
    }

    /// Producer declarations describe columns, including empty tables. Column
    /// names and SQL type declarations remain values, never observation paths.
    pub fn table_metadata(&mut self, table: &str, metadata: &Json) {
        use crate::fields::{ExpectedType as T, Rule};
        static METADATA: Fields = Fields::new(
            "table_metadata",
            &[
                ("columns", Rule::Read(T::Array)),
                ("columns[].cid", Rule::Read(T::Number)),
                ("columns[].name", Rule::Read(T::String)),
                ("columns[].declared_type", Rule::Read(T::String)),
                ("columns[].not_null", Rule::Read(T::Boolean)),
                ("columns[].primary_key", Rule::Read(T::Number)),
                ("columns[].hidden", Rule::Read(T::Number)),
                ("without_rowid", Rule::Read(T::Boolean)),
            ],
        );
        self.account("table metadata", metadata, &METADATA, Some(table), false);
    }

    pub(crate) fn unknown_table_schema(&mut self, table: &str, schema: &Json) {
        static SCHEMA: Fields = Fields::new(
            "schema",
            &[(
                "",
                crate::fields::Rule::Read(crate::fields::ExpectedType::Any),
            )],
        );
        self.account("schema", schema, &SCHEMA, Some(table), true);
    }

    pub(crate) fn field_checks(&self) -> u64 {
        self.field_checks
    }
    /// A complete kept event is shown by the emitted row. A record
    /// without that row needs its own declaration or its leaves remain unused.
    pub(crate) fn remaining_fields(
        &mut self,
        kind: &str,
        value: &Json,
        root_kept: bool,
        payload_kept: bool,
    ) {
        use crate::fields::{ExpectedType as T, Rule};
        static KEPT: Fields = Fields::new(
            "event",
            &[
                ("", Rule::Kept("complete event payload")),
                ("type", Rule::Read(T::String)),
                ("timestamp", Rule::Read(T::StringOrNumber)),
            ],
        );
        // Each declaration has a kind of its own, which names it.
        static PAYLOAD: Fields = Fields::new(
            "event_payload",
            &[
                ("type", Rule::Read(T::String)),
                ("timestamp", Rule::Read(T::StringOrNumber)),
                ("payload", Rule::Kept("complete event payload as written")),
            ],
        );
        static UNREAD: Fields = Fields::new("unread", &[]);
        self.fields(
            kind,
            value,
            if root_kept {
                &KEPT
            } else if payload_kept {
                &PAYLOAD
            } else {
                &UNREAD
            },
        );
    }

    pub(crate) fn finish(mut self) -> Result<RecordCounts, CountMismatch> {
        self.counts.check()?;
        for (Scope { kind, table }, read) in self.found {
            for (declared, found) in read {
                found.finish(declared, &kind, table.as_deref(), &mut self.counts);
            }
        }
        self.counts.combine_fields();
        Ok(self.counts)
    }
}

#[cfg(test)]
pub(crate) mod tests;
