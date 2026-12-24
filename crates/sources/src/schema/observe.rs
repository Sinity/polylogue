//! The shape of each record, taken from its bytes in the one walk
//! ([`crate::walk`]). Scalars are looked at one at a time and not kept.

use super::{Column, Observer, TableMetadata, Tree};
use crate::walk::{Met, Path, Shape, Step, Walk};
use polylogue_model::{Json, JsonType};
use serde::de::{DeserializeSeed, Deserializer, Error as _, SeqAccess, Visitor};
use serde_json::Error;
use serde_json::value::RawValue;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{self, BufRead, BufReader, Read};

fn invalid() -> Error {
    Error::custom("invalid JSON record")
}

/// What is wrong with a record is not said: it can quote the record.
fn unquoted(error: Error) -> Error {
    if error.is_io() { error } else { invalid() }
}

type Decoder<R> = serde_json::Deserializer<serde_json::de::IoRead<BufReader<R>>>;

/// Decodes all of `reader` as one value.
fn whole<R: Read, T>(
    reader: R,
    decode: impl FnOnce(&mut Decoder<R>) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut decoder = serde_json::Deserializer::from_reader(BufReader::new(reader));
    decoder.disable_recursion_limit();
    decode(&mut decoder)
        .and_then(|value| decoder.end().map(|()| value))
        .map_err(unquoted)
}

pub(super) fn read(reader: impl Read, names: &BTreeSet<String>) -> Result<Tree, Error> {
    let record = Record {
        names,
        columns: false,
    };
    whole(reader, |decoder| record.deserialize(decoder))
}

/// The records of an array, in one observer.
pub(super) fn array(reader: impl Read, names: &BTreeSet<String>) -> Result<Observer, Error> {
    struct Records<'a>(&'a BTreeSet<String>);
    impl<'de> Visitor<'de> for Records<'_> {
        type Value = Observer;
        fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            out.write_str("an array of records")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Observer, A::Error> {
            let mut observer = Observer::new(self.0.clone());
            while let Some(tree) = items.next_element_seed(Record {
                names: self.0,
                columns: false,
            })? {
                observer.root.merge(tree, self.0);
                observer.records += 1;
            }
            Ok(observer)
        }
    }
    whole(reader, |decoder| decoder.deserialize_seq(Records(names)))
}

/// One record, walked into a tree of its own: one that turns out to be
/// malformed adds nothing.
#[derive(Clone, Copy)]
struct Record<'a> {
    names: &'a BTreeSet<String>,
    /// The record's own members are a table's columns, which are never the
    /// keys of a map.
    columns: bool,
}

impl<'de> DeserializeSeed<'de> for Record<'_> {
    type Value = Tree;

    fn deserialize<D: Deserializer<'de>>(self, source: D) -> Result<Tree, D::Error> {
        let mut tree = Tree::default();
        let root = tree.root();
        tree.nodes[root].present = 1;
        let mut growing = Growing {
            tree: &mut tree,
            record: self,
            values: 1,
        };
        Walk::new(&mut growing, (root, 1)).deserialize(source)?;
        Ok(tree)
    }
}

struct Growing<'a> {
    tree: &'a mut Tree,
    record: Record<'a>,
    /// Numbers each value, so a path counts once in the value above it.
    values: u64,
}

impl Shape for Growing<'_> {
    /// The value's node and number.
    type At = (usize, u64);

    fn below(&mut self, (node, number): Self::At, step: Step<'_>) -> Option<Self::At> {
        let below = match step {
            Step::Element => {
                let below = self.tree.child(node, "[]".into());
                self.tree.count_in_parent(below, number);
                below
            }
            Step::Key(name) => {
                let column = self.record.columns && node == 0;
                self.tree
                    .member(node, name, number, self.record.names, column)
            }
        };
        self.values += 1;
        Some((below, self.values))
    }

    fn value(&mut self, (node, _): Self::At, met: Met<'_>, _: &Path<'_>) {
        let kind = if met.json_type == JsonType::Number && met.integer {
            "integer"
        } else {
            met.json_type.as_str()
        };
        self.tree.kind(node, kind);
    }
}

/// One line of a row dump, accepted or refused whole.
pub(super) struct RowDump {
    pub table: Option<String>,
    pub row: Option<Tree>,
    pub gone: bool,
    pub tables: BTreeMap<String, Option<TableMetadata>>,
}

/// A row dump's line as written. What names a table twice says it twice: the
/// last is taken.
#[derive(serde::Deserialize)]
struct Written {
    t: Option<String>,
    r: Option<Box<RawValue>>,
    gone: Option<bool>,
    /// Each table's SQL, which is not kept.
    schema: Option<BTreeMap<String, String>>,
    table_metadata: Option<BTreeMap<String, StoredMetadata>>,
}

#[derive(serde::Deserialize)]
struct StoredMetadata {
    columns: Vec<serde_json::Map<String, Json>>,
    without_rowid: bool,
}

impl StoredMetadata {
    /// Without what a schema does not report, such as default expressions.
    fn reported(self) -> Result<TableMetadata, Error> {
        const REPORTED: [&str; 6] = [
            "cid",
            "name",
            "declared_type",
            "not_null",
            "primary_key",
            "hidden",
        ];
        let columns = self.columns.into_iter().map(|mut column| {
            column.retain(|name, _| REPORTED.contains(&name.as_str()));
            serde_json::from_value::<Column>(column.into())
        });
        Ok(TableMetadata {
            columns: columns.collect::<Result<_, _>>()?,
            without_rowid: self.without_rowid,
        })
    }
}

pub(super) fn row_dump(reader: impl Read, names: &BTreeSet<String>) -> Result<RowDump, Error> {
    let line: Written = whole(reader, |decoder| serde::Deserialize::deserialize(decoder))?;
    let names_row = line.r.is_some() != line.gone.is_some();
    let names_tables = line.schema.is_some()
        || line
            .table_metadata
            .as_ref()
            .is_some_and(|tables| !tables.is_empty());
    let readable = match &line.t {
        Some(_) => names_row,
        None => line.r.is_none() && line.gone.is_none() && names_tables,
    };
    if !readable || line.gone == Some(false) {
        return Err(invalid());
    }
    let row = line
        .r
        .map(|row| {
            if !row.get().starts_with('{') {
                return Err(invalid());
            }
            let record = Record {
                names,
                columns: true,
            };
            whole(row.get().as_bytes(), |decoder| record.deserialize(decoder))
        })
        .transpose()?;
    let mut tables: BTreeMap<_, _> = line
        .schema
        .into_iter()
        .flatten()
        .map(|(table, _)| (table, None))
        .collect();
    for (table, metadata) in line.table_metadata.into_iter().flatten() {
        let metadata = metadata.reported().map_err(unquoted)?;
        tables.insert(table, Some(metadata));
    }
    Ok(RowDump {
        table: line.t,
        row,
        gone: line.gone.is_some(),
        tables,
    })
}

/// The bytes of one line of `reader`.
pub(super) struct Line<'a, R> {
    pub reader: &'a mut R,
    pub ended: bool,
    pub nonwhite: bool,
}
impl<R: BufRead> Read for Line<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.ended || out.is_empty() {
            return Ok(0);
        }
        let bytes = self.reader.fill_buf()?;
        let bytes = &bytes[..bytes.len().min(out.len())];
        let length = memchr::memchr(b'\n', bytes).map_or(bytes.len(), |n| n + 1);
        out[..length].copy_from_slice(&bytes[..length]);
        self.nonwhite |= bytes[..length]
            .iter()
            .any(|byte| !byte.is_ascii_whitespace());
        self.ended = length > 0 && bytes[length - 1] == b'\n';
        self.reader.consume(length);
        Ok(length)
    }
}
