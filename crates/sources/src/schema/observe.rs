use super::{Column, Observer, TableMetadata, Tree};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Read};
use struson::reader::{
    JsonReader, JsonStreamReader, ReaderError, ReaderErrorKind, ReaderSettings, ValueType,
};

fn invalid() -> serde_json::Error {
    <serde_json::Error as serde::de::Error>::custom("invalid JSON record")
}

/// A record failure: unreadable JSON, or JSON whose structure the record rules refuse.
/// Input errors keep their own kind; everything else is one unreadable record.
enum Fail {
    Input(io::Error),
    Invalid,
}

impl From<ReaderError> for Fail {
    fn from(error: ReaderError) -> Self {
        match error.into_inner().0 {
            ReaderErrorKind::IoError(error) => Self::Input(error),
            _ => Self::Invalid,
        }
    }
}

impl From<Fail> for serde_json::Error {
    fn from(fail: Fail) -> Self {
        match fail {
            Fail::Input(error) => serde_json::Error::io(error),
            Fail::Invalid => invalid(),
        }
    }
}

pub(super) fn read(reader: impl Read, names: &BTreeSet<String>) -> Result<Tree, serde_json::Error> {
    let mut parser = Parser::new(reader);
    let tree = parser.value(names)?;
    parser.end()?;
    Ok(tree)
}

pub(super) fn array(
    reader: impl BufRead,
    names: &BTreeSet<String>,
) -> Result<Observer, serde_json::Error> {
    let mut parser = Parser::new(reader);
    let mut whole = Observer::new(names.clone());
    parser.json.begin_array().map_err(Fail::from)?;
    while parser.json.has_next().map_err(Fail::from)? {
        let tree = parser.value(names)?;
        whole.root.merge(tree, names);
        whole.records += 1;
    }
    parser.json.end_array().map_err(Fail::from)?;
    parser.end()?;
    Ok(whole)
}

/// One row-dump record is accepted atomically, including its closing delimiter.
/// The existing scalar-discarding walker handles row values and ignored fields.
pub(super) struct RowDump {
    pub table: Option<String>,
    pub row: Option<Tree>,
    pub gone: bool,
    pub tables: BTreeMap<String, Option<TableMetadata>>,
}

pub(super) fn row_dump(
    reader: impl Read,
    names: &BTreeSet<String>,
) -> Result<RowDump, serde_json::Error> {
    let mut parser = Parser::new(reader);
    let mut record = RowDump {
        table: None,
        row: None,
        gone: false,
        tables: BTreeMap::new(),
    };
    let mut metadata = BTreeMap::new();
    let mut header = false;
    let mut seen = BTreeSet::new();
    parser.object(|parser, key| {
        if !seen.insert(key.clone()) {
            return Err(Fail::Invalid);
        }
        match key.as_str() {
            "t" => record.table = Some(parser.json.next_str()?.to_owned()),
            "r" => {
                if parser.json.peek()? != ValueType::Object {
                    return Err(Fail::Invalid);
                }
                record.row = Some(parser.tree(names, true)?);
            }
            "gone" => {
                record.gone = parser.json.next_bool()?;
                if !record.gone {
                    return Err(Fail::Invalid);
                }
            }
            "schema" => {
                header = true;
                parser.object(|parser, table| {
                    // Historical SQL-only headers establish table presence, never column types.
                    if record.tables.contains_key(&table) {
                        return Err(Fail::Invalid);
                    }
                    record.tables.insert(table, None);
                    parser.json.next_str()?;
                    Ok(())
                })?;
            }
            "table_metadata" => parser.object(|parser, table| {
                if metadata
                    .insert(table, parser.table_metadata(names)?)
                    .is_some()
                {
                    return Err(Fail::Invalid);
                }
                Ok(())
            })?,
            _ => {
                parser.json.skip_value()?;
            }
        }
        Ok(())
    })?;
    parser.end()?;
    for (name, metadata) in metadata {
        record.tables.insert(name, Some(metadata));
    }
    if (record.row.is_some() || record.gone) != record.table.is_some()
        || (record.row.is_some() && record.gone)
    {
        return Err(invalid());
    }
    if record.row.is_none() && !record.gone && !header && record.tables.is_empty() {
        return Err(invalid());
    }
    Ok(record)
}

struct Parser<R: Read> {
    json: JsonStreamReader<R>,
    parents: u64,
}

struct Frame {
    node: usize,
    parent: u64,
    array: bool,
}

impl<R: Read> Parser<R> {
    fn new(reader: R) -> Self {
        let settings = ReaderSettings {
            // Exports nest arbitrarily deep; struson keeps its nesting on the heap.
            max_nesting_depth: None,
            // Every RFC 8259 number is a readable value, whatever its length or exponent.
            restrict_number_values: false,
            track_path: false,
            ..ReaderSettings::default()
        };
        Self {
            json: JsonStreamReader::new_custom(reader, settings),
            parents: 0,
        }
    }

    /// Fails when anything but whitespace follows the value just read.
    fn end(self) -> Result<(), Fail> {
        Ok(self.json.consume_trailing_whitespace()?)
    }

    fn object(
        &mut self,
        mut member: impl FnMut(&mut Self, String) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        self.json.begin_object()?;
        while self.json.has_next()? {
            let key = self.json.next_name()?.to_owned();
            member(self, key)?;
        }
        Ok(self.json.end_object()?)
    }

    fn integer(&mut self) -> Result<i64, Fail> {
        self.json
            .next_number_as_str()?
            .parse()
            .map_err(|_| Fail::Invalid)
    }

    fn table_metadata(&mut self, names: &BTreeSet<String>) -> Result<TableMetadata, Fail> {
        let mut columns = None;
        let mut without_rowid = None;
        let mut seen = BTreeSet::new();
        self.object(|parser, key| {
            if !seen.insert(key.clone()) {
                return Err(Fail::Invalid);
            }
            match key.as_str() {
                "columns" => {
                    parser.json.begin_array()?;
                    let mut values = Vec::new();
                    while parser.json.has_next()? {
                        let mut fields = serde_json::Map::new();
                        parser.object(|parser, key| {
                            let value = match key.as_str() {
                                "cid" | "primary_key" | "hidden" => Some(parser.integer()?.into()),
                                "name" | "declared_type" => {
                                    Some(parser.json.next_str()?.to_owned().into())
                                }
                                "not_null" => Some(parser.json.next_bool()?.into()),
                                _ => {
                                    parser.tree(names, false)?;
                                    None
                                }
                            };
                            if let Some(value) = value
                                && fields.insert(key, value).is_some()
                            {
                                return Err(Fail::Invalid);
                            }
                            Ok(())
                        })?;
                        values.push(
                            serde_json::from_value::<Column>(fields.into())
                                .map_err(|_| Fail::Invalid)?,
                        );
                    }
                    parser.json.end_array()?;
                    columns = Some(values);
                }
                "without_rowid" => without_rowid = Some(parser.json.next_bool()?),
                _ => {
                    parser.json.skip_value()?;
                }
            }
            Ok(())
        })?;
        Ok(TableMetadata {
            columns: columns.ok_or(Fail::Invalid)?,
            without_rowid: without_rowid.ok_or(Fail::Invalid)?,
        })
    }

    fn value(&mut self, names: &BTreeSet<String>) -> Result<Tree, Fail> {
        self.tree(names, false)
    }

    /// Records the shape of one value without building it; scalars are validated and discarded.
    fn tree(&mut self, names: &BTreeSet<String>, columns: bool) -> Result<Tree, Fail> {
        let mut tree = Tree::default();
        let root = tree.root();
        tree.nodes[root].present = 1;
        let mut frames = Vec::<Frame>::new();
        let mut next = Some(root);
        loop {
            if let Some(node) = next.take() {
                let kind = match self.json.peek()? {
                    ValueType::Array | ValueType::Object => {
                        let array = self.json.peek()? == ValueType::Array;
                        if array {
                            self.json.begin_array()?;
                        } else {
                            self.json.begin_object()?;
                        }
                        self.parents += 1;
                        frames.push(Frame {
                            node,
                            parent: self.parents,
                            array,
                        });
                        if array { "array" } else { "object" }
                    }
                    ValueType::String => {
                        self.json.skip_value()?;
                        "string"
                    }
                    ValueType::Number => {
                        let number = self.json.next_number_as_str()?;
                        if number.contains(['.', 'e', 'E']) {
                            "number"
                        } else {
                            "integer"
                        }
                    }
                    ValueType::Boolean => {
                        self.json.next_bool()?;
                        "boolean"
                    }
                    ValueType::Null => {
                        self.json.next_null()?;
                        "null"
                    }
                };
                tree.kind(node, kind);
            }
            let Some(frame) = frames.last() else {
                break;
            };
            if !self.json.has_next()? {
                if frame.array {
                    self.json.end_array()?;
                } else {
                    self.json.end_object()?;
                }
                frames.pop();
                continue;
            }
            let child = if frame.array {
                let index = tree.child(frame.node, "[]".into());
                tree.count_in_parent(index, frame.parent);
                index
            } else {
                let name = self.json.next_name()?;
                tree.member(
                    frame.node,
                    name,
                    frame.parent,
                    names,
                    columns && frame.node == root,
                )
            };
            next = Some(child);
        }
        Ok(tree)
    }
}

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
        let length = bytes
            .iter()
            .position(|b| *b == b'\n')
            .map_or(bytes.len(), |n| n + 1)
            .min(out.len());
        out[..length].copy_from_slice(&bytes[..length]);
        self.nonwhite |= bytes[..length]
            .iter()
            .any(|byte| !byte.is_ascii_whitespace());
        self.ended = length > 0 && bytes[length - 1] == b'\n';
        self.reader.consume(length);
        Ok(length)
    }
}
