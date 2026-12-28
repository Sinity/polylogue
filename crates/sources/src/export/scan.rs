//! The ways an export's records are found in it: elements of one array or
//! map, wherever its wrapper holds it, with the rest of the wrapper kept.

use super::reader::Reader;
use super::{ScanError, ScanStats};
use polylogue_model::Json;
use serde_json::value::RawValue;
use std::collections::HashSet;
use std::io::Read;
use std::ops::Range;

type Item<'a> = dyn FnMut(Range<u64>, Option<&str>, &RawValue) -> Result<(), String> + 'a;

/// Calls `item` once per complete element. Only the current raw element is
/// buffered. A callback error stops decoding; the outer document is valid only
/// after this returns successfully, including the trailing EOF check.
pub fn scan(
    reader: impl Read,
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut reader = Reader::new(reader)?;
    reader.array(|reader| reader.element(&mut item))?;
    reader.end()
}

/// Single-conversation exports use the same item pipeline as an export array.
/// The array path buffers one conversation, and the object path is one conversation.
pub(crate) fn scan_array_or_object(
    reader: impl Read,
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut reader = Reader::new(reader)?;
    if reader.peek()? == Some(b'{') {
        reader.element(item)?;
    } else {
        reader.array(|reader| reader.element(&mut item))?;
    }
    reader.end()
}

/// The elements of one array, or values written one after another.
pub(crate) fn scan_array_or_values(
    reader: impl Read,
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut reader = Reader::new(reader)?;
    if reader.peek()? == Some(b'[') {
        reader.array(|reader| reader.element(&mut item))?;
    } else {
        while reader.peek()?.is_some() {
            reader.element(&mut item)?;
        }
    }
    reader.end()
}

/// The field `name` of the document's first object, by which a caller can
/// tell which reader the document needs. The input is then read from its
/// beginning again.
pub(crate) fn first_field(
    reader: &mut dyn super::Input,
    name: &str,
) -> Result<Option<Json>, ScanError> {
    let value = Reader::new(&mut *reader)?.field(name)?;
    reader
        .rewind()
        .map_err(|error| ScanError::Input(serde_json::Error::io(error)))?;
    Ok(value)
}

/// A named array, with the rest of the document as metadata.
pub(crate) fn scan_nested(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    let rules = Wrapper::default();
    with_metadata(reader, path, rules, &mut |range, _, raw| item(range, raw))
}

/// A named array whose enclosing objects must have unique field names.
/// Use this for typed wrappers; record schemas remain the caller's concern.
pub(crate) fn scan_nested_unique(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    let rules = Wrapper {
        unique: true,
        ..Default::default()
    };
    with_metadata(reader, path, rules, &mut |range, _, raw| item(range, raw))
}

/// Accepts either a bare record array or the named array in a wrapper object.
/// A bare array returns `[]` as metadata; a wrapper keeps its other fields.
pub(crate) fn scan_array_or_nested(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    let rules = Wrapper {
        bare_array: true,
        ..Default::default()
    };
    with_metadata(reader, path, rules, &mut |range, _, raw| item(range, raw))
}

/// A named map. Repeated entry keys reach the caller in source order.
pub(crate) fn scan_map(
    reader: impl Read,
    field: &str,
    mut item: impl FnMut(Range<u64>, &str, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    let rules = Wrapper {
        map: true,
        ..Default::default()
    };
    with_metadata(reader, &[field], rules, &mut |range, key, raw| {
        item(range, key.expect("a map value has a key"), raw)
    })
}

#[derive(Clone, Copy, Default)]
struct Wrapper {
    /// Refuses a repeated field in an object on the path.
    unique: bool,
    /// The document itself may be the array.
    bare_array: bool,
    /// The named value is a map, and so is the document.
    map: bool,
}

fn with_metadata(
    reader: impl Read,
    path: &[&str],
    rules: Wrapper,
    item: &mut Item<'_>,
) -> Result<(Json, ScanStats), ScanError> {
    let mut reader = Reader::new(reader)?;
    let metadata = if rules.bare_array && reader.peek()? == Some(b'[') {
        elements(&mut reader, item)?
    } else {
        wrapper(&mut reader, path, rules, item)?
    };
    Ok((metadata, reader.end()?))
}

fn elements(reader: &mut Reader<impl Read>, item: &mut Item<'_>) -> Result<Json, ScanError> {
    reader.array(|reader| reader.element(|range, raw| item(range, None, raw)))?;
    Ok(Json::Array(Vec::new()))
}

/// A value on the path, without the elements it names.
fn wrapper(
    reader: &mut Reader<impl Read>,
    path: &[&str],
    rules: Wrapper,
    item: &mut Item<'_>,
) -> Result<Json, ScanError> {
    match reader.peek()? {
        Some(b'[') if path.is_empty() && !rules.map => return elements(reader, item),
        Some(b'{') => {}
        _ if !rules.map => return reader.value(),
        _ => {}
    }
    let mut fields = serde_json::Map::new();
    reader.object(|reader, key| {
        let repeated = fields.contains_key(&key);
        let value = if path.first() != Some(&key.as_str()) {
            if repeated && rules.unique {
                return Err(reader.refuse("duplicate export metadata field"));
            }
            reader.value()?
        } else if repeated {
            return Err(reader.refuse("duplicate field on the path to the records"));
        } else if rules.map {
            reader
                .object(|reader, key| reader.element(|range, raw| item(range, Some(&key), raw)))?;
            Json::Object(Default::default())
        } else {
            wrapper(reader, &path[1..], rules, item)?
        };
        fields.insert(key, value);
        Ok(())
    })?;
    Ok(Json::Object(fields))
}

#[derive(Clone, Copy)]
pub(crate) enum FieldShape {
    Value,
    Array,
    Map,
    Objects,
}

pub(crate) struct ObjectFields {
    pub start: u64,
    pub end: u64,
    pub parent: Option<u64>,
    pub fields: Json,
}

/// Selected fields, array elements or map values of one object, or of each
/// in an array. Of the other fields only those named in `keep` are kept: a
/// selected value never enters the metadata.
pub(crate) fn scan_objects(
    reader: impl Read,
    array: bool,
    frames: &[(&str, FieldShape)],
    keep: &[&str],
    mut item: impl FnMut(u64, &str, Option<&str>, Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Vec<ObjectFields>, ScanStats), ScanError> {
    let mut reader = Reader::new(reader)?;
    let mut objects = Objects {
        frames,
        keep,
        item: &mut item,
        found: Vec::new(),
    };
    if array {
        reader.array(|reader| objects.read(reader, None))?;
    } else {
        objects.read(&mut reader, None)?;
    }
    Ok((objects.found, reader.end()?))
}

type FieldItem<'a> =
    dyn FnMut(u64, &str, Option<&str>, Range<u64>, &RawValue) -> Result<(), String> + 'a;

struct Objects<'a> {
    frames: &'a [(&'a str, FieldShape)],
    keep: &'a [&'a str],
    item: &'a mut FieldItem<'a>,
    found: Vec<ObjectFields>,
}

impl Objects<'_> {
    fn read(
        &mut self,
        reader: &mut Reader<impl Read>,
        parent: Option<u64>,
    ) -> Result<(), ScanError> {
        reader.peek()?;
        let start = reader.position();
        let mut fields = serde_json::Map::new();
        reader.object(|reader, key| {
            if fields.contains_key(&key) {
                return Err(reader.refuse("duplicate export object field"));
            }
            let frame = self.frames.iter().find(|(name, _)| *name == key);
            let value = if let Some((_, shape)) = frame {
                self.field(reader, start, &key, *shape)?
            } else if self.keep.contains(&key.as_str()) {
                let before = reader.position();
                let value = reader.value()?;
                let bytes = (reader.position() - before) as usize;
                reader.stats.peak_element_bytes = reader.stats.peak_element_bytes.max(bytes);
                value
            } else {
                reader.skip()?;
                Json::Null
            };
            fields.insert(key, value);
            Ok(())
        })?;
        self.found.push(ObjectFields {
            start,
            end: reader.position(),
            parent,
            fields: Json::Object(fields),
        });
        Ok(())
    }

    /// Hands over a selected field, and returns what stands for it.
    fn field(
        &mut self,
        reader: &mut Reader<impl Read>,
        object: u64,
        field: &str,
        shape: FieldShape,
    ) -> Result<Json, ScanError> {
        let null = reader.peek()? == Some(b'n');
        match shape {
            FieldShape::Objects => {
                reader.array(|reader| self.read(reader, Some(object)))?;
                Ok(Json::Array(Vec::new()))
            }
            // An explicit null is a record of its own, distinct from an
            // absent or empty collection.
            FieldShape::Array | FieldShape::Map if null => {
                self.field(reader, object, field, FieldShape::Value)
            }
            FieldShape::Value => {
                reader.element(|range, raw| (self.item)(object, field, None, range, raw))?;
                Ok(Json::Null)
            }
            FieldShape::Array => {
                reader.array(|reader| {
                    reader.element(|range, raw| (self.item)(object, field, None, range, raw))
                })?;
                Ok(Json::Array(Vec::new()))
            }
            FieldShape::Map => {
                let mut seen = HashSet::new();
                reader.object(|reader, key| {
                    if seen.contains(&key) {
                        return Err(reader.refuse("duplicate export map key"));
                    }
                    reader
                        .element(|range, raw| (self.item)(object, field, Some(&key), range, raw))?;
                    seen.insert(key);
                    Ok(())
                })?;
                Ok(Json::Object(Default::default()))
            }
        }
    }
}

/// Repeated arrays along an OTLP-style field path; wrapper values are
/// discarded.
pub(crate) fn scan_path(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<ScanStats, ScanError> {
    let mut reader = Reader::new(reader)?;
    along(&mut reader, path, false, &mut |range, _, raw| {
        item(range, raw)
    })?;
    reader.end()
}

/// `listed` when the value may be an array of what the path goes on in.
fn along(
    reader: &mut Reader<impl Read>,
    path: &[&str],
    listed: bool,
    item: &mut Item<'_>,
) -> Result<(), ScanError> {
    match reader.peek()? {
        Some(b'{') => {
            let mut selected = false;
            reader.object(|reader, key| {
                if path.first() != Some(&key.as_str()) {
                    return reader.skip();
                }
                if std::mem::replace(&mut selected, true) {
                    return Err(reader.refuse("duplicate field on the path to the records"));
                }
                along(reader, &path[1..], true, item)
            })
        }
        Some(b'[') if listed && path.is_empty() => elements(reader, item).map(drop),
        Some(b'[') if listed => reader.array(|reader| along(reader, path, false, item)),
        _ => reader.skip(),
    }
}

/// The path of the first object key an element already read as JSON repeats,
/// if any. Readers of the element see only the key's last value.
pub(super) fn first_repeated_key(bytes: &[u8]) -> Option<String> {
    fn walk(
        reader: &mut Reader<impl Read>,
        path: &mut Vec<String>,
        found: &mut Option<String>,
    ) -> Result<(), ScanError> {
        match reader.peek()? {
            Some(b'{') => {
                let mut keys = HashSet::new();
                reader.object(|reader, key| {
                    let repeated = !keys.insert(key.clone());
                    path.push(key);
                    if repeated && found.is_none() {
                        *found = Some(path.join("."));
                    }
                    walk(reader, path, found)?;
                    path.pop();
                    Ok(())
                })
            }
            Some(b'[') => {
                path.push("[]".into());
                reader.array(|reader| walk(reader, path, found))?;
                path.pop();
                Ok(())
            }
            _ => reader.pass(),
        }
    }
    let mut found = None;
    walk(&mut Reader::new(bytes).ok()?, &mut Vec::new(), &mut found).ok()?;
    found
}
