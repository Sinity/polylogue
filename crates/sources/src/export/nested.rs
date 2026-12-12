//! Stream a named collection and keep the surrounding JSON metadata.

use super::*;
use polylogue_model::Json;
use serde::de::{Error as _, MapAccess};

pub(crate) fn scan_nested(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    scan_metadata(reader, path, false, Selection::Array, |range, _, raw| {
        item(range, raw)
    })
}

/// A named array whose enclosing objects must have unique field names.
/// Use this for typed wrappers; record schemas remain the caller's concern.
pub(crate) fn scan_nested_unique(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    scan_metadata(
        reader,
        path,
        false,
        Selection::UniqueArray,
        |range, _, raw| item(range, raw),
    )
}

/// Accepts either a bare record array or the named array in a wrapper object.
/// A bare array returns `[]` as metadata; a wrapper keeps its other fields.
pub(crate) fn scan_array_or_nested(
    reader: impl Read,
    path: &[&str],
    mut item: impl FnMut(Range<u64>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    scan_metadata(reader, path, true, Selection::Array, |range, _, raw| {
        item(range, raw)
    })
}

/// A named map. Repeated entry keys reach the caller in source order.
pub(crate) fn scan_map(
    reader: impl Read,
    field: &str,
    mut item: impl FnMut(Range<u64>, &str, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    scan_metadata(
        reader,
        &[field],
        false,
        Selection::Map,
        |range, key, raw| item(range, key.expect("a map value has a key"), raw),
    )
}

fn scan_metadata(
    reader: impl Read,
    path: &[&str],
    root_array: bool,
    selection: Selection,
    mut item: impl FnMut(Range<u64>, Option<&str>, &RawValue) -> Result<(), String>,
) -> Result<(Json, ScanStats), ScanError> {
    let scan_state = Rc::new(RefCell::new(ScanState::default()));
    let input = PositionReader::new(reader, &scan_state);
    let mut de = serde_json::Deserializer::from_reader(input);
    let result = NestedExport {
        path,
        root_array,
        selection,
        scan_state: &scan_state,
        item: &mut item,
    }
    .deserialize(&mut de);
    let metadata = result.map_err(|error| scan_error(error, &scan_state))?;
    let stats = finish_scan(de.end(), &scan_state)?;
    Ok((metadata, stats))
}

#[derive(Clone, Copy)]
enum Selection {
    Array,
    UniqueArray,
    Map,
}

struct NestedExport<'a, F> {
    path: &'a [&'a str],
    root_array: bool,
    selection: Selection,
    scan_state: &'a Rc<RefCell<ScanState>>,
    item: &'a mut F,
}
impl<'de, F: FnMut(Range<u64>, Option<&str>, &RawValue) -> Result<(), String>> DeserializeSeed<'de>
    for NestedExport<'_, F>
{
    type Value = Json;
    fn deserialize<D: serde::Deserializer<'de>>(self, de: D) -> Result<Json, D::Error> {
        if matches!(self.selection, Selection::Map) {
            de.deserialize_map(self)
        } else {
            de.deserialize_any(self)
        }
    }
}
impl<'de, F: FnMut(Range<u64>, Option<&str>, &RawValue) -> Result<(), String>> Visitor<'de>
    for NestedExport<'_, F>
{
    type Value = Json;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if matches!(self.selection, Selection::Map) {
            "an export object"
        } else {
            "JSON metadata or the selected array"
        })
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut value = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let repeated = value.contains_key(&key);
            if repeated && matches!(self.selection, Selection::UniqueArray) {
                return Err(A::Error::custom("duplicate export metadata field"));
            }
            let child = if self.path.first() == Some(&key.as_str()) {
                if repeated {
                    return Err(A::Error::custom(
                        if matches!(self.selection, Selection::Map) {
                            "duplicate streamed-map field"
                        } else {
                            "duplicate streamed-array field"
                        },
                    ));
                }
                if matches!(self.selection, Selection::Map) {
                    map.next_value_seed(MapSeed {
                        scan_state: self.scan_state,
                        duplicates: DuplicateKeys::EmitAll,
                        item: &mut |range, key: &str, raw: &RawValue| {
                            (self.item)(range, Some(key), raw)
                        },
                    })?;
                    Json::Object(Default::default())
                } else {
                    map.next_value_seed(NestedExport {
                        path: &self.path[1..],
                        root_array: false,
                        selection: self.selection,
                        scan_state: self.scan_state,
                        item: self.item,
                    })?
                }
            } else {
                map.next_value::<Json>()?
            };
            value.insert(key, child);
        }
        Ok(Json::Object(value))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        if self.path.is_empty() || self.root_array {
            ArraySeed {
                scan_state: self.scan_state,
                item: &mut |range, raw: &RawValue| (self.item)(range, None, raw),
            }
            .visit_seq(seq)?;
            return Ok(Json::Array(Vec::new()));
        }
        let mut items = Vec::new();
        while let Some(value) = seq.next_element::<Json>()? {
            items.push(value);
        }
        Ok(Json::Array(items))
    }
    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Json, E> {
        Ok(v.into())
    }
    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Json, E> {
        Ok(v.into())
    }
    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Json, E> {
        Ok(v.into())
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Json, E> {
        Ok(Json::from(v))
    }
    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Json, E> {
        Ok(v.into())
    }
    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Json, E> {
        Ok(v.into())
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}
