//! Each leaf is read at its path, kept in row attributes, or reported unused.
//!
//! Its output is versioned by [`crate::parse::PART`].

use crate::walk::{Met, Path, Shape, Step, Walk};
use polylogue_model::{HeldFields, Json, JsonType, RecordCounts, UnexpectedField};
use serde::de::DeserializeSeed;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

/// Expected field shapes are declarations, never inferred from provider values.
/// Nullable fields accept null separately from an absent field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedType {
    String,
    Number,
    Boolean,
    Object,
    Array,
    StringOrArray,
    StringOrObject,
    StringOrNumber,
    NumberOrObject,
    /// Tool inputs and results have an explicitly open JSON value shape.
    Any,
}

pub struct KnownKinds {
    pub path: &'static str,
    pub values: &'static [&'static str],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Reads this value. A container does not account for its children.
    Read(ExpectedType),
    /// Keeps this value, including its descendants, in row attributes. Its
    /// path names one value: it holds no `[]` or `*`
    /// ([`Fields::new`] refuses one that does).
    Kept(&'static str),
    /// Reads this value whole, with its descendants, into the row built from
    /// the element that holds it (a call's input, a result's data, a block's
    /// attributes). The parser that reads the element stores it, so
    /// [`attributes`] does not copy it.
    ReadWhole(&'static str),
    /// A known field with no parsed representation. Its leaves remain unused.
    Excluded(&'static str),
}

/// Dotted object keys and `[]` array elements. Unknown arrays count each
/// occurrence separately. Nothing below a value kept or read whole is looked
/// at, except what the declaration names there.
pub struct Fields {
    rules: &'static [(&'static str, Rule)],
    pub dynamic_maps: &'static [&'static str],
    pub known_kinds: &'static [KnownKinds],
    /// The kind of the records this declaration reads.
    record_kind: &'static str,
    compiled: OnceLock<Declaration>,
}

impl Fields {
    /// A declaration for records of kind `kind`, which names this
    /// declaration alone among its origin's. A kept path that holds `[]` or
    /// `*` names many values, which no attribute can hold; such a declaration
    /// does not build (declarations are statics, so this fails the build).
    pub const fn new(kind: &'static str, rules: &'static [(&'static str, Rule)]) -> Self {
        if let Err(message) = check(rules) {
            panic!("{}", message);
        }
        Self {
            rules,
            dynamic_maps: &[],
            known_kinds: &[],
            record_kind: kind,
            compiled: OnceLock::new(),
        }
    }
    pub const fn shape(
        mut self,
        maps: &'static [&'static str],
        kinds: &'static [KnownKinds],
    ) -> Self {
        self.dynamic_maps = maps;
        self.known_kinds = kinds;
        self
    }
    /// Public record kinds come from declarations, never arbitrary wire scalars.
    /// A kind names one declaration: the declaration's own kind, or a `type`
    /// it lists as known.
    pub fn kind(&self, supplied: &str) -> &'static str {
        let tail = supplied.rsplit('/').next().unwrap_or(supplied);
        self.known_kinds
            .iter()
            .filter(|known| known.path == "type")
            .find_map(|known| known.values.iter().copied().find(|kind| *kind == tail))
            .unwrap_or(self.record_kind)
    }
    pub fn declarations(&self) -> &'static [(&'static str, Rule)] {
        self.rules
    }
    /// What this declaration finds in records already compared with an
    /// earlier one, from what that comparison stored: `held` and the
    /// `unexpected` values of the same record kind. The earlier walk kept
    /// every value its declaration did not name, so a declaration that only
    /// reads more needs no record again. None where the stored facts do not
    /// say: the earlier one names a path this one does not or expects other
    /// types there, a value it left unread was a container, or the records
    /// held a value that only this one keeps whole.
    pub fn restate(
        &self,
        held: &HeldFields,
        unexpected: Vec<UnexpectedField>,
    ) -> Option<(HeldFields, Vec<UnexpectedField>)> {
        let Declaration { places, stated } = self.compiled();
        let places = &places[RECORD..];
        let before: Vec<(String, Vec<JsonType>)> = serde_json::from_str(&held.declaration).ok()?;
        let mut had = HashMap::new();
        for (bit, (path, expected)) in before.iter().enumerate() {
            let place = places.iter().find(|place| place.path == *path)?;
            let read_now = matches!(place.rule, Some(Rule::Read(_)));
            let was_held = held.held.get(bit / 8)? & (1 << (bit % 8)) != 0;
            if expected != place.expected {
                let below = format!("{path}/");
                let said = |field: &UnexpectedField| field.path == *path;
                if expected != JsonType::ALL
                    || !read_now
                    || was_held && !unexpected.iter().any(said)
                    || unexpected
                        .iter()
                        .any(|field| field.path.starts_with(&below))
                {
                    return None;
                }
            }
            had.insert(path.as_str(), was_held);
        }
        // Whether the value above a place is one a walk goes into.
        let looked_at = |place: &Place| {
            let above = place.path.rsplit_once('/').map(|(above, _)| above);
            places
                .iter()
                .any(|place| Some(place.path.as_str()) == above && !place.kept && !place.dynamic)
        };
        let mut bits = vec![0_u8; places.len().div_ceil(8)];
        for (bit, place) in places.iter().enumerate() {
            let holds = match had.get(place.path.as_str()) {
                Some(holds) => *holds,
                None => {
                    let below = format!("{}/", place.path);
                    let was_there = unexpected
                        .iter()
                        .any(|field| field.path == place.path || field.path.starts_with(&below));
                    // What lies below a value taken whole was not looked at,
                    // or is stored as the new walk would not state it.
                    if (place.kept || place.dynamic) && (was_there || !looked_at(place)) {
                        return None;
                    }
                    unexpected.iter().any(|field| field.path == place.path)
                }
            };
            if holds {
                bits[bit / 8] |= 1 << (bit % 8);
            }
        }
        let unexpected = unexpected
            .into_iter()
            .filter_map(|mut field| {
                let place = places.iter().find(|place| place.path == field.path);
                if let Some(place) = place
                    && matches!(place.rule, Some(Rule::Read(_)))
                {
                    field.unused = 0;
                    field.expected = place.expected.to_vec();
                    if place.expected.contains(&field.json_type) && field.unknown_kinds == 0 {
                        return None;
                    }
                }
                Some(field)
            })
            .collect();
        let held = HeldFields {
            declaration: stated.clone(),
            held: bits,
            ..held.clone()
        };
        Some((held, unexpected))
    }

    /// The dotted paths of the values this declaration reads: their leaves
    /// are never counted as unread.
    pub fn read_paths(&self) -> impl Iterator<Item = &'static str> {
        self.rules
            .iter()
            .filter(|(_, rule)| matches!(rule, Rule::Read(_)))
            .map(|(path, _)| *path)
    }

    fn compiled(&self) -> &Declaration {
        self.compiled.get_or_init(|| Declaration::new(self))
    }
}

/// Refuses a kept declaration whose path holds an array element or a map
/// wildcard: [`attributes`] copies one value per kept path.
pub const fn check(rules: &[(&str, Rule)]) -> Result<(), &'static str> {
    let mut index = 0;
    while index < rules.len() {
        if let Rule::Kept(_) = rules[index].1
            && names_many(rules[index].0.as_bytes())
        {
            return Err(
                "a kept field path holds `[]` or `*`; declare it ReadWhole where the parser stores it",
            );
        }
        index += 1;
    }
    Ok(())
}

/// Whether a declared path holds `[]`, or `*` as a whole segment.
const fn names_many(path: &[u8]) -> bool {
    let mut at = 0;
    while at < path.len() {
        if path[at] == b'[' && at + 1 < path.len() && path[at + 1] == b']' {
            return true;
        }
        if path[at] == b'*'
            && (at == 0 || path[at - 1] == b'.' || path[at - 1] == b'/')
            && (at + 1 == path.len() || path[at + 1] == b'.' || path[at + 1] == b'/')
        {
            return true;
        }
        at += 1;
    }
    false
}

/// A declaration as a tree of places, built once: a walk goes down it beside
/// the record.
struct Declaration {
    /// The first two are what no path declares, outside a map whose member
    /// names are data and within one; then the record itself, and every
    /// place after the one above it.
    places: Vec<Place>,
    /// The declared paths with their types, as [`HeldFields`] states them.
    stated: String,
}

/// What a declaration says of the values at one path.
#[derive(Default)]
struct Place {
    /// The path in shape form; empty outside the declared paths.
    path: String,
    rule: Option<Rule>,
    known: Option<&'static KnownKinds>,
    /// Its member names are data: they share one place.
    dynamic: bool,
    /// A value above keeps this one, or it is kept itself.
    kept: bool,
    /// The types a value may have; none where nothing is declared.
    expected: &'static [JsonType],
    keys: HashMap<String, usize>,
    element: Option<usize>,
    any_key: Option<usize>,
    /// Where a step leads that the declaration does not name: nowhere within
    /// a value taken whole, whose parser expects anything there.
    outside: Option<usize>,
}

const UNDECLARED: usize = 0;
const UNDECLARED_IN_MAP: usize = 1;
/// The place of the record.
const RECORD: usize = 2;

impl Declaration {
    fn new(fields: &Fields) -> Self {
        let places = vec![
            Place {
                outside: Some(UNDECLARED),
                ..Place::default()
            },
            Place {
                expected: JsonType::ALL,
                outside: Some(UNDECLARED_IN_MAP),
                ..Place::default()
            },
            Place::default(),
        ];
        let mut declaration = Self {
            places,
            stated: String::new(),
        };
        for (path, rule) in fields.rules {
            declaration.place(path).rule = Some(*rule);
        }
        for path in fields.dynamic_maps {
            declaration.place(path).dynamic = true;
        }
        for known in fields.known_kinds {
            declaration.place(known.path).known.get_or_insert(known);
        }
        let record = match fields.rules {
            [] => &[],
            rules if rules.iter().any(|(path, _)| path.starts_with("[]")) => {
                ExpectedType::Array.types()
            }
            _ => ExpectedType::Object.types(),
        };
        declaration.settle(RECORD, false, false, record);
        let stated: Vec<_> = declaration.places[RECORD..]
            .iter()
            .map(|place| (&place.path, place.expected))
            .collect();
        declaration.stated = serde_json::to_string(&stated).expect("paths and names serialize");
        declaration
    }

    /// The place `path` declares, made with those above it.
    fn place(&mut self, path: &str) -> &mut Place {
        let mut at = RECORD;
        for step in declared_steps(path) {
            let next = self.places.len();
            let above = &mut self.places[at];
            let below = match &step {
                Declared::Element => *above.element.get_or_insert(next),
                Declared::AnyKey => *above.any_key.get_or_insert(next),
                Declared::Key(key) => *above.keys.entry(key.clone()).or_insert(next),
            };
            if below == next {
                let path = [above.path.as_str(), "/", &step.segment()].concat();
                self.places.push(Place {
                    path,
                    ..Place::default()
                });
            }
            at = below;
        }
        &mut self.places[at]
    }

    /// Works out what follows for a place, and those below it, from the
    /// places above: whether it is in a map whose member names are data,
    /// whether a value above keeps it, and what it takes without a rule.
    fn settle(&mut self, at: usize, in_map: bool, kept: bool, expected: &'static [JsonType]) {
        let place = &mut self.places[at];
        place.kept = kept || matches!(place.rule, Some(Rule::Kept(_) | Rule::ReadWhole(_)));
        place.expected = match place.rule {
            Some(Rule::Read(expected)) => expected.types(),
            Some(_) => JsonType::ALL,
            None => expected,
        };
        let (in_map, kept) = (in_map || place.dynamic, place.kept);
        place.outside = match (kept, in_map) {
            (true, _) => None,
            (false, true) => Some(UNDECLARED_IN_MAP),
            (false, false) => Some(UNDECLARED),
        };
        let expected = if in_map || kept { JsonType::ALL } else { &[] };
        let below: Vec<usize> = place
            .keys
            .values()
            .copied()
            .chain(place.element)
            .chain(place.any_key)
            .collect();
        for below in below {
            self.settle(below, in_map, kept, expected);
        }
    }

    fn below(&self, at: usize, step: Step<'_>) -> Option<usize> {
        let place = &self.places[at];
        match step {
            Step::Element => place.element,
            Step::Key(_) if place.dynamic => place.any_key,
            Step::Key(key) => place.keys.get(key).copied(),
        }
        .or(place.outside)
    }

    /// A walked path in shape form.
    fn path(&self, path: &Path<'_>) -> String {
        let mut at = RECORD;
        let mut out = String::new();
        for step in path.steps() {
            out.push('/');
            match step {
                Step::Element => out.push_str("[]"),
                Step::Key(_) if self.places[at].dynamic => out.push('*'),
                Step::Key(key) => out.push_str(&escape(key)),
            }
            at = self.below(at, step).unwrap_or(at);
        }
        out
    }
}

/// What the records read by one declaration held.
#[derive(Default, Clone)]
pub(crate) struct Found {
    /// One bit for each declared place, from the record's: whether any value
    /// was there.
    held: Vec<u8>,
    /// The values the declaration does not expect or that nothing reads, by
    /// place and type. What no path declares is also told apart by its path.
    unexpected: BTreeMap<(usize, String, JsonType), Seen>,
}

#[derive(Default, Clone)]
struct Seen {
    count: u64,
    unused: u64,
    unknown_kinds: u64,
    unknown_table: bool,
    last_end: Option<u64>,
}

/// Where the record being walked is from.
#[derive(Clone, Copy)]
pub(crate) struct Source {
    /// Where the record ends in its input, when records are read one by one.
    pub end: Option<u64>,
    /// The record is a row of a table no parser knows.
    pub unknown_table: bool,
}

impl Found {
    /// Compares `value` with `fields`. A leaf neither read nor kept is given
    /// to `unused` by its dotted path.
    pub(crate) fn walk(
        &mut self,
        value: &Json,
        fields: &Fields,
        source: Source,
        unused: impl FnMut(&str),
    ) {
        let declaration = fields.compiled();
        self.held
            .resize((declaration.places.len() - RECORD).div_ceil(8), 0);
        let mut record = Record {
            declaration,
            found: self,
            source,
            unused,
        };
        Walk::new(&mut record, RECORD)
            .deserialize(value)
            .expect("a decoded value is JSON");
    }

    /// Adds what was found to `counts`, for records of `record_kind`.
    pub(crate) fn finish(
        self,
        fields: &Fields,
        record_kind: &str,
        table: Option<&str>,
        counts: &mut RecordCounts,
    ) {
        let Declaration { places, stated } = fields.compiled();
        counts.held_fields.push(HeldFields {
            record_kind: record_kind.to_owned(),
            table: table.map(str::to_owned),
            declaration: stated.clone(),
            held: self.held,
        });
        let unexpected = self.unexpected.into_iter();
        counts
            .unexpected_fields
            .extend(unexpected.map(|((at, path, json_type), seen)| {
                let place = &places[at];
                UnexpectedField {
                    record_kind: record_kind.to_owned(),
                    table: table.map(str::to_owned),
                    path: if at < RECORD {
                        path
                    } else {
                        place.path.clone()
                    },
                    json_type,
                    count: seen.count,
                    unused: seen.unused,
                    unknown_kinds: seen.unknown_kinds,
                    unknown_table: seen.unknown_table,
                    expected: place.expected.to_vec(),
                    dynamic_map: place.dynamic,
                    known_kinds: place.known.map_or_else(Vec::new, |known| {
                        known.values.iter().map(|kind| (*kind).to_owned()).collect()
                    }),
                    last_end: seen.last_end,
                }
            }));
    }
}

/// One record walked beside its declaration.
struct Record<'a, U> {
    declaration: &'a Declaration,
    found: &'a mut Found,
    source: Source,
    unused: U,
}

impl<U: FnMut(&str)> Shape for Record<'_, U> {
    type At = usize;

    fn below(&mut self, at: usize, step: Step<'_>) -> Option<usize> {
        self.declaration.below(at, step)
    }

    fn value(&mut self, at: usize, met: Met<'_>, path: &Path<'_>) {
        let place = &self.declaration.places[at];
        if let Some(bit) = at.checked_sub(RECORD) {
            self.found.held[bit / 8] |= 1 << (bit % 8);
        }
        let unused = met.leaf && !place.kept && !matches!(place.rule, Some(Rule::Read(_)));
        let unknown_kind = match (place.known, met.text) {
            (Some(known), Some(text)) => !known.values.contains(&text),
            _ => false,
        };
        let unknown_table = at == RECORD && self.source.unknown_table;
        // Nothing is said of a map's own type, or of a record no rule reads.
        let expected = if place.expected.is_empty() {
            place.dynamic || at == RECORD
        } else {
            place.expected.contains(&met.json_type)
        };
        if expected && !unused && !unknown_kind && !unknown_table {
            return;
        }
        let name = if at < RECORD {
            self.declaration.path(path)
        } else {
            String::new()
        };
        let seen = self
            .found
            .unexpected
            .entry((at, name, met.json_type))
            .or_default();
        seen.count += 1;
        seen.unused += u64::from(unused);
        seen.unknown_kinds += u64::from(unknown_kind);
        seen.unknown_table |= unknown_table;
        seen.last_end = seen.last_end.max(self.source.end);
        if unused {
            (self.unused)(&dotted(&path.steps()));
        }
    }
}

/// The dotted wire path of a walked value (`a.b[]`).
fn dotted(steps: &[Step<'_>]) -> String {
    let mut path = String::new();
    for step in steps {
        match step {
            Step::Key(key) => {
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(key);
            }
            Step::Element => path.push_str("[]"),
        }
    }
    path
}

/// One step of a declared path.
enum Declared {
    Key(String),
    AnyKey,
    Element,
}

impl Declared {
    fn segment(&self) -> Cow<'_, str> {
        match self {
            Self::Key(key) => escape(key),
            Self::AnyKey => Cow::Borrowed("*"),
            Self::Element => Cow::Borrowed("[]"),
        }
    }
}

/// The steps of a declared path: dotted (`a.b[].c`, `map.*.x`), or in shape
/// form when it starts with `/`.
fn declared_steps(path: &str) -> Vec<Declared> {
    if path.is_empty() {
        return Vec::new();
    }
    if let Some(path) = path.strip_prefix('/') {
        return path
            .split('/')
            .map(|segment| match segment {
                "[]" => Declared::Element,
                "*" => Declared::AnyKey,
                key => Declared::Key(unescape(key)),
            })
            .collect();
    }
    let mut steps = Vec::new();
    for part in path.split('.') {
        let key = part.split("[]").next().unwrap_or_default();
        match key {
            "" => {}
            "*" => steps.push(Declared::AnyKey),
            key => steps.push(Declared::Key(key.to_owned())),
        }
        steps.extend(part.matches("[]").map(|_| Declared::Element));
    }
    steps
}

/// A key as a shape path segment; borrowed when it holds nothing to escape.
fn escape(name: &str) -> Cow<'_, str> {
    if !name.contains(['~', '/', '*', '[']) {
        return Cow::Borrowed(name);
    }
    Cow::Owned(
        name.replace('~', "~0")
            .replace('/', "~1")
            .replace('*', "~2")
            .replace("[]", "~3"),
    )
}

/// The key [`escape`] wrote as `segment`.
fn unescape(segment: &str) -> String {
    segment
        .replace("~3", "[]")
        .replace("~2", "*")
        .replace("~1", "/")
        .replace("~0", "~")
}

/// Parent records expose their own fields; each child record is accounted by
/// its own parser table. Empty placeholders keep the container's wire type.
pub fn header(value: &Json, records: &[&str]) -> Json {
    let Some(object) = value.as_object() else {
        return value.clone();
    };
    Json::Object(
        object
            .iter()
            .map(|(key, value)| {
                let value = if records.contains(&key.as_str()) {
                    match value {
                        Json::Object(_) => Json::Object(Default::default()),
                        Json::Array(_) => Json::Array(Vec::new()),
                        other => other.clone(),
                    }
                } else {
                    value.clone()
                };
                (key.clone(), value)
            })
            .collect(),
    )
}

impl ExpectedType {
    pub const fn types(self) -> &'static [JsonType] {
        use JsonType::{Array, Boolean, Null, Number, Object, String};
        match self {
            Self::String => &[Null, String],
            Self::Number => &[Null, Number],
            Self::Boolean => &[Null, Boolean],
            Self::Object => &[Null, Object],
            Self::Array => &[Null, Array],
            Self::StringOrArray => &[Null, String, Array],
            Self::StringOrObject => &[Null, String, Object],
            Self::StringOrNumber => &[Null, String, Number],
            Self::NumberOrObject => &[Null, Number, Object],
            Self::Any => JsonType::ALL,
        }
    }
}

/// Copies only fields declared kept. Attribute names are their full wire
/// paths; a kept path names one value ([`check`]).
pub fn attributes(value: &Json, fields: &Fields) -> serde_json::Map<String, Json> {
    fields
        .rules
        .iter()
        .filter_map(|(path, rule)| {
            if !matches!(rule, Rule::Kept(_)) {
                return None;
            }
            let mut current = value;
            if path.is_empty() {
                return Some((String::new(), current.clone()));
            }
            if let Some(path) = path.strip_prefix('/') {
                for part in path.split('/') {
                    current = current.get(unescape(part))?;
                }
            } else {
                for part in path.split('.') {
                    current = current.get(part)?;
                }
            }
            Some(((*path).to_owned(), current.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests;
