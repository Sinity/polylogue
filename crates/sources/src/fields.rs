//! Each leaf is read at its path, kept in row attributes, or reported unused.
//!
//! Its output is versioned by [`crate::parse::PART`].

use polylogue_model::Json;
use std::borrow::Cow;
use std::collections::HashMap;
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
/// occurrence separately. A kept value is still walked down to its leaves.
pub struct Fields {
    rules: &'static [(&'static str, Rule)],
    pub dynamic_maps: &'static [&'static str],
    pub known_kinds: &'static [KnownKinds],
    /// The wire-shape kind of the records this declaration reads.
    record_kind: &'static str,
    compiled: OnceLock<CompiledDeclaration>,
}

/// A declaration's paths in shape form, built once: the rules, the dynamic
/// maps and the known kinds, so a walk compares strings it already holds.
struct CompiledDeclaration {
    rules: HashMap<String, Rule>,
    dynamic_maps: Vec<String>,
    known_kinds: Vec<(String, &'static KnownKinds)>,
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
    /// Public shape kinds come from declarations, never arbitrary wire scalars.
    /// A field shapes is keyed by its kind and path, and a parse version
    /// declares one shape per key, so a kind names one declaration: the
    /// declaration's own kind, or a `type` it lists as known.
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
    fn compiled(&self) -> &CompiledDeclaration {
        self.compiled.get_or_init(|| CompiledDeclaration {
            rules: self
                .rules
                .iter()
                .map(|(path, rule)| (declared_path(path), *rule))
                .collect(),
            dynamic_maps: self
                .dynamic_maps
                .iter()
                .map(|map| declared_path(map))
                .collect(),
            known_kinds: self
                .known_kinds
                .iter()
                .map(|known| (declared_path(known.path), known))
                .collect(),
        })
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

/// What a declaration says of one path, and what the records walked so far
/// held there. Everything but the counts depends on the path alone, so it is
/// worked out once, when the path is first met.
#[derive(Clone)]
struct Place {
    /// The record that first held the path, by the caller's count.
    met: u64,
    /// The path in shape form.
    path: String,
    /// Read, or kept with a value above it: its leaves are not unused.
    accounted: bool,
    /// A value above keeps this one, or it is kept itself.
    kept: bool,
    dynamic: bool,
    /// Within a map whose member names are data.
    open: bool,
    expected: &'static [&'static str],
    known: Option<&'static KnownKinds>,
    keys: HashMap<Box<str>, usize>,
    element: Option<usize>,
    any_key: Option<usize>,
    /// Values by wire type, in the order of [`TYPES`].
    types: [u64; TYPES.len()],
    unknown_kinds: u64,
    unused: u64,
}

const TYPES: [&str; 6] = ["null", "boolean", "number", "string", "array", "object"];

fn wire_type(value: &Json) -> usize {
    match value {
        Json::Null => 0,
        Json::Bool(_) => 1,
        Json::Number(_) => 2,
        Json::String(_) => 3,
        Json::Array(_) => 4,
        Json::Object(_) => 5,
    }
}

impl Place {
    fn new(path: String, met: u64, above: Option<&Place>, fields: &Fields) -> Self {
        let compiled = fields.compiled();
        let rule = compiled.rules.get(&path);
        let open = above.is_some_and(|above| above.open || above.dynamic);
        let expected = match rule {
            Some(Rule::Read(expected)) => expected.types(),
            Some(_) => ExpectedType::Any.types(),
            None if open => ExpectedType::Any.types(),
            None if path.is_empty() && !fields.rules.is_empty() => {
                if fields.rules.iter().any(|(path, _)| path.starts_with("[]")) {
                    ExpectedType::Array.types()
                } else {
                    ExpectedType::Object.types()
                }
            }
            None => &[],
        };
        let kept = above.is_some_and(|above| above.kept)
            || matches!(rule, Some(Rule::Kept(_) | Rule::ReadWhole(_)));
        Self {
            met,
            accounted: kept || matches!(rule, Some(Rule::Read(_))),
            kept,
            dynamic: compiled.dynamic_maps.contains(&path),
            open,
            expected,
            known: compiled
                .known_kinds
                .iter()
                .find(|(known, _)| *known == path)
                .map(|(_, known)| *known),
            path,
            keys: HashMap::new(),
            element: None,
            any_key: None,
            types: [0; TYPES.len()],
            unknown_kinds: 0,
            unused: 0,
        }
    }
}

/// The paths one declaration's records have held, with their counts. The
/// first place is the record itself.
#[derive(Default, Clone)]
pub(crate) struct Places(Vec<Place>);

impl Places {
    /// The place of the values at `step` below `at`.
    fn below(&mut self, at: usize, step: PathStep<'_>, met: u64, fields: &Fields) -> usize {
        let place = &self.0[at];
        let known = match step {
            PathStep::Element => place.element,
            PathStep::Key(_) if place.dynamic => place.any_key,
            PathStep::Key(key) => place.keys.get(key).copied(),
        };
        if let Some(known) = known {
            return known;
        }
        let segment = match step {
            PathStep::Element => Cow::Borrowed("[]"),
            PathStep::Key(_) if place.dynamic => Cow::Borrowed("*"),
            PathStep::Key(key) => escape(key),
        };
        let path = [place.path.as_str(), "/", &segment].concat();
        let new = Place::new(path, met, Some(place), fields);
        let index = self.0.len();
        let place = &mut self.0[at];
        match step {
            PathStep::Element => place.element = Some(index),
            PathStep::Key(_) if place.dynamic => place.any_key = Some(index),
            PathStep::Key(key) => {
                place.keys.insert(key.into(), index);
            }
        }
        self.0.push(new);
        index
    }

    /// One walk accounts for leaves and observes shape without keeping
    /// scalar bodies. A leaf neither read nor kept is given to `unused` by
    /// its dotted path, which is written out only then. `met` counts the
    /// records before this one, whichever declaration reads them.
    pub(crate) fn walk(
        &mut self,
        value: &Json,
        fields: &Fields,
        met: u64,
        mut unused: impl FnMut(&str),
    ) {
        if self.0.is_empty() {
            self.0.push(Place::new(String::new(), met, None, fields));
        }
        // Each node's parent and step from it; node 0 is the root.
        let mut nodes: Vec<(usize, PathStep<'_>)> = vec![(0, PathStep::Element)];
        let mut pending = vec![(value, 0usize, 0usize)];
        while let Some((value, node, at)) = pending.pop() {
            let place = &mut self.0[at];
            place.types[wire_type(value)] += 1;
            if let Some(known) = place.known
                && value
                    .as_str()
                    .is_some_and(|value| !known.values.contains(&value))
            {
                place.unknown_kinds += 1;
            }
            match value {
                Json::Object(map) if !map.is_empty() => {
                    for (key, child) in map.iter().rev() {
                        let step = PathStep::Key(key);
                        nodes.push((node, step));
                        pending.push((child, nodes.len() - 1, self.below(at, step, met, fields)));
                    }
                }
                Json::Array(items) if !items.is_empty() => {
                    nodes.push((node, PathStep::Element));
                    let element = nodes.len() - 1;
                    let below = self.below(at, PathStep::Element, met, fields);
                    pending.extend(items.iter().rev().map(|child| (child, element, below)));
                }
                _ if !place.accounted => {
                    place.unused += 1;
                    unused(&dotted(&nodes, node));
                }
                _ => {}
            }
        }
    }

    /// The shape at each path, with the record that first held it.
    pub(crate) fn shapes(&self) -> impl Iterator<Item = (u64, polylogue_model::WireShape)> {
        let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        self.0.iter().map(move |place| {
            (
                place.met,
                polylogue_model::WireShape {
                    path: place.path.clone(),
                    types: TYPES
                        .iter()
                        .zip(place.types)
                        .filter(|(_, count)| *count > 0)
                        .map(|(name, count)| ((*name).to_owned(), count))
                        .collect(),
                    expected: names(place.expected),
                    dynamic_map: place.dynamic,
                    known_kinds: place
                        .known
                        .map_or_else(Vec::new, |known| names(known.values)),
                    unknown_kind_count: place.unknown_kinds,
                    unused_count: place.unused,
                    ..Default::default()
                },
            )
        })
    }
}

/// One step of a dotted wire path: an object key or an array element.
#[derive(Clone, Copy)]
enum PathStep<'a> {
    Key(&'a str),
    Element,
}

/// The dotted wire path of node `at` (`a.b[]`), rendered from its parent
/// chain only when the node is reported unused.
fn dotted(nodes: &[(usize, PathStep<'_>)], mut at: usize) -> String {
    let mut steps = Vec::new();
    while at != 0 {
        let (parent, step) = nodes[at];
        steps.push(step);
        at = parent;
    }
    let mut path = String::new();
    for step in steps.into_iter().rev() {
        match step {
            PathStep::Key(key) => {
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(key);
            }
            PathStep::Element => path.push_str("[]"),
        }
    }
    path
}

fn declared_path(path: &str) -> String {
    if path.is_empty() {
        return String::new();
    }
    if path.starts_with('/') {
        return path.to_owned();
    }
    let mut out = String::new();
    for part in path.split('.') {
        let mut rest = part;
        loop {
            if let Some(at) = rest.find("[]") {
                if at > 0 {
                    out.push('/');
                    out.push_str(&if &rest[..at] == "*" {
                        Cow::Borrowed("*")
                    } else {
                        escape(&rest[..at])
                    });
                }
                out.push_str("/[]");
                rest = &rest[at + 2..];
                if rest.is_empty() {
                    break;
                }
            } else {
                out.push('/');
                out.push_str(&if rest == "*" {
                    Cow::Borrowed("*")
                } else {
                    escape(rest)
                });
                break;
            }
        }
    }
    out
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
    pub const fn types(self) -> &'static [&'static str] {
        match self {
            Self::String => &["null", "string"],
            Self::Number => &["null", "number"],
            Self::Boolean => &["null", "boolean"],
            Self::Object => &["null", "object"],
            Self::Array => &["null", "array"],
            Self::StringOrArray => &["null", "string", "array"],
            Self::StringOrObject => &["null", "string", "object"],
            Self::StringOrNumber => &["null", "string", "number"],
            Self::NumberOrObject => &["null", "number", "object"],
            Self::Any => &["null", "boolean", "number", "string", "array", "object"],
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
                    let key = part
                        .replace("~3", "[]")
                        .replace("~2", "*")
                        .replace("~1", "/")
                        .replace("~0", "~");
                    current = current.get(&key)?;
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
