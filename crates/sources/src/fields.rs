//! Each leaf is read at its path, kept in row attributes, or reported unused.
//!
//! Its output is versioned by [`crate::parse::PART`].

use polylogue_model::Json;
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

#[derive(Default, Clone)]
pub struct Accounting {
    pub unused: Vec<String>,
    pub shapes: BTreeMap<String, polylogue_model::WireShape>,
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

/// As in `WireShape::merge`, keep the first nonempty declaration for a path.
fn declare(target: &mut Vec<String>, types: &[&str]) {
    if target.is_empty() {
        *target = types.iter().map(|kind| (*kind).to_owned()).collect();
    }
}

/// One walk accounts for leaves and observes shape without keeping scalar bodies.
/// A leaf's dotted path is rendered only when it is reported unused.
pub fn inspect(value: &Json, fields: &Fields) -> Accounting {
    let mut accounting = Accounting::default();
    inspect_into(value, fields, &mut accounting);
    accounting.unused.sort();
    accounting
}

/// Apply this occurrence's declaration, even when another declaration
/// contributes to the same public kind. Only the observed shape is shared.
/// The caller drains unused paths under the individual record's kind.
pub(crate) fn inspect_into(value: &Json, fields: &Fields, accounting: &mut Accounting) {
    let compiled = fields.compiled();
    let Accounting { unused, shapes } = accounting;
    // Each node's parent and step from it; node 0 is the root.
    let mut nodes: Vec<(usize, PathStep<'_>)> = vec![(0, PathStep::Element)];
    let mut pending = vec![(value, 0usize, String::new(), false, false)];
    while let Some((value, node, shape_path, inherited, open_map)) = pending.pop() {
        let rule = compiled.rules.get(&shape_path);
        let kept = inherited || matches!(rule, Some(Rule::Kept(_) | Rule::ReadWhole(_)));
        let dynamic = compiled.dynamic_maps.contains(&shape_path);
        let known = compiled
            .known_kinds
            .iter()
            .find(|(path, _)| *path == shape_path)
            .map(|(_, known)| *known);
        let shape = match shapes.get_mut(&shape_path) {
            Some(shape) => shape,
            None => {
                shapes
                    .entry(shape_path.clone())
                    .or_insert_with(|| polylogue_model::WireShape {
                        path: shape_path.clone(),
                        ..Default::default()
                    })
            }
        };
        let kind = type_name(value);
        if let Some(count) = shape.types.get_mut(kind) {
            *count += 1;
        } else {
            shape.types.insert(kind.into(), 1);
        }
        if let Some(Rule::Read(expected)) = rule {
            declare(&mut shape.expected, expected.types());
        } else if rule.is_some() || open_map {
            declare(&mut shape.expected, ExpectedType::Any.types());
        } else if shape_path.is_empty() && !fields.rules.is_empty() {
            let root = if fields.rules.iter().any(|(path, _)| path.starts_with("[]")) {
                ExpectedType::Array
            } else {
                ExpectedType::Object
            };
            declare(&mut shape.expected, root.types());
        }
        shape.dynamic_map |= dynamic;
        if let Some(known) = known {
            declare(&mut shape.known_kinds, known.values);
            if value
                .as_str()
                .is_some_and(|value| !known.values.contains(&value))
            {
                shape.unknown_kind_count += 1;
            }
        }
        let child_path = |segment: &str| [shape_path.as_str(), "/", segment].concat();
        match value {
            Json::Object(map) if !map.is_empty() => {
                for (key, child) in map.iter().rev() {
                    nodes.push((node, PathStep::Key(key)));
                    let name = if dynamic {
                        Cow::Borrowed("*")
                    } else {
                        escape(key)
                    };
                    pending.push((
                        child,
                        nodes.len() - 1,
                        child_path(&name),
                        kept,
                        open_map || dynamic,
                    ));
                }
            }
            Json::Array(items) if !items.is_empty() => {
                nodes.push((node, PathStep::Element));
                let element = nodes.len() - 1;
                for child in items.iter().rev() {
                    pending.push((child, element, child_path("[]"), kept, open_map || dynamic));
                }
            }
            _ if !kept && !matches!(rule, Some(Rule::Read(_))) => {
                unused.push(dotted(&nodes, node));
                shape.unused_count += 1;
            }
            _ => {}
        }
    }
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

fn type_name(value: &Json) -> &'static str {
    match value {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Number(_) => "number",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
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
