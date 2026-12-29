//! Fields defined in the archive (`group/name`), as fields of the units
//! they are asked of. A query carries the definitions it names, like the
//! saved queries it names, so its columns keep their types wherever it is
//! bound (docs/studies.md, Fields in queries).
use crate::{
    ColKind,
    ast::Unit,
    fields::{Field, FieldId, Kind, has_session, lookup},
};
use polylogue_model::{
    LockExt,
    annotation::fields::{FieldType, Shape, valid_name},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Mutex,
};

/// Definitions by name.
pub type AskedFields = BTreeMap<String, Shape>;

/// What `group/name.why` answers: why a row has or lacks a settled answer.
pub const WHY: &str = ".why";
pub const STANDINGS: [&str; 5] = [
    "answered",
    "not_asked",
    "cannot_say",
    "disagree",
    "earlier_wording",
];

/// One definition as a field of one unit. Equal declarations are one
/// allocation, kept for the life of the process: there are as many as
/// wordings a query has named.
#[derive(Clone, Copy)]
pub struct Asked(&'static Field);

impl Asked {
    pub fn declaration(self) -> &'static Field {
        self.0
    }
    fn address(self) -> usize {
        std::ptr::from_ref(self.0) as usize
    }
}
impl PartialEq for Asked {
    fn eq(&self, other: &Self) -> bool {
        self.address() == other.address()
    }
}
impl Eq for Asked {}
impl PartialOrd for Asked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Asked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.address().cmp(&other.address())
    }
}
impl std::hash::Hash for Asked {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.address().hash(state);
    }
}
impl std::fmt::Debug for Asked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Asked({} {})", self.0.unit.name(), self.0.name)
    }
}

type Declared = (Unit, String, Kind, Option<ColKind>, Vec<String>, String);

fn declared(unit: Unit, name: &str, definition: &Shape) -> Asked {
    static KEPT: Mutex<Vec<(Declared, Asked)>> = Mutex::new(Vec::new());
    let (kind, value_kind, values, help) = if name.ends_with(WHY) {
        let standings = STANDINGS.map(str::to_owned).to_vec();
        let help = format!("why {} has or lacks an answer", name.trim_end_matches(WHY));
        (Kind::Match, None, standings, help)
    } else {
        let (kind, value_kind) = match definition.value_type {
            FieldType::Bool => (Kind::Bool, None),
            FieldType::Integer | FieldType::Number => (Kind::Number, None),
            FieldType::Money => (Kind::Money, None),
            FieldType::Time => (Kind::Time, None),
            FieldType::Enum | FieldType::Ref => (Kind::Match, None),
            FieldType::Text => (Kind::Substring, None),
            FieldType::Set => (Kind::Special, Some(ColKind::Json)),
        };
        let values = definition.values.clone().unwrap_or_default();
        (kind, value_kind, values, format!("an answer to {name}"))
    };
    let key = (unit, name.to_owned(), kind, value_kind, values, help);
    let mut kept = KEPT.locked();
    if let Some((_, asked)) = kept.iter().find(|(other, _)| *other == key) {
        return *asked;
    }
    let (_, _, _, _, values, help) = key.clone();
    let words: Vec<&'static str> = values
        .into_iter()
        .map(|value| &*Box::leak(value.into_boxed_str()))
        .collect();
    let asked = Asked(Box::leak(Box::new(Field {
        unit,
        name: Box::leak(name.to_owned().into_boxed_str()),
        kind,
        scalar: kind != Kind::Special,
        values: (!words.is_empty()).then(|| &*Box::leak(words.into_boxed_slice())),
        origin_values: false,
        stored_unknown: None,
        help: Box::leak(help.into_boxed_str()),
        value_kind,
        reference_target: None,
        reference_argument: false,
    })));
    kept.push((key, asked));
    asked
}

/// The field `unit` has under `name`: a built-in one, else a defined one.
pub fn field(asked: &AskedFields, unit: Unit, name: &str) -> Option<FieldId> {
    lookup(unit, name).or_else(|| {
        let base = name.strip_suffix(WHY).unwrap_or(name);
        let definition = asked.get(base)?;
        let on = definition.on.iter().any(|on| on == unit.name());
        on.then(|| FieldId::Asked(declared(unit, name, definition)))
    })
}

/// [`field`], else the same field of the row's session.
pub fn field_with_session(asked: &AskedFields, unit: Unit, name: &str) -> Option<FieldId> {
    field(asked, unit, name).or_else(|| {
        has_session(unit)
            .then(|| field(asked, Unit::Sessions, name))
            .flatten()
    })
}

/// The defined fields of `unit`, as the language catalog declares them.
pub(crate) fn of_unit(asked: &AskedFields, unit: Unit) -> impl Iterator<Item = &'static Field> {
    asked.keys().flat_map(move |name| {
        [name.clone(), format!("{name}{WHY}")]
            .into_iter()
            .filter_map(move |name| match field(asked, unit, &name) {
                Some(FieldId::Asked(asked)) => Some(asked.declaration()),
                _ => None,
            })
    })
}

/// Every word of `text` shaped like a field name. A path or a page name can
/// be shaped like one too; it then names no definition.
pub fn names_in(text: &str) -> BTreeSet<&str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/')))
        .filter(|word| valid_name(word))
        .collect()
}

/// The shapes a query's normal form names, as the declarations that are
/// part of its identity: the same text over a field of another type is
/// another query.
pub(crate) fn parameters(
    form: &serde_json::Value,
    asked: &AskedFields,
) -> Result<BTreeMap<String, String>, crate::QueryError> {
    if asked.is_empty() {
        return Ok(BTreeMap::new());
    }
    let written = |error: serde_json::Error| crate::QueryError::invalid(error.to_string());
    let text = serde_json::to_string(&query_language::depth::json::Deep(form)).map_err(written)?;
    names_in(&text)
        .into_iter()
        .filter_map(|name| asked.get(name).map(|shape| (name, shape)))
        .map(|(name, shape)| {
            Ok((
                name.to_owned(),
                serde_json::to_string(shape).map_err(written)?,
            ))
        })
        .collect()
}

/// The shapes stored `parameters` declare.
pub fn declared_in(
    parameters: &BTreeMap<String, String>,
) -> Result<AskedFields, crate::QueryError> {
    parameters
        .iter()
        .map(|(name, shape)| {
            serde_json::from_str(shape)
                .map(|shape| (name.clone(), shape))
                .map_err(|error| {
                    crate::QueryError::invalid(format!(
                        "stored query declares no valid field: {error}"
                    ))
                })
        })
        .collect()
}

/// Add `more` to `asked`. A query stored while a field had another type or
/// other units asked something else, so it is refused by name.
pub fn merge(asked: &mut AskedFields, more: AskedFields) -> Result<(), crate::QueryError> {
    for (name, shape) in more {
        match asked.get(&name) {
            Some(current) if *current != shape => {
                return Err(crate::QueryError::Unavailable {
                    reason: format!(
                        "a saved query here was written when {name} was a {} field on {}; it is now a {} field on {}: save the query again",
                        shape.value_type.as_str(),
                        shape.on.join(", "),
                        current.value_type.as_str(),
                        current.on.join(", "),
                    ),
                });
            }
            Some(_) => {}
            None => {
                asked.insert(name, shape);
            }
        }
    }
    Ok(())
}
