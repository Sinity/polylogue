//! Fields and their values: a question asked of rows, and one author's answer
//! for one row (docs/studies.md, Fields and values). A field is a record of
//! its own, so rewording one leaves the answers to every other as they are.
use super::values::{canonical, equal, number};
use crate::Json;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

crate::stored_names! {
    /// What an answer is. `set` holds several of the field's `values`, `ref`
    /// names another row, `money` is in dollars.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FieldType {
        Bool => "bool",
        Integer => "integer",
        Number => "number",
        Enum => "enum",
        Set => "set",
        Text => "text",
        Time => "time",
        Money => "money",
        Ref => "ref",
    }
}
crate::stored_names! {
    /// Whether a new wording still asks the same thing. After a `changed`
    /// one, earlier answers stay readable and no longer count.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Meaning {
        Same => "same",
        Changed => "changed",
    }
}

/// The units whose rows keep one reference, so that an answer finds its row
/// again.
pub const UNITS: [&str; 8] = [
    "sessions",
    "messages",
    "orders",
    "blocks",
    "tool_calls",
    "documents",
    "deliveries",
    "annotations",
];

/// The definition a `field` annotation holds; its key is the field's name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Field {
    #[serde(rename = "type")]
    pub value_type: FieldType,
    /// The answers an `enum` or a `set` chooses from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<serde_json::Number>,
    /// The units whose rows it is asked of.
    pub on: Vec<String>,
    /// What the person or agent answering is told.
    pub instruction: String,
    /// An answer has to link what it rests on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub evidence: bool,
    /// On a revision: whether the earlier answers still count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meaning: Option<Meaning>,
}

/// What a query has to know of a field it names. Two are the same field to
/// a query when type and units agree: more values to choose from change no
/// query already written.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Shape {
    #[serde(rename = "type")]
    pub value_type: FieldType,
    pub on: Vec<String>,
    #[serde(skip)]
    pub values: Option<Vec<String>>,
}
impl PartialEq for Shape {
    fn eq(&self, other: &Self) -> bool {
        self.value_type == other.value_type && self.on == other.on
    }
}
impl From<&Field> for Shape {
    fn from(field: &Field) -> Self {
        let mut on = field.on.clone();
        on.sort();
        on.dedup();
        Shape {
            value_type: field.value_type,
            on,
            values: field.values.clone(),
        }
    }
}

/// What a `value` annotation holds: an answer, or why there is none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum FieldValue {
    Answer {
        value: Json,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rationale: Option<String>,
    },
    Abstained {
        abstain: String,
    },
}

/// `group/name`, both in lowercase words joined by `-` or `_`. The slash
/// keeps a field apart from every built-in one and from `relation.field`.
pub fn valid_name(name: &str) -> bool {
    let part = |part: &str| {
        part.starts_with(|c: char| c.is_ascii_lowercase())
            && part.split(['-', '_']).all(|word| {
                !word.is_empty()
                    && word
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            })
    };
    name.split_once('/')
        .is_some_and(|(group, name)| part(group) && part(name))
}

impl Field {
    pub fn validate(&self) -> Result<(), String> {
        if self.instruction.trim().is_empty() {
            return Err("a field needs the instruction its answers follow".into());
        }
        if self.on.is_empty() {
            return Err("a field names the units it is asked of, as in on: [\"sessions\"]".into());
        }
        if let Some(unit) = self.on.iter().find(|unit| !UNITS.contains(&unit.as_str())) {
            return Err(format!(
                "no field is asked of {unit}; units: {}",
                UNITS.join(", ")
            ));
        }
        let ranged = matches!(
            self.value_type,
            FieldType::Integer | FieldType::Number | FieldType::Money
        );
        if !ranged && (self.minimum.is_some() || self.maximum.is_some()) {
            return Err(format!("a {} field has no range", self.value_type.as_str()));
        }
        if let (Some(minimum), Some(maximum)) = (&self.minimum, &self.maximum)
            && number::compare(minimum, maximum).is_gt()
        {
            return Err("a field's minimum is above its maximum".into());
        }
        let chosen = matches!(self.value_type, FieldType::Enum | FieldType::Set);
        match &self.values {
            Some(values) if chosen && !values.is_empty() => {
                for (index, value) in values.iter().enumerate() {
                    if value.is_empty() || values[..index].contains(value) {
                        return Err("a field's values are distinct and not empty".into());
                    }
                }
                Ok(())
            }
            None if !chosen => Ok(()),
            _ if chosen => Err(format!(
                "a {} field lists the values it chooses from",
                self.value_type.as_str()
            )),
            _ => Err(format!(
                "a {} field has no list of values",
                self.value_type.as_str()
            )),
        }
    }

    /// Whether `value` answers this field, and otherwise what it takes.
    pub fn accepts(&self, value: &Json) -> Result<(), String> {
        let listed = |value: &Json| {
            value.as_str().is_some_and(|value| {
                self.values
                    .as_ref()
                    .is_some_and(|values| values.iter().any(|allowed| allowed == value))
            })
        };
        let fits = match self.value_type {
            FieldType::Bool => value.is_boolean(),
            FieldType::Integer => value.as_number().is_some_and(number::integer),
            FieldType::Number | FieldType::Money => value.is_number(),
            FieldType::Text => value.as_str().is_some_and(|text| !text.is_empty()),
            FieldType::Enum => listed(value),
            FieldType::Set => value.as_array().is_some_and(|items| {
                items.iter().enumerate().all(|(index, item)| {
                    listed(item) && !items[..index].iter().any(|prior| equal(item, prior))
                })
            }),
            FieldType::Time => value
                .as_str()
                .is_some_and(|text| text.parse::<jiff::Timestamp>().is_ok()),
            FieldType::Ref => value
                .as_str()
                .is_some_and(|text| crate::Reference::parse(text).is_ok()),
        };
        let within = value.as_number().is_none_or(|value| {
            self.minimum
                .as_ref()
                .is_none_or(|minimum| !number::compare(value, minimum).is_lt())
                && self
                    .maximum
                    .as_ref()
                    .is_none_or(|maximum| !number::compare(value, maximum).is_gt())
        });
        if fits && within {
            Ok(())
        } else {
            Err(format!(
                "{} does not fit: {}",
                canonical(value),
                self.takes()
            ))
        }
    }

    /// `value` as this field stores it, so that two equal answers are equal
    /// JSON. A text is read as the field's type: that is how a command, a
    /// marker and a table's cell give one.
    pub fn read(&self, value: &Json) -> Result<Json, String> {
        let misfit = || format!("{} does not fit: {}", canonical(value), self.takes());
        let text = value.as_str().map(str::trim);
        let read = match (self.value_type, text) {
            (FieldType::Bool, Some(text)) => match text {
                "true" | "yes" => Json::Bool(true),
                "false" | "no" => Json::Bool(false),
                _ => return Err(misfit()),
            },
            (FieldType::Integer | FieldType::Number | FieldType::Money, Some(text)) => {
                let text = match self.value_type {
                    FieldType::Money => text.strip_prefix('$').unwrap_or(text),
                    _ => text,
                };
                Json::Number(serde_json::from_str(text).ok().ok_or_else(misfit)?)
            }
            (FieldType::Time, Some(text)) => {
                let time: jiff::Timestamp = text.parse().ok().ok_or_else(misfit)?;
                Json::String(time.to_string())
            }
            (FieldType::Ref, Some(text)) => Json::String(
                crate::Reference::parse(text)
                    .ok()
                    .ok_or_else(misfit)?
                    .to_string(),
            ),
            (FieldType::Set, _) => {
                let chosen: Vec<Json> = match (value, text) {
                    (Json::Array(items), _) => items.clone(),
                    (_, Some(text)) => text
                        .split(',')
                        .map(str::trim)
                        .filter(|item| !item.is_empty())
                        .map(Json::from)
                        .collect(),
                    _ => return Err(misfit()),
                };
                self.accepts(&Json::Array(chosen.clone()))?;
                // In the order the field lists them.
                Json::Array(
                    self.values
                        .iter()
                        .flatten()
                        .map(|value| Json::from(value.as_str()))
                        .filter(|value| chosen.contains(value))
                        .collect(),
                )
            }
            _ => value.clone(),
        };
        self.accepts(&read)?;
        Ok(read)
    }

    /// Whether an answer to `earlier` could be read under this wording at
    /// all: the same type, and no answer it chose from is gone.
    pub fn reads_answers_of(&self, earlier: &Self) -> bool {
        self.value_type == earlier.value_type
            && earlier.values.iter().flatten().all(|value| {
                self.values
                    .as_ref()
                    .is_some_and(|values| values.contains(value))
            })
    }

    /// What an answer looks like, for a sheet's heading and a refusal.
    pub fn takes(&self) -> String {
        let range = match (&self.minimum, &self.maximum) {
            (Some(low), Some(high)) => format!(" from {low} to {high}"),
            (Some(low), None) => format!(" of at least {low}"),
            (None, Some(high)) => format!(" of at most {high}"),
            (None, None) => String::new(),
        };
        let values = self.values.as_deref().unwrap_or_default().join(", ");
        match self.value_type {
            FieldType::Bool => "true or false".into(),
            FieldType::Integer => format!("a whole number{range}"),
            FieldType::Number => format!("a number{range}"),
            FieldType::Money => format!("an amount in dollars{range}"),
            FieldType::Enum => format!("one of {values}"),
            FieldType::Set => format!("a list of any of {values}"),
            FieldType::Text => "a text".into(),
            FieldType::Time => "a time such as 2026-10-29T12:00:00Z".into(),
            FieldType::Ref => "a reference such as message:ORIGIN:ID".into(),
        }
    }
}

/// The fields that come with the program, by name. Naming one in a write
/// records it in the archive first, so an answer always links the exact
/// wording it was made under.
pub fn shipped() -> &'static BTreeMap<String, Field> {
    static FIELDS: LazyLock<BTreeMap<String, Field>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("fields.json")).expect("shipped field definitions")
    });
    &FIELDS
}

#[cfg(test)]
mod tests;
