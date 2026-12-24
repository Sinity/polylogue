//! Closed value shapes. Dynamic annotation and setting values still require
//! their resolved rubric or catalog at the accepting snapshot.
use crate::JsonExt;
use crate::{BlobHash, Json, Origin, Reference, Timestamp};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
mod number;
pub(super) mod schema;

macro_rules! record {
    ($name:ident {$($field:ident : $ty:ty),* $(,)?}) => {
        #[derive(Debug,Clone,PartialEq,Serialize,Deserialize,schemars::JsonSchema)]
        #[serde(deny_unknown_fields)]
        pub struct $name {$(pub $field: $ty),*}
    };
}
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ClaimValue {
    Text(String),
    Detail(Claim),
}
impl ClaimValue {
    fn content(&self) -> (&str, Option<&Check>, &[CheckOutcome]) {
        match self {
            Self::Text(text) => (text, None, &[]),
            Self::Detail(value) => (
                &value.text,
                value.check.as_ref(),
                value.outcomes.as_deref().unwrap_or(&[]),
            ),
        }
    }
}
impl PartialEq for ClaimValue {
    fn eq(&self, other: &Self) -> bool {
        self.content() == other.content()
    }
}

record!(Setting {machine:Option<String>,value:crate::settings::Value});
pub fn text(value: &Json) -> Option<&str> {
    value.as_str().or_else(|| value.str("text"))
}
record!(RubricValue {value:Json,confidence:Option<Probability>,rationale:Option<String>});
record!(Member {});
record!(Seen {
    position: SeenPosition
});
record!(SeenPosition {item:Option<String>,at:String});

record!(Tag {value:Option<Json>,confidence:Option<Probability>});
record!(Check {
    query: String,
    expect: String
});
record!(CheckOutcome {
    observation: String,
    implies: String
});
// The question an analysis answers and what would count as an answer.
record!(Study {question:String,answer_shape:Option<String>});
record!(Claim {text:String,check:Option<Check>,outcomes:Option<Vec<CheckOutcome>>});
record!(Decision {text:String,alternatives:Option<Vec<String>>,constraints:Option<Vec<String>>,reverse_if:Option<String>});
record!(ForecastCheck { query: Reference });
record!(Forecast {
    probability: Probability,
    horizon: Timestamp,
    resolves_by: String,
    check: Option<ForecastCheck>
});
record!(Judgment {reason:Option<String>});
record!(BlindComparison {result:Reference,seed:u64,labels:BTreeMap<String,Reference>,hidden:Vec<String>});
record!(Comparison {verdict:Verdict,rubric:Option<Reference>,blind:Option<BlindComparison>,reason:Option<String>});
record!(Rubric {instructions:String,unit_query:String,fields:Vec<Field>,abstain:bool,confidence:bool,rationale:Option<bool>});
record!(Field {name:String,value_type:FieldType,enum_values:Option<Vec<Json>>,minimum:Option<serde_json::Number>,maximum:Option<serde_json::Number>,required:Option<bool>,description:Option<String>});
record!(RubricRun {rubric:Option<Reference>,population:Option<Reference>,counts:BTreeMap<String,u64>});
record!(Condition {
    name: String,
    check: Check
});
record!(Method {inputs:Vec<String>,conditions:Vec<Condition>,steps:Vec<String>,expected:String,stop:Vec<String>});
record!(SavedQuery {text:String,hash:BlobHash,denominator:Option<String>});
record!(Page {title:String,layout:Layout,template:Option<String>,params:Option<BTreeMap<String,String>>,brief:Brief});
record!(Heading {
    text: String,
    level: u8
});
/// One placed item of a page. `parent` names the heading slot it sits under
/// (`annotation:<root>`); `position` orders it among that heading's slots.
/// What it holds is its `about` link, its `heading` or its `query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Slot {
    pub parent: Option<Reference>,
    #[schemars(with = "String")]
    pub position: authored::OrderKey,
    pub mode: SlotMode,
    pub form: Option<SlotForm>,
    pub heading: Option<Heading>,
    pub query: Option<String>,
    pub caption: Option<String>,
    pub x: Option<serde_json::Number>,
    pub y: Option<serde_json::Number>,
    pub w: Option<serde_json::Number>,
    pub h: Option<serde_json::Number>,
}
record!(Role {
    instructions: String,
    harness: Origin
});
record!(ReplyTo {
    page: Reference,
    section: String
});
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SentMessage {
    pub text: String,
    pub subject: Option<Reference>,
    pub reply_to: Option<ReplyTo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosted_before: Option<Timestamp>,
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FieldType {
        String => "string",
        Integer => "integer",
        Number => "number",
        Boolean => "boolean",
        Enum => "enum",
    }
}
crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Layout {
        Linear => "linear",
        Board => "board",
        Table => "table",
    }
}
crate::stored_names! {
    /// How a page enters the briefs of its scope.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Brief {
        Off => "off",
        Contents => "contents",
        Full => "full",
    }
}
crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SlotMode {
        /// The current revision of what the slot holds.
        Current => "current",
        /// Exactly the revision the slot names.
        Fixed => "fixed",
    }
}
crate::stored_names! {
    /// How a slot shows what it holds (docs/pages.md, Forms).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SlotForm {
        Text => "text",
        Excerpt => "excerpt",
        Card => "card",
        Full => "full",
        Table => "table",
        List => "list",
        Count => "count",
        Value => "value",
        Chart => "chart",
        Compare => "compare",
    }
}
impl SlotForm {
    /// The default form of a slot that shows `target`, then the other forms
    /// that kind of target takes.
    pub fn of(target: &Reference) -> (Self, &'static [Self]) {
        match target {
            Reference::Annotation(_) => (Self::Text, &[Self::Card]),
            Reference::Span { .. } | Reference::Block { .. } => (Self::Excerpt, &[Self::Card]),
            Reference::Message(_) => (Self::Excerpt, &[Self::Card, Self::Full]),
            Reference::MessageRange { .. } => (Self::Full, &[Self::Card]),
            Reference::Session(_) => (Self::Card, &[Self::Full, Self::Excerpt]),
            Reference::ToolCall(..) => (Self::Card, &[Self::Full]),
            Reference::Attachment { .. } => (Self::Full, &[Self::Card]),
            Reference::Result { .. } => (
                Self::Table,
                &[
                    Self::List,
                    Self::Count,
                    Self::Chart,
                    Self::Compare,
                    Self::Value,
                ],
            ),
            Reference::Query { .. } => (
                Self::Table,
                &[Self::List, Self::Count, Self::Value, Self::Chart],
            ),
            Reference::Page(_) => (Self::Card, &[Self::Text]),
            Reference::File { .. } => (Self::Excerpt, &[Self::Card]),
            Reference::Sinex(_) => (Self::Card, &[Self::Excerpt]),
            _ => (Self::Card, &[]),
        }
    }
}

/// A page name: lowercase words of letters and digits joined by `-`, grouped
/// by `/` (`morrow/architecture`).
pub fn valid_page_name(name: &str) -> bool {
    !name.is_empty()
        && name.split('/').all(|group| {
            !group.is_empty()
                && group.split('-').all(|word| {
                    !word.is_empty()
                        && word
                            .chars()
                            .all(|c| c.is_alphanumeric() && !c.is_uppercase())
                })
        })
}
crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Outcome {
        Solved => "solved",
        Partial => "partial",
        Abandoned => "abandoned",
    }
}

/// A probability preserves its original JSON number rather than rounding at
/// the zero/one boundary. Huge exponents are compared without allocating their
/// expanded decimal representation.
#[derive(Debug, Clone, Serialize)]
pub struct Probability(serde_json::Number);
impl PartialEq for Probability {
    fn eq(&self, other: &Self) -> bool {
        number::compare(&self.0, &other.0).is_eq()
    }
}
impl Eq for Probability {}

impl Probability {
    pub fn number(&self) -> &serde_json::Number {
        &self.0
    }
}
impl<'de> Deserialize<'de> for Probability {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let number = serde_json::Number::deserialize(deserializer)?;
        if number::compare(&number, &0.into()).is_lt()
            || number::compare(&number, &1.into()).is_gt()
        {
            return Err(serde::de::Error::custom(
                "expected a probability from zero through one",
            ));
        }
        Ok(Self(number))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Prefer(Reference),
    Ranking(Vec<Reference>),
    Tie,
    Incomparable,
    Abstain,
    InsufficientEvidence,
}
record!(Ranking {ranking:Vec<Reference>});
#[derive(Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
enum VerdictWire {
    Name(String),
    Ranking(Ranking),
}
impl Serialize for Verdict {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Prefer(reference) => serializer.serialize_str(&format!("prefer:{reference}")),
            Self::Ranking(ranking) => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("ranking", ranking)?;
                map.end()
            }
            Self::Tie => serializer.serialize_str("tie"),
            Self::Incomparable => serializer.serialize_str("incomparable"),
            Self::Abstain => serializer.serialize_str("abstain"),
            Self::InsufficientEvidence => serializer.serialize_str("insufficient_evidence"),
        }
    }
}
impl<'de> Deserialize<'de> for Verdict {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match VerdictWire::deserialize(deserializer)? {
            VerdictWire::Ranking(Ranking { ranking }) => Ok(Self::Ranking(ranking)),
            VerdictWire::Name(text) => Ok(match text.as_str() {
                "tie" => Self::Tie,
                "incomparable" => Self::Incomparable,
                "abstain" => Self::Abstain,
                "insufficient_evidence" => Self::InsufficientEvidence,
                _ => Self::Prefer(
                    Reference::parse(text.strip_prefix("prefer:").ok_or_else(|| {
                        serde::de::Error::custom("expected a comparison verdict")
                    })?)
                    .map_err(serde::de::Error::custom)?,
                ),
            }),
        }
    }
}
impl schemars::JsonSchema for Verdict {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Verdict".into()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let ranking = generator.subschema_for::<Ranking>();
        schemars::json_schema!({"oneOf":[{"type":"string","enum":["tie","incomparable","abstain","insufficient_evidence"]},{"type":"string","pattern":"^prefer:.+$"},ranking]})
    }
}
impl schemars::JsonSchema for Probability {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Probability".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type":"number","minimum":0,"maximum":1})
    }
}

impl Field {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("rubric field name cannot be empty".into());
        }
        let numeric = matches!(self.value_type, FieldType::Integer | FieldType::Number);
        if !numeric && (self.minimum.is_some() || self.maximum.is_some()) {
            return Err(format!(
                "field {} has a range on a nonnumeric type",
                self.name
            ));
        }
        if let (Some(minimum), Some(maximum)) = (&self.minimum, &self.maximum)
            && number::compare(minimum, maximum).is_gt()
        {
            return Err(format!("field {} has minimum above maximum", self.name));
        }
        match (self.value_type, &self.enum_values) {
            (FieldType::Enum, Some(values)) if !values.is_empty() => {
                for (i, value) in values.iter().enumerate() {
                    if values[..i].iter().any(|prior| equal(value, prior)) {
                        return Err(format!("field {} has duplicate enum values", self.name));
                    }
                }
            }
            (FieldType::Enum, _) => return Err(format!("field {} needs enum values", self.name)),
            (_, Some(_)) => {
                return Err(format!(
                    "field {} has enum values on a non-enum type",
                    self.name
                ));
            }
            _ => {}
        }
        Ok(())
    }
    pub fn allows(&self, value: &Json) -> bool {
        let valid = match self.value_type {
            FieldType::String => value.is_string(),
            FieldType::Boolean => value.is_boolean(),
            FieldType::Integer => value.as_number().is_some_and(number::integer),
            FieldType::Number => value.is_number(),
            FieldType::Enum => self
                .enum_values
                .as_ref()
                .is_some_and(|values| values.iter().any(|allowed| equal(allowed, value))),
        };
        valid
            && value.as_number().is_none_or(|value| {
                self.minimum
                    .as_ref()
                    .is_none_or(|minimum| !number::compare(value, minimum).is_lt())
                    && self
                        .maximum
                        .as_ref()
                        .is_none_or(|maximum| !number::compare(value, maximum).is_gt())
            })
    }
}
/// One text per value under [`equal`]: object keys sorted and numbers in one
/// spelling, so two values give the same text exactly when they are equal.
pub fn canonical(value: &Json) -> String {
    fn write(value: &Json, out: &mut String) {
        match value {
            Json::Number(number) => out.push_str(&number::canonical(number)),
            Json::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            Json::Object(map) => {
                let mut entries: Vec<_> = map.iter().collect();
                entries.sort_by(|left, right| left.0.cmp(right.0));
                out.push('{');
                for (index, (key, item)) in entries.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(&Json::String(key.clone()).to_string());
                    out.push(':');
                    write(item, out);
                }
                out.push('}');
            }
            scalar => out.push_str(&scalar.to_string()),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}
pub(super) fn equal(left: &Json, right: &Json) -> bool {
    let mut pending = vec![(left, right)];
    while let Some((left, right)) = pending.pop() {
        match (left, right) {
            (Json::Number(left), Json::Number(right)) if number::compare(left, right).is_eq() => {}
            (Json::Array(left), Json::Array(right)) if left.len() == right.len() => {
                pending.extend(left.iter().zip(right))
            }
            (Json::Object(left), Json::Object(right)) if left.len() == right.len() => {
                for (key, value) in left {
                    let Some(other) = right.get(key) else {
                        return false;
                    };
                    pending.push((value, other));
                }
            }
            (Json::Null, Json::Null) => {}
            (Json::Bool(left), Json::Bool(right)) if left == right => {}
            (Json::String(left), Json::String(right)) if left == right => {}
            _ => return false,
        }
    }
    true
}

impl Rubric {
    pub fn validate(&self) -> Result<(), String> {
        if self.instructions.is_empty() || self.unit_query.is_empty() {
            return Err("rubric instructions and unit_query cannot be empty".into());
        }
        let mut names = BTreeSet::new();
        for field in &self.fields {
            field.validate()?;
            if !names.insert(&field.name) {
                return Err(format!("duplicate rubric field {}", field.name));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

impl Setting {
    /// Resolves authored destination once, preserving the accepting machine
    /// separately on Annotation. Saved records keep this resolved payload.
    pub fn resolve(
        mut self,
        key: &str,
        accepting_machine: &str,
        mode: crate::settings::SettingMode,
    ) -> Result<Self, crate::settings::Error> {
        self.value.validate_for(key, mode)?;
        self.machine =
            crate::settings::target_machine(key, self.machine.as_deref(), accepting_machine)?;
        Ok(self)
    }
}

record!(Assignment {units:Reference,arms:Vec<String>,method:String,assignment:BTreeMap<String,String>});
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DecisionValue {
    Text(String),
    Detail(Decision),
    Assignment(Assignment),
}

impl PartialEq for DecisionValue {
    fn eq(&self, other: &Self) -> bool {
        let content = |value: &Decision| {
            value.alternatives.as_ref().is_none_or(Vec::is_empty)
                && value.constraints.as_ref().is_none_or(Vec::is_empty)
                && value.reverse_if.is_none()
        };
        match (self, other) {
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Text(text), Self::Detail(value)) | (Self::Detail(value), Self::Text(text)) => {
                *text == value.text && content(value)
            }
            (Self::Detail(a), Self::Detail(b)) => {
                a.text == b.text
                    && a.alternatives.as_deref().unwrap_or(&[])
                        == b.alternatives.as_deref().unwrap_or(&[])
                    && a.constraints.as_deref().unwrap_or(&[])
                        == b.constraints.as_deref().unwrap_or(&[])
                    && a.reverse_if == b.reverse_if
            }
            (Self::Assignment(a), Self::Assignment(b)) => a == b,
            _ => false,
        }
    }
}

/// A checked shape keeps structured values needed by the accepting store's
/// reference, rubric, configuration and stale-base checks.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Absent,
    Text(String),
    Tag(Box<Tag>),
    Outcome(Outcome),
    Claim(Box<ClaimValue>),
    Decision(Box<DecisionValue>),
    Forecast(Box<Forecast>),
    Judgment(Box<Judgment>),
    Comparison(Box<Comparison>),
    Rubric(Box<Rubric>),
    RubricRun(Box<RubricRun>),
    /// The field type is supplied by the linked rubric revision.
    RubricValue(Box<RubricValue>),
    Study(Box<Study>),
    Method(Box<Method>),
    SavedQuery(Box<SavedQuery>),
    Signal(Box<shared_signals::Rule>),
    Page(Box<Page>),
    Slot(Box<Slot>),
    Role(Box<Role>),
    Message(Box<SentMessage>),
    Setting(Box<Setting>),
    Seen(Box<Seen>),
}
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid/{kind}: {message}")]
pub struct ShapeError {
    pub kind: String,
    pub message: String,
}

/// The value of an annotation whose kind the reader already chose.
macro_rules! value_of {
    ($($variant:ident),*) => {$(
        impl TryFrom<Value> for Box<$variant> {
            type Error = ShapeError;
            fn try_from(value: Value) -> Result<Self, ShapeError> {
                match value {
                    Value::$variant(value) => Ok(value),
                    _ => Err(ShapeError {
                        kind: stringify!($variant).into(),
                        message: "the annotation holds another kind of value".into(),
                    }),
                }
            }
        }
    )*};
}
value_of!(Rubric, RubricRun, RubricValue, SavedQuery, Setting);

impl Comparison {
    pub fn validate_items<'a>(
        &self,
        items: impl Iterator<Item = &'a Reference>,
    ) -> Result<(), ShapeError> {
        let items: BTreeSet<_> = items.collect();
        let invalid = |message: &str| ShapeError {
            kind: "comparison".into(),
            message: message.into(),
        };
        let valid = match &self.verdict {
            Verdict::Prefer(item) => items.contains(item),
            Verdict::Ranking(order) => order.iter().all(|item| items.contains(item)),
            _ => true,
        };
        if !valid {
            return Err(invalid("preferences must name rows of the comparison"));
        }
        if let Some(blind) = &self.blind
            && (blind.labels.len() != items.len()
                || blind.labels.values().collect::<BTreeSet<_>>() != items)
        {
            return Err(invalid(
                "the displayed labels must identify each compared row exactly once",
            ));
        }
        Ok(())
    }
}

pub fn decode(
    kind: super::AnnotationKind,
    key: Option<&str>,
    value: Option<&Json>,
) -> Result<Value, ShapeError> {
    use super::ValueShape;
    let invalid = |message: String| ShapeError {
        kind: kind.as_str().into(),
        message,
    };
    let required = || value.ok_or_else(|| "value is required".to_string());
    fn parse<T: serde::de::DeserializeOwned>(value: &Json) -> Result<T, String> {
        serde_json::from_value(value.clone()).map_err(|error| error.to_string())
    }
    let decoded = (|| -> Result<Value, String> {
        Ok(match kind.spec().value {
            ValueShape::Text => Value::Text(parse(required()?)?),
            ValueShape::OptionalText => {
                let text: Option<String> = match value {
                    None => None,
                    Some(value) => parse(value)?,
                };
                text.map_or(Value::Absent, Value::Text)
            }
            ValueShape::Tag => Value::Tag(Box::new(match value {
                None | Some(Json::Null) => Tag {
                    value: None,
                    confidence: None,
                },
                Some(value) => parse(value)?,
            })),
            ValueShape::Outcome => Value::Outcome(parse(required()?)?),
            ValueShape::Claim | ValueShape::Finding | ValueShape::Question => {
                let claim: ClaimValue = parse(required()?)?;
                if let ClaimValue::Detail(detail) = &claim {
                    if let Some(check) = &detail.check {
                        if !matches!(kind.spec().value, ValueShape::Claim | ValueShape::Finding) {
                            return Err("only claim and finding carry a check".into());
                        }
                        check.validate()?;
                    }
                    if detail.outcomes.is_some()
                        && !matches!(kind.spec().value, ValueShape::Claim | ValueShape::Question)
                    {
                        return Err("only claim and question carry outcomes".into());
                    }
                }
                Value::Claim(Box::new(claim))
            }
            ValueShape::Decision => {
                let decision: DecisionValue = parse(required()?)?;
                if let DecisionValue::Assignment(value) = &decision {
                    let assignment = &value;
                    if !matches!(assignment.units, Reference::Result { row: None, .. }) {
                        return Err("assignment units must name a saved result".into());
                    }
                    let arms: BTreeSet<_> = assignment.arms.iter().map(String::as_str).collect();
                    if arms.len() < 2
                        || arms.len() != assignment.arms.len()
                        || arms.iter().any(|arm| arm.is_empty())
                    {
                        return Err(
                            "assignment needs at least two distinct nonempty arm names".into()
                        );
                    }
                    if assignment.method != "list"
                        && !assignment
                            .method
                            .strip_prefix("seeded:")
                            .is_some_and(|seed| !seed.is_empty())
                    {
                        return Err("assignment method must be list or seeded:<seed>".into());
                    }
                    if assignment
                        .assignment
                        .values()
                        .any(|arm| !arms.contains(arm.as_str()))
                    {
                        return Err("assignment names an undeclared arm".into());
                    }
                }
                Value::Decision(Box::new(decision))
            }
            ValueShape::Forecast => {
                let forecast: Forecast = parse(required()?)?;
                if forecast
                    .check
                    .as_ref()
                    .is_some_and(|check| check.query.query_id().is_none())
                {
                    return Err("forecast check needs an exact query:HASH".into());
                }
                Value::Forecast(Box::new(forecast))
            }
            ValueShape::Judgment => {
                if !matches!(key, Some("accepted" | "rejected" | "deferred")) {
                    return Err("judgment key must be accepted, rejected or deferred".into());
                }
                let judgment = match value {
                    None | Some(Json::Null) => Judgment { reason: None },
                    Some(Json::String(reason)) => Judgment {
                        reason: Some(reason.clone()),
                    },
                    Some(value) => parse(value)?,
                };
                Value::Judgment(Box::new(judgment))
            }
            ValueShape::Comparison => {
                let comparison: Comparison = parse(required()?)?;
                if let Verdict::Ranking(ranking) = &comparison.verdict {
                    let distinct: BTreeSet<_> = ranking.iter().collect();
                    if ranking.len() < 2 || distinct.len() != ranking.len() {
                        return Err("ranking needs at least two distinct references".into());
                    }
                }
                if comparison.rubric.as_ref().is_some_and(|reference| {
                    !matches!(
                        reference,
                        Reference::Annotation(crate::RevisionReference {
                            revision: Some(_),
                            ..
                        })
                    )
                }) {
                    return Err("comparison rubric must name an exact annotation revision".into());
                }
                Value::Comparison(Box::new(comparison))
            }
            ValueShape::Rubric => {
                let rubric: Rubric = parse(required()?)?;
                rubric.validate()?;
                Value::Rubric(Box::new(rubric))
            }
            ValueShape::RubricRun => {
                let rubric_run: RubricRun = parse(required()?)?;
                if rubric_run.rubric.as_ref().is_some_and(|reference| {
                    !matches!(
                        reference,
                        Reference::Annotation(crate::RevisionReference {
                            revision: Some(_),
                            ..
                        })
                    )
                }) {
                    return Err(
                        "a rubric run's rubric must name an exact annotation revision".into(),
                    );
                }
                if rubric_run.population.as_ref().is_some_and(|reference| {
                    !matches!(reference, Reference::Result { row: None, .. })
                }) {
                    return Err("a rubric run's population must name a saved result".into());
                }
                Value::RubricRun(Box::new(rubric_run))
            }
            ValueShape::RubricValue => Value::RubricValue(Box::new(parse(required()?)?)),
            ValueShape::Study => {
                let study: Study = parse(required()?)?;
                if study.question.trim().is_empty() {
                    return Err("a study needs its question".into());
                }
                if !key.is_some_and(valid_page_name) {
                    return Err(
                        "a study is named in lowercase words joined by `-`, grouped by `/`".into(),
                    );
                }
                Value::Study(Box::new(study))
            }
            ValueShape::Method => {
                let method: Method = parse(required()?)?;
                let mut names = BTreeSet::new();
                for condition in &method.conditions {
                    if condition.name.is_empty() || !names.insert(&condition.name) {
                        return Err("method conditions need distinct nonempty names".into());
                    }
                    condition.check.validate()?;
                }
                Value::Method(Box::new(method))
            }
            ValueShape::SavedQuery => {
                let saved: SavedQuery = parse(required()?)?;
                if saved.denominator.as_ref().is_some_and(|reference| {
                    Reference::parse(reference)
                        .ok()
                        .and_then(|reference| reference.query_id())
                        .is_none()
                }) {
                    return Err("saved denominator must be an exact query:<hash> reference".into());
                }
                Value::SavedQuery(Box::new(saved))
            }
            ValueShape::Signal => {
                let rule: shared_signals::Rule = parse(required()?)?;
                if Some(rule.name.as_str()) != key {
                    return Err("signal name must match its annotation key".into());
                }
                Value::Signal(Box::new(rule))
            }
            ValueShape::Page => {
                let page: Page = parse(required()?)?;
                if page.title.is_empty() {
                    return Err("a page needs a title".into());
                }
                if page.template.as_ref().is_some_and(|template| {
                    !matches!(
                        Reference::parse(template),
                        Ok(Reference::Page(crate::RevisionReference {
                            revision: Some(_),
                            ..
                        }))
                    )
                }) {
                    return Err("a page's template must name an exact page revision".into());
                }
                Value::Page(Box::new(page))
            }
            ValueShape::Slot => {
                let slot: Slot = parse(required()?)?;
                slot.body([]).map_err(|error| error.to_string())?;
                if let Some(heading) = &slot.heading
                    && (heading.text.is_empty() || !(1..=6).contains(&heading.level))
                {
                    return Err("a heading needs a title and a level from 1 through 6".into());
                }
                if slot.query.as_ref().is_some_and(String::is_empty) {
                    return Err("a query slot needs its query".into());
                }
                if slot.parent.as_ref().is_some_and(|parent| {
                    !matches!(
                        parent,
                        Reference::Annotation(crate::RevisionReference { revision: None, .. })
                    )
                }) {
                    return Err("a slot's parent names a heading slot as annotation:<root>".into());
                }
                Value::Slot(Box::new(slot))
            }
            ValueShape::Member => match value {
                None | Some(Json::Null) => Value::Absent,
                Some(value) => {
                    let _: Member = parse(value)?;
                    Value::Absent
                }
            },
            ValueShape::Role => Value::Role(Box::new(parse(required()?)?)),
            ValueShape::Message => Value::Message(Box::new(parse(required()?)?)),
            ValueShape::Setting => Value::Setting(Box::new(parse(required()?)?)),
            ValueShape::Seen => {
                let seen: Seen = parse(required()?)?;
                crate::ReadPosition::parse(&seen.position.at).ok_or_else(|| {
                    "seen position needs INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES".to_string()
                })?;
                if let Some(item) = &seen.position.item {
                    Reference::parse(item).map_err(|error| error.to_string())?;
                }
                let target =
                    key.ok_or_else(|| "seen mark needs its target reference".to_string())?;
                Reference::parse(target).map_err(|error| error.to_string())?;
                Value::Seen(Box::new(seen))
            }
        })
    })();
    decoded.map_err(invalid)
}

pub enum Expectation {
    Rows(bool),
    Count(NumericTest),
    Aggregate(NumericTest),
}
pub struct NumericTest {
    bound: serde_json::Number,
    matches: fn(std::cmp::Ordering) -> bool,
}
impl NumericTest {
    pub fn holds(&self, observed: &serde_json::Number) -> bool {
        (self.matches)(number::compare(observed, &self.bound))
    }
}
impl Check {
    pub fn validate(&self) -> Result<(), String> {
        self.expectation().map(drop)
    }
    pub fn expectation(&self) -> Result<Expectation, String> {
        use std::cmp::Ordering;
        if self.query.is_empty() {
            return Err("check query cannot be empty".into());
        }
        let parts: Vec<_> = self.expect.split_whitespace().collect();
        match parts.as_slice() {
            ["rows"] => Ok(Expectation::Rows(true)),
            ["no_rows"] => Ok(Expectation::Rows(false)),
            [mode @ ("count" | "agg"), operator, bound] => {
                let matches: fn(Ordering) -> bool = match *operator {
                    "=" | "==" => Ordering::is_eq,
                    "!=" => Ordering::is_ne,
                    "<" => Ordering::is_lt,
                    "<=" => Ordering::is_le,
                    ">" => Ordering::is_gt,
                    ">=" => Ordering::is_ge,
                    _ => return Err("unknown comparison operator".into()),
                };
                let Ok(bound) = serde_json::from_str::<serde_json::Number>(bound) else {
                    return Err("check expectation needs a JSON number".into());
                };
                if *mode == "count"
                    && (!number::integer(&bound) || number::compare(&bound, &0.into()).is_lt())
                {
                    return Err("count expectation needs a nonnegative whole number".into());
                }
                let comparison = NumericTest { bound, matches };
                Ok(if *mode == "count" {
                    Expectation::Count(comparison)
                } else {
                    Expectation::Aggregate(comparison)
                })
            }
            _ => Err("check expectation must be rows, no_rows, count OP N or agg OP N".into()),
        }
    }
}
