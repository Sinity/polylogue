//! Typed product field declarations. SQL expressions are owned by Store.
use crate::{ColKind, ast::Unit};

mod declarations;
use polylogue_model::{
    AlternateKind, BlockKind, CallOutcome, DELIVERY_STATES, DeliveryEvent, DeliverySender,
    DocumentAuthorship, DocumentPurpose, LINK_KIND_NAMES, LINK_REASON_NAMES, PromptKind, Role,
    SessionKind, WrittenBy,
    annotation::LinkRole,
    annotation::values::{Brief, Layout, Outcome, SlotForm, SlotMode},
    chat::ChatStatus,
    user::ImportJobStatus,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Whole value, case-insensitive.
    Match,
    /// The value or a unique prefix of it (IDs).
    Prefix,
    /// A substring, case- and accent-blind.
    Substring,
    /// A path and the directories below it, by whole components, exactly.
    Subtree,
    Number,
    /// Dollars, stored as nano-dollars.
    Money,
    /// Milliseconds.
    Duration,
    /// Unix milliseconds.
    Time,
    Bool,
    /// Product-specific matching rules.
    Special,
}

impl Kind {
    /// The stored form of one comparison value for a number, amount or
    /// duration field, or why the value cannot be one. Preparation refuses a
    /// value by this rule and compilation stores the same normalised form.
    /// Kinds other than amounts and durations compare as numbers.
    pub fn scalar(self, field: &str, text: &str) -> Result<String, String> {
        match self {
            Kind::Money => crate::money::money_nusd(text)
                .map(|n| n.to_string())
                .ok_or_else(|| format!("{field} is an amount in dollars such as 2.90")),
            Kind::Duration => crate::time::duration_ms(text)
                .map(|n| n.to_string())
                .ok_or_else(|| format!("{field} is a duration such as 90s, 5m or 2h")),
            _ => {
                let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
                if let Ok(n) = text.parse::<i64>() {
                    Ok(n.to_string())
                } else if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    // Rounding it through f64 would compare a different value.
                    Err(format!("{field} is out of range for a whole number"))
                } else if let Ok(f) = text.parse::<f64>()
                    && f.is_finite()
                {
                    Ok(format!("{f}"))
                } else {
                    Err(format!("{field} is a number"))
                }
            }
        }
    }
}

pub struct Field {
    pub unit: Unit,
    pub name: &'static str,
    pub kind: Kind,
    /// The field is a text value an expression can read, so a pattern can
    /// test it. A special field is a condition unless it says otherwise.
    pub scalar: bool,
    /// The closed set of values, when there is one.
    pub values: Option<&'static [&'static str]>,
    /// The closed values are the daemon's declared origins.
    pub origin_values: bool,
    /// The stored word representing an unknown value, when present.
    pub stored_unknown: Option<&'static str>,
    pub help: &'static str,
    /// The column kind of the value when the matching kind does not say.
    pub value_kind: Option<ColKind>,
    /// The entity named by this value (or each member of an ID list).
    /// Opaque provider IDs and mixed-reference fields have no fixed target.
    pub reference_target: Option<Unit>,
    /// This matcher takes a complete natural reference, rather than an opaque ID.
    pub reference_argument: bool,
}

impl Field {
    const fn scalar(mut self) -> Self {
        self.scalar = true;
        self
    }

    const fn origins(mut self) -> Self {
        self.origin_values = true;
        self
    }

    const fn reference_argument(mut self) -> Self {
        self.reference_argument = true;
        self
    }

    const fn reference(mut self, target: Unit) -> Self {
        self.reference_target = Some(target);
        self
    }

    const fn stored_unknown(mut self, word: &'static str) -> Self {
        self.stored_unknown = Some(word);
        self
    }

    /// The value is true or false, though the field matches by its own rule.
    const fn boolean(mut self) -> Self {
        self.value_kind = Some(ColKind::Bool);
        self
    }

    const fn ids(mut self) -> Self {
        self.value_kind = Some(ColKind::Ids);
        self
    }

    const fn json(mut self) -> Self {
        self.value_kind = Some(ColKind::Json);
        self
    }

    /// The entity a value of this field names, as column metadata.
    pub fn column_reference(&self) -> Option<crate::ColumnReference> {
        column_reference(self.unit, self.name)
    }

    /// The kind of the field's value as a column.
    pub fn column_kind(&self) -> ColKind {
        if let Some(k) = self.value_kind {
            return k;
        }
        match self.kind {
            Kind::Number => ColKind::Number,
            Kind::Money => ColKind::Money,
            Kind::Duration => ColKind::Duration,
            Kind::Time => ColKind::Time,
            Kind::Bool => ColKind::Bool,
            _ => ColKind::Text,
        }
    }
}

const fn f(unit: Unit, name: &'static str, kind: Kind, help: &'static str) -> Field {
    Field {
        unit,
        name,
        kind,
        scalar: !matches!(kind, Kind::Special),
        values: None,
        origin_values: false,
        stored_unknown: None,
        help,
        value_kind: None,
        reference_target: None,
        reference_argument: false,
    }
}

/// A field with product-specific matching rules.
const fn sp(unit: Unit, name: &'static str, help: &'static str) -> Field {
    f(unit, name, Kind::Special, help)
}

const fn v(
    unit: Unit,
    name: &'static str,
    values: &'static [&'static str],
    help: &'static str,
) -> Field {
    Field {
        values: Some(values),
        ..f(unit, name, Kind::Match, help)
    }
}

/// A field with a closed set of values and its own compile rule.
const fn sv(
    unit: Unit,
    name: &'static str,
    values: &'static [&'static str],
    help: &'static str,
) -> Field {
    Field {
        values: Some(values),
        ..sp(unit, name, help)
    }
}

use Kind::*;
use Unit::*;

const SESSION_HAS_NAMES: [&str; 8] = [
    "thinking",
    "tool_calls",
    "errors",
    "attachments",
    "compaction",
    "branches",
    "note",
    "conflict",
];
const MESSAGE_HAS_NAMES: [&str; 4] = ["thinking", "tool_calls", "attachments", "code"];
pub const LIVE_STATES: &[&str] = polylogue_model::live::LiveState::NAMES;
/// How an annotation stands, from the first that applies.
pub const STANDINGS: [&str; 6] = [
    "withdrawn",
    "replaced",
    "rejected",
    "challenged",
    "undermined",
    "stands",
];

/// The query value for a session with no current outcome annotation.
pub const NO_SESSION_OUTCOME: &str = "none";
pub const SESSION_OUTCOMES: &[&str] = &{
    let mut names = [NO_SESSION_OUTCOME; Outcome::NAMES.len() + 1];
    let mut i = 0;
    while i < Outcome::NAMES.len() {
        names[i] = Outcome::NAMES[i];
        i += 1;
    }
    names
};
// The shared enums own the vocabulary; the catalog borrows their spellings.
const MONTH_DAY_HELP: &str = "Logical month and day in the request day zone";
const SOURCE_TIME_QUALITY_HELP: &str = "source time quality; unknown when the source does not say";
const SOURCE_TIME_PRECISION_HELP: &str =
    "source time precision; unknown when the source does not say";

const TIME_QUALITIES: [&str; query_language::time::TimeQuality::ALL.len()] = {
    let mut names = [""; query_language::time::TimeQuality::ALL.len()];
    let mut index = 0;
    while index < names.len() {
        names[index] = query_language::time::TimeQuality::ALL[index].as_str();
        index += 1;
    }
    names
};
const TIME_PRECISIONS: [&str; query_language::time::Precision::ALL.len()] = {
    let mut names = [""; query_language::time::Precision::ALL.len()];
    let mut index = 0;
    while index < names.len() {
        names[index] = query_language::time::Precision::ALL[index].as_str();
        index += 1;
    }
    names
};

/// Declares every field once: its identity and its meaning. The list
/// emits [`FieldId`], one variant per field, and [`FIELDS`], indexed by it,
/// so a field's lowering is an exhaustive `match` on its identity.
macro_rules! fields {
    ($($(#[$doc:meta])* $id:ident = $declaration:expr => $rule:expr,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum FieldId {
            $($(#[$doc])* $id,)*
            /// A field defined in the archive.
            Asked(crate::asked::Asked),
        }
        #[derive(Clone, Copy)]
        enum DeclaredOrder { $($id,)* }
        impl FieldId {
            pub const ALL: &'static [FieldId] = &[$(FieldId::$id,)*];
            /// This field's one declaration.
            pub fn declaration(self) -> &'static Field {
                match self {
                    $(FieldId::$id => &FIELDS[DeclaredOrder::$id as usize],)*
                    FieldId::Asked(asked) => asked.declaration(),
                }
            }
        }
        pub static FIELDS: &[Field] = &[$($declaration,)*];
    };
}

crate::polylogue_field_declarations!(fields);
/// The field a unit declares under `name`, ignoring case.
pub fn lookup(unit: Unit, name: &str) -> Option<FieldId> {
    FieldId::ALL.iter().copied().find(|id| {
        let field = id.declaration();
        field.unit == unit && field.name.eq_ignore_ascii_case(name)
    })
}

/// The field a unit declares under `name`, else the same field of the
/// row's session when the unit's rows belong to a session.
pub fn lookup_with_session(unit: Unit, name: &str) -> Option<FieldId> {
    lookup(unit, name).or_else(|| {
        has_session(unit)
            .then(|| lookup(Unit::Sessions, name))
            .flatten()
    })
}

pub fn names(unit: Unit) -> impl Iterator<Item = &'static str> {
    FIELDS
        .iter()
        .filter(move |f| f.unit == unit)
        .map(|f| f.name)
}

/// Units with a row that names a session, so `session.<field>` (and a bare
/// session field) applies to them.
pub fn has_session(unit: Unit) -> bool {
    crate::units::spec(unit).in_session
}

/// The prefixes a unit accepts before a field, with the unit they name.
pub fn relation(unit: Unit, prefix: &str) -> Option<Unit> {
    crate::units::spec(unit).relation(prefix).map(|r| r.target)
}

/// The declared construct and unknown rule of fields backed by session products.
pub fn construct(field: &Field) -> Option<polylogue_model::derived::Construct> {
    use polylogue_model::derived;
    if field.unit == Unit::Intervals {
        return Some(derived::INTERVALS);
    }
    if field.unit != Unit::Sessions {
        return None;
    }
    if polylogue_model::derived::COUNT_FIELDS
        .iter()
        .any(|(name, _)| *name == field.name && *name != "human_prompts")
    {
        return Some(derived::SESSION_COUNTS);
    }
    match field.name {
        "human_prompts" => Some(derived::PROMPT_COUNT),
        "root" | "depth" => Some(derived::SESSION_LINEAGE),
        "wall_span" | "clustered_time" | "tool_time" | "tool_time_union" | "tool_untimed"
        | "ends_with" | "last_stop_reason" | "time_source" => Some(derived::SESSION_SPAN),
        "waiting_model" | "waiting_human" => Some(derived::INTERVALS),
        "ends_open" | "unrecovered_failures" | "failure_streak" | "outlier" | "triage_score" => {
            Some(derived::SESSION_TRIAGE)
        }
        _ => None,
    }
}

/// Resolve logical reference targets independently of SQL aliases and storage.
/// `session` is the containing-session reference declared by `in_session`.
fn reference_value(unit: Unit, name: &str) -> (Option<Unit>, ColKind) {
    if name.eq_ignore_ascii_case("session") && has_session(unit) {
        return (Some(Unit::Sessions), ColKind::Text);
    }
    if let Some((prefix, field)) = name.split_once('.')
        && let Some(target) = relation(unit, prefix)
    {
        return reference_value(target, field);
    }
    if let Some(field) = lookup(unit, name).map(FieldId::declaration) {
        return (field.reference_target, field.column_kind());
    }
    if has_session(unit) {
        return reference_value(Unit::Sessions, name);
    }
    (None, ColKind::Text)
}

pub fn reference_target(unit: Unit, name: &str) -> Option<Unit> {
    reference_value(unit, name).0
}

/// Scalar wire metadata never describes an ID container as one entity.
pub fn column_reference(unit: Unit, name: &str) -> Option<crate::ColumnReference> {
    let (target, kind) = reference_value(unit, name);
    if kind != ColKind::Text {
        return None;
    }
    target.and_then(|unit| crate::ColumnReference::from_unit(unit.name()))
}

#[cfg(test)]
mod tests;
