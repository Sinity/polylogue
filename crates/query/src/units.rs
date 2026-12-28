//! Pure query units and relations. Store owns their row lowering.
mod declarations;

impl Unit {
    /// Whether this field sums measured token counts over responses.
    pub fn response_token_total(self, field: &str) -> bool {
        match self {
            Unit::Sessions => matches!(
                field,
                "cache_read_tokens"
                    | "cache_write_tokens"
                    | "input_tokens"
                    | "output_tokens"
                    | "reasoning_tokens"
            ),
            Unit::Turns => matches!(field, "input_tokens" | "output_tokens" | "reasoning_tokens"),
            _ => false,
        }
    }

    /// Whether this field measures the model response a message states. An
    /// aggregate over messages counts one response once, however many copies
    /// of its session hold it.
    pub fn measures_response(self, field: &str) -> bool {
        self == Unit::Messages
            && matches!(
                field,
                "cost"
                    | "input_tokens"
                    | "output_tokens"
                    | "reasoning_tokens"
                    | "cache_read_tokens"
                    | "cache_write_tokens"
            )
    }

    /// Every unit, in the registry's order.
    pub fn all() -> impl Iterator<Item = Unit> {
        crate::units::UNITS.iter().map(|s| s.unit)
    }

    pub fn name(self) -> &'static str {
        crate::units::spec(self).name
    }

    pub fn from_name(name: &str) -> Option<Unit> {
        let name = name.to_ascii_lowercase();
        Unit::all().find(|u| u.name() == name)
    }
}

/// Unit names the design gives that this build has no producer for, with
/// the page that designs each. A query that starts with one as a bare word
/// is refused as `not_built` rather than searched for the word.
const UNBUILT_UNITS: &[(&str, &str)] = &[
    ("attachments", "query.md#units-and-fields"),
    ("pastes", "query.md#units-and-fields"),
    ("commits", "query.md#units-and-fields"),
];

/// The page that designs `word` when it names a unit this build lacks.
pub fn unbuilt(word: &str) -> Option<&'static str> {
    UNBUILT_UNITS
        .iter()
        .find(|(unit, _)| *unit == word)
        .map(|(_, page)| *page)
}

use crate::ColKind;
use crate::search::SnippetIndex;
pub struct ColumnSpec {
    pub name: &'static str,
    pub kind: ColKind,
}
pub struct UnitSpec {
    pub unit: Unit,
    pub name: &'static str,
    pub in_session: bool,
    pub identity: &'static [&'static str],
    pub main_time: Option<&'static str>,
    pub columns: &'static [ColumnSpec],
    /// How search words find its rows (docs/search.md: Terms).
    pub words: Words,
    pub relations: &'static [Relation],
}
/// How search words find a unit's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Words {
    /// Words do not search it.
    None,
    /// Hits in the full-text indexes: plain words search it when `plain`
    /// (otherwise only `output:` and `thinking:` do), and the hits of the
    /// `ranks` indexes rank its rows by relevance.
    Index {
        plain: bool,
        ranks: &'static [SnippetIndex],
    },
    /// Each word is a substring of a stored value; it filters and does not
    /// rank.
    Substring,
}
impl Words {
    /// Plain words search the unit.
    pub fn plain(self) -> bool {
        match self {
            Words::Index { plain, .. } => plain,
            Words::Substring => true,
            Words::None => false,
        }
    }
    /// The hits of `index` rank the unit's rows.
    pub fn ranks(self, index: SnippetIndex) -> bool {
        matches!(self, Words::Index { ranks, .. } if ranks.contains(&index))
    }
}
pub struct Relation {
    pub prefix: &'static str,
    pub target: Unit,
}
impl UnitSpec {
    pub fn relation(&self, prefix: &str) -> Option<&Relation> {
        self.relations.iter().find(|r| r.prefix == prefix)
    }
}
macro_rules! words {
    (none) => { Words::None };
    (substring($column:literal)) => { Words::Substring };
    (index($plain:literal, [$($rank:ident),*], $rows:ident)) => {
        Words::Index { plain: $plain, ranks: &[$(SnippetIndex::$rank,)*] }
    };
}

macro_rules! unit_specs {
    ($(
        $unit:ident $name:literal {
            in_session: $in_session:literal,
            main_time: $main_time:expr,
            identity: [$(($term:literal, $identity:literal),)*],
            tie_breakers: [$($tie:literal),*],
            order_by_identity: $by_identity:literal,
            columns: [$(($column:literal, $kind:ident, $expression:expr $(,)?),)*],
            words: $words:ident $(($($search:tt)*))?,
            relations: [$(($prefix:literal, $target:ident, $via:expr $(,)?),)*],
            store: { $($member:ident : $value:expr,)* },
        },
    )*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Unit { $($unit,)* }

        pub static UNITS: &[UnitSpec] = &[$(UnitSpec {
            unit: Unit::$unit,
            name: $name,
            in_session: $in_session,
            main_time: $main_time,
            identity: &[$($term,)*],
            columns: &[$(ColumnSpec { name: $column, kind: ColKind::$kind },)*],
            words: words!($words $(($($search)*))?),
            relations: &[$(Relation { prefix: $prefix, target: Unit::$target },)*],
        },)*];
    };
}

crate::polylogue_unit_declarations!(unit_specs);

pub fn spec(unit: Unit) -> &'static UnitSpec {
    &UNITS[unit as usize]
}

#[cfg(test)]
mod tests;
