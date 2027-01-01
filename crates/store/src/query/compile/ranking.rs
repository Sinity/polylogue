//! How a selection's rows rank, as a value lowering returns
//! (docs/search.md: Hits and ranking, Fusion), and the lowering context
//! that says where a condition stands.

use super::*;
use polylogue_query::search::SnippetIndex;
use std::cell::RefCell;

/// What the rows a selection lowers to are for.
#[derive(Debug, Clone, Default)]
pub(super) struct RowPurpose {
    /// The answer itself, whose rows are read key first and whose ranked
    /// text search may run by one of its plans; otherwise the input of a
    /// stage or combination, read whole.
    pub answer: bool,
    /// The keys of the rows entering a stage: the selection keeps only
    /// these.
    pub within: Option<String>,
    /// A `similar:` term may rank this selection.
    pub similar: bool,
    /// Only these fields feed an immediate grouping that counts messages.
    pub message_group: Option<relations::MessageGroup>,
}

impl RowPurpose {
    pub fn answer() -> Self {
        Self {
            answer: true,
            within: None,
            similar: true,
            message_group: None,
        }
    }

    /// A selection read whole, as a stage, combination or sub-query reads it.
    pub fn whole() -> Self {
        Self {
            answer: false,
            within: None,
            similar: true,
            message_group: None,
        }
    }
}

/// Where a condition is lowered: inside a measured selection or not, and
/// at the selection's own top level or below it.
#[derive(Clone, Copy)]
pub(crate) struct LoweringContext<'l> {
    /// A measured population keeps the sessions a default would hide.
    pub measured: bool,
    pub(super) site: FilterSite<'l>,
    /// The `similar:` text the selection ranks by: a query in its
    /// conditions may rank by no other.
    pub similar: Option<&'l str>,
    /// A top-level alternate or language condition of a messages selection
    /// accepts these alternate texts (all languages when empty) to its
    /// prose searches.
    pub alternates: Option<&'l [String]>,
}

#[derive(Clone, Copy)]
pub(super) enum FilterSite<'l> {
    Answer(&'l TopLevel),
    SearchScope,
    Nested,
}

impl<'l> LoweringContext<'l> {
    /// Whether the condition stands at the top of the selection answered.
    pub fn is_answer(&self) -> bool {
        matches!(self.site, FilterSite::Answer(_))
    }

    pub fn plain(measured: bool) -> Self {
        Self {
            measured,
            site: FilterSite::Nested,
            similar: None,
            alternates: None,
        }
    }

    /// The same selection below its top level: under OR, NOT, a relation
    /// or another unit's rows.
    pub fn inner(self) -> Self {
        Self {
            site: FilterSite::Nested,
            ..self
        }
    }

    pub fn answer(self) -> Option<&'l TopLevel> {
        match self.site {
            FilterSite::Answer(top) => Some(top),
            _ => None,
        }
    }

    /// The outer WHERE only needs to distinguish matches. Nested conditions
    /// preserve unknowns because an enclosing NOT can observe them.
    pub fn requires_match(self) -> bool {
        !matches!(self.site, FilterSite::Nested)
    }
}

/// The top level of one selection's conditions. Lowering puts the ranking
/// of the first term over the search leg's index here.
pub(crate) struct TopLevel {
    /// The index whose relevance ranks the rows, from the search leg.
    pub index: Option<SnippetIndex>,
    /// The answer's ranked text term may be read by search plans: the rows
    /// are the answer's own, not measured and not ranked by `similar:`.
    pub plans: bool,
    pub ranking: RefCell<Option<TextRank>>,
    /// Call postings for this selection alone, one per top-level conjunct.
    pub call_postings: RefCell<Vec<String>>,
}

/// Full-text relevance: the rank expression, lower first, and the hit
/// that supplies a row's time and snippet source.
#[derive(Debug, Clone)]
pub(crate) struct TextRank {
    pub expression: String,
    pub source: Option<units::HitSource>,
    pub leg: FullTextPart,
    pub plans: bool,
}

/// A ranked text term that search plans can read: the statements that
/// read it differ only in the CTEs from `ctes.start` to `ctes.end` of the
/// compiler's list, which select the hits.
#[derive(Debug, Clone)]
pub(crate) struct FullTextPart {
    pub index: SnippetIndex,
    /// The match expression and its parameter.
    pub expression: String,
    pub parameter: String,
    /// The CTE of the hits ([`units::Hits`]); its other CTEs are named
    /// after it.
    pub name: String,
    /// The kind of prose entry searched and the conditions on it; `None`
    /// for tool output.
    pub prose: Option<(crate::search::prose::Kind, String)>,
    pub ctes: std::ops::Range<usize>,
    /// The condition that a prose hit's session is shown by default, for a
    /// statement that reads the hits and no row of theirs.
    pub shown: String,
    /// The same membership relation without scores or chosen sources.
    pub matching: Vec<String>,
    /// The hit CTEs reading the scope's candidate blocks, when the scope
    /// may drive.
    pub scoped: Option<Vec<String>>,
}

impl FullTextPart {
    /// The statement of the hits, for the CTE [`Self::name`]; `narrowed`
    /// adds conditions on prose hits, and `limit` keeps the best that many.
    pub fn hits(&self, narrowed: &str, ranked: bool, limit: Option<&str>) -> String {
        match &self.prose {
            Some((kind, conditions)) => crate::search::prose_hits(
                *kind,
                &self.parameter,
                &format!("{conditions}{narrowed}"),
                ranked,
                limit,
            ),
            None if ranked => {
                crate::search::ranked_texts(&self.parameter, &self.expression, None, limit)
            }
            None => crate::search::matching_texts(&self.parameter, &self.expression),
        }
    }

    /// The order of equally ranked hits before they expand to selected rows.
    pub fn key(&self) -> &'static str {
        if self.prose.is_some() {
            "at DESC,block"
        } else {
            "text_id"
        }
    }

    pub fn candidates(&self) -> String {
        format!("{}_scope_candidates", self.name)
    }
}

/// Similarity to a `similar:` text: its expression, lower first, and the
/// join bringing it to the rows.
#[derive(Debug, Clone)]
pub(super) struct Similarity {
    pub expression: String,
    pub join: Option<String>,
    /// Similarity of a selected member, read directly in the membership scan.
    pub member_score: String,
    /// Whether a row has a vector to rank by, without scoring it.
    pub has_vector: String,
    /// How the rows holding a given set of texts are read, so the best
    /// texts can drive a page; `None` where a row's similarity is not its
    /// own texts'.
    pub prefix: Option<SimilarPrefix>,
}

/// The rows holding some texts, `{texts}` standing for a JSON array of
/// text IDs bound after the query's parameters.
#[derive(Debug, Clone)]
pub(super) struct SimilarPrefix {
    /// The condition that a selected row holds one of the texts.
    pub holds: String,
    /// The similarity CTE at this place in the CTE list, computed only for
    /// the rows holding one of the texts.
    pub cte: Option<(usize, String)>,
    /// The texts among them that selected rows hold.
    pub selected_texts: String,
    /// The selected rows, without their similarity.
    pub selected: String,
}

/// How a selection's rows rank, lower first.
#[derive(Debug, Clone)]
pub(super) enum Ranking {
    Text(TextRank),
    Similar(Similarity),
    /// Words and `similar:` together, by reciprocal rank fusion over the
    /// rows the conditions keep: `join` brings each row's fused rank.
    Fused {
        join: String,
        expression: String,
        similarity: Similarity,
    },
}

impl Ranking {
    pub fn expression(&self) -> &str {
        match self {
            Ranking::Text(text) => &text.expression,
            Ranking::Similar(similar) => &similar.expression,
            Ranking::Fused { expression, .. } => expression,
        }
    }

    /// Each row's similarity, when `similar:` ranks the rows.
    pub fn similarity(&self) -> Option<&str> {
        match self {
            Ranking::Text(_) => None,
            Ranking::Similar(similarity) | Ranking::Fused { similarity, .. } => {
                Some(&similarity.expression)
            }
        }
    }

    /// Whether a row has a vector, when `similar:` ranks the rows.
    pub fn has_vector(&self) -> Option<&str> {
        match self {
            Ranking::Text(_) => None,
            Ranking::Similar(similarity) | Ranking::Fused { similarity, .. } => {
                Some(&similarity.has_vector)
            }
        }
    }

    /// The hit a text ranking chose for each row.
    pub fn hit(&self) -> Option<&units::HitSource> {
        match self {
            Ranking::Text(text) => text.source.as_ref(),
            _ => None,
        }
    }

    pub fn leg(&self) -> Option<&FullTextPart> {
        match self {
            Ranking::Text(text) if text.plans => Some(&text.leg),
            _ => None,
        }
    }

    /// The joins a row reads its ranking through.
    pub fn joins(&self) -> Vec<&str> {
        match self {
            Ranking::Text(_) => vec![],
            Ranking::Similar(similarity) => similarity.join.iter().map(String::as_str).collect(),
            Ranking::Fused {
                join, similarity, ..
            } => similarity
                .join
                .iter()
                .map(String::as_str)
                .chain([join.as_str()])
                .collect(),
        }
    }
}
