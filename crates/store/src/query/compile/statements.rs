//! The statements that read one answer (docs/query.md: Paging). A unit's
//! own rows are read key first: the selection's keys and order values,
//! paged by key, then only the page's rows. A derived relation (stages,
//! matches, a measure) is read whole in its order. Either is counted
//! without its order, and its members are its keys without presentation.

use super::OrderKey;
use crate::query::units::PAGE_KEYS;
use serde::Serialize;
use serde::ser::SerializeMap;

/// The statements of one prepared selection. Every answer selects, counts
/// and pages its rows from `selected`; only a unit's own rows are read key
/// first, in which case `hydration` reads the page's rows by key and the
/// search and similarity drivers can supply those keys instead.
#[derive(Debug, Clone, PartialEq)]
pub struct Statements {
    /// With `hydration`: `_pk`, `_rank` when ranked, `_near` and the order
    /// columns of every selected row, unordered. Without it: every row with
    /// its columns, in the answer's order.
    pub selected: String,
    /// The count of selected rows and of those without a similarity, when a
    /// statement cheaper than counting `selected` gives them.
    pub count: Option<String>,
    /// The selected `_pk` and `_near`, when a statement without the
    /// presentation work gives them. Unordered membership is sufficient
    /// until a window cuts the keys.
    pub members: Option<String>,
    /// The row columns read from the unit's rows, without the condition
    /// that names which: [`Statements::hydrate`] adds it.
    pub hydration: Option<String>,
    /// Text-selection alternatives before row hydration.
    pub search: Option<TextSearch>,
    /// The best texts by similarity can drive the page instead.
    pub similar: Option<Box<SimilarSearch>>,
    /// Conditions an index names the rows of. `selected` reads the rows in
    /// their order and tests these, which suits a page of common ones.
    pub candidates: Vec<Candidates>,
}

/// A bounded probe can choose a different source of the same ordered keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidates {
    pub named: String,
    pub(super) source: CandidateSource,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum CandidateSource {
    /// Each top-level conjunct can narrow the same selection. Share its
    /// exact tests even when many fields have postings.
    Calls(std::sync::Arc<str>),
    /// Matching physical sessions have already been merged into roots.
    Roots(String),
}

impl Candidates {
    pub fn keys(&self, order: &[OrderKey], window: Option<super::RowWindow>) -> String {
        let keys = match &self.source {
            CandidateSource::Calls(source) => {
                format!("SELECT * FROM ({source}) WHERE _pk IN ({})", self.named)
            }
            CandidateSource::Roots(source) => source.clone(),
        };
        match window {
            Some(window) => window.cut(&keys, order),
            None => keys,
        }
    }
}

// The explanation keeps the shape it has always shown: a keyed answer's
// keys and rows, or a derived relation's rows.
impl Serialize for Statements {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match &self.hydration {
            Some(rows) => {
                map.serialize_entry("kind", "keyed")?;
                map.serialize_entry("keys", &self.selected)?;
                map.serialize_entry("rows", &rows.replace(PAGE_KEYS, ":page"))?;
                map.serialize_entry("count", &self.count)?;
                if let Some(members) = &self.members {
                    map.serialize_entry("members", members)?;
                }
                if let Some(search) = &self.search {
                    map.serialize_entry("search", search)?;
                }
                if let Some(similar) = &self.similar {
                    map.serialize_entry("similar", similar)?;
                }
            }
            None => {
                map.serialize_entry("kind", "derived")?;
                map.serialize_entry("rows", &self.selected)?;
                map.serialize_entry("count", &self.count)?;
                map.serialize_entry("members", &self.members)?;
            }
        }
        map.end()
    }
}

/// The statements a `similar:` ranking is read by from its best texts
/// (docs/search.md: Semantic ranking). Both bind, after the query's
/// parameters, a JSON array of text IDs; `by_texts` then binds the negated upper
/// bound on the similarity of every text left out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimilarSearch {
    /// The keys of selected rows holding one of the texts, in the keys'
    /// order, each with the bound `_next_rank`.
    pub by_texts: String,
    /// The texts among them that selected rows hold.
    pub selected_texts: String,
    /// The selected rows, unranked, to tell how many there are.
    pub selected: String,
    /// The keys of the selected rows without a vector, which follow every
    /// ranked row, in the keys' order; nothing is scored.
    pub unranked: String,
}

/// The other statements a ranked text search can be read by
/// (docs/search.md: The search leg). Each selects the same rows as
/// [`Statements::selected`] in the same order; the store picks one by the size
/// of the hit set. Every statement is complete as built: its inputs are
/// bound after the query's parameters, never written into them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextSearch {
    pub index: polylogue_query::search::SnippetIndex,
    /// The match expression, for the planning probe.
    pub expression: String,
    /// The index drives: the keys of rows reached by the best-ranked
    /// indexed texts, how many bound after the query's parameters.
    pub by_index: String,
    /// Whether more hits follow that many.
    pub more: String,
    /// The non-text scope can drive instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<ScopedSearch>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScopedSearch {
    /// Streams what the scope is read by, for the bounded planning probe:
    /// blocks of tool output, or the sessions or messages of prose.
    pub units: String,
    /// The scope drives: the keys of rows reached through those.
    pub by_scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent: Option<RecentSearch>,
}

/// Recency drives: candidate rows newest first, tested batch by batch.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RecentSearch {
    /// Keys of the scope rows and their final order values.
    pub candidates: String,
    /// The keys among one batch of candidates, bound as a JSON array of
    /// row keys after the query's parameters.
    pub batch: String,
}

/// What a page statement reads of each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageColumns {
    /// Every column: the keys of a keyed answer, the rows of a derived one.
    All,
    /// The order values alone, so ordering sorts no row bodies.
    Order,
}

impl Statements {
    /// A derived relation, read whole in its order.
    pub fn derived(selected: String, count: Option<String>, members: Option<String>) -> Self {
        Self {
            selected,
            count,
            members,
            hydration: None,
            search: None,
            similar: None,
            candidates: vec![],
        }
    }

    /// `count(*)` and the count of rows without a similarity.
    pub fn count(&self, counts_near: bool) -> String {
        match &self.count {
            Some(count) => count.clone(),
            None => format!(
                "SELECT count(*), {} FROM ({})",
                if counts_near {
                    "count(*) FILTER (WHERE _near IS NULL)"
                } else {
                    "0"
                },
                self.selected
            ),
        }
    }

    /// The selected rows' `_pk` and `_near` (similarity), unordered.
    pub fn members(&self, counts_near: bool) -> String {
        let near = if counts_near { "_near" } else { "1" };
        match &self.members {
            Some(members) => members.clone(),
            None => format!("SELECT _pk, {near} AS _near FROM ({})", self.selected),
        }
    }

    /// One page in `order`, `reverse`d or not. With `after`, it holds the
    /// rows that sort after a row whose order values are bound after the
    /// query's `params` parameters, one per key, and `after` says whether
    /// that row is in the second part of a partitioned order
    /// ([`OrderKey::partition`]); the page size is bound last. A keyed answer
    /// pages its keys, which [`Statements::hydrate`] turns into rows.
    pub fn page(
        &self,
        order: &[OrderKey],
        params: usize,
        after: Option<bool>,
        reverse: bool,
        columns: PageColumns,
    ) -> String {
        if self.hydration.is_some() {
            return page_of(&self.selected, order, params, after, reverse, columns);
        }
        // A derived relation is computed whole, so reading it as two parts
        // would compute it twice; it is sorted as one.
        let order: Vec<OrderKey> = order
            .iter()
            .map(|key| OrderKey {
                partition: false,
                ..key.clone()
            })
            .collect();
        page_of(&self.selected, &order, params, after, reverse, columns)
    }

    /// The row columns of the keys bound as one JSON array after the
    /// query's `params` parameters; `None` for a derived relation, whose
    /// page holds its rows.
    // Drive from the page keys. With IN, ANALYZE can choose to scan an
    // entire unit table even though only a few rows need hydration.
    pub fn hydrate(&self, params: usize) -> Option<String> {
        self.hydration.as_ref().map(|rows| {
            let keys = format!("?{}", params + 1);
            format!(
                "SELECT found.* FROM json_each({keys}) selected CROSS JOIN ({}) found ON found._pk=selected.value",
                rows.replace(PAGE_KEYS, &keys)
            )
        })
    }

    /// The one derived row at the order values bound after the query's
    /// `params` parameters. Reading a derived relation backwards sorts its
    /// order values alone and reads each row at its own, so no row before
    /// the last one visited is decoded.
    pub fn row_at(&self, order: &[OrderKey], params: usize) -> Option<String> {
        if self.hydration.is_some() {
            return None;
        }
        let predicate = order
            .iter()
            .enumerate()
            .map(|(i, key)| format!("\"{}\" IS {}", key.column, key.bound(params + i + 1)))
            .collect::<Vec<_>>()
            .join(" AND ");
        Some(format!(
            "SELECT * FROM ({}) WHERE {predicate} LIMIT 1",
            self.selected
        ))
    }
}

impl super::RowWindow {
    fn cut(self, source: &str, order: &[OrderKey]) -> String {
        // The rows up to the window's end, then those after its start.
        let through = self.count.map(|count| count.saturating_add(self.offset));
        let head = match through {
            Some(through) => first_rows(source, order, through),
            None => source.to_owned(),
        };
        if self.offset == 0 {
            return head;
        }
        let mut rest = format!("SELECT * FROM ({head})");
        if !order.is_empty() {
            rest.push_str(" ORDER BY ");
            rest.push_str(&super::order_by(order));
        }
        rest.push_str(&format!(
            " LIMIT {} OFFSET {}",
            self.count.unwrap_or(-1),
            self.offset
        ));
        rest
    }
}

impl super::Relation {
    pub(super) fn cut(&mut self, window: super::RowWindow) {
        match &mut self.rows {
            super::RowSql::Keyed(keyed) if self.counts_near && !self.near_last => {
                // Rows without a similarity may stand anywhere in this
                // order, so the cut's own rows are counted.
                keyed.selected = window.cut(&keyed.selected, &self.order);
                keyed.members = None;
                keyed.count = Some(format!(
                    "SELECT count(*), count(*) FILTER (WHERE _near IS NULL) FROM ({})",
                    keyed.selected
                ));
                self.window = Some(window);
            }
            super::RowSql::Keyed(keyed) => {
                keyed.selected = window.cut(&keyed.selected, &self.order);
                keyed.members = None;
                // The cut holds the selection's rows from its offset on, so
                // its count follows from the selection's, which ranks
                // nothing; rows without a similarity, ordered after every
                // ranked row, are those of the cut past the ranked ones.
                let offset = window.offset;
                let end = match window.count {
                    Some(count) => format!("min(c, {})", offset.saturating_add(count)),
                    None => "c".to_owned(),
                };
                keyed.count = Some(format!(
                    "WITH whole(c, w) AS ({}) SELECT max(0, {end} - {offset}), \
                     max(0, {end} - max({offset}, c - w)) FROM whole",
                    keyed.count.as_deref().expect("a keyed answer has a count")
                ));
                self.window = Some(window);
            }
            super::RowSql::Derived(rows) => {
                *rows = window.cut(rows, &self.order);
                self.count = None;
                self.members = None;
            }
            super::RowSql::Step(_) => unreachable!("the native prefix is cut before stages"),
        }
    }
}

/// One page of `source` in `order`, `reverse`d or not. With `after`, it
/// holds the rows that sort after a row whose order values are bound after
/// the source's `params` parameters, one per key, and `after` says whether
/// that row is in the second part of a partitioned order; the page size is
/// bound last.
///
/// An order led by a partition (`t IS NULL, t, ...`) is read as two ordered
/// parts, the rows with a value and then those without, each in the order
/// of the keys after the partition, so an index on `(t, ...)` serves both
/// and a time bound or a continuation seeks in it.
pub fn page_of(
    source: &str,
    order: &[OrderKey],
    params: usize,
    after: Option<bool>,
    reverse: bool,
    columns: PageColumns,
) -> String {
    let limit = if after.is_some() {
        params + order.len() + 1
    } else {
        params + 1
    };
    page_with(
        source,
        order,
        params,
        after,
        reverse,
        columns,
        &format!("?{limit}"),
    )
}

/// The first `count` rows of `source` in `order`, read as a page is: an
/// order led by a partition stays two index-ordered parts, so the rows
/// past the count are never read.
pub(super) fn first_rows(source: &str, order: &[OrderKey], count: i64) -> String {
    page_with(
        source,
        order,
        0,
        None,
        false,
        PageColumns::All,
        &count.to_string(),
    )
}

/// [`page_of`] with its row limit as the SQL expression `limit`.
fn page_with(
    source: &str,
    order: &[OrderKey],
    params: usize,
    after: Option<bool>,
    reverse: bool,
    columns: PageColumns,
    limit: &str,
) -> String {
    let select_list = match columns {
        PageColumns::All => "*".to_owned(),
        PageColumns::Order => order
            .iter()
            .map(|key| format!("\"{}\"", key.column))
            .collect::<Vec<_>>()
            .join(", "),
    };
    if order.len() >= 2 && order[0].partition {
        let value = &order[1];
        // The part without a value sorts second in ascending order.
        let mut parts = [false, true];
        if order[0].descending ^ reverse {
            parts.reverse();
        }
        let start = after.map_or(0, |second| usize::from(second == parts[1]));
        let arms: Vec<String> = parts[start..]
            .iter()
            .enumerate()
            .map(|(n, &without)| {
                // Rows without a value order by the keys after it.
                let (keys, first) = if without {
                    (&order[2..], 2)
                } else {
                    (&order[1..], 1)
                };
                let mut condition = format!(
                    "\"{}\" IS {}NULL",
                    value.column,
                    if without { "" } else { "NOT " }
                );
                if n == 0 && after.is_some() && !keys.is_empty() {
                    condition.push_str(" AND ");
                    if !without {
                        // The value is never NULL here, so the first key's
                        // bound is a range the index seeks.
                        let op = if value.descending ^ reverse {
                            "<="
                        } else {
                            ">="
                        };
                        condition.push_str(&format!(
                            "\"{}\" {op} {} AND ",
                            value.column,
                            value.bound(params + 2)
                        ));
                    }
                    condition.push_str(&format!(
                        "({})",
                        after_condition(keys, params + first, reverse)
                    ));
                }
                let mut arm = format!("SELECT {select_list} FROM ({source}) WHERE {condition}");
                if !keys.is_empty() {
                    arm.push_str(" ORDER BY ");
                    arm.push_str(&super::order_by_in_direction(keys, reverse));
                }
                format!("SELECT * FROM ({arm} LIMIT {limit})")
            })
            .collect();
        return format!("SELECT * FROM ({}) LIMIT {limit}", arms.join(" UNION ALL "));
    }
    let mut sql = format!("SELECT {select_list} FROM ({source})");
    if after.is_some() && !order.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&after_condition(order, params, reverse));
    }
    if !order.is_empty() {
        sql.push_str(" ORDER BY ");
        sql.push_str(&super::order_by_in_direction(order, reverse));
    }
    sql.push_str(&format!(" LIMIT {limit}"));
    sql
}

/// Rows after the key values bound from `?{params+1}`: equal on every
/// earlier key and after on this one, for some key. Reversing the order
/// reverses NULL placement together with each value comparison.
fn after_condition(order: &[OrderKey], params: usize, reverse: bool) -> String {
    let mut any = vec![];
    for (i, key) in order.iter().enumerate() {
        let mut all: Vec<String> = order[..i]
            .iter()
            .enumerate()
            .map(|(j, k)| format!("\"{}\" IS {}", k.column, k.bound(params + j + 1)))
            .collect();
        let (column, value) = (format!("\"{}\"", key.column), key.bound(params + i + 1));
        all.push(if key.not_null {
            let op = if key.descending ^ reverse { "<" } else { ">" };
            format!("{column} {op} {value}")
        } else if key.descending ^ reverse {
            format!("({column} < {value} OR ({column} IS NULL AND {value} IS NOT NULL))")
        } else {
            format!("({column} > {value} OR ({value} IS NULL AND {column} IS NOT NULL))")
        });
        any.push(format!("({})", all.join(" AND ")));
    }
    any.join(" OR ")
}
