//! The shared language's parser, binder and formatter as this crate calls
//! them. Under test each call is counted on its thread, so a test can say
//! how often preparing a query reads it again. Formatting a tree parses its
//! text once inside the formatter, to check the tree has a spelling.
use query_language::ast::Query;
use query_language::bind::BoundQuery;
use query_language::catalog::Catalog;

pub(crate) fn parse(text: &str, catalog: &Catalog) -> Result<Query, query_language::Error> {
    count(|counts| counts.parses += 1);
    query_language::parse::parse_with_patterns(text, catalog, pattern)
}

// Only scalar fields can appear in an expression. A session's tool and
// path matches are shortcuts for conditions on the session's tool calls.
fn pattern(unit: &str, name: &str) -> query_language::parse::Pattern {
    use crate::{
        ColKind,
        ast::Unit,
        fields::{self, FieldId::*, Kind},
    };
    use query_language::parse::Pattern::*;
    let Some(unit) = Unit::from_name(unit) else {
        return Scalar;
    };
    let id = match name.split_once('.') {
        Some(("call" | "child", _)) => return LiteralOnly,
        Some((prefix, field)) => {
            fields::relation(unit, prefix).and_then(|u| fields::lookup(u, field))
        }
        None => fields::lookup_with_session(unit, name),
    };
    let Some(id) = id else { return Scalar };
    let field = id.declaration();
    if field.column_kind() != ColKind::Text || field.origin_values {
        return LiteralOnly;
    }
    match id {
        SessionsTool | SessionsPath if !name.contains('.') => Exists("tool_calls"),
        SessionsRepo | SessionsCwd | SessionsModel | SessionsProject | SessionsStartedIn
        | MessagesWorkedIn | MessagesStartedIn | ToolCallsMcpServer | ToolCallsCommand
        | ToolCallsPath | ToolCallsRepo | ToolCallsProject | RunsOutcome => Scalar,
        _ if field.kind == Kind::Special => LiteralOnly,
        _ => Scalar,
    }
}

pub(crate) fn bind(query: &Query, catalog: &Catalog) -> Result<BoundQuery, query_language::Error> {
    count(|counts| counts.binds += 1);
    query_language::bind::bind(query, catalog)
}

pub(crate) fn format(query: &Query, catalog: &Catalog) -> Result<String, query_language::Error> {
    count(|counts| counts.formats += 1);
    query_language::format::format_query(query, catalog)
}

pub(crate) fn render_bound(
    query: &BoundQuery,
    catalog: &Catalog,
) -> Result<String, query_language::Error> {
    count(|counts| counts.formats += 1);
    query_language::format::render_bound_query(query, catalog)
}

/// Calls made on one thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Counts {
    pub parses: u32,
    pub binds: u32,
    pub formats: u32,
}

#[cfg(test)]
std::thread_local! {
    static COUNTS: std::cell::Cell<Counts> = const {
        std::cell::Cell::new(Counts { parses: 0, binds: 0, formats: 0 })
    };
}

#[cfg(test)]
fn count(change: impl FnOnce(&mut Counts)) {
    COUNTS.with(|counts| {
        let mut now = counts.get();
        change(&mut now);
        counts.set(now);
    });
}

#[cfg(not(test))]
fn count(_: impl FnOnce(&mut Counts)) {}

/// The calls `work` makes on this thread.
#[cfg(test)]
pub(crate) fn counted<T>(work: impl FnOnce() -> T) -> (T, Counts) {
    let before = COUNTS.with(std::cell::Cell::get);
    let value = work();
    let after = COUNTS.with(std::cell::Cell::get);
    (
        value,
        Counts {
            parses: after.parses - before.parses,
            binds: after.binds - before.binds,
            formats: after.formats - before.formats,
        },
    )
}
