//! Lowering a bound query to SQL over the index, and running it: paging,
//! counts, snippets, attached rows and `--why`.
pub mod compile;
pub mod continuation;
pub mod execute;
pub mod explain;
pub mod fields;
pub(crate) mod references;
pub mod time;
pub mod units;
pub mod ast {
    pub use polylogue_query::ast::*;
    /// The SQL spelling of a comparison operator.
    pub trait SqlOperator {
        fn sql(self) -> &'static str;
    }
    impl SqlOperator for Op {
        fn sql(self) -> &'static str {
            if self == Op::Ne { "<>" } else { self.symbol() }
        }
    }
}
pub use compile::{
    AttachedRowsPlan, ColKind, Column, ColumnReference, Definition, DerivedRows, IdCheck,
    KeyedRows, Measure, OrderKey, PageColumns, Param, Program, RANK_FUSION_OFFSET, RowKind,
    SavedQuery, SavedResultSource, SemanticMatch, Shape, SnippetTerms, Statements, WhyClause,
    compile, lower, lower_bound,
};
pub use polylogue_query::{Options, QueryError, catalog, parse};
