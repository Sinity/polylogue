//! The column SQL of every field rule, special fields included, wherever
//! it is written (most are fragments in
//! `polylogue_query::fields::declarations`), runs against the index
//! schema: a fragment that names a missing table or column, or does not
//! parse, fails here rather than at a caller's first query. A field with no
//! column (only a filter, such as `since` or `similar`) is refused as a
//! column by the compiler; its filter SQL is covered by the query tests,
//! not here.

use super::*;
use polylogue_query::fields::FIELDS;

#[test]
fn every_field_runs_as_a_column_on_an_empty_index() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prices = polylogue_model::Catalog::builtin_shared()
        .price_rows()
        .count();
    assert!(prices > 0);
    let mut failed = Vec::new();
    let mut ran = 0;
    for field in FIELDS.iter() {
        let unit = field.unit.name();
        let mut opts = options();
        opts.fields = vec![field.name.to_owned()];
        let program = match crate::query::compile(unit, &opts) {
            Ok(program) => program,
            Err(error) => {
                let text = error.to_string();
                // No column SQL to run: the field only filters.
                if !(text.ends_with("cannot be grouped or sorted by")
                    || text.ends_with("not a scalar field"))
                {
                    failed.push(format!("{unit}.{}: {error}", field.name));
                }
                continue;
            }
        };
        // The price catalog exists independently of captured sessions.
        let expected = match field.unit {
            polylogue_query::units::Unit::Prices => prices,
            _ => 0,
        };
        match reader.query_rows(&program) {
            Ok(rows) if rows.len() == expected => ran += 1,
            Ok(rows) => failed.push(format!(
                "{unit}.{}: {} rows on an empty index, expected {expected}",
                field.name,
                rows.len()
            )),
            Err(error) => failed.push(format!("{unit}.{}: {error}", field.name)),
        }
    }
    assert_eq!(failed, Vec::<String>::new());
    assert!(ran > 100, "{ran} fields ran");
}
