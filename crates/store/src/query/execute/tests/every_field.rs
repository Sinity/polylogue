//! The SQL of every field rule, wherever it is written (most are
//! fragments in `polylogue_query::fields::declarations`), runs against
//! the index schema: a fragment that names a missing table or column, or
//! does not parse, fails here rather than at a caller's first query.

use super::*;
use polylogue_query::fields::{FIELDS, Kind};

#[test]
fn every_field_runs_as_a_column_on_an_empty_index() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut failed = Vec::new();
    let mut ran = 0;
    for field in FIELDS.iter().filter(|field| field.kind != Kind::Special) {
        let unit = field.unit.name();
        let mut opts = options();
        opts.fields = vec![field.name.to_owned()];
        let program = match crate::query::compile(unit, &opts) {
            Ok(program) => program,
            Err(error) => {
                failed.push(format!("{unit}.{}: {error}", field.name));
                continue;
            }
        };
        match reader.query_rows(&program) {
            Ok(rows) if rows.is_empty() => ran += 1,
            Ok(rows) => failed.push(format!(
                "{unit}.{}: {} rows on an empty index",
                field.name,
                rows.len()
            )),
            Err(error) => failed.push(format!("{unit}.{}: {error}", field.name)),
        }
    }
    assert_eq!(failed, Vec::<String>::new());
    assert!(ran > 100, "{ran} fields ran");
}
