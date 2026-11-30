use super::*;
use query_language::ast::{Source, SourceColumns};

#[test]
fn explanation_uses_the_same_closed_saved_binding_as_lowering() {
    let options = Options {
        random_seed: Some(7),
        saved: {
            let mut bindings = polylogue_query::Bindings::default();
            let plan = polylogue_query::plan::prepare(
                "sessions | group by origin | count",
                &bindings,
                |_| Ok(()),
            )
            .unwrap();
            bindings
                .add_saved("daily", &plan, "revision", "family")
                .unwrap();
            bindings.saved
        },
        ..crate::fixture::options::query_options("2026-10-29T12:00:00Z", "Etc/UTC", 0, &["test"])
    };
    let explanation = query("query:daily | where count > 1", &options).unwrap();
    assert!(matches!(
        &explanation.parsed.source,
        Source::Saved {
            name,
            output: SourceColumns::Known,
            ..
        } if name == "daily"
    ));
    assert_eq!(explanation.units, [ast::Unit::Sessions]);
    assert_eq!(explanation.program.unit, ast::Unit::Sessions);
    assert_eq!(explanation.program.shape, crate::query::Shape::Groups);
}
