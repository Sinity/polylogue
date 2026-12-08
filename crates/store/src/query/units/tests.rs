use super::*;
use crate::query::fields::{FieldId, rule};

#[test]
fn units_in_a_session_relate_to_it() {
    for unit in Unit::all().filter(|unit| fields::has_session(*unit)) {
        let r = spec(unit).relation("session").expect("session relation");
        assert_eq!(r.target, Unit::Sessions, "{unit:?}");
    }
}

#[test]
fn sessionless_units_keep_explicit_association_or_independence() {
    for unit in Unit::all().filter(|unit| {
        !fields::has_session(*unit)
            && !matches!(
                unit,
                Unit::Sessions
                    | Unit::Documents
                    | Unit::Alternates
                    | Unit::Queries
                    | Unit::Runs
                    | Unit::Results
                    | Unit::ImportJobs
                    | Unit::ChatActions
                    | Unit::Pages
                    | Unit::Slots
                    | Unit::Links
            )
    }) {
        assert!(spec(unit).session_scope.is_some(), "{unit:?}");
    }
    let documents = spec(Unit::Documents);
    assert!(!fields::has_session(Unit::Documents));
    assert!(documents.session_scope.is_none());
    assert!(polylogue_query::defaults::declared(Unit::Documents).is_empty());
    assert!(documents.relations.is_empty());
}

#[test]
fn templates_name_only_known_aliases() {
    let a = Aliases::plain();
    for unit in Unit::all() {
        let s = spec(unit);
        for t in [s.key, s.time, s.session_pk]
            .into_iter()
            .chain(s.identity.iter().copied())
            .chain(s.since)
            .chain(s.until)
        {
            let x = a.expand(t).replace("{v}", "0");
            assert!(!x.contains('{'), "{unit:?}: {t}");
        }
        assert!(!s.from(&a).contains('{'), "{unit:?} from");
        for (name, e, _) in s.columns {
            assert!(!e.render(&a, 0).contains('{'), "{unit:?}.{name}");
        }
    }
    for &id in FieldId::ALL {
        if let Some(x) = rule(id).expr(&a, 0) {
            assert!(!x.contains('{'), "{id:?}");
        }
    }
}

#[test]
fn the_grammar_names_every_unit() {
    for u in Unit::all() {
        let name = u.name();
        let q = crate::query::parse(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            matches!(q.source, crate::query::ast::Source::Unit { ref unit, .. } if unit == name),
            "{name} parses as {:?}",
            q.source
        );
        // `exists UNIT(…)` names the row units by their one name.
        if !matches!(u, Unit::Sessions | Unit::Feed) {
            let text = format!("exists {name}(x)");
            crate::query::parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
        }
    }
}

#[test]
fn identities_never_use_the_row_key() {
    for unit in Unit::all() {
        let s = spec(unit);
        for term in s.identity {
            assert!(!term.contains(".pk"), "{unit:?}: {term}");
            assert_ne!(*term, s.key, "{unit:?}");
        }
    }
}

/// The published catalog describes the rows the store returns: the same
/// columns, in the same order, of the same kinds.
#[test]
fn published_unit_columns_are_the_columns_the_store_returns() {
    for unit in Unit::all() {
        let published: Vec<_> = polylogue_query::units::spec(unit)
            .columns
            .iter()
            .map(|column| (column.name, column.kind))
            .collect();
        let returned: Vec<_> = crate::query::units::spec(unit)
            .columns
            .iter()
            .map(|(name, _, kind)| (*name, *kind))
            .collect();
        assert_eq!(published, returned, "{unit:?}");
    }
}

/// The query crate publishes each unit's identity as column names; the
/// store's identity starts with the SQL of those same columns, in the same
/// order. Terms after them are the store's own: they keep the order total
/// among rows the published identity cannot tell apart and are never
/// published. Only session links have any: two links with the same parent,
/// child, kind and reason differ by their branch point and spawning call.
#[test]
fn the_published_identity_is_the_leading_part_of_the_stores() {
    for unit in Unit::all() {
        let published = polylogue_query::units::spec(unit).identity;
        let store = crate::query::units::spec(unit);
        assert!(
            published.len() <= store.identity.len(),
            "{unit:?}: published {published:?}, stored {:?}",
            store.identity
        );
        for (position, name) in published.iter().enumerate() {
            // A published term need not be a column (a tool call's `idx`).
            let Some(column) = store.columns.iter().find(|(column, _, _)| column == name) else {
                continue;
            };
            // The column shows the stored term, possibly as a reference
            // (`'query:'||{r}.hash` for the term `{r}.hash`).
            if let Expr::Template(template) = column.1 {
                let term = store.identity[position];
                assert!(
                    template.contains(term) || term.contains(template),
                    "{unit:?}: identity term {position} ({name}): column {template}, term {}",
                    store.identity[position]
                );
            }
        }
        let own: &[&str] = if unit == Unit::SessionLinks {
            &["{r}.branch_point", "{r}.spawning_call"]
        } else {
            &[]
        };
        assert_eq!(&store.identity[published.len()..], own, "{unit:?}");
    }
}
