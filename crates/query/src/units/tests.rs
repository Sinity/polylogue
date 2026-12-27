use super::*;

#[test]
fn each_unit_has_an_unambiguous_name_and_resolvable_relations() {
    for unit in UNITS {
        assert_eq!(Unit::from_name(unit.name), Some(unit.unit));
        for relation in unit.relations {
            assert_eq!(
                Unit::from_name(relation.target.name()),
                Some(relation.target)
            );
        }
    }
}

/// The compiler accepts a repeated name and a time that is no column; a
/// query would then read the wrong value or refuse the default order.
#[test]
fn each_unit_names_its_columns_and_relations_once_and_its_time_among_them() {
    for unit in UNITS {
        let columns: Vec<_> = unit.columns.iter().map(|column| column.name).collect();
        let relations: Vec<_> = unit.relations.iter().map(|r| r.prefix).collect();
        for names in [&columns, &relations] {
            let distinct: std::collections::BTreeSet<_> = names.iter().collect();
            assert_eq!(distinct.len(), names.len(), "{}: {names:?}", unit.name);
        }
        if let Some(time) = unit.main_time {
            assert!(columns.contains(&time), "{}: {time}", unit.name);
        }
    }
}
