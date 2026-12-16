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
