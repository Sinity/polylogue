use super::*;

#[test]
fn a_look_names_every_dimension_and_reads_back() {
    let look = Look::parse("arrange=split  lead=evidence").unwrap();
    assert_eq!(
        look.to_string(),
        "arrange=split evidence=open lead=evidence alternatives=shown strip=shown \
         density=comfortable order=oldest"
    );
    assert_eq!(Look::parse(&look.to_string()).unwrap(), look);
    assert_eq!(
        look.differs(&Look::default()).collect::<Vec<_>>(),
        [("arrange", "split"), ("lead", "evidence")]
    );
    let json = serde_json::to_value(look).unwrap();
    assert_eq!(serde_json::from_value::<Look>(json).unwrap(), look);
}

#[test]
fn an_unknown_dimension_or_level_says_what_there_is() {
    let refused = |text: &str| Look::parse(text).unwrap_err().to_string();
    assert_eq!(refused("arrange"), "\"arrange\" is not DIMENSION=LEVEL");
    assert_eq!(
        refused("colour=blue"),
        "a page has no colour to choose; it has arrange, evidence, lead, alternatives, strip, \
         density, order"
    );
    assert_eq!(
        refused("arrange=board"),
        "arrange is themes or timeline or split, not board"
    );
    assert_eq!(
        refused("lead=evidence lead=statement"),
        "lead is given twice"
    );
}

#[test]
fn every_dimension_applies_somewhere_and_has_a_choice() {
    let arrangements: Vec<&str> = DIMENSIONS[0].levels.iter().map(|(name, _)| *name).collect();
    for dimension in &DIMENSIONS {
        assert!(dimension.levels.len() > 1, "{}", dimension.name);
        assert!(!dimension.within.is_empty(), "{}", dimension.name);
        for place in dimension.within {
            assert!(
                arrangements.contains(place),
                "{} in {place}",
                dimension.name
            );
        }
    }
}
