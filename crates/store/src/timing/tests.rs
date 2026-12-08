use super::*;

/// Each stage's time is kept in the slot its position in `TimedStage::ALL` names.
#[test]
fn stage_slots_follow_the_stage_list() {
    for (slot, stage) in TimedStage::ALL.iter().enumerate() {
        assert_eq!(stage.index(), slot, "{}", stage.name());
    }
    assert_eq!(TimedStage::ALL.len(), NANOS.len());
}

#[test]
fn stage_seconds_keeps_its_names_and_order() {
    let names: Vec<&str> = stage_seconds()
        .into_iter()
        .map(|(stage, _)| stage.name())
        .collect();
    assert_eq!(
        names,
        [
            "read",
            "blob_catalog",
            "database",
            "store",
            "parse",
            "compose",
            "rows",
            "writer",
            "commit",
            "sync",
            "summarize",
        ]
    );
}
