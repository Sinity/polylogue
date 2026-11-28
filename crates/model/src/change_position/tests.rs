use super::*;

#[test]
fn change_positions_preserve_both_counters_and_refuse_ambiguous_inputs() {
    let p = ChangePosition::parse("generation:12:3").unwrap();
    assert_eq!(p.index, 12);
    assert_eq!(p.archive, 3);
    assert_eq!(p.to_string(), "generation:12:3");
    for (text, index_instance, index, archive) in [
        ("12.3", "12.3", 12, 3),
        ("generation:12", "generation", 12, 3),
        (":1:2", "g", 1, 2),
        ("g:-1:0", "g", 1, 0),
        ("g:0:-1", "g", 0, 1),
        ("g:1:2:3", "g", 1, 2),
        ("g g:1:2", "g", 1, 2),
        ("g:9223372036854775808:0", "g", i64::MAX, 0),
    ] {
        assert_eq!(ChangePosition::parse(text), None, "{text}");
        assert_eq!(
            ChangePosition::parse(&format!("{index_instance}:{index}:{archive}")),
            Some(ChangePosition {
                index_instance: index_instance.into(),
                index,
                archive
            })
        );
    }
}
