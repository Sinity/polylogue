use super::*;

fn newest(number: u64, formats: &[(&str, u64)], rules: &[(&str, u64)]) -> Newest {
    let own = |pairs: &[(&str, u64)]| {
        pairs
            .iter()
            .map(|(name, n)| ((*name).to_owned(), *n))
            .collect()
    };
    Newest {
        number,
        formats: own(formats),
        rules: own(rules),
    }
}

#[test]
fn numbers_json_reads_formats_and_rules() {
    let read = Newest::parse(
        24,
        r#"{"formats": {"authored": 3, "inputs": 3}, "rules": [["base", 1], ["parse", 6]]}"#,
    )
    .unwrap();
    assert_eq!(
        read,
        newest(
            24,
            &[("authored", 3), ("inputs", 3)],
            &[("base", 1), ("parse", 6)]
        )
    );
}

/// The case of a tree committed onto a newer parent: the newest snapshot
/// deleted together with the change it recorded.
#[test]
fn a_deleted_newest_snapshot_goes_back() {
    let base = newest(24, &[("inputs", 3)], &[("parse", 6)]);
    let head = newest(23, &[("inputs", 3)], &[("parse", 5)]);
    assert_eq!(
        steps_back(&base, &head),
        [
            "the newest recorded schema snapshot went from 24 to 23",
            "the rule version of index group `parse` went from 6 to 5",
        ]
    );
}

#[test]
fn a_lowered_rule_or_format_goes_back() {
    let base = newest(24, &[("authored", 3), ("vectors", 2)], &[("parse", 6)]);
    let head = newest(24, &[("authored", 2), ("vectors", 2)], &[("parse", 5)]);
    assert_eq!(
        steps_back(&base, &head),
        [
            "the format number of archive file `authored` went from 3 to 2",
            "the rule version of index group `parse` went from 6 to 5",
        ]
    );
}

/// docs/archive.md lets an old snapshot be retired, and a new release adds
/// one; neither goes back, nor does a group that is new or removed.
#[test]
fn retiring_an_old_snapshot_or_moving_forward_does_not_go_back() {
    let base = newest(24, &[("inputs", 3)], &[("parse", 6), ("live", 1)]);
    assert!(steps_back(&base, &base.clone()).is_empty());
    let forward = newest(25, &[("inputs", 4)], &[("parse", 7), ("search", 1)]);
    assert!(steps_back(&base, &forward).is_empty());
}
