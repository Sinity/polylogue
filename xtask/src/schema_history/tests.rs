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

#[test]
fn a_staging_batch_checks_intermediate_schema_transitions() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path();
    git(root, &["init", "-q"]).unwrap();
    let commit = |rule, author| {
        let snapshot = root.join(SNAPSHOTS).join("1");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(
            snapshot.join("numbers.json"),
            format!(r#"{{"formats": {{}}, "rules": [["parse", {rule}]]}}"#),
        )
        .unwrap();
        git(root, &["add", "."]).unwrap();
        git(
            root,
            &[
                "-c",
                "user.name=Example",
                "-c",
                "user.email=example@example.invalid",
                "commit",
                "--no-gpg-sign",
                "--author",
                author,
                "-qm",
                "record parse rule",
            ],
        )
        .unwrap();
        git(root, &["rev-parse", "HEAD"]).unwrap().trim().to_owned()
    };
    let base = commit(1, "Example <example@example.invalid>");
    let queue = format!("Landing queue <{QUEUE_AUTHOR}>");
    let raised = commit(3, &queue);
    check_staging(root).unwrap();

    let lowered = commit(2, &queue);
    let final_head = commit(4, &queue);
    check_transition(root, &base, &final_head).unwrap();
    let error = check_staging(root).unwrap_err();
    assert!(error.contains(&lowered), "{error}");
    assert!(error.contains(&raised), "{error}");
}
