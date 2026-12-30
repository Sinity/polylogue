//! The case files of `examples/cases`, each delivered whole, in pieces, in
//! its own ways and from the stored bytes alone.

use polylogue_testkit::cases::{case_dir, cases};
use polylogue_testkit::schedule::{store_child, store_children_run_as};

// Keep the full set selectable by its name. Each part discovers the same
// sorted case files at run time, so new cases need no change to the tests.
mod every_case_file_gives_its_facts {
    use super::case_part;

    #[test]
    fn first() {
        case_part(0);
    }

    #[test]
    fn second() {
        case_part(1);
    }

    #[test]
    fn third() {
        case_part(2);
    }

    #[test]
    fn fourth() {
        case_part(3);
    }
}

fn case_part(part: usize) {
    store_children_run_as(&["--exact", "cases::case_store_child", "--ignored"]);
    let cases = cases(&case_dir()).unwrap_or_else(|errors| panic!("{}", errors.join("\n")));
    let failures: Vec<String> = cases
        .iter()
        .skip(part)
        .step_by(4)
        .filter_map(|case| {
            case.run()
                .err()
                .map(|failure| format!("{}: {failure}", case.name))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// The store succeeds, but cannot possibly reach the requested occurrence.
#[test]
fn a_missed_kill_fails_the_delivery_that_requested_it() {
    use polylogue_testkit::cases::Case;
    use polylogue_testkit::schedule::{Schedule, ScheduleStep};
    store_children_run_as(&["--exact", "cases::case_store_child", "--ignored"]);
    let mut case = Case::read(&case_dir().join("interrupted-stores.toml")).unwrap();
    let mut way = Schedule::whole(&case.files);
    way.steps.push(ScheduleStep::KilledAt {
        point: "write.archive_commit",
        skip: u32::MAX,
    });
    case.ways = vec![("missed commit".into(), way)];
    let failure = case.run().expect_err("no child stopped at the commit");
    assert_eq!(failure.way, "missed commit");
    assert!(
        failure.what.contains("never reached write.archive_commit"),
        "{failure}"
    );
}

/// The case of a killed index fails when the unfinished one is served.
#[test]
fn serving_an_unfinished_index_fails_its_case() {
    use polylogue_testkit::authored::{Defect, plant};
    store_children_run_as(&["--exact", "cases::case_store_child", "--ignored"]);
    let cases = cases(&case_dir()).unwrap_or_else(|errors| panic!("{}", errors.join("\n")));
    let case = cases.iter().find(|case| case.name == "killed-new-index");
    plant(Some(Defect::ServesAnUnfinishedIndex));
    let failure = case.expect("the case").run();
    plant(None);
    let failure = failure.expect_err("the defect passes").to_string();
    for part in [
        "sessions shown at this step",
        "right: 6",
        "delivered: killed",
    ] {
        assert!(failure.contains(part), "{part}: {failure}");
    }
}

#[test]
#[ignore = "the process a case kills"]
fn case_store_child() {
    store_child();
}
