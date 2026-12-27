//! The case files of `examples/cases`, each delivered whole, in pieces, in
//! its own ways and from the stored bytes alone.

use polylogue_testkit::cases::{case_dir, cases};
use polylogue_testkit::schedule::{store_child, store_children_run_as};

#[test]
fn every_case_file_gives_its_facts() {
    store_children_run_as(&["--exact", "cases::case_store_child", "--ignored"]);
    let cases = cases(&case_dir()).unwrap_or_else(|errors| panic!("{}", errors.join("\n")));
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|case| case.run().err().map(|failure| failure.to_string()))
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
#[ignore = "the process a case kills"]
fn case_store_child() {
    store_child();
}
