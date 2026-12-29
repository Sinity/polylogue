use super::*;
use crate::bench::results::{Figures, Results};
use std::path::PathBuf;

/// A profiled run's results file and its directory with these stacks.
fn profiled(out: &Path, run: &str, sample: &str, files: &[(&str, &str)]) -> PathBuf {
    let results = Results {
        workload: "cold",
        run: run.into(),
        binary: json!({}),
        sample: json!({"manifest_hash": sample}),
        conditions: json!({"wrapper": "perf-record"}),
        outcome: "completed".into(),
        quiet: None,
        figures: Figures::default(),
        detail: json!({}),
    };
    results.write(out).unwrap();
    let dir = out.join(run);
    fs::create_dir(&dir).unwrap();
    for (name, stacks) in files {
        fs::write(dir.join(name), stacks).unwrap();
    }
    dir
}

const BEFORE: [(&str, &str); 3] = [
    (
        "perf.folded-0",
        "parse;std::thread::main;polylogue_sources::read::h0123456789abcdef 400\n",
    ),
    (
        "perf.blocked-0",
        "parse;polylogue_engine::pool::next;schedule 1000\n",
    ),
    ("heap.peak-0", "process;main;polylogue_store::open 5000\n"),
];

#[test]
fn a_wait_added_to_the_second_build_leads_its_blocked_time() {
    let out = tempfile::tempdir().unwrap();
    let before = profiled(out.path(), "cold-1", "s", &BEFORE);
    let after = profiled(
        out.path(),
        "cold-2",
        "s",
        &[
            // The same function under another build's hash, over two daemons.
            (
                "perf.folded-0",
                "parse;std::thread::main;polylogue_sources::read::hfedcba9876543210 250\n",
            ),
            (
                "perf.folded-1",
                "parse;std::thread::main;polylogue_sources::read::hfedcba9876543210 150\n",
            ),
            (
                "perf.blocked-0",
                "parse;polylogue_engine::pool::next;schedule 1000\nparse;polylogue_sources::read;planted;schedule 90000\n",
            ),
        ],
    );
    let report = run(&before, &after, 20).unwrap();
    let cpu = &report["measures"]["cpu"];
    assert_eq!((&cpu["more"], &cpu["less"]), (&json!([]), &json!([])));
    let more = report["measures"]["blocked"]["more"].as_array().unwrap();
    let names: Vec<_> = more
        .iter()
        .map(|row| row["frame"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["schedule", "planted", "polylogue_sources::read"]);
    assert_eq!(more[1]["difference"], 90_000);
    assert_eq!(more[0]["own_after"], 91_000);
    assert_eq!(
        report["measures"]["blocked"]["thread_kinds"]["parse"],
        json!({"before": 1_000, "after": 91_000})
    );
    assert_eq!(report["in_one_run_only"], json!(["heap_at_peak"]));
}

#[test]
fn runs_without_symbols_or_of_other_work_are_refused() {
    let out = tempfile::tempdir().unwrap();
    let before = profiled(out.path(), "cold-1", "s", &BEFORE);
    let other = profiled(out.path(), "cold-2", "another", &BEFORE);
    assert!(run(&before, &other, 20).unwrap_err().contains("sample"));
    let nameless = profiled(
        out.path(),
        "cold-3",
        "s",
        &[("perf.folded-0", "parse;[unknown];[unknown] 400\n")],
    );
    assert!(run(&before, &nameless, 20).unwrap_err().contains("symbols"));
    let empty = profiled(out.path(), "cold-4", "s", &[]);
    assert!(run(&empty, &empty, 20).is_err());
}
