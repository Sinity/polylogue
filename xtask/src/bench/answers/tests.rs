use super::super::{compare, results};
use polylogue_testkit::{ClaudeHome, claude_assistant, claude_user, schedule::store_pass};
use serde_json::json;
use std::path::Path;

/// A finished run over the lines each pass found.
fn run(out: &Path, name: &str, passes: &[&[(&str, String)]]) {
    let home = ClaudeHome::new();
    for pass in passes {
        for (file, line) in *pass {
            home.append(file, line);
        }
        let (mut engine, _lock) = home.engine(1 << 20);
        store_pass(&mut engine);
    }
    let answers = super::write(&home.index_db(), &out.join(format!("{name}.answers"))).unwrap();
    results::begin(out, name).unwrap();
    results(name, "completed", answers).write(out).unwrap();
}

fn results(name: &str, outcome: &str, answers: serde_json::Value) -> results::Results {
    results::Results {
        workload: "cold",
        run: name.into(),
        binary: json!({}),
        sample: json!({}),
        conditions: json!({}),
        outcome: outcome.into(),
        quiet: None,
        figures: results::Figures::default(),
        detail: json!({"answers": answers}),
    }
}

#[test]
fn runs_agree_however_the_files_arrived_and_a_lost_or_changed_one_is_named() {
    let out = tempfile::tempdir().unwrap();
    let (one, two) = ("one.jsonl", "two.jsonl");
    let ask = || (one, claude_user("a1", "one", "why is the build slow"));
    let reply = || (one, claude_assistant("a2", "one", "the linker runs twice"));
    let other = |text| (two, claude_user("b1", "two", text));
    run(out.path(), "whole", &[&[ask(), reply(), other("fix it")]]);
    run(
        out.path(),
        "grown",
        &[&[other("fix it")], &[ask()], &[reply()]],
    );
    run(out.path(), "lost", &[&[ask(), reply()]]);
    run(
        out.path(),
        "changed",
        &[&[ask(), reply(), other("fix this")]],
    );
    let same = |names: &[&str]| {
        let runs: Vec<_> = names
            .iter()
            .map(|name| results::read(&out.path().join(format!("{name}.json"))).unwrap())
            .collect();
        super::same(&runs)
    };
    assert_eq!(same(&["whole", "grown"]).unwrap()["sessions"], 2);
    let lost = same(&["whole", "grown", "lost"]).unwrap_err();
    assert!(lost.contains("claude-code:two is missing"), "{lost}");
    let changed = same(&["whole", "changed"]).unwrap_err();
    assert!(changed.contains("claude-code:two differs"), "{changed}");
    assert!(same(&["whole"]).is_err());
}

/// A run ended by a signal has no results file. Its directory must not read
/// as the runs that did end.
#[test]
fn a_run_that_did_not_end_is_no_result() {
    let out = tempfile::tempdir().unwrap();
    results("done", "completed", json!(null))
        .write(out.path())
        .unwrap();
    assert_eq!(compare::load_set(out.path()).unwrap().len(), 1);
    results::begin(out.path(), "killed").unwrap();
    let error = compare::load_set(out.path()).unwrap_err();
    assert!(
        error.contains("killed.unfinished is a run without a result"),
        "{error}"
    );
    // One that ended before its work was done says so in its file.
    results("killed", "timeout", json!(null))
        .write(out.path())
        .unwrap();
    let runs = compare::load_set(out.path()).unwrap();
    assert!(compare::compare(&runs[..1], &runs[1..]).is_err());
    assert!(super::same(&runs).unwrap_err().contains("ended with"));
}
