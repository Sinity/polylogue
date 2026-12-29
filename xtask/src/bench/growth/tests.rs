use super::super::compare;
use super::*;

fn family(steps: [u64; 2], problems: &[&str]) -> Value {
    json!({"family": "sum", "size": "numbers",
        "samples": [{"size": 10, "costs": {"steps": steps[0]}, "seconds": 0.5, "answers": 1},
                    {"size": 100, "costs": {"steps": steps[1]}, "seconds": 0.7, "answers": 1}],
        "costs": [], "problems": problems, "controls": {"rejected": [{"name": "double", "why": "twice the steps"}], "accepted": []}})
}

/// The results file of a family that wrote `value`.
fn written(value: &Value) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let kept = dir.path().join("families");
    std::fs::create_dir(&kept).unwrap();
    std::fs::write(kept.join("sum.json"), value.to_string()).unwrap();
    // What a killed test leaves is no result.
    std::fs::write(kept.join("other.partial"), "{").unwrap();
    assert_eq!(collect(&kept, dir.path()).unwrap().len(), 1);
    let path = dir.path().join("sum.json");
    (dir, path)
}

#[test]
fn a_family_s_figures_compare_between_two_builds() {
    let compared = |after: &Value| {
        let (_a, before) = written(&family([20, 200], &[]));
        let (_b, after) = written(after);
        let (a, b) = (compare::load_set(&before)?, compare::load_set(&after)?);
        compare::compare(&a, &b)
    };
    let ratio = |report: &Value| {
        let text = report.to_string();
        (text.contains("steps.10"), text.contains("steps.100"))
    };
    assert_eq!(
        ratio(&compared(&family([20, 200], &[])).unwrap()),
        (true, true)
    );
    // A family that failed has no figures to compare.
    let failed = compared(&family([20, 200], &["size 100 gives 1, not 2"]));
    assert!(failed.unwrap_err().contains("ended with failed"));
}

#[test]
fn a_run_names_its_families_or_takes_all() {
    assert_eq!(selection(&[]), "test(/(^|::)growth::/)");
    assert_eq!(
        selection(&["chain".into(), "one_deep".into()]),
        "test(/(^|::)growth::/) & (test(chain) + test(one_deep))"
    );
}

/// A crate with a family that the driver does not build would be left out
/// without a word.
#[test]
fn every_crate_with_families_is_built() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("crates");
    let mut with_families: Vec<String> = std::fs::read_dir(crates)
        .unwrap()
        .filter_map(|entry| {
            let manifest =
                std::fs::read_to_string(entry.unwrap().path().join("Cargo.toml")).ok()?;
            let name = manifest.split("name = \"").nth(1)?.split('"').next()?;
            (name != "polylogue-growth" && manifest.contains("polylogue-growth"))
                .then(|| name.to_owned())
        })
        .collect();
    with_families.sort();
    let mut built: Vec<&str> = TARGETS
        .windows(2)
        .filter(|pair| pair[0] == "-p")
        .map(|pair| pair[1])
        .collect();
    built.sort_unstable();
    assert_eq!(with_families, built);
}

#[test]
fn an_empty_series_or_an_unchecked_answer_cannot_be_compared() {
    for (field, value) in [
        ("/samples", json!([])),
        ("/samples/1/size", json!(10)),
        ("/samples/0/size", Value::Null),
        ("/samples/0/seconds", Value::Null),
        ("/samples/1/costs", json!({"steps": 10, "rows": null})),
        ("/samples/0/answers", json!(0)),
        ("/samples/1/costs", json!({})),
        ("/controls/rejected", json!([])),
    ] {
        let mut incomplete = family([20, 200], &[]);
        *incomplete.pointer_mut(field).unwrap() = value;
        assert_eq!(results(&incomplete).unwrap().outcome, "failed");
    }
}
