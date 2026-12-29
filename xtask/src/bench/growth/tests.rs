use super::super::compare;
use super::*;

fn family(steps: [u64; 2], problems: &[&str]) -> Value {
    json!({"family": "sum", "size": "numbers",
        "samples": [{"size": 10, "costs": {"steps": steps[0]}, "seconds": 0.5, "answers": 1},
                    {"size": 100, "costs": {"steps": steps[1]}, "seconds": 0.7, "answers": 1}],
        "costs": [{"cost":"steps"}], "not_measured": [], "problems": problems,
        "controls": {"expected": ["double"], "rejected": [{"name": "double", "why": "twice the steps"}], "accepted": []}})
}

/// The results file of a family that wrote `value`.
fn written(value: &Value) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let kept = dir.path().join("families");
    std::fs::create_dir(&kept).unwrap();
    let mut value = value.clone();
    let executable = dir.path().join("test-binary");
    std::fs::write(&executable, b"one build").unwrap();
    value["executable"] = json!(executable);
    std::fs::write(kept.join("sum.json"), value.to_string()).unwrap();
    // What a killed test leaves is no result.
    std::fs::write(kept.join("other.partial"), "{").unwrap();
    assert_eq!(collect(&kept, dir.path(), 100).unwrap().len(), 1);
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
    let identical = compared(&family([20, 200], &[])).unwrap();
    let work = identical["figures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["kind"] == "work")
        .collect::<Vec<_>>();
    assert_eq!(work.len(), 2);
    assert!(
        work.iter()
            .all(|f| f["ratio_median"] == 1.0 && f["pairs"] == 1)
    );
    let mut changed = family([20, 200], &[]);
    changed["samples"][1]["answers"] = json!(2);
    assert!(compared(&changed).unwrap_err().contains("another sample"));
    let mut other = family([20, 200], &[]);
    other["controls"]["expected"][0] = json!("rescan");
    other["controls"]["rejected"][0]["name"] = json!("rescan");
    assert!(compared(&other).unwrap_err().contains("other conditions"));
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
        ("/samples/1/size", json!(1_000)),
        ("/samples/1/costs", json!({"other": 200})),
        ("/controls/expected", json!(["double", "lost"])),
        ("/controls/rejected/0/why", json!("")),
        ("/controls/rejected", json!([])),
    ] {
        let mut incomplete = family([20, 200], &[]);
        *incomplete.pointer_mut(field).unwrap() = value;
        assert_eq!(
            results(&incomplete, &[10, 100], &json!({"blake3":"test"}))
                .unwrap()
                .outcome,
            "failed"
        );
    }
}

#[test]
fn identical_builds_show_no_change_and_replicates_cannot_mix_builds() {
    use polylogue_growth::{Family, Growth};
    let measure = || {
        let sum = Family {
            name: "sum",
            size: "numbers",
            costs: &[("steps", Growth::Linear)],
        };
        let mut value = sum
            .measure(&[10, 100], |size, work| {
                let mut steps = 0;
                let total: u64 = work.measure(|| (1..=size).inspect(|_| steps += 1).sum());
                work.count("steps", steps);
                work.answer(&total, &(size * (size + 1) / 2));
            })
            .to_json();
        value["controls"] = family([10, 100], &[])["controls"].clone();
        let (_dir, path) = written(&value);
        super::super::results::read(&path).unwrap()
    };
    let (a, mut b): (Vec<_>, Vec<_>) = (0..6).map(|_| (measure(), measure())).unzip();
    assert_eq!(
        a[0].binary_hash,
        Some(blake3::hash(b"one build").to_hex().to_string())
    );
    let report = compare::compare(&a, &b).unwrap();
    let figures = report["figures"].as_array().unwrap();
    for name in ["steps.10", "steps.100"] {
        let work = figures.iter().find(|f| f["figure"] == name).unwrap();
        assert_eq!(work["pairs"], 6);
        assert_eq!(work["verdict"], "no difference shown");
    }
    assert!(
        figures
            .iter()
            .filter(|f| f["kind"] == "time")
            .all(|f| f["verdict"] == "time under load: not compared")
    );
    b[0].binary_hash = None;
    assert!(compare::compare(&a, &b).is_err());
    b[0].binary_hash = Some("different".into());
    assert!(compare::compare(&a, &b).is_err());
    for run in &mut b {
        run.binary_hash = Some("different".into());
    }
    compare::compare(&a, &b).unwrap();
}
