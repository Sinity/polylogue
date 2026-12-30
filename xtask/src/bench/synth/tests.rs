use super::*;
use crate::bench::sample::Sample;
use polylogue_testkit::{Morrow, MorrowSet};
use serde_json::Value;

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bench/synth/census.json")
}

fn fixture() -> Census {
    Census::read(&fixture_path()).expect("the fixture census").0
}

fn args(census: &Path, out: &Path, sessions: u64, seed: u64) -> SynthArgs {
    SynthArgs {
        census: census.to_owned(),
        scale: None,
        sessions: Some(sessions),
        seed,
        out: out.to_owned(),
        name: Some("population".into()),
        keep_largest: false,
        max_bytes: 1 << 30,
    }
}

fn generate(dir: &Path, sessions: u64, seed: u64) -> Value {
    run(&args(&fixture_path(), dir, sessions, seed)).expect("generate a population");
    let manifest = dir.join("population/manifest.json");
    serde_json::from_slice(&fs::read(manifest).expect("the manifest")).expect("JSON")
}

fn per_origin(plan: &Plan) -> BTreeMap<Origin, (u64, u64)> {
    let mut totals = BTreeMap::new();
    for component in &plan.components {
        for s in &component.sessions {
            let t: &mut (u64, u64) = totals.entry(component.origin).or_default();
            t.0 += 1;
            t.1 += s.messages;
        }
    }
    totals
}

#[test]
fn synth_one_seed_writes_the_same_population_and_another_differs() {
    let dir = tempfile::tempdir().unwrap();
    let a = generate(&dir.path().join("a"), 24, 7);
    let b = generate(&dir.path().join("b"), 24, 7);
    let c = generate(&dir.path().join("c"), 24, 8);
    assert_eq!(a["manifest_hash"], b["manifest_hash"]);
    assert_eq!(a["entries"], b["entries"]);
    assert_ne!(a["manifest_hash"], c["manifest_hash"]);
}

#[test]
fn synth_session_and_message_totals_follow_the_requested_size() {
    let census = fixture();
    let small = per_origin(&plan(&census, 4_000, 3, false));
    let large = per_origin(&plan(&census, 16_000, 3, false));
    for origin in Origin::ALL {
        let share = census.origin(origin).sessions;
        if share == 0 {
            assert!(!small.contains_key(&origin) && !large.contains_key(&origin));
            continue;
        }
        // Each origin keeps its share of the census's 2,000 sessions.
        assert_eq!(small[&origin].0, share * 2, "{origin:?} at 4,000");
        assert_eq!(large[&origin].0, share * 8, "{origin:?} at 16,000");
        let ratio = large[&origin].1 as f64 / small[&origin].1 as f64;
        assert!(
            (3.0..5.4).contains(&ratio),
            "{origin:?}: four times the sessions hold {ratio:.2} times the messages"
        );
    }
}

#[test]
fn synth_drawn_quantiles_match_the_census_tables() {
    let census = fixture();
    let plan = plan(&census, 40_000, 11, false);
    for (origin, name, value) in [
        (
            Origin::ClaudeCode,
            "session.messages",
            (|s: &Session| s.messages) as fn(&Session) -> u64,
        ),
        (Origin::ClaudeCode, "session.text_bytes", |s| s.text_bytes),
        (Origin::Codex, "session.messages", |s| s.messages),
        (Origin::ChatGpt, "session.text_bytes", |s| s.text_bytes),
    ] {
        let table = census.distribution(origin.name(), name).unwrap();
        let drawn: Vec<u64> = plan
            .components
            .iter()
            .filter(|c| c.origin == origin)
            .flat_map(|c| c.sessions.iter().map(value))
            .collect();
        let n = drawn.len() as f64;
        for p in [0.25, 0.5, 0.75, 0.9, 0.99] {
            // The share of draws below and at the census's value brackets
            // p, within four binomial standard errors.
            let value = table.count_at(p);
            let below = drawn.iter().filter(|v| **v < value).count() as f64 / n;
            let at_most = drawn.iter().filter(|v| **v <= value).count() as f64 / n;
            let tolerance = 4.0 * (p * (1.0 - p) / n).sqrt() + 0.002;
            assert!(
                below - tolerance <= p && p <= at_most + tolerance,
                "{origin:?} {name}: {below:.4}..{at_most:.4} of draws at or below the census's {value} at {p}"
            );
        }
    }
    // Pinned to the top, the largest session reaches the census's largest.
    let largest = super::plan(&census, 100, 11, true);
    let longest = largest
        .components
        .iter()
        .flat_map(|c| &c.sessions)
        .map(|s| s.messages)
        .max();
    assert_eq!(longest, Some(8_000));
}

/// The engine reads the generated home and export: every session the
/// manifest says was written is in the index, of its kind, with no
/// errors, and the sample loads as a workload loads it.
#[test]
fn synth_population_reads_through_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = generate(dir.path(), 40, 5);
    let sample = Sample::load(&dir.path().join("population")).expect("load the sample");
    assert_eq!(sample.exports.len(), 1);
    let archive = Morrow {
        home: dir.path().join("population/home"),
        root: dir.path().join("archive"),
        dir,
        set: MorrowSet::Live,
    };
    let (mut engine, _lock) = archive.engine();
    let pass = engine.run_until_idle().expect("a pass");
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let export = sample.dir.join(&sample.exports[0]);
    let imported = engine.import(&[export]).expect("import the export");
    assert!(
        imported.work.errors.is_empty(),
        "{:?}",
        imported.work.errors
    );
    engine.run_until_idle().expect("a pass after the import");
    let pool = archive.reads();
    let reader = pool.reader().expect("a reader");
    let rows = reader
        .query(
            "SELECT origin, kind, count(*) AS n FROM session GROUP BY origin, kind",
            &[],
        )
        .expect("count sessions");
    let mut indexed: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for row in rows {
        indexed
            .entry(row["origin"].as_str().unwrap().to_owned())
            .or_default()
            .insert(
                row["kind"].as_str().unwrap().to_owned(),
                row["n"].as_u64().unwrap(),
            );
    }
    let mut expected: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for (origin, figures) in manifest["generated"].as_object().unwrap() {
        if let Some(kinds) = figures["kinds"].as_object() {
            expected.insert(
                origin.clone(),
                kinds
                    .iter()
                    .map(|(k, n)| (k.clone(), n.as_u64().unwrap()))
                    .collect(),
            );
        }
    }
    assert_eq!(indexed, expected);
}

#[test]
fn synth_rejects_an_unsupported_population_without_creating_a_sample() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unsupported.json");
    fs::write(
        &path,
        json!({
            "schema": CENSUS_SCHEMA, "totals":{"sessions":1},
            "origins":{"unsupported":{"sessions":1}}
        })
        .to_string(),
    )
    .unwrap();
    let error = run(&args(&path, dir.path(), 1, 1)).unwrap_err();
    assert!(error.contains("no sessions from a supported origin"));
    assert!(!dir.path().join("population").exists());
}
