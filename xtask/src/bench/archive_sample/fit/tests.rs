use super::*;
use crate::bench::archive_sample::census;
use crate::bench::synth::{self, SynthArgs};
use polylogue_testkit::{Morrow, MorrowSet};

/// A census whose Claude Code sessions make calls in long runs, wait long
/// before prompts and have a few very large outputs.
fn looping() -> Value {
    let table = |knots: Value| json!({"count": 1000, "sum": 10_000, "quantiles": knots});
    let after = |prompt: f64, response: f64, call: f64, end: f64| json!({"prompt": prompt, "response": response, "call": call, "end": end});
    json!({
        "schema": census::SCHEMA,
        "totals": {"sessions": 1000, "messages": 40_000},
        "origins": {"claude-code": {"sessions": 1000, "messages": 40_000, "tool_calls": 16_000}},
        "distributions": {
            "claude-code:session.messages": table(json!([[0.0, 20], [0.5, 40], [1.0, 80]])),
            "claude-code:session.tool_calls": table(json!([[0.0, 8], [0.5, 16], [1.0, 32]])),
            "claude-code:session.text_bytes": table(json!([[0.0, 4000], [1.0, 40_000]])),
            "claude-code:component.sessions": table(json!([[0.0, 1], [1.0, 1]])),
            "claude-code:step.gap_ms.prompt": table(json!([[0.0, 60_000], [1.0, 6_000_000]])),
            "claude-code:step.gap_ms.output": table(json!([[0.0, 100], [1.0, 3_000]])),
            "claude-code:step.input_bytes": table(json!([[0.0, 300], [0.9, 900], [1.0, 9_000]])),
            "claude-code:step.output_bytes": table(json!([[0.0, 100], [0.9, 2_000], [1.0, 60_000]])),
        },
        "shares": {
            "claude-code:step.kind": {"prompt": 0.15, "response": 0.25, "call": 0.6},
            "claude-code:step.after_prompt": after(0.0, 0.1, 0.9, 0.0),
            "claude-code:step.after_response": after(0.6, 0.2, 0.1, 0.1),
            "claude-code:step.after_call": after(0.0, 0.2, 0.8, 0.0),
            "claude-code:call.action": {"shell": 0.5, "file_read": 0.2, "file_edit": 0.3},
            "claude-code:call.outcome": {"ok": 0.8, "error": 0.1, "no_result": 0.1},
        },
    })
}

/// Generates from `census`, indexes the population with the engine and
/// takes its census.
fn population(census: &Value, sessions: u64, seed: u64, to: &Path) -> Value {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("census.json");
    fs::write(&path, census.to_string()).unwrap();
    let report = synth::run(&SynthArgs {
        census: path,
        scale: None,
        sessions: Some(sessions),
        seed,
        out: dir.path().to_owned(),
        name: Some("population".into()),
        keep_largest: false,
        max_bytes: 1 << 30,
    })
    .expect("generate");
    let archive = Morrow {
        home: dir.path().join("population/home"),
        root: dir.path().join("archive"),
        dir,
        set: MorrowSet::Live,
    };
    let (mut engine, _lock) = archive.engine();
    let pass = engine.run_until_idle().expect("a pass");
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let sample = crate::bench::sample::Sample::load(archive.home.parent().unwrap()).unwrap();
    for export in &sample.exports {
        let import = engine.import(&[sample.dir.join(export)]).unwrap();
        assert!(import.work.errors.is_empty(), "{:?}", import.work.errors);
    }
    drop(engine);
    census::read(&archive.root, &archive.root.join("archive/inputs.db"))
        .expect("a census")
        .write(to)
        .expect("write it");
    report
}

#[test]
fn tracelab_rounds_preserve_sessions_messages_and_calls_through_import() {
    let dir = tempfile::tempdir().unwrap();
    let mut profile: Value =
        serde_json::from_str(&looping().to_string().replace("claude-code", "tracelab")).unwrap();
    profile["distributions"]["tracelab:step.calls"] =
        json!({"sum":2000,"count":1000,"quantiles":[[0,2],[1,2]]});
    // Only the shell half of the population carries large command records.
    profile["distributions"]["tracelab:step.input_bytes"] =
        json!({"sum":310000,"count":1000,"quantiles":[[0,120],[0.499,120],[0.5,500],[1,500]]});
    let report = population(&profile, 12, 8, dir.path());
    let saved = census::Census::load(dir.path()).unwrap();
    let generated = &report["generated"]["tracelab"];
    assert_eq!(generated["sessions"], 12);
    assert_eq!(saved.sessions.len(), 12);
    assert!(saved.sessions.iter().all(|s| s.origin == "tracelab"));
    assert!(saved.sessions.iter().any(|s| s.text_bytes > 0));
    let calls = saved.sessions.iter().map(|s| s.tool_calls).sum::<u64>();
    let messages = saved.sessions.iter().map(|s| s.messages).sum::<u64>();
    assert!(calls > 0);
    assert_eq!(generated["tool_calls"], calls);
    assert_eq!(generated["messages"], messages);
    let large = saved
        .sessions
        .iter()
        .flat_map(|s| &s.steps)
        .filter(|&&(m, b, _)| {
            super::super::steps::MEASURES[usize::from(m)].0 == "step.input_bytes"
                && b >= super::super::steps::bucket(350)
        })
        .map(|&(_, _, n)| u64::from(n))
        .sum::<u64>();
    assert!(
        (0.4..0.6).contains(&(large as f64 / calls as f64)),
        "{large} of {calls}"
    );
}

fn fit(census: &Path, out: &Path) -> Result<(Value, Vec<String>), String> {
    run(&FitArgs {
        census: census.to_owned(),
        out: Some(out.to_owned()),
        against: None,
        kind: Some(SourceKind::Synthetic),
        dataset: None,
        revision: None,
        license: None,
        holdout: 0.5,
        seed: 1,
    })
}

fn against(census: &Path, profile: &Path) -> (Value, Vec<String>) {
    run(&FitArgs {
        census: census.to_owned(),
        out: None,
        against: Some(profile.to_owned()),
        kind: None,
        dataset: None,
        revision: None,
        license: None,
        holdout: 0.5,
        seed: 1,
    })
    .expect("a comparison")
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The whole workflow: a population indexed by the engine is fitted, the
/// held-out part agrees, a population generated from the profile agrees,
/// and one generated without step order does not.
#[test]
fn fit_describes_unseen_sessions_and_regenerates_them_and_notices_another_workload() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    population(&looping(), 300, 3, &source);
    let path = dir.path().join("profile.json");
    let (report, _) = fit(&source, &path).expect("a profile");
    assert_eq!(report["verdicts"]["differs"], Value::Null, "{report:#}");
    let profile = read(&path);
    // What was asked of the generator is what the index shows.
    let share = |name: &str, category: &str| {
        profile["shares"][format!("claude-code:{name}")][category]
            .as_f64()
            .unwrap_or(0.0)
    };
    assert!((share("call.outcome", "error") - 0.1).abs() < 0.03);
    assert!((share("call.outcome", "no_result") - 0.1).abs() < 0.03);
    assert!((share("call.action", "file_edit") - 0.3).abs() < 0.05);
    let inputs = Quantiles::parse(&profile["distributions"]["claude-code:step.input_bytes"]);
    let half = inputs.unwrap().at(0.5);
    // The table's median is about 550. A short shell command would hold 200.
    assert!((350.0..600.0).contains(&half), "{half}");
    assert!(share("step.after_call", "call") > 0.65);
    // Steps in no order would follow a response as often as they occur.
    assert!(share("step.after_response", "prompt") > 2.0 * share("step.kind", "prompt"));

    let again = dir.path().join("again");
    population(&profile, 200, 9, &again);
    let (report, differing) = against(&again, &path);
    assert_eq!(differing, Vec::<String>::new(), "{report:#}");
    assert_eq!(report["answers"]["claude-code"]["session sizes"], "yes");
    for measure in ["step.after_call", "step.call_run"] {
        let name = format!("claude-code:{measure}");
        let distance = ["matches", "too_few"]
            .iter()
            .find_map(|verdict| report["verdicts"][verdict][&name].as_f64())
            .expect("a measured distance");
        assert!(distance < 0.12, "{measure}: {distance}");
    }

    let mut unordered = profile;
    let shares = unordered["shares"].as_object_mut().unwrap();
    shares.retain(|name, _| !name.contains(":step."));
    let other = dir.path().join("other");
    population(&unordered, 200, 9, &other);
    let (report, differing) = against(&other, &path);
    let order = "claude-code:step.after_response".to_owned();
    assert!(differing.contains(&order), "{report:#}");
    assert_eq!(
        report["answers"]["claude-code"]["order of prompts, responses, calls and compactions"],
        "no"
    );
}

fn synthetic_census(families: usize) -> Census {
    let mut census = Census::default();
    for i in 0..families {
        census.sessions.push(census::Session {
            id: format!("claude-code:secret-session-{i}"),
            origin: "claude-code".into(),
            kind: "main".into(),
            messages: 10 + i as u64,
            text_bytes: 1_000,
            started_at: Some(1_760_000_000_000),
            ..census::Session::default()
        });
        census.inputs.push(census::Input {
            id: format!("/home/secret-person/{i}.jsonl"),
            origin: "claude-code".into(),
            logical_bytes: 5_000,
            revisions: 1,
            chains: 1,
            ..census::Input::default()
        });
        census.edges.push(census::Edge {
            input: format!("/home/secret-person/{i}.jsonl"),
            session: format!("claude-code:secret-session-{i}"),
            messages: 10,
            events: 0,
        });
    }
    census
}

#[test]
fn medians_give_each_observed_session_one_vote_even_with_a_long_tail() {
    let mut census = synthetic_census(200);
    let cells = super::super::steps::from_text;
    for session in &mut census.sessions[..199] {
        session.steps = cells(r#"[["step.input_bytes",30,1],["step.input_bytes",15,1]]"#).unwrap();
    }
    census.sessions[0].steps = cells(r#"[["step.input_bytes",30,100000]]"#).unwrap();
    let units = Units::families(&census, super::super::DEFAULT_HUB);
    let all = Selection::everything(&census, &units);
    let measures =
        draw::distributions(&census, &units, &all, &units.split).with_steps(&census, &units, &all);
    let typical = &measures.numeric["claude-code:session.median.input_bytes"];
    assert_eq!(typical.effective_size(), 199.0);
    assert_eq!(
        typical.quantile(0.5),
        Some(super::super::steps::representative(15))
    );
    let all_calls = &measures.numeric["claude-code:step.input_bytes"];
    assert_eq!(
        all_calls.quantile(0.5),
        Some(super::super::steps::representative(30))
    );
}

#[test]
fn a_constant_profile_still_detects_a_different_constant() {
    let dir = tempfile::tempdir().unwrap();
    let mut census = synthetic_census(400);
    let path = dir.path().join("profile.json");
    census.write(&dir.path().join("before")).unwrap();
    fit(&dir.path().join("before"), &path).unwrap();
    for session in &mut census.sessions {
        session.events = 10;
    }
    census.write(&dir.path().join("after")).unwrap();
    let (report, _) = against(&dir.path().join("after"), &path);
    assert_eq!(
        report["verdicts"]["differs"]["claude-code:session.events"],
        1.0
    );
}

#[test]
fn fit_publishes_nothing_fewer_than_five_families_support() {
    let dir = tempfile::tempdir().unwrap();
    let mut census = synthetic_census(40);
    // One session of a size, kind and origin of its own.
    census.sessions[7].messages = 987_654;
    census.sessions[7].kind = "secret-kind".into();
    census.sessions[8].origin = "secret-origin".into();
    census.write(&dir.path().join("census")).unwrap();
    let path = dir.path().join("profile.json");
    fit(&dir.path().join("census"), &path).expect("a profile");
    let text = fs::read_to_string(&path).unwrap();
    for hidden in ["secret", "987", "990000", "era.", "2025", "1760", "/home"] {
        assert!(!text.contains(hidden), "the profile holds {hidden}");
    }
    let profile = read(&path);
    let table = &profile["distributions"]["claude-code:session.messages"];
    let largest = table["quantiles"].as_array().unwrap().last().unwrap()[1].as_f64();
    assert!(largest.unwrap() < 50.0);
    // The same census and seed give the same bytes, and a profile is never
    // replaced.
    let second = dir.path().join("second.json");
    fit(&dir.path().join("census"), &second).expect("a profile");
    assert_eq!(text, fs::read_to_string(&second).unwrap());
    assert!(fit(&dir.path().join("census"), &second).is_err());
}

#[test]
fn fit_refuses_a_census_too_small_to_hide_anyone_and_calls_weak_tests_weak() {
    let dir = tempfile::tempdir().unwrap();
    synthetic_census(4).write(&dir.path().join("four")).unwrap();
    let path = dir.path().join("four.json");
    let error = fit(&dir.path().join("four"), &path).unwrap_err();
    assert!(error.contains("nothing can be published"), "{error}");
    assert!(!path.exists());
    synthetic_census(20)
        .write(&dir.path().join("twenty"))
        .unwrap();
    let (report, _) = fit(&dir.path().join("twenty"), &path).expect("a profile");
    assert_eq!(report["verdicts"]["matches"], Value::Null, "{report:#}");
    assert_eq!(report["answers"]["claude-code"]["session sizes"], "unknown");
}

#[test]
fn round2_keeps_two_digits() {
    for (value, kept) in [
        (0.0, 0.0),
        (7.0, 7.0),
        (987_654.0, 990_000.0),
        (0.12345, 0.12),
        (1.26, 1.3),
    ] {
        assert_eq!(round2(value), kept);
    }
}

/// Few units cannot show agreement, but they can show a large difference.
#[test]
fn fit_reports_a_large_difference_however_few_the_units() {
    assert_eq!(verdict(0.8, 0.4), "differs");
    assert_eq!(verdict(0.3, 0.4), "too_few");
    assert_eq!(verdict(0.04, 0.02), "matches");
    assert_eq!(verdict(0.06, 0.02), "differs");
}

fn profiled(census: &Census, dir: &Path, name: &str) -> PathBuf {
    let census_dir = dir.join(format!("{name}-census"));
    census.write(&census_dir).unwrap();
    let path = dir.join(format!("{name}.json"));
    fit(&census_dir, &path).expect("a profile");
    path
}

/// The same sessions under another origin's name.
fn renamed(mut census: Census, origin: &str) -> Census {
    for session in &mut census.sessions {
        session.id = format!("{origin}:{}", session.id);
        session.origin = origin.into();
    }
    for input in &mut census.inputs {
        input.id = format!("{origin}{}", input.id);
        input.origin = origin.into();
    }
    for edge in &mut census.edges {
        edge.session = format!("{origin}:{}", edge.session);
        edge.input = format!("{origin}{}", edge.input);
    }
    census
}

/// A profile of other tools' sessions says nothing about these, and too few
/// sessions say nothing either. Neither may look like agreement.
#[test]
fn fit_gives_no_result_where_nothing_can_be_judged() {
    let dir = tempfile::tempdir().unwrap();
    let codex = profiled(
        &renamed(synthetic_census(400), "codex"),
        dir.path(),
        "codex",
    );
    let claude = profiled(&synthetic_census(400), dir.path(), "claude");
    // Everything but the origin is the same.
    let (report, differing) = against(&dir.path().join("claude-census"), &codex);
    assert_eq!(differing, Vec::<String>::new(), "{report:#}");
    assert_eq!(report["outcome"], "no_result");
    assert_eq!(report["origins"]["compared"], Value::Null, "{report:#}");
    assert_eq!(report["origins"]["only_in_profile"][0], "codex");
    assert_eq!(report["origins"]["only_in_census"][0], "claude-code");
    let mut few = synthetic_census(400);
    let mut place = 0;
    few.sessions.retain(|_| {
        place += 1;
        place % 50 == 0
    });
    few.inputs.truncate(8);
    few.write(&dir.path().join("few")).unwrap();
    let (report, _) = against(&dir.path().join("few"), &claude);
    assert_eq!(report["outcome"], "no_result", "{report:#}");

    let (report, differing) = against(&dir.path().join("claude-census"), &claude);
    assert_eq!(differing, Vec::<String>::new(), "{report:#}");
    assert_eq!(report["outcome"], "agrees");
}

#[test]
fn fit_compares_how_sessions_divide_among_origins() {
    let dir = tempfile::tempdir().unwrap();
    let mix = |claude: usize, codex: usize| {
        let mut both = synthetic_census(claude);
        let other = renamed(synthetic_census(codex), "codex");
        both.sessions.extend(other.sessions);
        both.inputs.extend(other.inputs);
        both.edges.extend(other.edges);
        both
    };
    let profile = profiled(&mix(600, 600), dir.path(), "even");
    let (_, differing) = against(&dir.path().join("even-census"), &profile);
    assert!(!differing.contains(&"origin.sessions".to_owned()));
    mix(1_000, 200).write(&dir.path().join("uneven")).unwrap();
    let (report, differing) = against(&dir.path().join("uneven"), &profile);
    assert!(
        differing.contains(&"origin.sessions".to_owned()),
        "{report:#}"
    );
}

/// One file holding a whole dataset does not make its sessions one family.
#[test]
fn fit_counts_unrelated_sessions_of_one_file_apart() {
    let dir = tempfile::tempdir().unwrap();
    let mut census = synthetic_census(400);
    census.inputs.truncate(1);
    let file = census.inputs[0].id.clone();
    for edge in &mut census.edges {
        edge.input.clone_from(&file);
    }
    census.write(&dir.path().join("census")).unwrap();
    let (report, _) = fit(&dir.path().join("census"), &dir.path().join("p.json")).expect("a fit");
    assert_eq!(report["units"], json!({"fitted": 200, "held_out": 200}));
    assert_eq!(report["answers"]["claude-code"]["session sizes"], "yes");
}
