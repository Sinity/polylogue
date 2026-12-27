use super::*;
use crate::bench::appends::{Delivery, apply, cut_to_start, plan, read_trace};
use crate::bench::archive_sample::read_only;
use crate::bench::results::{Figures, Results};
use crate::bench::sample::Sample;
use polylogue_testkit::{Morrow, MorrowSet};
use std::path::Path;

fn args(shape: Shape, bytes: u64, out: &Path) -> CaseArgs {
    CaseArgs {
        shape,
        bytes,
        repeat: 4,
        append: 4_000,
        repeated: false,
        compressed: false,
        seed: 1,
        out: out.to_owned(),
        name: Some("case".into()),
        max_bytes: 10_000_000,
    }
}

/// One count from the index the engine builds of a written case.
fn indexed(dir: tempfile::TempDir, count: &str) -> u64 {
    let archive = Morrow {
        home: dir.path().join("case/home"),
        root: dir.path().join("archive"),
        dir,
        set: MorrowSet::Live,
    };
    let (mut engine, _lock) = archive.engine();
    let pass = engine.run_until_idle().expect("a pass");
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let pool = archive.reads();
    let reader = pool.reader().expect("a reader");
    let rows = reader
        .query(&format!("SELECT ({count}) AS n"), &[])
        .expect("count");
    rows[0]["n"].as_u64().expect("a count")
}

#[test]
fn case_growing_replays_as_appends_of_whole_records() {
    for compressed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let case = CaseArgs {
            compressed,
            ..args(Shape::Growing, 40_000, dir.path())
        };
        run(&case).expect("a case");
        let at = dir.path().join("case");
        let sample = Sample::load(&at).expect("an ordinary sample");
        let events = read_trace(&at.join("trace.jsonl")).expect("a trace");
        let plan = plan(&events, &sample.sizes);
        assert_eq!((plan.events.len(), plan.left_out), (4, 0));
        let file = fs::read(at.join("home").join(&events[0].path)).unwrap();
        assert_eq!(events[3].to, file.len() as u64);
        for event in &events {
            // What the file holds at each moment reads to its end.
            let held = &file[..event.from as usize];
            let text = if compressed {
                zstd::decode_all(held).expect("whole frames")
            } else {
                held.to_vec()
            };
            assert!(text.ends_with(b"}\n"));
            assert!(text.len() >= 40_000);
        }
        assert_eq!(indexed(dir, "SELECT count(*) FROM session"), 1);
    }
}

/// The replay times a write by the capture the engine records for it. A
/// file growing in place and a compressed one are recorded differently.
#[test]
fn case_growing_is_seen_arriving_in_the_engines_own_archive() {
    for compressed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let case = CaseArgs {
            compressed,
            ..args(Shape::Growing, 40_000, dir.path())
        };
        run(&case).expect("a case");
        let at = dir.path().join("case");
        let sample = Sample::load(&at).expect("an ordinary sample");
        let plan = plan(&read_trace(&at.join("trace.jsonl")).unwrap(), &sample.sizes);
        let home = dir.path().join("home");
        for path in plan.start_sizes.keys() {
            fs::create_dir_all(home.join(path).parent().unwrap()).unwrap();
            fs::copy(at.join("home").join(path), home.join(path)).unwrap();
        }
        cut_to_start(&home, &plan).unwrap();
        let archive = Morrow {
            root: dir.path().join("archive"),
            home,
            dir,
            set: MorrowSet::Live,
        };
        let (mut engine, _lock) = archive.engine();
        engine.run_until_idle().expect("the file as it began");
        let db = read_only(&archive.root.join("archive/inputs.db")).unwrap();
        let position = || {
            db.query_row("SELECT max(commit_number) FROM revision", [], |row| {
                row.get::<_, u64>(0)
            })
            .unwrap()
        };
        let mut delivery =
            Delivery::new(&json!({"index": {"installed": {"position": position()}}})).unwrap();
        for (event, second) in plan.events.iter().zip(1u32..) {
            let target = archive.home.join(&event.path);
            apply(&at.join("home").join(&event.path), &target, event).unwrap();
            delivery.written(&target, f64::from(second)).unwrap();
            engine.run_until_idle().expect("a pass after the append");
            delivery
                .observe(&db, position(), f64::from(second) + 0.5)
                .unwrap();
            assert_eq!(delivery.remaining(), 0, "compressed: {compressed}");
        }
        assert_eq!(delivery.delays, [0.5; 4], "compressed: {compressed}");
    }
}

#[test]
fn case_prefix_states_one_history_in_every_resumed_file() {
    let dir = tempfile::tempdir().unwrap();
    run(&args(Shape::Prefix, 20_000, dir.path())).expect("a case");
    // Sessions, then statements of the messages the index shows once: the
    // root's in all five files, and each resume's own prompt.
    let shown = "SELECT (SELECT count(*) FROM session)*1000
        + (SELECT count(*) FROM message_parse) - 5*(SELECT count(*)-4 FROM message)";
    assert_eq!(indexed(dir, shown), 5 * 1000 + 4);
}

#[test]
fn case_tail_and_media_reach_the_index_at_their_size() {
    let dir = tempfile::tempdir().unwrap();
    run(&args(Shape::Tail, 300_000, dir.path())).expect("a case");
    let largest = "SELECT max(t.length) FROM block b JOIN text t ON t.id=b.text_id
                   WHERE b.kind='tool_result'";
    assert_eq!(indexed(dir, largest), 300_000);
    let dir = tempfile::tempdir().unwrap();
    run(&args(Shape::Media, 40_000, dir.path())).expect("a case");
    let repeated = "SELECT count(*)*100+count(DISTINCT blob_hash) FROM block WHERE kind='image'";
    assert_eq!(indexed(dir, repeated), 401, "four blocks, one image");
}

#[test]
fn case_larger_than_its_limit_is_refused_and_leaves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    for shape in [Shape::Growing, Shape::Prefix, Shape::Tail, Shape::Media] {
        let error = run(&CaseArgs {
            max_bytes: 30_000,
            ..args(shape, 29_000, dir.path())
        });
        if shape == Shape::Tail {
            // Its sizes alone fit; the records around them do not.
            assert!(error.unwrap_err().contains("--max-bytes"));
        } else {
            assert!(error.unwrap_err().contains("choose a smaller"));
        }
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0, "{shape:?}");
    }
}

/// Runs whose instructions grow as `power` of their sample.
fn runs(dir: &Path, power: i32) -> ExponentArgs {
    let results = [1u64, 4, 16].map(|scale| {
        let mut figures = Figures::default();
        figures.work("instructions", Some(1e6 * (scale as f64).powi(power)));
        Results {
            workload: "cold",
            run: format!("{power}-{scale}"),
            binary: json!({}),
            sample: json!({"bytes": scale * 1_000_000}),
            conditions: json!({}),
            outcome: "completed".into(),
            quiet: None,
            figures,
            detail: json!({}),
        }
        .write(dir)
        .expect("write a result")
    });
    ExponentArgs {
        results: results.into(),
        limit: 1.3,
        figures: Vec::new(),
    }
}

#[test]
fn exponent_reports_work_that_grows_faster_than_its_sample() {
    let dir = tempfile::tempdir().unwrap();
    let (report, above) = exponents(&runs(dir.path(), 1)).expect("linear runs");
    assert!(above.is_empty());
    assert_eq!(report["figures"]["read_bytes"]["verdict"], "not_measured");
    let (report, above) = exponents(&runs(dir.path(), 2)).expect("quadratic runs");
    assert_eq!(above, ["instructions"]);
    let exponent = report["figures"]["instructions"]["exponent"].as_f64();
    assert!((exponent.unwrap() - 2.0).abs() < 1e-9);
}
