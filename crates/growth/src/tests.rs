use super::*;

#[global_allocator]
static COUNTED: Allocations = Allocations;

const SUM: Family<'static> = Family {
    name: "sum",
    size: "numbers",
    costs: &[("steps", Growth::Linear), ("reads", Growth::Constant)],
};

/// Adds the first `size` numbers; the closed form is the answer.
fn sum(size: u64, work: &mut Work) {
    let total: u64 = (1..=size).sum();
    work.count("steps", 7 + size);
    work.count("reads", 3);
    work.answer(&total, &(size * (size + 1) / 2));
}

fn problems(run: impl Fn(u64, &mut Work)) -> Vec<Problem> {
    SUM.measure(SMALL, run).problems
}

#[test]
fn the_same_operation_twice_differs_in_nothing_counted() {
    let costs = |report: Report| -> Vec<_> {
        report
            .samples
            .into_iter()
            .map(|sample| sample.costs)
            .collect()
    };
    let (first, second) = (SUM.measure(SMALL, sum), SUM.measure(SMALL, sum));
    assert_eq!(first.problems, []);
    assert_eq!(first.rejected_for(Fails::CostsMore("steps"), &second), None);
    assert_eq!(costs(first), costs(second));
}

#[test]
fn every_way_a_series_can_fall_short_is_a_problem_of_its_own() {
    let at_100 = |fault: fn(&mut Work)| {
        problems(move |size, work| {
            sum(size, work);
            if size == 100 {
                fault(work);
            }
        })
    };
    let what = "gives 1, not 2".to_owned();
    assert_eq!(
        at_100(|work| work.answer(&1, &2)),
        [Problem::WrongAnswer { size: 100, what }]
    );
    let why = "no room".to_owned();
    assert_eq!(
        at_100(|_| panic!("no room")),
        [Problem::Failed { size: 100, why }]
    );
    assert_eq!(
        at_100(|work| work.answers = 0),
        [Problem::NoAnswer { size: 100 }]
    );
    assert_eq!(
        at_100(|work| {
            work.costs.remove("steps");
        }),
        [Problem::NoCost {
            size: 100,
            cost: "steps"
        }]
    );
    // Less work than there is to do is no improvement.
    assert_eq!(
        at_100(|work| {
            work.costs.insert("steps", 0);
        }),
        [Problem::NoCost {
            size: 100,
            cost: "steps"
        }]
    );
    let mut samples = SUM.measure(SMALL, sum).samples;
    samples.remove(1);
    assert_eq!(
        Report::new(&SUM, SMALL, samples).problems,
        [Problem::NoSample { size: 100 }]
    );
}

#[test]
fn a_cost_that_outgrows_its_family_is_a_problem_and_a_logarithm_is_not() {
    let grown = |cost: &'static str, by: fn(u64) -> u64| {
        problems(move |size, work| {
            sum(size, work);
            work.count(cost, by(size));
        })
    };
    assert_eq!(grown("reads", |size| u64::from(size.ilog2())), []);
    assert_eq!(grown("steps", |size| size * u64::from(size.ilog2())), []);
    let [Problem::Grows { cost, exponent, .. }] = grown("steps", |size| size * size)[..] else {
        panic!("a square passes")
    };
    assert_eq!(cost, "steps");
    assert!(exponent > 1.9, "{exponent}");
    let [Problem::Grows { cost: "reads", .. }] = grown("reads", |size| size / 10)[..] else {
        panic!("one read more for ten numbers passes")
    };
}

#[test]
fn a_control_must_fail_for_the_reason_it_names() {
    let control = |fails, run: &dyn Fn(u64, &mut Work)| {
        let checked = catch_unwind(AssertUnwindSafe(|| {
            SUM.check(
                sum,
                &[Control {
                    name: "a variant",
                    fails,
                    run,
                }],
            );
        }));
        checked.map_err(|panic| *panic.downcast::<String>().unwrap())
    };
    let twice = |size, work: &mut Work| {
        sum(size, work);
        work.count("steps", size);
    };
    let square = |size, work: &mut Work| {
        sum(size, work);
        work.count("steps", size * size);
    };
    assert_eq!(control(Fails::CostsMore("steps"), &twice), Ok(()));
    assert_eq!(control(Fails::Grows("steps"), &square), Ok(()));
    // A cost that is not stated has not grown.
    let silent = |size, work: &mut Work| {
        sum(size, work);
        if size < 1_000 {
            work.costs.insert("steps", 0);
        }
    };
    for (fails, run) in [
        (Fails::Grows("steps"), &silent as &dyn Fn(u64, &mut Work)),
        (Fails::Grows("steps"), &twice),
        (Fails::Grows("reads"), &square),
        (Fails::Answers, &square),
        (Fails::CostsMore("steps"), &sum),
    ] {
        let accepted = control(fails, run).unwrap_err();
        assert!(
            accepted.contains("accepts what it must reject"),
            "{accepted}"
        );
    }
}

/// Whichever core the scheduler picks, the same work counts the same.
#[test]
fn instructions_are_counted_on_every_kind_of_core() {
    let numbers: Vec<u64> = (0..200_000).collect();
    let counts: Vec<u64> = (0..64)
        .filter_map(|_| {
            std::thread::sleep(std::time::Duration::from_micros(200));
            count(|| std::hint::black_box(&numbers).iter().sum::<u64>())
                .1
                .instructions
        })
        .collect();
    let (least, most) = (counts.iter().min(), counts.iter().max());
    if let Some((least, most)) = least.zip(most) {
        assert!(*least > 200_000 && most - least < least / 10, "{counts:?}");
    }
}

/// The counters see work that a rescan adds: on the same input, a sum that
/// starts again for each number takes instructions as the square, and one
/// that copies its input allocates it.
#[test]
fn the_measured_part_is_counted_and_nothing_beside_it() {
    let numbers: Vec<u64> = (0..2_000).collect();
    let (_, once) = count(|| std::hint::black_box(&numbers).iter().sum::<u64>());
    let (_, again) = count(|| {
        let numbers = std::hint::black_box(&numbers);
        (0..numbers.len())
            .map(|end| numbers[..end].iter().sum::<u64>())
            .fold(0, u64::wrapping_add)
    });
    if let Some((once, again)) = once.instructions.zip(again.instructions) {
        assert!(again > 100 * once, "{again} against {once}");
    }
    assert_eq!(once.allocated_bytes, Some(0));
    let (copy, copied) = count(|| numbers.clone());
    assert_eq!(copied.allocated_bytes, Some(8 * copy.len() as u64));
}

/// A host without the counter leaves the instructions out of every sample. A
/// family that they alone judge then has no result, whatever its answers.
#[test]
fn a_family_that_only_instructions_judge_fails_where_they_are_not_counted() {
    let counted = Family {
        costs: &[(INSTRUCTIONS, Growth::Linear)],
        ..SUM
    };
    let uncounted = |size, work: &mut Work| {
        sum(size, work);
        work.costs.remove(INSTRUCTIONS);
    };
    let checked = |family: Family<'static>, fails| {
        let checked = catch_unwind(AssertUnwindSafe(|| {
            let slow = |size, work: &mut Work| {
                uncounted(size, work);
                work.count("steps", size * size);
            };
            family.check(
                uncounted,
                &[Control {
                    name: "a variant",
                    fails,
                    run: &slow,
                }],
            );
        }));
        checked.map_err(|panic| *panic.downcast::<String>().unwrap())
    };
    let both = Family {
        costs: &[(INSTRUCTIONS, Growth::Linear), ("steps", Growth::Linear)],
        ..SUM
    };
    for (family, fails) in [
        (counted, Fails::Grows(INSTRUCTIONS)),
        (counted, Fails::Answers),
        (both, Fails::Grows(INSTRUCTIONS)),
    ] {
        let failed = checked(family, fails).unwrap_err();
        assert!(
            failed.contains("not measured: this host does not count instructions"),
            "{failed}"
        );
    }
    // With a second cost it is judged by that, and its figures say what is
    // missing.
    assert_eq!(checked(both, Fails::Grows("steps")), Ok(()));
    let report = both.measure(SMALL, uncounted);
    assert_eq!(report.problems, []);
    assert_eq!(
        report.to_json()["not_measured"],
        serde_json::json!([INSTRUCTIONS])
    );
}

#[test]
fn figures_are_written_whole_with_what_was_rejected() {
    let output = tempfile::tempdir().unwrap();
    let dir = output.path();
    let rejected = [("a variant".to_owned(), "it grows".to_owned())];
    SUM.measure(SMALL, sum)
        .write(dir, &["a variant"], &rejected, &[])
        .unwrap();
    let names: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["sum.json"]);
    let text = std::fs::read(dir.join("sum.json")).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&text).unwrap();
    assert_eq!(
        value["controls"]["expected"],
        serde_json::json!(["a variant"])
    );
    assert_eq!(value["costs"][1]["curve"], serde_json::json!([0.0, 0.0]));
    assert_eq!(value["samples"][2]["costs"]["steps"], 1007);
    assert_eq!(value["controls"]["rejected"][0]["why"], "it grows");
    assert_eq!(value["problems"], serde_json::json!([]));
}

#[test]
fn a_second_series_cannot_replace_the_first_for_the_same_family() {
    let dir = tempfile::tempdir().unwrap();
    let write = |family: Family<'_>, sizes: &[u64]| {
        family.measure(sizes, sum).write(dir.path(), &[], &[], &[])
    };
    write(SUM, SMALL).unwrap();
    let path = dir.path().join("sum.json");
    let first = std::fs::read(&path).unwrap();
    let error = write(SUM, &[10, 100]).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(path).unwrap(), first);
    write(
        Family {
            name: "sum.other",
            ..SUM
        },
        &[10, 100],
    )
    .unwrap();
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn a_run_ends_with_the_largest_size_it_was_given() {
    assert_eq!(sizes_to(1_000), SMALL);
    assert_eq!(sizes_to(3_400), [10, 100, 1_000, 3_400]);
    assert_eq!(sizes_to(100), [10, 100]);
}

#[test]
fn the_control_baseline_and_the_requested_run_share_observations() {
    let calls = std::cell::RefCell::new(Vec::new());
    let (_, report) = SUM.series(&sizes_to(3400), &|n, work| {
        calls.borrow_mut().push(n);
        sum(n, work);
        if n == 100 {
            work.answer(&0, &1);
        }
    });
    assert_eq!(calls.into_inner(), [10, 100, 1000, 3400]);
    assert!(matches!(
        report.problems.as_slice(),
        [Problem::WrongAnswer { size: 100, .. }]
    ));
    let broken = SUM.measure(SMALL, |n, work| {
        sum(n, work);
        work.answer(&0, &1);
        assert_ne!(n, 100);
    });
    assert_eq!(broken.rejected_for(Fails::Answers, &report), None);
}
