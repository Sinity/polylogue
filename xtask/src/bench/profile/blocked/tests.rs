use super::*;

/// What `perf script` prints of one thread that sleeps five times 100 ms,
/// one that computes and is preempted once for 2 ms, and one that waits for
/// a lock from 0.1 s until the recording ends at 1 s.
fn recorded() -> Vec<String> {
    let mut text = String::new();
    let kernel = |wait: &str| {
        format!(
            "\tffffffff94e9e4e8 schedule\n\tffffffff94ea5a10 {wait}\n\tffffffff94e8cc1a do_syscall_64\n"
        )
    };
    for n in 0..5 {
        text += &format!(
            "polylogue-sleep 101 7.{:09}: context-switches/period=1/: \n{}\t    55d0c0a1b000 polylogue_store::pace::rest\n\t    55d0c0a1a000 std::thread::main\n\n",
            n * 110_000_000,
            kernel("do_nanosleep"),
        );
        text += &format!(
            " polylogue-sleep 101 7.{:09}: PERF_RECORD_SWITCH OUT        \n",
            n * 110_000_000 + 1_000,
        );
        text += &format!(
            " polylogue-sleep 101 7.{:09}: PERF_RECORD_SWITCH IN         \n",
            n * 110_000_000 + 100_001_000,
        );
    }
    for n in 0..60 {
        text += &format!(
            "polylogue-spin 102 7.{:09}: cpu_core/cycles,freq=999/u: \n\t    55d0c0a1c000 polylogue_sources::codex::read\n\n",
            n * 1_000_000,
        );
    }
    text += &format!(
        "polylogue-spin 102 7.060000000: context-switches/period=1/: \n{}\n polylogue-spin 102 7.060001000: PERF_RECORD_SWITCH OUT preempt\n polylogue-spin 102 7.062001000: PERF_RECORD_SWITCH IN         \n",
        kernel("preempt_schedule_irq"),
    );
    text += &format!(
        "polylogue-parse 103 7.100000000: context-switches/period=1/: \n{}\t    55d0c0a1d000 polylogue_engine::pool::next\n\n polylogue-parse 103 7.100000000: PERF_RECORD_SWITCH OUT        \n",
        kernel("futex_do_wait"),
    );
    // The two workers end: they leave and never come back.
    for (name, tid) in [("sleep", 101), ("spin", 102)] {
        text += &format!(
            "polylogue-{name} {tid} 7.700000000: context-switches/period=1/: \n\tffffffff94e9e4e8 schedule\n\tffffffff94ea5a10 do_task_dead\n\tffffffff94ea5a11 do_exit\n\tffffffff94ea5a12 __x64_sys_exit\n\n polylogue-{name} {tid} 7.700001000: PERF_RECORD_SWITCH OUT        \n"
        );
    }
    text += " some program 9 8.000000000: PERF_RECORD_LOST lost 3\n";
    text.lines().map(str::to_owned).collect()
}

fn kind<'a>(report: &'a Value, name: &str) -> &'a Value {
    let kinds = report["thread_kinds"].as_array().unwrap();
    kinds.iter().find(|kind| kind["kind"] == name).unwrap()
}

#[test]
fn a_planted_sleep_is_blocked_time_and_not_cpu() {
    let recording = read(recorded()).unwrap();
    recording.check_planted().unwrap();
    let report = recording.report();
    let sleep = kind(&report, "sleep");
    assert_eq!(sleep["blocked_seconds"], 0.5);
    assert_eq!(sleep["waiting_for"], json!({"sleep": 0.5}));
    assert_eq!(
        (&sleep["cpu_samples"], &sleep["switches"]),
        (&json!(0), &json!(5))
    );
    let frames = sleep["frames"].as_array().unwrap();
    let rest = frames
        .iter()
        .find(|frame| frame["frame"] == "polylogue_store::pace::rest")
        .unwrap();
    assert_eq!(rest["blocked_us"], 500_000);

    let spin = kind(&report, "spin");
    assert_eq!(
        (&spin["cpu_samples"], &spin["blocked_seconds"]),
        (&json!(60), &json!(0.0))
    );
    assert_eq!(spin["preempted_seconds"], 0.002);

    // Still waiting when the recording ends, so until then.
    let parse = kind(&report, "parse");
    assert_eq!(parse["waiting_for"], json!({"lock or queue": 0.9}));
    assert_eq!(report["thread_kinds"][0]["kind"], "parse");
    assert_eq!(report["lost_records"], 3);
}

/// The check refuses a recording that lost the sleep, one that shows it as
/// CPU, and one that shows computing as sleep.
#[test]
fn a_recording_that_hides_the_planted_sleep_is_refused() {
    let without = |hidden: &str| {
        let lines = recorded().into_iter().filter(|line| !line.contains(hidden));
        read(lines).unwrap().check_planted()
    };
    assert!(without("SWITCH").unwrap_err().contains("sleep"));
    assert!(without("cycles").unwrap_err().contains("loop"));
    let renamed = |from: &str, to: &str| {
        let lines = recorded().into_iter().map(|line| line.replace(from, to));
        read(lines).unwrap().check_planted()
    };
    assert!(renamed("polylogue-spin", "polylogue-sleep").is_err());
    assert!(renamed("polylogue-sleep", "polylogue-spin").is_err());
}

#[test]
fn a_line_that_is_no_record_is_refused() {
    assert!(read(["polylogue-parse 7 soon: cycles: ".to_owned()]).is_err());
}
