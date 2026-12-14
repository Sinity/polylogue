use super::*;

/// Samples every `every` seconds through `seconds`, with `done(at)` work
/// done by each and `pending(at)` left, ending at `start + seconds`.
fn sampled(
    start: Instant,
    seconds: u64,
    every: u64,
    done: impl Fn(u64) -> f64,
    pending: impl Fn(u64) -> f64,
) -> Samples {
    let mut samples = Samples::default();
    for at in (0..=seconds).step_by(every as usize) {
        samples.record(
            start + Duration::from_secs(at),
            vec![Measured {
                kind: WorkKind::SessionDetails,
                done: done(at),
                pending: pending(at),
                estimated: false,
                at_least: false,
                pending_files: None,
                read_bytes: 0,
            }],
        );
    }
    samples
}

fn only(left: &TimeLeft) -> &KindLeft {
    let [kind] = left.kinds.as_slice() else {
        panic!("one kind expected: {left:?}");
    };
    kind
}

/// A steady 10 sessions a second with 6,000 left: ten minutes, one figure.
#[test]
fn a_known_rate_gives_the_expected_range() {
    let start = Instant::now();
    let samples = sampled(
        start,
        300,
        10,
        |at| at as f64 * 10.,
        |at| 9_000. - at as f64 * 10.,
    );
    let left = samples.time_left(start + Duration::from_secs(300));
    let kind = only(&left);
    assert_eq!(kind.per_second, Some(10.));
    assert_eq!(kind.left_seconds, Some([600, 600]));
    assert_eq!(left.left_seconds, Some([600, 600]));
    assert_eq!(
        kind.words,
        "about 10 min left for titles and counts (6,000 sessions, 10/s)"
    );
    assert_eq!(left.words, "about 10 min left for queued work");
}

#[test]
fn frequent_commits_still_give_a_rate() {
    let start = Instant::now();
    let samples = sampled(start, 300, 1, |at| at as f64 * 10., |_| 6_000.);
    let left = samples.time_left(start + Duration::from_secs(300));
    assert_eq!(only(&left).per_second, Some(10.));
    assert_eq!(left.left_seconds, Some([600, 600]));
}

#[test]
fn capped_queue_has_a_lower_bound_without_a_rate_or_stall() {
    let start = Instant::now();
    let mut samples = Samples::default();
    for s in (0..=300).step_by(10) {
        let measured = measure(None, None, 0, None, Some((1_000_000, true)), &[], None);
        samples.record(start + Duration::from_secs(s), measured);
    }
    let left = samples.time_left(start + Duration::from_secs(300));
    let search = only(&left);
    assert_eq!(search.pending, 1_000_000);
    assert!(search.at_least);
    assert_eq!(search.per_second, None);
    assert_eq!(search.left_seconds, None);
    assert_eq!(
        search.words,
        "no rate measured for search (more than 1,000,000 texts)"
    );
}

#[test]
fn a_summary_queue_with_nothing_applied_is_stalled() {
    let start = Instant::now();
    let mut samples = Samples::default();
    for s in (0..=300).step_by(10) {
        let pending = 10_000 + s;
        let measured = measure(
            None,
            None,
            0,
            Some((pending, 50)),
            None,
            &[],
            Some(&samples),
        );
        samples.record(start + Duration::from_secs(s), measured);
    }
    let left = samples.time_left(start + Duration::from_secs(300));
    let summaries = only(&left);
    assert_eq!(summaries.per_second, None);
    assert_eq!(summaries.left_seconds, None);
    assert!(
        summaries
            .words
            .starts_with("no titles and counts computed for"),
        "{summaries:?}"
    );
}

/// Live sessions mark themselves again as soon as they are summarized: the
/// queue stays the same size while the worker applies 4 a second.
#[test]
fn a_refilled_summary_queue_shows_the_summaries_applied() {
    let start = Instant::now();
    let mut samples = Samples::default();
    for s in (0..=300).step_by(10) {
        let measured = measure(
            None,
            None,
            0,
            Some((1_200, s * 4)),
            None,
            &[],
            Some(&samples),
        );
        samples.record(start + Duration::from_secs(s), measured);
    }
    let left = samples.time_left(start + Duration::from_secs(300));
    let summaries = only(&left);
    assert_eq!(summaries.per_second, Some(4.));
    assert_eq!(summaries.left_seconds, Some([300, 300]));
}

/// The rate halving in the last third of the window widens the range: the
/// soonest at the faster parts' rate, the latest at the halved one.
#[test]
fn a_rate_that_halves_widens_the_range() {
    let start = Instant::now();
    let done = |at: u64| {
        let at = at as f64;
        if at <= 200. {
            at * 10.
        } else {
            2_000. + (at - 200.) * 5.
        }
    };
    let samples = sampled(start, 300, 10, done, |at| 6_000. - done(at) + 2_500.);
    let left = samples.time_left(start + Duration::from_secs(300));
    let kind = only(&left);
    let [soonest, latest] = kind.left_seconds.expect("a range");
    // 6,000 left: 600 s at 10 a second, 1,200 s at 5.
    assert_eq!((soonest, latest), (600, 1_200));
    assert!(
        kind.words
            .starts_with("about 10 to 20 min left for titles and counts"),
        "{}",
        kind.words
    );
}

/// Under a minute of samples, or too few, gives words and no number.
#[test]
fn no_history_gives_no_number() {
    let start = Instant::now();
    let samples = sampled(start, 50, 10, |at| at as f64, |_| 100.);
    let left = samples.time_left(start + Duration::from_secs(50));
    assert_eq!(only(&left).left_seconds, None);
    assert_eq!(
        only(&left).words,
        "not enough yet to say how long titles and counts will take (100 sessions)"
    );
    assert_eq!(left.left_seconds, None);
    assert_eq!(left.words, "not enough yet to estimate the queued work");
    let one = sampled(start, 0, 10, |_| 0., |_| 100.);
    assert_eq!(
        one.time_left(start + Duration::from_secs(400)).left_seconds,
        None
    );
}

/// A kind with nothing pending is not shown, and nothing pending at all
/// says so.
#[test]
fn a_finished_kind_shows_nothing() {
    let start = Instant::now();
    let samples = sampled(
        start,
        300,
        10,
        |at| at as f64,
        |at| if at < 300 { 10. } else { 0. },
    );
    let left = samples.time_left(start + Duration::from_secs(300));
    assert!(left.kinds.is_empty(), "{left:?}");
    assert_eq!(left.left_seconds, None);
    assert_eq!(left.words, "nothing left to do");
}

/// No work over the last part of the window says how long nothing moved.
#[test]
fn no_progress_says_so_instead_of_a_number() {
    let start = Instant::now();
    let samples = sampled(start, 120, 10, |at| at.min(20) as f64, |_| 50.);
    let left = samples.time_left(start + Duration::from_secs(400));
    let kind = only(&left);
    assert_eq!(kind.left_seconds, None);
    assert_eq!(
        kind.words,
        "the queue for titles and counts has not shrunk for 5 min (50 sessions)"
    );
}

/// The kinds run at once: the whole is the longest, bound by bound, and a
/// kind without a number leaves the whole without one.
#[test]
fn the_whole_is_the_longest_kind() {
    let kind = |kind, left: Option<[u64; 2]>| KindLeft {
        kind,
        pending: 1,
        unit: "rows".into(),
        estimated: false,
        at_least: false,
        per_second: None,
        rate_seconds: None,
        left_seconds: left,
        words: String::new(),
    };
    let both = TimeLeft::of(vec![
        kind(WorkKind::Parsing, Some([600, 900])),
        kind(WorkKind::Search, Some([720, 800])),
    ]);
    assert_eq!(both.left_seconds, Some([720, 900]));
    assert_eq!(both.words, "about 12 to 15 min left for queued work");
    let unknown = TimeLeft::of(vec![
        kind(WorkKind::Parsing, Some([600, 900])),
        kind(WorkKind::Search, None),
    ]);
    assert_eq!(unknown.left_seconds, None);
}

/// Files not read yet are counted in messages from the run's own messages
/// per byte read, and marked as an estimate.
#[test]
fn unread_files_are_estimated_in_messages() {
    use polylogue_store::read::{FileCount, FileCounts, FileState};
    let counts = |read_bytes, pending_bytes| FileCounts {
        counts: vec![
            FileCount {
                origin: "codex".into(),
                state: FileState::Read,
                count: 10,
                bytes: read_bytes,
            },
            FileCount {
                origin: "codex".into(),
                state: FileState::NotRead,
                count: 5,
                bytes: pending_bytes,
            },
        ],
        from_previous_run: false,
    };
    let start = Instant::now();
    let mut samples = Samples::default();
    // Before any byte is read in this run, the archive's ratio: 100 messages
    // over 1,000 bytes read.
    let first = measure(
        Some(&counts(1_000, 4_000)),
        Some(100),
        0,
        None,
        None,
        &[],
        Some(&samples),
    );
    assert_eq!(first[0].pending, 400.);
    assert!(first[0].estimated);
    samples.record(start, first);
    // This run then writes 300 messages for 1,000 more bytes read: 0.3 a byte.
    let next = measure(
        Some(&counts(2_000, 3_000)),
        Some(100),
        300,
        None,
        None,
        &[],
        Some(&samples),
    );
    assert!((next[0].pending - 900.).abs() < 1e-9, "{}", next[0].pending);
    // With nothing read anywhere, no count and no time.
    let none = measure(Some(&counts(0, 3_000)), None, 0, None, None, &[], None);
    assert!(none[0].pending.is_nan());
    let mut unknown = Samples::default();
    unknown.record(start, none);
    let left = unknown.time_left(start);
    assert!(
        only(&left).words.contains("not enough parsed yet"),
        "{left:?}"
    );
}

#[test]
fn hook_files_make_progress_without_messages() {
    use polylogue_model::missing::{Missing, MissingKind};
    use polylogue_store::read::{FileCount, FileCounts, FileState};

    let mut samples = Samples::default();
    let start = Instant::now();
    let count = |origin: &str, state, count, bytes| FileCount {
        origin: origin.into(),
        state,
        count,
        bytes,
    };
    for at in [0, 100, 200, 300] {
        let files = FileCounts {
            counts: vec![
                count("codex", FileState::Read, 10, 1_000),
                count("codex", FileState::NotRead, 5, 4_000),
                count(
                    hook_spool::ORIGIN,
                    FileState::Read,
                    1_000 + 10 * at,
                    2_000_000 + 10_000 * at,
                ),
                count(
                    hook_spool::ORIGIN,
                    FileState::NotRead,
                    11_900 - 10 * at,
                    10_000_000,
                ),
                count(hook_spool::ORIGIN, FileState::NewLines, 100, 1_000_000),
            ],
            from_previous_run: false,
        };
        let measured = measure(Some(&files), Some(100), 0, None, None, &[], Some(&samples));
        samples.record(start + Duration::from_secs(at), measured);
    }
    let left = samples.time_left(start + Duration::from_secs(300));
    let [conversations, hooks] = left.kinds.as_slice() else {
        panic!("{left:?}");
    };
    assert_eq!(conversations.kind, WorkKind::Parsing);
    assert_eq!(conversations.pending, 400);
    assert_eq!(conversations.left_seconds, None);
    assert!(conversations.words.starts_with("no messages written"));
    assert_eq!(hooks.kind, WorkKind::ParsingHooks);
    assert_eq!(hooks.pending, 9_000);
    assert_eq!(hooks.per_second, Some(10.));
    assert_eq!(hooks.left_seconds, Some([900, 900]));
    assert_eq!(
        hooks.words,
        "about 15 min left for parsing hook event files (9,000 files, 10/s)"
    );
    assert_eq!(left.left_seconds, None);

    let mut missing = [
        Missing::files(MissingKind::FilesNotRead, hook_spool::ORIGIN, 8_900),
        Missing::files(MissingKind::FilesNotRead, "codex", 5),
        Missing::new(MissingKind::IndexBuilding),
    ];
    super::super::status::with_time_left(&mut missing, &[], &left);
    assert_eq!(
        missing.map(|item| item.left_seconds),
        [Some([900, 900]), None, None]
    );
}

#[test]
fn throughput_does_not_extrapolate_a_growing_queue_or_a_burst() {
    let start = Instant::now();
    let mut samples = Samples::default();
    for at in (0..=300).step_by(5) {
        let messages = if at < 195 {
            0.
        } else {
            2_000. + (at - 195) as f64 * 10.
        };
        samples.record(
            start + Duration::from_secs(at),
            vec![
                Measured {
                    kind: WorkKind::Parsing,
                    done: messages,
                    pending: 30_000.,
                    estimated: true,
                    at_least: false,
                    pending_files: Some(100 - at / 5),
                    read_bytes: 0,
                },
                Measured {
                    kind: WorkKind::ParsingHooks,
                    done: (10 * at) as f64,
                    pending: (12_000 + 4 * at) as f64,
                    estimated: false,
                    at_least: false,
                    pending_files: Some(12_000 + 4 * at),
                    read_bytes: 0,
                },
            ],
        );
    }
    let left = samples.time_left(start + Duration::from_secs(300));
    let [conversations, hooks] = left.kinds.as_slice() else {
        panic!("{left:?}");
    };
    assert_eq!(conversations.per_second, Some(3_050. / 300.));
    assert_eq!(hooks.per_second, Some(10.));
    for kind in [conversations, hooks] {
        assert_eq!(kind.rate_seconds, Some(300.));
        assert_eq!(kind.left_seconds, None);
        assert!(kind.words.contains("/s observed"), "{}", kind.words);
    }
    assert_eq!(left.left_seconds, None);
}
