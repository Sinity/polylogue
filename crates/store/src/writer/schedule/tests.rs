//! The writer's choice at given times, and schedules of arrivals run against
//! it with a clock that only moves when told.
use super::*;
use std::collections::VecDeque;
use std::time::Duration;

const SECOND: Duration = Duration::from_secs(1);

#[test]
fn each_source_goes_when_its_time_has_come() {
    let now = Instant::now();
    let at = |seconds: u32| now + SECOND * seconds;
    let state = State::default();
    let cases = [
        ("nothing left", state, Choice::Queue(None)),
        (
            "idle",
            State {
                idle_since: Some(now),
                ..state
            },
            Choice::Queue(Some((now + IDLE_AFTER, Own::Idle))),
        ),
        (
            "archive behind",
            State {
                behind_since: Some(now),
                idle_since: Some(now),
                ..state
            },
            Choice::Queue(Some((now, Own::Follow))),
        ),
        (
            "archive behind for as long as a batch may be open",
            State {
                behind_since: now.checked_sub(BATCH_AGE),
                ..state
            },
            Choice::Now(Own::Follow),
        ),
        (
            "a batch before the archive",
            State {
                batch_until: Some(at(1)),
                behind_since: now.checked_sub(BATCH_AGE),
                ..state
            },
            Choice::Queue(Some((at(1), Own::CommitBatch))),
        ),
        (
            "held back work before all",
            State {
                held_back: true,
                batch_until: Some(now),
                behind_since: now.checked_sub(BATCH_AGE),
                ..state
            },
            Choice::HeldBack,
        ),
        (
            "a copy holds it back",
            State {
                copy_until: Some(at(9)),
                held_back: true,
                behind_since: now.checked_sub(BATCH_AGE),
                ..state
            },
            Choice::Queue(Some((at(9), Own::EndCopy))),
        ),
        (
            "a batch expires during a copy",
            State {
                copy_until: Some(at(9)),
                batch_until: Some(at(1)),
                held_back: true,
                ..state
            },
            Choice::Queue(Some((at(1), Own::CommitBatch))),
        ),
        (
            "a copy holds everything back for a moment",
            State {
                copy_until: Some(at(9)),
                all_held_until: Some(at(1)),
                held_back: true,
                ..state
            },
            Choice::Queue(Some((at(1), Own::Release))),
        ),
        (
            "what somebody waits for goes on after that moment",
            State {
                copy_until: Some(at(9)),
                all_held_until: Some(now),
                held_back: true,
                ..state
            },
            Choice::Now(Own::Release),
        ),
        (
            "a copy takes too long",
            State {
                copy_until: Some(now),
                batch_until: Some(at(1)),
                held_back: true,
                ..state
            },
            Choice::Now(Own::EndCopy),
        ),
    ];
    for (what, state, expected) in cases {
        assert_eq!(choose(&state, now), expected, "{what}");
    }
}

/// Messages come without a pause, as background work does, with a copy in
/// between: each is taken once and in its order, the archive's commits are
/// taken in within a batch's age, and the copy ends at its deadline.
#[test]
fn a_steady_stream_keeps_its_order_and_holds_nothing_up_for_ever() {
    let start = Instant::now();
    let copy = start + SECOND * 5..start + SECOND * 65;
    let mut now = start;
    let mut state = State {
        behind_since: Some(start),
        ..State::default()
    };
    let (mut held, mut taken) = (VecDeque::new(), Vec::new());
    let mut next = 0;
    let mut followed = Vec::new();
    while now < start + SECOND * 200 {
        if state.copy_until.is_none() && now == copy.start {
            state.copy_until = Some(copy.end);
        }
        state.held_back = !held.is_empty();
        match choose(&state, now) {
            Choice::HeldBack => taken.push(held.pop_front().expect("held back work")),
            Choice::Queue(_) => {
                // One is always waiting. Nobody waits for it.
                if state.copy_until.is_some() {
                    held.push_back(next);
                } else {
                    assert!(held.is_empty(), "{next} passed work held back before it");
                    taken.push(next);
                }
                next += 1;
            }
            Choice::Now(Own::EndCopy) => {
                assert_eq!(now, copy.end);
                state.copy_until = None;
            }
            Choice::Now(Own::Follow) => {
                followed.push(now);
                state.behind_since = Some(now);
            }
            Choice::Now(own) => panic!("{own:?} did not wait for the queue"),
        }
        now += SECOND;
    }
    taken.extend(held);
    assert_eq!(taken, (0..next).collect::<Vec<_>>());
    // The copy's minute, and then a minute of work it held back.
    let longest = BATCH_AGE + SECOND * 122;
    let mut last = start;
    for at in &followed {
        assert!(*at - last <= longest, "{:?}", *at - last);
        last = *at;
    }
    assert!(followed.len() >= 3, "{}", followed.len());
}
