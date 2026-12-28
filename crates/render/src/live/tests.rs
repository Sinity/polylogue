use super::*;
use crate::encode::value_text;
use polylogue_model::live::{Stall, WaitingOn};
use polylogue_model::read::RunningCall;

const MIN: i64 = 60_000;

fn at(minute: i64) -> Timestamp {
    Timestamp::from_unix_ms(minute * MIN).unwrap()
}

fn card(live: LiveState) -> LiveCard {
    LiveCard {
        at: at(10),
        state: live,
        since: Some(at(3)),
        process_alive: Some(true),
        process_gone_at: None,
        ended_because: None,
        harness_says: None,
        waiting_on: None,
        stall: None,
        call: None,
        task: ValueState::known("tide-12".into()),
        peers: vec![],
        processes: vec![],
    }
}

fn state_of(card: &LiveCard) -> String {
    value_text(&state(card, &jiff::tz::TimeZone::UTC))
}

#[test]
fn a_state_says_how_long_and_what_is_known_of_its_process() {
    assert_eq!(state_of(&card(LiveState::Waiting)), "waiting for 7m");
    let gone = LiveCard {
        since: None,
        process_alive: Some(false),
        harness_says: Some("busy".into()),
        ..card(LiveState::Unknown)
    };
    assert_eq!(
        state_of(&gone),
        "unknown · process gone · harness says busy"
    );
    let ended = LiveCard {
        ended_because: Some("closed by its host".into()),
        ..card(LiveState::Ended)
    };
    assert_eq!(state_of(&ended), "ended for 7m · closed by its host");
    // A clock that went back never gives a negative duration.
    let ahead = LiveCard {
        since: Some(at(11)),
        ..card(LiveState::Working)
    };
    assert_eq!(state_of(&ahead), "working for 0s");
}

/// A stale session says why it is stale, in the reader's zone.
#[test]
fn a_stale_state_names_when_the_process_went_and_that_no_end_came() {
    let stale = LiveCard {
        process_gone_at: Some(at(13 * 60 + 40)),
        ..card(LiveState::Stale)
    };
    assert_eq!(
        state_of(&stale),
        "stale · process gone at 13:40, no end event"
    );
    let warsaw = jiff::tz::TimeZone::get("Europe/Warsaw").unwrap();
    assert_eq!(
        value_text(&state(&stale, &warsaw)),
        "stale · process gone at 14:40, no end event"
    );
    assert_eq!(state_of(&card(LiveState::Stale)), "stale · no end event");
}

#[test]
fn a_wait_on_the_operator_outranks_a_stall() {
    let mut card = card(LiveState::Working);
    assert_eq!(value_text(&waits_on(&card)), "n/a");
    card.stall = Some(Stall::RateLimit);
    assert_eq!(value_text(&waits_on(&card)), "stall: rate_limit");
    card.waiting_on = Some(WaitingOn::Question);
    assert_eq!(value_text(&waits_on(&card)), "question");
}

#[test]
fn an_open_call_says_how_long_it_runs() {
    let mut card = card(LiveState::Working);
    assert_eq!(value_text(&call(&card)), "unknown (no tool call open)");
    card.call = Some(RunningCall {
        tool: "Bash".into(),
        since: Some(at(2)),
    });
    assert_eq!(value_text(&call(&card)), "Bash for 8m");
}

#[test]
fn a_process_says_whether_its_exit_was_seen() {
    let running = Process {
        role: "child".into(),
        pid: 11,
        parent: None,
        command: ValueState::known("cargo test".into()),
        started_at: Some(at(1)),
        ended_at: None,
        exit_seen: false,
        tool_call: Some("t1".into()),
        cwd: Some("/work/tide".into()),
        used: ValueState::NotRecorded,
    };
    let words = |process: &Process| value_text(&process_state(process, at(10)));
    assert_eq!(
        process_name(&running),
        ("child pid 11".to_owned(), "unknown".to_owned())
    );
    assert_eq!(
        words(&running),
        "running for 9m · tool call t1 · in /work/tide"
    );
    let left = Process {
        ended_at: Some(at(4)),
        tool_call: None,
        ..running.clone()
    };
    assert_eq!(words(&left), "last watched 6m ago · in /work/tide");
    let ended = Process {
        exit_seen: true,
        ..left
    };
    assert_eq!(words(&ended), "ended 6m ago · in /work/tide");
    let unknown = Process {
        started_at: None,
        tool_call: None,
        cwd: None,
        ..running
    };
    assert_eq!(words(&unknown), "running");
}
