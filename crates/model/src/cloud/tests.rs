use super::*;
use crate::price::Unpriced;
use crate::{Catalog, Json, Usage};
use serde_json::json;
use std::collections::BTreeMap;

/// The lines both products test the exchange with.
const SHARED: &str =
    include_str!("../../../../examples/sources/cloud-session/shared-exchange/input.jsonl");

fn shared() -> Vec<Json> {
    SHARED
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn sessions(lines: &[Json]) -> BTreeMap<String, CloudSession> {
    let mut by_session = BTreeMap::<String, Vec<Line>>::new();
    for line in lines {
        let line = Line::read(line).unwrap();
        by_session
            .entry(line.session.to_string())
            .or_default()
            .push(line);
    }
    by_session
        .into_iter()
        .map(|(id, lines)| (id, CloudSession::of(lines).unwrap()))
        .collect()
}

fn session(lines: &[Json]) -> CloudSession {
    let mut sessions = sessions(lines);
    assert_eq!(sessions.len(), 1, "one session");
    sessions.pop_first().unwrap().1
}

/// The third shared line: a Codex session after its follow-up.
fn followed_up() -> Json {
    shared().remove(2)
}

fn turn_ids(session: &CloudSession) -> Vec<&str> {
    session.turns.iter().map(|turn| turn.id.as_str()).collect()
}

fn cloud(n: u32) -> String {
    format!("cloud-{n:032}")
}

const CODEX: &str = "codex:019b8d99-6900-7000-8000-00000000000";

fn only_counted(session: &CloudSession) -> (&Turn, &Receipt) {
    let counted: Vec<_> = session.counted_receipts().collect();
    let [one] = counted[..] else {
        panic!("{:?}: {counted:?}", session.counted);
    };
    one
}

#[test]
fn the_shared_lines_say_the_same_in_every_order_and_however_often_they_arrive() {
    let lines = shared();
    let expected = sessions(&lines);
    let ids: Vec<&str> = expected.keys().map(String::as_str).collect();
    assert_eq!(
        ids,
        [
            "claude-code:session_example0001",
            "claude-code:session_example0002",
            &format!("{CODEX}1"),
            &format!("{CODEX}2"),
            &format!("{CODEX}3"),
            &format!("{CODEX}4"),
        ]
    );
    for shift in 0..lines.len() {
        let mut moved = lines.clone();
        moved.rotate_left(shift);
        assert_eq!(sessions(&moved), expected, "from line {shift} on");
        moved.reverse();
        assert_eq!(sessions(&moved), expected, "backwards from line {shift}");
        moved.extend(lines.iter().cloned());
        assert_eq!(sessions(&moved), expected, "twice from line {shift}");
    }
    let turns: Vec<usize> = expected.values().map(|s| s.turns.len()).collect();
    assert_eq!(turns, [4, 0, 2, 1, 1, 0]);
    assert!(expected.values().all(|s| s.conflicts.is_empty()));
}

#[test]
fn the_last_total_of_a_session_counts_once_and_no_turn_gets_a_difference() {
    let session = session(&shared()[..4]);
    let (turn, receipt) = only_counted(&session);
    assert_eq!(session.counted, Counted::SessionTotal { turn: cloud(2) });
    assert_eq!(turn.id, cloud(2));
    let measured = receipt.measured();
    assert_eq!(
        measured.usage,
        Usage {
            // The cache writes can be a part of the input or not.
            input: None,
            input_including_cache: Some(30_000),
            cached_input: Some(24_000),
            cache_write: Some(1_500),
            output: Some(1_300),
            reasoning: Some(700),
            ..Usage::default()
        }
    );
    assert_eq!(measured.output_including_reasoning, Some(2_000));
    assert_eq!(
        turn.api_equivalent(receipt, Catalog::builtin()),
        Err(Unpriceable::SessionTotal)
    );
}

#[test]
fn missing_counts_keep_their_reason_and_are_never_zero() {
    let all = sessions(&shared());
    let reason = |id: &str| {
        let turn = &all[id].turns[0];
        assert_eq!(turn.usage, None);
        assert_eq!(all[id].counted, Counted::Nothing);
        assert_eq!(all[id].uncounted(turn), Some(turn.gaps["usage"].as_str()));
        turn.gaps["usage"].clone()
    };
    assert_eq!(reason(&format!("{CODEX}2")), "stream_lost");
    assert_eq!(reason(&format!("{CODEX}3")), "zero_placeholder");

    // Zeros the writer did not mark are placeholders as well, and so is an
    // amount of zero beside them.
    let mut line = followed_up();
    for turn in line["turns"].as_array_mut().unwrap() {
        for (_, count) in turn["usage"]["counters"].as_object_mut().unwrap() {
            *count = json!(0);
        }
        turn["amounts"] = json!([
            {"kind": "estimate", "value": "0.00", "unit": "USD", "reported_by": "example"},
            {"kind": "billed", "value": "0.10", "unit": "USD", "reported_by": "example"},
        ]);
    }
    let session = session(&[line]);
    for turn in &session.turns {
        assert_eq!(turn.usage, None);
        assert_eq!(turn.gaps["usage"], "zero_placeholder");
        let kinds: Vec<&str> = turn.amounts.iter().map(|a| a.kind.as_str()).collect();
        assert_eq!(kinds, ["billed"]);
    }

    let mut line = followed_up();
    line["turns"][1]["usage"]["counters"] = json!({});
    assert_eq!(
        self::session(&[line]).turns[1].gaps["usage"],
        "not_reported"
    );
}

#[test]
fn two_stores_each_add_what_the_other_does_not_know() {
    let session = &sessions(&shared())["claude-code:session_example0001"];
    let stores: Vec<(&str, u64, Option<&str>)> = session
        .stores
        .iter()
        .map(|s| (s.store.as_str(), s.revision, s.origin.as_deref()))
        .collect();
    assert_eq!(
        stores,
        [
            ("00000000000000000000000000000001", 9, Some("launched")),
            ("00000000000000000000000000000002", 3, Some("adopted")),
        ]
    );
    assert_eq!(turn_ids(session), [cloud(5), cloud(6), cloud(7), cloud(8)]);
    assert_eq!(session.turns[2].submission.as_deref(), Some("uncertain"));
    // The store that adopted it does not know the base the other one does.
    assert_eq!(
        session.base.as_ref().unwrap().branch.as_deref(),
        Some("main")
    );
    assert!(!session.gaps.contains_key("base"));
    assert_eq!(session.gaps["created"], "not_reported");

    assert_eq!(
        session.counted,
        Counted::Turns {
            turns: vec![cloud(8)]
        }
    );
    let reasons: Vec<Option<&str>> = session.turns.iter().map(|t| session.uncounted(t)).collect();
    let none = Some("not_reported");
    assert_eq!(reasons, [none, none, none, None]);
    let (turn, receipt) = only_counted(session);
    assert_eq!(turn.requested_model.as_deref(), Some("example-large"));
    assert_eq!(turn.observed_model.as_deref(), Some("example-small"));
    let measured = receipt.measured();
    assert_eq!(measured.usage.input, Some(500));
    assert_eq!(measured.usage.input_including_cache, Some(5_100));
    assert_eq!(measured.usage.output, Some(250));
    // Its model is in no price list, and the requested one stands for nothing.
    assert_eq!(
        turn.api_equivalent(receipt, Catalog::builtin()),
        Err(Unpriceable::Unpriced {
            reason: Unpriced::UnknownModel
        })
    );
}

#[test]
fn a_smaller_total_after_a_later_turn_is_a_conflict_and_counts_nothing() {
    let mut line = followed_up();
    line["turns"][1]["usage"]["counters"]["output_tokens"] = json!(700);
    let session = session(&[line]);
    assert_eq!(
        session.counted,
        Counted::Conflicting {
            conflicts: vec![Conflict::Decreasing {
                counter: "output_tokens".into(),
                earlier: cloud(1),
                before: 800,
                later: cloud(2),
                after: 700,
            }]
        }
    );
    assert_eq!(session.counted_receipts().count(), 0);
    // Both receipts are kept, and each turn says why it counts nothing.
    assert_eq!(session.receipts().count(), 2);
    for turn in &session.turns {
        assert_eq!(session.uncounted(turn), Some("conflict"));
    }
}

#[test]
fn a_session_total_and_a_single_turn_are_never_added() {
    let mut line = followed_up();
    line["turns"][0]["usage"]["scope"] = json!("turn");
    let session = session(&[line]);
    assert_eq!(
        session.counted,
        Counted::Conflicting {
            conflicts: vec![Conflict::Scopes {
                session_totals: vec![cloud(2)],
                turns: vec![cloud(1)],
            }]
        }
    );
    // A scope in a word not known here is kept and not counted.
    let mut line = followed_up();
    line["turns"][0]["usage"] = Json::Null;
    line["turns"][1]["usage"]["scope"] = json!("half_a_turn");
    let session = self::session(&[line]);
    assert_eq!(
        session.turns[1].usage.as_ref().unwrap().scope,
        Scope::Unknown
    );
    assert_eq!(session.counted, Counted::Nothing);
    assert_eq!(session.uncounted(&session.turns[1]), Some("unknown_scope"));
}

/// The follow-up as a second store states it, which lists no other turn.
fn other_store(line: &Json) -> (Json, Json) {
    let mut first = line.clone();
    let mut second = line.clone();
    first["turns"].as_array_mut().unwrap().truncate(1);
    second["turns"].as_array_mut().unwrap().remove(0);
    second["store"] = json!("00000000000000000000000000000002");
    (first, second)
}

#[test]
fn totals_from_two_stores_are_ordered_by_when_their_turns_ended() {
    let (first, second) = other_store(&followed_up());
    for lines in [
        [first.clone(), second.clone()],
        [second.clone(), first.clone()],
    ] {
        let session = session(&lines);
        assert_eq!(turn_ids(&session), [cloud(1), cloud(2)]);
        assert_eq!(session.counted, Counted::SessionTotal { turn: cloud(2) });
    }
    let mut untimed = second;
    untimed["turns"][0]["times"]["ended"] = Json::Null;
    let session = session(&[first, untimed]);
    assert_eq!(
        session.counted,
        Counted::Conflicting {
            conflicts: vec![Conflict::Order {
                turns: vec![cloud(1), cloud(2)],
            }]
        }
    );
}

#[test]
fn a_turn_the_launching_store_never_saw_is_in_the_total_and_gets_no_share_of_it() {
    let launched = followed_up();
    let mut elsewhere = launched.clone();
    elsewhere["store"] = json!("00000000000000000000000000000002");
    let unseen = &mut elsewhere["turns"][1];
    unseen["id"] = json!(cloud(3));
    unseen["times"] = json!({"requested": {"at": "2026-01-05T10:25:00Z", "source": "local"},
        "ended": {"at": "2026-01-05T10:30:00Z", "source": "local"}});
    unseen["usage"] = Json::Null;
    unseen["gaps"]["usage"] = json!("not_observed");
    let mut after = unseen.clone();
    after["id"] = json!(cloud(4));
    after["times"] = json!({"requested": {"at": "2026-01-05T11:30:00Z", "source": "local"}});
    elsewhere["turns"].as_array_mut().unwrap().push(after);

    let alone = session(std::slice::from_ref(&launched));
    let both = session(&[elsewhere, launched]);
    assert_eq!(turn_ids(&both), [cloud(1), cloud(3), cloud(2), cloud(4)]);
    // The provider's total is the same one, once, however many turns it
    // turns out to cover.
    assert_eq!(only_counted(&both).1, only_counted(&alone).1);
    assert_eq!(both.counted, Counted::SessionTotal { turn: cloud(2) });
    let reasons: Vec<Option<&str>> = both.turns.iter().map(|t| both.uncounted(t)).collect();
    assert_eq!(reasons, [None, None, None, Some("not_observed")]);
    assert_eq!(both.turns[1].usage, None);
}

#[test]
fn a_joined_session_reads_back_as_it_was_stored() {
    let mut conflicting = followed_up();
    conflicting["turns"][0]["usage"]["scope"] = json!("turn");
    conflicting["turns"][0]["provider_ref"] = json!({"kind": "message", "id": "msg-example"});
    let mut restored = conflicting.clone();
    restored["turns"][1]["outcome"] = json!("failed");
    let conflicting = session(&[conflicting, restored]);
    assert_eq!(conflicting.conflicts.len(), 2);
    let mut all: Vec<CloudSession> = sessions(&shared()).into_values().collect();
    all.push(conflicting);
    for session in all {
        let stored = serde_json::to_string(&session).unwrap();
        assert_eq!(
            serde_json::from_str::<CloudSession>(&stored).unwrap(),
            session
        );
    }
}

#[test]
fn a_restored_store_that_uses_a_revision_again_is_a_conflict_that_loses_no_turn() {
    let before = followed_up();
    let mut after = before.clone();
    after["turns"][1]["id"] = json!(cloud(3));
    after["turns"][1]["times"]["ended"]["at"] = json!("2026-01-05T12:00:00Z");
    let expected = vec![Conflict::Revision {
        store: "00000000000000000000000000000001".into(),
        revision: 11,
        lines: 2,
    }];
    let session = session(&[before.clone(), after.clone()]);
    assert_eq!(session.conflicts, expected);
    assert_eq!(turn_ids(&session), [cloud(1), cloud(2), cloud(3)]);
    assert_eq!(session, self::session(&[after.clone(), before.clone()]));

    // Its next revision stands and still lacks what the first history had.
    let mut later = after;
    later["revision"] = json!(12);
    let session = self::session(&[later.clone(), before.clone()]);
    assert_eq!(
        session.conflicts,
        [Conflict::LostTurn {
            store: "00000000000000000000000000000001".into(),
            revision: 12,
            turn: cloud(2),
        }]
    );
    assert_eq!(turn_ids(&session), [cloud(1), cloud(2), cloud(3)]);

    // A restored store under a new name keeps both histories without one.
    let mut renamed = later;
    renamed["store"] = json!("00000000000000000000000000000003");
    renamed["revision"] = json!(2);
    let session = self::session(&[renamed, before]);
    assert_eq!(session.conflicts, []);
    assert_eq!(turn_ids(&session), [cloud(1), cloud(2), cloud(3)]);
}

#[test]
fn values_two_lines_state_differently_do_not_stand() {
    let line = followed_up();
    let mut other = line.clone();
    other["store"] = json!("00000000000000000000000000000002");
    other["turns"][1]["outcome"] = json!("failed");
    other["turns"][0]["usage"]["counters"]["input_tokens"] = json!(12_001);
    let session = session(&[line, other]);
    let fields: Vec<(Option<&str>, &str, usize)> = session
        .conflicts
        .iter()
        .map(|conflict| match conflict {
            Conflict::Field {
                turn,
                field,
                stated,
            } => (turn.as_deref(), field.as_str(), stated.len()),
            other => panic!("{other:?}"),
        })
        .collect();
    let (one, two) = (cloud(1), cloud(2));
    assert_eq!(
        fields,
        [
            (Some(one.as_str()), "usage", 2),
            (Some(two.as_str()), "outcome", 2)
        ]
    );
    assert_eq!(session.turns[1].outcome, None);
    assert_eq!(session.turns[1].gaps["outcome"], "conflict");
    assert_eq!(session.turns[0].usage, None);
    assert_eq!(session.turns[0].gaps["usage"], "conflict");
    // Both agree on the total after the later turn, which stands and covers
    // what the earlier one used.
    assert_eq!(session.counted, Counted::SessionTotal { turn: two });
    assert_eq!(session.uncounted(&session.turns[0]), None);
}

#[test]
fn an_answer_that_arrived_settles_an_uncertain_submission() {
    let mut lost = followed_up();
    lost["turns"][1]["submission"] = json!("uncertain");
    lost["turns"][1]["outcome"] = Json::Null;
    lost["turns"][1]["gaps"]["outcome"] = json!("stream_lost");
    let mut resumed = followed_up();
    resumed["store"] = json!("00000000000000000000000000000002");
    let session = session(&[lost, resumed]);
    let turn = &session.turns[1];
    assert_eq!(turn.submission.as_deref(), Some("accepted"));
    assert_eq!(turn.outcome.as_deref(), Some("completed"));
    assert!(!turn.gaps.contains_key("outcome"));
    assert_eq!(session.conflicts, []);
}

#[test]
fn what_was_seen_last_of_a_branch_stands_with_its_own_time() {
    let earlier = followed_up();
    let mut later = earlier.clone();
    later["store"] = json!("00000000000000000000000000000002");
    let delivery = &mut later["deliveries"][0];
    delivery["head"] = Json::Null;
    delivery["changed"] = json!(false);
    delivery["observed"]["at"] = json!("2026-01-06T09:00:00Z");
    delivery["pull_request"]["state"] = json!("merged");
    delivery["last_change"] = Json::Null;
    delivery["checks"] = Json::Null;
    later["activity"]["state"] = json!("active");
    later["activity"]["observed"]["at"] = json!("2026-01-05T11:01:00Z");
    let session = session(&[later, earlier]);
    let [delivery] = &session.deliveries[..] else {
        panic!("{:?}", session.deliveries);
    };
    assert_eq!((&delivery.head, delivery.changed), (&None, Some(false)));
    let twos = "2".repeat(40);
    assert_eq!(delivery.last_change.as_ref().unwrap().head, twos);
    let pull = delivery.pull_request.as_ref().unwrap();
    assert_eq!((pull.number, pull.state.as_deref()), (7, Some("merged")));
    assert_eq!(delivery.checks.as_ref().unwrap().state, "passing");
    assert_eq!(session.activity.as_ref().unwrap().state, "idle");
}

#[test]
fn a_providers_own_id_of_a_turn_can_come_with_a_later_writer() {
    // Older lines leave the field out. A line that states it under the same
    // revision, or states that it is not known, says nothing different.
    let old = followed_up();
    let mut unknown = old.clone();
    let mut known = old.clone();
    for turn in unknown["turns"].as_array_mut().unwrap() {
        turn["provider_ref"] = Json::Null;
        turn["gaps"]["provider_ref"] = json!("not_reported");
    }
    known["turns"][1]["provider_ref"] = json!({"kind": "turn", "id": "turn-example-2"});
    let session = session(&[old, unknown, known.clone()]);
    assert_eq!(session.conflicts, []);
    assert_eq!(session.turns[0].provider_ref, None);
    assert_eq!(session.turns[0].gaps["provider_ref"], "not_reported");
    let reference = session.turns[1].provider_ref.as_ref().unwrap();
    assert_eq!(
        (reference.kind.as_str(), reference.id.as_str()),
        ("turn", "turn-example-2")
    );
    let mut other = known.clone();
    other["turns"][1]["provider_ref"]["id"] = json!("turn-example-3");
    let session = self::session(&[known, other]);
    assert!(matches!(
        &session.conflicts[..],
        [Conflict::Revision { .. }, Conflict::Field { field, .. }] if field == "provider_ref"
    ));
}

#[test]
fn a_line_that_names_no_session_store_or_revision_is_refused() {
    let refused = |change: &dyn Fn(&mut Json)| {
        let mut line = followed_up();
        change(&mut line);
        Line::read(&line).unwrap_err()
    };
    assert_eq!(
        refused(&|line| line["schema"] = json!("hosted-session/2")),
        "a line of another schema"
    );
    assert_eq!(
        refused(&|line| line["provider"] = json!("example")),
        "an unknown provider"
    );
    for id in [
        "session_example0001",
        "not-an-id",
        "",
        "019b8d99-6900-7000-8000",
    ] {
        assert_eq!(
            refused(&|line| line["session_id"] = json!(id)),
            "a session ID that is not one of the provider's",
            "{id}"
        );
    }
    let mut claude = shared().remove(6);
    for id in [
        "019b8d99-6900-7000-8000-000000000001",
        "session_",
        "session_a/b",
        "session_a b",
        "https://claude.ai/code/session_example0001",
    ] {
        claude["session_id"] = json!(id);
        assert!(Line::read(&claude).is_err(), "{id}");
    }
    claude["session_id"] = json!("cse_example0001");
    assert_eq!(
        Line::read(&claude).unwrap().session.to_string(),
        "claude-code:session_example0001"
    );
    assert_eq!(refused(&|line| line["store"] = json!("")), "no store named");
    assert_eq!(refused(&|line| line["revision"] = json!(-1)), "no revision");
}

#[test]
fn a_value_that_is_not_one_of_its_field_is_missing_and_the_rest_is_read() {
    let mut line = followed_up();
    line["surprise"] = json!({"new": true});
    line["created"] = json!("yesterday");
    line["repository"] = json!("not a repository");
    line["activity"]["observed"]["at"] = json!("soon");
    line["turns"][1]["times"]["ended"]["at"] = json!("2026-01-05T11:00:00");
    line["turns"][1]["outcome"] = json!("abandoned");
    line["turns"][1]["usage"]["counters"]["output_tokens"] = json!("many");
    line["turns"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind": "task"}));
    let session = session(&[line]);
    assert_eq!(session.created, None);
    assert_eq!(session.gaps["created"], "malformed");
    assert_eq!(session.gaps["repository"], "malformed");
    assert_eq!(session.activity.as_ref().unwrap().observed, None);
    assert_eq!(turn_ids(&session), [cloud(1), cloud(2)]);
    let turn = &session.turns[1];
    assert_eq!(turn.ended, None);
    assert_eq!(turn.gaps["times.ended"], "malformed");
    // A word not known here stays as written. It is no success.
    assert_eq!(turn.outcome.as_deref(), Some("abandoned"));
    assert_eq!(turn.gaps["usage.counters.output_tokens"], "malformed");
    let measured = turn.usage.as_ref().unwrap().measured();
    assert_eq!(measured.usage.output, None);
    assert_eq!(measured.usage.input_including_cache, Some(30_000));
}

/// A turn receipt on a model, with counters the provider counts apart.
fn receipt(model: &str, counters: Json) -> (CloudSession, Catalog) {
    let mut line = shared().remove(9);
    line["turns"][0]["model"]["observed"] = json!(model);
    line["turns"][0]["usage"]["counters"] = counters;
    let prices = json!({"version": "test", "models": {
        "flat": {"input": 3, "cached_input": 0.3, "cache_write": 3.75, "output": 15},
        "stepped": {"input": 3, "cached_input": 0.3, "cache_write": 3.75, "output": 15,
            "long": {"above": 200000, "input": 6, "cached_input": 0.6, "cache_write": 7.5, "output": 22.5}},
        "uncached": {"input": 1, "output": 2},
    }});
    (session(&[line]), serde_json::from_value(prices).unwrap())
}

fn price(model: &str, counters: Json) -> Result<i64, Unpriceable> {
    let (session, catalog) = receipt(model, counters);
    let turn = &session.turns[0];
    turn.api_equivalent(turn.usage.as_ref().unwrap(), &catalog)
}

#[test]
fn a_turn_is_priced_from_the_model_that_ran_and_only_when_its_price_is_sure() {
    let counters = json!({"input_tokens": 500, "cache_read_input_tokens": 4000,
        "cache_creation_input_tokens": 600, "output_tokens": 250});
    // 500·3 + 4000·0.3 + 600·3.75 + 250·15 micro-USD.
    assert_eq!(price("flat", counters.clone()), Ok(8_700_000));
    assert_eq!(price("stepped", counters.clone()), Ok(8_700_000));
    assert_eq!(
        price("uncached", counters.clone()),
        Err(Unpriceable::Unpriced {
            reason: Unpriced::NoRate {
                tokens: crate::price::TokenKind::CachedInput
            }
        })
    );
    // Together its prompts pass the size at which the price rises. Nothing
    // says whether one of them does.
    let long = json!({"input_tokens": 200_001, "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0, "output_tokens": 1});
    assert_eq!(price("stepped", long.clone()), Err(Unpriceable::PromptSize));
    assert_eq!(price("flat", long), Ok(600_018_000));
    let unnamed = json!({"input_tokens": 1, "cache_read_input_tokens": 1,
        "output_tokens": 1, "audio_tokens": 1});
    assert_eq!(price("flat", unnamed), Err(Unpriceable::OtherCounter));
    let unsplit = json!({"input_tokens": 1, "output_tokens": 1});
    assert_eq!(price("flat", unsplit), Err(Unpriceable::CacheSplit));

    let (mut session, catalog) = receipt("flat", counters);
    session.turns[0].observed_model = None;
    let turn = &session.turns[0];
    assert_eq!(
        turn.api_equivalent(turn.usage.as_ref().unwrap(), &catalog),
        Err(Unpriceable::Unpriced {
            reason: Unpriced::NoModel
        })
    );
}

#[test]
fn a_session_at_a_provider_is_told_from_a_local_one_by_its_id() {
    let of = |id: &str| {
        let id = SessionId::parse(id).unwrap();
        Provider::of(&id).map(|(provider, native)| (provider, native.to_owned()))
    };
    let thread = "019b8d99-6900-7000-8000-000000000001";
    assert_eq!(
        of(&format!("codex:{thread}")),
        Some((Provider::Codex, thread.to_owned()))
    );
    assert_eq!(
        of("claude-code:session_example0001"),
        Some((Provider::Claude, "session_example0001".to_owned()))
    );
    assert_eq!(of(&format!("claude-code:{thread}")), None);
    assert_eq!(of("codex-cloud:task_e_example"), None);
}

#[test]
fn hosted_figures_price_only_distinct_receipts_and_keep_partial_coverage() {
    let (mut measured, catalog) = receipt(
        "flat",
        json!({
            "input_tokens":500, "cache_read_input_tokens":4000,
            "cache_creation_input_tokens":600, "output_tokens":250
        }),
    );
    let priced = measured.hosted_usage(&catalog);
    assert_eq!(priced.counted_receipts, 1);
    assert_eq!(priced.priced_turns, 1);
    assert_eq!(priced.api_equivalent_nusd, Some(8_700_000));
    assert_eq!(priced.input_including_cache, Some(5100));
    assert_eq!(priced.output_including_reasoning, Some(250));
    measured.turns[0].observed_model = None;
    let unknown = measured.hosted_usage(&catalog);
    assert_eq!(unknown.api_equivalent_nusd, None);
    assert_eq!(unknown.priced_turns, 0);
    assert!(unknown.unpriced.contains(&Unpriceable::Unpriced {
        reason: Unpriced::NoModel
    }));

    let lines = shared();
    let joined = sessions(&lines);
    let cumulative = joined[&format!("{CODEX}1")].hosted_usage(&catalog);
    assert!(cumulative.session_total);
    assert_eq!(cumulative.counted_receipts, 1);
    assert_eq!(cumulative.api_equivalent_nusd, None);
    // The total does not say whether cache writes are included.
    assert_eq!(cumulative.input_including_cache, None);
    assert_eq!(cumulative.output_including_reasoning, Some(2000));
    let partial = joined["claude-code:session_example0001"].hosted_usage(&catalog);
    assert_eq!(
        (partial.stores, partial.turns, partial.uncovered_turns),
        (2, 4, 3)
    );
    assert_eq!(partial.input_including_cache, Some(5100));
    let repeated = sessions(&[lines.clone(), lines].concat());
    assert_eq!(
        partial,
        repeated["claude-code:session_example0001"].hosted_usage(&catalog)
    );
}
