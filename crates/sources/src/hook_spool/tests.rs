use super::*;
use crate::parse::run;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn lines(records: &[Json]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in records {
        out.extend(serde_json::to_vec(r).unwrap());
        out.push(b'\n');
    }
    out
}

#[test]
fn each_line_is_an_event_on_the_harness_session() {
    let input = lines(&[
        json!({"event_id": "e1", "event": "SessionStart", "session_id": "s1",
               "at_ns": "1790670708000000000", "provider": "claude-code",
               "payload": {"session_id": "s1", "cwd": "/repo", "hook_event_name": "SessionStart",
                           "source": "startup"}}),
        json!({"event_id": "e2", "event": "PreToolUse", "at_ns": "1790531444000000000",
               "provider": "claude-code", "session_id": "s1",
               "payload": {"tool_name": "Bash", "tool_input": {"command": "ls"}}}),
        json!({"event_id": "e3", "event": "Stop", "provider": "codex", "payload": {}}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    let kinds: Vec<&str> = step
        .output
        .events
        .iter()
        .map(|e| e.event.kind.as_str())
        .collect();
    assert_eq!(kinds, ["hook_session_start", "hook_pre_tool_use"]);
    let pre = &step.output.events[1];
    assert_eq!(
        pre.event.session.as_ref().unwrap().to_string(),
        "claude-code:s1"
    );
    assert_eq!(pre.event.data["event_id"], "e2");
    assert_eq!(pre.event.data["tool_input"]["command"], "ls");
    let (start, end) = pre.event.range.unwrap();
    assert_eq!(&input[start as usize..end as usize], {
        let first_len = input.iter().position(|&b| b == b'\n').unwrap() + 1;
        let second_len = input[first_len..].iter().position(|&b| b == b'\n').unwrap();
        &input[first_len..first_len + second_len]
    });
    assert!(
        step.output.sessions.is_empty(),
        "a hook line made a session"
    );
    assert_eq!(step.counts.skipped["Stop: event names no session"], 1);
    assert_eq!(step.counts.records, 3);
}

#[test]
fn unreadable_hook_payload_has_its_recorded_reason() {
    let input = lines(&[
        json!({"event_id":"e1", "event":"Stop", "provider":"claude-code",
            "unreadable_payload":{"bytes_base64":"/w==", "reason":"hook payload is not JSON"}}),
        json!({"event_id":"e2", "event":"Stop", "provider":"claude-code",
            "session_id":"s1", "payload":{"cwd":"/repo"}}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    assert_eq!(step.counts.unreadable["Stop: hook payload is not JSON"], 1);
    assert!(step.counts.unread_fields.is_empty());
    let [event] = &step.output.events[..] else {
        panic!("unexpected events: {:?}", step.output.events);
    };
    assert_eq!(event.event.data["event_id"], "e2");
    assert_eq!(event.event.data["cwd"], "/repo");
}

#[test]
fn recognizes_canonical_ndjson_only() {
    assert!(recognize(
        Path::new("/s/polylogue/hooks/4242.ndjson"),
        b"{\"event_id\":\"a0\""
    ));
    assert!(recognize(
        Path::new("/s/polylogue/hooks/process/boot.ndjson"),
        b"{\"at_ns\":\"1792400000123456789\""
    ));
    assert!(!recognize(
        Path::new("/s/polylogue/hooks/claude-code-s1.jsonl"),
        b"{\"event_type\": \"SessionStart\""
    ));
    assert!(!recognize(
        Path::new("/s/hooks/pending/2026-09-27/e1.json"),
        b"{\"event_id\":\"e1\""
    ));
    assert!(!recognize(
        Path::new("/s/polylogue/hooks/x.ndjson"),
        b"{\"type\": \"user\""
    ));
}

/// The line `polylogue hook` writes (crates/polylogue/src/hook.rs).
#[test]
fn the_hook_commands_lines_are_read() {
    let input = lines(&[json!({
        "at_ns": "1792400000123456789", "event": "PreToolUse", "harness_pid": 4242,
        "provider": "claude-code",
        "payload": {"session_id": "s9", "cwd": "/repo", "tool_name": "Bash"}
    })]);
    assert!(recognize(
        Path::new("/s/polylogue/hooks/4242.ndjson"),
        &input[..40]
    ));
    let mut parser_state = NoState::default();
    let step = run(&HookSpool::default(), &mut parser_state, &input, 0).unwrap();
    let e = &step.output.events[0];
    assert_eq!(e.event.kind, "hook_pre_tool_use");
    assert_eq!(
        e.event.session.as_ref().unwrap().to_string(),
        "claude-code:s9"
    );
    assert_eq!(e.event.at.unwrap().unix_ms(), 1_792_400_000_123);
    assert!(
        step.counts.unread_fields.is_empty(),
        "{:?}",
        step.counts.unread_fields
    );
}

/// Two invocations of the hook with the same payload are two events; the
/// line's own time and process tell them apart.
#[test]
fn each_invocation_carries_its_own_time_and_process() {
    let line = |at_ns: &str| {
        json!({"at_ns": at_ns, "event": "PreToolUse", "harness_pid": 4242, "provider": "claude-code",
               "session_id": "s9", "payload": {"session_id": "s9", "tool_name": "Bash"}})
    };
    let input = lines(&[line("1792400000123456789"), line("1792400000123456790")]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    let [first, second] = &step.output.events[..] else {
        panic!("{:?}", step.output.events)
    };
    assert_ne!(
        first.event.at, second.event.at,
        "source nanosecond observations remain distinct"
    );
    assert_eq!(
        first.event.at.unwrap().unix_ms(),
        second.event.at.unwrap().unix_ms()
    );
    assert_eq!(first.event.data["at_ns"], "1792400000123456789");
    assert_eq!(second.event.data["at_ns"], "1792400000123456790");
    assert_eq!(first.event.data["harness_pid"], 4242);
    assert_eq!(first.event.data["tool_name"], "Bash");
    assert_ne!(first.event.data, second.event.data);
}

#[test]
fn work_live_events_keep_their_hook_record_range() {
    let git =
        json!({"common_dir":"/synthetic/.git","root_commits":["abc"],"head":"def","branch":null});
    let terminal = json!({"host":"synthetic","adapter":"kitty","process_id":22,"window_id":"4","parent_process_id":1,"boot_id":"boot"});
    let input = lines(&[
        json!({"event_id":"native-one","event":"SessionStart","provider":"codex","session_id":"session","at_ns":"1000000",
        "git_identity":git,"terminal_identity":terminal,"boot_id":"boot","repository":"https://example.test/project.git",
        "unstated":["optional observation unavailable"],
        "harness_usage":{"logical_read_bytes":4096},
        "payload":{"objectives":[{"kind":"task","reference":"demo-1","repository":"https://example.test/project.git"}]}}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    let event = &step.output.events[0];
    assert_eq!(event.event.range, Some((0, input.len() as u64 - 1)));
    assert_eq!(event.event.data["git_identity"], git);
    assert_eq!(event.event.data["terminal_identity"], terminal);
    assert_eq!(event.event.data["objectives"][0]["reference"], "demo-1");
    assert_eq!(event.event.data["boot_id"], "boot");
    assert_eq!(
        event.event.data["unstated"],
        json!(["optional observation unavailable"])
    );
    assert_eq!(
        event.event.data["harness_usage"]["logical_read_bytes"],
        4096
    );
    assert!(step.output.sessions.is_empty());
}

#[test]
fn nanosecond_times_keep_quality_and_unknown_clock() {
    use polylogue_model::{Precision, TimeQuality};
    let input = lines(&[
        json!({"event":"Stop","provider":"codex","session_id":"s","at_ns":"1792400000123456789"}),
        json!({"event":"Stop","provider":"codex","session_id":"s"}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    let event = &step.output.events[0];
    assert_eq!(event.event.at.unwrap().unix_ns(), 1792400000123456789);
    assert_eq!(event.event.at_quality, TimeQuality::Captured);
    assert_eq!(event.event.at_precision, Some(Precision::Instant));
    assert_eq!(event.event.data["at_ns"], "1792400000123456789");
    assert_eq!(step.output.events[1].event.at, None);
    assert_eq!(step.output.events[1].event.at_quality, TimeQuality::Unknown);
}

fn emission_line() -> Json {
    json!({"event_id":"emission1", "event":CONTEXT_EMITTED,
        "provider":"claude-code", "session_id":"s1", "at_ns":"1792400000123456789",
        "payload":{"invocation":"invocation1", "session":"claude-code:s1",
            "hook_event":"SessionStart", "deliveries":["delivery:receipt1", "delivery:receipt2"]}})
}

#[test]
fn hook_emission_keeps_producer_references() {
    let line = emission_line();
    let bytes = lines(&[line]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &bytes, 0).unwrap();
    let [event] = &step.output.events[..] else {
        panic!("one emission event")
    };
    assert_eq!(event.event.data["invocation"], "invocation1");
    assert_eq!(event.event.data["session"], "claude-code:s1");
    assert_eq!(event.event.data["hook_event"], "SessionStart");
    assert_eq!(
        event.event.data["deliveries"],
        json!(["delivery:receipt1", "delivery:receipt2"])
    );
    assert_eq!(event.event.data["event_id"], "emission1");
    assert!(step.output.messages.is_empty());
}

/// Lines a later build's hook writes, from that build's rollback fixture:
/// this reader must take every one after a rollback.
#[test]
fn rollback_lines_from_the_next_build_are_read() {
    let input = include_bytes!("rollback-lines.ndjson");
    assert!(recognize(
        Path::new("/home/op/.local/state/polylogue/hooks/4242.ndjson"),
        input
    ));
    for line in input.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        assert!(
            recognize(Path::new("/s/polylogue/hooks/4242.ndjson"), line),
            "{}",
            String::from_utf8_lossy(line)
        );
    }
    let step = run(&HookSpool::default(), &mut NoState::default(), input, 0).unwrap();
    assert_eq!(step.counts.records, 6);
    assert!(
        step.counts.unreadable.is_empty(),
        "{:?}",
        step.counts.unreadable
    );
    let sessions: Vec<String> = step
        .output
        .events
        .iter()
        .map(|e| e.event.session.as_ref().unwrap().to_string())
        .collect();
    assert_eq!(
        sessions,
        [
            "claude-code:rollback-claude",
            "codex:rollback-codex",
            "gemini-cli:rollback-gemini",
            "hermes:rollback-hermes@profile-caa890356da51a01",
            "claude-code:rollback-claude",
        ]
    );
    let kinds: Vec<&str> = step
        .output
        .events
        .iter()
        .map(|e| e.event.kind.as_str())
        .collect();
    assert_eq!(
        kinds,
        [
            "hook_session_start",
            "hook_pre_tool_use",
            "hook_after_tool",
            "hook_pre_llm_call",
            "hook_context_emitted",
        ]
    );
    assert_eq!(
        step.counts.skipped["Notification: event names no session"],
        1
    );
    assert_eq!(step.output.events[1].event.data["tool_name"], "shell");
    assert_eq!(
        step.output.events[0].event.data["event_id"],
        "019b7600-0000-7000-8000-000000000001"
    );
}

#[test]
fn process_and_registry_lines_are_live_events() {
    let input = lines(&[
        json!({"at_ns": "1790531444000000000", "route": "process", "event": "RootGone",
               "provider": "claude-code", "session_id": "s1",
               "payload": {"pid": 41, "start": 900, "boot_id": "b1"}}),
        json!({"at_ns": "1790531445000000000", "route": "registry", "event": "Status",
               "provider": "codex", "session_id": "t1",
               "payload": {"status": "busy", "pid": 42, "start": 901, "boot_id": "b1"}}),
        json!({"at_ns": "1790531446000000000", "route": "elsewhere", "event": "Status",
               "provider": "codex", "session_id": "t1", "payload": {}}),
        json!({"at_ns": "1790531447000000000", "event": "PreToolUse", "harness_pid": 42,
               "harness_start": 901, "boot_id": "b1", "provider": "claude-code",
               "session_id": "s1", "payload": {"tool_name": "Edit"}}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    let kinds: Vec<&str> = step
        .output
        .events
        .iter()
        .map(|e| e.event.kind.as_str())
        .collect();
    assert_eq!(
        kinds,
        ["process_root_gone", "registry_status", "hook_pre_tool_use"]
    );
    assert_eq!(step.output.events[0].event.data["pid"], 41);
    assert_eq!(step.output.events[1].event.data["status"], "busy");
    // The hook line keeps the whole process identity.
    assert_eq!(step.output.events[2].event.data["harness_start"], 901);
    assert_eq!(step.counts.records, 4);
    for kind in &kinds {
        assert!(polylogue_model::live::is_live_event(kind), "{kind}");
    }
}

#[test]
fn a_provider_or_route_that_is_not_a_string_is_unreadable() {
    let input = lines(&[
        json!({"event": "Stop", "session_id": "s", "provider": 3, "at_ns": "1792400000123456789"}),
        json!({"event": "Status", "session_id": "s", "provider": "claude-code", "route": 5}),
        json!({"event": "Stop", "session_id": "s", "at_ns": "1792400000123456789"}),
    ]);
    let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
    assert!(step.output.events.is_empty());
    assert_eq!(step.counts.unreadable.len(), 3);
    assert_eq!(step.counts.unreadable["Stop: provider is not a string"], 1);
    assert_eq!(step.counts.unreadable["Status: route is not a string"], 1);
    assert_eq!(step.counts.unreadable["Stop: no provider"], 1);
}

#[test]
fn archived_hook_layouts_read_stated_time_provider_and_source_range() {
    let payload = lines(&[json!({
        "event_type": "PreToolUse", "event": "Stop", "event_id": "invocation-1",
        "timestamp": "2026-02-01T00:00:00.123Z", "observed_at_ms": 1769904001000u64,
        "repo_state": {"branch": "topic"},
        "payload": {"session_id": "red", "tool_name": "Read"},
    })]);

    for path in [
        "/archive/hooks/claude-code-red.jsonl",
        "/archive/hooks/carriers/claude-code/2026-02-01/part.ndjson",
    ] {
        let parser = open(Path::new(path)).unwrap();
        let ([step], _) = parser
            .steps(None, &payload, 0, false)
            .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
            .unwrap();
        let [event] = step.output.events.as_slice() else {
            panic!("expected one event from {path}");
        };
        assert_eq!(
            event.event.session.as_ref().unwrap().to_string(),
            "claude-code:red"
        );
        assert_eq!(event.event.kind, "hook_pre_tool_use");
        assert_eq!(event.event.at.unwrap().unix_ms(), 1_769_904_000_123);
        assert_eq!(event.event.range, Some((0, payload.len() as u64 - 1)));
        assert_eq!(event.event.data["repo_state"]["branch"], "topic");
    }

    let parser = open(Path::new("/state/polylogue/hooks/123.ndjson")).unwrap();
    let ([step], _) = parser
        .steps(None, &payload, 0, false)
        .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one step"), state))
        .unwrap();
    assert_eq!(step.counts.unreadable["Stop: no provider"], 1);
    assert!(step.output.events.is_empty());
}

#[test]
fn both_prompt_payload_spellings_preserve_the_same_session_and_paste_evidence() {
    let prompt = "Check [Pasted text #1]";
    for payload in [
        json!({"sessionId":"s","promptId":"p","hookEventName":"UserPromptSubmit","prompt":prompt}),
        json!({"session_id":"s","prompt_id":"p","hook_event_name":"UserPromptSubmit","prompt":prompt}),
    ] {
        let input =
            lines(&[json!({"event":"UserPromptSubmit","provider":"codex","payload":payload})]);
        let step = run(&HookSpool::default(), &mut NoState::default(), &input, 0).unwrap();
        assert!(step.output.sessions.is_empty() && step.output.messages.is_empty());
        let [row] = step.output.events.as_slice() else {
            panic!("expected one prompt event")
        };
        assert_eq!(row.event.kind, "hook_user_prompt_submit");
        assert_eq!(row.event.session.as_ref().unwrap().to_string(), "codex:s");
        assert_eq!(row.event.range, Some((0, input.len() as u64 - 1)));
        for (name, value) in payload.as_object().unwrap() {
            assert_eq!(&row.event.data[name], value);
        }
    }
}

/// What version 3 stored of a line's fields says what version 4 would, so
/// the lines written before it are not read again. Version 3's declaration
/// was this one without the HEAD logs.
#[test]
fn lines_without_head_logs_take_the_new_version_unread() {
    let line = |extra: Json| {
        let mut line = json!({"event_id":"one","event":"Stop","provider":"codex",
            "session_id":"session","at_ns":1,"boot_id":"boot","later":"unknown",
            "payload":{"harness_usage":1}});
        for (key, value) in extra.as_object().unwrap() {
            line[key.as_str()] = value.clone();
        }
        let step = run(
            &HookSpool::default(),
            &mut NoState::default(),
            &lines(&[line]),
            0,
        )
        .unwrap();
        (
            step.counts.held_fields[0].clone(),
            step.counts.unexpected_fields,
        )
    };
    let version_3 = |now: &polylogue_model::HeldFields| {
        let mut places: Vec<(String, Json)> = serde_json::from_str(&now.declaration).unwrap();
        let mut held: Vec<bool> = (0..places.len())
            .map(|bit| now.held[bit / 8] & (1 << (bit % 8)) != 0)
            .collect();
        let added = places
            .iter()
            .position(|(path, _)| path == "/head_log")
            .unwrap();
        places.remove(added);
        held.remove(added);
        let mut bits = vec![0_u8; held.len().div_ceil(8)];
        for (bit, _) in held.iter().enumerate().filter(|(_, held)| **held) {
            bits[bit / 8] |= 1 << (bit % 8);
        }
        polylogue_model::HeldFields {
            declaration: serde_json::to_string(&places).unwrap(),
            held: bits,
            ..now.clone()
        }
    };
    let [(kind, fields)] = ENVELOPE_CHANGE.fields else {
        panic!("one declaration changed");
    };
    let (held, unexpected) = line(json!({}));
    assert_eq!(held.record_kind, *kind);
    assert_eq!(
        fields.restate(&version_3(&held), unexpected.clone()),
        Some((held, unexpected.clone()))
    );
    // Version 3 kept a line's HEAD logs only as an unexpected value, so such a
    // line is read again.
    let (held, _) = line(json!({"head_log": {"logs": []}}));
    let mut with_log = unexpected;
    with_log[0].path = "/head_log".into();
    with_log[0].json_type = polylogue_model::JsonType::Object;
    assert_eq!(fields.restate(&version_3(&held), with_log), None);
}

#[test]
fn imported_old_envelopes_do_not_relax_live_hooks_or_supply_a_provider() {
    let bytes = lines(&[
        json!({"event_id":"a","event_type":"Stop","session_id":"one","provider":"claude-code"}),
        json!({"event_id":"b","event_type":"Stop","session_id":"two","at_ns":"10000000"}),
        json!({"event_id":"c","event_type":"Stop","event":false,"session_id":"three","provider":"claude-code"}),
    ]);
    for (imported, expected) in [(false, 0), (true, 1)] {
        let parser = open_spool(Path::new("copy.ndjson"), imported).unwrap();
        let (steps, _) = parser.steps(None, &bytes, 0, false).unwrap();
        let [step] = steps.as_slice() else {
            panic!("one step")
        };
        assert_eq!(step.output.events.len(), expected);
        assert_eq!(step.counts.unreadable["?: no event"], 3 - expected as u64);
    }
}
