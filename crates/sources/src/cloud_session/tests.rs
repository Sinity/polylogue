use super::*;
use crate::parse::run;
use polylogue_model::TimeQuality;

const SHARED: &str =
    include_str!("../../../../examples/sources/cloud-session/shared-exchange/input.jsonl");

fn recognized(input: &str) -> bool {
    recognize_lines(Path::new("sessions.jsonl"), &mut input.as_bytes()).unwrap()
}

#[test]
fn an_exchange_file_is_known_by_the_schema_of_its_first_object() {
    assert!(recognized(SHARED));
    // A first line cut short, and a version this build does not read.
    let cut = SHARED[..40].to_owned() + "\n" + SHARED;
    assert!(recognized(&cut));
    assert!(recognized(
        &SHARED.replace("hosted-session/1", "hosted-session/2")
    ));
    for other in [
        "",
        "[]\n",
        "{\"type\":\"thread.started\",\"thread_id\":\"x\"}\n",
        "{\"schema\":\"hosted-sessions\"}\n",
    ] {
        assert!(!recognized(other), "{other}");
    }
    let other_first = "{\"type\":\"system\"}\n".to_owned() + SHARED;
    assert!(!recognized(&other_first));
}

#[test]
fn a_line_is_kept_whole_at_the_time_its_writer_gives() {
    let step = run(&CloudSessions, &mut (), SHARED.as_bytes(), 0).unwrap();
    assert!(step.output.messages.is_empty());
    let lines: Vec<Json> = SHARED
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let events: Vec<&Json> = step
        .output
        .events
        .iter()
        .map(|row| &row.event.data)
        .collect();
    assert_eq!(events, lines.iter().collect::<Vec<_>>());
    for row in &step.output.events {
        assert_eq!(row.event.at_quality, TimeQuality::Captured);
    }
}

#[test]
fn the_receipt_and_snapshot_share_the_thread_clock_without_dating_a_dump_as_work() {
    let mut line: Json = serde_json::from_str(SHARED.lines().next().unwrap()).unwrap();
    let read = |line: &Json| {
        let bytes = format!("{line}\n");
        let step = run(&CloudSessions, &mut (), bytes.as_bytes(), 0).unwrap();
        step.output.sessions[0].source_time()
    };
    let expected = 0x019b8d996900_i64;
    let time = read(&line).unwrap();
    assert_eq!(time.unix_ms(), expected);
    assert_eq!(time.accuracy().quality, TimeQuality::Intrinsic);
    line["as_of"] = "2030-01-01T00:00:00Z".into();
    assert_eq!(read(&line), Some(time));
    line["session_id"] = "019b8d99-6900-4000-8000-000000000001".into();
    assert_eq!(read(&line), None);
    line["provider"] = "claude".into();
    line["session_id"] = "session_example0001".into();
    assert_eq!(read(&line), None);
}

#[test]
fn only_a_named_local_session_is_linked_to_what_it_submitted() {
    let submitted = |kind: &str, harness: &str, id: &str| {
        let mut line: Json = serde_json::from_str(SHARED.lines().next().unwrap()).unwrap();
        line["turns"][0]["kind"] = kind.into();
        line["turns"][0]["launched_by"] = serde_json::json!({"harness": harness, "session_id": id});
        let bytes = line.to_string() + "\n";
        run(&CloudSessions, &mut (), bytes.as_bytes(), 0)
            .unwrap()
            .output
            .links
            .iter()
            .map(|link| (link.kind, link.reason, link.parent.to_string()))
            .collect::<Vec<_>>()
    };
    let parent = "claude-code:example-local-session".to_owned();
    let id = "example-local-session";
    assert_eq!(
        submitted("task", "claude", id),
        [(LinkKind::Spawn, None, parent.clone())]
    );
    assert_eq!(
        submitted("follow_up", "claude", id),
        [(LinkKind::Reference, Some(ReferenceReason::Send), parent)]
    );
    assert_eq!(submitted("task", "example", id), []);
    assert_eq!(submitted("steering", "claude", id), []);
    // A session is not its own launcher.
    assert_eq!(
        submitted("task", "codex", "019b8d99-6900-7000-8000-000000000001"),
        []
    );
}
