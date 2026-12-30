use crate::cloud_snapshot::open;
use polylogue_model::cloud::{CLOUD_RECORD_EVENT, RecordFile};
use polylogue_model::{Alias, Block, Json, Output, RecordCounts};
use serde_json::json;
use std::path::Path;

const SESSION: &str = "session_01SyntheticSnapshot";
/// The session of the client that retrieved the file.
const CLIENT: &str = "77aa0000-0000-4000-8000-0000000000a1";
/// What the session is called where it ran.
const REMOTE: &str = "77aa0000-0000-4000-8000-0000000000b1";
const OF_ITSELF: &str = "the client that retrieved the file wrote it of itself";

fn parse(bytes: &[u8]) -> (Output, RecordCounts) {
    let path = format!("/d/claude/{SESSION}/20260304T100000Z-000000000001.jsonl");
    let mut parser = open(Path::new(&path)).expect("a place for a record");
    let step = crate::export::fixture::parse(&mut parser, bytes).expect("a readable transcript");
    (step.output, step.counts)
}

fn read(records: &[Json]) -> (Output, RecordCounts) {
    parse(lines(records).as_bytes())
}

fn lines(records: &[Json]) -> String {
    records.iter().map(|record| format!("{record}\n")).collect()
}

fn record(uuid: &str, parent: Option<&str>, more: Json) -> Json {
    let mut record = json!({
        "uuid": uuid,
        "parentUuid": parent,
        "sessionId": CLIENT,
        "timestamp": "2026-03-04T09:00:00.000Z",
        "entrypoint": "cli",
    });
    let more = more.as_object().expect("an object").clone();
    record.as_object_mut().expect("an object").extend(more);
    record
}

fn prompt(uuid: &str, parent: Option<&str>, text: &str) -> Json {
    record(
        uuid,
        parent,
        json!({"type": "user", "message": {"role": "user", "content": text}}),
    )
}

fn answer(uuid: &str, parent: &str, model: &str, text: &str) -> Json {
    record(
        uuid,
        Some(parent),
        json!({"type": "assistant", "message": {
            "id": format!("msg_{uuid}"), "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text}],
        }}),
    )
}

fn notice(uuid: &str, parent: &str) -> Json {
    record(
        uuid,
        Some(parent),
        json!({"type": "system", "subtype": "informational", "level": "info",
            "content": "Loaded from the session's last compaction"}),
    )
}

fn copied(mut record: Json) -> Json {
    record["remoteSourced"] = true.into();
    record
}

/// Whose each message is, with its text.
fn said(output: &Output) -> Vec<(String, String)> {
    let text = |block: &Block| match block {
        Block::Text { text } => text.to_string(),
        other => panic!("only text is said here, not {other:?}"),
    };
    let messages = output.messages.iter().map(|row| &row.message);
    messages
        .map(|m| {
            (
                m.session.native().as_str().to_owned(),
                m.blocks.iter().map(text).collect(),
            )
        })
        .collect()
}

fn sessions(output: &Output) -> Vec<&str> {
    let mut sessions: Vec<_> = output
        .sessions
        .iter()
        .map(|session| session.id.native().as_str())
        .collect();
    sessions.sort_unstable();
    sessions.dedup();
    sessions
}

/// The further names each session claims.
fn claims(output: &Output) -> Vec<(&str, Vec<&str>)> {
    output
        .sessions
        .iter()
        .filter(|session| !session.aliases.is_empty())
        .map(|session| {
            (
                session.id.native().as_str(),
                session
                    .aliases
                    .iter()
                    .map(|alias| alias.native().as_str())
                    .collect(),
            )
        })
        .collect()
}

fn file(output: &Output) -> RecordFile {
    let mut events = output.events.iter().map(|row| &row.event);
    let event = events
        .find(|event| event.kind == CLOUD_RECORD_EVENT)
        .expect("what the file is");
    serde_json::from_value(event.data.clone()).expect("what a file is")
}

/// A copy: the client's notice and settings, then what it copied.
fn copy() -> Vec<Json> {
    vec![
        json!({"type": "mode", "mode": "normal", "sessionId": CLIENT}),
        notice("c0", "gone"),
        copied(prompt("u1", None, "Add the tests.")),
        copied(answer("u2", "u1", "claude-opus-5-5", "They are added.")),
        notice("c1", "u2"),
    ]
}

fn part(session: &str) -> String {
    format!("{session}~cloud")
}

#[test]
fn the_client_that_retrieved_a_session_makes_none_until_it_has_a_turn() {
    let cloud = |text: &str| (part(CLIENT), text.to_owned());
    let own = |text: &str| (CLIENT.to_owned(), text.to_owned());
    let shown = [cloud("Add the tests."), cloud("They are added.")];

    // A command to the client, and an answer that no model gave, are no turn.
    let mut left = copy();
    left.push(prompt("c2", Some("c1"), "/export conversation.txt"));
    left.push(answer("c3", "c2", "<synthetic>", "No response requested."));
    let (output, counts) = read(&left);
    assert_eq!(said(&output), shown);
    assert_eq!(sessions(&output), [part(CLIENT).as_str(), SESSION]);
    assert_eq!(claims(&output), [(SESSION, vec![part(CLIENT).as_str()])]);
    let of_itself: u64 = counts
        .skipped
        .iter()
        .filter(|(reason, _)| reason.ends_with(OF_ITSELF))
        .map(|(_, count)| count)
        .sum();
    assert_eq!(of_itself, 5);

    let mut continued = copy();
    continued.push(prompt("c2", Some("c1"), "Now the docs."));
    continued.push(answer("c3", "c2", "claude-opus-5-5", "They are written."));
    let (output, _) = read(&continued);
    assert_eq!(
        said(&output),
        [
            shown.to_vec(),
            vec![own("Now the docs."), own("They are written.")]
        ]
        .concat()
    );
    // The notice before it stays on the way from the turn to the copy.
    let passed = |alias: &&Alias| alias.name.to_string() == "claude-code:c1";
    let to = output.aliases.iter().find(passed).expect("its name");
    assert_eq!(
        to.target.as_ref().map(ToString::to_string).as_deref(),
        Some("claude-code:u2")
    );
}

#[test]
fn what_the_harness_wrote_where_the_session_ran_needs_no_mark() {
    let at_the_provider = |mut record: Json| {
        record["entrypoint"] = "remote_example".into();
        record["sessionId"] = REMOTE.into();
        record
    };
    let (output, counts) = read(&[
        at_the_provider(prompt("u1", None, "Add the tests.")),
        at_the_provider(notice("c0", "u1")),
        at_the_provider(answer("u2", "c0", "claude-opus-5-5", "They are added.")),
    ]);
    assert_eq!(
        said(&output)
            .iter()
            .filter(|(_, text)| !text.is_empty())
            .collect::<Vec<_>>(),
        [
            &(REMOTE.to_owned(), "Add the tests.".to_owned()),
            &(REMOTE.to_owned(), "They are added.".to_owned())
        ]
    );
    // It is one session: its own name there is a further one of it.
    assert_eq!(claims(&output), [(SESSION, vec![REMOTE])]);
    assert!(counts.skipped.is_empty(), "{:?}", counts.skipped);
}

#[test]
fn a_transcript_that_names_another_session_is_claimed_by_both() {
    let mut records = copy();
    records.insert(
        3,
        copied(record(
            "p0",
            Some("u1"),
            json!({"type": "attachment", "attachment": {
                "type": "remote_session_change",
                "url": "https://claude.ai/code/session_01SyntheticOther",
            }}),
        )),
    );
    let (output, _) = read(&records);
    let part = part(CLIENT);
    let mut claims = claims(&output);
    claims.sort_unstable();
    assert_eq!(
        claims,
        [
            ("session_01SyntheticOther", vec![part.as_str()]),
            (SESSION, vec![part.as_str()])
        ]
    );
}

#[test]
fn the_last_record_ends_with_the_file() {
    let whole = lines(&copy()[..4]);
    let (without, counts) = parse(whole.trim_end().as_bytes());
    assert_eq!(said(&without).len(), 2);
    assert!(counts.unreadable.is_empty(), "{:?}", counts.unreadable);
    let (with, _) = parse(whole.as_bytes());
    assert_eq!(with.messages, without.messages);
    assert_eq!(file(&with).unread, None);
}

/// The directory of a session holds what was sent to it too.
#[test]
fn a_record_that_names_its_format_is_no_transcript() {
    let submission = |session: &str| {
        json!({
            "schema": "agentctl-confirmed-submission/1",
            "provider": "claude",
            "session_id": session,
            "kind": "launch",
            "queued": "2026-03-04T09:00:00Z",
            "text": "Add the tests.",
        })
    };
    // One object without a newline at its end.
    let (output, _) = parse(submission(SESSION).to_string().as_bytes());
    assert_eq!(
        said(&output),
        [(SESSION.to_owned(), "Add the tests.".to_owned())]
    );
    let stated = file(&output);
    assert_eq!(
        stated.schema.as_deref(),
        Some("agentctl-confirmed-submission/1")
    );
    assert_eq!(stated.unread, None);
    assert!(!stated.is_transcript());

    let other = submission("session_01SyntheticOther");
    let later = json!({"schema": "claude-something/1", "items": []});
    for (record, unread) in [
        (
            other,
            "it says it is a record of claude-code:session_01SyntheticOther",
        ),
        (later, "a format this build does not read"),
    ] {
        let (output, counts) = read(&[record]);
        assert_eq!(said(&output), []);
        assert_eq!(sessions(&output), [SESSION]);
        assert_eq!(file(&output).unread.as_deref(), Some(unread));
        assert_eq!(counts.skipped.values().sum::<u64>(), 1);
        assert!(counts.unreadable.is_empty(), "{:?}", counts.unreadable);
    }
}

#[test]
fn a_local_branch_stamp_with_unchanged_uuids_adds_no_conversation() {
    let mut branched = copy();
    for row in &mut branched {
        if super::cloud_copy::is_marked(row) {
            row["forkedFrom"] = json!({"sessionId":"another-client","messageUuid":row["uuid"]});
        }
    }
    let (output, _) = read(&branched);
    let (plain, _) = read(&copy());
    assert_eq!(sessions(&output), sessions(&plain));
    assert_eq!(said(&output), said(&plain));
    assert_eq!(claims(&output), claims(&plain));
}
