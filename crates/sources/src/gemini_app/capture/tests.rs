use crate::browser_capture::{Capture, files, session_for};
use crate::parse::run_document;
use polylogue_model::{AttachmentDirection, Block, Json, Role};
use serde_json::json;

/// A capture through Gemini's data call, as the extension writes it.
fn capture(raw: Json) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "provenance": {"source_url": "https://gemini.google.com/app/abc",
                       "captured_at": "2026-02-01T00:00:00Z"},
        "raw_provider_payload": raw,
        "session": {"provider": "gemini", "provider_session_id": "abc",
                    "session_kind": "standard", "attachments": []},
    }))
    .unwrap()
}

/// A candidate reply: `[rc_ID, [text], …]` with media at 12 and thinking at 37.
fn candidate(id: &str, text: &str, media: Json, thinking: Option<&str>) -> Json {
    let mut c = vec![Json::Null; 38];
    c[0] = json!(id);
    c[1] = json!([text]);
    c[12] = media;
    if let Some(thinking) = thinking {
        c[37] = json!([[thinking]]);
    }
    Json::Array(c)
}

/// A turn: `[[c, r], parent, prompt, reply, [seconds, nanos]]`, the reply's
/// model name at 21.
fn turn(
    r: &str,
    parent: Option<(&str, &str)>,
    prompt: Json,
    candidates: Vec<Json>,
    chosen: &str,
    seconds: i64,
) -> Json {
    let mut reply = vec![Json::Null; 22];
    reply[0] = Json::Array(candidates);
    reply[3] = json!(chosen);
    reply[21] = json!("Fixture Flash");
    json!([
        ["c_abc", r],
        parent.map(|(r, rc)| json!(["c_abc", r, rc])),
        prompt,
        reply,
        [seconds, 250_000_000],
    ])
}

fn fixture() -> Json {
    let image = json!([
        null,
        1,
        "sketch.png",
        "https://images.example/sketch-1",
        null,
        "https://images.example/sketch-1-full"
    ]);
    let upload = json!([null, 16, "notes.md", null]);
    json!({
        "conversation": ["c_abc", "Fixture title", null, null, null, [1767225720, 0]],
        // Newest first, as the page receives them.
        "turns": [
            turn("r_2", Some(("r_1", "rc_1")),
                 json!([["draw it", null, null, null, [[null, null, null, null, [image.clone()]]]], 2, null, 0]),
                 vec![candidate("rc_2", "here it is", json!([null, null, null, null, null, null, null, [[[image]]]]), None)],
                 "rc_2", 1767225660),
            turn("r_1", None,
                 json!([["summarise the notes", null, null, [upload]], 2, null, 0]),
                 vec![candidate("rc_1", "the summary", Json::Null, Some("reading the notes"))],
                 "rc_1", 1767225600),
        ],
    })
}

#[test]
fn a_gemini_capture_keeps_the_providers_ids_parents_thinking_models_and_files() {
    let step = run_document(&Capture, &capture(fixture())).unwrap();
    let session = &step.output.sessions[0];
    assert_eq!(session.id.to_string(), "gemini-app:abc");
    assert_eq!(session_for("gemini", "abc").as_ref(), Some(&session.id));
    assert_eq!(session.title.as_ref().unwrap().text, "Fixture title");
    assert_eq!(
        session.started.unwrap().to_string(),
        "2026-01-01T00:00:00.25Z"
    );
    let rows: Vec<_> = step.output.messages.iter().map(|r| &r.message).collect();
    let shape: Vec<_> = rows
        .iter()
        .map(|m| {
            (
                m.id.to_string(),
                m.parent.as_ref().map(ToString::to_string),
                m.role,
                crate::content_ids::text(&m.blocks),
            )
        })
        .collect();
    assert_eq!(
        shape,
        [
            (
                "gemini-app:r_1".into(),
                None,
                Role::User,
                "summarise the notes".into()
            ),
            (
                "gemini-app:rc_1".into(),
                Some("gemini-app:r_1".into()),
                Role::Assistant,
                "the summary".into()
            ),
            (
                "gemini-app:r_2".into(),
                Some("gemini-app:rc_1".into()),
                Role::User,
                "draw it".into()
            ),
            (
                "gemini-app:rc_2".into(),
                Some("gemini-app:r_2".into()),
                Role::Assistant,
                "here it is".into()
            ),
        ]
    );
    // The data call is the provider's data, not page text.
    assert!(step.output.messages.iter().all(|row| !row.page_text));
    assert_eq!(rows[1].model.as_deref(), Some("Fixture Flash"));
    assert_eq!(rows[0].model, None);
    assert_eq!(rows[2].at.unwrap().to_string(), "2026-01-01T00:01:00.25Z");
    assert!(matches!(
        &rows[1].blocks[0],
        Block::Thinking { text: Some(text), .. } if text == "reading the notes"
    ));
    let file = |block: &Block| match block {
        Block::File(a) => (a.name.clone(), a.url.clone(), a.direction),
        other => panic!("not a file: {other:?}"),
    };
    assert_eq!(
        file(&rows[0].blocks[1]),
        (Some("notes.md".into()), None, AttachmentDirection::Input)
    );
    assert_eq!(
        file(&rows[2].blocks[1]),
        (
            Some("sketch.png".into()),
            Some("https://images.example/sketch-1".into()),
            AttachmentDirection::Input
        )
    );
    // The reply names its generated image once.
    assert_eq!(rows[3].blocks.len(), 2);
    assert_eq!(
        file(&rows[3].blocks[1]),
        (
            Some("sketch.png".into()),
            Some("https://images.example/sketch-1".into()),
            AttachmentDirection::Output
        )
    );
    let leaf = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "active_leaf")
        .unwrap();
    assert_eq!(
        leaf.event.after.as_ref().unwrap().to_string(),
        "gemini-app:rc_2"
    );
    assert_eq!(step.counts.used["turn"], 2);
    assert_eq!(step.counts.used["reply"], 2);
}

#[test]
fn a_turn_of_another_conversation_is_refused_and_the_rest_read() {
    let mut raw = fixture();
    raw["turns"][0][0][0] = json!("c_other");
    let step = run_document(&Capture, &capture(raw)).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(
        step.counts.unreadable["turn: turn of another conversation"],
        1
    );
}

#[test]
fn the_files_of_a_gemini_capture_name_their_message_by_its_provider_id() {
    let read = files(&capture(fixture())).unwrap();
    assert_eq!(read["conversation"]["title"], "Fixture title");
    assert_eq!(read["conversation"]["messages"], 4);
    let named: Vec<_> = read["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| (f["message"].as_str().unwrap(), f["name"].as_str().unwrap()))
        .collect();
    assert_eq!(
        named,
        [
            ("r_1", "notes.md"),
            ("r_2", "sketch.png"),
            ("rc_2", "sketch.png")
        ]
    );
}

#[test]
fn a_foreign_turn_moves_neither_the_start_nor_the_shown_path() {
    let mut raw = fixture();
    let foreign = turn(
        "r_9",
        None,
        json!([["elsewhere"], 2, null, 0]),
        vec![candidate("rc_9", "foreign reply", Json::Null, None)],
        "rc_9",
        1_700_000_000,
    );
    let mut foreign = foreign;
    foreign[0][0] = json!("c_other");
    raw["turns"].as_array_mut().unwrap().insert(0, foreign);
    let whole = run_document(&Capture, &capture(fixture())).unwrap();
    let step = run_document(&Capture, &capture(raw)).unwrap();
    assert_eq!(
        step.output.sessions[0].started,
        whole.output.sessions[0].started
    );
    let leaf = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "active_leaf")
        .unwrap();
    assert_eq!(
        leaf.event.after.as_ref().unwrap().to_string(),
        "gemini-app:rc_2"
    );
}

#[test]
fn whole_second_turn_does_not_invent_nanoseconds() {
    assert_eq!(
        super::time(Some(&json!([1700000000]))),
        crate::time::epoch_seconds(&json!(1700000000))
    );
}
