use super::*;
use crate::parse::ParseStep;
use crate::parse::run_document;
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

/// The conversation's own page, as the extension records it: the provider's
/// current host and conversation path with the session's ID.
fn page_of(session: &Json) -> String {
    let provider = session["provider"].as_str().unwrap_or("");
    let id = session["provider_session_id"].as_str().unwrap_or("");
    let web = crate::origin::by_extension_name(provider)
        .and_then(|origin| origin.web.as_ref())
        .expect("a provider with conversation pages");
    format!("https://{}/{}/{id}", web.hosts[0], web.path)
}

fn capture(raw: Json, session: Json) -> Vec<u8> {
    capture_from(&page_of(&session), raw, session)
}

fn capture_from(page: &str, raw: Json, session: Json) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "polylogue_capture_kind": "conversation",
        "schema_version": 1,
        "source": "browser-extension",
        "provenance": {"source_url": page,
                       "captured_at": "2026-02-01T00:00:00Z", "capture_mode": "auto"},
        "provider_meta": {},
        "raw_provider_payload": raw,
        "session": session,
    }))
    .unwrap()
}

fn chatgpt_payload() -> Json {
    json!({"id": "c1", "conversation_id": "c1", "title": "T", "create_time": 1.0,
           "current_node": "n1",
           "mapping": {"n1": {"id": "n1", "parent": null, "children": [], "message": {
               "id": "m1", "author": {"role": "user"}, "create_time": 1.0,
               "content": {"content_type": "multimodal_text", "parts": [
                   {"content_type": "image_asset_pointer", "asset_pointer": "file-service://file-Pic", "size_bytes": 99},
                   "see"]},
               "status": "finished_successfully", "recipient": "all", "metadata": {}}}}})
}

#[test]
fn a_chatgpt_capture_reads_the_provider_json_under_the_export_ids() {
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [{"provider_attachment_id": "file-Pic", "message_provider_id": "m1",
                                "name": "pic.png", "content_base64": "aGVsbG8="}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(
        step.output.sessions[0].title_observed_at,
        polylogue_model::Timestamp::parse_rfc3339("2026-02-01T00:00:00Z")
    );
    let msg = &step.output.messages[0].message;
    assert_eq!(msg.id.to_string(), "chatgpt:m1");
    assert_eq!(msg.session.to_string(), "chatgpt:c1");
    match &msg.blocks[0] {
        Block::Image(a) => {
            assert_eq!(a.blob, Some(BlobHash::of(b"hello")));
            assert_eq!(a.size, Some(5));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(step.output.blobs.len(), 1);
    let event = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "browser_capture")
        .unwrap();
    assert_eq!(
        event.event.session.as_ref().unwrap().to_string(),
        "chatgpt:c1"
    );
    assert_eq!(
        event.event.data,
        json!({
            "schema_version": 1,
            "provenance": {"source_url": "https://chatgpt.com/c/c1",
                           "captured_at": "2026-02-01T00:00:00Z", "capture_mode": "auto"},
            "provider_meta": {},
            "attachments": [{"id": "file-Pic", "not_fetched": null}]
        })
    );
    assert_eq!(step.counts.used["capture"], 1);
}

#[test]
fn an_empty_download_is_a_stored_zero_byte_file() {
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [{"provider_attachment_id": "file-Pic", "message_provider_id": "m1",
                                "content_base64": ""}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    match &step.output.messages[0].message.blocks[0] {
        Block::Image(a) => {
            assert_eq!(a.blob, Some(BlobHash::of(b"")));
            assert_eq!(a.size, Some(0));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(step.output.blobs.len(), 1);
    assert!(step.output.blobs[0].bytes.is_empty());
}

#[test]
fn a_file_named_by_the_hash_of_stored_bytes_links_without_bytes() {
    let hash = BlobHash::of(b"hello");
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [{"provider_attachment_id": "file-Pic", "message_provider_id": "m1",
                                "blob": hash.to_string(), "size_bytes": 5}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    match &step.output.messages[0].message.blocks[0] {
        Block::Image(a) => {
            assert_eq!(a.blob, Some(hash));
            assert_eq!(a.size, Some(5));
        }
        other => panic!("{other:?}"),
    }
    assert!(step.output.blobs.is_empty());
}

#[test]
fn without_provider_json_the_extension_turns_are_read() {
    let bytes = capture(
        json!({}),
        json!({"provider": "gemini", "provider_session_id": "g1", "title": "Chat",
        "turns": [
            {"role": "model", "text": "answer", "ordinal": 1, "blocks": []},
            {"role": "user", "text": "question", "ordinal": 0, "blocks": []}
        ]}),
    );
    let step =
        crate::chain_names::tests::settled(&[run_document(&Capture, &bytes).unwrap()]).remove(0);
    let got: Vec<(String, String)> = step
        .output
        .messages
        .iter()
        .map(|r| (r.message.id.to_string(), r.message.text()))
        .collect();
    let named = |role: &str, text: &str| {
        format!(
            "gemini-app:{}",
            crate::content_ids::tests::expected("g1", role, &format!("[\"{role}\",\"{text}\"]"), 0)
        )
    };
    assert_eq!(
        got,
        [
            (named("user", "question"), "question".to_string()),
            (named("assistant", "answer"), "answer".to_string())
        ]
    );
}

#[test]
fn gemini_partial_page_capture_keeps_earlier_ids() {
    let turn = |role: &str, text: &str, ordinal: u64| json!({"role": role, "text": text, "ordinal": ordinal, "blocks": []});
    let ids = |turns: Vec<Json>| -> Vec<(String, String)> {
        let bytes = capture(
            json!({}),
            json!({"provider": "gemini", "provider_session_id": "g1", "turns": turns}),
        );
        crate::chain_names::tests::settled(&[run_document(&Capture, &bytes).unwrap()])
            .remove(0)
            .output
            .messages
            .iter()
            .map(|r| (r.message.text(), r.message.id.to_string()))
            .collect()
    };
    let whole = ids(vec![
        turn("user", "first", 0),
        turn("model", "one", 1),
        turn("user", "second", 2),
        turn("model", "two, finished", 3),
    ]);
    // The page had scrolled the first exchange away, and the last answer was
    // still being written.
    let partial = ids(vec![
        turn("user", "second", 7),
        turn("model", "two, fini", 8),
    ]);
    assert_eq!(partial[0], whole[2]);
    assert_eq!(
        partial[1].1,
        format!(
            "gemini-app:{}",
            crate::content_ids::tests::expected(
                "g1",
                "assistant",
                r#"["assistant","two, fini"]"#,
                0
            )
        )
    );
    assert_ne!(partial[1].1, whole[3].1);
    assert!(whole.iter().all(|(_, id)| id != &partial[1].1));
}

#[test]
fn recognizes_captures_by_their_first_key() {
    let p = Path::new("/s/polylogue/browser-capture/chatgpt/x.json");
    assert!(recognize(
        p,
        b"{\"polylogue_capture_kind\": \"conversation\""
    ));
    assert!(!recognize(p, b"{\"title\": \"x\""));
    assert!(recognize(p, b"{\n  \"capture_id\": \"chatgpt:6a67\""));
}

#[test]
fn a_grok_capture_keeps_the_providers_ids_parents_and_files() {
    let bytes = capture(
        json!({
            "conversation": {"conversationId":"g1", "title":"Grok fixture", "createTime":"2026-06-27T12:00:00Z"},
            "responses":{"responses":[
                {"responseId":"r1", "sender":"human", "message":"question", "createTime":"2026-06-27T12:00:01Z",
                 "fileAttachmentsMetadata":[{"fileMetadataId":"f1","fileName":"notes.txt","fileMimeType":"text/plain","fileUri":"users/u/f1/content"}]},
                {"responseId":"r2", "parentResponseId":"r1", "sender":"ASSISTANT", "message":"answer", "model":"grok-3", "steps":[{"text":["step"]}]}
            ]},"response_nodes":{"nodes":[]}
        }),
        json!({"provider":"grok","provider_session_id":"g1", "turns":[],
        "attachments":[{"provider_attachment_id":"f1","message_provider_id":"r1","content_base64":"aGVsbG8="}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(step.output.sessions[0].id.to_string(), "grok:g1");
    assert_eq!(step.output.messages.len(), 2);
    let assistant = &step.output.messages[1].message;
    assert_eq!(assistant.parent.as_ref().unwrap().to_string(), "grok:r1");
    assert_eq!(assistant.model.as_deref(), Some("grok-3"));
    // The provider's JSON is read as the export reads it, not as page text.
    assert!(step.output.messages.iter().all(|row| !row.page_text));
    assert_eq!(assistant.blocks.len(), 2);
    assert!(matches!(
        &assistant.blocks[1],
        Block::Other { type_name, data }
            if type_name == "grok_step" && *data == json!({"text": ["step"]})
    ));
    assert_eq!(step.output.blobs[0].bytes, b"hello");
    let read = files(&bytes).unwrap();
    assert_eq!(read["conversation"]["messages"], 2);
    assert_eq!(read["files"][0]["url"], "users/u/f1/content");
}

#[test]
fn the_files_of_a_capture_name_their_message_by_its_provider_id() {
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider":"chatgpt", "provider_session_id":"c1"}),
    );
    let read = files(&bytes).unwrap();
    assert_eq!(read["files"][0]["message"], "m1");
    assert_eq!(read["files"][0]["file_id"], "file-Pic");
    assert_eq!(read["files"][0]["inline"], false);
    assert_eq!(read["conversation"]["temporary"], false);
}

#[test]
fn a_capture_keeps_malformed_bytes_visible_on_the_attachment() {
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider":"chatgpt", "provider_session_id":"c1", "turns":[],
            "attachments":[{"provider_attachment_id":"file-Pic","message_provider_id":"m1",
                "content_base64":"invalid!!"}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert!(step.output.blobs.is_empty());
    assert!(step.output.messages.iter().flat_map(|row| &row.message.blocks).any(|block|
        matches!(block, Block::Image(attachment) | Block::File(attachment)
            if attachment.failure == Some(AttachmentFailure::InvalidBase64) && attachment.blob.is_none())
    ));
}

#[test]
fn a_capture_is_temporary_when_its_session_kind_says_so() {
    for (kind, temporary) in [("temporary", true), ("standard", false)] {
        let bytes = capture(
            chatgpt_payload(),
            json!({"provider":"chatgpt", "provider_session_id":"c1", "session_kind":kind}),
        );
        assert_eq!(
            files(&bytes).unwrap()["conversation"]["temporary"],
            temporary
        );
    }
}

#[test]
fn a_capture_whose_provider_conversation_has_another_identity_is_refused() {
    let bytes = capture(
        chatgpt_payload(),
        json!({"provider":"chatgpt", "provider_session_id":"another"}),
    );
    assert_eq!(
        files(&bytes).unwrap_err(),
        "the provider's conversation has another identity than the capture names"
    );
}

/// A capture of one conversation carrying the provider's JSON for another
/// publishes neither conversation: no session, message or observation.
#[test]
fn a_provider_payload_for_another_conversation_makes_no_session() {
    let mut value: Json = serde_json::from_slice(&capture(
        chatgpt_payload(),
        json!({"provider":"chatgpt", "provider_session_id":"another"}),
    ))
    .unwrap();
    value["schema_version"] = json!(2);
    value["capture_id"] = json!(
        "extension-01800000-0000-7000-8000-000000000000:01800000-0000-7000-8000-000000000001"
    );
    let step = run_document(&Capture, &serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(step.output.sessions.is_empty());
    assert!(step.output.messages.is_empty());
    assert!(step.output.events.is_empty());
    assert_eq!(
        step.counts.skipped.keys().collect::<Vec<_>>(),
        ["session: the provider payload is not the captured conversation"]
    );
    // The same payload under its own conversation is read and observed.
    value["session"]["provider_session_id"] = json!("c1");
    value["provenance"]["source_url"] = json!(page_of(&value["session"]));
    let step = run_document(&Capture, &serde_json::to_vec(&value).unwrap()).unwrap();
    assert_eq!(step.output.sessions[0].id.to_string(), "chatgpt:c1");
    assert!(
        step.output
            .events
            .iter()
            .any(|e| e.event.kind == "browser_capture")
    );
    assert!(step.counts.skipped.is_empty());
}

#[test]
fn claude_inline_media_is_linked_to_stored_bytes_and_reported_as_inline() {
    let bytes = capture(
        json!({"uuid":"claude-inline", "chat_messages":[
            {"uuid":"inline-m1", "sender":"human", "content":[
                {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":"aGVsbG8="}},
                {"type":"document", "title":"notes.txt", "source":{"type":"base64", "media_type":"text/plain", "data":"bm90ZXM="}}
            ]}
        ]}),
        json!({"provider":"claude-ai", "provider_session_id":"claude-inline"}),
    );
    let parsed = run_document(&Capture, &bytes).unwrap();
    assert_eq!(parsed.output.blobs.len(), 2);
    assert!(
        matches!(&parsed.output.messages[0].message.blocks[0], Block::Image(file) if file.blob == Some(BlobHash::of(b"hello")))
    );
    let read = files(&bytes).unwrap();
    assert_eq!(read["files"][0]["inline"], true);
    assert_eq!(read["files"][1]["name"], "notes.txt");
}

#[test]
fn an_empty_provider_conversation_is_a_conversation_with_no_messages() {
    let empty = capture(
        json!({"conversation":{"conversationId":"g1"}, "responses":{"responses":[]}}),
        json!({"provider":"grok", "provider_session_id":"g1"}),
    );
    assert_eq!(files(&empty).unwrap()["conversation"]["messages"], 0);
}

#[test]
fn captures_are_recognized_with_schema_version_first() {
    let bytes = br#"{"schema_version":1,"polylogue_capture_kind":"browser_llm_session","session":{"provider":"grok","provider_session_id":"g1","turns":[]}}"#;
    assert!(recognize(Path::new("capture.json"), &bytes[..64]));
    assert!(!recognize(
        Path::new("other.json"),
        br#"{"schema_version":1,"unrelated":true}"#
    ));
}

#[test]
fn a_gemini_capture_and_a_gemini_app_export_of_one_conversation_are_one_session() {
    let link = "https://gemini.google.com/app/abc123";
    let html = format!(
        "<html><body><div class=\"outer-cell mdl-cell\"><div class=\"mdl-grid\">\
         <div class=\"header-cell\"><p>Gemini Apps<br></p></div>\
         <div class=\"content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1\">\
         Prompted\u{a0}question<br>Jul 27, 2026, 10:59:30\u{202f}PM CEST<br><p>answer</p></div>\
         <div class=\"content-cell mdl-cell mdl-cell--12-col mdl-typography--caption\">\
         Products:<br>&emsp;Gemini Apps<br>Details:<br>&emsp;{link}: <a href=\"{link}\">{link}</a><br>\
         </div></div></div></body></html>"
    );
    let export = crate::export::fixture::parse(
        &mut crate::gemini_app::open(std::path::Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap();
    let captured = run_document(
        &Capture,
        &capture(
            json!({}),
            json!({"provider": "gemini", "provider_session_id": "abc123",
                   "turns": [{"role": "user", "text": "question", "ordinal": 0, "blocks": []}]}),
        ),
    )
    .unwrap();
    let exported = &export.output.sessions[0].id;
    assert_eq!(exported.to_string(), "gemini-app:abc123");
    assert_eq!(&captured.output.sessions[0].id, exported);
    assert_eq!(&captured.output.messages[0].message.session, exported);
    assert_eq!(session_for("gemini", "abc123").as_ref(), Some(exported));
}

#[test]
fn observed_clock_never_fills_missing_source_times() {
    use polylogue_model::{Precision, TimeQuality};
    let bytes = capture(
        Json::Null,
        json!({"provider":"chatgpt","provider_session_id":"missing-time",
        "turns":[{"provider_turn_id":"m","role":"user","text":"q","ordinal":0}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(step.output.sessions[0].started, None);
    assert_eq!(
        step.output.sessions[0].started_quality,
        TimeQuality::Unknown
    );
    assert_eq!(step.output.messages[0].message.at, None);
    assert_eq!(
        step.output.messages[0].message.at_quality,
        TimeQuality::Unknown
    );
    let observation = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "browser_capture")
        .unwrap();
    assert_eq!(observation.event.at_quality, TimeQuality::Captured);
    assert_eq!(observation.event.at_precision, Some(Precision::Second));
    assert_eq!(
        observation.event.at.unwrap().to_string(),
        "2026-02-01T00:00:00Z"
    );
}

#[test]
fn temporary_chat_is_marked() {
    let read = |kind: &str| {
        let bytes = capture(
            chatgpt_payload(),
            json!({"provider": "chatgpt", "provider_session_id": "c1", "session_kind": kind,
                   "turns": [], "attachments": []}),
        );
        run_document(&Capture, &bytes).unwrap()
    };
    let temporary = read("temporary");
    assert_eq!(temporary.output.sessions.len(), 1);
    assert_eq!(
        temporary.output.sessions[0].mode.as_deref(),
        Some("temporary")
    );
    assert!(
        !temporary
            .counts
            .unread_fields
            .keys()
            .any(|path| path.contains("session_kind")),
        "{:?}",
        temporary.counts.unread_fields
    );
    let standard = read("standard");
    assert_eq!(standard.output.sessions[0].mode, None);
}

/// docs/capture.md: a captured turn whose role the reader does not know is
/// an unreadable record; the other turns are read.
#[test]
fn an_unknown_turn_role_is_an_unreadable_record() {
    let session = json!({"provider": "grok", "provider_session_id": "roles", "turns": [
        {"role": "user", "text": "question", "ordinal": 0},
        {"role": "narrator", "text": "aside", "ordinal": 1},
        {"role": "assistant", "text": "answer", "ordinal": 2}
    ]});
    let bytes = capture_from("https://grok.com/c/roles", json!(null), session);
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(
        step.counts
            .unreadable
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["narrator: unknown role narrator"]
    );
}

/// An older extension labelled ordinary social pages as Grok chats, with
/// posts by different people as alternating user and assistant turns. The
/// page is not the conversation page Grok declares, so nothing is read.
#[test]
fn a_social_page_capture_makes_no_session() {
    let session = json!({"provider": "grok", "provider_session_id": "profile-feed", "turns": [
        {"role": "user", "text": "first post", "ordinal": 0},
        {"role": "assistant", "text": "a reply by someone else", "ordinal": 1}
    ]});
    let bytes = capture_from(
        "https://x.com/someone/status/1",
        json!(null),
        session.clone(),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert!(step.output.sessions.is_empty());
    assert!(step.output.messages.is_empty());
    assert!(step.output.events.is_empty());
    assert_eq!(
        step.counts.skipped.keys().collect::<Vec<_>>(),
        ["session: the captured page x.com/someone is not this conversation's page"]
    );
    // The same turns on the conversation's own page are read.
    let own = capture_from(
        "https://grok.com/c/profile-feed?rid=1",
        json!(null),
        session,
    );
    let step = run_document(&Capture, &own).unwrap();
    assert_eq!(step.output.sessions[0].id.to_string(), "grok:profile-feed");
    assert_eq!(step.output.messages.len(), 2);
}

/// A Grok API capture of a forked conversation: both answers to one question
/// keep the question as their parent.
#[test]
fn grok_capture_keeps_fork_parent_edges() {
    let bytes = capture(
        json!({
            "conversation": {"conversationId": "fork", "title": "Fork"},
            "responses": {"responses": [
                {"responseId": "q", "sender": "human", "message": "question"},
                {"responseId": "a1", "parentResponseId": "q", "sender": "assistant", "message": "first answer"},
                {"responseId": "a2", "parentResponseId": "q", "sender": "assistant", "message": "regenerated answer"}
            ]}
        }),
        json!({"provider": "grok", "provider_session_id": "fork", "turns": []}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    let parents: Vec<(String, Option<String>)> = step
        .output
        .messages
        .iter()
        .map(|row| {
            (
                row.message.id.to_string(),
                row.message.parent.as_ref().map(ToString::to_string),
            )
        })
        .collect();
    assert_eq!(
        parents,
        [
            ("grok:q".to_owned(), None),
            ("grok:a1".to_owned(), Some("grok:q".to_owned())),
            ("grok:a2".to_owned(), Some("grok:q".to_owned())),
        ]
    );
}

#[test]
fn slot_witnesses_distinguish_equal_sources_and_ignore_inserted_text_blocks() {
    let mut raw = chatgpt_payload();
    let parts = &mut raw["mapping"]["n1"]["message"]["content"]["parts"];
    let image = parts[0].clone();
    *parts = json!(["caption", image, image]);
    let bytes = capture(
        raw,
        json!({"provider":"chatgpt","provider_session_id":"c1"}),
    );
    let mut value: Json = serde_json::from_slice(&bytes).unwrap();
    value["capture_id"] = json!(
        "extension-01800000-0000-7000-8000-000000000000:01800000-0000-7000-8000-000000000001"
    );
    value["schema_version"] = json!(2);
    value["provenance"]["scope"] = json!("example");
    let bytes = serde_json::to_vec(&value).unwrap();
    let listed = files(&bytes).unwrap();
    assert_eq!(listed["scope"], "example");
    let header = polylogue_model::capture_log::Header::of(&bytes).encode();
    let magic = polylogue_model::capture_log::MAGIC;
    let framed = [magic, &header, &bytes].concat();
    let ([mut step], _) = open(Path::new("chatgpt/c1.json"))
        .unwrap()
        .steps(None, &framed, 0, false)
        .map(|(steps, state)| (<[_; 1]>::try_from(steps).expect("one capture"), state))
        .unwrap();
    let event = &step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "browser_capture")
        .unwrap()
        .event;
    assert_eq!(event.data["observation_id"], value["capture_id"]);
    assert!(!step.counts.unread_fields.contains_key("capture.capture_id"));
    assert_eq!(event.data["digest"], blake3::hash(&bytes).to_hex().as_str());
    assert_eq!(
        event.range,
        Some(((magic.len() + header.len()) as u64, framed.len() as u64))
    );
    for i in 0..2 {
        let slot = &listed["files"][i]["slot"];
        assert_eq!(
            slot["field"],
            format!(
                "/raw_provider_payload/mapping/n1/message/content/parts/{}",
                i + 1
            )
        );
        assert_eq!(event.data["slots"][i]["slot"], *slot);
        assert_eq!(event.data["slots"][i]["block"], i + 1);
    }
    step.output.messages[0].message.blocks.insert(
        0,
        Block::Text {
            text: "new interpretation".into(),
        },
    );
    let changed = super::files::manifest(&value, &step.output.messages);
    for i in 0..2 {
        assert_eq!(changed[i]["block"], i + 2);
        assert_eq!(changed[i]["slot"], listed["files"][i]["slot"]);
    }
}

#[test]
fn version_two_cannot_apply_legacy_attachment_bytes() {
    let mut value: Json = serde_json::from_slice(&capture(
        chatgpt_payload(),
        json!({"provider":"chatgpt","provider_session_id":"c1",
               "attachments":[{"provider_attachment_id":"file-Pic","message_provider_id":"m1",
                               "content_base64":"aGVsbG8="}]}),
    ))
    .unwrap();
    value["schema_version"] = json!(2);
    let step = run_document(&Capture, &serde_json::to_vec(&value).unwrap()).unwrap();
    assert_eq!(step.counts.unreadable["capture: no observation ID"], 1);
    assert!(step.output.events.is_empty());
    assert!(step.output.blobs.is_empty());

    value["capture_id"] = json!(
        "extension-01800000-0000-7000-8000-000000000000:01800000-0000-7000-8000-000000000001"
    );
    let step = run_document(&Capture, &serde_json::to_vec(&value).unwrap()).unwrap();
    assert_eq!(step.output.messages[0].message.id.to_string(), "chatgpt:m1");
    let image = &step.output.messages[0].message.blocks[0].attachments()[0];
    assert_eq!(image.source_id.as_deref(), Some("file-Pic"));
    assert_eq!(image.blob, None);
    assert!(step.output.blobs.is_empty());
}

/// A turn whose parent was refused takes the nearest stored turn above it,
/// so its parent is a message that exists.
#[test]
fn a_refused_turn_is_not_a_parent() {
    let session = json!({"provider": "grok", "provider_session_id": "lineage", "turns": [
        {"provider_turn_id": "t1", "role": "user", "text": "question", "ordinal": 0},
        {"provider_turn_id": "t2", "parent_turn_id": "t1", "role": "narrator", "text": "aside", "ordinal": 1},
        {"provider_turn_id": "t3", "parent_turn_id": "t2", "role": "assistant", "text": "answer", "ordinal": 2}
    ]});
    let bytes = capture_from("https://grok.com/c/lineage", json!(null), session);
    let step = run_document(&Capture, &bytes).unwrap();
    let answer = &step.output.messages[1].message;
    assert_eq!(answer.id.native().as_str(), "t3");
    assert_eq!(answer.parent.as_ref().unwrap().native().as_str(), "t1");
}

fn chatgpt_files_payload(ids: &[&str]) -> Json {
    let attachments: Vec<Json> = ids
        .iter()
        .map(|id| json!({"id": id, "name": format!("{id}.txt"), "mime_type": "text/plain"}))
        .collect();
    json!({"id": "c1", "conversation_id": "c1", "title": "T", "create_time": 1.0,
           "current_node": "n1",
           "mapping": {"n1": {"id": "n1", "parent": null, "children": [], "message": {
               "id": "m1", "author": {"role": "user"}, "create_time": 1.0,
               "content": {"content_type": "text", "parts": ["see"]},
               "status": "finished_successfully", "recipient": "all",
               "metadata": {"attachments": attachments}}}}})
}

fn file_blobs(step: &ParseStep) -> Vec<(Option<String>, Option<BlobHash>)> {
    step.output.messages[0]
        .message
        .blocks
        .iter()
        .filter_map(|block| match block {
            Block::File(a) | Block::Image(a) => Some((a.source_id.clone(), a.blob)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_historical_file_receipt_fills_only_the_attachment_it_names() {
    let bytes = capture(
        chatgpt_files_payload(&["file-7", "other-file-7"]),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [
                   {"provider_attachment_id": "file-7", "message_provider_id": "m1", "content_base64": "aGVsbG8="},
                   {"provider_attachment_id": "other-file-7", "message_provider_id": "m1", "content_base64": "b3RoZXI="}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(
        file_blobs(&step),
        vec![
            (Some("file-7".into()), Some(BlobHash::of(b"hello"))),
            (Some("other-file-7".into()), Some(BlobHash::of(b"other"))),
        ]
    );
}

#[test]
fn a_file_receipt_names_its_attachment_by_the_providers_pointer() {
    let bytes = capture(
        chatgpt_files_payload(&["file-7"]),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [{"provider_attachment_id": "file-service://file-7",
                                "message_provider_id": "m1", "content_base64": "aGVsbG8="}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(
        file_blobs(&step),
        vec![(Some("file-7".into()), Some(BlobHash::of(b"hello")))]
    );
}

#[test]
fn a_file_receipt_that_names_several_attachments_fills_none() {
    // Two attachments share a name and the receipt names no file ID.
    let mut payload = chatgpt_files_payload(&["a", "b"]);
    for a in payload["mapping"]["n1"]["message"]["metadata"]["attachments"]
        .as_array_mut()
        .unwrap()
    {
        a["name"] = json!("same.txt");
    }
    let bytes = capture(
        payload,
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [{"message_provider_id": "m1", "name": "same.txt",
                                "content_base64": "aGVsbG8="}]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(
        file_blobs(&step),
        vec![(Some("a".into()), None), (Some("b".into()), None)]
    );
    assert_eq!(
        step.counts.unreadable.keys().collect::<Vec<_>>(),
        ["attachment: the receipt names 2 attachments of its message"]
    );
}

#[test]
fn a_sandbox_link_that_extends_another_has_its_own_slot() {
    let mut raw = chatgpt_payload();
    let message = &mut raw["mapping"]["n1"]["message"];
    message["author"]["role"] = json!("assistant");
    message["content"] = json!({"content_type": "text", "parts": [
        "old [backup](sandbox:/mnt/data/a.csv.bak) and [data](sandbox:/mnt/data/a.csv)"]});
    let bytes = capture(
        raw,
        json!({"provider":"chatgpt","provider_session_id":"c1"}),
    );
    let mut value: Json = serde_json::from_slice(&bytes).unwrap();
    value["capture_id"] = json!(
        "extension-01800000-0000-7000-8000-000000000000:01800000-0000-7000-8000-000000000001"
    );
    value["schema_version"] = json!(2);
    let listed = files(&serde_json::to_vec(&value).unwrap()).unwrap();
    let text = "old [backup](sandbox:/mnt/data/a.csv.bak) and [data](sandbox:/mnt/data/a.csv)";
    let occurrences: Vec<&Json> = (0..2)
        .map(|i| &listed["files"][i]["slot"]["occurrence"])
        .collect();
    assert_eq!(
        occurrences,
        [
            &json!(text.find("sandbox:/mnt/data/a.csv.bak").unwrap()),
            &json!(text.rfind("sandbox:/mnt/data/a.csv").unwrap())
        ]
    );
}

/// The first bytes a file receives stay; a receipt that reaches no
/// attachment is counted with the reason.
#[test]
fn a_receipt_that_fills_no_attachment_is_counted() {
    let receipt = |message: Option<&str>, bytes: &str| {
        json!({"provider_attachment_id": "file-7", "message_provider_id": message,
               "content_base64": bytes})
    };
    let bytes = capture(
        chatgpt_files_payload(&["file-7"]),
        json!({"provider": "chatgpt", "provider_session_id": "c1", "turns": [],
               "attachments": [
                   receipt(Some("m1"), "aGVsbG8="),
                   receipt(Some("m1"), "aGVsbG8="),
                   receipt(Some("m1"), "b3RoZXI="),
                   receipt(Some("elsewhere"), "aGVsbG8="),
                   receipt(None, "aGVsbG8=")]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(
        file_blobs(&step),
        vec![(Some("file-7".into()), Some(BlobHash::of(b"hello")))]
    );
    assert_eq!(
        step.counts
            .skipped
            .iter()
            .map(|(reason, n)| (reason.as_str(), *n))
            .collect::<Vec<_>>(),
        [
            ("attachment: the attachment already holds other bytes", 1),
            (
                "attachment: the receipt names a message this capture does not hold",
                1
            ),
            ("attachment: the receipt names no message", 1),
        ]
    );
}

#[test]
fn missing_grok_metadata_preserves_responses_with_a_fault() {
    let bytes = capture(
        json!({"responses":[{"responseId":"r1","sender":"human","message":"question"}]}),
        json!({"provider":"grok","provider_session_id":"g1","turns":[]}),
    );
    let step = run_document(&Capture, &bytes).unwrap();
    assert_eq!(step.output.messages.len(), 1);
    assert_eq!(step.counts.field_faults.values().sum::<u64>(), 1);
}
