//! Exercise normal discovery, admission, interpretation, and attachment reads.
//! The two image declarations deliberately have the same provider pointer.
use super::{Engine, engine};
use polylogue_model::{
    BlobHash, MessageId, SessionId,
    capture_log::{FILE_MAGIC, FileResult, HEADER_LEN, Header, MAGIC, Receipt},
};
use polylogue_sources::{browser_capture, browser_file};
use polylogue_store::assets::{AttachmentResolution, AttachmentState};
use polylogue_testkit::ClaudeHome;
use serde_json::json;
use std::{
    fs,
    io::Read as _,
    path::{Path, PathBuf},
};

fn log(home: &ClaudeHome) -> PathBuf {
    home.config(64)
        .spool_dir(browser_capture::ORIGIN)
        .join(browser_capture::capture_log_path("chatgpt", "chat"))
}

fn append(log: &mut Vec<u8>, item: u8, size: u64) -> [FileResult; 2] {
    let id = format!(
        "extension-00000000-0000-4000-8000-000000000000:00000000-0000-4000-8000-{item:012}"
    );
    let image = json!({"content_type":"image_asset_pointer","asset_pointer":"file-service://file-Pic","size_bytes":size});
    let bytes = serde_json::to_vec(&json!({
        "capture_id":id,"polylogue_capture_kind":"browser_llm_session","schema_version":2,
        "provenance":{"captured_at":format!("2026-10-07T09:00:{item:02}Z"),"scope":"workspace-a"},
        "session":{"provider":"chatgpt","provider_session_id":"chat"},
        "raw_provider_payload":{"id":"chat","conversation_id":"chat","current_node":"n",
            "mapping":{"n":{"id":"n","parent":null,"children":[],"message":{
                "id":"m","author":{"role":"user"},"create_time":1.0,
                "content":{"content_type":"multimodal_text","parts":[image,image,"see"]},
                "status":"finished_successfully","recipient":"all","metadata":{}
            }}}}
    }))
    .unwrap();
    let inspected = browser_capture::files(&bytes).unwrap();
    let start = (log.len() + HEADER_LEN) as u64;
    let header = Header::of(&bytes);
    log.extend(header.encode());
    log.extend_from_slice(&bytes);
    std::array::from_fn(|i| {
        let slot = &inspected["files"][i]["slot"];
        assert_eq!(
            slot["field"],
            format!("/raw_provider_payload/mapping/n/message/content/parts/{i}")
        );
        FileResult {
            receipt: Receipt {
                provider: "chatgpt".into(),
                conversation: "chat".into(),
                input: browser_capture::capture_log_path("chatgpt", "chat"),
                start,
                end: log.len() as u64,
                digest: header.digest.clone(),
                observation_id: id.clone(),
            },
            slot: serde_json::from_value(slot.clone()).unwrap(),
            scope: Some("workspace-a".into()),
            refusal: None,
        }
    })
}

fn publish(path: &Path, id: &str, result: &FileResult, body: &[u8]) -> PathBuf {
    let descriptor = serde_json::to_vec(result).unwrap();
    let prefix = browser_file::prefix(&result.receipt, &result.slot);
    let bytes = [
        FILE_MAGIC,
        &Header::of(&descriptor).encode(),
        &descriptor,
        &Header::of(body).encode(),
        body,
    ]
    .concat();
    let file = path.with_file_name(format!("{prefix}{id}.pfile"));
    fs::write(&file, bytes).unwrap();
    file
}

fn settle(engine: &mut Engine) {
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
}

fn session() -> SessionId {
    SessionId::parse("chatgpt:chat").unwrap()
}

fn resolution(home: &ClaudeHome, block: usize) -> AttachmentResolution {
    home.read(|r| r.attachment(&MessageId::parse("chatgpt:m").unwrap(), block, 0))
}

fn status(home: &ClaudeHome) -> (bool, bool) {
    let state = home
        .read(|r| r.captured_sessions(&[session()]))
        .pop()
        .unwrap()
        .unwrap();
    (state.downloading, state.files_missing)
}

#[test]
fn file_first_opens_only_its_own_slot_and_survives_reconstruction() {
    let home = ClaudeHome::new();
    let path = log(&home);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut bytes = MAGIC.to_vec();
    let [left, right] = append(&mut bytes, 1, 4);
    publish(&path, "right", &right, b"\0\xffxy");
    let (mut run, lock) = engine(&home, 128);
    settle(&mut run);
    assert_eq!(home.count("SELECT count(*) AS n FROM session"), 0);
    assert_eq!(
        home.count("SELECT count(*) AS n FROM inputs.input WHERE origin='browser-file'"),
        1
    );
    fs::write(&path, bytes).unwrap();
    settle(&mut run);
    assert!(resolution(&home, 0).matches.is_empty());
    assert_eq!(status(&home), (true, true));
    let check = || {
        let result = resolution(&home, 1);
        assert_eq!(result.state, AttachmentState::Available);
        let file = &result.matches[0];
        assert_eq!(file.blob, Some(BlobHash::of(b"\0\xffxy")));
        assert_eq!(home.read(|r| r.attachment_range(file, 1..3)), b"\xffx");
        let mut body = Vec::new();
        home.read(|r| r.attachment_reader(file))
            .read_to_end(&mut body)
            .unwrap();
        assert_eq!(body, b"\0\xffxy");
        let mut wrong = file.clone();
        wrong.body_offset = Some(0);
        assert!(
            home.reads()
                .reader()
                .unwrap()
                .attachment_range(&wrong, 0..1)
                .is_err()
        );
    };
    check();
    let before = home.read(|r| r.session_attachment_version(&session()));
    publish(&path, "left", &left, b"left");
    settle(&mut run);
    assert_ne!(
        before,
        home.read(|r| r.session_attachment_version(&session()))
    );
    assert_eq!(status(&home), (false, false));
    drop(run);
    drop(lock);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    polylogue_testkit::delete_index(&home.root);
    let (mut run, _lock) = engine(&home, 128);
    settle(&mut run);
    check();
    assert_eq!(status(&home), (false, false));
}

#[test]
fn identical_message_in_a_new_frame_rejects_late_and_mismatched_outcomes() {
    let home = ClaudeHome::new();
    let path = log(&home);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut bytes = MAGIC.to_vec();
    let [old, _] = append(&mut bytes, 1, 3);
    fs::write(&path, &bytes).unwrap();
    let (mut run, _lock) = engine(&home, 128);
    settle(&mut run);
    let [current, _] = append(&mut bytes, 2, 3);
    fs::write(&path, &bytes).unwrap();
    publish(&path, "late", &old, b"old");
    settle(&mut run);
    assert!(resolution(&home, 0).matches.is_empty());
    let mut wrong = current.clone();
    wrong.receipt.start = old.receipt.start;
    publish(&path, "interval", &wrong, b"old");
    let mut wrong = current.clone();
    wrong.receipt.observation_id = old.receipt.observation_id;
    publish(&path, "instance", &wrong, b"old");
    let mut wrong = current.clone();
    wrong.scope = Some("workspace-b".into());
    publish(&path, "account", &wrong, b"bad");
    wrong.scope = None;
    publish(&path, "unknown", &wrong, b"bad");
    publish(&path, "size", &current, b"longer");
    // A plausible filename cannot authorize a different declaration.
    let mut wrong = current.clone();
    wrong.slot.descriptor = BlobHash::of(b"another descriptor").to_string();
    let forged = publish(&path, "forged", &wrong, b"bad");
    let prefix = browser_file::prefix(&current.receipt, &current.slot);
    fs::rename(forged, path.with_file_name(format!("{prefix}forged.pfile"))).unwrap();
    let broken = publish(&path, "broken", &current, b"bad");
    let mut damaged = fs::read(&broken).unwrap();
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(broken, damaged).unwrap();
    settle(&mut run);
    let rejected = resolution(&home, 0);
    assert_eq!(rejected.state, AttachmentState::Unavailable);
    assert!(rejected.matches.is_empty());
    assert!(
        rejected
            .refusals
            .iter()
            .any(|r| r == "invalid browser file frame")
    );
    publish(&path, "current", &current, b"new");
    publish(&path, "again", &current, b"new");
    settle(&mut run);
    let held = resolution(&home, 0);
    assert_eq!(held.state, AttachmentState::Available);
    assert_eq!(held.matches[0].blob, Some(BlobHash::of(b"new")));
    publish(&path, "conflict", &current, b"two");
    settle(&mut run);
    let ambiguous = resolution(&home, 0);
    assert_eq!(ambiguous.state, AttachmentState::Ambiguous);
    assert_eq!(ambiguous.matches.len(), 2);
    let messages = home.read(|r| r.messages(&session(), false));
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].text(), "see");
}

#[test]
fn verified_empty_body_and_refused_transfer_have_distinct_readback() {
    let home = ClaudeHome::new();
    let path = log(&home);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut bytes = MAGIC.to_vec();
    let [empty, mut refused] = append(&mut bytes, 1, 0);
    fs::write(&path, bytes).unwrap();
    refused.refusal = Some("scope_changed".into());
    publish(&path, "refusal", &refused, b"");
    publish(&path, "empty", &empty, b"");
    let (mut run, _lock) = engine(&home, 128);
    settle(&mut run);
    let result = resolution(&home, 0);
    assert_eq!(result.state, AttachmentState::Available);
    let file = &result.matches[0];
    assert_eq!(file.size, 0);
    assert_eq!(home.read(|r| r.attachment_hash(file)), BlobHash::of(b""));
    assert!(home.read(|r| r.attachment_range(file, 0..0)).is_empty());
    let result = resolution(&home, 1);
    assert_eq!(result.state, AttachmentState::Unavailable);
    assert_eq!(result.refusals, ["scope_changed"]);
    assert!(result.matches.is_empty());
    assert_eq!(status(&home), (false, true));
}

#[cfg(feature = "faults")]
#[test]
fn interrupted_streams_publish_no_prefix_and_retry_as_complete_observations() {
    use polylogue_sources::ai_studio::drive_attachments::{AssetBody, PromptBody};
    use polylogue_store::fault::{self, Action};

    let home = ClaudeHome::new();
    let path = log(&home);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let body = b"attachment".repeat(8192);
    let mut bytes = MAGIC.to_vec();
    let [first, _] = append(&mut bytes, 1, body.len() as u64);
    fs::write(&path, bytes).unwrap();
    let spool = home.config(128).spool_dir("ai-studio");
    fs::create_dir_all(&spool).unwrap();
    let prompt=br#"{"chunkedPrompt":{"chunks":[{"role":"user","text":"Describe","driveDocument":{"id":"asset"}}]}}"#;
    fs::write(spool.join("prompt.json"), prompt).unwrap();
    let drive = AssetBody {
        prompt: PromptBody {
            id: "prompt".into(),
            revision: "r1".into(),
            hash: BlobHash::of(prompt),
            size: prompt.len() as u64,
        },
        id: "asset".into(),
        version: "v1".into(),
        mime: "application/octet-stream".into(),
        hash: BlobHash::of(&body),
        size: body.len() as u64,
    }
    .path(&spool);
    {
        let (mut run, _lock) = engine(&home, 128);
        settle(&mut run);
        publish(&path, "held", &first, &body);
        fs::create_dir_all(drive.parent().unwrap()).unwrap();
        fs::write(&drive, &body).unwrap();
        fault::arm("capture.writer_taken", "held.pfile", Action::Fail, 0, 1);
        fault::arm(
            "capture.writer_taken",
            &drive.to_string_lossy(),
            Action::Fail,
            0,
            1,
        );
        let failed = run.run_until_idle().unwrap();
        fault::clear();
        assert!(!failed.errors.is_empty());
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.input WHERE origin IN ('browser-file','ai-studio-drive-attachment')"),0);
    }
    let (mut run, _lock) = engine(&home, 128);
    settle(&mut run);
    let held = resolution(&home, 0);
    assert_eq!(held.state, AttachmentState::Available);
    let reader = run.reads.reader().unwrap();
    let messages = reader
        .messages(&SessionId::parse("ai-studio:prompt").unwrap(), false)
        .unwrap();
    let message = &messages[0];
    let block = message
        .blocks
        .iter()
        .position(|b| !b.attachments().is_empty())
        .unwrap();
    let drive = reader.attachment(&message.id, block, 0).unwrap();
    assert_eq!(drive.state, AttachmentState::Available);
    for file in [&held.matches[0], &drive.matches[0]] {
        assert_eq!(reader.attachment_hash(file).unwrap(), BlobHash::of(&body));
        assert_eq!(
            reader.attachment_range(file, 125..133).unwrap(),
            body[125..133]
        );
    }
}
