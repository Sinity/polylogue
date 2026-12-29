//! A transcript composed again from the captured bytes it was made of.
use polylogue_model::read::ReadAt;
use polylogue_model::{Message, SessionId};
use polylogue_store::Reader;
use polylogue_store::assets::AttachmentState;
use polylogue_testkit::{ClaudeHome, Morrow, MorrowSet};

type File = (AttachmentState, Option<polylogue_model::BlobHash>);

/// The session as captured by now, its files, and how many sessions were composed.
/// Without `with_parents` the inherited part must be refused.
fn past(reader: &Reader<'_>, id: &SessionId, with_parents: bool) -> (Vec<Message>, Vec<File>, u64) {
    let now = ReadAt::Position(reader.read_position().unwrap());
    let captures = reader.transcript_captures(id, &now, None).unwrap();
    let (past, gaps) = polylogue_engine::replay_transcript(reader, captures).unwrap();
    assert!(gaps.is_empty(), "{id}: {gaps:?}");
    assert_eq!(past.messages(id, true).is_ok(), with_parents, "{id}");
    let messages = past.messages(id, with_parents).unwrap();
    let files = messages
        .iter()
        .flat_map(|message| {
            message
                .blocks
                .iter()
                .enumerate()
                .flat_map(move |(block, body)| {
                    (0..body.attachments().len()).map(move |index| (message, block, index))
                })
        })
        .map(|(message, block, index)| {
            let found = past.attachment(&message.id, block, index).unwrap();
            (found.state, found.matches[0].blob)
        })
        .collect();
    let sessions = past
        .query(
            "SELECT count(*) AS n FROM session WHERE has_transcript = 1",
            &[],
        )
        .unwrap();
    (messages, files, sessions[0]["n"].as_u64().unwrap())
}

/// Morrow holds exports, forks, inherited messages, compactions
/// and subagents.
#[test]
fn every_session_as_captured_by_now_is_the_session_shown() {
    let morrow = Morrow::build(MorrowSet::Main);
    let pool = morrow.reads();
    let reader = pool.reader().unwrap();
    let ids = reader
        .query(
            "SELECT id FROM session WHERE has_transcript = 1 ORDER BY id",
            &[],
        )
        .unwrap();
    assert!(ids.len() > 5);
    let mut incomplete = 0;
    for row in ids {
        let id = SessionId::parse(row["id"].as_str().unwrap()).unwrap();
        // One fork of the example states no branch point.
        let with_parents = reader.messages(&id, true).is_ok();
        incomplete += usize::from(!with_parents);
        let shown = reader.messages(&id, with_parents).unwrap();
        let (messages, _, _) = past(&reader, &id, with_parents);
        assert_eq!(messages, shown, "{id}");
    }
    assert_eq!(incomplete, 1);
}

/// The other conversations of an export are read past, not composed.
#[test]
fn one_conversation_of_an_export_composes_only_itself() {
    let home = ClaudeHome::new();
    let export = home.dir.path().join("conversations.json");
    let count = 60;
    let file = polylogue_testkit::schedule::chatgpt_export("conversations.json", count);
    std::fs::write(&export, file.bytes).unwrap();
    let (mut engine, _lock) = home.engine(4096);
    engine.import(&[export]).unwrap();
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let all = reader.query("SELECT id FROM session", &[]).unwrap();
    assert_eq!(all.len(), count);
    let id = SessionId::parse("chatgpt:conversation-7").unwrap();
    let (messages, _, composed) = past(&reader, &id, true);
    assert_eq!(messages, reader.messages(&id, true).unwrap());
    assert_eq!(composed, 1);
}

/// A file lies beside the transcript in the export, under the name another
/// member of the export gives it.
#[test]
fn a_file_of_an_export_is_found_as_captured() {
    let home = ClaudeHome::new();
    let export = home.dir.path().join("export");
    std::fs::create_dir_all(&export).unwrap();
    let conversation = serde_json::json!([{
        "id": "c", "title": "One file", "current_node": "node", "mapping": {"node": {
            "id": "node", "parent": null, "children": [], "message": {
                "id": "m", "author": {"role": "user"}, "create_time": 1_700_000_000,
                "content": {"content_type": "multimodal_text", "parts": [{
                    "content_type": "image_asset_pointer",
                    "asset_pointer": "file-service://file-Native"
                }]}, "metadata": {}
            }
        }}
    }]);
    let names = serde_json::json!({"file-Native.dat": "named.png"});
    std::fs::write(export.join("conversations.json"), conversation.to_string()).unwrap();
    std::fs::write(export.join("file-Native.dat"), b"native bytes").unwrap();
    std::fs::write(
        export.join("conversation_asset_file_names.json"),
        names.to_string(),
    )
    .unwrap();
    let (mut engine, _lock) = home.engine(4096);
    engine.import(&[export]).unwrap();
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let (messages, files, _) = past(&reader, &SessionId::parse("chatgpt:c").unwrap(), true);
    assert_eq!(messages.len(), 1);
    let bytes = polylogue_model::BlobHash::of(b"native bytes");
    assert_eq!(files, [(AttachmentState::Available, Some(bytes))]);
}
