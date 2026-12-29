//! A transcript composed again from the captured bytes it was made of.
use polylogue_model::read::ReadAt;
use polylogue_model::{Message, SessionId};
use polylogue_store::Reader;
use polylogue_testkit::{ClaudeHome, Morrow, MorrowSet};

/// The session as captured by now, and how many sessions were composed.
fn past(reader: &Reader<'_>, id: &SessionId) -> (Vec<Message>, Vec<String>, u64) {
    let now = ReadAt::Position(reader.read_position().unwrap());
    let captures = reader.transcript_captures(id, &now, None).unwrap();
    let (past, gaps) = polylogue_engine::replay_transcript(reader, captures).unwrap();
    assert!(gaps.is_empty(), "{id}: {gaps:?}");
    let messages = past.messages(id, true).unwrap();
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
            format!("{} {:?}", message.id, found.state)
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

/// Morrow holds exports with files, forks, inherited messages, compactions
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
    let mut files = 0;
    for row in ids {
        let id = SessionId::parse(row["id"].as_str().unwrap()).unwrap();
        let shown = reader.messages(&id, true).unwrap();
        let (messages, found, _) = past(&reader, &id);
        assert_eq!(messages, shown, "{id}");
        let mut now = Vec::new();
        for message in &shown {
            for (block, body) in message.blocks.iter().enumerate() {
                for index in 0..body.attachments().len() {
                    let state = reader.attachment(&message.id, block, index).unwrap().state;
                    now.push(format!("{} {state:?}", message.id));
                }
            }
        }
        files += now.len();
        assert_eq!(found, now, "{id}");
    }
    assert!(files > 0, "no session of the example has a file");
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
    let (messages, _, composed) = past(&reader, &id);
    assert_eq!(messages, reader.messages(&id, true).unwrap());
    assert_eq!(composed, 1);
}
