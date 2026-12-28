use super::*;
use polylogue_store::writer::counted::{BATCHES, WHOLE_SESSIONS};

/// More messages than SQLite takes parameters in one statement.
const PAST_THE_PARAMETER_LIMIT: usize = 32_767 + 233;

/// A session past SQLite's parameter limit exports every message without
/// listing message IDs as parameters.
#[test]
fn a_session_past_the_parameter_limit_exports_whole() {
    let w = ClaudeHome::new();
    let mut lines = String::new();
    for i in 0..PAST_THE_PARAMETER_LIMIT {
        lines += &if i % 2 == 0 {
            user(&format!("u{i}"), "big", &format!("quokka prompt {i}"))
        } else {
            assistant(&format!("a{i}"), "big", &format!("quokka answer {i}"))
        };
    }
    w.append("big.jsonl", &lines);
    w.append("small.jsonl", &user("s1", "small", "kept"));
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);

    let export = w.export("claude-code:big");
    let exported: Vec<String> = export
        .iter()
        .filter_map(|record| match record {
            polylogue_model::bundle::Record::Message(record) => Some(record.message.text()),
            _ => None,
        })
        .collect();
    let expected: Vec<String> = (0..PAST_THE_PARAMETER_LIMIT)
        .map(|i| {
            if i % 2 == 0 {
                format!("quokka prompt {i}")
            } else {
                format!("quokka answer {i}")
            }
        })
        .collect();
    assert_eq!(exported, expected);

    assert_eq!(w.texts("small"), ["kept"]);
}

/// Give the parsers room for two parts. The ready queue can drain
/// repeatedly as hundreds of short chains finish alongside the two
/// copies, and none of these drains commits. Identical source
/// claims need no whole-session composition.
#[test]
fn refilling_parse_workers_keeps_a_multipart_session_in_the_open_batch() {
    const CHUNK: u64 = 2 << 10;
    const MESSAGES: usize = 100;
    const SHORT: usize = 400;
    let w = ClaudeHome::new();
    let expected: Vec<_> = (0..MESSAGES)
        .map(|i| format!("quokka prompt {i} {}", "x".repeat(600)))
        .collect();
    let mut lines = String::new();
    for (i, text) in expected.iter().enumerate() {
        lines += &user(&format!("u{i}"), "copied", text);
    }
    w.append("first.jsonl", &lines);
    w.append("copy.jsonl", &lines);
    // Short chains parsed beside them end often, and each end is a step of
    // the loop.
    for i in 0..SHORT {
        w.append(
            &format!("short{i}.jsonl"),
            &user(&format!("s{i}"), &format!("short{i}"), "brief"),
        );
    }
    {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    delete_index(&w.root);
    let mut config = w.config(CHUNK);
    config.workers = 3;
    config.bytes_in_flight = 2 * CHUNK;
    // This counts the batches that parsing needs. A walk of the sources would
    // end one more: its one report is answered after the open batch commits.
    config.captures = false;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut e = Engine::new(config, archive).unwrap();
    let before = (WHOLE_SESSIONS.get(), BATCHES.get());
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let composed = WHOLE_SESSIONS.get() - before.0;
    let batches = BATCHES.get() - before.1;
    let parts = lines.len() as u64 / CHUNK;
    assert!(parts >= 24, "{parts} parts of each file");
    assert_eq!(composed, 0);
    assert!(
        batches < parts / 2,
        "{batches} batches committed {parts} parts of each file"
    );
    assert_eq!(w.texts("copied"), expected);
}
