use super::*;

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

/// A long session two files state, parsed into a fresh index in many parts
/// under a workers' share of two parts beside many short chains, is
/// composed whole once for each batch the writer commits, and the writer's
/// batches end by its own bounds or a reader, not at each part: a part
/// that waits for room ends no batch (docs/architecture.md, When a batch
/// commits).
#[test]
fn a_long_session_in_many_parts_is_composed_whole_once_per_batch() {
    const CHUNK: u64 = 8 << 10;
    const MESSAGES: usize = 3_000;
    const SHORT: usize = 400;
    let w = ClaudeHome::new();
    let mut lines = String::new();
    for i in 0..MESSAGES {
        lines += &user(
            &format!("u{i}"),
            "copied",
            &format!("quokka prompt {i} {}", "x".repeat(200)),
        );
    }
    // The second file states every message the first does: each part of
    // whichever is parsed second names the session for whole composition.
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
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut e = Engine::new(config, archive).unwrap();
    let before = polylogue_store::writer::record().sessions_composed_whole;
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let composed = polylogue_store::writer::record().sessions_composed_whole - before;
    let parts = lines.len() as u64 / CHUNK;
    assert!(parts >= 80, "{parts} parts of each file");
    assert!(
        composed * 8 <= parts,
        "the session was composed whole {composed} times over {parts} parts of each file"
    );
    assert_eq!(w.texts("copied").len(), MESSAGES);
}
