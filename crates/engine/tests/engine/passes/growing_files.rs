//! A file that grows is stored as an append only when its stored bytes
//! still begin it (docs/capture.md, one file never stops the others).
//! That is proved from the file alone: each extent the archive holds as
//! one whole blob by the hash of the file's bytes over it, with nothing
//! read back from the archive.

use super::*;

/// Three appends to a file this run stored: each compares the last 4 KiB
/// before the stored end, not the whole stored prefix, and none reads a
/// stored byte through a blob comparison.
#[test]
fn an_append_to_a_file_stored_in_this_run_compares_its_tail() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = w.engine(64 << 20);
    let mut stored = 0;
    for n in 0..4 {
        let line = user(
            &format!("u{n}"),
            "grows",
            &format!("line {n} ").repeat(1000),
        );
        w.append("grows.jsonl", &line);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(
            report.file_capture.prefix_bytes,
            stored.min(4096),
            "append {n} compared the tail of the bytes stored before it"
        );
        assert_eq!(
            report.file_capture.prefix_stored_bytes, 0,
            "append {n} read stored bytes back"
        );
        assert_eq!(report.file_capture.prefix_encoded_bytes, 0);
        assert_eq!(report.bytes_stored, line.len() as u64);
        stored += line.len() as u64;
    }
    assert_eq!(w.texts("grows").len(), 4);
}

/// A file whose earlier bytes changed in place is not an append, however
/// its length and its later bytes look: the hash of the changed extent
/// differs, and the file is stored as rewritten.
#[test]
fn a_prefix_changed_in_place_is_not_taken_for_an_append() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = w.engine(64 << 20);
    let first = user("u0", "edited", "the first line");
    w.append("edited.jsonl", &first);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());

    // Same length, one byte different, and a new line after it.
    let changed = user("u0", "edited", "the first lime");
    assert_eq!(changed.len(), first.len());
    let second = assistant("a0", "edited", "the second line");
    fs::write(w.file("edited.jsonl"), changed.clone() + &second).unwrap();
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.file_capture.prefix_stored_bytes, 0);
    assert_eq!(
        report.bytes_stored,
        (changed.len() + second.len()) as u64,
        "the whole file is stored again"
    );
    assert_eq!(w.texts("edited"), ["the first lime", "the second line"]);
}

/// Building the index again from the stored bytes reads each stored byte
/// once, whatever the number of workers and however the chains are found.
#[test]
fn a_rebuild_reads_each_stored_byte_once() {
    let w = ClaudeHome::new();
    let mut stored = 0;
    for n in 0..40 {
        let session = format!("s{n}");
        let lines: String = (0..30)
            .map(|i| {
                user(
                    &format!("u{n}-{i}"),
                    &session,
                    &format!("line {i} ").repeat(40),
                )
            })
            .collect();
        stored += lines.len() as u64;
        w.append(&format!("{session}.jsonl"), &lines);
    }
    {
        let (mut engine, _lock) = w.engine(4096);
        let first = engine.run_until_idle().unwrap();
        assert!(first.errors.is_empty(), "{:?}", first.errors);
        assert_eq!(first.bytes_stored, stored);
    }
    delete_index(&w.root);
    let mut config = w.config(4096);
    config.captures = false;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    let rebuilt = engine.run_until_idle().unwrap();
    assert!(rebuilt.errors.is_empty(), "{:?}", rebuilt.errors);
    assert_eq!(
        rebuilt.bytes_read, stored,
        "each stored byte is parsed once"
    );
    assert_eq!(rebuilt.messages_written, 40 * 30);
}
