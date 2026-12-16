//! A file that grows is stored as an append only when its stored bytes
//! still begin it (docs/capture.md, one file never stops the others).
//! That is proved from the file alone: each extent the archive holds as
//! one whole blob by the hash of the file's bytes over it, with nothing
//! read back from the archive.

use super::*;

/// Three appends to one file: each proves the whole stored prefix, and
/// none reads a stored byte to do it.
#[test]
fn an_append_proves_its_stored_prefix_without_reading_the_archive() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = w.engine(64 << 20);
    let mut stored = 0;
    for n in 0..4 {
        let line = user(&format!("u{n}"), "grows", &format!("line {n} ").repeat(200));
        w.append("grows.jsonl", &line);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(
            report.file_capture.prefix_bytes, stored,
            "append {n} compared the bytes stored before it"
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

/// A file truncated to a prefix of its stored bytes and then written again
/// on the same inode, still short of what is stored, holds only stored
/// bytes: it keeps its chain and stores nothing (docs/archive.md, stored
/// inputs).
#[test]
fn regrowth_after_truncation_within_the_stored_bytes_keeps_the_chain() {
    use std::os::unix::fs::MetadataExt;
    let w = ClaudeHome::new();
    let (mut engine, _lock) = w.engine(64 << 20);
    let lines: Vec<String> = (0..3)
        .map(|n| user(&format!("u{n}"), "regrown", &format!("line {n}")))
        .collect();
    w.append("regrown.jsonl", &lines.concat());
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let path = w.file("regrown.jsonl");
    let inode = fs::metadata(&path).unwrap().ino();
    let chains = || w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision");
    assert_eq!(chains(), 1);

    for prefix in [&lines[..1], &lines[..2]] {
        fs::write(&path, prefix.concat()).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(
            report.bytes_stored,
            0,
            "{} lines are stored bytes",
            prefix.len()
        );
        assert_eq!(chains(), 1, "{} lines keep the chain", prefix.len());
    }
}
