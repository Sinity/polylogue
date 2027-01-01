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

/// Text in which no long range occurs twice, so none of it is stored once
/// for two places.
fn distinct(seed: usize, bytes: usize) -> String {
    use std::fmt::Write as _;
    let mut random = vec![0; bytes / 2];
    blake3::Hasher::new()
        .update(&seed.to_le_bytes())
        .finalize_xof()
        .fill(&mut random);
    random.iter().fold(String::new(), |mut text, byte| {
        write!(text, "{byte:02x}").unwrap();
        text
    })
}

/// Lines added to a long file compare the end of what is stored, not all of
/// it each time. All of it is compared again once the file has grown by a
/// sixteenth, and once more when a walk finds it at rest.
#[test]
fn appends_to_a_long_file_compare_it_whole_only_as_it_grows() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = w.engine(64 << 20);
    let line = |n: usize, bytes: usize| user(&format!("u{n}"), "long", &distinct(n, bytes));
    let mut compared = |bytes: &str| {
        w.append("long.jsonl", bytes);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.bytes_stored, bytes.len() as u64);
        (
            report.file_capture.prefix_bytes,
            report.file_capture.prefix_stored_bytes,
        )
    };
    let first = line(0, 5 << 20);
    assert_eq!(
        compared(&first),
        (0, 0),
        "nothing is stored before the first"
    );
    let small = line(1, 100);
    assert_eq!(compared(&small), (4096, 4096), "the end alone");
    assert_eq!(compared(&line(2, 100)), (4096, 4096));
    let stored = fs::metadata(w.file("long.jsonl")).unwrap().len();
    assert_eq!(
        compared(&line(3, 400 << 10)),
        (stored, 0),
        "more than a sixteenth was added since the first comparison"
    );
    assert_eq!(compared(&line(4, 100)), (4096, 4096));

    let length = fs::metadata(w.file("long.jsonl")).unwrap().len();
    drop((engine, _lock));
    let (mut engine, _lock) = w.engine(64 << 20);
    let restarted = engine.run_until_idle().unwrap();
    assert_eq!(restarted.file_capture.prefix_bytes, length, "all of it");
    assert_eq!(restarted.file_capture.prefix_stored_bytes, 0);
    assert_eq!(restarted.bytes_stored, 0);
    drop((engine, _lock));
    let (mut engine, _lock) = w.engine(64 << 20);
    let again = engine.run_until_idle().unwrap();
    assert_eq!(again.file_capture.prefix_bytes, 0, "and only once");
    assert_eq!(again.file_capture.prefix_stored_bytes, 0);
    assert_eq!(again.bytes_read, 0);
}

/// A long file changed in its middle and then appended to is taken for an
/// append at first. The whole comparison after more growth or a restart finds
/// the change, and the file is stored as rewritten. The
/// bytes stored before stay in the archive.
#[test]
fn a_long_file_changed_in_its_middle_is_found_by_growth_or_a_restart() {
    use std::io::Read as _;
    use std::sync::Arc;
    for restarts in [false, true] {
        let w = ClaudeHome::new();
        let config = w.config(64 << 20);
        let path = w.file("middle.jsonl");
        let mut running = Some(w.engine(64 << 20));
        let run = |running: &mut Option<(Engine, _)>| {
            let (engine, _lock) = running.get_or_insert_with(|| w.engine(64 << 20));
            let report = engine.run_until_idle().unwrap();
            assert!(report.errors.is_empty(), "{:?}", report.errors);
            let reads = ReadPool::open(&engine.archive).unwrap();
            let known = reads
                .reader()
                .unwrap()
                .known_input_at(&config.machine, path.as_os_str().as_encoded_bytes())
                .unwrap()
                .unwrap();
            (report, known)
        };
        let long = user("u1", "middle", &distinct(1, 5 << 20));
        let before = user("u0", "middle", "the first line") + &long;
        w.append("middle.jsonl", &before);
        let (_, old) = run(&mut running);

        let last = assistant("a0", "middle", "the last line");
        let mut changed = user("u0", "middle", "the first lime") + &long + &last;
        fs::write(&path, &changed).unwrap();
        let (report, appended) = run(&mut running);
        assert_eq!(report.bytes_stored, last.len() as u64);
        assert_eq!(appended.chain, old.chain, "taken for an append");

        if restarts {
            running = None;
        } else {
            let more = user("u2", "middle", &distinct(2, 400 << 10));
            w.append("middle.jsonl", &more);
            changed.push_str(&more);
        }
        let (whole, new) = run(&mut running);
        assert!(
            whole.bytes_stored > 0 && whole.bytes_stored < changed.len() as u64 / 4,
            "only the parts around the change are new: {}",
            whole.bytes_stored
        );
        assert_ne!(new.chain, old.chain, "stored as rewritten");
        assert_eq!(w.texts("middle").first().unwrap(), "the first lime");

        let engine = &running.as_ref().unwrap().0;
        let reads = ReadPool::open(&engine.archive).unwrap();
        for (known, length, bytes) in [
            (&old, before.len() as u64, &before),
            (&new, new.stored, &changed),
        ] {
            let mut actual = Vec::new();
            reads
                .reader()
                .unwrap()
                .stored_chain(&known.input_id, known.chain.unwrap(), length)
                .unwrap()
                .reader(Arc::new(engine.archive.blobs().unwrap()))
                .read_to_end(&mut actual)
                .unwrap();
            assert!(actual == bytes.as_bytes(), "chain {:?}", known.chain);
        }
    }
}
