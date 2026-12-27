use super::*;

#[test]
fn an_older_inputs_parse_prefix_does_not_commit_a_late_append_early() {
    let w = ClaudeHome::new();
    let first: String = (0..10)
        .map(|n| user(&format!("u{n}"), "late", "original message"))
        .collect();
    w.append("late.jsonl", &first);
    fs::File::open(w.file("late.jsonl"))
        .unwrap()
        .set_modified(std::time::SystemTime::UNIX_EPOCH)
        .unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    e.config.chunk = 256;
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    let later = user("u-later", "late", "late appended message");
    w.append("late.jsonl", &later);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 2);
    // An append at the same location writes no observation; its revision's
    // length is the captured prefix.
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 1);
    let captured = w.count("SELECT length AS n FROM inputs.revision WHERE kind='appended'");
    assert!(captured > first.len() as i64 && captured <= (first.len() + later.len()) as i64);
    assert_eq!(
        w.count("SELECT length AS n FROM inputs.revision ORDER BY number DESC LIMIT 1"),
        (first.len() + later.len()) as i64
    );
    let mut expected = vec!["original message"; 10];
    expected.push("late appended message");
    assert_eq!(w.texts("late"), expected);
}

#[test]
fn empty_live_inputs_keep_observations_and_later_appends_without_empty_extents() {
    let w = ClaudeHome::new();
    w.append("empty.jsonl", "");
    {
        let (mut e, _lock) = w.engine(64 << 20);
        let first = e.run_until_idle().unwrap();
        assert!(first.errors.is_empty(), "{:?}", first.errors);
        assert_eq!(first.bytes_read, 0);
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.observation WHERE kind='first' AND length=0"),
            1
        );
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.revision WHERE length=0"),
            1
        );
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.extent"), 0);
        assert_eq!(w.count("SELECT count(*) AS n FROM session"), 0);
        assert_eq!(e.run_until_idle().unwrap().inputs_changed, 0);
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 1);
    }
    let (mut e, lock) = w.engine(64 << 20);
    assert_eq!(e.run_until_idle().unwrap().inputs_changed, 0);
    let first = user("u1", "empty", "first actual message");
    w.append("empty.jsonl", &first);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.texts("empty"), ["first actual message"]);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision GROUP BY input, chain"),
        2
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.extent WHERE length=0"),
        0
    );
    // Emptied, the file holds no byte that differs from its chain: the
    // chain seen back holding nothing (docs/archive.md, observations).
    fs::write(w.file("empty.jsonl"), "").unwrap();
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.observation WHERE kind='back' AND revision IS NULL AND chain=(SELECT number FROM inputs.chain) AND length=0"),
        1
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 2);
    drop(e);
    drop(lock);
    let (mut e, _lock) = w.engine(64 << 20);
    assert_eq!(e.run_until_idle().unwrap().inputs_changed, 0);
    let later = user("u2", "empty", "message after truncation");
    w.append("empty.jsonl", &later);
    // The bytes written after it differ from the chain's: a new chain.
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 3);
    let rewritten = w.count("SELECT max(chain) AS n FROM inputs.revision");
    assert_ne!(rewritten, 1);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.extent WHERE length=0"),
        0
    );
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let inputs = reader.known_inputs(&e.config.machine).unwrap();
    assert_eq!(inputs.len(), 1);
    let input = &inputs[0];
    let chain = w.count("SELECT number AS n FROM inputs.chain");
    let store = polylogue_store::paths::HomePaths::of(&w.root).blobs();
    assert_eq!(
        reader
            .stored_chain(&input.input_id, chain, first.len() as u64)
            .unwrap()
            .read_range(&store, 0, first.len() as u64)
            .unwrap(),
        first.as_bytes()
    );
    assert_eq!(
        reader
            .stored_chain(&input.input_id, rewritten, later.len() as u64)
            .unwrap()
            .read_range(&store, 0, later.len() as u64)
            .unwrap(),
        later.as_bytes()
    );
}
