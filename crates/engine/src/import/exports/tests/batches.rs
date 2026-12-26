//! An export's items commit in batches of about `chunk` bytes.
use super::*;

const CONVERSATIONS: usize = 10;

/// Ten conversations whose array elements all have the same length, in
/// delivery order (oldest first).
fn equal_conversations() -> Vec<u8> {
    let values: Vec<_> = (0..CONVERSATIONS)
        .map(|i| {
            let id = format!("c{i:02}");
            let message = format!("{id}-m");
            let text = format!("body of {id}");
            conversation(&id, 11 + i as u64, &[(message.as_str(), text.as_str())])
        })
        .collect();
    serde_json::to_vec_pretty(&values).unwrap()
}

fn all_texts(w: &ClaudeHome) -> Vec<Vec<String>> {
    (0..CONVERSATIONS)
        .map(|i| texts(w, &format!("chatgpt:c{i:02}")))
        .collect()
}

/// Imports `bytes` with `chunk`; returns the home and the index transactions
/// that committed its sessions: each such transaction gives the sessions it
/// wrote its change counter (the search and derive threads' own
/// transactions do not).
fn import(bytes: &[u8], chunk: u64) -> (ClaudeHome, i64) {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    fs::write(&path, bytes).unwrap();
    let (mut e, _lock) = engine(&w, chunk);
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    let committed = w.count("SELECT count(DISTINCT commit_number) AS n FROM session");
    drop(e);
    (w, committed)
}

/// The length every item of [`equal_conversations`] has in the stored export.
fn item_length(w: &ClaudeHome) -> u64 {
    assert_eq!(
        w.count("SELECT count(DISTINCT source_length) AS n FROM message_parse"),
        1,
        "the items differ in length"
    );
    w.count("SELECT source_length AS n FROM message_parse LIMIT 1") as u64
}

#[test]
fn an_export_commits_one_transaction_per_chunk_of_items() {
    let bytes = equal_conversations();
    let (whole, whole_commits) = import(&bytes, 1 << 40);
    let item = item_length(&whole);
    // Three items reach the chunk and two do not: items 1-3, 4-6 and 7-9 each
    // commit, and the tenth commits with the export's completion.
    let (batched, batched_commits) = import(&bytes, item * 5 / 2);
    assert_eq!(batched_commits - whole_commits, 3);
    let expected: Vec<Vec<String>> = (0..CONVERSATIONS)
        .map(|i| vec![format!("body of c{i:02}")])
        .collect();
    assert_eq!(all_texts(&whole), expected);
    assert_eq!(all_texts(&batched), expected);
    let records = "SELECT sum(used+skipped+unreadable) AS n FROM parse_state";
    assert_eq!(batched.count(records), whole.count(records));
    assert_eq!(
        batched.count("SELECT parsed_length AS n FROM parse_state"),
        bytes.len() as i64
    );
}

/// A parse stopped after its second batch keeps the six items those batches
/// committed; parsed again, the export continues after them and ends with
/// what an uninterrupted parse commits.
#[cfg(feature = "faults")]
#[test]
fn a_stopped_export_resumes_after_its_last_committed_batch() {
    use polylogue_store::fault::{self, Action};
    let bytes = equal_conversations();
    let (whole, _) = import(&bytes, 1 << 40);
    let chunk = item_length(&whole) * 5 / 2;
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    fs::write(&path, &bytes).unwrap();
    {
        let (mut e, _lock) = engine(&w, chunk);
        fault::clear();
        // Items 1-7 parse; the eighth stops the parse with the seventh
        // parsed but not yet committed.
        fault::arm("parse", &path.to_string_lossy(), Action::Panic, 7, 1);
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        fault::clear();
        assert_eq!(report.work.errors.len(), 1, "{report:?}");
        assert!(
            report.work.errors[0]
                .to_string()
                .contains("injected panic at parse"),
            "{report:?}"
        );
    }
    let committed: Vec<_> = all_texts(&w)
        .iter()
        .map(|texts| !texts.is_empty())
        .collect();
    assert_eq!(
        committed,
        [
            true, true, true, true, true, true, false, false, false, false
        ]
    );
    assert_eq!(w.count("SELECT parsed_length AS n FROM parse_state"), 0);
    let (mut e, _lock) = engine(&w, chunk);
    polylogue_store::fixture::older_parse(&e.archive, "chatgpt").unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(all_texts(&w), all_texts(&whole));
    let records = "SELECT sum(used+skipped+unreadable) AS n FROM parse_state";
    assert_eq!(w.count(records), whole.count(records));
    assert_eq!(
        w.count("SELECT parsed_length AS n FROM parse_state"),
        bytes.len() as i64
    );
}

/// Capture and catch up in a fresh engine. An interruption permits exactly
/// the given number of export handovers before failing the rest of the pass.
#[cfg(feature = "faults")]
fn read(w: &ClaudeHome, import: Option<&std::path::Path>, stop_after: Option<u32>) {
    use polylogue_store::fault::{self, Action};
    let (mut e, _lock) = engine(w, 1);
    if let Some(path) = import {
        let captured = e
            .archive
            .prepare_bytes(&mut fs::File::open(path).unwrap())
            .unwrap();
        let origin = polylogue_sources::origin::by_name("chatgpt").unwrap();
        e.import_pending(path, origin, captured, &mut ImportReport::default())
            .unwrap()
            .unwrap();
    }
    fault::clear();
    if let Some(deliveries) = stop_after {
        fault::arm("export.delivery", "", Action::Fail, deliveries, u32::MAX);
    }
    let errors = e.run_until_idle().unwrap().errors;
    fault::clear();
    assert_eq!(errors.is_empty(), stop_after.is_none(), "{errors:?}");
    let report = e.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// The index built in steps holds what one built from the archive alone does.
#[cfg(feature = "faults")]
fn assert_rebuilds_the_same(w: &ClaudeHome, when: &str) {
    assert_eq!(w.count("SELECT count(*) AS n FROM parser_checkpoint"), 0);
    let first = polylogue_testkit::set_index_aside(w);
    read(w, None, None);
    let differences = polylogue_testkit::index_differences(&first, &w.index_db());
    assert!(differences.is_empty(), "{when}: {differences}");
    fs::remove_dir_all(first.parent().unwrap()).unwrap();
}

/// A recording that grows by a rewind has other items at the places already
/// delivered. A parse of the shorter one, finished or cut by a restart, is
/// not gone on from.
#[cfg(feature = "faults")]
#[test]
fn a_grown_export_starts_its_deliveries_again() {
    let short = concat!(
        r#"{"sessionId":"recording","projectHash":"example","kind":"main"}"#,
        "\n",
        r#"{"id":"u1","type":"user","content":"question"}"#,
        "\n",
        r#"{"id":"a1","type":"gemini","content":"dropped answer"}"#,
        "\n",
        r#"{"id":"u2","type":"user","content":"dropped question"}"#,
        "\n",
    );
    let long = [
        short,
        concat!(
            r#"{"$rewindTo":"a1"}"#,
            "\n",
            r#"{"id":"u3","type":"user","content":"other question"}"#,
            "\n",
            r#"{"id":"a3","type":"gemini","content":"other answer"}"#,
            "\n",
            r#"{"id":"u4","type":"user","content":"last question"}"#,
            "\n",
        ),
    ]
    .concat();
    let session = "gemini-cli:recording";
    let expected = [
        "question",
        "other question",
        "other answer",
        "last question",
    ];
    for (cut_short, cut_long) in [(false, false), (false, true), (true, false), (true, true)] {
        let when = format!("shorter cut: {cut_short}, longer cut: {cut_long}");
        let w = ClaudeHome::new();
        let dir = w.home.join(".gemini/tmp/project/chats");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("session-one.jsonl");
        fs::write(&path, short).unwrap();
        read(&w, None, cut_short.then_some(2));
        let whole = ["question", "dropped answer", "dropped question"];
        let held = if cut_short { &whole[..2] } else { &whole[..] };
        assert_eq!(texts(&w, session), held, "{when}");

        fs::write(&path, &long).unwrap();
        if cut_long {
            // Capture can race the unfinished shorter parse. Let neither
            // version deliver until the growth is stored, then interrupt
            // the replacement after its first two handovers.
            read(&w, None, Some(0));
            assert_eq!(texts(&w, session), held, "{when}");
            read(&w, None, Some(2));
            // A finished parse stands until its replacement is read whole.
            let held = if cut_short {
                &expected[..2]
            } else {
                &whole[..]
            };
            assert_eq!(texts(&w, session), held, "{when}");
        }
        read(&w, None, None);
        assert_eq!(texts(&w, session), expected, "{when}");
        assert_eq!(w.count("SELECT count(*) AS n FROM parse_state"), 1);
        assert_rebuilds_the_same(&w, &when);

        // The shorter one again takes nothing of the longer one away.
        fs::write(&path, short).unwrap();
        read(&w, None, None);
        assert_eq!(texts(&w, session), expected, "{when}");
        assert_rebuilds_the_same(&w, &when);
    }
}

/// Two exports of one account order their conversations differently. Either
/// can come first, and either can be cut by a restart.
#[cfg(feature = "faults")]
#[test]
fn a_longer_and_a_shorter_export_agree_in_either_order() {
    let newer = |messages: &[(&str, &str)]| conversation("newer", 3, messages);
    let older = conversation("older", 2, &[("o", "older body")]);
    let short = vec![newer(&[("n", "newer body")]), older.clone()];
    let long = vec![
        older,
        newer(&[("n", "newer body"), ("n2", "a later turn")]),
        conversation("oldest", 1, &[("x", "oldest body")]),
        conversation("newest", 4, &[("y", "newest body")]),
    ];
    for long_first in [false, true] {
        for (cut_first, cut_second) in [(false, false), (true, false), (false, true)] {
            let when = format!("longer first: {long_first}, cut: {cut_first}, {cut_second}");
            let w = ClaudeHome::new();
            let mut files = [("short", &short), ("long", &long)];
            if long_first {
                files.reverse();
            }
            for ((name, conversations), cut) in files.into_iter().zip([cut_first, cut_second]) {
                fs::create_dir(w.dir.path().join(name)).unwrap();
                let path = w.dir.path().join(name).join("conversations.json");
                fs::write(&path, serde_json::to_vec(conversations).unwrap()).unwrap();
                // The restart's own pass goes on with what the import left.
                read(&w, Some(&path), cut.then_some(2));
                read(&w, None, None);
            }
            for (session, expected) in [
                ("chatgpt:oldest", &["oldest body"][..]),
                ("chatgpt:older", &["older body"]),
                ("chatgpt:newer", &["newer body", "a later turn"]),
                ("chatgpt:newest", &["newest body"]),
            ] {
                assert_eq!(texts(&w, session), expected, "{when}: {session}");
            }
            assert_rebuilds_the_same(&w, &when);
        }
    }
}

/// A stop between two deliveries leaves the chain's parse where it is: the
/// same parser version goes on after the committed items and writes none of
/// them again.
#[cfg(feature = "faults")]
#[test]
fn a_stopped_export_writes_its_committed_items_once() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    fs::write(&path, equal_conversations()).unwrap();
    read(&w, Some(&path), Some(2));
    let committed: Vec<_> = all_texts(&w).iter().map(Vec::len).collect();
    assert_eq!(committed, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(w.count("SELECT count(*) AS n FROM parser_checkpoint"), 1);
    let first_items = "SELECT max(commit_number) AS n FROM session
                       WHERE id IN ('chatgpt:c00', 'chatgpt:c01')";
    let written = w.count(first_items);
    read(&w, None, None);
    let committed: Vec<_> = all_texts(&w).iter().map(Vec::len).collect();
    assert_eq!(committed, [1; CONVERSATIONS]);
    assert_eq!(w.count(first_items), written);
    assert_rebuilds_the_same(&w, "one stop");
}
