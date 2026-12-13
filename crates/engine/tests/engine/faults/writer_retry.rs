use super::*;
use polylogue_testkit::{ClaudeHome, claude_user as user};
use std::io::Read;
use std::sync::Arc;

fn exactly_stored(w: &ClaudeHome, file: &str) {
    let pool = w.reads();
    let r = pool.reader().unwrap();
    let known = r
        .known_input_at("test-machine", w.file(file).as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    let expected = fs::read(w.file(file)).unwrap();
    assert_eq!(known.stored, expected.len() as u64);
    let chain_number = known.chain.unwrap();
    let state = r.chain_state(&known.input_id, chain_number).unwrap();
    assert_eq!(state.parsed_to(), known.stored);
    let chain = r
        .stored_chain(&known.input_id, chain_number, known.stored)
        .unwrap();
    let store = Arc::new(polylogue_store::paths::HomePaths::of(&w.root).blobs());
    let mut actual = Vec::new();
    chain.reader(store).read_to_end(&mut actual).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn a_new_input_retries_without_a_source_change_or_restart() {
    for point in [
        "write.archive_commit",
        "capture.after_commit",
        "write.index_commit",
    ] {
        fault::clear();
        let w = ClaudeHome::new();
        w.append("new.jsonl", &user("one", "new", "new stored body"));
        let (mut engine, _lock) = w.engine(256);
        // A lost archive receipt must not hide the commit from its follower.
        polylogue_testkit::install_empty_index(&mut engine);
        fault::arm(point, "", Action::Fail, 0, 64);
        let failed = engine.run_until_idle().unwrap();
        assert!(!failed.errors.is_empty(), "{point}: {failed:?}");
        assert!(
            failed.errors.iter().all(|e| e
                .to_string()
                .contains(&format!("injected fault at {point}"))),
            "{point}: {failed:?}"
        );
        if point == "capture.after_commit" {
            assert_eq!(w.texts("new"), ["new stored body"]);
            exactly_stored(&w, "new.jsonl");
        } else {
            assert!(w.texts("new").is_empty(), "{point}");
        }
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.revision"),
            i64::from(point != "write.archive_commit"),
            "{point}"
        );
        fault::clear();
        let retry = engine.run_until_idle().unwrap();
        assert!(retry.errors.is_empty(), "{point}: {retry:?}");
        assert_eq!(w.texts("new"), ["new stored body"]);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(w.texts("new"), ["new stored body"]);
        exactly_stored(&w, "new.jsonl");
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.revision"),
            1,
            "{point}"
        );
    }
}

#[test]
fn append_and_rewrite_failures_keep_other_inputs_and_retry_the_rejected_one() {
    for rewrite in [false, true] {
        fault::clear();
        let w = ClaudeHome::new();
        w.append("target.jsonl", &user("old", "target", "old body"));
        let (mut engine, _lock) = w.engine(256);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let pool = w.reads();
        let r = pool.reader().unwrap();
        let known = r
            .known_input_at(
                "test-machine",
                w.file("target.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .unwrap();
        drop(r);
        drop(pool);
        let replacement = (0..12)
            .map(|n| {
                user(
                    &if rewrite && n == 0 {
                        "old".into()
                    } else {
                        format!("new-{n}")
                    },
                    "target",
                    &format!("new body {n}"),
                )
            })
            .collect::<String>();
        if rewrite {
            fs::write(w.file("target.jsonl"), &replacement).unwrap();
        } else {
            w.append("target.jsonl", &replacement);
        }
        w.append("unrelated.jsonl", &user("other", "other", "other stored"));
        fault::arm("write.input", &known.input_id, Action::Fail, 0, 64);
        let failed = engine.run_until_idle().unwrap();
        assert!(!failed.errors.is_empty());
        assert_eq!(w.texts("target"), ["old body"]);
        assert_eq!(w.texts("other"), ["other stored"]);
        fault::clear();
        let retry = engine.run_until_idle().unwrap();
        assert!(retry.errors.is_empty(), "rewrite={rewrite}: {retry:?}");
        // Ties in timestamp make the order unspecified, so compare sorted.
        let mut got = w.texts("target");
        got.sort();
        let mut want: Vec<String> = (0..12).map(|n| format!("new body {n}")).collect();
        if !rewrite {
            want.push("old body".into());
        }
        want.sort();
        assert_eq!(got, want, "rewrite={rewrite}");
        exactly_stored(&w, "target.jsonl");
        assert_eq!(w.texts("other"), ["other stored"]);
    }
    fault::clear();
}

#[test]
fn a_growing_rewrite_after_restart_replaces_the_input_with_its_new_contents() {
    let w = ClaudeHome::new();
    w.append("rewrite.jsonl", &user("same", "target", "before"));
    {
        let (mut engine, _lock) = w.engine(256);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    let body = "complete replacement ".repeat(50);
    fs::write(w.file("rewrite.jsonl"), user("same", "target", &body)).unwrap();
    let (mut engine, _lock) = w.engine(256);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(w.texts("target"), [body]);
    exactly_stored(&w, "rewrite.jsonl");
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision"),
        2
    );
}
