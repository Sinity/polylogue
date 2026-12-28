use super::*;
use crate::ReadPool;
use crate::fault::{self, Action};
use crate::fixture::writer::{SourceStep, WriterArchive, link, prose, seen, sid, step};

fn contracts() -> [ParserContract; 1] {
    [ParserContract::Expected {
        origin: "claude-code".into(),
        version: "synthetic=1".into(),
    }]
}

fn steps_with(pool: &ReadPool, session: &str, on_disk: Option<u64>) -> SessionSteps {
    pool.reader()
        .unwrap()
        .session_steps(&contracts(), &sid(session), |machine, path| {
            assert_eq!(machine, "m");
            assert_eq!(path, format!("/p/{session}").as_bytes());
            on_disk
        })
        .unwrap()
        .unwrap()
}

fn steps(pool: &ReadPool, session: &str) -> SessionSteps {
    steps_with(pool, session, None)
}

#[test]
fn bytes_not_stored_or_not_parsed_are_named_with_the_lengths_compared() {
    let mut stored = WriterArchive::new();
    stored.write("a", prose("a", 1, 1, "first text"));
    stored.write("other", prose("other", 1, 1, "another session"));
    let pool = stored.reads().unwrap();
    let current = steps(&pool, "a");
    assert_eq!(current.behind, []);
    let length = current.files[0].stored;
    assert_eq!(current.files[0].seen_to, length);

    // The file has grown and nothing of it is stored yet.
    let grown = steps_with(&pool, "a", Some(length + 7));
    assert_eq!(grown.behind, [SessionStep::Stored]);
    assert_eq!(grown.files[0].on_disk, Some(length + 7));
    assert_eq!(steps_with(&pool, "a", Some(length)).behind, []);

    // Stored now, and not parsed.
    let appended = stored.store_step(SourceStep {
        input: "input-a",
        format: "claude-code",
        change: crate::Change::Appended { from: length },
        observation: Some(seen("m", "/p/a", 1)),
        bytes: b"r\n",
        length: length + 2,
    });
    let unparsed = steps(&pool, "a");
    assert_eq!(unparsed.behind, [SessionStep::Parsed]);
    assert_eq!(unparsed.files[0].state, FileState::NewLines);
    assert_eq!(
        (unparsed.files[0].stored, unparsed.files[0].seen_to),
        (length + 2, length)
    );
    assert_eq!(steps(&pool, "other").behind, []);

    let mut parse = step(
        "input-a",
        "claude-code",
        "/p/a",
        Default::default(),
        0,
        appended.length - 1,
    );
    parse.change = crate::Change::Reparse {
        chain: appended.chain,
    };
    parse.observation = None;
    stored.writer.send(parse).unwrap();
    assert!(stored.writer.flush().unwrap().errors.is_empty());
    let read = stored
        .reads()
        .unwrap()
        .reader()
        .unwrap()
        .session_steps(&contracts(), &sid("a"), |_, _| None)
        .unwrap();
    assert!(
        read.is_none_or(|read| !read.behind.contains(&SessionStep::Parsed)),
        "the parse has caught up"
    );
}

#[test]
fn a_held_summary_is_the_only_step_named_until_it_runs() {
    let mut stored = WriterArchive::new();
    stored.write("a", prose("a", 1, 1, "first text"));
    let pool = stored.reads().unwrap();
    let summary = stored.writer.sender().pause_summary_for_test();
    stored.write_underived("a", prose("a", 2, 2, "second text"));
    summary.wait().unwrap();
    stored.writer.finish_search().unwrap();
    let held = steps(&pool, "a");
    assert_eq!(held.behind, [SessionStep::Summary]);
    assert!(held.summary_waits);
    summary.release();
    stored.writer.summarize().unwrap();
    assert_eq!(steps(&pool, "a").behind, []);
}

#[test]
fn a_held_search_is_the_only_step_named_until_it_runs() {
    let mut stored = WriterArchive::new();
    stored.write("a", prose("a", 1, 1, "first text"));
    stored.writer.finish_search().unwrap();
    let pool = stored.reads().unwrap();
    fault::clear();
    fault::arm("search.before_apply", "", Action::Hold, 0, 1);
    std::thread::scope(|scope| {
        let _release = fault::ReleaseOnDrop;
        let writing = scope.spawn(|| stored.write("a", prose("a", 2, 2, "second text")));
        fault::wait_held();
        // The summary does not wait for the search thread.
        let held = loop {
            let steps = steps(&pool, "a");
            if !steps.summary_waits {
                break steps;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(held.behind, [SessionStep::SearchText]);
        assert!(held.texts_waiting > 0);
        fault::release();
        writing.join().unwrap();
    });
    fault::clear();
    stored.writer.finish_search().unwrap();
    assert_eq!(steps(&pool, "a").behind, []);
}

#[test]
fn a_listed_family_names_the_session_that_decides_its_place() {
    let mut stored = WriterArchive::new();
    stored.write("root", prose("root", 1, 1_000, "the main session"));
    stored.links = vec![link(
        polylogue_model::LinkKind::Spawn,
        "claude-code:root",
        "claude-code:child",
    )];
    stored.write("child", prose("child", 1, 9_000, "the later one"));
    let pool = stored.reads().unwrap();
    for session in ["root", "child"] {
        let steps = steps(&pool, session);
        assert_eq!(steps.behind, [], "{session}");
        let place = steps.place.unwrap();
        assert_eq!(place.root, "claude-code:root");
        assert_eq!(place.latest, "claude-code:child");
        assert_eq!(place.listed_at, place.latest_at);
    }
}

#[test]
fn a_session_the_index_does_not_hold_has_no_steps() {
    let stored = WriterArchive::new();
    let pool = stored.reads().unwrap();
    let none = pool
        .reader()
        .unwrap()
        .session_steps(&contracts(), &sid("missing"), |_, _| None)
        .unwrap();
    assert_eq!(none, None);
}
