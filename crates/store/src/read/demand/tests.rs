use super::*;
use crate::fixture::options::query_options;
use crate::fixture::writer::{SourceStep, WriterArchive, checkout, prompt_in, seen, sid};
use polylogue_model::SessionKind;

// 2026-01-01 at UTC midnight.
const YEAR: i64 = 1_767_225_600_000;
const DAY: i64 = 86_400_000;

fn contract(version: &str) -> [ParserContract; 1] {
    [ParserContract::Expected {
        origin: "claude-code".into(),
        version: version.into(),
    }]
}

fn pending(reader: &Reader<'_>, query: &str, version: &str) -> Vec<String> {
    let options = query_options("2026-01-20T12:00:00Z", "UTC", 0, &["claude-code"]);
    let plan = reader.prepare_query_plan(query, &options).unwrap();
    reader
        .pending_for_query(&contract(version), &plan.bound(&options).unwrap())
        .unwrap()
}

/// Codex's thread database names a session, its directory and nothing of
/// what was said. It is read first, being the newest file.
#[test]
fn a_session_a_catalog_names_still_brings_its_own_file_forward() {
    let mut archive = WriterArchive::new();
    archive.directories.push(checkout(
        "/tree/code",
        Some("https://github.com/acme/morrow.git"),
        &[],
    ));
    let mut session = Session::new(sid("old-thread"), SessionKind::Main);
    session.offer_cwd("/tree/code");
    archive.write_from("catalog", session, vec![]);
    archive.store_steps(vec![SourceStep {
        input: "codex:rollout:old-thread@host",
        format: "claude-code",
        change: crate::Change::First,
        observation: Some(seen("host", "/rollouts/old-thread.jsonl", YEAR)),
        bytes: b"{}\n",
        length: 3,
    }]);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let own = "codex:rollout:old-thread@host".to_owned();
    assert_eq!(
        reader
            .pending_for_sessions(&contract("synthetic=1"), [&sid("old-thread")])
            .unwrap(),
        BTreeMap::from([(own.clone(), true)])
    );
    assert_eq!(pending(&reader, "error repo:morrow", "synthetic=1"), [own]);
}

#[test]
fn the_checkout_identifies_an_opaque_input_only_while_it_needs_work() {
    let mut archive = WriterArchive::new();
    archive.directories.push(checkout(
        "/tree/code",
        Some("https://github.com/acme/morrow.git"),
        &[],
    ));
    let mut session = Session::new(sid("opaque"), SessionKind::Main);
    session.offer_cwd("/tree/code");
    archive.write_from(
        "opaque-source",
        session,
        vec![prompt_in("claude-code:opaque", "claude-code:prompt", YEAR)],
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in ["error repo:morrow", "sessions where project:/tree/code"] {
        assert_eq!(pending(&reader, query, "new-parser"), ["opaque-source"]);
        assert!(pending(&reader, query, "synthetic=1").is_empty());
    }
    // Its rows can be read, so a reader has nothing to wait for.
    assert_eq!(
        reader
            .pending_for_sessions(&contract("new-parser"), [&sid("opaque")])
            .unwrap(),
        BTreeMap::from([("opaque-source".to_owned(), false)])
    );
    for query in [
        "sessions where NOT repo:morrow",
        "sessions where repo:morrow OR repo:other",
        "sessions where repo:other",
    ] {
        assert!(pending(&reader, query, "new-parser").is_empty());
    }
}

#[test]
fn a_period_brings_forward_its_newest_unread_files_and_no_page_of_read_ones() {
    let archive = WriterArchive::new();
    let inputs: Vec<_> = (0..200).map(|day| format!("input-{day:03}")).collect();
    archive.store_steps(
        inputs
            .iter()
            .enumerate()
            .map(|(day, input)| SourceStep {
                input,
                format: "claude-code",
                change: crate::Change::First,
                observation: Some(seen(
                    "host",
                    &format!("/projects/{day}/chat.jsonl"),
                    YEAR + day as i64 * DAY / 100,
                )),
                bytes: b"{}\n",
                length: 3,
            })
            .collect(),
    );
    let first_day = "error since:2026-01-01 until:2026-01-02";
    let pool = archive.reads().unwrap();
    assert_eq!(
        pending(&pool.reader().unwrap(), first_day, "new-parser"),
        (0..8)
            .map(|n| format!("input-{:03}", 199 - n))
            .collect::<Vec<_>>()
    );
    // Read all but the oldest of the period.
    crate::archive::open_write(&archive.archive.index_db(), 1)
        .unwrap()
        .execute(
            "UPDATE stored_chain SET parsed = 1, parser_version = 'new-parser', parsed_to = 3,
             seen_to = 3 WHERE input > 'input-000'",
            [],
        )
        .unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(pending(&reader, first_day, "new-parser"), ["input-000"]);
    // Catch-up's own order serves these.
    for query in ["sessions", "error since:2026-01-01", "sessions | count"] {
        assert!(pending(&reader, query, "new-parser").is_empty());
    }
}

/// Reading just a fork need not wait for later lines of its parent.
/// Reading both, or unread lines of the fork in the same file, does.
#[test]
fn an_inherited_prefix_never_downgrades_unread_lines_in_a_named_session() {
    use crate::fixture::writer::link;
    use polylogue_model::LinkKind;

    for shared in [false, true] {
        let mut archive = WriterArchive::new();
        let parent = sid("a-parent");
        let child = sid("b-child");
        archive.write_from(
            "source",
            Session::new(parent.clone(), SessionKind::Main),
            vec![prompt_in("claude-code:a-parent", "claude-code:start", YEAR)],
        );
        let mut fork = link(LinkKind::Fork, &parent.to_string(), &child.to_string());
        fork.branch_point = Some(MessageId::parse("claude-code:start").unwrap());
        archive.links.push(fork);
        archive.write_from(
            if shared { "source" } else { "other" },
            Session::new(child.clone(), SessionKind::Main),
            vec![prompt_in(
                "claude-code:b-child",
                "claude-code:answer",
                YEAR + DAY,
            )],
        );
        let from = archive.next_byte("source");
        archive.store_step(SourceStep {
            input: "source",
            format: "claude-code",
            change: crate::Change::Appended { from },
            observation: Some(seen("m", "/p/a-parent", YEAR + 2 * DAY)),
            bytes: b"x",
            length: from + 1,
        });
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        let pending = |sessions: &[&SessionId]| {
            reader
                .pending_for_sessions(&contract("synthetic=1"), sessions.iter().copied())
                .unwrap()
        };
        let unread = BTreeMap::from([("source".to_owned(), true)]);
        assert_eq!(
            pending(&[&child]),
            BTreeMap::from([("source".to_owned(), shared)])
        );
        assert_eq!(pending(&[&parent]), unread);
        assert_eq!(pending(&[&parent, &child]), unread);
        assert_eq!(pending(&[&child, &parent]), unread);
    }
}

#[test]
fn a_frontier_of_sessions_finds_the_same_inputs_as_individual_requests() {
    use crate::read::limit::ReadLimit;
    let mut archive = WriterArchive::new();
    let mut ids = Vec::new();
    for n in 0..16 {
        let session = sid(&format!("known-{n:02}"));
        archive.write_from(
            &format!("source-{n}"),
            Session::new(session.clone(), SessionKind::Main),
            vec![prompt_in(
                &session.to_string(),
                &format!("claude-code:m-{n}"),
                YEAR,
            )],
        );
        ids.push(session);
    }
    for (input, path) in [
        ("alpha", "/a/one.jsonl"),
        ("beta", "/a/one/child.jsonl"),
        ("gamma", "/a/two/child.jsonl"),
        ("delta", "/a/else.jsonl"),
    ] {
        archive.store_step(SourceStep {
            input,
            format: "claude-code",
            change: crate::Change::First,
            observation: Some(seen("host", path, YEAR)),
            bytes: b"{}\n",
            length: 3,
        });
    }
    ids.extend([sid("one"), sid("two"), sid("absent")]);
    let pool = archive.reads().unwrap();
    let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
    limit.scope(|| {
        let reader = pool.reader().unwrap();
        reader.conn().unwrap();
        let runs = || limit.statement_costs().iter().map(|s| s.runs).sum::<u64>();
        let pending = |sessions: &[SessionId]| {
            reader
                .pending_for_sessions(&contract("new-parser"), sessions)
                .unwrap()
        };
        let before = limit.statement_steps();
        let expected: BTreeMap<_, _> = ids
            .iter()
            .flat_map(|id| pending(std::slice::from_ref(id)))
            .collect();
        let separate = limit.statement_steps() - before;
        assert_eq!(expected.len(), 18);
        assert_eq!(expected.get("alpha"), Some(&true));
        assert_eq!(expected.get("gamma"), Some(&true));
        let before = limit.statement_steps();
        let prior = runs();
        assert_eq!(pending(&ids), expected);
        let batch = limit.statement_steps() - before;
        let statements = runs() - prior;
        assert!(
            (1..=6).contains(&statements),
            "{statements} statements for one frontier"
        );
        assert!(
            batch < separate,
            "{batch} VM steps batched vs {separate} separately"
        );
    });
}
