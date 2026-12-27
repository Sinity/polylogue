use super::long_answer::Services;
use crate::operation::{Context, Invocation};
use crate::{Error, ReadRequest};
use polylogue_model::missing::{Missing, MissingKind};
use polylogue_model::{Code, LinkKind, MessageId, Session, SessionKind, read::*};
use polylogue_store::fixture::writer::{WriterArchive, link, prose, sid};
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Reader, archive::open_write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

fn read(reader: &Reader<'_>, target: &str, cursor: Option<String>) -> Result<ReadPage, Error> {
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new(
            "test-machine".into(),
            polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        ),
    };
    let invocation = Invocation::capture(&services.requests, &Context::worker_authorship("test"));
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(4, 0, 0, 0),
    )
    .unwrap();
    let operation = Arc::new(Context::standalone(invocation, day));
    let mut request = ReadRequest::new(
        target,
        ReadOptions {
            show: vec!["inherited".into()],
            ..ReadOptions::default()
        },
    );
    request.cursor = cursor;
    crate::resolve_start(reader, &operation, &mut request)?;
    let request = crate::with_alternates(reader, &services, request)?;
    crate::page(reader, &services, &request, &operation, None).map(|(page, _)| page)
}

#[test]
fn snapshot_read_keeps_an_inherited_cursor_across_appends_but_rejects_a_parent_rewrite() {
    let mut archive = WriterArchive::new();
    let background = archive.writer.sender().pause_summary_for_test();
    archive.write_underived("parent", prose("parent", 0, 1, "parent text"));
    background.wait().unwrap();
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    archive.links.push(fork);
    archive.write_underived(
        "child",
        (0..55)
            .flat_map(|n| prose("child", n, i64::from(n) + 2, "child text"))
            .collect(),
    );

    let pool = archive.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_secs(5), archive.archive.stop().child());
    limit.scope(|| {
        let target = "session:claude-code:child";
        let pinned = pool.reader().unwrap();
        let before = pinned.read_position().unwrap();
        let page = read(&pinned, target, None).unwrap();
        assert_eq!(page.snapshot.read_position, before);
        let cursor = page.document.footer.next.unwrap().request.cursor.unwrap();
        for n in 55..57 {
            archive.write_underived("child", prose("child", n, i64::from(n) + 2, "later"));
            let fresh = pool.reader().unwrap();
            let position = fresh.read_position().unwrap();
            assert!(position.index > before.index);
            let continued = read(&fresh, target, Some(cursor.clone())).unwrap();
            assert_eq!(continued.snapshot.read_position, position);
        }

        // The cursor now points inside the child, but also binds its inherited prefix.
        archive.reparse_session_underived(
            "input-parent",
            Session::new(sid("parent"), SessionKind::Main),
            prose("parent", 0, 1, "revised parent text"),
        );
        let fresh = pool.reader().unwrap();
        assert_eq!(
            read(&fresh, target, Some(cursor.clone()))
                .unwrap_err()
                .code(),
            Code::StaleCursor
        );
        let parent = read(&fresh, "session:claude-code:parent", None).unwrap();
        assert!(parent.document.items.iter().any(
            |item| matches!(&item.kind, ItemKind::Text { text } if text == "revised parent text")
        ));
        let continued = read(&pinned, target, Some(cursor)).unwrap();
        assert_eq!(continued.snapshot.read_position, before);
        assert_eq!(pinned.read_position().unwrap(), before);
    });
    background.release();
}

#[test]
fn snapshot_read_composes_a_whole_continuation_chain_with_summaries_held() {
    let mut archive = WriterArchive::new();
    let background = archive.writer.sender().pause_summary_for_test();
    let names: Vec<_> = (0..12).map(|n| format!("part-{n}")).collect();
    for (i, name) in names.iter().enumerate() {
        if let Some(parent) = i.checked_sub(1) {
            archive.links.push(link(
                LinkKind::Continuation,
                &sid(&names[parent]).to_string(),
                &sid(name).to_string(),
            ));
        }
        archive.write_underived(name, prose(name, 0, i as i64 + 1, name));
        if i == 0 {
            background.wait().unwrap();
        }
    }
    archive.end_summary_quiet_intervals();

    let pool = archive.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_secs(5), archive.archive.stop().child());
    let page = limit.scope(|| {
        let reader = pool.reader().unwrap();
        let before = reader.read_position().unwrap();
        let page = read(&reader, "root:claude-code:part-0", None).unwrap();
        assert_eq!(page.snapshot.read_position, before);
        assert_eq!(reader.read_position().unwrap(), before);
        page
    });
    let messages: Vec<_> = page
        .document
        .items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .map(|item| item.source.reference.clone())
        .collect();
    assert_eq!(
        messages,
        names
            .iter()
            .map(|name| polylogue_model::message_reference(&format!("claude-code:{name}-p0")))
            .collect::<Vec<_>>()
    );
    assert!(page.snapshot.missing.contains(&Missing::counted(
        MissingKind::SessionDetails,
        names.len() as u64,
        false
    )));
    background.release();
}

struct Swap {
    archive: WriterArchive,
    new: PathBuf,
}

impl Swap {
    fn new() -> Self {
        let mut archive = WriterArchive::new();
        archive.write(
            "page",
            (0..55)
                .flat_map(|n| prose("page", n, i64::from(n) + 1, "synthetic message"))
                .collect(),
        );
        archive.writer.stop();
        let old = archive.archive.index_db().canonicalize().unwrap();
        let new = old.with_file_name("replacement.db");
        let db = open_write(&old, 8).unwrap();
        db.execute("VACUUM INTO ?1", [new.to_str().unwrap()])
            .unwrap();
        let content = old.with_file_name("index.db-content");
        if content.exists() {
            std::fs::copy(content, new.with_file_name("replacement.db-content")).unwrap();
        }
        let db = open_write(&new, 8).unwrap();
        db.execute(
            "UPDATE meta SET value = ?1 WHERE key = 'index_instance'",
            [uuid::Uuid::now_v7().to_string()],
        )
        .unwrap();
        Self { archive, new }
    }

    fn publish(&self) {
        let selector = self.archive.archive.index_db();
        let staged = selector.with_file_name("test-selector");
        std::os::unix::fs::symlink(&self.new, &staged).unwrap();
        std::fs::rename(staged, selector).unwrap();
    }
}

const PAGE: &str = "session:claude-code:page";

#[test]
fn snapshot_read_seals_the_cursor_with_the_index_it_read() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let original = pinned.read_position().unwrap();
    // A checked out reader has no snapshot until its first statement.
    let unopened = pool.reader().unwrap();
    swap.publish();
    let page = read(&pinned, PAGE, None).unwrap();
    assert_eq!(page.snapshot.read_position, original);
    let cursor = page.document.footer.next.unwrap().request.cursor.unwrap();
    let next = read(&pinned, PAGE, Some(cursor.clone())).unwrap();
    assert_eq!(next.snapshot.read_position, original);
    assert_eq!(
        read(&unopened, PAGE, Some(cursor)).unwrap_err().code(),
        Code::StaleCursor
    );
    let replacement = read(&unopened, PAGE, None).unwrap();
    assert_ne!(
        replacement.snapshot.read_position.index_instance,
        original.index_instance
    );
    let next = replacement
        .document
        .footer
        .next
        .unwrap()
        .request
        .cursor
        .unwrap();
    let current = read(&pool.reader().unwrap(), PAGE, Some(next)).unwrap();
    assert_eq!(
        current.snapshot.read_position,
        replacement.snapshot.read_position
    );
}

#[test]
fn snapshot_read_refuses_an_incoming_cursor_after_handoff() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let page = read(&reader, PAGE, None).unwrap();
    let cursor = page.document.footer.next.unwrap().request.cursor.unwrap();
    swap.publish();
    reader.restart().unwrap();
    assert_eq!(
        read(&reader, PAGE, Some(cursor)).unwrap_err().code(),
        Code::StaleCursor
    );
}

#[test]
fn snapshot_read_preserves_cancellation_and_deadline_during_handoff() {
    for cancel in [true, false] {
        let swap = Swap::new();
        let pool = swap.archive.reads().unwrap();
        let cancellation = swap.archive.archive.stop().child();
        let limit = ReadLimit::without_deadline(cancellation.clone());
        limit.scope(|| {
            let reader = pool.reader().unwrap();
            let page = read(&reader, PAGE, None).unwrap();
            let cursor = page.document.footer.next.unwrap().request.cursor.unwrap();
            swap.publish();
            let expected = if cancel {
                cancellation.cancel();
                Code::Cancelled
            } else {
                limit.stop_by(std::time::Instant::now());
                Code::DeadlineExceeded
            };
            assert_eq!(
                read(&reader, PAGE, Some(cursor)).unwrap_err().code(),
                expected
            );
        });
    }
}

#[test]
fn one_message_among_many_unrelated_spawns() {
    use polylogue_store::fixture::writer::bash;
    let mut archive = WriterArchive::new();
    for (id, n) in [("few", 2), ("many", 500)] {
        for i in 0..n {
            let mut child = link(
                LinkKind::Spawn,
                &sid(id).to_string(),
                &sid(&format!("{id}-child-{i}")).to_string(),
            );
            child.call_id = Some("t1".into());
            archive.links.push(child);
        }
        let mut messages = prose(id, 0, 1, "single prompt");
        messages.extend(bash(id, 1, 2, "true", true, "done"));
        archive.write(id, messages);
    }
    let pool = archive.reads().unwrap();
    let work =
        |id: &str, expected: usize| {
            let reader = pool.reader().unwrap();
            let all = reader.reading_links(&sid(id), 0..100, true).unwrap();
            assert_eq!(all.len(), expected);
            assert!(all.iter().all(|link| link.position.is_some()));
            drop(reader);
            let limit = ReadLimit::new(Duration::from_secs(5), archive.archive.stop().child())
                .with_statement_costs();
            limit.scope(|| {
                let reader = pool.reader().unwrap();
                let page = read(&reader, &format!("message:claude-code:{id}-p0"), None).unwrap();
                assert!(
                    page.document
                        .header
                        .figures
                        .iter()
                        .any(|f| f.name == "subagent_cost" && f.is_deferred())
                );
                assert!(page.document.items.iter().any(
                    |item| matches!(&item.kind,ItemKind::Text{text} if text=="single prompt")
                ));
                assert!(
                    !page
                        .document
                        .items
                        .iter()
                        .any(|item| matches!(item.kind, ItemKind::LinkIssue { .. }))
                );
            });
            limit.statement_steps()
        };
    let few = work("few", 2);
    let many = work("many", 500);
    println!("single message with two or 500 other children: {few} or {many} steps");
    assert!(
        few > 0 && many <= few + 100,
        "one message with 2 or 500 child links took {few} or {many} SQLite steps"
    );
}
