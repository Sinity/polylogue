use super::long_answer::Services;
use crate::operation::{Context, Invocation};
use crate::{Error, ReadRequest};
use polylogue_model::{Code, LinkKind, MessageId, Session, SessionId, SessionKind, read::*};
use polylogue_store::fixture::writer::{WriterArchive, link, prose, sid};
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{ReadPool, Reader, StoreError, archive::open_write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

type Reply = Box<dyn FnOnce(polylogue_store::Result<bool>) + Send>;

fn summary_requests(reader: &Reader<'_>) -> mpsc::Receiver<(SessionId, Reply)> {
    let (send, recv) = mpsc::channel();
    reader
        .serve_summaries_for_test(move |session, reply| {
            let _ = send.send((session, reply));
        })
        .unwrap();
    recv
}

fn request_summary(requests: &mpsc::Receiver<(SessionId, Reply)>) -> (SessionId, Reply) {
    requests.recv_timeout(Duration::from_secs(5)).unwrap()
}

fn pending(path: &Path, from: Option<&SessionId>, to: Option<&SessionId>) {
    let db = open_write(path, 8).unwrap();
    let tx = db.unchecked_transaction().unwrap();
    if let Some(from) = from {
        tx.execute(
            "DELETE FROM summary_pending WHERE session_pk = (SELECT pk FROM session WHERE id = ?1)",
            [from.to_string()],
        )
        .unwrap();
    }
    if let Some(to) = to {
        assert_eq!(
            tx.execute(
                "INSERT INTO summary_pending(session_pk, from_order)
                 SELECT pk, X'' FROM session WHERE id = ?1",
                [to.to_string()],
            )
            .unwrap(),
            1
        );
    }
    tx.commit().unwrap();
}

fn read(pool: &ReadPool, target: &str, cursor: Option<String>) -> Result<ReadPage, Error> {
    let reader = pool.reader()?;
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
    crate::resolve_start(&reader, &operation, &mut request)?;
    let request = crate::with_alternates(&reader, &services, request)?;
    crate::page(&reader, &services, &request, &operation, None).map(|(page, _)| page)
}

#[test]
fn snapshot_read_bounds_repeatedly_invalidated_composition() {
    let mut archive = WriterArchive::new();
    let parent = sid("parent");
    let child = sid("child");
    archive.write("parent", prose("parent", 0, 1, "parent text"));
    let mut fork = link(LinkKind::Fork, &parent.to_string(), &child.to_string());
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    archive.links.push(fork);
    archive.write("child", prose("child", 0, 2, "child text"));
    archive.writer.stop();
    let path = archive.archive.index_db().canonicalize().unwrap();
    let pool = archive.reads().unwrap();
    let serving = pool.reader().unwrap();
    pending(&path, None, Some(&parent));
    let (asked, count) = (Arc::new(std::sync::atomic::AtomicUsize::new(0)), 20);
    let calls = Arc::clone(&asked);
    serving
        .serve_summaries_for_test(move |session, answer| {
            let call = calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let next = if session == parent { &child } else { &parent };
            pending(&path, Some(&session), (call + 1 < count).then_some(next));
            answer(Ok(true));
        })
        .unwrap();
    let result = read(&pool, "session:claude-code:child", None);
    assert_eq!(
        result.err().expect("churn ends the read").code(),
        Code::NotYetAvailable
    );
    assert!(asked.load(std::sync::atomic::Ordering::Relaxed) < count);
}

#[test]
fn snapshot_read_can_wait_for_more_than_eight_distinct_sessions() {
    let mut archive = WriterArchive::new();
    let names: Vec<_> = (0..12).map(|n| format!("part-{n}")).collect();
    archive.write_many_linked(
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let id = sid(name);
                let links = i.checked_sub(1).map(|parent| {
                    link(
                        LinkKind::Continuation,
                        &sid(&names[parent]).to_string(),
                        &id.to_string(),
                    )
                });
                (
                    Session::new(id, SessionKind::Main),
                    prose(name, 0, i as i64 + 1, name),
                    links.into_iter().collect(),
                )
            })
            .collect(),
    );
    archive.writer.stop();
    let path = archive.archive.index_db().canonicalize().unwrap();
    let pool = archive.reads().unwrap();
    let serving = pool.reader().unwrap();
    for name in &names {
        pending(&path, None, Some(&sid(name)));
    }
    serving
        .serve_summaries_for_test(move |session, answer| {
            pending(&path, Some(&session), None);
            answer(Ok(true));
        })
        .unwrap();
    let page = read(&pool, "root:claude-code:part-0", None).unwrap();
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
    assert_eq!(
        archive.rows("SELECT count(*) AS pending FROM summary_pending")[0]["pending"],
        0
    );
}

struct Swap {
    archive: WriterArchive,
    old: PathBuf,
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
        Self { archive, old, new }
    }

    fn publish(&self) {
        let selector = self.archive.archive.index_db();
        let staged = selector.with_file_name("test-selector");
        std::os::unix::fs::symlink(&self.new, &staged).unwrap();
        std::fs::rename(staged, selector).unwrap();
    }

    fn read_during_swap(
        &self,
        pool: &ReadPool,
        cursor: Option<String>,
        answer: polylogue_store::Result<bool>,
    ) -> Result<ReadPage, Error> {
        let serving = pool.reader().unwrap();
        let summaries = summary_requests(&serving);
        pending(&self.old, None, Some(&sid("page")));
        std::thread::scope(|scope| {
            let target = "session:claude-code:page";
            let page = scope.spawn(|| read(pool, target, cursor));
            let (session, reply) = request_summary(&summaries);
            assert_eq!(session, sid("page"));
            self.publish();
            reply(answer);
            page.join().unwrap()
        })
    }
}

#[test]
fn snapshot_read_seals_the_cursor_with_the_index_it_read() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let original = pool.reader().unwrap().read_position().unwrap();
    let page = swap.read_during_swap(&pool, None, Ok(true)).unwrap();
    assert_ne!(
        page.snapshot.read_position.index_instance,
        original.index_instance
    );
    let next = page.document.footer.next.unwrap().request.cursor;
    assert!(next.is_some());
    read(&pool, "session:claude-code:page", next).unwrap();
}

#[test]
fn snapshot_read_refuses_an_incoming_cursor_after_handoff() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let page = read(&pool, "session:claude-code:page", None).unwrap();
    let cursor = page.document.footer.next.unwrap().request.cursor;
    assert!(cursor.is_some());
    assert_eq!(
        swap.read_during_swap(&pool, cursor, Ok(true))
            .err()
            .expect("the cursor belongs to the retired index")
            .code(),
        Code::StaleCursor
    );
}

fn interrupted_summary(path: &Path) -> StoreError {
    let db = open_write(path, 8).unwrap();
    db.progress_handler(1, Some(|| true)).unwrap();
    let error = StoreError::from(
        db.query_row("SELECT sum(pk) FROM session", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap_err(),
    );
    StoreError::Failed(polylogue_model::Failure::new("summary", &error))
}

#[test]
fn snapshot_read_moves_past_the_retired_workers_interrupted_scan() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let error = interrupted_summary(&swap.old);
    swap.read_during_swap(&pool, None, Err(error)).unwrap();
}

#[test]
fn snapshot_read_preserves_a_real_summary_failure_across_handoff() {
    let swap = Swap::new();
    let pool = swap.archive.reads().unwrap();
    let error = StoreError::Failed(polylogue_model::Failure::new(
        "summary",
        &StoreError::internal("synthetic summary failure"),
    ));
    assert_eq!(
        swap.read_during_swap(&pool, None, Err(error))
            .unwrap_err()
            .code(),
        Code::Internal
    );
}

#[test]
fn snapshot_read_preserves_cancellation_and_deadline_during_handoff() {
    for cancel in [true, false] {
        let swap = Swap::new();
        let pool = swap.archive.reads().unwrap();
        let serving = pool.reader().unwrap();
        let summaries = summary_requests(&serving);
        pending(&swap.old, None, Some(&sid("page")));
        let cancellation = swap.archive.archive.stop().child();
        let limit = ReadLimit::without_deadline(cancellation.clone());
        std::thread::scope(|scope| {
            let page =
                scope.spawn(|| limit.scope(|| read(&pool, "session:claude-code:page", None)));
            let (_, reply) = request_summary(&summaries);
            swap.publish();
            let expected = if cancel {
                cancellation.cancel();
                Code::Cancelled
            } else {
                limit.stop_by(std::time::Instant::now());
                Code::DeadlineExceeded
            };
            reply(Err(interrupted_summary(&swap.old)));
            assert_eq!(page.join().unwrap().unwrap_err().code(), expected);
        });
    }
}
