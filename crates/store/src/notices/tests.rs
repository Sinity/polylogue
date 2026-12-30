use super::*;
use crate::authored_records::restore;
use polylogue_model::{Author, Timestamp, notice::Event, user::UserWrite};
use shared_signals::{AttemptResult, Calendar, DeliveryReceipt, Evaluator};

struct CalendarFixture;
impl Calendar for CalendarFixture {
    fn logical_day(&self, at: i64) -> String {
        (at / 86_400_000).to_string()
    }
    fn minute(&self, at: i64) -> u16 {
        ((at / 60_000) % 1440) as u16
    }
    fn next_at(&self, after: i64, minute: u16) -> i64 {
        after
            + (i64::from(minute) + 1440 - i64::from(self.minute(after))) % 1440 * 60_000
            + 86_400_000
    }
}
fn checkpoint_value() -> Checkpoint {
    Checkpoint {
        owner: "host".into(),
        evaluator: Evaluator::new(0, vec![], &CalendarFixture).unwrap(),
        rules: vec![],
        host: None,
        notifications: None,
    }
}
fn cache() -> Connection {
    crate::authored_records::test_db::archive()
}
fn apply(
    tx: &rusqlite::Transaction<'_>,
    p: &polylogue_model::authored::PreparedRequest,
    seq: i64,
) -> Result<()> {
    crate::user_writes::tests::apply(tx, &p.request, seq).map(drop)
}
fn request(id: &str, commit: Commit) -> UserRequest {
    UserRequest {
        id: id.into(),
        machine: "host".into(),
        authorship: polylogue_model::authorship::Authorship {
            author: Author::Script("signal-fixture".into()),
            via: polylogue_model::authorship::Channel::Daemon,
        },
        at: Timestamp::from_unix_ms(100).unwrap(),
        write: UserWrite::NoticeCommit(Box::new(commit)),
    }
}
fn prepare_pending(
    conn: &Connection,
    r: &UserRequest,
    pending: &[polylogue_model::authored::PreparedRequest],
) -> Result<polylogue_model::authored::PreparedRequest> {
    let tx = conn.unchecked_transaction()?;
    for p in pending {
        apply(&tx, p, 0)?;
    }
    if let Some(known) = crate::authored_records::known_request(&tx, r)? {
        return Ok(known);
    }
    crate::user_writes::apply_resolving(
        &tx,
        conn,
        r,
        1,
        crate::user_writes::Preparation::plain(None),
    )?;
    let prepared = crate::authored_records::known_request(&tx, r)?
        .ok_or_else(|| crate::StoreError::internal("the request was not recorded"))?;
    tx.rollback()?;
    Ok(prepared)
}
fn initial() -> Commit {
    Commit {
        prior: None,
        checkpoint: checkpoint_value(),
        pending_delivery: vec![crate::fixture::notices::pending_delivery(
            "rule", "session", 100, false,
        )],
        events: vec![],
    }
}
fn commit_request(conn: &mut Connection, p: &polylogue_model::authored::PreparedRequest, seq: i64) {
    let tx = conn.transaction().unwrap();
    apply(&tx, p, seq).unwrap();
    tx.commit().unwrap();
}

#[test]
fn checkpoint_and_receipts_are_stored_once_across_restart() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source.db");
    let mut conn = crate::authored_records::test_db::archive_at(&path);
    let first = initial();
    let id = first.pending_delivery[0].metadata.delivery.id().to_owned();
    let p = prepare_pending(&conn, &request("first", first.clone()), &[]).unwrap();
    assert!(checkpoint(&conn, "host").unwrap().is_none());
    let mut next = first.clone();
    next.prior = Some(first.checkpoint.identity().unwrap());
    next.pending_delivery.clear();
    next.events = vec![Event::Outlet {
        receipt: DeliveryReceipt {
            delivery_id: id.clone(),
            at: 101,
            outlet: "value".into(),
            outcome: AttemptResult::Unknown,
        },
    }];
    let q = prepare_pending(
        &conn,
        &request("next", next.clone()),
        std::slice::from_ref(&p),
    )
    .unwrap();
    assert_eq!(q.effect.notice_events.len(), 1);
    assert!(
        prepare_pending(
            &conn,
            &request("stale", first.clone()),
            std::slice::from_ref(&p)
        )
        .is_err()
    );
    commit_request(&mut conn, &p, 1);
    commit_request(&mut conn, &q, 2);
    drop(conn);
    let conn = crate::authored_records::test_db::archive_at(&path);
    assert_eq!(
        checkpoint(&conn, "host")
            .unwrap()
            .unwrap()
            .identity()
            .unwrap(),
        next.checkpoint.identity().unwrap()
    );
    let reopened = prepare_pending(&conn, &request("next", next.clone()), &[]).unwrap();
    assert_eq!(reopened, q);
    let mut conflict = next;
    conflict.events.clear();
    assert!(prepare_pending(&conn, &request("next", conflict), &[]).is_err());
    let events = events(&conn, &id).unwrap();
    assert_eq!(
        (events[0].request.as_str(), events[0].request_position),
        ("next", 0)
    );
    assert_eq!(
        events[0].event,
        Event::Outlet {
            receipt: DeliveryReceipt {
                delivery_id: id.clone(),
                at: 101,
                outlet: "value".into(),
                outcome: AttemptResult::Unknown,
            },
        }
    );
}

#[test]
fn historical_snapshots_keep_receipts_but_run_no_effects() {
    let mut origin = cache();
    let first = initial();
    let id = first.pending_delivery[0].metadata.delivery.id().to_owned();
    let p = prepare_pending(&origin, &request("first", first.clone()), &[]).unwrap();
    commit_request(&mut origin, &p, 1);
    let mut next = first.clone();
    next.prior = Some(first.checkpoint.identity().unwrap());
    next.pending_delivery.clear();
    next.events = vec![Event::Outlet {
        receipt: DeliveryReceipt {
            delivery_id: id.clone(),
            at: 101,
            outlet: "value".into(),
            outcome: AttemptResult::Unknown,
        },
    }];
    let q = prepare_pending(&origin, &request("next", next), &[]).unwrap();
    let mut target = cache();
    for (seq, prepared) in [(1, &q), (2, &p), (3, &q)] {
        let tx = target.transaction().unwrap();
        restore(&tx, prepared, seq).unwrap();
        tx.commit().unwrap();
    }
    assert!(checkpoint(&target, "host").unwrap().is_none());
    assert_eq!(
        metadata(&target, &id).unwrap().unwrap().execution,
        RunsHere::Historical
    );
    assert_eq!(
        events(&target, &id).unwrap(),
        vec![EventRecord {
            request: "next".into(),
            request_position: 0,
            at: Timestamp::from_unix_ms(100).unwrap(),
            event: Event::Outlet {
                receipt: DeliveryReceipt {
                    delivery_id: id.clone(),
                    at: 101,
                    outlet: "value".into(),
                    outcome: AttemptResult::Unknown,
                },
            },
        }]
    );
    let tx = target.transaction().unwrap();
    apply(&tx, &p, 4).unwrap();
    tx.commit().unwrap();
    assert_eq!(
        metadata(&target, &id).unwrap().unwrap().execution,
        RunsHere::Historical
    );
    let mut corrupt = q.clone();
    let duplicate = corrupt.effect.notice_events[0].clone();
    corrupt.effect.notice_events.push(duplicate);
    assert!(super::validate(&corrupt).is_err());
}

#[test]
fn imported_effect_with_receipts_beyond_the_request_is_refused() {
    let mut origin = cache();
    let first = initial();
    let id = first.pending_delivery[0].metadata.delivery.id().to_owned();
    let p = prepare_pending(&origin, &request("first", first.clone()), &[]).unwrap();
    commit_request(&mut origin, &p, 1);
    let mut next = first;
    next.prior = Some(next.checkpoint.identity().unwrap());
    next.pending_delivery.clear();
    next.events = vec![Event::Outlet {
        receipt: DeliveryReceipt {
            delivery_id: id,
            at: 101,
            outlet: "value".into(),
            outcome: AttemptResult::Unknown,
        },
    }];
    let q = prepare_pending(&origin, &request("next", next), &[]).unwrap();
    assert!(super::validate(&q).is_ok());
    let mut extra = q.clone();
    let mut second = extra.effect.notice_events[0].clone();
    second.request_position += 1;
    extra.effect.notice_events.push(second);
    assert!(super::validate(&extra).is_err());
}

#[test]
fn signal_source_schema_is_shared_by_archive_and_cache() {
    let mut conn = crate::authored_records::test_db::archive();
    let r = request("rolled-back", initial());
    {
        let tx = conn.transaction().unwrap();
        crate::user_writes::tests::apply(&tx, &r, 1).unwrap();
    }
    assert!(checkpoint(&conn, "host").unwrap().is_none());
    assert_eq!(
        conn.query_row("SELECT count(*) FROM authored.delivery", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    let mut committed = initial();
    committed.pending_delivery[0].metadata.notice.delivery_id = "forged".into();
    let tx = conn.transaction().unwrap();
    assert!(crate::user_writes::tests::apply(&tx, &request("invalid", committed), 2).is_err());
}

#[test]
fn signal_numeric_host_decision_survives_tagged_request_round_trip() {
    let mut commit = initial();
    let delivery = commit.pending_delivery[0].metadata.delivery.clone();
    commit.events.push(Event::HostDecision {
        delivery: Box::new(delivery),
    });
    let request = request("host-decision", commit);
    let encoded = serde_json::to_vec(&request).unwrap();
    let decoded: UserRequest = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, request);
    let conn = cache();
    let prepared = prepare_pending(&conn, &request, &[]).unwrap();
    super::validate(&prepared).unwrap();
}

#[test]
fn pending_signal_notice_must_follow_its_route() {
    let mut conn = crate::authored_records::test_db::archive();
    let mut shown_on_desktop = initial();
    shown_on_desktop.pending_delivery[0]
        .metadata
        .notice
        .outlets
        .desktop = true;
    let mut current = initial();
    current.pending_delivery[0].metadata.notice.current = true;
    for (id, commit) in [("outlets", shown_on_desktop), ("current", current)] {
        let tx = conn.transaction().unwrap();
        assert!(crate::user_writes::tests::apply(&tx, &request(id, commit), 1).is_err());
    }
    let tx = conn.transaction().unwrap();
    crate::user_writes::tests::apply(&tx, &request("agreeing", initial()), 1).unwrap();
}

#[test]
fn portable_recovery_keeps_notice_receipts_and_pending_jobs_inert() {
    use crate::fixture::writer::WriterArchive;
    use crate::pack::Selection;
    use crate::vectors::{Filled, Vectors};
    use polylogue_model::user::NewImportJob;

    let source = WriterArchive::new();
    let mut commit = initial();
    let delivery_id = commit.pending_delivery[0].metadata.delivery.id().to_owned();
    let checkpoint = commit.checkpoint.clone();
    source
        .writer
        .archive()
        .user(request("first", commit.clone()))
        .unwrap();
    let base = source.archive.paths().home().join("base.pack");
    source
        .archive
        .export_pack(&base, &Selection::default(), "test", 1, &|| Ok(()))
        .unwrap();

    commit.prior = Some(checkpoint.identity().unwrap());
    commit.pending_delivery.clear();
    commit.events.push(Event::Outlet {
        receipt: DeliveryReceipt {
            delivery_id,
            at: 101,
            outlet: "value".into(),
            outcome: AttemptResult::Unknown,
        },
    });
    source
        .writer
        .archive()
        .user(request("next", commit))
        .unwrap();
    source
        .user(UserWrite::ImportJobStart(NewImportJob {
            id: "waiting".into(),
            provider: "chatgpt".into(),
            since: None,
        }))
        .unwrap();
    source.keep_result("018f0000-0000-7000-8000-000000000001", "sessions",
        r#"{"unit":"sessions","columns":[{"name":"id","kind":"text"}],"rows":[{"id":"test:work"}]}"#);
    Vectors::writer(&source.archive, 256)
        .unwrap()
        .record_filled(&Filled {
            index_instance: "old-index".into(),
            space: "model".into(),
            text: 17,
        })
        .unwrap();
    let delta = source.archive.paths().home().join("later.pack");
    source
        .archive
        .export_pack(
            &delta,
            &Selection {
                since: vec![base.clone()],
                ..Selection::default()
            },
            "test",
            2,
            &|| Ok(()),
        )
        .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("restored");
    let restored = WriterArchive::at(&root);
    let load = |path: &std::path::Path| {
        restored
            .archive
            .import_pack(restored.writer.archive(), path, &|| Ok(()))
    };
    assert!(load(&delta).is_err());
    load(&base).unwrap();
    load(&delta).unwrap();
    load(&delta).unwrap();
    {
        let reads = restored.reads().unwrap();
        let reader = reads.reader().unwrap();
        assert!(reader.notice_checkpoint("host").unwrap().is_none());
        let mut checkpoints = Vec::new();
        reader
            .visit_authored(&mut |prepared| {
                checkpoints.extend(prepared.effect.notice_checkpoints.clone());
                Ok(())
            })
            .unwrap();
        assert_eq!(checkpoints, [checkpoint.clone(), checkpoint]);
        let mut notices = Vec::new();
        reader
            .visit_notices(|delivery| {
                notices.push(delivery);
                Ok(())
            })
            .unwrap();
        assert_eq!(notices.len(), 1);
        assert_eq!(notices[0].events.len(), 1);
        assert_eq!(
            notices[0].pending_delivery.metadata.execution,
            RunsHere::Historical
        );
        let job = reader.import_job("waiting").unwrap().unwrap();
        assert_eq!(job.execution, RunsHere::Historical);
        assert_eq!(job.events.len(), 1);
        assert!(
            Vectors::writer(&restored.archive, 256)
                .unwrap()
                .filled()
                .unwrap()
                .is_none()
        );
    }
    let path = restored.archive.paths().authored_db();
    drop(restored);
    let verify = || crate::verify::restored(&root, None).unwrap();
    let whole = verify();
    assert!(whole.problems.is_empty(), "{:?}", whole.problems);
    crate::archive::open_write(&path, 1)
        .unwrap()
        .execute_batch(
            "DELETE FROM notice_event;
         DELETE FROM import_job_event;
         UPDATE saved_result_row SET values_json='{}';",
        )
        .unwrap();
    let damaged = verify();
    assert!(!damaged.recovery.unwrap().complete);
    for effect in ["notice receipt", "import event", "saved result"] {
        assert!(
            damaged
                .problems
                .iter()
                .any(|problem| problem.detail.contains(effect)),
            "{:?}",
            damaged.problems
        );
    }
}
