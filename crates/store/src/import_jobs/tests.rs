use super::*;
use crate::{Archive, ReadPool, Writer};
use polylogue_model::user::IMPORT_JOB_CLAIM_MS;
use polylogue_model::user::UserWrite;

fn setup() -> (
    tempfile::TempDir,
    Archive,
    crate::ArchiveLock,
    Writer,
    ReadPool,
) {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let reads = ReadPool::open(&archive).unwrap();
    (dir, archive, lock, writer, reads)
}

fn write(writer: &Writer, write: UserWrite) -> Result<polylogue_model::user::UserOutcome> {
    writer
        .archive()
        .user(crate::fixture::authored::operator_request(
            crate::user_writes::new_request_id(),
            write,
        ))
}

fn start(writer: &Writer, id: &str, provider: &str) -> polylogue_model::user::UserOutcome {
    write(
        writer,
        UserWrite::ImportJobStart(NewImportJob {
            id: id.into(),
            provider: provider.into(),
            since: None,
        }),
    )
    .unwrap()
}

fn generation(reads: &ReadPool, job: &str) -> String {
    reads
        .reader()
        .unwrap()
        .import_job(job)
        .unwrap()
        .unwrap()
        .events
        .into_iter()
        .rev()
        .find(|e| e.kind == "claimed")
        .unwrap()
        .request
}

fn report(generation: &str, kind: &str, captured: u64) -> ImportJobReport {
    ImportJobReport {
        kind: kind.into(),
        generation: generation.into(),
        scope: Some("workspace-a".into()),
        historical_position: None,
        counts: ImportJobCounts {
            listed: captured + 1,
            captured,
            unchanged: 1,
            failed: 0,
        },
        detail: None,
    }
}

#[test]
fn one_job_runs_per_provider_and_a_restarted_instance_continues_where_it_reported() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    assert_eq!(start(&writer, "j1", "chatgpt").id, "j1");
    let again = start(&writer, "j9", "chatgpt");
    assert_eq!((again.id.as_str(), again.repeat), ("j1", true));
    start(&writer, "j2", "claude-ai");

    let claimed = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext-1".into(),
            deferred: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(claimed.id, "j1");
    let first = generation(&reads, "j1");
    write(
        &writer,
        UserWrite::ImportJobReport {
            job: "j1".into(),
            by: "ext-1".into(),
            report: report(&first, "verified", 3),
        },
    )
    .unwrap();
    // Another instance cannot report on a job it does not hold.
    assert!(matches!(
        write(
            &writer,
            UserWrite::ImportJobReport {
                job: "j1".into(),
                by: "ext-2".into(),
                report: report(&first, "progress", 9),
            }
        ),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    // The instance that holds a job gets the same job back after a restart.
    let reclaimed = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext-1".into(),
            deferred: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(reclaimed.id, "j1");
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.progress().captured, 3);
    let next = generation(&reads, "j1");
    assert_ne!(next, first);
    let claim = reads.reader().unwrap().import_claim("j1", &next).unwrap();
    assert_eq!(
        claim.binding,
        ImportBinding::Provider {
            scope: "workspace-a".into()
        }
    );
    let send = |report| {
        write(
            &writer,
            UserWrite::ImportJobReport {
                job: "j1".into(),
                by: "ext-1".into(),
                report,
            },
        )
    };
    assert!(matches!(
        send(report(&first, "finished", 7)),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    assert!(matches!(
        send(report(&next, "finished", 7)),
        Err(StoreError::ImportJob("scope_changed"))
    ));
    for scope in [None, Some("workspace-b".into())] {
        let mut changed = report(&next, "verified", 0);
        changed.scope = scope;
        assert!(matches!(
            send(changed),
            Err(StoreError::ImportJob("scope_changed"))
        ));
    }
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .current_import_job("j1")
            .unwrap()
            .unwrap()
            .progress()
            .captured,
        3
    );
    send(report(&next, "verified", 0)).unwrap();
    assert_eq!(
        job.status(job.events.last().unwrap().at).0,
        ImportJobStatus::Running
    );

    // A second instance takes the other provider's job.
    let other = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext-2".into(),
            deferred: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(other.id, "j2");
    assert!(matches!(
        write(&writer, UserWrite::ImportJobClaim { by: "ext-3".into() , deferred: Vec::new()}),
        Err(StoreError::NotFound(message)) if message == "a waiting import job"
    ));

    let mut changed = report(&next, "finished", 7);
    changed.scope = Some("workspace-b".into());
    assert!(matches!(
        send(changed),
        Err(StoreError::ImportJob("scope_changed"))
    ));
    send(report(&next, "finished", 7)).unwrap();
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.status(i64::MAX).0, ImportJobStatus::Finished);
    // A finished job lets the provider start a new one.
    assert_eq!(start(&writer, "j3", "chatgpt").id, "j3");
}

#[test]
fn an_expired_claim_lets_the_job_wait_and_the_operator_can_cancel_it() {
    let job = ImportJob {
        id: "j".into(),
        provider: "grok".into(),
        since: None,
        created_at: 0,
        execution: polylogue_model::authored::RunsHere::Live,
        events: vec![
            ImportJobEvent {
                request: "event-request".into(),
                at: 0,
                kind: "started".into(),
                by: None,
                position: None,
                counts: ImportJobCounts::default(),
                detail: None,
            },
            ImportJobEvent {
                request: "event-request".into(),
                at: 10,
                kind: "claimed".into(),
                by: Some("ext".into()),
                position: None,
                counts: ImportJobCounts::default(),
                detail: None,
            },
        ],
    };
    assert_eq!(
        job.status(10 + IMPORT_JOB_CLAIM_MS),
        (ImportJobStatus::Running, Some("ext"))
    );
    assert_eq!(
        job.status(11 + IMPORT_JOB_CLAIM_MS),
        (ImportJobStatus::Waiting, None)
    );

    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "grok");
    write(&writer, UserWrite::ImportJobCancel { job: "j1".into() }).unwrap();
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.status(i64::MAX).0, ImportJobStatus::Cancelled);
    assert!(matches!(
        write(&writer, UserWrite::ImportJobCancel { job: "j1".into() }),
        Err(StoreError::ImportJob("job_ended"))
    ));
    assert!(matches!(
        write(&writer, UserWrite::ImportJobClaim { by: "ext".into() , deferred: Vec::new()}),
        Err(StoreError::NotFound(message)) if message == "a waiting import job"
    ));
}

#[test]
fn a_paused_job_is_not_claimed_until_the_import_is_started_again_and_then_resumes_where_it_stopped()
{
    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "claude-ai");
    write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext-1".into(),
            deferred: Vec::new(),
        },
    )
    .unwrap();
    let first = generation(&reads, "j1");
    write(
        &writer,
        UserWrite::ImportJobReport {
            job: "j1".into(),
            by: "ext-1".into(),
            report: report(&first, "verified", 150),
        },
    )
    .unwrap();
    let mut paused = report(&first, "paused", 150);
    paused.detail = Some("Sign in to claude-ai in this browser".into());
    write(
        &writer,
        UserWrite::ImportJobReport {
            job: "j1".into(),
            by: "ext-1".into(),
            report: paused,
        },
    )
    .unwrap();
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.status(i64::MAX), (ImportJobStatus::Paused, None));
    assert!(matches!(
        write(&writer, UserWrite::ImportJobClaim { by: "ext-1".into() , deferred: Vec::new()}),
        Err(StoreError::NotFound(message)) if message == "a waiting import job"
    ));

    // Starting the provider's import again finds the paused job and resumes it.
    let again = start(&writer, "j2", "claude-ai");
    assert_eq!((again.id.as_str(), again.repeat), ("j1", true));
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.status(i64::MAX), (ImportJobStatus::Waiting, None));
    let claimed = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext-2".into(),
            deferred: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(claimed.id, "j1");
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    let counts = job.progress();
    assert_eq!(
        (counts.listed, counts.captured, counts.unchanged),
        (151, 150, 1)
    );
    let next = generation(&reads, "j1");
    let send = |report| {
        write(
            &writer,
            UserWrite::ImportJobReport {
                job: "j1".into(),
                by: "ext-2".into(),
                report,
            },
        )
    };
    let mut changed = report(&next, "verified", 0);
    changed.scope = Some("workspace-b".into());
    assert!(matches!(
        send(changed),
        Err(StoreError::ImportJob("scope_changed"))
    ));
    send(report(&next, "verified", 0)).unwrap();
    send(report(&next, "finished", 2)).unwrap();
    let job = reads.reader().unwrap().import_job("j1").unwrap().unwrap();
    assert_eq!(job.progress().listed, 3);
    assert_eq!(job.status(i64::MAX).0, ImportJobStatus::Finished);
}

#[test]
fn a_deferred_provider_does_not_claim_the_next_provider_slot() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "chatgpt");
    start(&writer, "j2", "claude-ai");
    let held = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext".into(),
            deferred: vec![],
        },
    )
    .unwrap();
    assert_eq!(held.id, "j1");
    let other = write(
        &writer,
        UserWrite::ImportJobClaim {
            by: "ext".into(),
            deferred: vec!["chatgpt".into()],
        },
    )
    .unwrap();
    assert_eq!(other.id, "j2");
    let jobs = reads.reader().unwrap().import_jobs().unwrap();
    assert_eq!(jobs[0].events.len(), 2);
    assert_eq!(jobs[1].events.len(), 2);
}

#[test]
fn an_expired_unscoped_import_cannot_finish_under_another_profile() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "grok");
    let claim = |by: &str| UserWrite::ImportJobClaim {
        by: by.into(),
        deferred: vec![],
    };
    let unscoped = |by: &str, generation: &str, kind: &str| {
        let mut report = report(generation, kind, 1);
        report.scope = None;
        UserWrite::ImportJobReport {
            job: "j1".into(),
            by: by.into(),
            report,
        }
    };
    write(&writer, claim("first")).unwrap();
    write(
        &writer,
        unscoped("first", &generation(&reads, "j1"), "verified"),
    )
    .unwrap();

    let later = |write| {
        let mut request =
            crate::fixture::authored::operator_request(crate::user_writes::new_request_id(), write);
        request.at = polylogue_model::Timestamp::from_unix_ms(IMPORT_JOB_CLAIM_MS + 2).unwrap();
        writer.archive().user(request)
    };
    later(claim("second")).unwrap();
    let next = generation(&reads, "j1");
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .import_claim("j1", &next)
            .unwrap()
            .binding,
        ImportBinding::Local { by: "first".into() }
    );
    for kind in ["verified", "finished"] {
        assert!(matches!(
            later(unscoped("second", &next, kind)),
            Err(StoreError::ImportJob("scope_changed"))
        ));
    }
    later(unscoped("second", &next, "incomplete")).unwrap();
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .current_import_job("j1")
            .unwrap()
            .unwrap()
            .status(i64::MAX)
            .0,
        ImportJobStatus::Incomplete
    );
}

#[test]
fn checking_a_claim_reads_without_appending_and_sees_cancellation_and_reclaims() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "chatgpt");
    let claim = |by: &str| {
        write(
            &writer,
            UserWrite::ImportJobClaim {
                by: by.into(),
                deferred: Vec::new(),
            },
        )
        .unwrap()
    };
    claim("ext-1");
    let first = generation(&reads, "j1");
    let events = |reads: &ReadPool| {
        reads
            .reader()
            .unwrap()
            .import_job("j1")
            .unwrap()
            .unwrap()
            .events
            .len()
    };
    let before = events(&reads);
    let check = |by: &str, generation: &str, now: i64| {
        reads
            .reader()
            .unwrap()
            .import_job_check("j1", by, generation, now)
    };
    let held = check("ext-1", &first, 1).unwrap();
    assert_eq!(held.status(1), (ImportJobStatus::Running, Some("ext-1")));
    assert_eq!(events(&reads), before);
    assert!(matches!(
        check("ext-2", &first, 1),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    // An expired claim is no longer held, even by its own generation.
    assert!(matches!(
        check("ext-1", &first, 2 + IMPORT_JOB_CLAIM_MS),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    // A reclaim by the same instance starts a generation; the old one stops.
    write(
        &writer,
        UserWrite::ImportJobReport {
            job: "j1".into(),
            by: "ext-1".into(),
            report: report(&first, "verified", 0),
        },
    )
    .unwrap();
    claim("ext-1");
    let next = generation(&reads, "j1");
    assert!(matches!(
        check("ext-1", &first, 1),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    check("ext-1", &next, 1).unwrap();
    write(&writer, UserWrite::ImportJobCancel { job: "j1".into() }).unwrap();
    assert!(matches!(
        check("ext-1", &next, 1),
        Err(StoreError::ImportJob("job_ended"))
    ));
    assert!(matches!(
        reads
            .reader()
            .unwrap()
            .import_job_check("missing", "ext-1", &next, 1),
        Err(StoreError::ImportJob("unknown_import_job"))
    ));
}
