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
fn negative_stored_count_is_invalid() {
    // A count is never negative; one stored so is the archive's fault and
    // is reported, not read as zero.
    let (_dir, archive, _lock, writer, reads) = setup();
    start(&writer, "job", "chatgpt");
    rusqlite::Connection::open(archive.paths.authored_db())
        .unwrap()
        .execute(
            "UPDATE import_job_event SET listed = -1 WHERE job = 'job'",
            [],
        )
        .unwrap();
    let error = reads.reader().unwrap().import_job("job").unwrap_err();
    assert!(matches!(error, StoreError::StoredValue { .. }), "{error:?}");
}

#[test]
fn checking_a_claim_reads_its_state_without_writing() {
    let (_dir, _archive, _lock, writer, reads) = setup();
    start(&writer, "j1", "chatgpt");
    let claim = || {
        write(
            &writer,
            UserWrite::ImportJobClaim {
                by: "ext-1".into(),
                deferred: Vec::new(),
            },
        )
        .unwrap();
    };
    claim();
    let first = generation(&reads, "j1");
    let reader = reads.reader().unwrap();
    let job = reader.import_job("j1").unwrap().unwrap();
    let at = job.events.last().unwrap().at;
    let held = |by: &str, generation: &str, at: i64| {
        reads
            .reader()
            .unwrap()
            .import_claim_held("j1", by, generation, at)
    };
    assert_eq!(held("ext-1", &first, at).unwrap(), at + IMPORT_JOB_CLAIM_MS);
    assert!(matches!(
        held("ext-2", &first, at),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    // An expired claim is no longer held.
    assert!(matches!(
        held("ext-1", &first, at + IMPORT_JOB_CLAIM_MS + 1),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .import_job("j1")
            .unwrap()
            .unwrap()
            .events
            .len(),
        job.events.len()
    );
    // A later claim by the same instance supersedes the earlier generation.
    claim();
    let next = generation(&reads, "j1");
    let at = reads
        .reader()
        .unwrap()
        .import_job("j1")
        .unwrap()
        .unwrap()
        .events
        .last()
        .unwrap()
        .at;
    assert!(matches!(
        held("ext-1", &first, at),
        Err(StoreError::ImportJob("not_the_claimant"))
    ));
    assert!(held("ext-1", &next, at).is_ok());
    write(&writer, UserWrite::ImportJobCancel { job: "j1".into() }).unwrap();
    assert!(matches!(
        held("ext-1", &next, at),
        Err(StoreError::ImportJob("job_ended"))
    ));
}
