//! A write that runs out of space or meets a failing device says which step
//! failed and what the files and filesystems had left, and claims no
//! operating system cause SQLite did not report. Each failure is injected
//! on its own: a page limit with no failed write, a full temporary
//! directory, a full disk under the index's log, a failing sync.
mod vfs;

use crate::fixture::writer::{WriterArchive, message_in, sid};
use polylogue_model::{Block, Role, Session, SessionKind};

/// Sessions whose statements a second input restates with other text: the
/// fill's end marks the restatements apart.
const SESSIONS: usize = 4;
const MESSAGES: usize = 1_000;

/// An archive whose index is still filling, with statements to mark apart.
fn filling(root: &std::path::Path) -> WriterArchive {
    filled(WriterArchive::at(root))
}

fn filled(mut fixture: WriterArchive) -> WriterArchive {
    for n in 0..SESSIONS {
        let session = format!("restated-{n}");
        let id = sid(&session);
        let full = id.to_string();
        for input in ["first", "second"] {
            let messages = (0..MESSAGES)
                .map(|m| {
                    message_in(
                        &full,
                        &format!("{full}-m{m}"),
                        Role::User,
                        m as i64,
                        vec![Block::Text {
                            text: format!("{input} statement {m}"),
                        }],
                    )
                })
                .collect();
            fixture.write_from(
                &format!("{input}-{n}"),
                Session::new(id.clone(), SessionKind::Main),
                messages,
            );
        }
    }
    fixture
}

/// Ends the fill and returns the failure the writer reports for it.
fn end_fill(fixture: &WriterArchive) -> polylogue_model::Failure {
    fixture.writer.index_filled();
    let report = fixture.writer.flush().expect("flush");
    let mut failures = report
        .errors
        .into_iter()
        .filter(|failure| failure.subject.starts_with("index start"));
    let failure = failures.next().expect("the fill's end failed");
    assert!(failures.next().is_none());
    failure
}

/// The diagnosis logged for `step`, waiting for it when it is logged by
/// work the writer does when idle.
fn diagnosis(step: &str) -> String {
    let prefix = format!("index writer: {step}: ");
    loop {
        if let Some(record) = crate::log::recent(crate::log::KEPT)
            .into_iter()
            .find(|record| record.text.starts_with(&prefix))
        {
            return record.text;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// SQLite's environment as this process started with it; the binary's main
/// records the same.
fn install_diagnosis() {
    crate::write_failure::install(crate::write_failure::SqliteEnvironment {
        sqlite_tmpdir: std::env::var_os("SQLITE_TMPDIR").map(Into::into),
        tmpdir: std::env::var_os("TMPDIR").map(Into::into),
    });
}

/// A full disk is no OS error SQLite reports: the report says so instead
/// of an error number.
fn assert_no_os_cause(line: &str) {
    assert!(
        line.contains("SQLite does not report the operating system's cause"),
        "{line}"
    );
    assert!(!line.contains("operating system error"), "{line}");
}

#[test]
fn a_page_limit_fails_the_apart_update_at_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = filling(&dir.path().join("archive"));
    crate::writer::HOLD_INDEX_SIZE.store(true, std::sync::atomic::Ordering::Relaxed);
    fixture.restart();

    let failure = end_fill(&fixture);
    assert_eq!(failure.subject, "index start: apart update");
    assert_eq!(failure.code, polylogue_model::Code::Store);
    let line = diagnosis("index start: apart update");
    assert!(line.contains(": SQLITE_FULL (13); "), "{line}");
    assert_no_os_cause(&line);
    assert!(line.contains("; main index.db: "), "{line}");
    assert!(line.contains("pages, at its limit of"), "{line}");
}

#[test]
fn a_full_temporary_directory_fails_the_end_of_an_unread_fill_below_the_limit() {
    // Statement journals go to a file at once, as a large one does once
    // it spills; SQLite takes this only before it starts.
    #[allow(unsafe_code)]
    // SAFETY: nothing else in this process has called SQLite yet.
    let spill = unsafe {
        rusqlite::ffi::sqlite3_config(
            rusqlite::ffi::SQLITE_CONFIG_STMTJRNL_SPILL,
            0 as std::ffi::c_int,
        )
    };
    assert_eq!(spill, rusqlite::ffi::SQLITE_OK);
    install_diagnosis();
    vfs::install();
    let fixture = filled(WriterArchive::preparing());
    vfs::fail(vfs::Role::Temporary, vfs::Fails::Write);

    let failure = end_fill(&fixture);
    assert!(vfs::fired() > 0);
    assert_eq!(failure.subject, "index start: composition");
    let line = diagnosis("index start: composition");
    assert!(line.contains(": SQLITE_FULL (13); "), "{line}");
    assert_no_os_cause(&line);
    assert!(!line.contains("at its limit"), "{line}");
    assert!(line.contains("; temporary directory "), "{line}");
}

#[test]
fn a_full_disk_under_the_log_fails_the_commit() {
    install_diagnosis();
    vfs::install();
    let dir = tempfile::tempdir().unwrap();
    let fixture = filling(&dir.path().join("archive"));
    vfs::fail(vfs::Role::Log, vfs::Fails::Write);

    let failure = end_fill(&fixture);
    assert!(vfs::fired() > 0);
    assert_eq!(failure.subject, "index start: commit");
    let line = diagnosis("index start: commit");
    assert!(line.contains(": SQLITE_FULL (13); "), "{line}");
    assert_no_os_cause(&line);
    assert!(!line.contains("at its limit"), "{line}");
    assert!(line.contains("pages of at most"), "{line}");
}

#[test]
fn a_failed_sync_of_the_log_fails_its_checkpoint_with_the_os_error() {
    install_diagnosis();
    vfs::install();
    let mut fixture = WriterArchive::new();
    fixture.write(
        "synced",
        crate::fixture::writer::prose("synced", 1, 1, "text"),
    );
    // Armed after the commits: the first commit into an emptied log syncs
    // its header. The writer copies its log into the index once it is idle.
    vfs::fail(vfs::Role::Log, vfs::Fails::Sync);

    let line = diagnosis("checkpoint of the index log");
    assert!(vfs::fired() > 0);
    assert!(line.contains(": SQLITE_IOERR_FSYNC (1034); "), "{line}");
    assert!(
        line.contains(&format!(
            "; operating system error: {}; ",
            std::io::Error::from_raw_os_error(libc::EIO)
        )),
        "{line}"
    );
    assert!(!line.contains("does not report"), "{line}");
}
