//! A large imported original is encoded straight into its staged file and
//! placed in its segment from there. A process killed while it is staged,
//! after it is placed and before it is durable, after it is durable and
//! before its commit, or after its commit leaves an archive that the next
//! start continues from: the original reads back exactly, the check of
//! stored bytes accepts it, and a changed byte in it is reported.
use polylogue_store::fault::{self, Action};
use polylogue_store::paths::HomePaths;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::io::Read as _;
use std::sync::Arc;

/// More than the largest encoding held in memory, and incompressible
/// enough that its encoding is far past the size placed by reference.
fn large_original() -> Vec<u8> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    // Exercise staging and recovery of the entire original without also
    // building a full-text index over a single 72 MiB random token.
    let record = claude_user("large-user", "large-session", "hello");
    let mut bytes = Vec::with_capacity((72 << 20) + record.len() + 16);
    bytes.extend_from_slice(br#"{"padding":""#);
    for _ in 0..(72 << 20) / 16 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for shift in (0..16).rev() {
            bytes.push(b"0123456789abcdef"[((state >> (4 * shift)) & 15) as usize]);
        }
    }
    bytes.extend_from_slice(b"\",");
    bytes.extend_from_slice(&record.as_bytes()[1..]);
    bytes
}

fn options() -> polylogue_engine::ImportOptions {
    polylogue_engine::ImportOptions {
        origin: Some("claude-code".into()),
        ..Default::default()
    }
}

#[test]
#[ignore = "child process of a_large_original_survives_a_kill_at_each_step"]
fn large_original_child() {
    let base = std::path::PathBuf::from(std::env::var_os("POLYLOGUE_LARGE_BASE").unwrap());
    let point = std::env::var("POLYLOGUE_LARGE_POINT").unwrap();
    let mut w = ClaudeHome::new();
    w.home = base.join("home");
    w.root = base.join("archive");
    let (mut engine, _lock) = w.engine(64 << 20);
    if point != "staging" {
        fault::arm(&point, "", Action::StopProcess, 0, 1);
    }
    engine
        .import_with_options(&[base.join("large.jsonl")], &options())
        .expect("import failed before the kill point");
    // Killed by the parent before this.
    std::process::exit(88);
}

fn staged_bytes(root: &std::path::Path) -> u64 {
    std::fs::read_dir(HomePaths::of(root).staging_dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.metadata().ok())
        .map(|metadata| metadata.len())
        .sum()
}

#[allow(unsafe_code)]
fn kill_at(w: &ClaudeHome, point: &str) {
    let mut child = polylogue_sandbox::die_with_parent(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "faults::large_originals::large_original_child",
                "--ignored",
                "--nocapture",
            ])
            .env("POLYLOGUE_LARGE_BASE", w.dir.path())
            .env("POLYLOGUE_LARGE_POINT", point),
    )
    .spawn()
    .unwrap();
    if point == "staging" {
        // Kill while the encoding is being written to its staged file.
        let started = std::time::Instant::now();
        while staged_bytes(&w.root) < 1 << 20 {
            assert!(
                child.try_wait().unwrap().is_none(),
                "the child finished before it was killed while staging"
            );
            assert!(started.elapsed().as_secs() < 120, "nothing was staged");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    } else {
        let mut status = 0;
        assert_eq!(
            unsafe { libc::waitpid(child.id() as libc::pid_t, &mut status, libc::WUNTRACED) },
            child.id() as libc::pid_t
        );
        assert!(
            libc::WIFSTOPPED(status),
            "child exited before {point}: {status}"
        );
    }
    child.kill().unwrap();
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
}

fn stored_extent(w: &ClaudeHome, original: &[u8]) -> Option<hashed_blobs::Extent> {
    let hash = hashed_blobs::Hash::of(original);
    let inputs = rusqlite::Connection::open_with_flags(
        HomePaths::of(&w.root).inputs_db(),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    let location: Option<Vec<u8>> = inputs
        .query_row(
            "SELECT location FROM blob WHERE hash = ?1",
            [hash.0.to_vec()],
            |row| row.get(0),
        )
        .ok();
    location.map(|location| hashed_blobs::Extent::decode(&location).unwrap())
}

fn verify(w: &ClaudeHome) -> polylogue_store::verify::Verification {
    let pool = w.reads();
    polylogue_store::verify::verify(
        &pool,
        &Arc::new(HomePaths::of(&w.root).blobs()),
        None,
        &mut |_: &dyn Fn()| Ok(()),
    )
    .unwrap()
}

#[test]
fn a_large_original_survives_a_kill_at_each_step() {
    let original = large_original();
    for (point, durable) in [
        ("staging", false),
        ("segment.after_append", false),
        ("segment.after_sync", false),
        ("capture.after_commit", true),
    ] {
        fault::clear();
        let w = ClaudeHome::new();
        let path = w.dir.path().join("large.jsonl");
        std::fs::write(&path, &original).unwrap();
        // The archive exists before the child writes to it.
        drop(w.engine(64 << 20));
        kill_at(&w, point);
        assert_eq!(stored_extent(&w, &original).is_some(), durable, "{point}");

        // The ordinary start: scratch is cleared, an uncommitted segment
        // tail is cut, and the import repeated finds what is stored.
        let (mut engine, lock) = w.engine(64 << 20);
        assert_eq!(staged_bytes(&w.root), 0, "{point}");
        let report = engine
            .import_with_options(std::slice::from_ref(&path), &options())
            .unwrap();
        assert!(
            report.work.errors.is_empty(),
            "{point}: {:?}",
            report.work.errors
        );
        engine.run_until_idle().unwrap();
        drop(engine);
        drop(lock);

        let extent = stored_extent(&w, &original).expect("stored after the restart");
        let archive = HomePaths::of(&w.root).archive_dir();
        let mut stored = Vec::new();
        hashed_blobs::Reader::new(&archive)
            .open(std::slice::from_ref(&extent), None)
            .unwrap()
            .read_to_end(&mut stored)
            .unwrap();
        assert!(stored == original, "{point}: stored bytes differ");
        let found = verify(&w);
        assert!(found.problems.is_empty(), "{point}: {:?}", found.problems);
        assert_eq!(found.blobs.mismatched, 0, "{point}");

        // A changed byte inside the placed original is reported.
        use std::os::unix::fs::FileExt as _;
        let segment = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(archive.join(&extent.segment))
            .unwrap();
        let at = extent.offset + extent.len / 2;
        let mut byte = [0];
        segment.read_exact_at(&mut byte, at).unwrap();
        segment.write_all_at(&[byte[0] ^ 0xff], at).unwrap();
        let found = verify(&w);
        assert_eq!(found.blobs.mismatched, 1, "{point}");
    }
    fault::clear();
}
