//! A large imported original is encoded straight into a staged file, which
//! gives the hash that names it, and its chunks are placed in a segment. A
//! process killed while it is staged, after its chunks are placed and before
//! they are durable, after they are durable and before their commit, or after
//! their commit leaves an archive that the next start continues from: the
//! original reads back exactly, the check of stored bytes accepts it, and a
//! changed byte in one chunk is reported.
use polylogue_store::fault::{self, Action};
use polylogue_store::paths::HomePaths;
use polylogue_testkit::{ClaudeHome, claude_user};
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
    // Only the prefix needs entropy to exercise multi-block placement.
    // The full input size selects direct staging before compression.
    for _ in 0..(8 << 20) / 16 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for shift in (0..16).rev() {
            bytes.push(b"0123456789abcdef"[((state >> (4 * shift)) & 15) as usize]);
        }
    }
    bytes.resize(72 << 20, b'x');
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
    fault::arm(&point, "", Action::StopProcess, 0, 1);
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
    let mut status = 0;
    assert_eq!(
        unsafe { libc::waitpid(child.id() as libc::pid_t, &mut status, libc::WUNTRACED) },
        child.id() as libc::pid_t
    );
    assert!(
        libc::WIFSTOPPED(status),
        "child exited before {point}: {status}"
    );
    if point == "staging.before_finish" {
        assert!(staged_bytes(&w.root) >= 1 << 20);
    }
    child.kill().unwrap();
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
}

/// How many inputs, revisions, extents and blobs the whole archive has
/// committed. It holds nothing but the import.
fn committed(w: &ClaudeHome) -> [i64; 4] {
    let inputs = inputs_db(w);
    ["input", "revision", "extent", "blob"].map(|table| {
        inputs
            .query_row(&format!("SELECT count(*) FROM {table}"), [], |row| {
                row.get(0)
            })
            .unwrap()
    })
}

/// The ID of the archive's one input.
fn only_input(w: &ClaudeHome) -> String {
    let inputs = inputs_db(w);
    let mut ids = inputs.prepare("SELECT id FROM input").unwrap();
    let ids: Vec<String> = ids
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    <[String; 1]>::try_from(ids)
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
}

fn inputs_db(w: &ClaudeHome) -> rusqlite::Connection {
    rusqlite::Connection::open_with_flags(
        HomePaths::of(&w.root).inputs_db(),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap()
}

/// The import's bytes, read through its newest revision.
fn read_back(w: &ClaudeHome, id: &str) -> Vec<u8> {
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let stored = reader
        .latest_stored_chain(id)
        .unwrap()
        .expect("the import has a revision");
    let blobs = HomePaths::of(&w.root).blobs();
    reader
        .stored_range(id, stored.chain, 0, stored.length, &blobs)
        .unwrap()
}

/// Where the import's first chunk is stored.
fn first_chunk(w: &ClaudeHome, id: &str) -> hashed_blobs::Extent {
    let location: Vec<u8> = inputs_db(w)
        .query_row(
            "SELECT b.location FROM extent e JOIN blob b ON b.hash = e.blob
             WHERE e.input = ?1 ORDER BY e.chain_offset LIMIT 1",
            [id],
            |row| row.get(0),
        )
        .unwrap();
    hashed_blobs::Extent::decode(&location).unwrap()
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
    let hash = polylogue_model::BlobHash::of(&original).to_string();
    for (point, durable) in [
        ("staging.before_finish", false),
        ("segment.after_append", false),
        ("segment.after_sync", false),
        ("capture.after_commit", true),
    ] {
        fault::clear();
        let w = ClaudeHome::new();
        let path = w.dir.path().join("large.jsonl");
        std::fs::write(&path, &original).unwrap();
        // The archive exists, and is empty, before the child writes to it.
        drop(w.engine(64 << 20));
        assert_eq!(committed(&w), [0; 4], "{point}: before the import");
        kill_at(&w, point);
        if durable {
            let [inputs, revisions, extents, blobs] = committed(&w);
            assert_eq!((inputs, revisions), (1, 1), "{point}");
            assert!(extents > 1 && blobs > 1, "{point}: stored in chunks");
            assert!(
                read_back(&w, &only_input(&w)) == original,
                "{point}: before the start"
            );
        } else {
            assert_eq!(committed(&w), [0; 4], "{point}");
        }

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
        assert_eq!(report.already_stored.len(), usize::from(durable), "{point}");
        assert_eq!(report.imported.len(), usize::from(!durable), "{point}");
        engine.run_until_idle().unwrap();
        drop(engine);
        drop(lock);

        let id = only_input(&w);
        assert_eq!(id, hash, "{point}: an import is named by its whole bytes");
        assert!(
            read_back(&w, &id) == original,
            "{point}: stored bytes differ"
        );
        let found = verify(&w);
        assert!(found.problems.is_empty(), "{point}: {:?}", found.problems);
        assert_eq!(found.blobs.mismatched, 0, "{point}");

        // A changed byte inside one chunk of it is reported.
        let extent = first_chunk(&w, &id);
        let archive = HomePaths::of(&w.root).archive_dir();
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
