//! A process killed while a spooled Drive body passes to the archive loses
//! no byte: before the commit, between the commit and its sync, and between
//! the saved acceptance and the body's removal.
use super::*;
use crate::collectors::{Collector, CollectorPaths};
use polylogue_store::fault::{self, Action};
use std::io::Read;

/// Advances the Drive collector whose spool is the paths' spool.
static HANDOFF: Collector = Collector {
    advance: Some(|paths, accepted| {
        spooled(&paths.spool)
            .advance(accepted)
            .map_err(|e| e.to_string())
    }),
    sync: |_, _| Vec::new(),
};

fn spooled(spool: &Path) -> Drive {
    Drive {
        endpoints: Endpoints {
            api: "http://127.0.0.1:1".into(),
            token: "http://127.0.0.1:1".into(),
        },
        token_path: spool.join("token.json"),
        spool: spool.to_path_buf(),
    }
}

fn home_at(base: &Path) -> polylogue_testkit::ClaudeHome {
    let mut w = polylogue_testkit::ClaudeHome::new();
    w.home = base.join("home");
    w.root = base.join("archive");
    w
}

/// Captures the spool, then advances the collector past what the archive holds.
fn hand_off(engine: &mut crate::Engine, spool: &Path) {
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let paths = CollectorPaths {
        home: engine.config.roots.home.clone(),
        state: spool.to_path_buf(),
        spool: spool.to_path_buf(),
    };
    engine
        .capture
        .collector_archive()
        .advance(polylogue_sources::ai_studio::ORIGIN, &HANDOFF, &paths)
        .unwrap();
}

#[test]
#[ignore = "child process of a_killed_handoff_loses_no_spooled_byte"]
fn killed_handoff_child() {
    let base = PathBuf::from(std::env::var_os("POLYLOGUE_DRIVE_BASE").unwrap());
    let point = std::env::var("POLYLOGUE_DRIVE_POINT").unwrap();
    let w = home_at(&base);
    let (mut engine, _lock) = crate::import::tests::engine(&w, 64 << 10);
    let spool = engine
        .config
        .spool_dir(polylogue_sources::ai_studio::ORIGIN);
    fault::arm(&point, "", Action::StopProcess, 0, 1);
    hand_off(&mut engine, &spool);
    // The armed point stops the process before this.
    std::process::exit(87);
}

/// The bytes the archive stores for the published prompt.
fn archived(engine: &crate::Engine, prompt: &Path) -> Vec<u8> {
    let archive = engine.capture.collector_archive();
    let reader = archive.reads.reader().unwrap();
    let known = reader
        .known_watched_input_at("test-machine", prompt.as_os_str().as_encoded_bytes())
        .unwrap()
        .expect("prompt archived");
    let chain = reader
        .stored_chain(&known.input_id, known.chain.unwrap(), known.stored)
        .unwrap();
    let mut bytes = Vec::new();
    chain
        .reader(std::sync::Arc::clone(&archive.blobs))
        .read_to_end(&mut bytes)
        .unwrap();
    bytes
}

#[test]
#[allow(unsafe_code)]
fn a_killed_handoff_loses_no_spooled_byte() {
    let original = super::body("kept until archived");
    for point in [
        "write.archive_commit",
        "write.archive_sync",
        "drive.before_retire",
    ] {
        let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
        let w = home_at(dir.path());
        let (spool, pending) = {
            let (engine, _lock) = crate::import::tests::engine(&w, 64 << 10);
            let spool = engine
                .config
                .spool_dir(polylogue_sources::ai_studio::ORIGIN);
            let c = spooled(&spool);
            let kept = c
                .keep_revision("1AbC", Some(super::revision("r1")), &original)
                .unwrap();
            c.publish(&kept).unwrap();
            (spool, kept.body)
        };
        let mut child = polylogue_sandbox::die_with_parent(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "collectors::drive::tests::killed_handoff::killed_handoff_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("POLYLOGUE_DRIVE_BASE", dir.path())
                .env("POLYLOGUE_DRIVE_POINT", point)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null()),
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
            "{point}: the child did not stop there: {status}"
        );
        child.kill().unwrap();
        assert!(!child.wait().expect("reap killed child").success());

        assert_eq!(
            std::fs::read(&pending).unwrap(),
            original,
            "{point}: the spooled body survives the kill"
        );
        let prompt = spool.join("1AbC.json");
        assert_eq!(std::fs::read(&prompt).unwrap(), original, "{point}");

        let (mut engine, _lock) = crate::import::tests::engine(&w, 64 << 10);
        hand_off(&mut engine, &spool);
        assert!(!pending.exists(), "{point}: retired after restart");
        assert_eq!(archived(&engine, &prompt), original, "{point}");
        assert_eq!(
            spooled(&spool).load_state().unwrap().revision("1AbC"),
            Some("r1"),
            "{point}"
        );
    }
}
