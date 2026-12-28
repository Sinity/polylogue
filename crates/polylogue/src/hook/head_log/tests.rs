use super::*;
use polylogue_model::live::head_log::{HEAD_LOG, HeadWindow, OpenWindows};
use serde_json::json;
use std::process::Command;

const NOW: i64 = 1_767_225_600;

struct Repository(tempfile::TempDir);

impl Repository {
    fn new() -> Self {
        let made = Self(tempfile::tempdir().unwrap());
        std::fs::create_dir(made.path("main")).unwrap();
        made.git("main", &["init", "-q", "--initial-branch=main"]);
        made.commit("main", "one");
        made
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    fn git(&self, at: &str, args: &[&str]) -> String {
        let output = Command::new("git")
            .current_dir(self.path(at))
            .args([
                "-c",
                "user.name=Synthetic",
                "-c",
                "user.email=synthetic@example.test",
            ])
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_COMMITTER_DATE", format!("{NOW} +0000"))
            .env("GIT_EDITOR", "true")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    fn commit(&self, at: &str, file: &str) -> String {
        std::fs::write(self.path(at).join(file), file).unwrap();
        self.git(at, &["add", file]);
        self.git(at, &["commit", "-q", "-m", file]);
        self.head(at)
    }

    fn head(&self, at: &str) -> String {
        self.git(at, &["rev-parse", "HEAD"])
    }

    /// The windows of a call that runs `command` in `cwd` while `work` happens.
    fn call(&self, cwd: &str, command: &str, work: impl FnOnce()) -> Vec<HeadWindow> {
        let payload = json!({"cwd": self.path(cwd), "tool_input": {"command": command}});
        let line = |when| json!({"tool_use_id": "call", HEAD_LOG: read(&payload, when, later())});
        let mut open = OpenWindows::default();
        open.apply("hook_pre_tool_use", 1, &line(When::Before));
        work();
        open.apply("hook_post_tool_use", 2, &line(When::After { now: NOW }))
    }
}

fn later() -> Instant {
    Instant::now() + Duration::from_secs(10)
}

/// The commits a call's only window holds.
fn commits(windows: &[HeadWindow]) -> Vec<String> {
    let [window] = windows else {
        panic!("one window, not {windows:?}")
    };
    assert_eq!(window.unavailable, None);
    window
        .moves
        .iter()
        .filter(|m| m.creates())
        .map(|m| m.after.clone())
        .collect()
}

#[test]
fn a_quiet_commit_and_everything_that_makes_one_is_seen_with_its_full_id() {
    let r = Repository::new();
    let quiet = r.call("main", "git commit -q", || _ = r.commit("main", "two"));
    assert_eq!(commits(&quiet), [r.head("main")]);

    let amended = r.call("main", "git commit --amend", || {
        r.git("main", &["commit", "-q", "--amend", "-m", "again"]);
    });
    assert_eq!(commits(&amended), [r.head("main")]);

    let reverted = r.call("main", "git revert", || {
        r.git("main", &["revert", "--no-edit", "HEAD"]);
    });
    assert_eq!(commits(&reverted), [r.head("main")]);

    r.git("main", &["checkout", "-q", "-b", "topic", "HEAD~1"]);
    let topic = [r.commit("main", "three"), r.commit("main", "four")];
    r.git("main", &["checkout", "-q", "main"]);
    let picked = r.call("main", "git cherry-pick", || {
        r.git("main", &["cherry-pick", &topic[1]]);
    });
    assert_eq!(commits(&picked), [r.head("main")]);

    r.git("main", &["checkout", "-q", "topic"]);
    let rebased = r.call("main", "git rebase", || {
        r.git("main", &["rebase", "-q", "--force-rebase", "main~1"]);
    });
    assert_eq!(
        commits(&rebased),
        [r.git("main", &["rev-parse", "HEAD~1"]), r.head("main")]
    );
}

#[test]
fn a_checkout_moves_head_and_creates_no_commit() {
    let r = Repository::new();
    let windows = r.call("main", "git checkout -b topic", || {
        r.git("main", &["checkout", "-q", "-b", "topic"]);
    });
    assert_eq!(windows[0].moves.len(), 1);
    assert_eq!(commits(&windows), Vec::<String>::new());
}

#[test]
fn a_linked_worktree_has_its_own_log_and_removing_it_loses_nothing_recorded() {
    let r = Repository::new();
    r.git(
        "main",
        &["worktree", "add", "-q", "../linked", "-b", "linked"],
    );
    let mut made = String::new();
    let command = format!("cd {} && git commit -q", r.path("linked").display());
    let windows = r.call("main", &command, || made = r.commit("linked", "two"));
    // The call's own directory was looked at too, and nothing moved there.
    assert_eq!(windows.len(), 2);
    assert_eq!(commits(&windows[..1]), Vec::<String>::new());
    assert_eq!(commits(&windows[1..]), [made]);
}

#[test]
fn a_worktree_made_during_the_call_counts_from_its_start() {
    let r = Repository::new();
    let mut made = String::new();
    let command = format!("cd {} && git commit -q", r.path("linked").display());
    let windows = r.call("main", &command, || {
        r.git(
            "main",
            &["worktree", "add", "-q", "../linked", "-b", "linked"],
        );
        made = r.commit("linked", "two");
    });
    assert_eq!(commits(&windows[1..]), [made]);
}

#[test]
fn a_command_left_running_commits_in_no_window_of_its_call() {
    let r = Repository::new();
    let windows = r.call("main", "(sleep 9; git commit -q) &", || {});
    assert_eq!(commits(&windows), Vec::<String>::new());
    // It lands while an unrelated call runs: it appeared there, and that is
    // all this line says.
    let mut late = String::new();
    let other = r.call("main", "make", || late = r.commit("main", "late"));
    assert_eq!(commits(&other), [late]);
}

#[test]
fn a_log_that_is_missing_unreadable_or_half_written_never_fails_the_hook() {
    let r = Repository::new();
    let log = r.path("main").join(".git/logs/HEAD");
    let whole = std::fs::read(&log).unwrap();

    let half = r.call("main", "git status", || {
        let mut torn = whole.clone();
        torn.extend_from_slice(&whole[..60]);
        std::fs::write(&log, torn).unwrap();
    });
    assert_eq!(commits(&half), Vec::<String>::new());

    let gone = r.call("main", "git status", || std::fs::remove_file(&log).unwrap());
    assert!(gone[0].unavailable.is_some());

    // Opening a pipe for reading waits for a writer that never comes.
    assert!(Command::new("mkfifo").arg(&log).status().unwrap().success());
    let pipe = r.call("main", "git status", || {});
    assert!(pipe[0].unavailable.is_some());

    let none = r.call("main", "git status", || {
        std::fs::remove_dir_all(r.path("main")).unwrap()
    });
    assert!(none[0].unavailable.is_some());
}

#[test]
fn old_entries_are_left_out_and_a_window_that_needs_them_says_so() {
    let r = Repository::new();
    let log = r.path("main").join(".git/logs/HEAD");
    let (size, from, entries) = end_of(
        &log,
        When::After {
            now: NOW + RECENT_SECONDS,
        },
    )
    .unwrap();
    assert_eq!((from, entries.len()), (Some(0), 1));
    let later = When::After {
        now: NOW + RECENT_SECONDS + 1,
    };
    assert_eq!(end_of(&log, later).unwrap(), (size, Some(size), vec![]));
}

#[test]
fn a_long_log_is_read_at_its_end_from_a_whole_line() {
    let r = Repository::new();
    let log = r.path("main").join(".git/logs/HEAD");
    let line = std::fs::read(&log).unwrap();
    let long = line.repeat(100);
    std::fs::write(&log, &long).unwrap();
    let (size, from, entries) = end_of(&log, When::After { now: NOW }).unwrap();
    assert_eq!(size, long.len() as u64);
    assert_eq!(from.unwrap() % line.len() as u64, 0);
    assert_eq!(entries[0].position, from.unwrap());
    assert_eq!(
        entries.len() as u64,
        (size - from.unwrap()) / line.len() as u64
    );
    assert!((entries.len() as u64) < END / line.len() as u64 + 1);
}

#[test]
fn what_names_no_repository_is_stated_and_directories_are_bounded() {
    let r = Repository::new();
    let read = |cwd: &Path, command: &str| {
        let payload = json!({"cwd": cwd, "tool_input": {"command": command}});
        read(&payload, When::Before, later())
    };
    let outside = read(r.0.path(), "ls").unwrap();
    assert_eq!((outside.logs.len(), outside.outside.len()), (0, 1));
    assert!(
        read(r.0.path(), "cd $W && git commit -q")
            .unwrap()
            .unresolved
    );

    let many: String = (0..12).map(|n| format!("cd /absent/{n}; ")).collect();
    let many = read(&r.path("main"), &many).unwrap();
    assert_eq!(
        (many.logs.len(), many.outside.len(), many.omitted),
        (1, 7, 5)
    );

    let edit = json!({"cwd": r.path("main"), "tool_input": {"file_path": "/x"}});
    assert_eq!(super::read(&edit, When::Before, later()), None);
}
