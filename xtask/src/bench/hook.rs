//! Time capture alone. A successful hook exit is insufficient because the
//! hook deliberately lets a harness continue after a recording failure.
use super::{
    daemon,
    results::{self, Figures, Results},
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Invocations per event per build in each pair.
    #[arg(long, default_value = "100")]
    pub repetitions: NonZeroU32,
}

pub fn run(args: &Args, binary: &Path, out: &Path) -> Result<PathBuf, String> {
    let binary = fs::canonicalize(binary).map_err(|e| format!("{}: {e}", binary.display()))?;
    let scratch = tempfile::tempdir().map_err(|e| e.to_string())?;
    let root = scratch.path();
    let home = root.join("home");
    let state = root.join("state");
    let env = daemon::environment(root, &home, &state)?;
    let repo = root.join("checkout");
    let command = |program: &Path| {
        let mut cmd = Command::new(program);
        cmd.env_clear()
            .envs(env.clone())
            .current_dir(&repo)
            .env("POLYLOGUE_HOOK_CONTEXT", "off");
        cmd
    };
    let git = |args: &[&str]| -> io::Result<String> {
        let output = command(Path::new("git")).args(args).output()?;
        if !output.status.success() {
            return Err(io::Error::other(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let prepare = || -> io::Result<String> {
        fs::create_dir_all(&repo)?;
        git(&["init", "-q", "-b", "work"])?;
        fs::write(repo.join("tracked"), "original\n")?;
        git(&["add", "tracked"])?;
        git(&[
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Initial",
        ])?;
        fs::write(repo.join("tracked"), "edited\n")?;
        fs::write(repo.join("new"), "untracked\n")?;
        git(&["rev-parse", "HEAD"])
    };
    let head = prepare().map_err(|e| format!("preparing hook checkout: {e}"))?;
    let input = json!({"session_id":"s1","cwd":repo}).to_string();
    let mut figures = Figures::default();
    let mut detail = json!({});
    let events = ["UserPromptSubmit", "Stop"];
    for event in events {
        let mut seconds = Vec::new();
        for _ in 0..args.repetitions.get() {
            let mut cmd = command(&binary);
            cmd.args(["internal", "hook", event])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            let start = Instant::now();
            let mut child = cmd.spawn().map_err(|e| format!("starting {event}: {e}"))?;
            let sent = child
                .stdin
                .take()
                .ok_or("missing hook stdin")?
                .write_all(input.as_bytes());
            let output = child
                .wait_with_output()
                .map_err(|e| format!("waiting for {event}: {e}"))?;
            seconds.push(start.elapsed().as_secs_f64());
            sent.map_err(|e| format!("writing {event}: {e}"))?;
            if !output.status.success() {
                return Err(format!(
                    "{event}: {}",
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
        }
        let (p50, p95, max) = results::percentiles(&seconds).ok_or("no hook samples")?;
        figures.time(format!("{event}.p50"), Some(p50));
        figures.time(format!("{event}.p95"), Some(p95));
        figures.time(format!("{event}.max"), Some(max));
        detail[event] = json!({"seconds":seconds});
    }
    let mut counts = [0u32; 2];
    let spool = state.join("polylogue/hooks");
    for entry in fs::read_dir(&spool).map_err(|e| format!("{}: {e}", spool.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_none_or(|v| v != "ndjson") {
            continue;
        }
        for line in fs::read_to_string(&path)
            .map_err(|e| e.to_string())?
            .lines()
        {
            let record: Value =
                serde_json::from_str(line).map_err(|e| format!("invalid hook record: {e}"))?;
            let i = events
                .iter()
                .position(|event| record["event"] == *event)
                .ok_or("unexpected hook event")?;
            let observed = &record["repo_state"];
            if record["provider"] != "claude-code"
                || observed["head"] != head
                || observed["branch"] != "work"
                || observed["changed_paths"] != json!(["tracked", "new"])
                || !observed["status_digest"]
                    .as_str()
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err(format!("{} did not record the checkout", events[i]));
            }
            counts[i] += 1;
        }
    }
    if counts != [args.repetitions.get(); 2] {
        return Err(format!("incomplete hook output: {counts:?}"));
    }
    Results {
        workload: "hook",
        run: super::run_id("hook"),
        binary: results::binary(&binary, false)?,
        sample: json!({"modified":1,"untracked":1,"repetitions":args.repetitions.get()}),
        conditions: json!({"context":"off","cache":"fresh checkout, repeated invocations including first"}),
        outcome: "completed".into(),
        quiet: None,
        figures,
        detail,
    }
    .write(out)
}
