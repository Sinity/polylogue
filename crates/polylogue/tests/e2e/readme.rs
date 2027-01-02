//! Every example line in the README, run as written against the Morrow
//! archive that `polylogue demo` builds, with a hand-written expectation.
//! The examples name fixed dates, so their answers do not depend on the clock.

use rustix::pty::{OpenptFlags, grantpt, ioctl_tiocgptpeer, openpt, unlockpt};
use std::fs::File;
use std::io::Read;
use std::process::Stdio;

/// The `sh` examples between the tour heading and the reading list, one
/// command per line, without their trailing comments.
fn readme_examples() -> Vec<String> {
    let readme = include_str!("../../../../README.md");
    let section = readme
        .split_once("## A tour on the Morrow archive")
        .unwrap()
        .1
        .split_once("## Where to read next")
        .unwrap()
        .0;
    let mut lines = Vec::new();
    let mut in_block = false;
    for line in section.lines() {
        if line.starts_with("```") {
            in_block = !in_block;
        } else if in_block {
            let command = line.split_once("  #").map_or(line, |(command, _)| command);
            lines.push(command.trim_end().to_owned());
        }
    }
    lines
}

/// One terminal that lasts the whole test: row numbers belong to a terminal.
struct Terminal {
    master: File,
    slave: File,
}

impl Terminal {
    fn new() -> Self {
        let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
        let master = openpt(flags).unwrap();
        grantpt(&master).unwrap();
        unlockpt(&master).unwrap();
        let slave = ioctl_tiocgptpeer(&master, flags).unwrap();
        rustix::fs::fcntl_setfl(&master, rustix::fs::OFlags::NONBLOCK).unwrap();
        Self {
            master: File::from(master),
            slave: File::from(slave),
        }
    }

    /// Runs `line` in a shell where `polylogue` is the binary under test,
    /// standard output on the terminal; returns what it printed. The
    /// terminal is read while the command runs: a terminal holds only what
    /// its buffers fit, and a command writing more waits until it is read.
    fn run(&mut self, env: &crate::Fixture, line: &str) -> String {
        use std::os::fd::AsRawFd;
        let mut shell = std::process::Command::new("sh");
        env.environment(&mut shell);
        let script = format!("polylogue() {{ \"$POLYLOGUE_TEST_BINARY\" \"$@\"; }}\n{line}");
        let mut child = shell
            .env("POLYLOGUE_TEST_BINARY", crate::BIN)
            .env_remove("NO_COLOR")
            .env("NO_COLOR", "")
            .args(["-c", &script])
            .stdin(self.slave.try_clone().unwrap())
            .stdout(self.slave.try_clone().unwrap())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let errors = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes).map(|_| bytes)
        });
        let mut bytes = Vec::new();
        let status = loop {
            self.read_available(&mut bytes);
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            let mut event = libc::pollfd {
                fd: self.master.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: event is writable, and the master stays open through poll.
            #[allow(unsafe_code)]
            let ready = unsafe { libc::poll(&mut event, 1, 20) };
            if ready < 0 {
                let error = std::io::Error::last_os_error();
                assert_eq!(error.kind(), std::io::ErrorKind::Interrupted, "{error}");
            }
        };
        // What the command wrote before it ended.
        self.read_available(&mut bytes);
        let stderr = errors.join().unwrap().unwrap();
        let text = String::from_utf8(bytes).unwrap().replace("\r\n", "\n");
        assert!(
            status.success(),
            "{line}: {status}; stderr:\n{}\nterminal:\n{text}",
            String::from_utf8_lossy(&stderr)
        );
        text
    }

    /// Appends what the terminal holds now; the master never blocks.
    fn read_available(&mut self, bytes: &mut Vec<u8>) {
        let mut chunk = [0; 4096];
        loop {
            match self.master.read(&mut chunk) {
                Ok(0) => return,
                Ok(n) => bytes.extend_from_slice(&chunk[..n]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return,
                Err(error) => panic!("read the terminal: {error}"),
            }
        }
    }
}

#[test]
fn readme_examples_run_against_morrow() {
    assert_eq!(
        readme_examples(),
        [
            "polylogue demo ./morrow",
            "polylogue --archive ./archive daemon --no-sources",
            "polylogue --archive ./archive",
            "polylogue --archive ./archive 'repo:morrow since:2026-10-05'",
            "polylogue --archive ./archive chrono",
            "polylogue --archive ./archive @1 read",
            "polylogue --archive ./archive @1 note 'We reject ambiguous dates.' --as decision",
            "polylogue --archive ./archive sources",
        ]
    );
    let temp = tempfile::tempdir().unwrap();
    let operator = crate::Fixture::new(
        &temp.path().join("operator-archive"),
        &temp.path().join("operator-home"),
        &temp.path().join("config"),
    );
    let mut terminal = Terminal::new();
    let examples = readme_examples();
    let demo = terminal.run(&operator, &examples[0]);
    assert!(demo.starts_with("# Morrow tour\n"), "{demo}");
    let directory = temp.path().join("morrow");
    assert!(directory.join("transcript.md").is_file());
    let env = crate::Fixture::under(&directory);
    // The daemon line: the daemon serves the archive the demo built.
    let _daemon: crate::cli::Daemon = super::cli::start_daemon(&env);
    let status = super::cli::wait_status(&env, |status| status["web"]["origin"].is_string());
    check_reader(&env, status["web"]["origin"].as_str().unwrap());
    // Logical sessions as `sessions` lists them, and every session: #3
    // folds into #2 and #6 into #5, while the copy #4 has no recorded
    // provider relationship and stays its own root (docs/measures.md,
    // logical session).
    assert_eq!(status["store"]["sessions"], 6);
    assert_eq!(status["store"]["sessions_physical"], 8);

    // The status view counts the eight sessions FACTS.md lists, six
    // of them logical sessions, and the messages they count, 12 + 18 + 6 +
    // 11 + 13 + 10 + 6 + 4 = 80 (#7's abandoned branch of 2 is stored but off
    // the active path).
    let home = terminal.run(&env, &examples[2]);
    assert!(
        home.contains("Recent conversations")
            && home.contains("@1")
            && home.contains("status --details"),
        "{home}"
    );
    let orientation = terminal.run(&env, "polylogue --archive ./archive status --details");
    assert!(
        orientation
            .contains("6 sessions (8 counting subagents and resumes on their own) · 80 messages"),
        "{orientation}"
    );

    // Only session #5 is in the repository the morrow remote names and
    // started on or after 2026-10-05 (expected.json examples 5 and 26).
    let recent = terminal.run(&env, &examples[3]);
    assert_eq!(
        recent.lines().filter(|l| l.starts_with('@')).count(),
        1,
        "{recent}"
    );
    let review = terminal.run(&env, "polylogue --archive ./archive @1 read");
    assert!(review.contains("session:codex:01a20000-0005"), "{review}");
    assert!(recent.contains("Review parser"), "{recent}");

    // The word "chrono" occurs in the sessions of README wording (#8), Date
    // parsing (#2 and #4) and Date format edge cases (#7); the strongest
    // match is the README question that is only about chrono.
    let hits = terminal.run(&env, &examples[4]);
    assert_eq!(
        hits.lines().filter(|l| l.starts_with('@')).count(),
        4,
        "{hits}"
    );
    assert!(
        hits.lines()
            .any(|l| l.starts_with("@1 ") && l.contains("README wording")),
        "{hits}"
    );
    let hits = super::cli::query_rows(&env, &["--json", "chrono"]);
    let mut ids: Vec<_> = hits["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), 4);
    assert_eq!(
        ids[0],
        "session:claude-ai:0b9d4e6c-0008-4000-8000-000000000008"
    );
    ids.sort();
    for (id, prefix) in ids.iter().zip([
        "session:chatgpt:68f0a1b2",
        "session:claude-ai:0b9d4e6c",
        "session:claude-code:7f3a2c10-0002",
        "session:claude-code:7f3a2c10-0004",
    ]) {
        assert!(id.starts_with(prefix), "{id}");
    }
    // Row 1 is that README session, read in full.
    let read = terminal.run(&env, &examples[5]);
    assert!(read.starts_with("README wording\n"), "{read}");
    assert!(
        read.contains(
            "morrow parses human-written dates into chrono types and rejects ambiguous input."
        ),
        "{read}"
    );

    // The note lands on row 1 as the operator's decision.
    terminal.run(&env, &examples[6]);
    let sources = terminal.run(&env, &examples[7]);
    for origin in ["claude-code", "codex", "chatgpt", "claude-ai"] {
        assert!(sources.contains(origin), "{sources}");
    }
    // Beside the decision the tour recorded on session #2.
    let mut written: Vec<_> = super::cli::query_rows(&env, &["--json", "annotations"])["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row["kind"].as_str().unwrap().to_owned(),
                row["value"].as_str().unwrap().to_owned(),
                row["about"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    written.sort();
    assert_eq!(
        written,
        [
            (
                "decision".to_owned(),
                "Use chrono for date parsing.".to_owned(),
                "session:claude-code:7f3a2c10-0002-4000-8000-000000000002".to_owned()
            ),
            (
                "decision".to_owned(),
                "We reject ambiguous dates.".to_owned(),
                "session:claude-ai:0b9d4e6c-0008-4000-8000-000000000008".to_owned()
            ),
        ]
    );
}

/// The listener published by a normal daemon serves the same Morrow archive.
fn check_reader(env: &crate::Fixture, origin: &str) {
    use std::io::Write;
    use std::os::unix::net::UnixStream;
    let mut socket = UnixStream::connect(env.socket()).unwrap();
    let call = command_surface::RunnableRequest::new(
        "internal reader-url",
        serde_json::json!({}),
        "demo-reader",
    );
    writeln!(socket, "{}", super::cli::request_line(env, &call)).unwrap();
    let answer = super::cli::socket_answer(socket);
    // On loopback the peer check is the guard: the reader opens directly.
    let url = answer.value().unwrap()["url"].as_str().unwrap();
    assert_eq!(url, format!("{origin}/"));
    let host = origin.strip_prefix("http://").unwrap();
    let mut peer = std::net::TcpStream::connect(host).unwrap();
    write!(peer, "GET /api/v1/rows?selection=repo%3Amorrow%20since%3A2026-10-05 HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").unwrap();
    let mut response = String::new();
    peer.read_to_string(&mut response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200 "));
    assert!(head.contains("content-type: application/json"));
    let answer: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(answer["outcome"], "ok");
    let rows = answer["value"]["reply"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "codex:01a20000-0005-7000-8000-000000000005");
}
