use super::*;
use std::collections::BTreeMap;
use std::ffi::OsString;

/// A Claude Code registry with this test process as the harness process
/// running `s1`, and the host that checks records against this process.
struct Fixture {
    dir: tempfile::TempDir,
    me: ProcessIdentity,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("sessions")).unwrap();
        let me = crate::live_events::live_identity(std::process::id()).unwrap();
        Self { dir, me }
    }

    fn registry(&self) -> std::path::PathBuf {
        self.dir.path().join("sessions")
    }

    /// The harness's record of this process running `session`.
    fn runs(&self, session: &str) {
        std::fs::write(
            self.registry().join(format!("{}.json", self.me.pid)),
            serde_json::json!({"pid": self.me.pid, "sessionId": session,
                "procStart": self.me.start.to_string(), "updatedAt": 2_000})
            .to_string(),
        )
        .unwrap();
    }

    fn decide(
        &self,
        caller: &CallerEvidence,
        via: command_surface::Via,
        root_of: &dyn Fn(&SessionId) -> Option<ProcessIdentity>,
    ) -> Wake {
        let identity = |pid: u32| crate::live_events::live_identity(pid);
        let host = crate::inbox::Host {
            identity: &identity,
            booted_ms: Some(1_000),
            uid: rustix::process::geteuid().as_raw(),
            socket_dirs: Vec::new(),
            deadline: std::time::Duration::from_secs(1),
        };
        let authorship: Authorship = command_surface::author_of(caller, via, None).into();
        decide(
            caller,
            None,
            &authorship,
            &Checks {
                registry: &self.registry(),
                host: &host,
                root_of,
            },
        )
    }
}

fn variables(pairs: &[(&str, &str)]) -> BTreeMap<String, OsString> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), OsString::from(value)))
        .collect()
}

fn no_roots(_: &SessionId) -> Option<ProcessIdentity> {
    None
}

/// A tool call of a live agent session: the calling process descends from
/// the harness process, whose own registry record names the session.
#[test]
fn a_real_agent_sessions_tool_call_may_wake() {
    let f = Fixture::new();
    f.runs("s1");
    let harness = command_surface::Harness::new("claude-code").unwrap();
    let caller = command_surface::select(
        &variables(&[("CLAUDECODE", "1"), ("CLAUDE_CODE_SESSION_ID", "s1")]),
        &[(f.me.pid, harness)],
        false,
        Some("run-p1-i2.scope".into()),
    );
    assert_eq!(
        f.decide(&caller, command_surface::Via::Cli, &no_roots),
        Wake::Agent("claude-code:s1".into())
    );
    // The same harness process claiming another of its sessions is refused:
    // its record names `s1`.
    let other = command_surface::select(
        &variables(&[("CLAUDECODE", "1"), ("CLAUDE_CODE_SESSION_ID", "s2")]),
        &[(
            f.me.pid,
            command_surface::Harness::new("claude-code").unwrap(),
        )],
        false,
        None,
    );
    assert!(matches!(
        f.decide(&other, command_surface::Via::Mcp, &no_roots),
        Wake::Refused(why) if why.contains("not recorded by its harness as running claude-code:s2")
    ));
}

/// A harness variable alone is a claim: with no harness process among the
/// caller's ancestors, or with an ancestor that is only a script's shell
/// that set the variable for its child (a shell the remote gateway runs),
/// nothing establishes the session.
#[test]
fn a_harness_variable_alone_may_not_wake() {
    let f = Fixture::new();
    f.runs("s1");
    let claimed = variables(&[("CLAUDE_CODE_SESSION_ID", "s1")]);
    let bare = command_surface::select(&claimed, &[], false, Some("gateway.service".into()));
    assert!(matches!(
        f.decide(&bare, command_surface::Via::Cli, &no_roots),
        Wake::Refused(why) if why.contains("a harness variable alone is a claim")
    ));
    // The shell that set the variable reads as a harness ancestor, since
    // its own environment lacks it; no record of the harness names it.
    let shell = 4_000_001;
    let table = |pid: u32| {
        (pid == shell).then(|| command_surface::Process {
            executable: Some("/bin/sh".into()),
            arguments: None,
            environment: Some(BTreeMap::new()),
            parent: Some(1),
        })
    };
    let ancestors = command_surface::harness_chain(shell, &claimed, table);
    assert_eq!(ancestors.len(), 1);
    let spoofed = command_surface::select(&claimed, &ancestors, false, None);
    assert!(matches!(
        f.decide(&spoofed, command_surface::Via::Cli, &no_roots),
        Wake::Refused(why) if why.contains(&format!("harness process {shell}"))
    ));
}

/// The operator is a terminal in a login session's or an application's
/// scope; a terminal a service's process opened (a script, or a shell the
/// remote gateway runs, under a pseudo-terminal) is not.
#[test]
fn a_terminal_in_a_service_is_not_the_operator() {
    let f = Fixture::new();
    let terminal = |unit: Option<&str>| CallerEvidence {
        controlling_terminal: true,
        process_identified: true,
        unit: unit.map(str::to_owned),
        ..CallerEvidence::default()
    };
    assert_eq!(
        f.decide(
            &terminal(Some("kitty-8340-0.scope")),
            command_surface::Via::Cli,
            &no_roots
        ),
        Wake::Operator
    );
    for unit in [Some("sinnix-agent-gateway.service"), None] {
        assert!(matches!(
            f.decide(&terminal(unit), command_surface::Via::Cli, &no_roots),
            Wake::Refused(_)
        ));
    }
}

/// HTTP, the extension and an unidentified MCP caller may not wake, nor a
/// script with no terminal.
#[test]
fn remote_and_unidentified_callers_may_not_wake() {
    let f = Fixture::new();
    let person = CallerEvidence {
        controlling_terminal: true,
        process_identified: true,
        unit: Some("kitty-1-0.scope".into()),
        ..CallerEvidence::default()
    };
    for via in [command_surface::Via::Web, command_surface::Via::Extension] {
        assert!(matches!(
            f.decide(&person, via, &no_roots),
            Wake::Refused(_)
        ));
    }
    let gateway = CallerEvidence {
        process_identified: true,
        unit: Some("sinnix-agent-gateway.service".into()),
        ..CallerEvidence::default()
    };
    for via in [command_surface::Via::Mcp, command_surface::Via::Cli] {
        assert!(matches!(
            f.decide(&gateway, via, &no_roots),
            Wake::Refused(_)
        ));
    }
}

/// For a harness with no per-process registry, the process the session's
/// recorded hook events name is the harness's record of it.
#[test]
fn a_codex_session_is_named_by_its_recorded_root() {
    let f = Fixture::new();
    let caller = command_surface::select(
        &variables(&[("CODEX_THREAD_ID", "t1")]),
        &[(f.me.pid, command_surface::Harness::new("codex").unwrap())],
        false,
        None,
    );
    let me = f.me.clone();
    let rooted = move |session: &SessionId| (session.to_string() == "codex:t1").then(|| me.clone());
    assert_eq!(
        f.decide(&caller, command_surface::Via::Mcp, &rooted),
        Wake::Agent("codex:t1".into())
    );
    assert!(matches!(
        f.decide(&caller, command_surface::Via::Mcp, &no_roots),
        Wake::Refused(_)
    ));
}
