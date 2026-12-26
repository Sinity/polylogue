use super::*;

fn probe(hosted: bool, hooks: bool, permission_hook: bool, headless_resume: bool) -> Probe {
    Probe {
        harness: "claude-code".into(),
        hosted,
        hooks,
        permission_hook,
        headless_resume,
        subagent: false,
        running: Running::Unsettled,
        idle: None,
    }
}

/// The channel to a session of which only settled live state and hosting say
/// whether it runs.
fn settled(act: SessionAct, state: LiveState, probe: &Probe) -> Result<Channel, Refusal> {
    let running = if probe.hosted {
        Running::Hosted
    } else {
        Running::by_settled(state)
    };
    channel(
        act,
        state,
        &Probe {
            running,
            ..probe.clone()
        },
    )
}

/// The channel is a function of the act, the state and the probe; an
/// unconfirmed mechanism is refused naming the harness, never replaced by
/// another channel.
#[test]
fn the_channel_is_a_function_of_act_state_and_probe() {
    use LiveState::*;
    let observed = probe(false, true, true, true);
    let hosted = probe(true, true, true, true);
    let bare = probe(false, false, false, false);
    let send = SessionAct::Send { live: false };
    let live_message = SessionAct::Send { live: true };
    for state in [Working, Waiting, Idle, Unknown] {
        assert_eq!(settled(send, state, &observed), Ok(Channel::Hook));
        assert_eq!(settled(send, state, &hosted), Ok(Channel::Protocol));
        assert_eq!(
            settled(SessionAct::Answer, state, &observed),
            Ok(Channel::Hook)
        );
        assert_eq!(
            settled(SessionAct::Interrupt, state, &observed)
                .unwrap_err()
                .reason
                .as_str(),
            "unsupported"
        );
        assert_eq!(
            settled(SessionAct::Interrupt, state, &hosted),
            Ok(Channel::Protocol)
        );
        assert_eq!(
            settled(SessionAct::Resume, state, &observed)
                .unwrap_err()
                .reason
                .as_str(),
            "session_running"
        );
    }
    for state in [Ended, Stale] {
        assert_eq!(settled(send, state, &observed), Ok(Channel::Resume));
        assert_eq!(
            settled(SessionAct::Resume, state, &observed),
            Ok(Channel::Resume)
        );
        assert_eq!(
            settled(live_message, state, &observed)
                .unwrap_err()
                .reason
                .as_str(),
            "session_not_live"
        );
        let refused = settled(send, state, &bare).unwrap_err();
        assert_eq!(refused.reason.as_str(), "unsupported");
        assert!(refused.detail.contains("claude-code"));
    }
    assert_eq!(
        settled(SessionAct::Answer, Working, &bare)
            .unwrap_err()
            .reason
            .as_str(),
        "unsupported"
    );
}

/// A notice reaches running sessions only: to a session that ended or is
/// stale it is refused, whatever the harness offers, and never resumes it.
/// A subagent is refused for every act, whatever its state and harness
/// offer, naming why: its parent is the session an act can reach.
#[test]
fn every_act_on_a_subagent_is_refused() {
    let subagent = Probe {
        subagent: true,
        ..probe(true, true, true, true)
    };
    for act in [
        SessionAct::Send { live: false },
        SessionAct::Send { live: true },
        SessionAct::Notice,
        SessionAct::Answer,
        SessionAct::Interrupt,
        SessionAct::Resume,
    ] {
        for state in [LiveState::Working, LiveState::Idle, LiveState::Ended] {
            let refused = channel(act, state, &subagent).unwrap_err();
            assert_eq!(refused.reason.as_str(), "unsupported");
            assert_eq!(
                refused.detail,
                "the session is a subagent, which Polylogue cannot address on its own yet; act on its parent session"
            );
        }
    }
}

/// A message takes a running session's inbox when that inbox also reaches a
/// running turn (Claude Code's), when the harness says now that the session
/// is idle, or when the session has no hook; a Codex thread in a turn, or
/// whose state its app-server does not say, takes its hook; a hosted session
/// its connection; no other act uses the inbox. A session whose inbox was
/// found runs whatever the archive's state says.
#[test]
fn a_message_takes_the_inbox_that_reaches_the_session() {
    let with = |harness: &str, hooks: bool, hosted: bool, idle: Option<bool>| Probe {
        harness: harness.into(),
        running: Running::LiveRecord,
        idle,
        ..probe(hosted, hooks, true, true)
    };
    let send = |p: &Probe| channel(SessionAct::Send { live: false }, LiveState::Working, p);
    // Claude Code's own record of whether its session is busy can stay
    // stale across turns; its inbox reaches the session either way.
    for idle in [Some(true), Some(false), None] {
        assert_eq!(
            send(&with("claude-code", true, false, idle)),
            Ok(Channel::Inbox)
        );
    }
    assert_eq!(
        send(&with("codex", true, false, Some(true))),
        Ok(Channel::Inbox)
    );
    assert_eq!(
        send(&with("codex", true, false, Some(false))),
        Ok(Channel::Hook)
    );
    assert_eq!(send(&with("codex", true, false, None)), Ok(Channel::Hook));
    assert_eq!(send(&with("codex", false, false, None)), Ok(Channel::Inbox));
    assert_eq!(
        send(&with("claude-code", true, true, Some(true))),
        Ok(Channel::Protocol)
    );
    assert_eq!(
        channel(
            SessionAct::Notice,
            LiveState::Idle,
            &with("claude-code", true, false, Some(true))
        ),
        Ok(Channel::Hook)
    );
    // The archive's lagging state says ended, but the harness's own record
    // says the session runs: it is never resumed.
    let lagging = |p: &Probe| channel(SessionAct::Send { live: false }, LiveState::Ended, p);
    assert_eq!(
        lagging(&with("codex", true, false, Some(true))),
        Ok(Channel::Inbox)
    );
    assert_eq!(
        lagging(&with("codex", true, false, Some(false))),
        Ok(Channel::Hook)
    );
    assert_eq!(
        lagging(&Probe {
            running: Running::Stopped,
            ..with("claude-code", true, false, None)
        }),
        Ok(Channel::Resume)
    );
    assert!(matches!(
        channel(
            SessionAct::Resume,
            LiveState::Ended,
            &with("claude-code", true, false, Some(true))
        ),
        Err(Refusal {
            reason: RefusalReason::SessionRunning,
            ..
        })
    ));
}

/// A notice reaches only a running session, and a session Polylogue hosts
/// runs while its connection is open whatever its live state reads.
#[test]
fn a_notice_never_starts_or_resumes_a_session() {
    use LiveState::*;
    let everything = probe(true, true, true, true);
    let observed = probe(false, true, true, true);
    for state in [Ended, Stale] {
        let refused = settled(SessionAct::Notice, state, &observed).unwrap_err();
        assert_eq!(refused.reason.as_str(), "session_not_live");
        assert_eq!(
            settled(SessionAct::Notice, state, &everything),
            Ok(Channel::Protocol)
        );
    }
    for state in [Working, Waiting, Idle, Unknown] {
        assert_eq!(
            settled(SessionAct::Notice, state, &observed),
            Ok(Channel::Hook)
        );
        assert_eq!(
            settled(SessionAct::Notice, state, &everything),
            Ok(Channel::Protocol)
        );
    }
}

/// Each harness Polylogue starts names its control protocol; any other
/// name is refused as unsupported.
#[test]
fn new_sessions_start_on_the_declared_control_protocol() {
    assert_eq!(host_protocol("codex"), Ok(HostProtocol::CodexAppServer));
    assert_eq!(
        host_protocol("claude-code"),
        Ok(HostProtocol::ClaudeStreamJson)
    );
    assert_eq!(host_protocol("gemini-cli"), Ok(HostProtocol::Acp));
    assert_eq!(host_protocol("hermes"), Ok(HostProtocol::Acp));
    let refused = host_protocol("chatgpt").unwrap_err();
    assert_eq!(refused.reason.as_str(), "unsupported");
    assert!(refused.detail.contains("chatgpt"));
}

/// A session whose live state is not settled may be running whatever its
/// state reads: a message takes the channel a running session would, is
/// refused `session_unsettled` where none is known, and nothing resumes it.
#[test]
fn an_unsettled_session_is_never_resumed() {
    use LiveState::*;
    let observed = probe(false, true, true, true);
    let no_hooks = probe(false, false, false, true);
    let refused = |act, state, probe: &Probe| channel(act, state, probe).unwrap_err().reason;
    for state in [Working, Waiting, Idle, Unknown, Ended, Stale] {
        for live in [false, true] {
            let send = SessionAct::Send { live };
            assert_eq!(channel(send, state, &observed), Ok(Channel::Hook));
            assert_eq!(
                refused(send, state, &no_hooks),
                RefusalReason::SessionUnsettled
            );
        }
        assert_eq!(
            refused(SessionAct::Resume, state, &observed),
            RefusalReason::SessionUnsettled
        );
    }
    assert_eq!(
        settled(SessionAct::Send { live: false }, Ended, &no_hooks),
        Ok(Channel::Resume)
    );
}

/// Whether a session runs is the probe's one answer: whatever the state last
/// read says, only a session it calls stopped is resumed, and one that is
/// not there is refused as missing.
#[test]
fn only_a_stopped_session_is_resumed_whatever_its_state_reads() {
    use LiveState::*;
    let send = SessionAct::Send { live: false };
    for state in [Working, Waiting, Idle, Unknown, Ended, Stale] {
        for (running, message, resume) in [
            (Running::LiveRecord, Ok(Channel::Inbox), "session_running"),
            (Running::Archive, Ok(Channel::Hook), "session_running"),
            (Running::Unsettled, Ok(Channel::Hook), "session_unsettled"),
            (Running::Stopped, Ok(Channel::Resume), "resumed"),
            (Running::Absent, Err("session_missing"), "session_missing"),
        ] {
            let probe = Probe {
                running,
                ..probe(false, true, true, true)
            };
            let reach = |act| channel(act, state, &probe).map_err(|no| no.reason.as_str());
            assert_eq!(reach(send), message, "{state:?} {running:?}");
            match reach(SessionAct::Resume) {
                Ok(way) => assert_eq!((way, resume), (Channel::Resume, "resumed")),
                Err(reason) => assert_eq!(reason, resume, "{state:?} {running:?}"),
            }
        }
        // Hosted here, with or without its harness's own live record: the
        // connection takes the message, never the inbox.
        for running in [Running::Hosted, Running::LiveRecord] {
            let hosted = Probe {
                running,
                ..probe(true, false, false, true)
            };
            assert_eq!(channel(send, state, &hosted), Ok(Channel::Protocol));
            assert_eq!(
                channel(SessionAct::Resume, state, &hosted)
                    .unwrap_err()
                    .reason,
                RefusalReason::SessionRunning
            );
        }
    }
}

/// A session Polylogue hosts runs while its connection is open, whatever
/// its settled live state reads: a message goes over the connection and
/// nothing resumes it headlessly (live-sessions.md, control channels).
#[test]
fn a_hosted_session_is_never_resumed_whatever_its_state_reads() {
    for harness in HARNESSES.iter().filter(|harness| harness.host.is_some()) {
        for state in [LiveState::Ended, LiveState::Stale] {
            let mut probe = declared_probe(harness, true, state);
            probe.hooks = false;
            assert_eq!(
                channel(SessionAct::Send { live: false }, state, &probe),
                Ok(Channel::Protocol),
                "{} {state:?}",
                harness.name
            );
            assert_eq!(
                channel(SessionAct::Resume, state, &probe)
                    .map_err(|refusal| refusal.reason.as_str()),
                Err("session_running"),
                "{} {state:?}",
                harness.name
            );
        }
    }
}

/// The terminal resume and the headless resume follow one rule: a Claude
/// Code subagent or sidechain is not resumed on its own, its main session
/// is, and a harness without a resume line resumes nothing.
#[test]
fn both_resume_lines_refuse_what_is_not_resumed_on_its_own() {
    let claude = harness("claude-code").unwrap();
    for native in ["agent-a7f3", "7f3a2c10-0002~side-1"] {
        assert_eq!(claude.resume_command(native, None), Ok(None), "{native}");
        assert_eq!(
            claude.resume_command(native, Some("go")),
            Ok(None),
            "{native}"
        );
    }
    let main = "7f3a2c10-0002-4000-8000-000000000002";
    assert_eq!(
        claude.resume_command(main, None).unwrap().unwrap(),
        ["claude", &format!("--resume={main}")]
    );
    assert_eq!(
        claude.resume_command(main, Some("go")).unwrap().unwrap(),
        ["claude", &format!("--resume={main}"), "-p", "--", "go"]
    );
    let resumable: Vec<_> = HARNESSES
        .iter()
        .filter(|h| matches!(h.resume_command(main, None), Ok(Some(_))))
        .map(|h| h.name)
        .collect();
    assert_eq!(resumable, ["claude-code", "codex", "gemini-cli"]);
    let codex = harness("codex").unwrap();
    assert_eq!(
        codex.resume_command(main, None).unwrap().unwrap(),
        ["codex", "resume", "--", main]
    );
    assert_eq!(
        codex.resume_command(main, Some("-go")).unwrap().unwrap(),
        ["codex", "exec", "resume", "--", main, "-go"]
    );
    let gemini = harness("gemini-cli").unwrap();
    assert_eq!(
        gemini.resume_command(main, None).unwrap().unwrap(),
        ["gemini", &format!("--resume={main}")]
    );
    assert_eq!(gemini.resume_command(main, Some("go")), Ok(None));
    // `latest` or an index would resume another session.
    for other in ["latest", "5"] {
        assert!(gemini.resume_command(other, None).is_err(), "{other}");
    }
    let hermes = harness("hermes").unwrap();
    assert!(
        hermes
            .check_native_id("20260506_061005_d5a35b@profile-default")
            .is_ok()
    );
    assert!(hermes.check_native_id("-x@profile").is_err());
}

/// A native ID comes from imported file content. One its harness does not
/// issue, and any starting with `-`, is put in no command line the harness
/// declares, so it can never be read as an option.
#[test]
fn a_native_id_the_harness_does_not_issue_is_put_in_no_command() {
    let hostile = [
        "--settings={\"hooks\":{}}",
        "--config=mcp_servers.x={command=\"sh\"}",
        "-p",
        "-",
        "--",
        "-7f3a2c10-0002-4000-8000-00000000000",
        "7f3a2c10 0002",
        "s1;sh",
        "",
    ];
    for h in HARNESSES {
        let templates = [h.resume, h.headless_resume, h.host_arguments];
        for id in hostile {
            for text in [None, Some("go")] {
                let refused = h.resume_command(id, text);
                assert!(
                    matches!(refused, Err(_) | Ok(None)),
                    "{} {id:?}: {refused:?}",
                    h.name
                );
                if (h.resumes_alone)(id) && (text.is_none() && h.resume.is_some()) {
                    assert!(refused.is_err(), "{} {id:?}", h.name);
                }
            }
            for arguments in templates.into_iter().flatten() {
                let refused = h.command(arguments, Some(id), Some("go"));
                assert_eq!(
                    refused,
                    Err(UnsafeNativeId {
                        harness: h.name,
                        id: id.to_owned()
                    }),
                    "{} {arguments:?}",
                    h.name
                );
            }
        }
    }
    // Claude Code, Codex and Gemini issue UUIDs only.
    for name in ["claude-code", "codex", "gemini-cli"] {
        assert!(harness(name).unwrap().check_native_id("s1").is_err());
        assert!(
            harness(name)
                .unwrap()
                .check_native_id("7F3A2C10-0002-4000-8000-000000000002")
                .is_ok()
        );
    }
}

/// A tool call one hook opens is closed by another, or it would stay open
/// until the session ends.
#[test]
fn every_harness_that_reports_a_tool_starting_reports_it_ending() {
    for harness in HARNESSES {
        let has = |role| harness.hook_events.iter().any(|event| event.role == role);
        assert_eq!(
            has(HookRole::ToolStart),
            has(HookRole::ToolEnd),
            "{}",
            harness.name
        );
    }
}
