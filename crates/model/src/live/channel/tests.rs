use super::*;

fn probe(hosted: bool, hooks: bool, permission_hook: bool, headless_resume: bool) -> Probe {
    Probe {
        harness: "claude-code".into(),
        hosted,
        hooks,
        permission_hook,
        headless_resume,
        subagent: false,
        settled: true,
        inbox: false,
        idle: None,
    }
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
        assert_eq!(channel(send, state, &observed), Ok(Channel::Hook));
        assert_eq!(channel(send, state, &hosted), Ok(Channel::Protocol));
        assert_eq!(
            channel(SessionAct::Answer, state, &observed),
            Ok(Channel::Hook)
        );
        assert_eq!(
            channel(SessionAct::Interrupt, state, &observed)
                .unwrap_err()
                .reason,
            "unsupported"
        );
        assert_eq!(
            channel(SessionAct::Interrupt, state, &hosted),
            Ok(Channel::Protocol)
        );
        assert_eq!(
            channel(SessionAct::Resume, state, &observed)
                .unwrap_err()
                .reason,
            "session_running"
        );
    }
    for state in [Ended, Stale] {
        assert_eq!(channel(send, state, &observed), Ok(Channel::Resume));
        assert_eq!(
            channel(SessionAct::Resume, state, &observed),
            Ok(Channel::Resume)
        );
        assert_eq!(
            channel(live_message, state, &observed).unwrap_err().reason,
            "session_not_live"
        );
        let refused = channel(send, state, &bare).unwrap_err();
        assert_eq!(refused.reason, "unsupported");
        assert!(refused.detail.contains("claude-code"));
    }
    assert_eq!(
        channel(SessionAct::Answer, Working, &bare)
            .unwrap_err()
            .reason,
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
            assert_eq!(refused.reason, "unsupported");
            assert_eq!(
                refused.detail,
                "the session is a subagent, which Polylogue cannot address on its own yet; act on its parent session"
            );
        }
    }
}

/// A message takes a running session's inbox when the harness says now that
/// the session is idle, or when the session has no hook; a session in a
/// turn, or whose state the harness does not say, takes its hook; a hosted
/// session its connection; no other act uses the inbox. A session whose
/// inbox was found runs whatever the archive's state says.
#[test]
fn a_message_takes_the_inbox_only_on_the_harnesss_own_word() {
    let with = |hooks: bool, hosted: bool, idle: Option<bool>| Probe {
        inbox: true,
        idle,
        ..probe(hosted, hooks, true, true)
    };
    let send = |p: &Probe| channel(SessionAct::Send { live: false }, LiveState::Working, p);
    assert_eq!(send(&with(true, false, Some(true))), Ok(Channel::Inbox));
    assert_eq!(send(&with(true, false, Some(false))), Ok(Channel::Hook));
    assert_eq!(send(&with(true, false, None)), Ok(Channel::Hook));
    assert_eq!(send(&with(false, false, None)), Ok(Channel::Inbox));
    assert_eq!(send(&with(true, true, Some(true))), Ok(Channel::Protocol));
    assert_eq!(
        channel(
            SessionAct::Notice,
            LiveState::Idle,
            &with(true, false, Some(true))
        ),
        Ok(Channel::Hook)
    );
    // The archive's lagging state says ended, but the harness's own record
    // says the session runs: it is never resumed.
    let lagging = |p: &Probe| channel(SessionAct::Send { live: false }, LiveState::Ended, p);
    assert_eq!(lagging(&with(true, false, Some(true))), Ok(Channel::Inbox));
    assert_eq!(lagging(&with(true, false, Some(false))), Ok(Channel::Hook));
    assert_eq!(
        lagging(&Probe {
            inbox: false,
            ..with(true, false, None)
        }),
        Ok(Channel::Resume)
    );
    assert!(matches!(
        channel(
            SessionAct::Resume,
            LiveState::Ended,
            &with(true, false, Some(true))
        ),
        Err(Refusal {
            reason: "session_running",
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
        let refused = channel(SessionAct::Notice, state, &observed).unwrap_err();
        assert_eq!(refused.reason, "session_not_live");
        assert_eq!(
            channel(SessionAct::Notice, state, &everything),
            Ok(Channel::Protocol)
        );
    }
    for state in [Working, Waiting, Idle, Unknown] {
        assert_eq!(
            channel(SessionAct::Notice, state, &observed),
            Ok(Channel::Hook)
        );
        assert_eq!(
            channel(SessionAct::Notice, state, &everything),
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
    assert_eq!(refused.reason, "unsupported");
    assert!(refused.detail.contains("chatgpt"));
}

/// The probe of a session Polylogue observes through the harness's
/// declarations, its hook installed: what the channel table's observed
/// rows show.
fn declared_probe(harness: &Harness, hosted: bool) -> Probe {
    Probe {
        harness: harness.name.to_owned(),
        hosted,
        hooks: !harness.mail_events.is_empty(),
        permission_hook: harness.permission_hook.is_some(),
        headless_resume: harness.headless_resume.is_some(),
        subagent: false,
        settled: true,
        inbox: false,
        idle: None,
    }
}

/// The channel table in `docs/live-sessions.md`: per harness, observed (its hook
/// installed) and hosted, the channel each act takes or why it is refused.
/// Generated from [`HARNESSES`] through [`channel`], so the docs cannot
/// differ from what the acts do.
fn channel_table() -> String {
    let cell = |answer: Result<Channel, Refusal>| match answer {
        Ok(channel) => channel.as_str().to_owned(),
        Err(refusal) => format!("refused: {}", refusal.reason),
    };
    let mut out = String::from(
        "| Harness | Session | send, running | send, ended | notice | answer | interrupt | resume, ended | context events |\n\
         |---|---|---|---|---|---|---|---|---|\n",
    );
    for harness in HARNESSES {
        let mut modes = vec![("observed".to_owned(), false)];
        if let Some(protocol) = harness.host {
            modes.push((format!("hosted ({})", protocol.as_str()), true));
        }
        for (mode, hosted) in modes {
            let probe = declared_probe(harness, hosted);
            let events = harness
                .mail_events
                .iter()
                .map(|e| format!("`{e}`"))
                .chain(harness.permission_hook.map(|e| format!("`{e}` (answers)")))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                harness.name,
                mode,
                cell(channel(
                    SessionAct::Send { live: false },
                    LiveState::Working,
                    &probe
                )),
                cell(channel(
                    SessionAct::Send { live: false },
                    LiveState::Ended,
                    &probe
                )),
                cell(channel(SessionAct::Notice, LiveState::Working, &probe)),
                cell(channel(SessionAct::Answer, LiveState::Waiting, &probe)),
                cell(channel(SessionAct::Interrupt, LiveState::Working, &probe)),
                cell(channel(SessionAct::Resume, LiveState::Ended, &probe)),
                events,
            ));
        }
    }
    out
}

/// The docs' channel table is the table generated from the declarations.
#[test]
fn the_docs_channel_table_equals_the_declarations() {
    let docs = include_str!("../../../../../docs/live-sessions.md");
    let start = "<!-- channel table: generated from the harness declarations by a test -->\n";
    let end = "<!-- end of channel table -->";
    let from = docs.find(start).expect("the docs carry the channel table") + start.len();
    let to = from + docs[from..].find(end).expect("the table's end marker");
    assert_eq!(&docs[from..to], channel_table());
    // Every declared harness has a row, hosted rows for each protocol.
    for harness in HARNESSES {
        assert!(channel_table().contains(&format!("| {} | observed |", harness.name)));
    }
    assert!(channel_table().contains("| codex | hosted (codex_app_server) | protocol |"));
}

/// A session whose live state is not settled may be running whatever its
/// state reads: a message takes the running session's channel where one is
/// known, is refused `session_unsettled` where none is, and nothing resumes
/// it; settled, the same session is resumed.
#[test]
fn an_unsettled_session_is_never_resumed() {
    use LiveState::*;
    let unsettled = |p: Probe| Probe {
        settled: false,
        ..p
    };
    let observed = unsettled(probe(false, true, true, true));
    let hosted = unsettled(probe(true, false, false, true));
    let no_hooks = unsettled(probe(false, false, false, true));
    for state in [Ended, Stale] {
        for live in [false, true] {
            let send = SessionAct::Send { live };
            assert_eq!(channel(send, state, &observed), Ok(Channel::Hook));
            assert_eq!(channel(send, state, &hosted), Ok(Channel::Protocol));
            assert_eq!(
                channel(send, state, &no_hooks).unwrap_err().reason,
                "session_unsettled"
            );
        }
        assert_eq!(
            channel(SessionAct::Resume, state, &observed)
                .unwrap_err()
                .reason,
            "session_unsettled"
        );
        assert!(!resumable(state, false));
        assert!(resumable(state, true));
        let settled = Probe {
            settled: true,
            ..no_hooks.clone()
        };
        assert_eq!(
            channel(SessionAct::Send { live: false }, state, &settled),
            Ok(Channel::Resume)
        );
    }
}

/// A session Polylogue hosts runs while its connection is open, whatever
/// its settled live state reads: a message goes over the connection and
/// nothing resumes it headlessly (live-sessions.md, control channels).
#[test]
fn a_hosted_session_is_never_resumed_whatever_its_state_reads() {
    for harness in HARNESSES.iter().filter(|harness| harness.host.is_some()) {
        let mut probe = declared_probe(harness, true);
        probe.hooks = false;
        for state in [LiveState::Ended, LiveState::Stale] {
            assert_eq!(
                channel(SessionAct::Send { live: false }, state, &probe),
                Ok(Channel::Protocol),
                "{} {state:?}",
                harness.name
            );
            assert_eq!(
                channel(SessionAct::Resume, state, &probe).map_err(|refusal| refusal.reason),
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
