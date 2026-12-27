use super::*;
use serde_json::json;

#[test]
fn cli_read_shows_hook_error_events_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let project = home.join(".claude/projects/-hooks");
    std::fs::create_dir_all(&project).unwrap();
    let source = project.join("hooks.jsonl");
    let summary = json!({"type":"system", "subtype":"stop_hook_summary", "uuid":"h1",
        "sessionId":"hooks", "hookErrors":["synthetic CLI hook failure"],
        "hookAdditionalContext":[], "preventedContinuation":true, "stopReason":"check blocked"});
    let original = format!("{summary}\n");
    std::fs::write(&source, &original).unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    // The daemon has caught up: the pass that stored the summary has also
    // derived from it.
    let id = polylogue_model::SessionId::parse("claude-code:hooks").unwrap();
    let stored =
        polylogue_store::ReadPool::observe(&polylogue_store::paths::HomePaths::of(&archive))
            .unwrap()
            .reader()
            .unwrap()
            .events(&id)
            .unwrap();
    assert!(
        stored.iter().any(|event| event.data == summary),
        "{stored:?}"
    );
    for format in ["terminal", "markdown", "html", "json"] {
        let items = hook_items(&env, format, "10000");
        assert!(
            items.iter().any(|item| match &item.kind {
                polylogue_model::read::ItemKind::Other { data, .. } =>
                    data["event"]["data"] == summary,
                _ => false,
            }),
            "{format}: hook event must keep its recorded fields: {items:?}"
        );
    }
    let items = hook_items(&env, "json", "1000");
    assert!(
        items.iter().any(|item| match &item.kind {
            polylogue_model::read::ItemKind::Other { data, .. } => data["event"]["data"] == summary,
            _ => false,
        }),
        "paged hook event lost source data: {items:?}"
    );
    assert_eq!(std::fs::read_to_string(source).unwrap(), original);
}

#[test]
fn hook_setup_cli_refuses_malformed_settings_without_replacing_them() {
    for original in [
        "null",
        r#"{"hooks":[]}"#,
        r#"{"hooks":{},"hooks":{"Stop":[]}}"#,
    ] {
        for remove in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("settings.json");
            std::fs::write(&path, original).unwrap();
            use std::os::unix::fs::PermissionsExt;
            let tools = dir.path().join("tools");
            std::fs::create_dir(&tools).unwrap();
            let probe = tools.join("claude");
            std::fs::write(
                &probe,
                "#!/bin/sh\n: > \"$HOOK_PROBE_MARKER\"\nprintf '2.1.316\\n'\n",
            )
            .unwrap();
            std::fs::set_permissions(&probe, std::fs::Permissions::from_mode(0o700)).unwrap();
            let marker = dir.path().join("probed");
            let mut command = crate::command(dir.path());
            command.args([
                "--json",
                "install",
                "claude-code",
                "--settings",
                path.to_str().unwrap(),
            ]);
            if remove {
                command.arg("--remove");
            }
            let out = command
                .env("PATH", &tools)
                .env("HOOK_PROBE_MARKER", &marker)
                .output()
                .unwrap();
            assert!(!marker.exists(), "malformed settings invoked the harness");
            assert_eq!(out.status.code(), Some(4), "{out:?}");
            assert_eq!(json(&out)["error"]["kind"], "io", "{out:?}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        }
    }
}

fn hook_items(
    fixture: &crate::Fixture,
    format: &str,
    budget: &str,
) -> Vec<polylogue_model::read::ReadItem> {
    let arguments: Vec<String> = [
        "--json",
        "session:claude-code:hooks",
        "read",
        "--format",
        format,
        "--budget",
        budget,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let output = cli(
        fixture,
        &arguments.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    assert!(output.status.success(), "{output:?}");
    let mut page = read_page(json(&output));
    let mut items = Items::default();
    let mut seen = std::collections::BTreeSet::new();
    loop {
        assert!(
            !page.document.items.is_empty(),
            "hook read made no progress"
        );
        items.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            break;
        };
        assert!(
            seen.insert(serde_json::to_string(&next.request).unwrap()),
            "repeated continuation"
        );
        page = followed_page(fixture, &next);
    }
    items.finish()
}

#[test]
fn transcript_shows_the_matching_submitted_paste_and_its_spool_bytes() {
    for hooks_first in [true, false] {
        check_submitted_paste(hooks_first);
    }
}

fn check_submitted_paste(hooks_first: bool) {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let state = command(&env)
        .get_envs()
        .find_map(|(key, value)| {
            (key == "XDG_STATE_HOME").then(|| std::path::PathBuf::from(value.unwrap()))
        })
        .unwrap();
    let spool = state.join("polylogue/hooks");
    let project = dir.path().join("home/.claude/projects/-hooks");
    std::fs::create_dir_all(&spool).unwrap();
    std::fs::create_dir_all(&project).unwrap();
    let line = r#"{"event_id":"submit","event":"UserPromptSubmit","provider":"claude-code","session_id":"hooks","payload":{"prompt_id":"p1","prompt":"Read these pasted words"}}"#;
    let other = r#"{"event_id":"other","event":"UserPromptSubmit","provider":"claude-code","session_id":"hooks","payload":{"prompt_id":"p2","prompt":"unrelated"}}"#;
    let compact = r#"{"event_id":"before","event":"PreCompact","at_ns":"1767225601000000000","provider":"claude-code","session_id":"hooks","payload":{"trigger":"auto","custom_instructions":"keep the result"}}"#;
    let user = json!({"type":"user","uuid":"u1","sessionId":"hooks","promptId":"p1","timestamp":"2026-01-01T00:00:00Z",
        "message":{"role":"user","content":"Read [Pasted text #1 +2 lines]"}});
    let boundary = json!({"type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"hooks","logicalParentUuid":"u1","timestamp":"2026-01-01T00:00:02Z","compactMetadata":{"trigger":"auto","preTokens":100}});
    let summary = json!({"type":"user","uuid":"summary","parentUuid":"boundary","sessionId":"hooks","isCompactSummary":true,"timestamp":"2026-01-01T00:00:03Z","message":{"role":"user","content":"Summary of the prompt."}});
    let write = |hooks: bool| {
        if hooks {
            std::fs::write(
                spool.join("synthetic.ndjson"),
                format!("{line}\n{other}\n{compact}\n"),
            )
            .unwrap();
        } else {
            std::fs::write(
                project.join("hooks.jsonl"),
                format!("{user}\n{boundary}\n{summary}\n"),
            )
            .unwrap();
        }
    };
    write(hooks_first);
    let captured = cli(&env, &["daemon", "--until-idle"]);
    assert!(captured.status.success(), "{captured:?}");
    write(!hooks_first);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let items = hook_items(&env, "json", "10000");
    use polylogue_model::read::{Card, ItemKind};
    let cards: Vec<_> = items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Card { card } => match card.as_ref() {
                Card::Fields { figures, .. } if figures.iter().any(|f| f.name == "prompt") => {
                    Some(figures)
                }
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(cards.len(), 1, "{items:?}");
    let field = |name: &str| match &cards[0].iter().find(|f| f.name == name).unwrap().value {
        polylogue_model::read::ValueState::Value { value } => value,
        other => panic!("missing {name}: {other:?}"),
    };
    assert_eq!(field("prompt"), "Read these pasted words");
    assert_eq!(field("sources")[0]["source_start"], 0);
    assert_eq!(field("sources")[0]["source_end"], line.len());
    assert!(field("hook").as_str().unwrap().starts_with("event:"));
    let evidence: Vec<_> = items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Other { type_name, data } if type_name == "hook_pre_compact" => Some(data),
            _ => None,
        })
        .collect();
    assert_eq!(evidence.len(), 1, "{items:?}");
    assert_eq!(
        evidence[0]["event"]["data"]["custom_instructions"],
        "keep the result"
    );
    assert_eq!(
        evidence[0]["identity"]["sources"][0]["source_start"],
        line.len() + other.len() + 2
    );
    // The transcript anchors the boundary directly after u1. The
    // unanchored hook sorts by its time, before the summary.
    let before = items
        .iter()
        .position(|item| {
            matches!(&item.kind,
        ItemKind::Other {type_name, ..} if type_name == "hook_pre_compact")
        })
        .unwrap();
    assert!(matches!(
        &items[before - 1].kind,
        ItemKind::Indicator {
            indicator: polylogue_model::read::IndicatorKind::Compacted,
            ..
        }
    ));
    assert_eq!(
        items[before + 1].source.reference,
        "message:claude-code:summary"
    );
}

#[test]
fn unrelated_directives_do_not_fail_a_daemon_pass() {
    let dir = tempfile::tempdir().unwrap();
    let env = crate::Fixture::under(dir.path());
    let project = dir.path().join("home/.claude/projects/-sample");
    std::fs::create_dir_all(&project).unwrap();
    let message = json!({"type":"assistant","uuid":"a","sessionId":"sample",
        "message":{"role":"assistant","content":[{"type":"text","text":":: Processing package changes...\n:::writing{id=42}\n::browser-complete{title=\"ok\"}"}]}});
    std::fs::write(project.join("sample.jsonl"), format!("{message}\n")).unwrap();
    let out = cli(&env, &["daemon", "--until-idle"]);
    assert!(out.status.success(), "{out:?}");
}
