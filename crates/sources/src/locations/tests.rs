use super::*;

const S: &str = "5f0c1d2e-0000-4000-8000-00000000000a";

/// `(tool, kind, session)` as the stored row spells them.
fn row(origin: &str, path: &str) -> Option<(&'static str, &'static str, Option<String>)> {
    side_file(origin, path).map(|side| {
        (
            side.tool,
            side.kind.as_str(),
            side.session.map(|id| id.to_string()),
        )
    })
}

fn linked(
    tool: &'static str,
    kind: &'static str,
    session: &str,
) -> Option<(&'static str, &'static str, Option<String>)> {
    Some((tool, kind, Some(session.to_owned())))
}

fn unlinked(
    tool: &'static str,
    kind: &'static str,
) -> Option<(&'static str, &'static str, Option<String>)> {
    Some((tool, kind, None))
}

#[test]
fn claude_code_side_files_name_their_session() {
    let side = "claude-code-side";
    let session = format!("claude-code:{S}");
    for (path, kind) in [
        (
            format!("/home/op/.claude/todos/{S}-agent-{S}.json"),
            "todo list",
        ),
        (format!("/home/op/.claude/tasks/{S}/3.json"), "task"),
        (
            format!("/home/op/.claude/file-history/{S}/0a1b@v2"),
            "file history",
        ),
        (
            format!("/home/op/.claude/projects/-home-op-w/{S}/tool-results/toolu_01.txt"),
            "tool output",
        ),
        (
            format!("/home/op/.claude/projects/-home-op-w/{S}/subagents/agent-a1.meta.json"),
            "agent metadata",
        ),
        (
            format!("/copy/projects/p/{S}/subagents/workflows/r/agent-a1.meta.json"),
            "agent metadata",
        ),
    ] {
        assert_eq!(
            row(side, &path),
            linked("claude-code", kind, &session),
            "{path}"
        );
    }
    for (path, kind) in [
        ("/home/op/.claude/jobs/ab12/state.json", "background job"),
        (
            "/home/op/.claude/jobs/ab12/timeline.jsonl",
            "background job",
        ),
        ("/home/op/.claude/plans/quiet-river.md", "plan"),
        (
            "/home/op/.claude/projects/-home-op-w/memory/notes.md",
            "memory",
        ),
    ] {
        assert_eq!(row(side, path), unlinked("claude-code", kind), "{path}");
    }
    assert_eq!(
        row("claude-code-history", "/home/op/.claude/history.jsonl"),
        unlinked("claude-code", "prompt history")
    );
}

#[test]
fn claude_code_context_files_have_their_kind() {
    let session = format!("claude-code:{S}");
    for (path, expected) in [
        (
            format!("/home/op/.claude/debug/{S}.txt"),
            linked("claude-code", "debug log", &session),
        ),
        (
            format!("/home/op/.claude/tasks/{S}/.lock"),
            linked("claude-code", "task", &session),
        ),
        (
            format!("/home/op/.claude/file-history/{S}/nested/0a1b@v1"),
            linked("claude-code", "file history", &session),
        ),
        (
            format!("/home/op/.claude/projects/-home-op-w/{S}/workflows/run.json"),
            linked("claude-code", "workflow", &session),
        ),
        (
            format!("/home/op/.claude/projects/-home-op-w/{S}/remote-agents/r1.meta.json"),
            linked("claude-code", "remote run", &session),
        ),
        (
            "/home/op/.claude/debug/latest/x.txt".into(),
            unlinked("claude-code", "debug log"),
        ),
        (
            "/home/op/.claude/a1.meta.json".into(),
            unlinked("claude-code", "agent metadata"),
        ),
        (
            "/home/op/.claude/tool-results/big.txt".into(),
            unlinked("claude-code", "tool output"),
        ),
        (
            "/home/op/.claude/memory/notes.md".into(),
            unlinked("claude-code", "memory"),
        ),
        (
            "/home/op/.claude/todos/old.json.bak".into(),
            unlinked("claude-code", "todo list"),
        ),
        (
            "/home/op/.claude/plans/a/b.md".into(),
            unlinked("claude-code", "plan"),
        ),
        (
            "/home/op/.claude/jobs/ab12/out.log".into(),
            unlinked("claude-code", "background job"),
        ),
        (
            "/home/op/.claude/workflows/scripts/w.js".into(),
            unlinked("claude-code", "workflow script"),
        ),
        (
            "/home/op/.claude/projects/-home-op-w/sessions-index.json".into(),
            unlinked("claude-code", "session index"),
        ),
        (
            "/home/op/.claude/projects/-home-op-w/bridge-pointer.json".into(),
            unlinked("claude-code", "remote run"),
        ),
        (
            "/home/op/.claude/paste-cache/p1.txt".into(),
            unlinked("claude-code", "paste"),
        ),
        (
            "/home/op/.claude/teams/t1.json".into(),
            unlinked("claude-code", "team"),
        ),
        (
            "/home/op/.claude/usage-data/a/b.json".into(),
            unlinked("claude-code", "usage data"),
        ),
        (
            "/home/op/.claude/history-summaries/h.md".into(),
            unlinked("claude-code", "history summary"),
        ),
        (
            "/home/op/.claude/shell-snapshots/snapshot-zsh-1.sh".into(),
            unlinked("claude-code", "shell snapshot"),
        ),
        (
            "/home/op/.claude/sessions/4242.json".into(),
            unlinked("claude-code", "live session state"),
        ),
        (
            "/home/op/.claude/mcp-logs/server/1.txt".into(),
            unlinked("claude-code", "MCP server log"),
        ),
    ] {
        assert_eq!(row("tool-context", &path), expected, "{path}");
    }
}

#[test]
fn a_moved_home_is_found_by_its_layout() {
    // `CLAUDE_CONFIG_DIR` moved the home to a directory of another name.
    assert_eq!(
        row(
            "tool-context",
            &format!("/home/op/state/claude/debug/{S}.txt")
        ),
        linked("claude-code", "debug log", &format!("claude-code:{S}"))
    );
    assert_eq!(
        row("tool-context", "/home/op/state/codex/attachments/a.png"),
        unlinked("codex", "attachment")
    );
}

#[test]
fn codex_files_have_their_kind() {
    for (origin, path, kind) in [
        (
            "tool-context",
            "/home/op/.codex/archived_sessions/2026/old.json",
            "session file",
        ),
        (
            "tool-context",
            "/home/op/.codex/memories/topics/a.md",
            "memory",
        ),
        (
            "tool-context",
            "/home/op/.codex/attachments/a/b.png",
            "attachment",
        ),
        (
            "tool-context",
            "/home/op/.codex/shell_snapshots/s.sh",
            "shell snapshot",
        ),
        (
            "tool-context",
            "/home/op/.codex/ambient-suggestions/x.json",
            "suggestion",
        ),
        (
            "codex-compressed",
            "/home/op/.codex/sessions/2026/11/02/rollout-2026-11-02T10-00-00-x.jsonl.zst",
            "compressed rollout",
        ),
        (
            "codex-local-file",
            "/home/op/w/diagram.png",
            "attached local file",
        ),
    ] {
        assert_eq!(row(origin, path), unlinked("codex", kind), "{path}");
    }
}

#[test]
fn gemini_cli_files_have_their_kind() {
    for (path, kind) in [
        (
            "/home/op/.gemini/tmp/ab/chats/session-1.jsonl",
            "session file",
        ),
        ("/home/op/.gemini/tmp/ab/chats/sub/c.json", "session file"),
        ("/home/op/.gemini/tmp/ab/logs.json", "prompt history"),
        ("/home/op/.gemini/history/ab/notes.txt", "file history"),
        ("/home/op/.gemini/history/ab/.git/HEAD", "file history"),
    ] {
        assert_eq!(
            row("tool-context", path),
            unlinked("gemini-cli", kind),
            "{path}"
        );
    }
}

#[test]
fn gemini_and_grok_outputs_name_their_session() {
    for (path, tool, session) in [
        (
            "/home/op/.gemini/tmp/ab/tool-outputs/session-1/out.txt",
            "gemini-cli",
            "gemini-cli:1",
        ),
        (
            "/home/op/.grok/sessions/%2Fhome%2Fop%2Fw/1/terminal/call_1.log",
            "grok-cli",
            "grok-cli:1",
        ),
    ] {
        assert_eq!(
            row("tool-context", path),
            linked(tool, "tool output", session)
        );
    }
}

#[test]
fn antigravity_files_have_their_kind() {
    let session = format!("antigravity:{S}");
    let editor = "/home/op/.gemini/antigravity";
    let cli = "/home/op/.gemini/antigravity-cli";
    for (path, expected) in [
        (
            format!("{editor}/brain/{S}/task.md"),
            linked("antigravity", "agent artifact", &session),
        ),
        (
            format!("{editor}/conversations/{S}.pb"),
            unlinked("antigravity", "session file"),
        ),
        (
            format!("{editor}/annotations/{S}.pbtxt"),
            unlinked("antigravity", "annotation"),
        ),
        (
            format!("{editor}/implicit/a.pb"),
            unlinked("antigravity", "memory"),
        ),
        (
            format!("{editor}/code_tracker/a/b"),
            unlinked("antigravity", "file history"),
        ),
        (
            format!("{editor}/knowledge/k/a.md"),
            unlinked("antigravity", "knowledge"),
        ),
        (
            format!("{editor}/user_settings.pb"),
            unlinked("antigravity", "settings"),
        ),
        (
            format!("{cli}/brain/{S}/.system_generated/logs/steps.jsonl"),
            linked("antigravity-cli", "session file", &session),
        ),
        (
            format!("{cli}/brain/{S}/plan.md"),
            linked("antigravity-cli", "agent artifact", &session),
        ),
        (
            format!("{cli}/history.jsonl"),
            unlinked("antigravity-cli", "prompt history"),
        ),
        (
            format!("{cli}/annotations/a/b.pbtxt"),
            unlinked("antigravity-cli", "annotation"),
        ),
        (
            format!("{cli}/implicit/a.pb"),
            unlinked("antigravity-cli", "memory"),
        ),
        (
            format!("{cli}/knowledge/a.md"),
            unlinked("antigravity-cli", "knowledge"),
        ),
        (
            format!("{cli}/jetski_state.pbtxt"),
            unlinked("antigravity-cli", "tool state"),
        ),
    ] {
        assert_eq!(row("tool-context", &path), expected, "{path}");
    }
    for (path, expected) in [
        (
            format!("{cli}/conversations/{S}.db"),
            unlinked("antigravity-cli", "session file"),
        ),
        (
            "/home/op/.config/Antigravity/User/globalStorage/state.vscdb".into(),
            unlinked("antigravity-state", "tool state"),
        ),
        (
            "/home/op/.config/Antigravity/User/workspaceStorage/ab/state.vscdb".into(),
            unlinked("antigravity-state", "tool state"),
        ),
    ] {
        assert_eq!(row("tool-database", &path), expected, "{path}");
    }
}

#[test]
fn hermes_files_have_their_kind_in_every_profile() {
    for home in ["/home/op/.hermes", "/home/op/.hermes/profiles/work"] {
        for (origin, file, kind) in [
            ("tool-database", "state.db", "database"),
            ("tool-database", "verification_evidence.db", "database"),
            ("tool-context", "sessions/session_1.json", "session file"),
            ("tool-context", "sessions/saved/a.json", "session file"),
            (
                "tool-context",
                "sessions/request_dump_1.json",
                "request dump",
            ),
            (
                "tool-context",
                "observability/nemo-relay/atif/a.json",
                "trace",
            ),
            (
                "tool-context",
                "observability/nemo-relay/atof/a.jsonl",
                "trace",
            ),
            (
                "tool-context",
                "observability/nemo-relay/usage.json",
                "usage data",
            ),
            ("tool-context", "pastes/p.txt", "paste"),
            ("tool-context", ".hermes_history", "prompt history"),
            ("tool-context", "memories/MEMORY.md", "memory"),
            ("tool-context", "checkpoints/a/b", "file history"),
            ("tool-context", "cron/jobs.json", "background job"),
            ("tool-context", "SOUL.md", "instructions"),
            ("tool-context", "config.yaml", "settings"),
        ] {
            let path = format!("{home}/{file}");
            assert_eq!(row(origin, &path), unlinked("hermes", kind), "{path}");
        }
    }
}

#[test]
fn grok_cli_files_have_their_kind() {
    let sessions = "/home/op/.grok/sessions/%2Fhome%2Fop%2Fw";
    assert_eq!(
        row("tool-context", &format!("{sessions}/{S}/plan.md")),
        linked("grok-cli", "session file", &format!("grok-cli:{S}"))
    );
    for (origin, path, kind) in [
        (
            "tool-context",
            format!("{sessions}/prompt_history.jsonl"),
            "prompt history",
        ),
        (
            "tool-context",
            "/home/op/.grok/memory-v2/a.json".into(),
            "memory",
        ),
        (
            "tool-context",
            "/home/op/.grok/memtrace/a.json".into(),
            "memory",
        ),
        (
            "tool-database",
            "/home/op/.grok/worktrees.db".into(),
            "database",
        ),
    ] {
        assert_eq!(row(origin, &path), unlinked("grok-cli", kind), "{path}");
    }
}

#[test]
fn export_attachments_name_no_tool() {
    assert_eq!(
        row("export-file", "/home/op/Downloads/export.zip!/file-abc.png"),
        unlinked("export-file", "export attachment")
    );
}

#[test]
fn paths_outside_the_declarations_are_no_side_files() {
    for (origin, path) in [
        // Origins whose files are sessions, or are no tool's side files.
        (
            "claude-code",
            "/home/op/.claude/projects/-home-op-w/a.jsonl",
        ),
        (
            "codex",
            "/home/op/.codex/sessions/2026/11/02/rollout-x.jsonl",
        ),
        ("pi", "/home/op/.pi/agent/sessions/a.jsonl"),
        (
            "hook-spool",
            "/home/op/.local/state/polylogue/hooks/a.ndjson",
        ),
        ("no-such-origin", "/home/op/.claude/debug/a.txt"),
        // Places no tool declares.
        (
            "tool-context",
            "/home/op/.claude/projects/-home-op-w/notes.txt",
        ),
        ("tool-context", "/home/op/.codex/config.d/a.toml"),
        ("tool-context", "codex-local-references/x.jsonl"),
        ("tool-context", "/home/op/w/readme.md"),
        (
            "tool-context",
            "/home/op/.gemini/antigravity/conversations/export.json",
        ),
        ("claude-code-side", "/home/op/.claude/todos/a.txt"),
        (
            "claude-code-side",
            "/home/op/.claude/projects/-home-op-w/a.jsonl",
        ),
    ] {
        assert_eq!(row(origin, path), None, "{origin} {path}");
    }
}

#[test]
fn kinds_have_distinct_stored_names() {
    let mut names = SideKind::NAMES.to_vec();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), SideKind::ALL.len());
    for &kind in SideKind::ALL {
        assert_eq!(SideKind::from_name(kind.as_str()), Some(kind));
    }
}

#[test]
fn unrecognized_files_are_counted_by_top_directory_and_extension() {
    for (relative, pattern) in [
        ("notes.txt", "*.txt"),
        ("LICENSE", "*"),
        (".env.local", "*.local"),
        (".hidden", "*"),
        ("plugins/market/a/index.js", "plugins/**/*.js"),
        ("cache/blob", "cache/**/*"),
        ("unknown-7/file.dat", "*/**/*.dat"),
        ("2026/11/x.json", "*/**/*.json"),
    ] {
        assert_eq!(
            unrecognized_pattern(Path::new(relative)),
            pattern,
            "{relative}"
        );
    }
}

#[test]
fn repository_instruction_outweighs_an_incidental_memory_directory() {
    assert_eq!(
        row("tool-context", "/work/memory/project/AGENTS.md"),
        unlinked("codex", "instructions")
    );
    assert_eq!(
        row("tool-context", "/home/op/.claude/memory/AGENTS.md"),
        unlinked("claude-code", "memory")
    );
}
