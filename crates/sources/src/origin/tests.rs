use super::*;

#[test]
fn names_are_unique_and_valid_origins() {
    let mut names: Vec<_> = ORIGINS.iter().map(|o| o.name).collect();
    for n in &names {
        polylogue_model::Origin::new(n).unwrap();
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), ORIGINS.len());
}

#[test]
fn imports_have_no_live_locations() {
    for o in ORIGINS.iter().filter(|o| o.arrival == Arrival::Import) {
        assert!(o.locations.is_empty(), "{}", o.name);
    }
}

#[test]
fn every_spool_lies_in_polylogue_s_state_directory() {
    let spools: Vec<(&str, PathBuf)> = ORIGINS
        .iter()
        .filter_map(|o| Some((o.name, o.spool_dir()?)))
        .collect();
    assert_eq!(
        spools,
        [
            (
                "antigravity-exports",
                PathBuf::from("polylogue/antigravity")
            ),
            (
                "polylogue-repo-lookup",
                PathBuf::from("polylogue/repo-lookup")
            ),
            ("hook-spool", PathBuf::from("polylogue/hooks")),
            (
                "browser-capture",
                PathBuf::from("polylogue/browser-capture")
            ),
            ("browser-file", PathBuf::from("polylogue/browser-capture")),
            ("ai-studio", PathBuf::from("polylogue/drive/ai-studio")),
            (
                "ai-studio-drive-attachment",
                PathBuf::from("polylogue/drive/ai-studio/attachments"),
            ),
            ("hosted-stream", PathBuf::from("polylogue/hooks/stream")),
        ]
    );
    for o in ORIGINS.iter().filter(|o| o.arrival == Arrival::Spool) {
        assert_eq!(o.root, Root::STATE, "{}", o.name);
        assert!(o.spool_dir().unwrap().starts_with(STATE_DIR), "{}", o.name);
    }
}

#[test]
fn the_shell_assistant_receiver_owns_admission() {
    let origin = by_name(crate::assistant::ORIGIN).unwrap();
    assert_eq!(origin.arrival, Arrival::Receiver);
    assert!(origin.locations.is_empty());
    assert!(origin.spool_dir().is_none());
    assert!(!origin.importable());
}

#[test]
fn browser_file_outcomes_are_versioned_without_a_row_parser() {
    let origin = by_name("browser-file").unwrap();
    assert!(!origin.importable());
    assert!(matches!(origin.import.alone, StandaloneRule::No));
    assert_eq!(origin.support, Support::Kept);
    assert_eq!(
        origin.parse_version(),
        format!("browser-file={}", crate::browser_file::PART.version)
    );
    assert!((origin.open)(Path::new("chatgpt/outcome.pfile")).is_none());
}

#[test]
fn capture_only_database_reading_tracks_metadata_parser_and_shared_readers() {
    let origin = by_name("tool-database").unwrap();
    assert_eq!(origin.support, Support::NoParser);
    assert_eq!(
        origin.parse_version(),
        format!(
            "record-readers={},commands={},row-dump={}",
            crate::parse::PART.version,
            polylogue_model::command::VERSION,
            crate::row_dump::PART.version
        )
    );
    assert!(
        by_name("tool-context")
            .unwrap()
            .parse_version()
            .contains("native-documents=")
    );
}

/// A parser version is the list of declared part names and numbers, never
/// a path into the source tree, so moving a module changes no stored
/// version.
#[test]
fn parser_versions_are_declared_names_and_numbers() {
    let mut names = std::collections::BTreeMap::new();
    for origin in ORIGINS {
        for part in origin.parts {
            assert!(
                !part.name.is_empty()
                    && part
                        .name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
                "{}: part name {:?} is not lowercase words joined by hyphens",
                origin.name,
                part.name
            );
            if part.name == crate::claude_code::PART.name
                && origin.name == crate::claude_code::ORIGIN
            {
                assert_eq!(*part, crate::claude_code::FILE_PART);
                continue;
            }
            let version = names.entry(part.name).or_insert(part.version);
            assert_eq!(*version, part.version, "two parts are named {}", part.name);
        }
    }
    assert_eq!(
        by_name("codex").unwrap().parse_version(),
        format!(
            "record-readers={},commands={},content-names={},export-reader={},origin-table={},codex={},codex-rollout={},hook-spool={},inline-bytes={}",
            crate::parse::PART.version,
            polylogue_model::command::VERSION,
            crate::content_ids::PART.version,
            crate::export::PART.version,
            PART.version,
            crate::codex::PART.version,
            crate::codex::ROLLOUT_PART.version,
            crate::hook_spool::PART.version,
            crate::inline_bytes::PART.version,
        )
    );
}

/// A declared narrow change is of the version its origin reads with now: the
/// next change of the part has to state its own or remove it.
#[test]
fn a_narrow_change_is_the_latest_one_of_a_part_its_origin_reads_with() {
    for origin in ORIGINS {
        for alternatives in origin.narrow_changes.chunk_by(|a, b| a.part == b.part) {
            let from = alternatives
                .iter()
                .flat_map(|change| change.from)
                .copied()
                .collect::<Vec<_>>();
            assert!(
                from.windows(2).all(|pair| pair[0] < pair[1]),
                "{}",
                origin.name
            );
            assert_eq!(
                from.last().unwrap() + 1,
                alternatives[0].part.version,
                "{}",
                origin.name
            );
        }
        let mut versions = std::collections::BTreeSet::new();
        for (before, changes) in origin.narrow_predecessors() {
            assert!(versions.insert(before.clone()), "{}: {before}", origin.name);
            assert!(
                changes
                    .iter()
                    .all(|change| origin.parts.contains(&change.part)),
                "{}",
                origin.name
            );
            assert_ne!(before, origin.parse_version(), "{}", origin.name);
        }
    }
}

#[test]
fn native_claude_carry_checks_only_the_parts_skipped() {
    let origin = by_name("claude-code").unwrap();
    let mut previous = origin.narrow_predecessors();
    let (version, copied) = previous.next().unwrap();
    assert!(version.contains("claude-code=14,"));
    assert_eq!(copied.len(), 1);
    assert!(!copied[0].fields.is_empty());
    let (version, export) = previous.next().unwrap();
    assert!(version.contains("claude-code=15,"));
    assert_eq!(export.len(), 1);
    assert!(export[0].fields.is_empty());
    assert!(previous.next().is_none());
}

/// The extension's checked-in provider table is the registry's current output;
/// `cargo xtask gen` rewrites it.
#[test]
fn extension_origin_table_is_current() {
    assert_eq!(
        include_str!("../../../../extension/src/providers.js"),
        extension_providers_module(),
        "run `cargo xtask gen`"
    );
}

/// A Codex rollout states its own ID in its first record; the file name
/// alone, or a first record without the ID, does not make it one.
#[test]
fn a_codex_rollout_states_its_id_wherever_it_lies() {
    let codex = by_name("codex").unwrap();
    let name = "rollout-2026-11-21T10-34-04-019a0000-0000-7000-8000-0000000000aa.jsonl";
    let header = concat!(
        r#"{"type":"session_meta","payload":{"id":"019a0000-0000-7000-8000-0000000000aa"}}"#,
        "\n"
    );
    for (path, body, expected) in [
        (format!("/home/op/saved/2026/11/21/{name}"), header, true),
        (name.to_owned(), header, true),
        (name.to_owned(), "{\"type\":\"note\"}\n", false),
        (name.to_owned(), "not json\n", false),
        ("/home/op/saved/notes.jsonl".to_owned(), header, false),
    ] {
        assert_eq!(
            codex
                .states_its_id(Path::new(&path), &mut body.as_bytes())
                .unwrap(),
            expected,
            "{path}: {body}"
        );
    }
    let claude = by_name("claude-code").unwrap();
    assert!(
        !claude
            .states_its_id(Path::new(name), &mut header.as_bytes())
            .unwrap()
    );
}

/// An origin claims a file at its location by its first bytes, except a
/// row dump or a file named by its recorded ID, which the location claims;
/// unreadable first bytes are an error, not a refusal.
#[test]
fn an_origin_claims_a_located_file_by_its_first_bytes() {
    let dir = std::env::temp_dir().join(format!("polylogue-claims-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, body: &str| {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    };
    let claude = by_name("claude-code").unwrap();
    let codex = by_name("codex").unwrap();
    let transcript = write(
        "5f0c1d2e-0000-4000-8000-00000000000a.jsonl",
        "{\"type\":\"user\"}\n",
    );
    let broken = write("5f0c1d2e-0000-4000-8000-00000000000b.jsonl", "not json\n");
    let rollout = write(
        "rollout-2026-11-21T10-34-04-019a0000-0000-7000-8000-0000000000aa.jsonl",
        "not json\n",
    );
    assert_eq!(claude.claims(&transcript).unwrap(), Claim::Taken);
    assert_eq!(claude.claims(&broken).unwrap(), Claim::OtherFormat);
    assert_eq!(codex.claims(&rollout).unwrap(), Claim::Taken);
    assert!(
        claude
            .claims(&dir.join("5f0c1d2e-0000-4000-8000-00000000000c.jsonl"))
            .is_err()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Codex's SQLite home is `sqlite_home` in its config file (relative to the
/// file's directory), then `$CODEX_SQLITE_HOME`, then `$CODEX_HOME`, then
/// `~/.codex`.
#[test]
fn codex_s_database_root_follows_codex_s_own_rule() {
    let setting = crate::codex::database::SQLITE_HOME;
    let home = Path::new("/home/op");
    let dirs = |pairs: &[(&str, &str)]| -> std::collections::BTreeMap<String, PathBuf> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), PathBuf::from(v)))
            .collect()
    };
    let none = |_: &Path, _: &str| None;
    let both = dirs(&[
        ("CODEX_HOME", "/srv/codex"),
        ("CODEX_SQLITE_HOME", "/srv/db"),
    ]);
    let mut read = None;
    assert_eq!(
        setting.resolve(home, &both, |file, key| {
            read = Some((file.to_path_buf(), key.to_owned()));
            Some("/data/codex-sqlite".to_owned())
        }),
        PathBuf::from("/data/codex-sqlite")
    );
    assert_eq!(
        read,
        Some((
            PathBuf::from("/srv/codex/config.toml"),
            "sqlite_home".to_owned()
        ))
    );
    assert_eq!(
        setting.resolve(home, &both, |_, _| Some("sqlite".to_owned())),
        PathBuf::from("/srv/codex/sqlite")
    );
    assert_eq!(setting.resolve(home, &both, none), PathBuf::from("/srv/db"));
    assert_eq!(
        setting.resolve(home, &dirs(&[("CODEX_HOME", "/srv/codex")]), none),
        PathBuf::from("/srv/codex")
    );
    assert_eq!(
        setting.resolve(home, &dirs(&[]), none),
        PathBuf::from("/home/op/.codex")
    );
    assert!(
        variable_roots()
            .iter()
            .any(|(variable, _)| *variable == "CODEX_SQLITE_HOME")
    );
}

/// A conversation URL with a numeric account prefix names the same session
/// as the URL without it; a prefix that is not digits names none.
#[test]
fn a_numeric_account_prefix_names_the_same_session() {
    for (with, without, session) in [
        (
            "https://aistudio.google.com/u/2/prompts/demo",
            "https://aistudio.google.com/prompts/demo",
            "ai-studio:demo",
        ),
        (
            "https://gemini.google.com/u/0/app/demo",
            "https://gemini.google.com/app/demo",
            "gemini-app:demo",
        ),
    ] {
        let expected = Some(polylogue_model::SessionId::parse(session).unwrap());
        assert_eq!(conversation_session(with), expected, "{with}");
        assert_eq!(conversation_session(without), expected, "{without}");
    }
    for url in [
        "https://aistudio.google.com/u/two/prompts/demo",
        "https://gemini.google.com/u/account/app/demo",
        "https://gemini.google.com/u/0x1/app/demo",
    ] {
        assert_eq!(conversation_session(url), None, "{url}");
    }
}

/// A conversation URL names a session only when its authority is the bare
/// declared host: user information, a port, a trailing dot or an encoded
/// path separator make it no conversation link; the host's case does not
/// matter.
#[test]
fn only_a_plain_host_url_names_a_conversation() {
    let demo = Some(polylogue_model::SessionId::parse("chatgpt:demo").unwrap());
    for url in [
        "https://chatgpt.com/c/demo",
        "https://ChatGPT.com/c/demo",
        "https://chatgpt.com/c/demo?model=x",
    ] {
        assert_eq!(conversation_session(url), demo, "{url}");
    }
    for url in [
        "https://u@chatgpt.com/c/demo",
        "https://u:p@chatgpt.com/c/demo",
        "https://chatgpt.com:443/c/demo",
        "https://chatgpt.com./c/demo",
        "https://chatgpt.com/c%2Fdemo",
        "https://chatgpt.com/c%2fdemo",
        "https://chatgpt.com/c%5Cdemo",
        "https://chatgpt.com\\c\\demo",
        "https://chatgpt.com.evil.invalid/c/demo",
        "https:///c/demo",
    ] {
        assert_eq!(conversation_session(url), None, "{url}");
    }
}

/// A web chat's page is its host, its path and the conversation's ID, and
/// reads back as the session; an origin without conversation pages has none.
#[test]
fn a_web_chat_session_names_its_provider_page() {
    for (session, url) in [
        ("chatgpt:68f0a1b2", "https://chatgpt.com/c/68f0a1b2"),
        ("claude-ai:0b9d4e6c", "https://claude.ai/chat/0b9d4e6c"),
        ("gemini-app:demo", "https://gemini.google.com/app/demo"),
    ] {
        let session = polylogue_model::SessionId::parse(session).unwrap();
        assert_eq!(conversation_url(&session).as_deref(), Some(url));
        assert_eq!(conversation_session(url), Some(session));
    }
    for session in ["claude-code:s1", "codex:019d0f2a"] {
        let session = polylogue_model::SessionId::parse(session).unwrap();
        assert_eq!(conversation_url(&session), None);
    }
}

/// The path is a declared one, with an optional closing `/`; the ID in it is
/// the provider's, kept as it is spelled.
#[test]
fn a_conversation_path_is_read_as_declared() {
    for (url, session) in [
        ("https://www.chatgpt.com/c/demo/", "chatgpt:demo"),
        ("https://chatgpt.com/g/g-p-project/c/demo", "chatgpt:demo"),
        ("https://chatgpt.com/c/a%61b@c", "chatgpt:a%61b@c"),
        ("https://chatgpt.com/c/a%2Fb", "chatgpt:a%2Fb"),
    ] {
        assert_eq!(
            conversation_reference(url),
            Some(polylogue_model::SessionId::parse(session).unwrap()),
            "{url}"
        );
    }
    for url in [
        "https://chatgpt.com/c/",
        "https://chatgpt.com/c/demo//",
        "https://chatgpt.com/c/demo/more",
        "https://chatgpt.com//c/demo",
        "https://chatgpt.com/chat/demo",
        "https://chatgpt.com/g//c/demo",
        "https://www.www.chatgpt.com/c/demo",
        "chatgpt.com/c/demo",
    ] {
        assert_eq!(conversation_reference(url), None, "{url}");
    }
}

#[test]
fn nearby_metadata_and_binary_files_are_not_transcripts() {
    for (origin, path, bytes) in [
        (
            "claude-code",
            ".claude/projects/p/s/subagents/agent-a.meta.json",
            r#"{"agentId":"a","sessionId":"s"}"#,
        ),
        (
            "claude-code",
            ".claude/projects/p/s/workflows/wf_a.json",
            r#"{"runId":"a","sessionId":"s"}"#,
        ),
        (
            "claude-code",
            ".claude/projects/p/s/tool-results/hook-a.jsonl",
            r#"{"event":"Stop","sessionId":"s"}"#,
        ),
        (
            "claude-code",
            ".claude/projects/p/other.jsonl",
            "SQLite format 3\0",
        ),
        (
            "antigravity",
            ".gemini/antigravity/brain/s/report.md.metadata.json",
            r#"{"artifactType":"other","summary":"Report"}"#,
        ),
        (
            "hermes-snapshot",
            ".hermes/skills/template.json",
            r#"[{"role":"user","content":"sample"}]"#,
        ),
        (
            "gemini-cli",
            ".gemini/tmp/p/chats/session-stub.jsonl",
            r#"{"$set":{"messages":[]}}"#,
        ),
    ] {
        let head = crate::document::Head::new(bytes.as_bytes());
        assert!(
            !(by_name(origin).unwrap().recognize)(std::path::Path::new(path), &head),
            "{path}"
        );
    }
}

#[test]
fn streams_can_upgrade_both_parser_parts_together_or_independently() {
    for name in ["harness-stream", "hosted-stream"] {
        let origin = by_name(name).unwrap();
        let versions: std::collections::BTreeMap<_, _> = origin
            .narrow_predecessors()
            .map(|(before, changes)| (before, changes.len()))
            .collect();
        let now = origin.parse_version();
        let claude = now.replace("claude-code=15", "claude-code=14");
        let hook = now.replace("hook-envelope=5", "hook-envelope=4");
        assert_eq!(versions[&claude], 1);
        assert_eq!(versions[&hook], 1);
        assert_eq!(
            versions[&claude.replace("hook-envelope=5", "hook-envelope=4")],
            2
        );
    }
}
