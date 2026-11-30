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
            ("ai-studio", PathBuf::from("polylogue/drive/ai-studio")),
            (
                "ai-studio-drive-attachment",
                PathBuf::from("polylogue/drive/ai-studio/attachments"),
            ),
        ]
    );
    for o in ORIGINS.iter().filter(|o| o.arrival == Arrival::Spool) {
        assert_eq!(o.root, Root::STATE, "{}", o.name);
        assert!(o.spool_dir().unwrap().starts_with(STATE_DIR), "{}", o.name);
    }
}

#[test]
fn only_session_tools_resume_and_take_bare_ids() {
    let resumes: Vec<&str> = ORIGINS
        .iter()
        .filter(|o| o.resume.is_some())
        .map(|o| o.name)
        .collect();
    assert_eq!(resumes, ["claude-code", "codex", "gemini-cli"]);
    let bare: Vec<&str> = ORIGINS
        .iter()
        .filter(|o| o.bare_uuid_ids)
        .map(|o| o.name)
        .collect();
    assert_eq!(bare, ["claude-code", "codex"]);
}

#[test]
fn capture_only_database_reading_tracks_metadata_parser_and_shared_readers() {
    let origin = by_name("tool-database").unwrap();
    assert_eq!(origin.support, Support::NoParser);
    let version = origin.parse_version();
    assert!(version.contains(&format!(
        "crate::row_dump::VERSION={}",
        crate::row_dump::VERSION
    )));
    assert!(version.contains(&format!("fields={}", crate::fields::VERSION)));
    assert!(version.contains(&format!("parse={}", crate::parse::VERSION)));
    assert!(by_name("tool-context").unwrap().parse_version().is_empty());
}

/// The extension's checked-in provider table is the registry's current output;
/// `cargo xtask extension-providers` rewrites it.
#[test]
fn extension_origin_table_is_current() {
    assert_eq!(
        include_str!("../../../../extension/src/background/providers.js"),
        extension_providers_module(),
        "run `cargo xtask extension-providers`"
    );
}

#[test]
fn a_synthetic_home_moves_every_declared_root_under_it() {
    let home = Path::new("/home/op");
    let environment = synthetic_home_environment(home);
    assert_eq!(
        environment,
        [
            ("HOME", PathBuf::from("/home/op")),
            ("CLAUDE_CONFIG_DIR", PathBuf::from("/home/op/.claude")),
            ("CODEX_HOME", PathBuf::from("/home/op/.codex")),
            // Codex's SQLite home is a root of its own (capture.md, Roots).
            ("CODEX_SQLITE_HOME", PathBuf::from("/home/op/.codex")),
            ("HERMES_HOME", PathBuf::from("/home/op/.hermes")),
            ("XDG_STATE_HOME", PathBuf::from("/home/op/.local/state")),
        ]
    );
}

#[test]
fn parser_versions_include_referenced_modules() {
    use std::collections::BTreeSet;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let opens = declared_opens(include_str!("../origin.rs"));
    assert_eq!(opens.len(), ORIGINS.len());
    for (origin, open) in ORIGINS.iter().zip(opens) {
        let version = origin.parse_version();
        let declared: BTreeSet<_> = version
            .split(',')
            .filter_map(|entry| entry.split_once('='))
            .map(|(name, _)| {
                name.strip_prefix("crate::")
                    .or_else(|| name.strip_prefix("polylogue_sources::"))
                    .unwrap_or(name)
                    .trim_end_matches("::VERSION")
                    .to_owned()
            })
            .collect();
        if let Some(open) = open.strip_prefix("crate::") {
            let (module, _) = open.rsplit_once("::").unwrap();
            assert!(
                declared.contains(module),
                "{}: parser version is missing module {module}",
                origin.name
            );
        } else {
            assert_eq!(
                open, "opens_nothing,",
                "{}: read the parser's module path",
                origin.name
            );
        }
        let mut files: Vec<_> = declared
            .iter()
            .filter(|name| !name.starts_with("polylogue_model::") && *name != "command")
            .map(|name| root.join(name.replace("::", "/")).with_extension("rs"))
            .collect();
        let mut read = BTreeSet::new();
        while let Some(path) = files.pop() {
            if !read.insert(path.clone()) {
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            let mut test_only = false;
            let mut references = String::new();
            for line in source.lines().map(str::trim) {
                if line == "#[cfg(test)]" {
                    test_only = true;
                    continue;
                }
                if std::mem::take(&mut test_only) {
                    continue;
                }
                if line.starts_with("//") {
                    continue;
                }
                // A declaration outside the macro must not omit a child.
                if let Some(child) = line.strip_prefix("mod ").and_then(|s| s.strip_suffix(';'))
                    && child != "tests"
                {
                    let child_path = path.with_extension("").join(child);
                    let module = child_path
                        .strip_prefix(&root)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .replace('/', "::");
                    assert!(
                        declared.contains(&module),
                        "{}: parser version is missing module {module}",
                        origin.name
                    );
                    files.push(child_path.with_extension("rs"));
                }
                references.push_str(line);
            }
            for child in source
                .lines()
                .filter_map(|line| line.trim().strip_prefix("pub mod ")?.strip_suffix(';'))
            {
                if references.contains(&format!("{child}::")) {
                    let child_path = path.with_extension("").join(child);
                    let module = child_path
                        .strip_prefix(&root)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .replace('/', "::");
                    assert!(
                        declared.contains(&module),
                        "{}: parser version is missing module {module}",
                        origin.name
                    );
                    files.push(child_path.with_extension("rs"));
                }
            }
            // Other origins in the registry do not contribute to this parser.
            if path == root.join("origin.rs") {
                continue;
            }
            for reference in references.split("crate::").skip(1) {
                let names = reference.strip_prefix('{').map_or_else(
                    || vec![reference],
                    |group| group.split('}').next().unwrap().split(',').collect(),
                );
                for reference in names {
                    let reference = reference.trim();
                    let module: String = reference
                        .chars()
                        .take_while(|c| c.is_ascii_lowercase() || *c == '_')
                        .collect();
                    // Metadata readers use only the shared line interface.
                    if origin.support != Support::Parsed
                        && module == "export"
                        && path == root.join("parse.rs")
                    {
                        continue;
                    }
                    if module.is_empty() || !root.join(&module).with_extension("rs").exists() {
                        continue;
                    }
                    assert!(
                        declared.contains(&module),
                        "{}: parser version is missing module {module} (referenced by {})",
                        origin.name,
                        path.strip_prefix(&root).unwrap().display()
                    );
                }
            }
        }
    }
}

/// The `open:` value each `ORIGINS` entry declares, in order, as written in
/// `origin.rs`. An entry that names a constant, or omits `open` and takes it
/// from a base through `..BASE`, is followed to that constant's declaration.
fn declared_opens(source: &str) -> Vec<&str> {
    fn block<'a>(source: &'a str, start: &str) -> Vec<&'a str> {
        source
            .lines()
            .skip_while(|line| *line != start)
            .skip(1)
            .take_while(|line| *line != "};")
            .collect()
    }
    fn open<'a>(source: &'a str, lines: &[&'a str]) -> &'a str {
        let field = |prefix: &str| {
            lines
                .iter()
                .find_map(|line| line.trim().strip_prefix(prefix))
        };
        if let Some(open) = field("open: ") {
            return open;
        }
        let base = field("..").expect("an entry without `open` names its base");
        open(
            source,
            &block(source, &format!("const {base}: OriginSpec = OriginSpec {{")),
        )
    }
    let mut opens = Vec::new();
    let mut entry: Option<Vec<&str>> = None;
    for line in block(source, "pub static ORIGINS: &[OriginSpec] = &[")
        .into_iter()
        .take_while(|line| *line != "];")
    {
        match (&mut entry, line) {
            (None, "    OriginSpec {") => entry = Some(Vec::new()),
            (None, comment) if comment.trim().starts_with("//") => {}
            (None, constant) => {
                let constant = constant.trim().trim_end_matches(',');
                opens.push(open(
                    source,
                    &block(
                        source,
                        &format!("const {constant}: OriginSpec = OriginSpec {{"),
                    ),
                ));
            }
            (Some(_), "    },") => opens.push(open(source, &entry.take().unwrap())),
            (Some(lines), line) => lines.push(line),
        }
    }
    opens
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
    assert!(claude.claims(&transcript).unwrap());
    assert!(!claude.claims(&broken).unwrap());
    assert!(codex.claims(&rollout).unwrap());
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
