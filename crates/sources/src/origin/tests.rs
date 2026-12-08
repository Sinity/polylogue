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
    assert_eq!(
        origin.parse_version(),
        format!(
            "record-readers={},commands={},row-dump={}",
            crate::parse::PART.version,
            polylogue_model::command::VERSION,
            crate::row_dump::PART.version
        )
    );
    assert!(by_name("tool-context").unwrap().parse_version().is_empty());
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
            let version = names.entry(part.name).or_insert(part.version);
            assert_eq!(*version, part.version, "two parts are named {}", part.name);
        }
    }
    assert_eq!(
        by_name("codex").unwrap().parse_version(),
        format!(
            "record-readers={},commands={},content-names={},export-reader={},origin-table={},codex={},hook-spool={},inline-bytes={}",
            crate::parse::PART.version,
            polylogue_model::command::VERSION,
            crate::content_ids::PART.version,
            crate::export::PART.version,
            PART.version,
            crate::codex::PART.version,
            crate::hook_spool::PART.version,
            crate::inline_bytes::PART.version,
        )
    );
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

/// Every parser module an origin's parser can reach belongs to a part the
/// origin declares: its own module, its private children, the public
/// children it names and every `crate::` module it references.
#[test]
fn parser_versions_include_referenced_modules() {
    use std::collections::BTreeSet;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let parts = declared_parts(&root);
    let opens = declared_opens(include_str!("../origin.rs"));
    assert_eq!(opens.len(), ORIGINS.len());
    for (origin, open) in ORIGINS.iter().zip(opens) {
        let version = origin.parse_version();
        let declared: BTreeSet<&str> = version
            .split(',')
            .filter_map(|entry| Some(entry.split_once('=')?.0))
            .collect();
        let check = |module: &str, by: &str| {
            let part = part_of(&parts, module)
                .unwrap_or_else(|| panic!("module {module} declares no parser part"));
            assert!(
                declared.contains(part),
                "{}: parser version is missing part {part} of module {module} (reached from {by})",
                origin.name
            );
        };
        if let Some(open) = open.strip_prefix("crate::") {
            let (module, _) = open.rsplit_once("::").unwrap();
            check(module, "its open function");
        } else {
            assert_eq!(
                open, "opens_nothing,",
                "{}: read the parser's module path",
                origin.name
            );
        }
        let mut modules: Vec<String> = parts
            .iter()
            .filter(|(module, declares)| {
                !matches!(declares, Declared::Inherits)
                    && part_of(&parts, module).is_some_and(|p| declared.contains(p))
            })
            .map(|(module, _)| module.clone())
            .collect();
        let mut read = BTreeSet::new();
        while let Some(module) = modules.pop() {
            if !read.insert(module.clone()) {
                continue;
            }
            let path = root.join(module.replace("::", "/")).with_extension("rs");
            let source = std::fs::read_to_string(&path).unwrap();
            let mut test_only = false;
            let mut references = String::new();
            let mut public = Vec::new();
            for line in source.lines().map(str::trim) {
                if line == "#[cfg(test)]" {
                    test_only = true;
                    continue;
                }
                if std::mem::take(&mut test_only) || line.starts_with("//") {
                    continue;
                }
                if let Some(child) = line.strip_prefix("mod ").and_then(|s| s.strip_suffix(';'))
                    && child != "tests"
                {
                    let child = format!("{module}::{child}");
                    check(&child, &module);
                    modules.push(child);
                } else if let Some(child) = line
                    .strip_prefix("pub mod ")
                    .and_then(|s| s.strip_suffix(';'))
                {
                    public.push(child.to_owned());
                }
                // Declaring a part names its type, which reads nothing.
                references.push_str(&line.replace("crate::origin::ParserPart", "ParserPart"));
            }
            for child in public {
                if references.contains(&format!("{child}::")) {
                    let child = format!("{module}::{child}");
                    check(&child, &module);
                    modules.push(child);
                }
            }
            // Other origins in the registry do not contribute to this parser.
            if module == "origin" {
                continue;
            }
            for reference in references.split("crate::").skip(1) {
                let names = reference.strip_prefix('{').map_or_else(
                    || vec![reference],
                    |group| group.split('}').next().unwrap().split(',').collect(),
                );
                for reference in names {
                    let reference: String = reference
                        .trim()
                        .chars()
                        .take_while(|c| c.is_ascii_lowercase() || *c == '_')
                        .collect();
                    // Metadata readers use only the shared line interface.
                    if origin.support != Support::Parsed
                        && reference == "export"
                        && module == "parse"
                    {
                        continue;
                    }
                    if parts.contains_key(&reference) {
                        check(&reference, &module);
                        modules.push(reference);
                    }
                }
            }
        }
    }
}

/// What each module of the crate says about its parser part: its own name,
/// another module whose part it shares, or nothing (it belongs to the part
/// of the nearest module above it). Read from the source text, keyed by
/// module path (`codex::items`).
fn declared_parts(root: &Path) -> std::collections::BTreeMap<String, Declared> {
    fn walk(dir: &Path, root: &Path, out: &mut std::collections::BTreeMap<String, Declared>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, out);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs")
                || path.file_stem().is_some_and(|s| s == "tests" || s == "lib")
            {
                continue;
            }
            let module = path
                .with_extension("")
                .strip_prefix(root)
                .unwrap()
                .to_str()
                .unwrap()
                .replace('/', "::");
            if module.split("::").any(|segment| segment == "tests") {
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            let declared = source
                .split("pub const PART: crate::origin::ParserPart =")
                .nth(1)
                .or_else(|| source.split("pub const PART: ParserPart =").nth(1))
                .map(|rest| {
                    let rest = rest.trim_start();
                    match rest.split_once("ParserPart::new(\"") {
                        Some((_, name))
                            if !rest.starts_with("crate::")
                                || rest.starts_with("crate::origin::") =>
                        {
                            Declared::Named(name.split('"').next().unwrap().to_owned())
                        }
                        _ => Declared::Shares(
                            rest.trim_start_matches("crate::")
                                .split("::PART")
                                .next()
                                .unwrap()
                                .to_owned(),
                        ),
                    }
                })
                .unwrap_or(Declared::Inherits);
            out.insert(module, declared);
        }
    }
    let mut out = std::collections::BTreeMap::new();
    walk(root, root, &mut out);
    out
}

enum Declared {
    Named(String),
    Shares(String),
    Inherits,
}

/// The part a module belongs to, or `None` when neither it nor a module
/// above it declares one.
fn part_of<'a>(
    parts: &'a std::collections::BTreeMap<String, Declared>,
    module: &str,
) -> Option<&'a str> {
    match parts.get(module)? {
        Declared::Named(name) => Some(name),
        Declared::Shares(other) => part_of(parts, other),
        Declared::Inherits => part_of(parts, module.rsplit_once("::")?.0),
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
