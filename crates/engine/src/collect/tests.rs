use super::*;

/// One coverage entry with the root it belongs to.
#[derive(Debug)]
struct Row {
    root: PathBuf,
    class: Class,
    pattern: String,
    reason: Option<String>,
    files: u64,
    bytes: u64,
    newest_mtime_ms: Option<u64>,
}

/// Every root's coverage entries, flattened.
fn coverage(scan: &Scan) -> Vec<Row> {
    use std::os::unix::ffi::OsStringExt;
    scan.roots
        .iter()
        .flat_map(|root| {
            let path = PathBuf::from(std::ffi::OsString::from_vec(root.path_bytes.clone()));
            root.entries.iter().map(move |entry| Row {
                root: path.clone(),
                class: entry.class,
                pattern: entry.pattern.clone(),
                reason: entry.reason.clone(),
                files: entry.files,
                bytes: entry.bytes,
                newest_mtime_ms: entry.newest_mtime_ms,
            })
        })
        .collect()
}

#[test]
fn read_access_does_not_wake_collection_but_changes_and_unknown_events_do() {
    use notify::EventKind;
    use notify::event::{AccessKind, AccessMode, CreateKind, ModifyKind, RemoveKind};
    for kind in [
        AccessKind::Read,
        AccessKind::Open(AccessMode::Any),
        AccessKind::Open(AccessMode::Read),
        AccessKind::Open(AccessMode::Write),
        AccessKind::Close(AccessMode::Read),
    ] {
        assert!(!requires_scan(&notify::Event::new(EventKind::Access(kind))));
    }
    for kind in [
        EventKind::Create(CreateKind::File),
        EventKind::Modify(ModifyKind::Any),
        EventKind::Remove(RemoveKind::File),
        EventKind::Access(AccessKind::Close(AccessMode::Write)),
        EventKind::Access(AccessKind::Close(AccessMode::Any)),
        EventKind::Any,
        EventKind::Other,
    ] {
        assert!(requires_scan(&notify::Event::new(kind)));
    }
}

#[test]
fn a_path_ends_in_a_layout() {
    use polylogue_sources::locations::ends_in;
    let grok = Path::new("/x/.grok/sessions/%2Fhome/01a0/chat_history.jsonl");
    assert!(ends_in(grok, "", ".grok/sessions/*/*/chat_history.jsonl"));
    assert!(!ends_in(grok, ".claude", "projects/*/*.jsonl"));
    let deep = Path::new("/c/.codex/sessions/2026/09/01/rollout-1.jsonl");
    assert!(ends_in(deep, "", "sessions/**/rollout-*.jsonl"));
    assert!(ends_in(deep, ".codex", "sessions/**/rollout-*.jsonl"));
    assert!(!ends_in(deep, ".claude", "sessions/**/rollout-*.jsonl"));
    assert!(!ends_in(
        Path::new("/x/rollout-1.jsonl"),
        "",
        "sessions/**/rollout-*.jsonl"
    ));
}

#[test]
fn changed_directories_find_files_written_before_the_watch_was_added() {
    let home = tempfile::tempdir().unwrap();
    let day = home.path().join(".codex/sessions/2026/10/27");
    fs::create_dir_all(&day).unwrap();
    let rollout = day.join("rollout-new.jsonl");
    fs::write(&rollout, "{}\n").unwrap();
    let sibling = home.path().join(".codex/sessions/2026/10/26");
    fs::create_dir_all(&sibling).unwrap();
    fs::write(sibling.join("rollout-older.jsonl"), "{}\n").unwrap();
    for changed in [day, rollout.clone()] {
        let (found, unreadable) =
            scan_paths(&config(home.path()), &[changed].into_iter().collect());
        assert!(unreadable.is_empty());
        assert_eq!(
            found.iter().map(|f| &f.path).collect::<Vec<_>>(),
            [&rollout]
        );
    }
}

#[test]
fn a_trailing_double_star_location_finds_every_file_beneath_it() {
    let home = tempfile::tempdir().unwrap();
    let memory = home.path().join(".claude/memory");
    let nested = memory.join("project");
    fs::create_dir_all(&nested).unwrap();
    let note = nested.join("note.md");
    fs::write(&note, "x").unwrap();
    let top = memory.join("top.md");
    fs::write(&top, "x").unwrap();
    fs::write(memory.join("untouched.md"), "x").unwrap();
    let scanned = |changed: &Path| {
        let (found, unreadable) = scan_paths(
            &config(home.path()),
            &[changed.to_path_buf()].into_iter().collect(),
        );
        assert!(unreadable.is_empty());
        let mut paths: Vec<_> = found.into_iter().map(|f| f.path).collect();
        paths.sort();
        paths
    };
    assert_eq!(scanned(&note), std::slice::from_ref(&note));
    assert_eq!(
        scanned(&memory),
        [note.clone(), top, memory.join("untouched.md")]
    );
}

#[test]
fn database_sidecars_name_the_database_for_its_capture_scheduler() {
    let home = tempfile::tempdir().unwrap();
    let config = config(home.path());
    let db = home.path().join(".codex/state_5.sqlite");
    for suffix in ["", "-wal", "-shm", "-journal"] {
        assert_eq!(
            database_path(
                &config,
                &db.with_file_name(format!("state_5.sqlite{suffix}"))
            ),
            Some(db.clone())
        );
    }
    assert_eq!(
        database_path(&config, &home.path().join(".codex/sessions/rollout.jsonl")),
        None
    );
    // Hermes declares its JSON trajectories and observer files at the same
    // origin as its databases; they are no database.
    let hermes = home.path().join(".hermes");
    assert_eq!(
        database_path(&config, &hermes.join("verification_evidence.db-wal")),
        Some(hermes.join("verification_evidence.db"))
    );
    for file in [
        "observability/nemo-relay/atif/run.json",
        "observability/nemo-relay/atof/run.jsonl",
    ] {
        assert_eq!(database_path(&config, &hermes.join(file)), None, "{file}");
    }
}

fn config(home: &Path) -> Config {
    Config {
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        roots: crate::Roots::new(home.to_owned()),
        workers: 1,
        reader_memory_bytes: 128 << 20,
        bytes_in_flight: 1 << 20,
        machine: "m".into(),
        host: "h".into(),
        chunk: 1 << 20,
        live_every: std::time::Duration::from_secs(2),
        capture_stall_after: crate::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: true,
    }
}

#[test]
fn scans_exactly_the_claude_code_layout() {
    let home = tempfile::tempdir().unwrap();
    let p = home.path().join(".claude/projects/-proj");
    fs::create_dir_all(p.join("s1/subagents/workflows/wf_1")).unwrap();
    fs::write(p.join("s1.jsonl"), "{}\n").unwrap();
    fs::write(p.join("s1/s1.jsonl"), "{}\n").unwrap();
    fs::write(p.join("s1/subagents/agent-a.jsonl"), "{}\n").unwrap();
    fs::write(p.join("s1/subagents/workflows/wf_1/agent-b.jsonl"), "{}\n").unwrap();
    fs::write(p.join("s1/subagents/workflows/wf_1/journal.jsonl"), "{}\n").unwrap();
    fs::write(p.join("notes.txt"), "x").unwrap();
    fs::write(p.join("s1/subagents/other.jsonl"), "{}\n").unwrap();
    fs::write(p.join("s1/other.jsonl"), "{}\n").unwrap();
    let scan = scan_with_file_counts(&config(home.path()));
    let (found, unreadable) = (scan.found, scan.unreadable);
    let names: Vec<_> = found
        .iter()
        .map(|f| f.path.strip_prefix(&p).unwrap().to_owned())
        .collect();
    let recognized: Vec<_> = found
        .iter()
        .filter(|f| recognize(f))
        .map(|f| f.path.strip_prefix(&p).unwrap().to_owned())
        .collect();
    assert_eq!(
        recognized,
        [
            PathBuf::from("s1/s1.jsonl"),
            PathBuf::from("s1/subagents/agent-a.jsonl"),
            PathBuf::from("s1/subagents/workflows/wf_1/agent-b.jsonl"),
            PathBuf::from("s1/subagents/workflows/wf_1/journal.jsonl"),
            PathBuf::from("s1.jsonl"),
        ]
    );
    let mut names = names;
    names.sort();
    assert_eq!(
        names,
        // `s1/other.jsonl` lies at a location but is no session the
        // origin claims: it is declined, not found.
        [
            PathBuf::from("s1/s1.jsonl"),
            PathBuf::from("s1/subagents/agent-a.jsonl"),
            PathBuf::from("s1/subagents/workflows/wf_1/agent-b.jsonl"),
            PathBuf::from("s1/subagents/workflows/wf_1/journal.jsonl"),
            PathBuf::from("s1.jsonl"),
        ]
    );
    assert!(unreadable.is_empty());
    let claude_roots: Vec<_> = roots(&config(home.path()))
        .into_iter()
        .filter(|root| root.path.starts_with(home.path().join(".claude")))
        .collect();
    assert_eq!(
        claude_roots,
        [
            WatchRoot {
                path: home.path().join(".claude"),
                recursive: true
            },
            WatchRoot {
                path: home.path().join(".claude/projects"),
                recursive: true
            },
        ]
    );
    assert!(roots(&config(home.path())).contains(&WatchRoot {
        path: home.path().to_path_buf(),
        recursive: false
    }));
}

#[test]
fn a_tool_directory_variable_moves_the_root() {
    let home = tempfile::tempdir().unwrap();
    let own = home.path().join(".config/claude");
    fs::create_dir_all(own.join("projects/-proj")).unwrap();
    fs::write(own.join("projects/-proj/s1.jsonl"), "{}\n").unwrap();
    let mut c = config(home.path());
    c.roots
        .tool_dirs
        .insert("CLAUDE_CONFIG_DIR".into(), own.clone());
    let found = scan_with_file_counts(&c).found;
    assert_eq!(found.len(), 1);
    assert!(found[0].path.starts_with(&own));
    let own_roots: Vec<_> = roots(&c)
        .into_iter()
        .filter(|root| root.path.starts_with(&own))
        .collect();
    assert_eq!(
        own_roots,
        [
            WatchRoot {
                path: own.clone(),
                recursive: true
            },
            WatchRoot {
                path: own.join("projects"),
                recursive: true
            },
        ]
    );
}

#[test]
fn classes_partition_files_and_rename_moves_class() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join(".codex");
    fs::create_dir_all(root.join("memories")).unwrap();
    fs::write(root.join("memories/guide.md"), "memory").unwrap();
    fs::write(root.join("auth.json"), "secret").unwrap();
    fs::write(root.join("novel.xyz"), "unknown").unwrap();
    let c = config(home.path());
    let first = scan_with_file_counts(&c);
    let names = |scan: &Scan| {
        scan.roots
            .iter()
            .find(|r| r.path_bytes == root.as_os_str().as_encoded_bytes())
            .unwrap()
            .entries
            .iter()
            .filter_map(|entry| entry.example.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&first), ["novel.xyz"]);
    let totals = |scan: &Scan, class| {
        coverage(scan)
            .iter()
            .filter(|row| row.root == root && row.class == class)
            .map(|row| row.files)
            .sum::<u64>()
    };
    assert_eq!(
        (
            totals(&first, Class::Collected),
            totals(&first, Class::Ignored),
            totals(&first, Class::Unrecognized)
        ),
        (1, 1, 1)
    );
    assert_eq!(
        coverage(&first).iter().map(|row| row.bytes).sum::<u64>(),
        19
    );
    assert!(
        coverage(&first)
            .iter()
            .all(|row| row.newest_mtime_ms.is_some())
    );
    fs::rename(
        root.join("memories/guide.md"),
        root.join("memories/guide.xyz"),
    )
    .unwrap();
    let second = scan_with_file_counts(&c);
    assert_eq!(
        (
            totals(&second, Class::Collected),
            totals(&second, Class::Ignored),
            totals(&second, Class::Unrecognized)
        ),
        (0, 1, 2)
    );
}

#[test]
fn root_follows_tool_variable_and_hermes_profiles_are_full_homes() {
    let home = tempfile::tempdir().unwrap();
    let own = home.path().join("custom-hermes");
    fs::create_dir_all(own.join("profiles/research/memories")).unwrap();
    fs::write(own.join("SOUL.md"), "context").unwrap();
    fs::write(own.join("profiles/research/memories/MEMORY.md"), "memory").unwrap();
    let mut c = config(home.path());
    c.roots.tool_dirs.insert("HERMES_HOME".into(), own.clone());
    let scan = scan_with_file_counts(&c);
    assert_eq!(scan.found.len(), 2);
    assert!(scan.found.iter().all(|file| file.path.starts_with(&own)));
    assert_eq!(coverage(&scan).iter().map(|row| row.files).sum::<u64>(), 2);
}

#[test]
fn a_symlinked_hermes_profile_is_not_followed_by_the_walk_or_its_coverage() {
    let home = tempfile::tempdir().unwrap();
    let own = home.path().join(".hermes");
    let outside = home.path().join("outside");
    fs::create_dir_all(own.join("profiles")).unwrap();
    fs::create_dir_all(outside.join("memories")).unwrap();
    fs::write(own.join("SOUL.md"), "context").unwrap();
    fs::write(outside.join("memories/MEMORY.md"), "memory").unwrap();
    std::os::unix::fs::symlink(&outside, own.join("profiles/linked")).unwrap();
    let scan = scan_with_file_counts(&config(home.path()));
    let found: Vec<_> = scan.found.iter().map(|file| file.path.clone()).collect();
    assert_eq!(found, [own.join("SOUL.md")]);
    let links: Vec<_> = coverage(&scan)
        .iter()
        .filter(|row| row.reason.as_deref() == Some("symbolic link is not followed"))
        .map(|row| (row.root.clone(), row.files))
        .collect();
    assert_eq!(links, [(own, 1)]);
    assert_eq!(coverage(&scan).iter().map(|row| row.files).sum::<u64>(), 2);
}

#[test]
fn known_locations_fully_recognized() {
    let home = tempfile::tempdir().unwrap();
    let c = config(home.path());
    let mut written = std::collections::BTreeSet::new();
    for tool in polylogue_sources::locations::TOOLS {
        for pattern in tool.locations.iter().map(|location| location.pattern) {
            let relative = pattern.replace("**", "nested").replace('*', "one");
            let path = c.root(tool.root).join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "{}").unwrap();
            written.insert(path);
        }
    }
    let scan = scan_with_file_counts(&c);
    let rows = coverage(&scan);
    let total = |class| {
        rows.iter()
            .filter(|row| row.class == class)
            .map(|row| row.files)
            .sum::<u64>()
    };
    // A file at a location whose origin does not claim `{}` is declined.
    assert_eq!(
        total(Class::Collected) + total(Class::Declined),
        written.len() as u64
    );
    assert_eq!(total(Class::Ignored), 0);
    let unknown: Vec<_> = rows
        .iter()
        .filter(|row| row.class == Class::Unrecognized)
        .collect();
    assert!(unknown.is_empty(), "{unknown:?}");
}

/// A checkout under the Claude Code home that no location names is the
/// user's own project, ignored with its reason by both walks.
#[test]
fn a_user_project_inside_claude_home_is_ignored_with_its_reason() {
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join(".claude/work");
    fs::create_dir_all(project.join(".git")).unwrap();
    fs::write(project.join(".git/HEAD"), "ref: refs/heads/main").unwrap();
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(project.join("src/main.rs"), "fn main() {}\n").unwrap();
    fs::write(project.join("code.jsonl"), "{}\n").unwrap();
    let c = config(home.path());
    let scan = scan_with_file_counts(&c);
    assert!(scan.found.is_empty());
    let entries = coverage(&scan);
    let mut rows: Vec<_> = entries
        .iter()
        .map(|row| {
            (
                row.class,
                row.pattern.as_str(),
                row.reason.as_deref(),
                row.files,
            )
        })
        .collect();
    rows.sort();
    assert_eq!(
        rows,
        [
            (
                Class::Ignored,
                "**",
                Some("user project under tool home"),
                2
            ),
            (Class::Ignored, ".git/**", Some("git metadata"), 1),
        ]
    );
    let changed = std::collections::BTreeSet::from([project]);
    assert!(scan_paths(&c, &changed).0.is_empty());
}

/// The projects folder being a git repository (a backup of the transcripts)
/// does not make the transcripts a user project: every file a location names
/// is collected, and only the git metadata is ignored.
#[test]
fn transcripts_inside_a_git_repository_are_collected() {
    let home = tempfile::tempdir().unwrap();
    let claude = home.path().join(".claude");
    let projects = claude.join("projects");
    fs::create_dir_all(projects.join(".git")).unwrap();
    fs::write(projects.join(".git/HEAD"), "ref: refs/heads/main").unwrap();
    let session = "0b5e8c1a-4d2f-4e6a-9c3b-1f2e3d4c5b6a";
    let transcripts = [
        projects.join(format!("-home-op-work/{session}.jsonl")),
        projects.join(format!("-home-op-work/{session}/subagents/agent-a1.jsonl")),
        projects.join("-home-op-notes/1c2d3e4f-5a6b-4c7d-8e9f-0a1b2c3d4e5f.jsonl"),
        projects.join("-home-op-work/sessions-index.json"),
    ];
    for path in &transcripts {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "{}\n").unwrap();
    }
    let c = config(home.path());
    let scan = scan_with_file_counts(&c);
    let found: Vec<_> = scan.found.iter().map(|f| f.path.clone()).collect();
    let mut expected = transcripts.to_vec();
    expected.sort();
    assert_eq!(found, expected);
    let entries = coverage(&scan);
    let ignored: Vec<_> = entries
        .iter()
        .filter(|row| row.class != Class::Collected)
        .map(|row| {
            (
                row.class,
                row.pattern.as_str(),
                row.reason.as_deref(),
                row.files,
            )
        })
        .collect();
    assert_eq!(
        ignored,
        [(Class::Ignored, ".git/**", Some("git metadata"), 1)]
    );
    let changed = std::collections::BTreeSet::from([projects.join("-home-op-work")]);
    let (found, _) = scan_paths(&c, &changed);
    let found: Vec<_> = found.into_iter().map(|f| f.path).collect();
    assert_eq!(found, expected[1..].to_vec());
}

#[test]
fn hidden_directories_need_a_named_location() {
    let location = |path: &str, pattern: &str| Matched::of(Path::new(path)).location(pattern);
    assert!(!location("brain/one/.private/entry.jsonl", "brain/**"));
    assert!(location("brain/one/.private", "brain/**"));
    assert!(location(
        "brain/one/.system_generated/logs/chunks/transcript/00000000.jsonl",
        "brain/*/.system_generated/**"
    ));
    assert!(!location(
        "brain/one/.system_generated/.cache/entry.jsonl",
        "brain/*/.system_generated/**"
    ));
    assert!(!location("projects/.hidden/s.jsonl", "projects/*/*.jsonl"));
    // An ignored entry matches whatever hidden directories the path holds.
    assert!(Matched::of(Path::new("cache/.nested/file")).path("cache/**"));
}

/// Locations reach files nested below them: a team's inboxes, the chunked
/// transcripts under an Antigravity conversation's generated directory. A
/// temporary directory is ignored whether or not its name is hidden.
#[test]
fn nested_side_files_are_collected_and_both_temporary_directories_ignored() {
    let home = tempfile::tempdir().unwrap();
    let conversation = "0b9d4e6c-0000-4000-8000-000000000001";
    for file in [
        ".claude/teams/alpha/config.json".to_owned(),
        ".claude/teams/alpha/inboxes/agent-a.json".to_owned(),
        format!(
            ".gemini/antigravity/brain/{conversation}/.system_generated/logs/chunks/transcript/00000000.jsonl"
        ),
        format!(".gemini/antigravity/brain/{conversation}/.system_generated/messages/0001.json"),
        ".codex/tmp/arg0/file".to_owned(),
        ".codex/.tmp/plugins/plugin.json".to_owned(),
        ".codex/.tmp/plugins.sha".to_owned(),
    ] {
        let path = home.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "{}\n").unwrap();
    }
    let scan = scan_with_file_counts(&config(home.path()));
    let mut rows: Vec<_> = coverage(&scan)
        .into_iter()
        .map(|row| {
            let root = row.root.strip_prefix(home.path()).unwrap().to_owned();
            (root, row.class, row.pattern, row.reason, row.files)
        })
        .collect();
    rows.sort();
    let row = |root: &str, class, pattern: &str, reason: Option<&str>, files| {
        (
            PathBuf::from(root),
            class,
            pattern.to_owned(),
            reason.map(str::to_owned),
            files,
        )
    };
    assert_eq!(
        rows,
        [
            row(".claude", Class::Collected, "teams/**/*.json", None, 2),
            row(".codex", Class::Ignored, ".tmp/**", Some("cache"), 2),
            row(".codex", Class::Ignored, "tmp/**", Some("cache"), 1),
            row(
                ".gemini/antigravity",
                Class::Collected,
                "brain/*/.system_generated/**",
                None,
                2
            ),
        ]
    );
    let side = |file: &str| {
        polylogue_sources::locations::tool_side_file(&home.path().join(file)).map(|side| {
            (
                side.tool,
                side.kind,
                side.session.map(|session| session.to_string()),
            )
        })
    };
    assert_eq!(
        side(&format!(
            ".gemini/antigravity/brain/{conversation}/.system_generated/messages/0001.json"
        )),
        Some((
            "antigravity",
            polylogue_sources::locations::SideKind::SessionFile,
            Some(format!("antigravity:{conversation}"))
        ))
    );
}

/// Discovery of the Morrow home finds each file the example lays out where
/// its tool writes it, under the origin that reads it.
#[test]
fn discovery_of_the_morrow_home_finds_every_laid_out_file() {
    let morrow = polylogue_testkit::Morrow::lay_out(polylogue_testkit::MorrowSet::Main);
    let mut found: Vec<_> = discover(&config(&morrow.home))
        .into_iter()
        .map(|file| {
            let path = file.path.strip_prefix(&morrow.home).unwrap();
            (path.to_str().unwrap().to_owned(), file.origin, file.kind)
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    let projects = ".claude/projects/-home-op-morrow";
    let subagents = format!("{projects}/7f3a2c10-0002-4000-8000-000000000002/subagents");
    let mut expected = [
        (
            format!("{projects}/7f3a2c10-0001-4000-8000-000000000001.jsonl"),
            "claude-code",
            FileKind::Watched,
        ),
        (
            format!("{subagents}/agent-a7f3a2c1000000003.jsonl"),
            "claude-code",
            FileKind::Watched,
        ),
        (
            format!("{subagents}/agent-a7f3a2c1000000003.meta.json"),
            "claude-code-side",
            FileKind::Watched,
        ),
        (
            format!("{projects}/7f3a2c10-0002-4000-8000-000000000002.jsonl"),
            "claude-code",
            FileKind::Watched,
        ),
        (
            format!("{projects}/7f3a2c10-0004-4000-8000-000000000004.jsonl"),
            "claude-code",
            FileKind::Watched,
        ),
        (
            ".codex/sessions/2026/10/05/rollout-2026-10-05T16-00-00-01a20000-0005-7000-8000-000000000005.jsonl".to_owned(),
            "codex",
            FileKind::Watched,
        ),
        (
            ".codex/sessions/2026/10/06/rollout-2026-10-06T09-30-00-01a20000-0006-7000-8000-000000000006.jsonl".to_owned(),
            "codex",
            FileKind::Watched,
        ),
        (
            ".codex/state_5.sqlite".to_owned(),
            "codex-database",
            FileKind::ToolDatabase,
        ),
        (
            ".local/state/polylogue/hooks/4104.ndjson".to_owned(),
            "hook-spool",
            FileKind::Watched,
        ),
    ];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(found, expected);
}

#[test]
fn completed_walk_distinguishes_accessible_empty_absent_and_unavailable_roots() {
    use polylogue_model::capture::Accessibility;
    let home = polylogue_testkit::ClaudeHome::new();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.home.clone());
    std::fs::create_dir_all(home.home.join(".codex")).unwrap();
    // A self-referential symlink is a real metadata failure even as root.
    std::os::unix::fs::symlink(".gemini", home.home.join(".gemini")).unwrap();
    let scan = scan_with_file_counts(&config);
    let root = |name: &str| {
        scan.roots
            .iter()
            .find(|root| root.path_bytes == home.home.join(name).as_os_str().as_encoded_bytes())
            .unwrap()
    };
    assert_eq!(root(".codex").status, Accessibility::Accessible);
    assert!(root(".codex").entries.is_empty());
    assert_eq!(root(".gemini").status, Accessibility::Unavailable);
    assert_eq!(
        root(".gemini").unavailable_paths,
        [home
            .home
            .join(".gemini")
            .as_os_str()
            .as_encoded_bytes()
            .to_vec()]
    );
    assert_eq!(root(".grok").status, Accessibility::Absent);
}

#[test]
fn unknown_directories_share_a_bounded_bucket_and_links_are_explicitly_ignored() {
    let home = polylogue_testkit::ClaudeHome::new();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.home.clone());
    let root = home.home.join(".codex");
    std::fs::create_dir_all(root.join("sessions")).unwrap();
    for i in 0..20 {
        let path = root.join(format!("unknown-{i}/file.dat"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"unknown").unwrap();
    }
    let external = home.dir.path().join("external");
    std::fs::create_dir(&external).unwrap();
    std::fs::write(external.join("rollout-outside.jsonl"), b"{}\n").unwrap();
    let directory_link = root.join("sessions/linked");
    let file_link = root.join("sessions/rollout-linked.jsonl");
    std::os::unix::fs::symlink(&external, &directory_link).unwrap();
    std::os::unix::fs::symlink(external.join("rollout-outside.jsonl"), &file_link).unwrap();
    let scan = scan_with_file_counts(&config);
    let entries = coverage(&scan);
    let unknown = entries
        .iter()
        .filter(|row| row.root == root && row.class == Class::Unrecognized)
        .collect::<Vec<_>>();
    assert_eq!(unknown.len(), 1);
    assert_eq!(unknown[0].files, 20);
    assert_eq!(unknown[0].bytes, 140);
    let ignored = entries
        .iter()
        .filter(|row| {
            row.root == root
                && row.class == Class::Ignored
                && row.reason.as_deref() == Some("symbolic link is not followed")
        })
        .collect::<Vec<_>>();
    assert_eq!(ignored.len(), 1);
    assert_eq!(ignored[0].files, 2);
    assert!(
        scan.found
            .iter()
            .all(|f| !f.path.starts_with(&directory_link) && f.path != file_link)
    );
    let (found, _) = scan_paths(
        &config,
        &std::collections::BTreeSet::from([directory_link, file_link]),
    );
    assert!(found.is_empty());
}

/// A changed file and a full walk are judged by one rule: a look at one path
/// finds exactly the files the walk finds at and beneath it, for every file
/// and directory of a home that holds each class of file.
#[test]
fn a_look_at_any_changed_path_finds_what_the_walk_finds_there() {
    let morrow = polylogue_testkit::Morrow::lay_out(polylogue_testkit::MorrowSet::Main);
    let home = &morrow.home;
    let external = home.join("elsewhere");
    for (path, content) in [
        // At a location, and ignored: git metadata and a database sidecar.
        (".claude/projects/-home-op-morrow/.git/old.jsonl", "{}\n"),
        (".hermes/state.db-wal", "x"),
        (".hermes/profiles/side/state.db", "x"),
        (".hermes/profiles/side/memories/note.md", "remember"),
        // A checkout no location names, and one inside a location.
        (".claude/work/.git/HEAD", "ref: refs/heads/main"),
        (".claude/work/code.jsonl", "{}\n"),
        (".claude/memory/.git/HEAD", "ref: refs/heads/main"),
        (".claude/memory/note.md", "remember"),
        // Hidden directories, a directory of its own inside another's.
        (".claude/plans/.cache/plan.md", "no"),
        (
            ".gemini/antigravity/brain/1/.system_generated/logs/a",
            "log",
        ),
        (".gemini/antigravity/cache/a", "cached"),
        (".gemini/history/p/.git/objects/ab/cd", "object"),
        (".gemini/history/p/.git/config", "config"),
        // Program files and a name nothing knows.
        (".codex/worktrees/w/AGENTS.md", "no"),
        (".codex/new-thing/a.dat", "unknown"),
        ("elsewhere/rollout-outside.jsonl", "{}\n"),
    ] {
        let path = home.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }
    std::os::unix::fs::symlink(&external, home.join(".codex/sessions/linked")).unwrap();
    std::os::unix::fs::symlink(&external, home.join(".claude/todos")).unwrap();
    fs::write(home.join(".codex/AGENTS.md"), "instructions").unwrap();
    std::os::unix::fs::symlink("AGENTS.md", home.join(".codex/AGENTS.override.md")).unwrap();

    let config = config(home);
    let files = |found: &[FoundFile]| -> Vec<(PathBuf, &'static str)> {
        found
            .iter()
            .map(|file| (file.path.clone(), file.origin.name))
            .collect()
    };
    let walked = files(&scan_with_file_counts(&config).found);
    let mut pending = vec![
        home.clone(),
        home.join(".claude/todos/rollout-outside.jsonl"),
    ];
    let mut looked = 0;
    while let Some(path) = pending.pop() {
        looked += 1;
        let (mut found, unreadable) = scan_paths(&config, &BTreeSet::from([path.clone()]));
        assert!(unreadable.is_empty(), "{unreadable:?}");
        // The walk reads a file to learn whether its origin claims it;
        // capture asks that of a changed file.
        found.retain(|file| file.path.is_symlink() || recognize(file));
        let expected: Vec<_> = walked
            .iter()
            .filter(|(file, _)| file.starts_with(&path))
            .cloned()
            .collect();
        assert_eq!(files(&found), expected, "{}", path.display());
        if !path.is_symlink() && path.is_dir() {
            pending.extend(fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
        }
    }
    assert!(looked > 60 && walked.len() > 12, "{looked} {walked:?}");
}

/// A file at a location its origin does not claim is declined, not
/// collected, and capture is not handed it; unmatched files are counted by
/// top directory and extension (docs/capture.md, Every file in one class).
#[test]
fn a_located_file_its_origin_declines_is_not_counted_as_collected() {
    let home = polylogue_testkit::ClaudeHome::new();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.home.clone());
    let root = home.home.join(".claude");
    let write = |relative: &str, body: &[u8]| {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        path
    };
    let valid = write(
        "projects/-home-op-w/5f0c1d2e-0000-4000-8000-00000000000a.jsonl",
        b"{\"type\":\"user\"}\n",
    );
    let broken = write(
        "projects/-home-op-w/5f0c1d2e-0000-4000-8000-00000000000b.jsonl",
        b"not json\n",
    );
    write("stray/a.bin", b"12");
    write("stray/b.bin", b"345");
    write("stray/c.txt", b"6");
    write("notes.md", b"78");
    let scan = scan_with_file_counts(&config);
    assert!(scan.found.iter().any(|f| f.path == valid));
    assert!(scan.found.iter().all(|f| f.path != broken));
    let recorded = scan
        .roots
        .iter()
        .find(|walked| walked.path_bytes == root.as_os_str().as_encoded_bytes())
        .unwrap();
    let origins: Vec<_> = recorded
        .entries
        .iter()
        .filter_map(|entry| entry.origin.as_deref().map(|origin| (entry.class, origin)))
        .collect();
    assert_eq!(
        origins,
        [
            (Class::Collected, "claude-code"),
            (Class::Declined, "claude-code"),
        ]
    );
    let rows: Vec<_> = coverage(&scan)
        .into_iter()
        .filter(|row| row.root == root && row.class != Class::Ignored)
        .map(|row| (row.class, row.pattern, row.reason, row.files, row.bytes))
        .collect();
    let unmatched = Some("no declared collection or ignore pattern matched".to_owned());
    for expected in [
        (
            Class::Collected,
            "projects/*/*.jsonl".to_owned(),
            None,
            1,
            16,
        ),
        (
            Class::Declined,
            "projects/*/*.jsonl".to_owned(),
            Some("content does not match the claude-code format".to_owned()),
            1,
            9,
        ),
        (
            Class::Unrecognized,
            "stray/**/*.bin".to_owned(),
            unmatched.clone(),
            2,
            5,
        ),
        (
            Class::Unrecognized,
            "stray/**/*.txt".to_owned(),
            unmatched.clone(),
            1,
            1,
        ),
        (
            Class::Unrecognized,
            "*.md".to_owned(),
            unmatched.clone(),
            1,
            2,
        ),
    ] {
        assert!(rows.contains(&expected), "{expected:?} in {rows:?}");
    }
}

/// Codex's ignored list applies in its SQLite home as in its home: its
/// databases are collected there and its diagnostic and derived databases
/// are ignored with their reasons, none unrecognized (docs/capture.md,
/// Roots, locations and the ignored list).
#[test]
fn codex_s_sqlite_home_is_classified_with_codex_s_ignored_list() {
    let home = polylogue_testkit::ClaudeHome::new();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.home.clone());
    let sqlite = home.dir.path().join("state/codex-sqlite");
    config
        .roots
        .tool_dirs
        .insert("CODEX_SQLITE_HOME".into(), sqlite.clone());
    let codex = home.home.join(".codex");
    for (dir, name) in [
        (&sqlite, "state_5.sqlite"),
        (&sqlite, "state_5.sqlite-wal"),
        (&sqlite, "logs_2.sqlite"),
        (&sqlite, "logs_2.sqlite-shm"),
        (&sqlite, "thread_history_1.sqlite"),
        (&codex, "log/codex-tui.log"),
    ] {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }
    let scan = scan_with_file_counts(&config);
    assert!(
        scan.found
            .iter()
            .any(|f| f.path == sqlite.join("state_5.sqlite"))
    );
    let mut rows: Vec<_> = coverage(&scan)
        .into_iter()
        .filter(|row| row.root == sqlite || row.root == codex)
        .map(|row| (row.class, row.pattern, row.reason, row.files))
        .collect();
    rows.sort();
    let ignored = |pattern: &str, reason: &str, files| {
        (
            Class::Ignored,
            pattern.to_owned(),
            Some(reason.to_owned()),
            files,
        )
    };
    assert_eq!(
        rows,
        [
            (Class::Collected, "state_*.sqlite".to_owned(), None, 1),
            (
                Class::Collected,
                "thread_history_*.sqlite".to_owned(),
                None,
                1
            ),
            ignored("**/*-shm", "database sidecar", 1),
            ignored("**/*-wal", "database sidecar", 1),
            ignored("log/**", "diagnostic log", 1),
            ignored("logs_*.sqlite*", "diagnostic log", 1),
        ]
    );
}

#[test]
fn reconciliation_reuses_classification_for_unchanged_known_files() {
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join(".claude/projects/-w");
    std::fs::create_dir_all(&project).unwrap();
    let tracked = project.join("tracked.jsonl");
    // Unrecognized bytes: origin.claims() would decline this file if called.
    std::fs::write(&tracked, b"not json\n").unwrap();
    let facts = polylogue_store::FileFacts::of(&std::fs::metadata(&tracked).unwrap());
    let cc = polylogue_sources::origin::by_name("claude-code").unwrap();
    let known = KnownFiles::from([(tracked.clone(), (cc.name, facts))]);
    let scan = || {
        let running = AtomicBool::new(false);
        scan_with_known(&config(home.path()), &known, &running).expect("not stopped")
    };

    // Unchanged known file reuses classification without reading its header.
    let first = scan();
    assert!(first.matching.iter().any(|f| f.path == tracked));

    // A newly added valid file beside it is still discovered normally.
    let added = project.join("added.jsonl");
    std::fs::write(
        &added,
        b"{\"type\":\"user\",\"uuid\":\"u1\",\"sessionId\":\"s1\",\"message\":{\"role\":\"user\",\"content\":\"hi\"}}\n",
    )
    .unwrap();
    let second = scan();
    assert!(second.matching.iter().any(|f| f.path == tracked));
    assert!(second.scan.found.iter().any(|f| f.path == added));

    // Modifying the tracked file invalidates its facts and re-runs origin.claims().
    std::fs::write(&tracked, b"still not json and longer\n").unwrap();
    let third = scan();
    assert!(third.matching.is_empty());
    assert!(!third.scan.found.iter().any(|f| f.path == tracked));
    assert!(third.scan.found.iter().any(|f| f.path == added));
}

/// A declared file that cannot be read is reported under its own path, its
/// root's other files continue, and a declined file repaired in place
/// becomes collected and readable on the next pass of the same engine
/// (docs/capture.md, Every file in one class).
#[test]
fn an_unreadable_declared_file_is_isolated_and_a_repaired_one_becomes_collected() {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;
    let w = polylogue_testkit::ClaudeHome::new();
    std::fs::create_dir_all(w.file("x").parent().unwrap()).unwrap();
    w.append(
        "5f0c1d2e-0000-4000-8000-00000000000a.jsonl",
        &polylogue_testkit::claude_user("u1", "valid-one", "readable neighbour"),
    );
    let broken = w.file("5f0c1d2e-0000-4000-8000-00000000000b.jsonl");
    std::fs::write(&broken, b"not json\n").unwrap();
    let locked = w.file("5f0c1d2e-0000-4000-8000-00000000000c.jsonl");
    std::fs::write(&locked, polylogue_testkit::claude_user("u3", "locked", "x")).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    // Opening a mode-0 file succeeds only for a privileged user.
    let enforced = std::fs::File::open(&locked).is_err();
    let (mut e, _lock) = crate::import::tests::engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(
        pass.errors.is_empty() && pass.unreadable_roots.is_empty(),
        "{pass:?}"
    );
    assert_eq!(w.texts("valid-one"), ["readable neighbour"]);
    let classes = |scan: &Scan| {
        let mut rows: Vec<_> = coverage(scan)
            .into_iter()
            .filter(|row| row.pattern == "projects/*/*.jsonl")
            .map(|row| (row.class, row.reason, row.files))
            .collect();
        rows.sort();
        rows
    };
    let scan = scan_with_file_counts(&e.config);
    if enforced {
        assert!(scan.unreadable.is_empty(), "{:?}", scan.unreadable);
        assert!(scan.roots.iter().any(|root| {
            root.unavailable_paths
                .iter()
                .any(|path| path == locked.as_os_str().as_bytes())
        }));
        assert!(scan.errors.is_empty(), "{:?}", scan.errors);
        assert!(classes(&scan).iter().any(|(class, reason, files)| {
            *class == Class::Declined
                && *files == 1
                && reason.as_deref().is_some_and(|text| {
                    text.contains("Permission denied") && text.contains(&*locked.to_string_lossy())
                })
        }));
        // Only the root holding the unreadable file is incomplete.
        let incomplete: Vec<_> = scan
            .roots
            .iter()
            .filter(|root| root.status == Accessibility::Incomplete)
            .map(|root| PathBuf::from(std::ffi::OsStr::from_bytes(&root.path_bytes)))
            .collect();
        assert_eq!(incomplete.len(), 1, "{incomplete:?}");
        assert!(locked.starts_with(&incomplete[0]));
    }
    assert!(classes(&scan).contains(&(
        Class::Declined,
        Some("content does not match the claude-code format".to_owned()),
        1
    )));
    // Repaired in place: the same engine collects it and reads its session.
    std::fs::write(
        &broken,
        polylogue_testkit::claude_user("u2", "repaired", "now readable"),
    )
    .unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o644)).unwrap();
    e.run_until_idle().unwrap();
    assert_eq!(w.texts("repaired"), ["now readable"]);
    let scan = scan_with_file_counts(&e.config);
    assert_eq!(classes(&scan), [(Class::Collected, None, 3)]);
}

#[test]
fn polylogue_own_and_earlier_state_files_are_ignored_and_an_unmatched_spool_stays_unrecognized() {
    let home = polylogue_testkit::ClaudeHome::new();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.home.clone());
    let state = config.state_dir();
    let write = |relative: &str, body: &[u8]| {
        let path = state.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
    };
    write("hooks/4104.ndjson", b"{\"event\":\"x\"}\n");
    // What the daemon, the browser host and the Drive collector keep.
    write("daemon.lock", b"");
    write("browser-capture/chatgpt/c1.lock", b"");
    write("drive/token.json", b"{}");
    write("drive/ai-studio/.pending/p1.json", b"{}");
    // What an earlier Polylogue left behind.
    write("index.sqlite", b"x");
    write("runs.json", b"[]");
    write("mcp-call-log/a1/1.json", b"{}");
    write("backup-attestations/k/1.key", b"k");
    write("hooks/.writers/12", b"");
    // A spool whose name no declared pattern knows stays visible.
    write("hooks/4105.jsonl", b"{}\n");
    write("new-spool/a.jsonl", b"{}\n");
    let scan = scan_with_file_counts(&config);
    let rows: Vec<_> = coverage(&scan)
        .into_iter()
        .filter(|row| row.root == state)
        .map(|row| (row.class, row.pattern, row.files))
        .collect();
    let unrecognized: Vec<_> = rows
        .iter()
        .filter(|(class, ..)| *class == Class::Unrecognized)
        .map(|(_, pattern, files)| (pattern.as_str(), *files))
        .collect();
    assert_eq!(
        unrecognized,
        [("hooks/**/*.jsonl", 1), ("new-spool/**/*.jsonl", 1)]
    );
    let ignored: u64 = rows
        .iter()
        .filter(|(class, ..)| *class == Class::Ignored)
        .map(|(_, _, files)| *files)
        .sum();
    assert_eq!(ignored, 9);
}

#[test]
fn instruction_aliases_are_limited_to_declared_files_in_the_configured_home() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join("configured");
    fs::create_dir_all(&root).unwrap();
    let target = root.join("AGENTS.md");
    let alias = root.join("AGENTS.override.md");
    let mut config = config(home.path());
    config
        .roots
        .tool_dirs
        .insert("CODEX_HOME".into(), root.clone());
    fs::write(&target, "context").unwrap();
    std::os::unix::fs::symlink("AGENTS.md", &alias).unwrap();
    let found = || {
        let walk = scan_with_file_counts(&config)
            .found
            .iter()
            .any(|f| f.path == alias);
        let changed = scan_paths(&config, &std::collections::BTreeSet::from([alias.clone()]))
            .0
            .iter()
            .any(|f| f.path == alias);
        (walk, changed)
    };
    assert_eq!(found(), (true, true));
    fs::remove_file(&alias).unwrap();
    fs::write(root.join("other.txt"), "unrelated").unwrap();
    std::os::unix::fs::symlink("other.txt", &alias).unwrap();
    assert_eq!(found(), (false, false));
    fs::remove_file(&alias).unwrap();
    fs::write(home.path().join("AGENTS.md"), "outside").unwrap();
    std::os::unix::fs::symlink("../AGENTS.md", &alias).unwrap();
    assert_eq!(found(), (false, false));
}

#[test]
fn a_symlinked_claude_project_is_not_a_second_transcript_source() {
    let home = tempfile::tempdir().unwrap();
    let projects = home.path().join(".claude/projects");
    let project = projects.join("sample");
    fs::create_dir_all(&project).unwrap();
    let file = project.join("s1.jsonl");
    fs::write(
        &file,
        "{\"type\":\"user\",\"message\":{\"content\":\"hi\"}}\n",
    )
    .unwrap();
    std::os::unix::fs::symlink(&project, projects.join("linked")).unwrap();
    let scan = scan_with_file_counts(&config(home.path()));
    assert_eq!(scan.found.len(), 1);
    assert_eq!(scan.found[0].path, file);
    assert!(coverage(&scan).iter().any(|row| row.reason.as_deref()
        == Some("symbolic link is not followed")
        && row.files == 1));
}

#[test]
fn discovery_json_preserves_non_utf8_paths() {
    use std::os::unix::ffi::OsStrExt;
    let file = DiscoveredFile {
        path: std::ffi::OsStr::from_bytes(b"/p/\xff").into(),
        origin: "test",
        bytes: 42,
        modified_ms: None,
        kind: FileKind::Watched,
    };
    let value = serde_json::to_value(file).unwrap();
    assert_eq!(value["path_hex"], "2f702fff");
    assert!(value["path"].is_null());
}

#[test]
fn a_file_removed_between_listing_and_recognition_is_not_a_gap() {
    let home = tempfile::tempdir().unwrap();
    let config = config(home.path());
    let root = home.path().join(".claude");
    let file = root.join("projects/-sample/temporary.jsonl");
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(
        &file,
        polylogue_testkit::claude_user("u", "temporary", "test"),
    )
    .unwrap();
    let pause = polylogue_store::fault::pause("source.walk", root.to_string_lossy());
    let walk = std::thread::spawn(move || scan_with_file_counts(&config));
    pause.wait().unwrap();
    fs::remove_file(file).unwrap();
    pause.release();
    let scan = walk.join().unwrap();
    assert!(scan.errors.is_empty() && scan.unreadable.is_empty());
    assert!(coverage(&scan).iter().all(|row| row.root != root));
}

/// A stop ends the search at the next file, and what it found so far is not
/// taken for every file there is.
#[test]
fn a_stopped_walk_ends_and_gives_nothing() {
    let home = tempfile::tempdir().unwrap();
    let config = config(home.path());
    let root = home.path().join(".claude");
    let project = root.join("projects/-sample");
    fs::create_dir_all(&project).unwrap();
    for name in ["one", "two"] {
        let line = polylogue_testkit::claude_user("u", name, "test");
        fs::write(project.join(format!("{name}.jsonl")), line).unwrap();
    }
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let pause = polylogue_store::fault::pause("source.walk", root.to_string_lossy());
    let walk = std::thread::spawn({
        let stop = std::sync::Arc::clone(&stop);
        move || scan_with_known(&config, &KnownFiles::new(), &stop).is_none()
    });
    pause.wait().unwrap();
    stop.store(true, Ordering::Relaxed);
    pause.release();
    assert!(walk.join().unwrap());
}

/// A provider's record that another program retrieved is read together with
/// its description and never before it (docs/capture.md, cloud sessions).
#[test]
fn a_retrieved_record_waits_for_its_description() {
    use polylogue_testkit::cloud;
    let home = tempfile::tempdir().unwrap();
    let c = config(home.path());
    let snapshots = home.path().join(".local/state/polylogue/cloud/snapshots");
    let place = "codex/019b8d99-6900-7000-8000-0000000000a1/2026-12-20T10-00-00Z-0123456789ab.md";
    let bytes = b"# Codex conversation\n\n## User\n\nList the open tasks.\n";
    let record = cloud::retrieve(&snapshots, place, bytes);
    let paths = |found: &[FoundFile]| -> Vec<PathBuf> {
        found.iter().map(|file| file.path.clone()).collect()
    };
    let changed = |path: &Path| paths(&scan_paths(&c, &BTreeSet::from([path.to_owned()])).0);
    let reasons = |scan: &Scan| -> Vec<Option<String>> {
        coverage(scan)
            .into_iter()
            .filter(|row| row.class == Class::Declined)
            .map(|row| row.reason)
            .collect()
    };

    let scan = scan_with_file_counts(&c);
    assert!(scan.found.is_empty());
    assert_eq!(
        reasons(&scan),
        [Some("its description has not arrived".to_owned())]
    );

    // Its arrival brings the record it is about, without another walk.
    let description = record.with_extension("md.json");
    let written = cloud::description(place, "2026-12-20T10:00:00Z", bytes, &serde_json::json!({}));
    cloud::describe(&record, &written);
    let both = [record.clone(), description.clone()];
    assert_eq!(changed(&description), both);
    assert_eq!(changed(&record), both);
    let scan = scan_with_file_counts(&c);
    assert_eq!(paths(&scan.found), both);
    assert!(reasons(&scan).is_empty());

    // Other bytes than those it describes are not read as that session's.
    fs::write(&record, b"# Codex conversation\n").unwrap();
    let scan = scan_with_file_counts(&c);
    assert!(scan.found.is_empty());
    let differs = Some("its bytes are not those its description names".to_owned());
    assert_eq!(reasons(&scan), [differs.clone(), differs]);
}

/// A directory one of Polylogue's settings names is expected to be there.
/// Its default is only used once something writes there.
#[test]
fn a_missing_directory_is_a_fault_only_when_a_setting_names_it() {
    let home = tempfile::tempdir().unwrap();
    let mut c = config(home.path());
    let scan = scan_with_file_counts(&c);
    assert!(scan.errors.is_empty() && scan.unreadable.is_empty());

    let variable = polylogue_sources::cloud_session::ROOT.env.unwrap();
    // One elsewhere, and one inside Polylogue's own state directory, which
    // has its coverage already.
    for named in ["delivered/sessions", ".local/state/polylogue/handed-over"] {
        let named = home.path().join(named);
        c.roots.tool_dirs.insert(variable.into(), named.clone());
        c.roots.named = [named.clone()].into();
        let status = |scan: &Scan| {
            scan.roots
                .iter()
                .find(|root| root.path_bytes == named.as_os_str().as_encoded_bytes())
                .unwrap()
                .status
        };
        let scan = scan_with_file_counts(&c);
        assert_eq!(status(&scan), Accessibility::Unavailable);
        assert_eq!(scan.unreadable, std::slice::from_ref(&named));
        assert_eq!(scan.errors.len(), 1);
        assert!(
            scan.errors[0]
                .to_string()
                .contains("a setting names this directory"),
            "{}",
            scan.errors[0]
        );

        fs::create_dir_all(&named).unwrap();
        let scan = scan_with_file_counts(&c);
        assert_eq!(status(&scan), Accessibility::Accessible);
        assert!(scan.errors.is_empty() && scan.unreadable.is_empty());
    }
}
