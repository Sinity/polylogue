use super::cold::StopAt;
use super::cold::measurement::{self, Observation};
use super::inventory::{self, Row};
use super::sample::{self, Part};
use super::*;
use std::collections::{BTreeMap, BTreeSet};

fn row(rel: &str, origin: &str, era: &str, bytes: u64) -> Row {
    Row {
        rel: rel.into(),
        origin: origin.into(),
        export: false,
        bytes,
        era: era.into(),
        group: inventory::group_of(rel),
        database: false,
        compression: inventory::compression_of(rel),
        modified_unix: 0,
        provider: None,
        messages: None,
        import_origin: None,
    }
}

fn export_row(rel: &str, provider: &str, bytes: u64, modified_unix: u64) -> Row {
    Row {
        export: true,
        origin: "export".into(),
        provider: Some(provider.into()),
        modified_unix,
        ..row(rel, "export", "2025H1", bytes)
    }
}

// Results and the command line.

/// The bench command a parsed command line holds.
fn bench_of(cli: crate::Cli) -> Bench {
    match cli {
        crate::Cli::Bench(bench) => *bench,
        _ => panic!("not a bench command"),
    }
}

#[test]
fn a_results_file_reads_back_and_is_never_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let mut figures = results::Figures::default();
    figures.work("cpu_seconds", Some(2.5));
    figures.time("wall_seconds", Some(f64::NAN));
    let written = results::Results {
        workload: "cold",
        run: "cold-1".into(),
        binary: json!({}),
        sample: json!({"manifest_hash": "h"}),
        conditions: json!({"wrapper": "none"}),
        outcome: "completed".into(),
        quiet: Some(true),
        figures,
        detail: json!({}),
    };
    let path = written.write(dir.path()).unwrap();
    let read = results::read(&path).unwrap();
    assert_eq!(read.workload, "cold");
    assert_eq!(read.figures.get("cpu_seconds"), Some(2.5));
    // A value that is not a number is recorded as unknown.
    assert_eq!(read.figures.get("wall_seconds"), None);
    assert!(written.write(dir.path()).is_err());
}

#[test]
fn percentiles_use_the_nearest_rank() {
    let values: Vec<f64> = (1..=20).map(f64::from).collect();
    assert_eq!(results::percentiles(&values), Some((10.0, 19.0, 20.0)));
    assert_eq!(results::percentiles(&[]), None);
}

#[test]
fn run_names_sort_in_the_order_runs_started() {
    let first = run_id("cold");
    let second = run_id("cold");
    assert!(first < second, "{first} {second}");
}

#[test]
fn a_pair_needs_two_labelled_builds() {
    assert_eq!(
        labelled("base=/bin/a").unwrap(),
        ("base".to_owned(), PathBuf::from("/bin/a"))
    );
    for bad in ["base", "=/bin/a", "base=", "../base=/bin/a", "a b=/bin/a"] {
        assert!(labelled(bad).is_err(), "{bad}");
    }
}

#[test]
fn paired_hooks_require_a_positive_sample() {
    use clap::Parser;
    let parse = |count| {
        crate::Cli::try_parse_from([
            "xtask",
            "bench",
            "pair",
            "--before",
            "a=/a",
            "--after",
            "b=/b",
            "--out",
            "/o",
            "hook",
            "--repetitions",
            count,
        ])
    };
    assert!(parse("0").is_err());
    let BenchCommand::Pair {
        workload: Workload::Hook(args),
        ..
    } = bench_of(parse("7").unwrap()).command
    else {
        panic!("expected paired hooks")
    };
    assert_eq!(args.repetitions.get(), 7);
}

#[test]
fn pairs_alternate_which_build_runs_first() {
    let orders: Vec<bool> = (0..4).map(|i| base_first("pair-x", i)).collect();
    assert_eq!(orders, [orders[0], !orders[0], orders[0], !orders[0]]);
}

#[test]
fn pair_and_profile_take_a_workload_with_its_own_options() {
    use clap::Parser;
    let parsed = crate::Cli::try_parse_from([
        "xtask",
        "bench",
        "pair",
        "--before",
        "a=/x",
        "--after",
        "b=/y",
        "--out",
        "/o",
        "restart",
        "--sample",
        "/s",
        "--at",
        "stored:0.5",
        "--at",
        "doing:import",
    ])
    .unwrap();
    let Bench {
        command:
            BenchCommand::Pair {
                workload: Workload::Restart(args),
                pairs,
                ..
            },
        ..
    } = bench_of(parsed)
    else {
        panic!("a pair of restarts");
    };
    assert_eq!(pairs, 6);
    assert_eq!(
        args.at,
        [StopAt::Stored(0.5), StopAt::Doing("import".into())]
    );
    assert!(
        crate::Cli::try_parse_from([
            "xtask", "bench", "profile", "--tool", "samply", "cold", "--sample", "/s"
        ])
        .is_ok()
    );
    assert!(crate::Cli::try_parse_from(["xtask", "bench", "restart", "--sample", "/s"]).is_err());
    let Bench {
        command: BenchCommand::Reindex(reindex),
        ..
    } = bench_of(
        crate::Cli::try_parse_from([
            "xtask",
            "bench",
            "reindex",
            "--at",
            "messages:5",
            "--archive",
            "/a",
            "--sample",
            "/s",
        ])
        .unwrap(),
    )
    else {
        panic!("a reindex");
    };
    assert_eq!(
        reindex
            .at
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        ["messages:5"]
    );
    assert_eq!(reindex.index, ["index", "index.db*", "search-*"]);
}

#[test]
fn a_split_index_is_measured_and_copied_without_sharing_its_writes() {
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("source");
    let index = cold::place_index(&archive, dir.path(), "reindex").unwrap();
    std::fs::write(archive.join("index/index.db"), b"original index").unwrap();
    std::fs::write(archive.join("lock"), b"").unwrap();
    assert_eq!(cold::entry_sizes(&archive)["index"], 14);
    let reader = dir.path().join("reader");
    let reader_index = cold::copy_archive(&archive, &reader, Some((dir.path(), "reader")))
        .unwrap()
        .unwrap();
    assert_ne!(reader_index.path(), index.path());
    assert_eq!(
        reader.join("index").canonicalize().unwrap(),
        reader_index.path()
    );
    std::fs::write(reader.join("index/index.db"), b"reader index").unwrap();
    assert_eq!(
        std::fs::read(index.path().join("index.db")).unwrap(),
        b"original index"
    );
    drop(index);
    assert_eq!(
        std::fs::read(reader.join("index/index.db")).unwrap(),
        b"reader index"
    );
}

#[test]
fn a_reindex_copies_only_the_record_and_other_non_index_files() {
    let dir = tempfile::tempdir().unwrap();
    // A copy of a daemon-created archive on Btrfs should inherit the same
    // setting on the database itself. Other hosts still check the contents.
    let with_flag = std::process::Command::new("chattr")
        .args(["+C", "--"])
        .arg(dir.path())
        .output()
        .is_ok_and(|result| result.status.success());
    for name in ["archive.db", "index.db", "index.db-wal", "blobs"] {
        fs::write(dir.path().join(name), b"x").unwrap();
    }
    fs::create_dir(dir.path().join("search-0")).unwrap();
    fs::write(dir.path().join("search-0/postings"), b"x").unwrap();
    let patterns: Vec<String> = ["index", "index.db*", "search-*"]
        .map(String::from)
        .to_vec();
    let tmp = tempfile::tempdir().unwrap();
    let copy = tmp.path().join("archive");
    assert_eq!(
        cold::copy_without_index(dir.path(), &copy, &patterns).unwrap(),
        ["index.db", "index.db-wal", "search-0"]
    );
    for name in ["archive.db", "blobs"] {
        assert_eq!(fs::read(copy.join(name)).unwrap(), b"x");
    }
    for name in ["index.db", "index.db-wal", "search-0"] {
        assert!(dir.path().join(name).exists());
        assert!(!copy.join(name).exists());
    }
    // An archive kept without its index is the stored record already.
    let again = tmp.path().join("again");
    assert!(
        cold::copy_without_index(&copy, &again, &patterns)
            .unwrap()
            .is_empty()
    );
    assert_eq!(fs::read(again.join("archive.db")).unwrap(), b"x");
    assert_eq!(cold::no_cow_flag(&again.join("index.db")), None);
    if with_flag && cold::no_cow_flag(&dir.path().join("archive.db")) == Some(true) {
        assert_eq!(cold::no_cow_flag(&again.join("archive.db")), Some(true));
        // Check a new index file as well as the copied database.
        fs::write(again.join("index.db"), b"index").unwrap();
        assert_eq!(cold::no_cow_flag(&again.join("index.db")), Some(true));
    }
    assert!(cold::index_entry("index", "index") && !cold::index_entry("indexes", "index"));
}

#[test]
fn a_reparse_takes_a_kept_archive_with_the_cold_options() {
    use clap::Parser as _;
    let parsed = crate::Cli::try_parse_from([
        "xtask",
        "bench",
        "pair",
        "--before",
        "a=/a",
        "--after",
        "b=/b",
        "--out",
        "/o",
        "reparse",
        "--archive",
        "/kept",
        "--sample",
        "/s",
        "--memory-max",
        "5G",
    ])
    .unwrap();
    let Bench {
        command:
            BenchCommand::Pair {
                workload: Workload::Reparse(args),
                ..
            },
        ..
    } = bench_of(parsed)
    else {
        panic!("a pair of reparses");
    };
    assert_eq!(args.archive, Path::new("/kept"));
    assert_eq!(args.cold.memory_max.as_deref(), Some("5G"));
}

#[test]
fn memory_limit_events_are_read_from_the_cgroup_counts() {
    let events =
        unit::MemoryEvents::parse("low 0\nhigh 12\nmax 3\noom 1\noom_kill 1\noom_group_kill 0\n");
    assert_eq!(
        events,
        unit::MemoryEvents {
            high: 12,
            max: 3,
            oom_kill: 1
        }
    );
    assert_eq!(
        events + events,
        unit::MemoryEvents {
            high: 24,
            max: 6,
            oom_kill: 2
        }
    );
}

#[test]
fn status_counters_give_stage_seconds_and_cpu_by_kind_of_thread() {
    let status = json!({"memory": {"components": [], "process": {"anonymous_bytes": 1024, "swap_bytes": 0, "peak_resident_bytes": 4096}}, "counters": {
        "stage_seconds": {"parse": 22.5, "writer": 26.25},
        "threads": [
            {"kind": "polylogue-writer", "started": 1, "running": 1, "seconds": 40.0, "cpu_seconds": 23.5, "run_queue_seconds": 0.5},
            {"kind": "polylogue-parse", "started": 12, "running": 12, "seconds": 480.0, "cpu_seconds": 6.0, "run_queue_seconds": null},
            {"kind": "polylogue-codex-status", "started": 1, "running": 0, "seconds": 1.0, "cpu_seconds": 0.5, "run_queue_seconds": null},
            {"kind": "polylogue-warm", "started": 1, "running": 0, "seconds": 1.0, "cpu_seconds": null, "run_queue_seconds": null}
        ],
        "cpu_seconds": 41.0,
        "writer": {"messages": 0, "statements": 0, "vm_steps": 0, "pages_written": 0}
    }});
    let (stages, threads) = unit::process_timings(&status);
    assert_eq!(
        stages,
        BTreeMap::from([("parse".to_owned(), 22.5), ("writer".to_owned(), 26.25)])
    );
    assert_eq!(
        threads,
        BTreeMap::from([
            ("codex-status".to_owned(), 0.5),
            ("parse".to_owned(), 6.0),
            ("writer".to_owned(), 23.5),
        ])
    );
    assert_eq!(unit::process_timings(&json!({})), Default::default());
    let mut figures = results::Figures::default();
    cold::counter_figures(&mut figures, &status);
    assert_eq!(figures.get("process.cpu_seconds"), Some(41.0));
    assert_eq!(figures.get("process.peak_resident_bytes"), Some(4096.0));
    assert_eq!(figures.get("process.file_bytes"), None);
    assert_eq!(figures.get("thread.parse_cpu_seconds"), Some(6.0));
    assert_eq!(figures.get("stage.writer_seconds"), Some(26.25));
}

// The inventory.

#[test]
fn a_claude_session_is_grouped_with_its_subagents_and_tool_results() {
    assert_eq!(
        inventory::group_of("home/.claude/projects/-w/s1.jsonl"),
        "home/.claude/projects/-w/s1"
    );
    assert_eq!(
        inventory::group_of("home/.claude/projects/-w/s1/subagents/agent-a.jsonl"),
        "home/.claude/projects/-w/s1"
    );
    assert_eq!(
        inventory::group_of("home/.codex/sessions/r.jsonl.zst"),
        "home/.codex/sessions/r.jsonl.zst"
    );
}

#[test]
fn the_format_era_comes_from_the_name_then_the_content_then_the_time() {
    let dir = tempfile::tempdir().unwrap();
    let named = dir.path().join("rollout-2025-03-04T10-00-00-x.jsonl.zst");
    fs::write(&named, "binary").unwrap();
    assert_eq!(inventory::era_of(&named, false, 0), "2025H1");
    let content = dir.path().join("s.jsonl");
    fs::write(
        &content,
        "{\"note\":\"v1.2-2025\",\"timestamp\":\"2024-11-30T01:02:03Z\"}\n",
    )
    .unwrap();
    assert_eq!(inventory::era_of(&content, true, 0), "2024H2");
    let talk = dir.path().join("t.jsonl");
    fs::write(
        &talk,
        "{\"text\":\"back in 2019-01-01\",\"timestamp\":\"2025-02-02T00:00:00Z\"}\n",
    )
    .unwrap();
    assert_eq!(inventory::era_of(&talk, true, 0), "2025H1");
    // A database's content is not read; its modification time decides.
    assert_eq!(inventory::era_of(&content, false, 1_751_328_000), "2025H2");
    assert_eq!(
        inventory::first_date(b"2019-13-01 2099-12-31"),
        Some((2099, 12))
    );
    assert_eq!(inventory::year_month(0), (1970, 1));
    assert_eq!(inventory::year_month(951_782_400), (2000, 2));
}

/// A zip file's bytes, members stored uncompressed; `zip64` writes the end
/// records and the first member's size the zip64 way.
fn zip(members: &[(&str, u32, &[u8])], zip64: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut directory = Vec::new();
    for (index, (name, crc, data)) in members.iter().enumerate() {
        let offset = out.len() as u32;
        out.extend([0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend(crc.to_le_bytes());
        out.extend((data.len() as u32).to_le_bytes());
        out.extend((data.len() as u32).to_le_bytes());
        out.extend((name.len() as u16).to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(*data);
        let large = zip64 && index == 0;
        let extra: Vec<u8> = if large {
            [
                1u16.to_le_bytes().to_vec(),
                8u16.to_le_bytes().to_vec(),
                (data.len() as u64).to_le_bytes().to_vec(),
            ]
            .concat()
        } else {
            Vec::new()
        };
        directory.extend([0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        directory.extend(crc.to_le_bytes());
        directory.extend((data.len() as u32).to_le_bytes());
        directory.extend(if large { u32::MAX } else { data.len() as u32 }.to_le_bytes());
        directory.extend((name.len() as u16).to_le_bytes());
        directory.extend((extra.len() as u16).to_le_bytes());
        // Comment length, disk, internal and external attributes.
        directory.extend([0u8; 10]);
        directory.extend(offset.to_le_bytes());
        directory.extend(name.as_bytes());
        directory.extend(extra);
    }
    let directory_at = out.len() as u64;
    out.extend(&directory);
    if zip64 {
        let record_at = out.len() as u64;
        out.extend([0x50, 0x4b, 0x06, 0x06]);
        out.extend(44u64.to_le_bytes());
        out.extend([0u8; 12]);
        out.extend((members.len() as u64).to_le_bytes());
        out.extend((members.len() as u64).to_le_bytes());
        out.extend((directory.len() as u64).to_le_bytes());
        out.extend(directory_at.to_le_bytes());
        out.extend([0x50, 0x4b, 0x06, 0x07, 0, 0, 0, 0]);
        out.extend(record_at.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
        out.extend(u32::MAX.to_le_bytes());
        out.extend(u32::MAX.to_le_bytes());
    } else {
        out.extend([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend((members.len() as u16).to_le_bytes());
        out.extend((members.len() as u16).to_le_bytes());
        out.extend((directory.len() as u32).to_le_bytes());
        out.extend((directory_at as u32).to_le_bytes());
    }
    out.extend(0u16.to_le_bytes());
    out
}

#[test]
fn zip_members_are_read_from_the_central_directory_zip64_included() {
    let dir = tempfile::tempdir().unwrap();
    for zip64 in [false, true] {
        let path = dir.path().join(format!("e{zip64}.zip"));
        fs::write(
            &path,
            zip(
                &[
                    ("conversations.json", 7, b"[1,2]"),
                    ("chat.html", 9, b"<p>"),
                ],
                zip64,
            ),
        )
        .unwrap();
        let members = inventory::zip_members(&path).unwrap();
        assert_eq!(
            members,
            [
                inventory::Member {
                    name: "conversations.json".into(),
                    crc32: 7,
                    size: 5
                },
                inventory::Member {
                    name: "chat.html".into(),
                    crc32: 9,
                    size: 3
                },
            ],
            "zip64 {zip64}"
        );
        assert_eq!(inventory::provider_of(&members), "chatgpt");
    }
    let broken = dir.path().join("broken.zip");
    fs::write(&broken, b"not a zip").unwrap();
    assert!(inventory::zip_members(&broken).is_err());
}

/// A population root with a home, two exports of one provider sharing a
/// member, and the home's recorded discovery listing.
#[cfg(unix)]
fn population() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let temp = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(temp.path()).unwrap().join("population");
    let files = [
        (
            ".claude/projects/-w/s1.jsonl",
            "claude-code",
            "{\"timestamp\":\"2025-08-01T00:00:00Z\"}\n".repeat(40),
        ),
        (
            ".claude/projects/-w/s1/subagents/agent-a.jsonl",
            "claude-code",
            "{\"timestamp\":\"2025-08-02T00:00:00Z\"}\n".to_owned(),
        ),
        (
            ".codex/sessions/2026/01/02/rollout-2026-01-02T00-00-00-t.jsonl.zst",
            "codex",
            "compressed".to_owned(),
        ),
        (
            ".codex/sessions/2026/01/03/rollout-2026-01-03T00-00-00-u.jsonl",
            "codex",
            "{}\n".repeat(10),
        ),
    ];
    let mut listing = String::new();
    for (layout, origin, text) in &files {
        let path = root.join("home").join(layout);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        listing.push_str(&json!({"path": path, "origin": origin, "layout": layout, "bytes": text.len(), "database": false}).to_string());
        listing.push('\n');
    }
    fs::create_dir_all(root.join("exports")).unwrap();
    fs::write(
        root.join("exports/old.zip"),
        zip(
            &[
                ("conversations.json", 1, b"[1]"),
                ("chat.html", 2, b"<p>"),
                ("file-a.png", 3, b"pixels"),
            ],
            false,
        ),
    )
    .unwrap();
    fs::write(
        root.join("exports/new.zip"),
        zip(
            &[
                ("conversations.json", 4, b"[1,2]"),
                ("chat.html", 2, b"<p>"),
                ("file-a.png", 3, b"pixels"),
            ],
            false,
        ),
    )
    .unwrap();
    let old_time =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
    fs::File::options()
        .write(true)
        .open(root.join("exports/old.zip"))
        .unwrap()
        .set_modified(old_time)
        .unwrap();
    let recorded = temp.path().join("listing.jsonl");
    fs::write(&recorded, listing).unwrap();
    (temp, root, recorded)
}

#[cfg(unix)]
#[test]
fn an_inventory_lists_origins_eras_groups_and_export_overlap() {
    let (temp, root, listing) = population();
    let rows =
        inventory::list(&root, &inventory::Discovery::Listing(listing.clone()), &[]).unwrap();
    let by_rel: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.rel.as_str(), r)).collect();
    let session = by_rel["home/.claude/projects/-w/s1.jsonl"];
    assert_eq!(
        (session.origin.as_str(), session.era.as_str()),
        ("claude-code", "2025H2")
    );
    assert_eq!(
        by_rel["home/.claude/projects/-w/s1/subagents/agent-a.jsonl"].group,
        session.group
    );
    let rollout = by_rel["home/.codex/sessions/2026/01/02/rollout-2026-01-02T00-00-00-t.jsonl.zst"];
    assert_eq!(
        (rollout.era.as_str(), rollout.compression),
        ("2026H1", "zstd")
    );
    assert_eq!(
        by_rel["exports/new.zip"].provider.as_deref(),
        Some("chatgpt")
    );
    let out = temp.path().join("inventory");
    let summary = inventory::write(
        &out,
        &root,
        &inventory::Discovery::Listing(listing.clone()),
        &rows,
    )
    .unwrap();
    assert_eq!(summary["watched"]["groups"], 3);
    assert_eq!(summary["by_origin"]["codex"]["files"], 2);
    let exports = summary["exports"].as_array().unwrap();
    assert_eq!(exports[0]["rel"], "exports/old.zip");
    assert_eq!(
        exports[0]["bytes_in_members_identical_to_an_earlier_export"],
        0
    );
    assert_eq!(
        exports[1]["bytes_in_members_identical_to_an_earlier_export"],
        3 + 6
    );
    let read = inventory::read(&out).unwrap();
    assert_eq!(read.rows, rows);
    assert_eq!(read.root, root);
}

#[cfg(unix)]
#[test]
fn a_discovery_row_outside_the_population_is_refused() {
    let (temp, root, _) = population();
    let listing = temp.path().join("stray.jsonl");
    fs::write(
        &listing,
        r#"{"path":"/etc/hostname","origin":"x","layout":"x","bytes":1}"#,
    )
    .unwrap();
    assert!(
        inventory::list(&root, &inventory::Discovery::Listing(listing), &[])
            .unwrap_err()
            .contains("outside the population")
    );
}

// Samples.

#[test]
fn sizes_are_decimal_gigabytes_or_megabytes() {
    assert_eq!(sample::parse_size("5G").unwrap(), 5_000_000_000);
    assert_eq!(sample::parse_size("500M").unwrap(), 500_000_000);
    for bad in ["", "G", "5", "5T", "0G", "-1G"] {
        assert!(sample::parse_size(bad).is_err(), "{bad}");
    }
}

/// Many small groups across strata, plus large ones and exports.
fn synthetic_population() -> Vec<Row> {
    let mut rows = Vec::new();
    for i in 0..400u64 {
        let (origin, era) = [
            ("claude-code", "2025H2"),
            ("claude-code", "2026H1"),
            ("codex", "2026H1"),
        ][(i % 3) as usize];
        let bytes = 1_000 + (i * 7_919 % 200) * 40_000;
        rows.push(row(&format!("home/{origin}/{i}.jsonl"), origin, era, bytes));
    }
    for (i, bytes) in [70u64 << 20, 90 << 20, 200 << 20, 300 << 20, 2_000 << 20]
        .iter()
        .enumerate()
    {
        rows.push(row(
            &format!("home/large/{i}.jsonl"),
            "claude-code",
            "2026H1",
            *bytes,
        ));
    }
    rows.push(export_row("exports/a1.zip", "chatgpt", 100_000_000, 1));
    rows.push(export_row("exports/a2.zip", "chatgpt", 60_000_000, 2));
    rows.push(export_row("exports/a3.zip", "chatgpt", 2_500_000_000, 3));
    rows.push(export_row("exports/c1.zip", "claude-ai", 20_000_000, 1));
    rows
}

#[test]
fn bodies_of_one_seed_are_nested_and_deterministic() {
    let rows = synthetic_population();
    let groups = inventory::groups(&rows);
    let small: Vec<&inventory::Group> = groups
        .iter()
        .filter(|g| g.bytes < sample::TAIL_MIN)
        .collect();
    let sizes = [20_000_000u64, 100_000_000, 400_000_000];
    let bodies: Vec<BTreeSet<String>> = sizes
        .iter()
        .map(|s| sample::body(&small, *s, 7).into_iter().collect())
        .collect();
    assert!(bodies[0].is_subset(&bodies[1]) && bodies[1].is_subset(&bodies[2]));
    assert!(bodies[0].len() < bodies[1].len());
    assert_eq!(
        sample::body(&small, sizes[1], 7),
        sample::body(&small, sizes[1], 7)
    );
    assert_ne!(
        sample::body(&small, sizes[1], 7),
        sample::body(&small, sizes[1], 8)
    );
    for (size, body) in sizes.iter().zip(&bodies) {
        let bytes: u64 = small
            .iter()
            .filter(|g| body.contains(&g.key))
            .map(|g| g.bytes)
            .sum();
        // Each band overshoots by at most one group of under 8 MB.
        assert!(
            bytes + 1_000 >= *size && bytes <= size + 30 * 8_000_000,
            "{size}: {bytes}"
        );
    }
    // Every stratum is exercised even when its share rounds to nothing.
    let tiny: BTreeSet<String> = sample::body(&small, 1, 7).into_iter().collect();
    assert_eq!(tiny.len(), 3);
    assert!(tiny.is_subset(&bodies[0]));
}

#[test]
fn a_draw_marks_its_tail_exports_and_traced_groups() {
    let rows = synthetic_population();
    let traced: BTreeSet<String> = ["home/codex/2.jsonl".to_owned()].into();
    let drawn = sample::draw(&rows, 1_000_000_000, 1, &traced);
    let part = |key: &str| drawn.chosen.iter().find(|(_, k)| k == key).map(|(p, _)| *p);
    // An eighth of 1 GB: the 70 and 90 MiB groups fit, larger ones do not.
    assert_eq!(part("home/large/0.jsonl"), Some(Part::Tail));
    assert_eq!(part("home/large/1.jsonl"), Some(Part::Tail));
    assert_eq!(part("home/large/2.jsonl"), None);
    assert!(
        drawn
            .tail_left_out
            .iter()
            .any(|(k, _)| k == "home/large/4.jsonl")
    );
    // 15% per provider, oldest first, each export taken while it fits.
    assert_eq!(part("exports/a1.zip"), Some(Part::Export));
    assert_eq!(part("exports/a2.zip"), None);
    assert_eq!(part("exports/c1.zip"), Some(Part::Export));
    assert_eq!(part("home/codex/2.jsonl"), Some(Part::Traced));
    assert_eq!(
        drawn
            .chosen
            .iter()
            .filter(|(_, k)| k == "home/codex/2.jsonl")
            .count(),
        1
    );
    // The tail keeps to the share large groups have in the population.
    let mut few_large = rows.clone();
    few_large.retain(|r| !r.rel.starts_with("home/large/") || r.rel == "home/large/1.jsonl");
    let small_world = sample::draw(&few_large, 1_000_000_000, 1, &BTreeSet::new());
    let watched: u64 = few_large
        .iter()
        .filter(|r| !r.export)
        .map(|r| r.bytes)
        .sum();
    let tail: u64 = small_world
        .chosen
        .iter()
        .filter(|(p, _)| *p == Part::Tail)
        .count() as u64;
    assert_eq!(
        tail,
        u64::from(1_000_000_000 * (90u64 << 20) / watched >= 90 << 20)
    );
    let at_20g = sample::draw(&rows, 20_000_000_000, 1, &BTreeSet::new());
    let tail: BTreeSet<&str> = at_20g
        .chosen
        .iter()
        .filter(|(p, _)| *p == Part::Tail)
        .map(|(_, k)| k.as_str())
        .collect();
    assert_eq!(
        tail,
        [
            "home/large/2.jsonl",
            "home/large/3.jsonl",
            "home/large/4.jsonl"
        ]
        .into()
    );
    assert!(
        at_20g
            .chosen
            .iter()
            .any(|(p, k)| *p == Part::Export && k == "exports/a3.zip")
    );
}

#[cfg(unix)]
#[test]
fn a_walk_must_cover_the_sample_in_each_watched_origin() {
    let (temp, root, listing) = population();
    let rows =
        inventory::list(&root, &inventory::Discovery::Listing(listing.clone()), &[]).unwrap();
    let dir = temp.path().join("inventory");
    inventory::write(&dir, &root, &inventory::Discovery::Listing(listing), &rows).unwrap();
    sample::create(&dir, 1_000_000_000, 3, temp.path(), "draw", None).unwrap();
    let drawn = sample::Sample::load(&temp.path().join("draw")).unwrap();
    let status = |entries: Value| {
        json!({"sources": {"walks": {"machines": [{
            "roots": [{}, {"entries": entries}]
        }]}}})
    };
    let mut entries = json!([
        {"class":"collected","origin":"claude-code","files":5,"bytes":9000},
        {"class":"declined","origin":"codex","files":2,"bytes":40}
    ]);
    let gaps = |entries: &Value| drawn.source_gaps(&status(entries.clone()));
    assert_eq!(
        gaps(&entries),
        [json!({
            "origin":"codex","files":2,"bytes":40,"collected_files":0,"collected_bytes":0
        })]
    );
    entries[1]["class"] = json!("collected");
    entries[1]["bytes"] = json!(39);
    assert_eq!(gaps(&entries).len(), 1);
    entries[1]["files"] = json!(1);
    entries[1]["bytes"] = json!(40);
    assert_eq!(gaps(&entries).len(), 1);
    entries.as_array_mut().unwrap().push(json!({
        "class":"collected","origin":"codex","files":1,"bytes":0
    }));
    assert!(gaps(&entries).is_empty());
}

#[test]
fn a_sample_is_copied_with_its_layout_and_refused_once_a_copy_changes() {
    let (temp, root, listing) = population();
    let rows =
        inventory::list(&root, &inventory::Discovery::Listing(listing.clone()), &[]).unwrap();
    let inventory_dir = temp.path().join("inventory");
    inventory::write(
        &inventory_dir,
        &root,
        &inventory::Discovery::Listing(listing.clone()),
        &rows,
    )
    .unwrap();
    let samples = temp.path().join("samples");
    let created = sample::create(&inventory_dir, 1_000_000_000, 3, &samples, "tiny", None).unwrap();
    let dir = samples.join("tiny");
    let loaded = sample::Sample::load(&dir).unwrap();
    assert_eq!(loaded.manifest_hash, created["manifest_hash"]);
    assert_eq!(loaded.exports, ["exports/new.zip", "exports/old.zip"]);
    assert_eq!(
        fs::read(dir.join("home/.claude/projects/-w/s1/subagents/agent-a.jsonl")).unwrap(),
        fs::read(root.join("home/.claude/projects/-w/s1/subagents/agent-a.jsonl")).unwrap()
    );
    assert!(sample::create(&inventory_dir, 1_000_000_000, 3, &samples, "tiny", None).is_err());
    let again = sample::create(&inventory_dir, 1_000_000_000, 3, &samples, "same", None).unwrap();
    assert_eq!(again["manifest_hash"], created["manifest_hash"]);
    let rollout = dir.join("home/.codex/sessions/2026/01/03/rollout-2026-01-03T00-00-00-u.jsonl");
    let mut changed = fs::read(&rollout).unwrap();
    changed[0] ^= 1;
    fs::write(rollout, changed).unwrap();
    let error = sample::Sample::load(&dir).unwrap_err();
    assert!(
        error.contains("is not the copy the manifest names"),
        "{error}"
    );
}

// Comparison.

#[test]
fn the_median_interval_states_its_coverage() {
    let six = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (low, high, coverage) = compare::median_interval(&six).unwrap();
    assert_eq!((low, high), (1.0, 6.0));
    assert!((coverage - 0.96875).abs() < 1e-9);
    let (_, _, five) = compare::median_interval(&six[..5]).unwrap();
    assert!((five - 0.9375).abs() < 1e-9);
    let twenty: Vec<f64> = (1..=20).map(f64::from).collect();
    let (low, high, coverage) = compare::median_interval(&twenty).unwrap();
    assert_eq!((low, high), (6.0, 15.0));
    assert!(coverage >= 0.95);
    assert!(compare::median_interval(&[1.0]).is_none());
    assert_eq!(compare::median(&mut [3.0, 1.0, 2.0, 10.0]), Some(2.5));
}

fn recorded(cpu: f64, wall: f64) -> results::BenchResults {
    let mut figures = results::Figures::default();
    figures.time("wall_seconds", Some(wall));
    figures.work("cpu_seconds", Some(cpu));
    results::BenchResults {
        binary_hash: None,
        final_status: Value::Null,
        reads: Value::Null,
        answers: Value::Null,
        path: PathBuf::from(format!("/r/{cpu}")),
        workload: "cold".into(),
        sample: json!({"manifest_hash": "h"}),
        conditions: json!({"wrapper": "perf-stat"}),
        outcome: "completed".into(),
        quiet: Some(true),
        figures,
    }
}

#[test]
fn a_comparison_pairs_runs_and_puts_work_first() {
    let a: Vec<_> = (0..6)
        .map(|i| recorded(100.0 + f64::from(i), 50.0))
        .collect();
    let b: Vec<_> = (0..6)
        .map(|i| recorded(80.0 + f64::from(i), 50.0 + f64::from(i % 2)))
        .collect();
    let report = compare::compare(&a, &b).unwrap();
    let figures = report["figures"].as_array().unwrap();
    assert_eq!(figures[0]["figure"], "cpu_seconds");
    assert_eq!(figures[0]["verdict"], "B lower");
    assert_eq!(figures[0]["pairs"], 6);
    assert_eq!(figures[1]["figure"], "wall_seconds");
    assert_eq!(figures[1]["verdict"], "no difference shown");
    let mut other = b.clone();
    other[0].sample = json!({"manifest_hash": "other"});
    assert!(
        compare::compare(&a, &other)
            .unwrap_err()
            .contains("another sample")
    );
    let mut failed = b.clone();
    failed[1].outcome = "timeout".into();
    assert!(compare::compare(&a, &failed).is_err());
    let mut profiled = a.clone();
    for run in &mut profiled {
        run.conditions = json!({"wrapper": "samply"});
    }
    assert!(compare::compare(&profiled, &profiled).is_err());
}

// Daemon runs.

fn status(caught_up: bool, parsing: &str, search: &str, derivation: &str, pending: u64) -> Value {
    let mut missing = Vec::new();
    if parsing != "complete" {
        missing.push(json!({"kind": "files_not_read", "origin": "codex", "count": 2}));
    }
    if search != "complete" {
        missing.push(json!({"kind": "search_text", "count": 9}));
    }
    if derivation != "complete" {
        missing.push(json!({"kind": "session_details", "count": 1}));
    }
    json!({
        "pid": 9, "caught_up": caught_up, "changes": 3, "full_scans": 1,
        "index": {"installed": {"position": {"inputs": 5, "authored": 0, "queries": 0}}},
        "work": [{"missing": missing}],
        "store": {"search_pending": pending, "summaries_pending": 0, "stored_bytes": 600, "messages": 40},
        "threads": [{"doing": [{"what": "answering a request"}]}],
    })
}

fn observation(
    seconds: f64,
    status: Value,
    origins: &[(&str, u64)],
    newest: &[(&str, &str)],
) -> Observation {
    Observation {
        seconds,
        status: Some(status),
        origins: origins.iter().map(|(o, n)| ((*o).to_owned(), *n)).collect(),
        newest: newest
            .iter()
            .map(|(o, t)| ((*o).to_owned(), (*t).to_owned()))
            .collect(),
        archive_files: BTreeMap::new(),
    }
}

#[test]
fn milestones_wait_for_the_imports_and_convergence_for_caught_up() {
    let complete = status(true, "complete", "complete", "complete", 0);
    let observations = [
        observation(
            10.0,
            status(false, "incomplete", "complete", "complete", 0),
            &[("codex", 1)],
            &[("codex", "2026-01-01")],
        ),
        // Complete over what is indexed, but the import has not returned.
        observation(
            20.0,
            complete.clone(),
            &[("codex", 3), ("chatgpt", 0)],
            &[("codex", "2026-01-02")],
        ),
        observation(
            30.0,
            status(false, "complete", "incomplete", "incomplete", 4),
            &[("codex", 3), ("chatgpt", 2)],
            &[("codex", "2026-01-02"), ("chatgpt", "2025-05-05")],
        ),
        observation(
            40.0,
            status(false, "complete", "complete", "incomplete", 0),
            &[("codex", 3), ("chatgpt", 2)],
            &[("codex", "2026-01-02"), ("chatgpt", "2025-05-05")],
        ),
        observation(
            50.0,
            complete.clone(),
            &[("codex", 3), ("chatgpt", 2)],
            &[("codex", "2026-01-02"), ("chatgpt", "2025-05-05")],
        ),
        observation(
            60.0,
            complete,
            &[("codex", 3), ("chatgpt", 2)],
            &[("codex", "2026-01-02"), ("chatgpt", "2025-05-05")],
        ),
    ];
    let found = measurement::milestones(&observations, Some(25.0));
    assert_eq!(found.parsed, Some(30.0));
    assert_eq!(found.search_complete, Some(40.0));
    assert_eq!(found.summaries_complete, Some(50.0));
    assert_eq!(found.converged, Some(50.0));
    assert_eq!(
        found.first_session,
        [("chatgpt".to_owned(), 30.0), ("codex".to_owned(), 10.0)].into()
    );
    assert_eq!(
        found.newest_session_complete,
        [("chatgpt".to_owned(), 30.0), ("codex".to_owned(), 20.0)].into()
    );
    let never = measurement::milestones(&observations, None);
    assert_eq!((never.parsed, never.converged), (None, None));
    assert_eq!(never.first_session.len(), 2);
}

#[test]
fn stop_points_parse_and_read_status() {
    let mut current = status(true, "complete", "complete", "complete", 0);
    current["counters"] = json!({"writer":{"messages": 40}});
    current["store"]["messages"] = Value::Null;
    current["store"]["summaries_pending"] = json!(2);
    assert!(
        "stored:0.5"
            .parse::<StopAt>()
            .unwrap()
            .reached(1.0, &current, 1_000)
    );
    assert!(
        !"stored:0.7"
            .parse::<StopAt>()
            .unwrap()
            .reached(1.0, &current, 1_000)
    );
    assert!(
        "messages:40"
            .parse::<StopAt>()
            .unwrap()
            .reached(0.0, &current, 1)
    );
    assert!(
        "doing:a request"
            .parse::<StopAt>()
            .unwrap()
            .reached(0.0, &current, 1)
    );
    assert!(
        "seconds:30"
            .parse::<StopAt>()
            .unwrap()
            .reached(31.0, &Value::Null, 1)
    );
    for bad in ["stored:2", "seconds:-1", "doing:", "later", "messages:x"] {
        assert!(bad.parse::<StopAt>().is_err(), "{bad}");
    }
    assert!(!StopAt::Stored(0.5).reached(1., &current, 0));
    assert_eq!(StopAt::Stored(0.25).to_string(), "stored:0.25");
}

#[test]
fn restart_liveness_without_store_counts_does_not_report_lost_work() {
    let before = json!({"pid": 1, "store": {"stored_bytes": 500, "messages":25}});
    let starting = json!({"pid": 2, "store": null});
    assert_eq!(cold::first_answer_kept_work(&before, &starting), None);
    assert_eq!(cold::first_answer_kept_work(&starting, &before), None);
    let behind = json!({"pid": 2, "store": {"stored_bytes": 500, "messages":24}});
    assert_eq!(cold::first_answer_kept_work(&before, &behind), Some(false));
    assert_eq!(cold::first_answer_kept_work(&before, &before), Some(true));
}

#[test]
fn grouped_origin_activity_preserves_counts_and_known_dates() {
    let reply = json!({"value": {"reply": {"rows": [
        {"origin": "codex", "count": 4, "max_last_active": "2025-03-01T00:00:00Z"},
        {"origin": "chatgpt", "count": 2, "max_last_active": null, "unknown_last_active": 2}
    ]}}});
    let activity = daemon::OriginActivity::from_reply(&reply).unwrap();
    assert_eq!(
        activity.counts,
        [("chatgpt".to_owned(), 2), ("codex".to_owned(), 4)].into()
    );
    assert_eq!(
        activity.newest,
        [("codex".to_owned(), "2025-03-01T00:00:00Z".to_owned())].into()
    );
    assert!(daemon::OriginActivity::from_reply(&json!({"value": {}})).is_none());
}

#[test]
fn the_product_s_own_records_are_read_from_its_output() {
    let log = "<6>polylogue: opening: locking the archive took 0.013 s\n<6>polylogue: serving x\n<6>polylogue: opening: binding the socket took 1.5 s\n";
    assert_eq!(
        unit::opening_stages(log),
        [
            ("locking the archive".to_owned(), 0.013),
            ("binding the socket".to_owned(), 1.5)
        ]
    );
    let perf = "# started on Sun\n\n123456789,,instructions:u,1000,100.00,,\n";
    assert_eq!(unit::perf_instructions(perf), Some(123_456_789.0));
    let pinned = "<not counted>,,cpu_atom/instructions/u,0,0.00,,\n125,,cpu_core/instructions/u,200,100.00,,";
    assert_eq!(unit::perf_instructions(pinned), Some(125.0));
    let hybrid = "1270538326560,,cpu_atom/instructions/u,49524610099,16,00,,\n3217773565856,,cpu_core/instructions/u,252518267508,84,00,,\n";
    assert_eq!(unit::perf_instructions(hybrid), Some(4_488_311_892_416.0));
    assert_eq!(
        unit::perf_instructions("<not counted>,,instructions:u,0,0,,"),
        None
    );
}

#[test]
fn phase_counters_are_deltas_but_peak_is_for_the_whole_unit() {
    let before = unit::Accounting {
        cpu_seconds: Some(2.),
        read_bytes: Some(100),
        written_bytes: Some(200),
        memory_peak: Some(4096),
    };
    let after = unit::Accounting {
        cpu_seconds: Some(2.5),
        read_bytes: Some(95),
        written_bytes: Some(230),
        memory_peak: Some(4096),
    };
    let mut figures = results::Figures::default();
    figures.phase("idle.", after.since(before));
    assert_eq!(figures.get("idle.cpu_seconds"), Some(0.5));
    assert_eq!(figures.get("idle.read_bytes"), None);
    assert_eq!(figures.get("idle.written_bytes"), Some(30.));
    assert_eq!(figures.0.len(), 3);
}

#[test]
fn accounting_adds_costs_and_keeps_the_highest_peak() {
    let a = unit::Accounting {
        cpu_seconds: Some(1.0),
        memory_peak: Some(5),
        read_bytes: Some(10),
        written_bytes: None,
    };
    let b = unit::Accounting {
        cpu_seconds: Some(2.0),
        memory_peak: Some(3),
        read_bytes: Some(1),
        written_bytes: Some(4),
    };
    assert_eq!(
        a + b,
        unit::Accounting {
            cpu_seconds: Some(3.0),
            memory_peak: Some(5),
            read_bytes: Some(11),
            written_bytes: Some(4)
        }
    );
    assert_eq!((a + b).since(a).read_bytes, Some(1));
    assert_eq!(b.since(a).written_bytes, None);
    assert_eq!(b.since(a).read_bytes, None);
    assert_eq!(a.since(b).cpu_seconds, None);
}

#[test]
fn a_long_socket_path_is_refused_before_the_daemon_starts() {
    assert!(daemon::check_socket_path(Path::new("/r/archive")).is_ok());
    assert!(daemon::check_socket_path(&Path::new("/r").join("x".repeat(100))).is_err());
}

#[test]
fn nested_reports_get_a_short_private_socket_directory() {
    let temp = tempfile::tempdir().unwrap();
    let run = temp.path().join("deep".repeat(30));
    let mut environment =
        daemon::environment(&run, &run.join("home"), &run.join("home/.local/state")).unwrap();
    let runtime = daemon::short_runtime(&mut environment).unwrap();
    let configured = &environment
        .iter()
        .find(|(key, _)| key == "XDG_RUNTIME_DIR")
        .unwrap()
        .1;
    assert_eq!(Path::new(configured), runtime.path());
    assert!(!runtime.path().starts_with(&run));
    assert!(daemon::check_socket_path(runtime.path()).is_ok());
    let path = runtime.path().to_owned();
    drop(runtime);
    assert!(!path.exists());
}

#[test]
fn reads_under_load_report_percentiles_and_failures_by_class() {
    let mut figures = results::Figures::default();
    let timing = |class, seconds, code, value| {
        foreground::ReadTiming::from_reply(
            0.0,
            class,
            daemon::Reply {
                code,
                seconds,
                value,
                error: String::new(),
            },
        )
    };
    let detail = foreground::read_figures(
        &mut figures,
        &[
            timing("list", 0.1, Some(0), Some(json!({"value": []}))),
            timing("list", 0.3, Some(5), Some(json!({"value": []}))),
            timing(
                "read",
                2.0,
                Some(4),
                Some(json!({
                    "error": {"code": "deadline"},
                    "notes": ["stopped during read composition after 123 SQLite steps"]
                })),
            ),
            timing("search", 0.2, Some(0), None),
        ],
    );
    assert_eq!(figures.get("read.list.p50_seconds"), Some(0.1));
    assert_eq!(figures.get("read.list.max_seconds"), Some(0.3));
    assert_eq!(detail["failed"]["read"], 1);
    assert_eq!(detail["failed"]["search"], 1);
    assert_eq!(detail["failures"][0]["probe"], 3);
    assert_eq!(detail["failures"][0]["reason"]["error"]["code"], "deadline");
    assert_eq!(detail["failures"][0]["reason"]["exit_code"], 4);
    assert_eq!(
        detail["failures"][0]["reason"]["notes"][0],
        "stopped during read composition after 123 SQLite steps"
    );
    assert_eq!(
        foreground::search_word("Fix the parser: offsets").as_deref(),
        Some("offsets")
    );
    assert_eq!(foreground::search_word("a b c"), None);
}

#[test]
fn paired_read_latency_shows_deadlines_and_classes_with_no_answers() {
    let dir = tempfile::tempdir().unwrap();
    let run = |label: &str, answered: usize, seconds: f64| {
        let mut figures = results::Figures::default();
        let timings: Vec<_> = (0..10)
            .map(|i| {
                foreground::ReadTiming::from_reply(
                    0.0,
                    "search",
                    daemon::Reply {
                        code: Some(if i < answered { 0 } else { 4 }),
                        seconds,
                        value: Some(if i < answered {
                            json!({"value":["hit"]})
                        } else {
                            json!({"error":{"code":"deadline"}})
                        }),
                        error: String::new(),
                    },
                )
            })
            .collect();
        let reads = foreground::read_figures(&mut figures, &timings);
        let path = results::Results {
            workload: "cold",
            run: label.into(),
            binary: json!({}),
            sample: json!({}),
            conditions: json!({}),
            outcome: "completed".into(),
            quiet: Some(true),
            figures,
            detail: json!({"reads": reads}),
        }
        .write(dir.path())
        .unwrap();
        vec![results::read(&path).unwrap(); 6]
    };
    let p95 = |a: &[results::BenchResults], b: &[results::BenchResults]| {
        compare::compare(a, b).unwrap()["figures"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["figure"] == "read.search.p95_seconds")
            .unwrap()
            .clone()
    };
    let a = run("base", 10, 0.1);
    let b = run("candidate", 1, 0.01);
    let none = run("none", 0, 2.0);
    let row = p95(&a, &b);
    assert_eq!(row["a_median"], 0.1);
    assert_eq!(row["b_median"], 0.01);
    assert_eq!(
        row["reads"]["b"],
        json!({"attempted":60,"answered":6,"failed":54,"omitted_runs":0})
    );
    assert_eq!(
        row["verdict"],
        "answered requests only: incomplete coverage"
    );
    let missing = p95(&none, &none);
    assert!(missing["b_median"].is_null());
    assert_eq!(missing["reads"]["a"]["failed"], 60);
    assert_eq!(missing["reads"]["b"]["omitted_runs"], 6);
    assert_eq!(missing["reads"]["omitted_pairs"], 6);
    let mut mixed = run("fast", 10, 0.01);
    assert_eq!(p95(&a, &mixed)["verdict"], "B lower");
    mixed[0] = none[0].clone();
    let partial = p95(&a, &mixed);
    assert_eq!(partial["pairs"], 5);
    assert_eq!(partial["reads"]["omitted_pairs"], 1);
    assert_ne!(partial["verdict"], "B lower");
}

// Append replay.

#[test]
fn a_trace_plans_what_the_sample_can_replay() {
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("trace.jsonl");
    fs::write(
        &trace,
        [
            json!({"trace": appends::TRACE_SCHEMA, "started_unix": 1}),
            json!({"t": 2.0, "path": "a.jsonl", "from": 10, "to": 30}),
            json!({"t": 1.0, "path": "a.jsonl", "from": 4, "to": 10}),
            json!({"t": 3.0, "path": "missing.jsonl", "from": 0, "to": 5}),
            json!({"t": 4.0, "path": "a.jsonl", "from": 30, "to": 90}),
        ]
        .map(|l| l.to_string())
        .join("\n"),
    )
    .unwrap();
    let events = appends::read_trace(&trace).unwrap();
    assert_eq!(events[0].t, 1.0);
    let sizes: BTreeMap<String, u64> = [("home/a.jsonl".to_owned(), 40)].into();
    let plan = appends::plan(&events, &sizes);
    assert_eq!(plan.start_sizes, [("a.jsonl".to_owned(), 4)].into());
    assert_eq!(plan.events.len(), 2);
    assert_eq!(plan.left_out, 2);
    fs::write(
        &trace,
        json!({"t": 1, "path": "../x", "from": 0, "to": 1}).to_string(),
    )
    .unwrap();
    assert!(appends::read_trace(&trace).is_err());
}

#[test]
fn replayed_changes_append_in_place_or_replace_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("full");
    let target = dir.path().join("live");
    fs::write(&source, b"0123456789").unwrap();
    fs::write(&target, b"0123").unwrap();
    let event = |from, to, replaced| appends::Event {
        t: 0.0,
        path: "live".into(),
        from,
        to,
        replaced,
    };
    assert_eq!(
        appends::apply(&source, &target, &event(4, 7, false)).unwrap(),
        3
    );
    assert_eq!(fs::read(&target).unwrap(), b"0123456");
    // A size the file is not at is written whole, as a replacement.
    assert_eq!(
        appends::apply(&source, &target, &event(2, 9, false)).unwrap(),
        9
    );
    assert_eq!(fs::read(&target).unwrap(), b"012345678");
    appends::apply(&source, &target, &event(9, 5, true)).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"01234");
}

#[test]
fn replay_waits_for_each_final_file_and_times_only_observed_writes() {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir().unwrap();
    let db = rusqlite::Connection::open_in_memory().unwrap();
    db.execute_batch(
        "CREATE TABLE observation(
        path_bytes BLOB, file_inode INTEGER, file_length INTEGER, file_ctime_ns INTEGER,
        length INTEGER, commit_number INTEGER, id TEXT, input TEXT);
        CREATE TABLE revision(input TEXT, kind TEXT, length INTEGER, file_ctime_ns INTEGER,
        commit_number INTEGER)",
    )
    .unwrap();
    let capture = |path: &Path, commit: i64| {
        let file = fs::metadata(path).unwrap();
        db.execute(
            "INSERT INTO observation VALUES (?1, ?2, ?3, ?4, ?3, ?5, NULL, NULL)",
            rusqlite::params![
                path.as_os_str().as_encoded_bytes(),
                file.ino() as i64,
                file.len(),
                file.ctime() * 1_000_000_000 + file.ctime_nsec(),
                commit
            ],
        )
        .unwrap();
    };
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    let mut delivery =
        appends::Delivery::new(&status(true, "complete", "complete", "complete", 0)).unwrap();
    fs::write(&a, "alpha").unwrap();
    delivery.written(&a, 1.0).unwrap();
    capture(&a, 6);
    fs::write(&b, "b").unwrap();
    delivery.written(&b, 1.25).unwrap();
    fs::write(&b, "bravo").unwrap();
    delivery.written(&b, 1.5).unwrap();
    capture(&b, 7);
    let replacement = dir.path().join("replacement");
    fs::write(&replacement, "delta").unwrap();
    fs::rename(replacement, &b).unwrap();
    delivery.written(&b, 1.75).unwrap();
    // Even matching file facts from before the replay cannot settle B.
    capture(&b, 5);
    delivery.observe(&db, 5, 1.75).unwrap();
    assert_eq!(delivery.remaining(), 2);
    delivery.observe(&db, 6, 2.0).unwrap();
    assert_eq!(delivery.remaining(), 1);
    assert_eq!(delivery.delays, [1.0]);
    capture(&b, 8);
    delivery.observe(&db, 7, 3.0).unwrap();
    assert_eq!(delivery.remaining(), 1);
    delivery.observe(&db, 8, 4.0).unwrap();
    assert_eq!(delivery.remaining(), 0);
    assert_eq!(delivery.delays, [1.0, 1.5, 2.25]);
}

/// An append counts as indexed once its own bytes are read, also while a
/// later one waits, and a file that cannot be read holds nothing back.
#[test]
fn the_index_says_through_which_commit_everything_is_read() {
    let index = rusqlite::Connection::open_in_memory().unwrap();
    index
        .execute_batch(
            "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE stored_chain(input TEXT, chain INTEGER, reads INTEGER, refused INTEGER,
            failure TEXT, stored INTEGER, seen_to INTEGER, PRIMARY KEY (input, chain));
        CREATE INDEX stored_chain_unread ON stored_chain(input, chain) WHERE seen_to < stored;
        ATTACH ':memory:' AS inputs;
        CREATE TABLE inputs.extent(input TEXT, chain INTEGER, chain_offset INTEGER,
            length INTEGER, commit_number INTEGER);
        INSERT INTO meta VALUES ('inputs_commit', '9');
        INSERT INTO extent VALUES ('a', 1, 0, 10, 5), ('a', 1, 10, 10, 7), ('a', 1, 20, 10, 9),
            ('refused', 1, 0, 10, 2), ('failed', 1, 0, 10, 3), ('unread', 1, 0, 10, 4);
        INSERT INTO stored_chain VALUES ('a', 1, 1, 0, '', 30, 10),
            ('refused', 1, 1, 1, '', 10, 0), ('failed', 1, 1, 0, 'format', 10, 0),
            ('unread', 1, 0, 0, '', 10, 0);",
        )
        .unwrap();
    let after = |seen: i64| {
        index
            .execute(
                "UPDATE stored_chain SET seen_to = ?1 WHERE input = 'a'",
                [seen],
            )
            .unwrap();
        appends::read_through(&index).unwrap()
    };
    assert_eq!(after(10), 6);
    assert_eq!(after(20), 8);
    assert_eq!(after(25), 8);
    assert_eq!(after(30), 9);
}

/// A serving run replays on a base or keeps one; it cannot do both, and
/// a base's index is its own.
#[test]
fn a_base_replay_takes_its_own_options() {
    use clap::Parser;
    let parse = |extra: &[&str]| {
        crate::Cli::try_parse_from(
            [
                "xtask", "bench", "appends", "--sample", "/s", "--trace", "/t",
            ]
            .iter()
            .chain(extra),
        )
    };
    let BenchCommand::Appends(args) =
        bench_of(parse(&["--base", "/b", "--reads-per-minute", "30"]).unwrap()).command
    else {
        panic!("expected an append replay")
    };
    assert_eq!(args.base.as_deref(), Some(Path::new("/b")));
    assert_eq!((args.reads_per_minute, args.settle_only), (30, false));
    assert!(parse(&["--base", "/b", "--settle-only"]).is_err());
    assert!(parse(&["--base", "/b", "--index-root", "/i"]).is_err());
    let BenchCommand::Appends(args) = bench_of(parse(&["--settle-only"]).unwrap()).command else {
        panic!("expected an append replay")
    };
    assert!(args.settle_only && args.base.is_none());
}

#[test]
fn a_base_is_a_kept_archive_with_its_home() {
    let dir = tempfile::tempdir().unwrap();
    assert!(appends::base_parts(dir.path()).is_err());
    fs::create_dir(dir.path().join("archive")).unwrap();
    assert!(appends::base_parts(dir.path()).is_err());
    fs::create_dir(dir.path().join("home")).unwrap();
    assert_eq!(
        appends::base_parts(dir.path()).unwrap(),
        (dir.path().join("archive"), dir.path().join("home"))
    );
    // An archive without its index is no settled base.
    let error =
        cold::clone_archive(&dir.path().join("archive"), &dir.path().join("copy")).unwrap_err();
    assert!(error.contains("no index"), "{error}");
    assert!(!dir.path().join("copy").exists());
}

/// Before each replay a base's traced files go back to their sizes when
/// the trace began, as the same files its archive recorded.
#[cfg(unix)]
#[test]
fn traced_files_are_cut_in_place() {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a.jsonl");
    fs::write(&file, b"0123456789").unwrap();
    let inode = fs::metadata(&file).unwrap().ino();
    let plan = appends::Plan {
        start_sizes: [("a.jsonl".to_owned(), 4)].into(),
        events: Vec::new(),
        left_out: 0,
    };
    appends::cut_to_start(dir.path(), &plan).unwrap();
    assert_eq!(fs::read(&file).unwrap(), b"0123");
    assert_eq!(fs::metadata(&file).unwrap().ino(), inode);
}

/// The writer's figures of a replay are what its counters gained between
/// the statuses before and after it.
#[test]
fn writer_figures_are_the_replays_share_of_the_counters() {
    let status = |messages: u64, steps: u64| {
        json!({"counters": {"writer": {
            "messages": messages, "statements": 10 * messages, "vm_steps": steps,
            "pages_written": 0,
        }}})
    };
    let mut figures = results::Figures::default();
    appends::writer_figures(&mut figures, &status(3, 6_000), &status(9, 24_000));
    assert_eq!(figures.get("writer.messages"), Some(6.0));
    assert_eq!(figures.get("writer.vm_steps"), Some(18_000.0));
    assert_eq!(figures.get("writer.vm_steps_per_message"), Some(3_000.0));
    assert_eq!(figures.get("writer.statements_per_message"), Some(10.0));
    // Nothing composed gives no figure per message.
    let mut unchanged = results::Figures::default();
    appends::writer_figures(&mut unchanged, &status(9, 24_000), &status(9, 24_000));
    assert_eq!(unchanged.get("writer.vm_steps_per_message"), None);
}

#[cfg(unix)]
#[test]
fn import_items_and_recorded_discovery_make_one_population() {
    let (temp, root, listing) = population();
    let outside = temp.path().join("elsewhere");
    fs::create_dir_all(outside.join("sessions/2026/01")).unwrap();
    fs::write(
        outside.join("sessions/2026/01/rollout-2026-01-05T00-00-00-v.jsonl"),
        "{}\n",
    )
    .unwrap();
    fs::write(
        temp.path().join("extra.zip"),
        zip(&[("users.json", 5, b"[]")], false),
    )
    .unwrap();
    let list = temp.path().join("imports.txt");
    fs::write(
        &list,
        format!(
            "# items\n{}\n{}  # a zip\n",
            outside.display(),
            temp.path().join("extra.zip").display()
        ),
    )
    .unwrap();
    let imports = inventory::read_import_list(&list).unwrap();
    assert_eq!(imports.len(), 2);
    assert!(imports.iter().all(|(_, origin)| origin.is_none()));
    fs::write(
        temp.path().join("named.txt"),
        format!("hook-spool={}\n", outside.display()),
    )
    .unwrap();
    assert_eq!(
        inventory::read_import_list(&temp.path().join("named.txt")).unwrap(),
        [(outside.clone(), Some("hook-spool".to_owned()))]
    );
    fs::write(temp.path().join("relative.txt"), "sessions\n").unwrap();
    assert!(inventory::read_import_list(&temp.path().join("relative.txt")).is_err());
    let rows = inventory::list(
        &root,
        &inventory::Discovery::Listing(listing.clone()),
        &imports,
    )
    .unwrap();
    let watched =
        inventory::list(&root, &inventory::Discovery::Listing(listing.clone()), &[]).unwrap();
    assert_eq!(rows[..watched.len()], watched[..]);
    let folder = rows
        .iter()
        .find(|r| r.rel == outside.to_string_lossy())
        .unwrap();
    assert_eq!((folder.compression, folder.bytes), ("directory", 3));
    assert_eq!(rows.last().unwrap().provider.as_deref(), Some("claude-ai"));
    let inventory_dir = temp.path().join("inventory");
    inventory::write(
        &inventory_dir,
        &root,
        &inventory::Discovery::Listing(listing),
        &rows,
    )
    .unwrap();
    assert_eq!(inventory::read(&inventory_dir).unwrap().rows, rows);
    let samples = temp.path().join("samples");
    sample::create(
        &inventory_dir,
        1_000_000_000,
        1,
        &samples,
        "with-imports",
        None,
    )
    .unwrap();
    let loaded = sample::Sample::load(&samples.join("with-imports")).unwrap();
    let copied: Vec<&String> = loaded
        .exports
        .iter()
        .filter(|rel| rel.starts_with("imports/"))
        .collect();
    assert_eq!(copied.len(), 2, "{:?}", loaded.exports);
    assert!(copied.iter().any(|rel| rel.ends_with("/elsewhere")));
    let original_name = "rollout-2026-01-03T00-00-00-u.jsonl";
    let first = sample::copy_path(&format!("/from/a/{original_name}"));
    let second = sample::copy_path(&format!("/from/b/{original_name}"));
    assert_ne!(first, second);
    for path in [&first, &second] {
        assert_eq!(
            std::path::Path::new(path).file_name().unwrap(),
            original_name
        );
    }
    assert_eq!(sample::copy_path("home/a"), "home/a");
}

#[test]
fn a_daemon_that_ends_while_left_alone_has_no_idle_cost() {
    let dir = tempfile::tempdir().unwrap();
    let left_alone = |script: &str, time| {
        let unit = unit::Unit::start(
            "left-alone",
            &["/bin/sh".into(), "-c".into(), script.into()],
            &[("PATH".into(), std::env::var_os("PATH").unwrap())],
            &unit::Limits {
                inherited: true,
                ..Default::default()
            },
            &dir.path().join("log"),
            dir.path(),
        )
        .unwrap();
        let spent = unit.left_alone(time);
        unit.finish(None, std::time::Duration::from_secs(5));
        spent
    };
    assert!(left_alone("exit 0", std::time::Duration::from_secs(20)).is_none());
    assert!(left_alone("exec sleep 30", std::time::Duration::from_millis(200)).is_some());
}

#[test]
fn the_measured_unit_takes_its_priority_from_arguments() {
    use clap::Parser;
    let Bench {
        command: BenchCommand::Cold(args),
        ..
    } = bench_of(
        crate::Cli::try_parse_from([
            "xtask",
            "bench",
            "cold",
            "--sample",
            "/s",
            "--io-weight",
            "500",
            "--io-class",
            "best-effort",
            "--io-level",
            "2",
            "--nice",
            "-5",
        ])
        .unwrap(),
    )
    else {
        panic!("a cold run");
    };
    assert_eq!(
        args.priority.properties(),
        [
            "IOWeight=500",
            "IOSchedulingClass=best-effort",
            "IOSchedulingPriority=2",
            "CPUWeight=100",
            "Nice=-5"
        ]
    );
    assert_eq!(args.priority.to_json()["io_class"], "best-effort");
    assert_eq!(
        unit::Priority::default(),
        unit::Priority {
            io_weight: 100,
            io_class: unit::IoClass::BestEffort,
            io_level: 4,
            cpu_weight: 100,
            nice: 0
        }
    );
}

#[test]
fn stored_replay_reports_search_before_the_last_summary_without_a_folder_walk() {
    let poll = |seconds, missing: Value, store: Value| {
        observation(
            seconds,
            json!({
                "sources":{"watching":false}, "full_scans":0, "caught_up":missing == json!([]),
                "store":store, "work":[{"missing":missing}],
            }),
            &[],
            &[],
        )
    };
    let observations = [
        poll(
            10.0,
            json!([{"kind":"files_not_read"}]),
            json!({"search_pending":0}),
        ),
        poll(
            20.0,
            json!([{"kind":"session_details"}]),
            json!({"search_pending":0, "summaries_pending":1}),
        ),
        poll(
            30.0,
            json!([]),
            json!({"search_pending":0, "summaries_pending":0, "messages":2}),
        ),
        poll(
            40.0,
            json!([]),
            json!({"search_pending":0, "summaries_pending":0, "messages":2}),
        ),
    ];
    let times = measurement::milestones(&observations, Some(0.0));
    assert_eq!(times.parsed, Some(20.0));
    assert_eq!(times.search_complete, Some(20.0));
    assert_eq!(times.summaries_complete, Some(30.0));
    assert_eq!(times.converged, Some(30.0));
}

#[test]
fn later_checks_of_the_folders_are_not_missing_work_once_the_first_ended() {
    let mut checking = status(false, "complete", "complete", "complete", 0);
    checking["work"] = json!([{"missing": [{"kind": "folders_being_checked"}]}]);
    let mut done = status(true, "complete", "complete", "complete", 0);
    // Status leaves `work` out when there is none.
    done.as_object_mut().unwrap().remove("work");
    assert!(
        measurement::Judged {
            status: &checking,
            walked: true
        }
        .parsed()
    );
    assert!(
        !measurement::Judged {
            status: &checking,
            walked: false
        }
        .parsed()
    );
    let observations: Vec<Observation> = [&checking, &done, &checking, &done]
        .iter()
        .enumerate()
        .map(|(i, s)| observation(10.0 * (i + 1) as f64, (*s).clone(), &[], &[]))
        .collect();
    assert_eq!(
        measurement::milestones(&observations, Some(0.0)).converged,
        Some(20.0)
    );
    let after_import = measurement::milestones(&observations, Some(25.0));
    assert_eq!(after_import.parsed, Some(30.0));
    assert_eq!(after_import.converged, Some(40.0));
}

#[test]
fn the_daemon_s_own_counters_are_flattened_into_figures() {
    let counters = cold::product_counters(
        &json!({"bytes_stored": 10, "max_parse_wait_ms": 335, "capture_pending": false, "archive_write": {"blob_append_seconds": 1.5, "x": "y"}}),
    );
    assert_eq!(
        counters,
        [
            ("archive_write.blob_append_seconds".to_owned(), 1.5),
            ("bytes_stored".to_owned(), 10.0)
        ]
    );
}

#[test]
fn times_from_a_loaded_run_are_not_compared_and_what_ran_beside_is_measured() {
    let a: Vec<_> = (0..6)
        .map(|i| recorded(100.0 + f64::from(i), 50.0))
        .collect();
    let mut b: Vec<_> = (0..6)
        .map(|i| recorded(80.0 + f64::from(i), 90.0))
        .collect();
    b[2].quiet = Some(false);
    let report = compare::compare(&a, &b).unwrap();
    assert_eq!(report["figures"][0]["verdict"], "B lower");
    assert_eq!(
        report["figures"][1]["verdict"],
        "time under load: not compared"
    );
    assert_eq!(unit::busy_seconds("cpu  100 0 50 800 50 0 0 0 0 0\n"), 1.5);
    let disks = "259 0 nvme0n1 1 0 10 0 1 0 20 0\n259 1 nvme0n1p1 1 0 999 0 1 0 999 0\n8 0 sda 1 0 2 0 1 0 4 0\n";
    assert_eq!(unit::disk_bytes(disks), (12 * 512, 24 * 512));
    assert_eq!(
        unit::pressure_totals(
            "some avg10=1.0 avg60=0 avg300=0 total=500\nfull avg10=0 avg60=0 avg300=0 total=7\n"
        ),
        (500, 7)
    );
    let before = unit::Host {
        busy_seconds: 10.0,
        disk_read: 0,
        disk_written: 0,
    };
    let after = unit::Host {
        busy_seconds: 40.0,
        disk_read: 30_000_000,
        disk_written: 0,
    };
    let unit = unit::Accounting {
        cpu_seconds: Some(25.0),
        read_bytes: Some(10_000_000),
        ..Default::default()
    };
    let others = after.others(before, unit, 10.0);
    assert_eq!(others["cpu_cores"], 0.5);
    assert_eq!(others["disk_read_mb_per_s"], 2.0);
    assert!(!unit::quiet(&others));
    assert!(unit::quiet(
        &json!({"cpu_cores": 0.1, "disk_read_mb_per_s": 2.0, "disk_written_mb_per_s": 3.0})
    ));
}

#[test]
fn the_time_left_estimate_is_checked_against_the_time_actually_left() {
    let poll = |seconds: f64, left: Option<[u64; 2]>, pending: u64, written: u64| {
        let mut status = status(false, "incomplete", "complete", "complete", 0);
        status["work"] = json!([{"missing": [{"kind": "files_not_read"}], "unit": "messages", "done": 0, "total": pending, "estimated": true, "left_seconds": left}]);
        status["counters"] = json!({"writer":{"messages": written}});
        observation(seconds, status, &[], &[])
    };
    let observations = [
        poll(5.0, None, 0, 0),
        poll(10.0, Some([80, 100]), 900, 100),
        poll(50.0, Some([40, 60]), 500, 500),
        poll(90.0, Some([15, 20]), 100, 900),
        poll(100.0, None, 0, 1000),
    ];
    let check = measurement::time_left_check(&observations, Some(100.0));
    assert_eq!(check["at"]["10"]["actual_left"], 90.0);
    assert_eq!(check["at"]["10"]["inside"], true);
    assert_eq!(check["at"]["50"]["actual_over_midpoint"], 1.0);
    assert_eq!(check["at"]["90"]["inside"], false);
    assert_eq!(
        check["at"]["50"]["messages"]["written_until_converged"],
        500.0
    );
    assert_eq!(check["first_number_seconds"], 10.0);
    assert_eq!(check["polls"], 5);
    assert!(measurement::time_left_check(&observations, None).is_null());
    let mut restarted = observations;
    restarted[4].status.as_mut().unwrap()["pid"] = json!(17);
    let check = measurement::time_left_check(&restarted, Some(100.0));
    assert!(check["at"]["50"]["messages"]["written_until_converged"].is_null());
    let mut pending = status(true, "complete", "complete", "complete", 0);
    pending["store"]["summaries_pending"] = json!(3);
    assert!(
        !measurement::Judged {
            status: &pending,
            walked: true
        }
        .summarized()
    );
}

#[test]
fn files_take_their_session_s_message_count_and_the_draw_stratifies_by_length() {
    assert_eq!(
        inventory::native_session(
            "home/.claude/projects/-w/0a1b2c3d-0000-0000-0000-000000000001.jsonl",
            "claude-code"
        ),
        Some((
            "claude-code".into(),
            "0a1b2c3d-0000-0000-0000-000000000001".into()
        ))
    );
    assert_eq!(
        inventory::native_session(
            "home/.claude/projects/-w/s/subagents/agent-a12.jsonl",
            "claude-code"
        ),
        Some(("claude-code".into(), "agent-a12".into()))
    );
    assert_eq!(
        inventory::native_session(
            "home/.codex/sessions/2026/01/02/rollout-2026-01-02T00-00-00-019bafe9-1a57-7e80-bd46-45ce31157904.jsonl.zst",
            "codex-compressed"
        ),
        Some((
            "codex".into(),
            "019bafe9-1a57-7e80-bd46-45ce31157904".into()
        ))
    );
    assert_eq!(
        inventory::native_session("home/.codex/sessions/x.jsonl", "codex"),
        None
    );
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("counts.tsv");
    fs::write(
        &tsv,
        "claude-code\ts1\t40\nclaude-code\ts1~side-x\t2\ncodex\tlong\t20000\n",
    )
    .unwrap();
    let counts = inventory::read_message_counts(&tsv).unwrap();
    assert_eq!(counts[&("claude-code".to_owned(), "s1".to_owned())], 42);
    fs::write(&tsv, "claude-code\ts1\n").unwrap();
    assert!(inventory::read_message_counts(&tsv).is_err());

    let mut rows = vec![
        row(
            "home/.claude/projects/-w/s1.jsonl",
            "claude-code",
            "2026H1",
            1_000_000,
        ),
        row(
            "home/.claude/projects/-w/s1/subagents/agent-a.jsonl",
            "claude-code",
            "2026H1",
            10_000,
        ),
        row(
            "home/.codex/sessions/rollout-2026-01-02T00-00-00-019bafe9-1a57-7e80-bd46-45ce31157904.jsonl",
            "codex",
            "2026H1",
            50_000_000,
        ),
        row(
            "home/.codex/sessions/rollout-2026-01-03T00-00-00-019bafe9-1a57-7e80-bd46-45ce31157905.jsonl",
            "codex",
            "2026H1",
            2_000_000,
        ),
    ];
    let counts: BTreeMap<(String, String), u64> = [
        (("claude-code".to_owned(), "s1".to_owned()), 40),
        (("claude-code".to_owned(), "agent-a".to_owned()), 5),
        (
            (
                "codex".to_owned(),
                "019bafe9-1a57-7e80-bd46-45ce31157904".to_owned(),
            ),
            20_000,
        ),
        (
            (
                "codex".to_owned(),
                "019bafe9-1a57-7e80-bd46-45ce31157905".to_owned(),
            ),
            300,
        ),
    ]
    .into();
    inventory::apply_message_counts(&mut rows, &counts);
    let groups = inventory::groups(&rows);
    let by_key: BTreeMap<&str, &inventory::Group> =
        groups.iter().map(|g| (g.key.as_str(), g)).collect();
    assert_eq!(by_key["home/.claude/projects/-w/s1"].messages, Some(45));
    assert_eq!(
        by_key["home/.claude/projects/-w/s1"].stratum(),
        "claude-code@11-100@2026"
    );
    let long = groups.iter().find(|g| g.messages == Some(20_000)).unwrap();
    assert_eq!(long.stratum(), "codex@over-10000@2026");
    // The longest session is the tail, though under 64 MiB.
    let drawn = sample::draw(&rows, 1_000_000_000, 1, &BTreeSet::new());
    assert!(drawn.chosen.contains(&(Part::Tail, long.key.clone())));
    assert!(
        drawn
            .chosen
            .iter()
            .filter(|(p, _)| *p == Part::Body)
            .count()
            >= 2
    );
}

#[cfg(unix)]
#[test]
fn the_shipped_binary_s_discovery_lists_a_population_and_marks_databases() {
    use std::os::unix::fs::PermissionsExt;
    let (temp, root, _) = population();
    let db = root.join("home/.hermes/state.db");
    fs::create_dir_all(db.parent().unwrap()).unwrap();
    fs::write(&db, b"SQLite format 3\0").unwrap();
    let session = root.join("home/.claude/projects/-w/s1.jsonl");
    let shell = env::var("SHELL").unwrap();
    let binary = temp.path().join("polylogue");
    fs::write(&binary, format!(
        "#!{shell}\n[ \"$1 $2\" = \"dev discover\" ] || exit 2\necho '{{\"path\":\"{}\",\"origin\":\"hermes\",\"bytes\":16,\"kind\":\"tool_database\"}}'\necho '{{\"path\":\"{}\",\"origin\":\"claude-code\",\"bytes\":1,\"kind\":\"file\"}}'\n",
        db.display(), session.display()
    )).unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let rows = inventory::list(&root, &inventory::Discovery::Binary(binary), &[]).unwrap();
    let by_rel: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.rel.as_str(), r)).collect();
    assert!(by_rel["home/.hermes/state.db"].database);
    assert!(!by_rel["home/.claude/projects/-w/s1.jsonl"].database);
}

#[cfg(unix)]
#[test]
fn a_home_that_links_elsewhere_keeps_its_paths_under_home() {
    use std::os::unix::fs::PermissionsExt;
    let (temp, root, _) = population();
    let linked = temp.path().join("linked");
    fs::create_dir_all(&linked).unwrap();
    std::os::unix::fs::symlink(root.join("home"), linked.join("home")).unwrap();
    let session = root.join("home/.claude/projects/-w/s1.jsonl");
    let shell = env::var("SHELL").unwrap();
    let binary = temp.path().join("polylogue");
    // Discovery prints the resolved home's paths.
    fs::write(&binary, format!(
        "#!{shell}\necho '{{\"path\":\"{}\",\"origin\":\"claude-code\",\"bytes\":1,\"kind\":\"file\"}}'\n",
        session.display()
    )).unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let rows = inventory::list(&linked, &inventory::Discovery::Binary(binary), &[]).unwrap();
    assert_eq!(rows[0].rel, "home/.claude/projects/-w/s1.jsonl");
    assert_eq!(rows[0].group, "home/.claude/projects/-w/s1");
}

#[cfg(unix)]
#[test]
fn a_file_marked_as_a_database_that_is_not_sqlite_is_copied_as_it_is() {
    let (temp, root, listing) = population();
    let mut rows =
        inventory::list(&root, &inventory::Discovery::Listing(listing.clone()), &[]).unwrap();
    for row in rows.iter_mut() {
        row.database = true;
    }
    let inventory_dir = temp.path().join("inventory-db");
    inventory::write(
        &inventory_dir,
        &root,
        &inventory::Discovery::Listing(listing),
        &rows,
    )
    .unwrap();
    sample::create(
        &inventory_dir,
        1_000_000_000,
        1,
        &temp.path().join("s"),
        "x",
        None,
    )
    .unwrap();
    assert_eq!(
        fs::read(temp.path().join("s/x/home/.claude/projects/-w/s1.jsonl")).unwrap(),
        fs::read(root.join("home/.claude/projects/-w/s1.jsonl")).unwrap()
    );
}

#[test]
fn the_tail_counts_against_its_band_and_a_session_over_its_share_is_reported() {
    let mut rows: Vec<Row> = (0..2000)
        .map(|i| Row {
            messages: Some(50),
            ..row(
                &format!("home/.claude/projects/-w/s{i}.jsonl"),
                "claude-code",
                "2026H1",
                1_000_000,
            )
        })
        .collect();
    rows.push(Row {
        messages: Some(40_000),
        ..row(
            "home/.codex/sessions/long.jsonl",
            "codex",
            "2026H1",
            100_000_000,
        )
    });
    rows.push(Row {
        messages: Some(20_000),
        ..row(
            "home/.claude/projects/-w/long.jsonl",
            "claude-code",
            "2026H1",
            30_000_000,
        )
    });
    // At 1.6 GB the long Claude Code session's band has 1.6 G × 30 / 2,130
    // ≈ 22.5 MB, within half the session: taken as a share, not reported.
    let drawn = sample::draw(&rows, 1_600_000_000, 1, &BTreeSet::new());
    let part = |key: &str| drawn.chosen.iter().find(|(_, k)| k == key).map(|(p, _)| *p);
    assert_eq!(part("home/.claude/projects/-w/long"), Some(Part::Tail));
    assert!(drawn.over_share.is_empty(), "{:?}", drawn.over_share);
    // At 300 MB its band has about 4 MB: the session is still the origin's
    // only one over 10,000 messages that fits, so it is taken alone and
    // named. The 100 MB Codex session fits no eighth of 300 MB.
    let small = sample::draw(&rows, 300_000_000, 1, &BTreeSet::new());
    assert!(
        small.over_share.iter().any(|(stratum, group, ..)| stratum
            == "claude-code@over-10000@2026"
            && group == "home/.claude/projects/-w/long"),
        "{:?}",
        small.over_share
    );
    assert!(
        small
            .chosen
            .iter()
            .all(|(_, k)| k != "home/.codex/sessions/long.jsonl")
    );
}

#[test]
fn the_writer_s_line_becomes_named_figures() {
    let log = "<6>polylogue: stopping: started\n<6>polylogue: writer: 391467 messages, 15265239 statements (39.0 per message), 633232716 VM steps (1618 per message), 1758893 pages written (4.49 per message)\n";
    let figures = unit::writer_record(log);
    assert_eq!(
        figures,
        BTreeMap::from(
            [
                ("messages", 391_467.0),
                ("statements", 15_265_239.0),
                ("vm_steps", 633_232_716.0),
                ("pages_written", 1_758_893.0),
            ]
            .map(|(name, figure)| (name.to_owned(), figure))
        )
    );
    assert!(unit::writer_record("no record").is_empty());
}

#[test]
fn an_import_without_all_its_entries_cannot_certify_a_completed_run() {
    let pending = json!({"outcome":"degraded","value":{
        "refused":[], "work":{"errors":[]}, "readable":{"pending":["input"],"failed":[]}
    }});
    assert!(!cold::import_incomplete(Some(5), &pending));
    let mut partial = pending.clone();
    partial["value"]["refused"] = json!([{"reason":"unknown format"}]);
    assert!(cold::import_incomplete(Some(5), &partial));
    let mut unreadable = pending;
    unreadable["value"]["record_outcomes"] = json!([{"unreadable":1}]);
    assert!(cold::import_incomplete(Some(5), &unreadable));
    assert!(cold::import_incomplete(
        Some(2),
        &json!({"outcome":"error"})
    ));
    assert!(cold::import_incomplete(None, &Value::Null));
}

#[test]
fn pending_summaries_keep_a_run_from_counting_as_summarized() {
    let mut current = status(true, "complete", "complete", "complete", 0);
    current["store"]["summaries_pending"] = json!(2);
    assert!(
        !measurement::Judged {
            status: &current,
            walked: true
        }
        .summarized()
    );
}

#[test]
fn reparse_release_upgrade_cannot_force_an_origin_version() {
    use clap::Parser;

    let command = [
        "xtask",
        "bench",
        "reparse",
        "--sample",
        "sample",
        "--archive",
        "settled-archive",
        "--upgrade",
    ];
    let BenchCommand::Reparse(args) =
        bench_of(crate::Cli::try_parse_from(command).unwrap()).command
    else {
        panic!("expected reparse command");
    };
    assert!(args.upgrade);
    assert!(args.origins.is_empty());
    let error = crate::Cli::try_parse_from(command.into_iter().chain(["--origin", "codex"]))
        .err()
        .expect("upgrade must reject a forced origin");
    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn a_reparse_marks_the_chains_of_the_named_formats_or_every_chain() {
    let dir = tempfile::tempdir().unwrap();
    let index = dir.path().join("index.db");
    let made = std::process::Command::new("sqlite3")
        .arg(&index)
        .arg(
            "CREATE TABLE input_key(pk INTEGER PRIMARY KEY, origin TEXT);
             CREATE TABLE parse_state(input_pk INTEGER, chain INTEGER, parser_version TEXT);
             INSERT INTO input_key VALUES (1,'claude-code'),(2,'claude-code-side'),(3,'codex');
             INSERT INTO parse_state VALUES (1,0,'v'),(1,1,'v'),(2,0,'v'),(3,0,'v');",
        )
        .status()
        .unwrap();
    assert!(made.success());
    let versions = || {
        let out = std::process::Command::new("sqlite3")
            .arg(&index)
            .arg("SELECT group_concat(input_pk || ':' || parser_version, ' ') FROM parse_state ORDER BY input_pk, chain")
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    };
    let origins = ["claude-code".to_owned(), "codex".to_owned()];
    assert_eq!(
        cold::mark_parsed_by_another_parser(&index, &origins).unwrap(),
        3
    );
    assert_eq!(versions(), "1: 1: 2:v 3:");
    assert_eq!(cold::mark_parsed_by_another_parser(&index, &[]).unwrap(), 4);
    assert_eq!(versions(), "1: 1: 2: 3:");
}

#[test]
fn a_log_mark_counts_bytes_and_excludes_an_earlier_daemon() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("daemon.log");
    let mut file = std::fs::File::create(&log).unwrap();
    writeln!(file, "first → polylogue: writer: 4 messages").unwrap();
    let launch = unit::log_length(&log);
    writeln!(file, "second opening").unwrap();
    assert!(unit::writer_record(&unit::log_after(&log, launch)).is_empty());
    writeln!(file, "polylogue: writer: 7 messages").unwrap();
    let stop = unit::log_length(&log);
    assert_eq!(
        unit::writer_record(&unit::log_after(&log, launch))["messages"],
        7.0
    );
    assert_eq!(unit::log_after(&log, stop), "");
    file.set_len(0).unwrap();
    assert_eq!(unit::log_after(&log, launch), "");
}

// Profiles.

/// `perf script -F comm,tid,ip,sym` output: a parse worker in two stacks,
/// the main thread in one, and a frame perf could not name.
const PERF_SCRIPT: &str = "polylogue-parse 4242 \n\
\t    55d0c0a1b2c3 sqlite3VdbeExec\n\
\t    55d0c0a1b000 polylogue_store::writer::commit\n\
\t    55d0c0a1a000 std::thread::main\n\
\n\
polylogue-parse 4243 \n\
\t    55d0c0a1b2c3 sqlite3VdbeExec\n\
\t    55d0c0a1b000 polylogue_store::writer::commit\n\
\t    55d0c0a1a000 std::thread::main\n\
\n\
       polylogue 4200 \n\
\t    55d0c0a1c000 <[u8; 4] as core::fmt::Debug>::fmt\n\
\t    55d0c0a1d000 \n\
\n";

#[test]
fn perf_samples_fold_into_stacks_led_by_the_kind_of_thread() {
    let folded = profile::fold(PERF_SCRIPT.lines().map(str::to_owned));
    assert_eq!(
        folded,
        BTreeMap::from([
            (
                "parse;std::thread::main;polylogue_store::writer::commit;sqlite3VdbeExec"
                    .to_owned(),
                2
            ),
            (
                "main;[unknown];<[u8, 4] as core::fmt::Debug>::fmt".to_owned(),
                1
            ),
        ])
    );
    assert_eq!(profile::thread_kind("polylogue-summary-12"), "summary");
    assert_eq!(profile::thread_kind("polylogue-index"), "index");
    assert_eq!(profile::thread_kind("tokio-runtime-w"), "tokio-runtime-w");
}

#[test]
fn the_hottest_frames_are_given_per_kind_of_thread() {
    let folded = profile::fold(PERF_SCRIPT.lines().map(str::to_owned));
    let hot = profile::hottest(&folded, 2);
    assert_eq!(hot["samples"], 3);
    let parse = &hot["thread_kinds"][0];
    assert_eq!(parse["kind"], "parse");
    assert_eq!(parse["samples"], 2);
    assert_eq!(parse["self"][0]["frame"], "sqlite3VdbeExec");
    assert_eq!(parse["self"][0]["share"], 1.0);
    // Every frame of the stack is in both samples; two are listed.
    assert_eq!(parse["total"].as_array().unwrap().len(), 2);
    assert_eq!(parse["total"][0]["samples"], 2);
    assert_eq!(hot["thread_kinds"][1]["kind"], "main");
}

#[test]
fn a_profiler_that_cannot_record_is_refused_before_anything_is_written() {
    use clap::Parser;
    let dir = tempfile::tempdir().unwrap();
    let sample = dir.path().join("sample");
    let out = dir.path().join("runs");
    let Bench {
        command:
            BenchCommand::Profile {
                tool,
                blocked,
                workload,
            },
        ..
    } = bench_of(
        crate::Cli::try_parse_from([
            "xtask",
            "bench",
            "profile",
            "--tool",
            "perf",
            "cold",
            "--sample",
            sample.to_str().unwrap(),
            "--binary",
            "/bin/true",
            "--out",
            out.to_str().unwrap(),
        ])
        .unwrap(),
    )
    else {
        panic!("a profile");
    };
    let nowhere = |_: &str| None;
    let error = profile::run(tool, blocked, &workload, nowhere, Some("2")).unwrap_err();
    assert!(error.contains("perf is not on PATH"), "{error}");
    let found = |_: &str| Some(PathBuf::from("/bin/perf"));
    let error = profile::run(tool, false, &workload, found, Some("3\n")).unwrap_err();
    assert!(error.contains("perf_event_paranoid is 3"), "{error}");
    assert!(!out.exists(), "a refused profile wrote {}", out.display());
    let unavailable =
        |tool, blocked, level| profile::unavailable(tool, blocked, found, Some(level));
    assert_eq!(unavailable(tool, false, "2"), None);
    assert!(unavailable(ProfileTool::Samply, false, "2").is_some());
    assert_eq!(unavailable(tool, true, "1"), None);
    assert!(unavailable(tool, true, "2").is_some());
    assert_eq!(unavailable(ProfileTool::Heaptrack, false, "4"), None);
    assert!(unavailable(ProfileTool::Heaptrack, true, "1").is_some());
}

#[test]
fn regression_depends_on_measured_writer_cost_and_names_the_statement() {
    let slow = |sql, count| {
        json!({"slow_statements":[
            {"connection":"writer","sql":sql,"count":count,"longest_seconds":1.4},
            {"connection":"reader","sql":"SELECT unrelated","count":20,"longest_seconds":5.0}
        ]})
    };
    let base = slow("SELECT 1", 1);
    let scan = slow("PRAGMA foreign_key_check", 8);
    assert!(compare::check_resume(&scan, &scan, 15.).is_ok());
    assert!(compare::check_resume(&base, &slow("PRAGMA foreign_key_check", 1), 15.).is_ok());
    for sql in ["PRAGMA foreign_key_check", "SELECT count(*) FROM events"] {
        let error = compare::check_resume(&base, &slow(sql, 8), 15.).unwrap_err();
        assert!(error.contains(sql), "{error}");
    }
}

#[test]
fn compare_requires_equal_measurement_windows() {
    let mut before = recorded(2., 15.);
    before.outcome = "window".into();
    before.conditions["window_seconds"] = json!(15);
    let mut after = before.clone();
    let compare_pair = |a, b| compare::compare(&[a], &[b]);
    assert!(compare_pair(before.clone(), after.clone()).is_ok());
    after.conditions["window_seconds"] = json!(20);
    assert!(compare_pair(before.clone(), after).is_err());
    assert!(compare_pair(before, recorded(2., 15.)).is_err());
}

fn scratch_run(out: &Path, keep: bool) -> cold::Run {
    cold::Run::prepare(
        "cold",
        None,
        false,
        keep,
        out,
        Path::new("polylogue"),
        unit::Limits::default(),
        unit::Wrapper::Plain,
    )
    .unwrap()
}

#[test]
fn benchmark_scratch_is_private_and_released_on_success_and_failure() {
    use std::os::unix::fs::PermissionsExt;
    let reports = tempfile::tempdir().unwrap();
    for fail in [false, true] {
        let run = scratch_run(reports.path(), fail);
        let work = run.dir.clone();
        assert!(!work.starts_with(reports.path()));
        assert_eq!(fs::metadata(&work).unwrap().permissions().mode() & 0o077, 0);
        fs::create_dir_all(run.archive.join("index")).unwrap();
        fs::write(run.archive.join("index/index.db-wal"), "pages").unwrap();
        fs::write(work.join("progress.jsonl"), "{}").unwrap();
        fs::write(&run.log, "daemon").unwrap();
        if fail {
            // A retained run cannot publish a missing archive.
            fs::remove_dir_all(&run.archive).unwrap();
            assert!(run.finish(None).is_err());
        } else {
            assert!(run.retained_path().is_none());
            assert_eq!(fs::read_dir(reports.path()).unwrap().count(), 0);
            run.finish(None).unwrap();
        }
        assert!(!work.exists());
        assert_eq!(fs::read_dir(reports.path()).unwrap().count(), 0);
    }
}

#[test]
fn benchmark_scratch_publishes_only_requested_profiles() {
    let reports = tempfile::tempdir().unwrap();
    let run = scratch_run(reports.path(), false);
    let target = reports.path().join(&run.id);
    fs::write(run.dir.join("writer.json"), "{}").unwrap();
    fs::write(run.dir.join("perf.data-0"), "samples").unwrap();
    fs::write(run.dir.join("resources.jsonl"), "{}").unwrap();
    assert!(!target.exists());
    run.finish(None).unwrap();
    assert_eq!(fs::read(target.join("writer.json")).unwrap(), b"{}");
    assert_eq!(fs::read(target.join("perf.data-0")).unwrap(), b"samples");
    assert_eq!(fs::read_dir(target).unwrap().count(), 2);
}

#[test]
fn resource_samples_survive_profile_and_enclosing_unit_runs_without_an_archive() {
    for inherited in [true, false] {
        let reports = tempfile::tempdir().unwrap();
        let mut run = scratch_run(reports.path(), false);
        if inherited {
            run.limits.inherited = true;
        } else {
            run.wrapper = unit::Wrapper::PerfRecord { blocked: true };
        }
        let target = reports.path().join(&run.id);
        fs::write(run.dir.join("resources.jsonl"), "{\"segment\":1}\n").unwrap();
        fs::write(run.dir.join("progress.jsonl"), "private").unwrap();
        run.finish(None).unwrap();
        assert_eq!(
            fs::read_to_string(target.join("resources.jsonl")).unwrap(),
            "{\"segment\":1}\n"
        );
        assert_eq!(fs::read_dir(target).unwrap().count(), 1);
    }
}

#[test]
fn device_times_are_host_totals_for_only_the_devices_in_the_unit() {
    let sys = tempfile::tempdir().unwrap();
    for device in ["8:1", "8:2"] {
        let path = sys.path().join(device);
        fs::create_dir(&path).unwrap();
        fs::write(
            path.join("stat"),
            "10 0 2048 7 11 0 1024 22 2 37 44 0 0 0 0",
        )
        .unwrap();
    }
    let devices = profile::device_stats("8:1 rbytes=1024 wbytes=4096\n8:3 rios=1\n", sys.path());
    assert_eq!(devices.len(), 2);
    assert_eq!(
        devices["8:1"],
        serde_json::json!({
            "reads":10,"read_ms":7,"writes":11,"write_ms":22,"busy_ms":37,"weighted_ms":44
        })
    );
    assert!(devices["8:3"].is_null());
}

#[test]
fn benchmark_scratch_keeps_base_paths_and_split_index_after_shutdown() {
    use std::os::unix::fs::MetadataExt;
    let reports = tempfile::tempdir().unwrap();
    let indexes = tempfile::tempdir().unwrap();
    let run = scratch_run(reports.path(), true);
    let work = run.dir.clone();
    let base = reports.path().join(&run.id);
    let home_inode = fs::metadata(&run.home).unwrap().ino();
    let index = cold::place_index(&run.archive, indexes.path(), &run.id).unwrap();
    fs::write(index.path().join("index.db"), "index").unwrap();
    assert!(!base.join("archive").exists());
    run.finish(Some(index)).unwrap();
    assert!(!work.exists());
    let (archive, home) = appends::base_parts(&base).unwrap();
    assert_eq!(fs::metadata(home).unwrap().ino(), home_inode);
    assert_eq!(fs::read(archive.join("index/index.db")).unwrap(), b"index");
}
