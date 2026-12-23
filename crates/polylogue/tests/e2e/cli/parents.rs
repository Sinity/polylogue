use super::*;
use polylogue_model::bundle::{self, Record};
use serde_json::json;

fn exported(name: &str, text: &str, parent: Option<(&str, Option<&str>)>) -> Vec<Record> {
    let id = format!("claude-code:{name}");
    let session: polylogue_model::Session =
        serde_json::from_value(json!({"id":id,"kind":"main"})).unwrap();
    let message: polylogue_model::Message = serde_json::from_value(json!({
        "id":format!("claude-code:{name}-message"),"session":id,"role":"user",
        "blocks":[{"type":"text","text":text}]
    }))
    .unwrap();
    let mut records = vec![
        Record::Session(bundle::SessionRecord {
            copy_sources: Vec::new(),
            reference: format!("session:{}", session.id),
            commit: 1,
            session,
        }),
        Record::Message(Box::new(bundle::MessageRecord {
            reference: format!("message:{}", message.id),
            commit: 1,
            owner: message.session.clone(),
            order: 0,
            source_version: message.content_hash().unwrap(),
            block_count: 1,
            block_ordinals: vec![0],
            injections: vec![],
            bindings: vec![],
            copied_for: Vec::new(),
            message,
        })),
    ];
    if let Some((parent, branch_point)) = parent {
        let link: polylogue_model::Link = serde_json::from_value(json!({
            "kind":"fork","parent":format!("claude-code:{parent}"),"child":id,
            "branch_point":branch_point.map(|s|format!("claude-code:{s}")),"evidence":"synthetic fork marker"
        }))
        .unwrap();
        records.push(Record::Link(bundle::LinkRecord {
            reference: bundle::LinkRecord::reference(&link),
            commit: 1,
            recorded_copy: link.copies_prefix,
            link,
        }));
    }
    records
}

fn write_bundle(path: &Path, sessions: Vec<Vec<Record>>) -> Vec<u8> {
    let records: Vec<_> = sessions.into_iter().flatten().collect();
    let manifest = bundle::Manifest {
        format: bundle::FORMAT.into(),
        version: bundle::VERSION,
        selection: bundle::SelectionProof::Query {
            query: polylogue_model::BlobHash([170; 32]),
        },
        execution: None,
        selector: "sessions".into(),
        ran_at: polylogue_model::Timestamp::from_unix_ms(1).unwrap(),
        read_position: polylogue_model::ReadPosition {
            index_instance: "synthetic".into(),
            index: 1,
            inputs: 1,
            authored: 1,
            queries: 1,
        },
        missing: Vec::new(),
        counts: bundle::Counts {
            sessions: records
                .iter()
                .filter(|r| matches!(r, Record::Session(_)))
                .count() as u64,
            messages: records
                .iter()
                .filter(|r| matches!(r, Record::Message(_)))
                .count() as u64,
            links: records
                .iter()
                .filter(|r| matches!(r, Record::Link(_)))
                .count() as u64,
            ..Default::default()
        },
        flags: bundle::Flags {
            format: bundle::Format::Jsonl,
            with_blobs: false,
            read: Default::default(),
        },
        enabled_alternates: vec![],
        author: polylogue_model::Author::Operator,
        notes: vec![],
        incomplete: vec![],
        inventory: None,
        coverage: vec![],
    };
    manifest.validate().unwrap();
    let mut bytes = Vec::new();
    for record in std::iter::once(Record::Manifest(Box::new(manifest))).chain(records) {
        record.validate().unwrap();
        serde_json::to_writer(&mut bytes, &record).unwrap();
        bytes.push(b'\n');
    }
    std::fs::write(path, &bytes).unwrap();
    bytes
}

struct Reading {
    items: Vec<polylogue_model::read::ReadItem>,
    pages: usize,
    exit_code: Option<i32>,
}
fn read(
    env: &crate::Fixture,
    session: &str,
    inherited: bool,
    format: &str,
    budget: &str,
) -> Reading {
    let target = format!("session:{session}");
    let mut args = vec![
        "--deadline".into(),
        "none".into(),
        "--json".into(),
        target,
        "read".into(),
        "--format".into(),
        format.into(),
        "--budget".into(),
        budget.into(),
    ];
    if inherited {
        args.push("--show".into());
        args.push("inherited".into());
    }
    let out = cli(env, &args.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(matches!(out.status.code(), Some(0 | 5)), "{out:?}");
    let exit_code = out.status.code();
    let mut page = read_page(json(&out));
    let mut items = Items::default();
    let mut seen = std::collections::BTreeSet::new();
    let mut pages = 0;
    loop {
        assert!(!page.document.items.is_empty(), "empty continuation");
        items.extend(&page.document.items);
        pages += 1;
        let Some(next) = page.document.footer.next else {
            break;
        };
        assert!(
            seen.insert(serde_json::to_string(&next.request).unwrap()),
            "repeated continuation"
        );
        page = followed_page(env, &next);
    }
    Reading {
        items: items.finish(),
        pages,
        exit_code,
    }
}
fn messages(reading: &Reading) -> Vec<String> {
    reading
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::MessageHeader { .. } => {
                let polylogue_model::Reference::Message(id) =
                    polylogue_model::Reference::parse(&item.source.reference).unwrap()
                else {
                    panic!("message header has a non-message source: {:?}", item.source);
                };
                Some(id.to_string())
            }
            _ => None,
        })
        .collect()
}
fn texts(reading: &Reading) -> Vec<&str> {
    reading
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}
fn issues(reading: &Reading) -> Vec<polylogue_model::read::ParentIssue> {
    reading
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::LinkIssue { issue } => Some(issue.clone()),
            _ => None,
        })
        .collect()
}
fn lineage(reading: &Reading) -> &polylogue_model::read::ValueState<bool> {
    reading
        .items
        .iter()
        .find_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::Card { card } => match card.as_ref() {
                polylogue_model::read::Card::Session {
                    lineage_complete, ..
                } => Some(lineage_complete),
                _ => None,
            },
            _ => None,
        })
        .expect("selected session has explicit lineage completeness")
}
fn sid(name: &str) -> polylogue_model::SessionId {
    polylogue_model::SessionId::parse(&format!("claude-code:{name}")).unwrap()
}

const CODEX_PARENT: &str = "019a0000-0000-7000-8000-000000000001";
const CODEX_CHILD: &str = "019a0000-0000-7000-8000-000000000002";

fn archive_fixture(root: &Path) -> crate::Fixture {
    std::fs::create_dir_all(root).unwrap();
    crate::Fixture::new(
        &root.join("archive"),
        &root.join("home"),
        &root.join("config"),
    )
}

fn codex_through_point(home: &Path) {
    let rollouts = home.join(".codex/sessions/2026/03/01");
    std::fs::create_dir_all(&rollouts).unwrap();
    let record = |n: u64, kind: &str, payload: serde_json::Value| {
        format!(
            "{}\n",
            json!({"timestamp":format!("2026-03-01T10:00:{n:02}Z"),
                   "ordinal":n,"type":kind,"payload":payload})
        )
    };
    let message = |n, id, text| {
        record(
            n,
            "response_item",
            json!({"type":"message","id":id,"role":"user",
            "content":[{"type":"input_text","text":text}]}),
        )
    };
    let parent_header = json!({"id":CODEX_PARENT,"session_id":CODEX_PARENT,"source":"exec",
        "timestamp":"2026-03-01T10:00:00Z","cwd":"/work/synthetic"});
    let first = message(3, "through", "copied through point");
    let parent = record(1, "session_meta", parent_header.clone())
        + &first
        + &message(5, "parent-tail", "outside the cut");
    let child = record(
        1,
        "session_meta",
        json!({"id":CODEX_CHILD,"session_id":CODEX_PARENT,
            "parent_thread_id":CODEX_PARENT,"forked_from_id":CODEX_PARENT,"thread_source":"subagent",
            "subagent_history_start_ordinal":4,"source":{"subagent":{"thread_spawn":{
                "parent_thread_id":CODEX_PARENT,"depth":1}}}}),
    ) + &record(2, "session_meta", parent_header)
        + &first
        + &message(4, "child-own", "child's own message");
    for (id, bytes) in [(CODEX_PARENT, parent), (CODEX_CHILD, child)] {
        std::fs::write(
            rollouts.join(format!("rollout-2026-03-01T10-00-00-{id}.jsonl")),
            bytes,
        )
        .unwrap();
    }
}

fn write_reading_bundle(env: &crate::Fixture, selection: &str, output: &Path) -> Vec<Record> {
    std::fs::create_dir(output).unwrap();
    let out = cli(
        env,
        &[
            "--deadline",
            "none",
            "--json",
            selection,
            "read",
            "--format",
            "jsonl",
            "--hide",
            "inherited",
            "--to",
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    std::fs::read_to_string(output.join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Imports `bundle` and waits until it can be read. An import answers after
/// two seconds whether or not the index holds all of it yet.
fn import_reading_bundle(env: &crate::Fixture, bundle: &Path) {
    let out = cli(
        env,
        &[
            "--deadline",
            "none",
            "--json",
            "import",
            bundle.to_str().unwrap(),
        ],
    );
    let answer = json(&out);
    assert_eq!(answer["refused"], json!([]), "{out:?}");
    if !out.status.success() {
        assert_eq!(out.status.code(), Some(5), "{out:?}");
        assert_eq!(answer["readable"]["failed"], json!([]), "{out:?}");
    }
    wait_caught_up(env);
}

fn assert_codex_through_point(env: &crate::Fixture) {
    let child = read(env, &format!("codex:{CODEX_CHILD}"), true, "json", "10000");
    assert_eq!(messages(&child), ["codex:through", "codex:child-own"]);
    assert!(issues(&child).is_empty(), "{:?}", issues(&child));
}

#[test]
fn native_bundle_through_point_survives_whole_and_repeated_transfers() {
    let root = tempfile::tempdir().unwrap();
    let original = root.path().join("original");
    let source = archive_fixture(&original);
    codex_through_point(&original.join("home"));
    let _source: crate::cli::Daemon = start_daemon(&source);
    wait_status(&source, |status| status["store"]["messages"] == 3);
    assert_codex_through_point(&source);

    let query = "sessions where origin:codex AND physical:true";
    let mut first_records = None;
    let mut previous = &source;
    let restores = ["first", "second"].map(|name| archive_fixture(&root.path().join(name)));
    let mut daemons = Vec::new();
    for (generation, target) in restores.iter().enumerate() {
        let path = root.path().join(format!("whole-{generation}"));
        let records = write_reading_bundle(previous, query, &path);
        assert_eq!(
            records
                .iter()
                .filter(|r| matches!(r, Record::Session(_)))
                .count(),
            2
        );
        let link = records
            .iter()
            .find_map(|record| match record {
                Record::Link(record) if record.link.branch_point.is_some() => Some(&record.link),
                _ => None,
            })
            .expect("the transfer carries the recorded branch point");
        assert_eq!(
            link.branch_point.as_ref().unwrap().to_string(),
            "codex:through"
        );
        let mut orders = records
            .iter()
            .filter_map(|record| match record {
                Record::Message(record) => Some((
                    record.message.id.clone(),
                    record.message.session.clone(),
                    record.order,
                    record.source_version,
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        orders.sort();
        match &first_records {
            Some(first) => assert_eq!(&orders, first),
            None => first_records = Some(orders),
        }
        daemons.push(start_daemon(target));
        import_reading_bundle(target, &path);
        assert_codex_through_point(target);
        previous = target;
    }
}

#[test]
fn native_bundle_through_point_replays_when_subset_parent_arrives() {
    let root = tempfile::tempdir().unwrap();
    let original = root.path().join("original");
    let source = archive_fixture(&original);
    codex_through_point(&original.join("home"));
    let _source: crate::cli::Daemon = start_daemon(&source);
    wait_status(&source, |status| status["store"]["messages"] == 3);
    assert_codex_through_point(&source);

    let subset = root.path().join("subset");
    let child = format!("codex:{CODEX_CHILD}");
    let records = write_reading_bundle(&source, &format!("session:{child}"), &subset);
    let names: Vec<_> = records
        .iter()
        .filter_map(|record| match record {
            Record::Message(record) => Some(record.message.id.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["codex:child-own"]);
    assert!(records.iter().any(|record| matches!(record, Record::Link(record)
        if record.link.branch_point.as_ref().is_some_and(|point| point.to_string() == "codex:through"))));
    let target = archive_fixture(&root.path().join("restored"));
    let _target: crate::cli::Daemon = start_daemon(&target);
    import_reading_bundle(&target, &subset);
    let partial = read(&target, &child, true, "json", "10000");
    assert_eq!(messages(&partial), ["codex:child-own"]);
    assert!(partial.items.iter().any(|item| matches!(
        &item.kind,
        polylogue_model::read::ItemKind::LinkIssue { .. }
            | polylogue_model::read::ItemKind::Indicator {
                indicator: polylogue_model::read::IndicatorKind::Continues,
                ..
            }
    )));

    let parent = root.path().join("parent");
    write_reading_bundle(&source, &format!("session:codex:{CODEX_PARENT}"), &parent);
    import_reading_bundle(&target, &parent);
    assert_codex_through_point(&target);
}

#[test]
fn native_bundle_preserves_absent_empty_and_mixed_copy_runs() {
    use polylogue_model::{CopyMode, CopyRun, PrefixSource};

    let root = tempfile::tempdir().unwrap();
    let source = archive_fixture(&root.path().join("original"));
    let _source: crate::cli::Daemon = start_daemon(&source);
    let parent = sid("copy-parent");
    let empty = sid("empty-list");
    let mixed = sid("mixed-runs");
    let make_run = |child, mode, input: &str| CopyRun {
        parent: parent.clone(),
        child,
        mode,
        source: PrefixSource {
            input: input.into(),
            chain: 1,
            parse_version: "synthetic=1".into(),
        },
    };
    let empty_run = make_run(empty, CopyMode::Listed, "empty-original");
    let listed_run = make_run(mixed.clone(), CopyMode::Listed, "listed-original");
    let chain_run = make_run(mixed, CopyMode::FromChain, "chain-original");
    let declarations = [
        ("empty-list", vec![(empty_run, 0)]),
        (
            "mixed-runs",
            vec![(listed_run.clone(), 1), (chain_run.clone(), 1)],
        ),
        ("absent-list", Vec::new()),
    ];
    let mut parent_records = exported("copy-parent", "shared prompt", None);
    let witnesses = vec![
        bundle::CopiedFor {
            run: listed_run,
            position: [u64::MAX, 7],
            agreeing_blocks: None,
        },
        bundle::CopiedFor {
            run: chain_run,
            position: [24, 3],
            agreeing_blocks: None,
        },
    ];
    let Record::Message(parent_message) = &mut parent_records[1] else {
        unreachable!()
    };
    parent_message.copied_for = witnesses.clone();
    let mut records = vec![parent_records];
    for (name, sources) in declarations {
        let mut child = exported(
            name,
            "own prompt",
            Some(("copy-parent", Some("copy-parent-message"))),
        );
        let Record::Session(session) = &mut child[0] else {
            unreachable!()
        };
        session.copy_sources = sources
            .into_iter()
            .map(|(run, count)| bundle::CopyDeclaration {
                run,
                expected_members: Some(count),
            })
            .collect();
        records.push(child);
    }
    let input = root.path().join("observed.jsonl");
    write_bundle(&input, records);
    import_reading_bundle(&source, &input);

    let target = archive_fixture(&root.path().join("restored"));
    let _target: crate::cli::Daemon = start_daemon(&target);
    let subset = root.path().join("children");
    let subset_records = write_reading_bundle(
        &source,
        "sessions where physical:true AND NOT id:claude-code:copy-parent",
        &subset,
    );
    let expected = [
        ("absent-list", None),
        ("empty-list", Some(&[0][..])),
        ("mixed-runs", Some(&[1, 1][..])),
    ];
    for (name, counts) in expected {
        let header = subset_records
            .iter()
            .find_map(|record| match record {
                Record::Session(record) if record.session.id.native().as_str() == name => {
                    Some(record)
                }
                _ => None,
            })
            .expect("selected physical child");
        assert_eq!(
            header
                .copy_sources
                .iter()
                .map(|copy| copy.expected_members.unwrap())
                .collect::<Vec<_>>(),
            counts.unwrap_or(&[]),
            "{name}"
        );
    }
    import_reading_bundle(&target, &subset);

    let bare_parent = root.path().join("parent-without-witnesses.jsonl");
    write_bundle(
        &bare_parent,
        vec![exported("copy-parent", "shared prompt", None)],
    );
    import_reading_bundle(&target, &bare_parent);
    let partial = read(
        &target,
        &sid("mixed-runs").to_string(),
        true,
        "json",
        "10000",
    );
    assert_eq!(texts(&partial), ["own prompt"]);
    let missing: std::collections::BTreeSet<_> = issues(&partial)
        .into_iter()
        .map(|issue| {
            let polylogue_model::read::ParentIssue::IncompleteCopy {
                run,
                expected: 1,
                available: 0,
            } = issue
            else {
                panic!("unexpected issue {issue:?}");
            };
            *run
        })
        .collect();
    assert_eq!(
        missing,
        witnesses.iter().map(|copy| copy.run.clone()).collect()
    );

    let parent_bundle = root.path().join("parent");
    let parent_records =
        write_reading_bundle(&source, "session:claude-code:copy-parent", &parent_bundle);
    let mut observed = parent_records
        .iter()
        .find_map(|record| match record {
            Record::Message(record) => Some(record.copied_for.clone()),
            _ => None,
        })
        .expect("parent's own message");
    let mut expected = witnesses;
    observed.sort();
    expected.sort();
    assert_eq!(observed, expected);
    import_reading_bundle(&target, &parent_bundle);

    for archive in [&source, &target] {
        for (name, want) in [
            ("absent-list", &["shared prompt", "own prompt"][..]),
            ("empty-list", &["own prompt"][..]),
            ("mixed-runs", &["shared prompt", "own prompt"][..]),
        ] {
            let restored = read(archive, &sid(name).to_string(), true, "json", "10000");
            assert_eq!(texts(&restored), want, "{name}");
            assert!(
                issues(&restored).is_empty(),
                "{name}: {:?}",
                issues(&restored)
            );
        }
    }
}

#[test]
fn cli_reads_deep_parents_and_reports_incomplete_parent_prefixes() {
    // Exercise a read with more than 65 ancestors.
    const CHAIN_SESSIONS: usize = 67;
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let archive = dir.path().join("archive");
    let config = dir.path().join("config");
    let env = crate::Fixture::new(archive.as_path(), home.as_path(), config.as_path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let mut sessions = Vec::new();
    for i in 0..CHAIN_SESSIONS {
        let parent = format!("s{}", i.saturating_sub(1));
        let branch_point = format!("{parent}-message");
        sessions.push(exported(
            &format!("s{i}"),
            &format!("message {i} λ🙂"),
            (i > 0).then_some((parent.as_str(), Some(branch_point.as_str()))),
        ));
    }
    sessions.push(exported(
        "prefix-parent",
        "unselected parent tail",
        Some(("s1", Some("s1-message"))),
    ));
    sessions.push(exported(
        "prefix-child",
        "selected child",
        Some(("prefix-parent", Some("s0-message"))),
    ));
    sessions.push(exported(
        "missing-branch-point",
        "available λ🙂 --token=synthetic-parents-secret",
        Some(("s0", Some("absent-message"))),
    ));
    sessions.push(exported(
        "absent-branch-point",
        "available child",
        Some(("s0", None)),
    ));
    sessions.push(exported(
        "orphan",
        "available orphan",
        Some(("unavailable", Some("unavailable-message"))),
    ));
    sessions.push(exported(
        "cycle-a",
        "cycle a",
        Some(("cycle-b", Some("cycle-b-message"))),
    ));
    sessions.push(exported(
        "cycle-b",
        "cycle b",
        Some(("cycle-a", Some("cycle-a-message"))),
    ));
    let path = dir.path().join("synthetic-bundle.jsonl");
    let original = write_bundle(&path, sessions);
    import_reading_bundle(&env, &path);
    assert_eq!(
        wait_caught_up(&env)["store"]["messages"],
        CHAIN_SESSIONS + 7
    );
    use polylogue_model::read::{ParentIssue, ValueState};
    let leaf = format!("claude-code:s{}", CHAIN_SESSIONS - 1);
    let deep = read(&env, &leaf, true, "json", "10000");
    assert_eq!(deep.exit_code, Some(0));
    assert_eq!(lineage(&deep), &ValueState::known(true));
    assert!(issues(&deep).is_empty());
    assert_eq!(
        messages(&deep),
        (0..CHAIN_SESSIONS)
            .map(|i| format!("claude-code:s{i}-message"))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        texts(&deep),
        (0..CHAIN_SESSIONS)
            .map(|i| format!("message {i} λ🙂"))
            .collect::<Vec<_>>()
    );
    let prefix = read(&env, "claude-code:prefix-child", true, "json", "10000");
    assert_eq!(prefix.exit_code, Some(0));
    assert_eq!(lineage(&prefix), &ValueState::known(true));
    assert!(issues(&prefix).is_empty());
    assert_eq!(
        messages(&prefix),
        ["claude-code:s0-message", "claude-code:prefix-child-message"]
    );
    assert_eq!(texts(&prefix), ["message 0 λ🙂", "selected child"]);
    for (name, issue, count) in [
        (
            "missing-branch-point",
            ParentIssue::MissingBranchPoint {
                child: sid("missing-branch-point"),
                parent: sid("s0"),
                branch_point: Some("claude-code:absent-message".into()),
            },
            1,
        ),
        (
            "absent-branch-point",
            ParentIssue::MissingBranchPoint {
                child: sid("absent-branch-point"),
                parent: sid("s0"),
                branch_point: None,
            },
            1,
        ),
        (
            "orphan",
            ParentIssue::MissingParent {
                child: sid("orphan"),
                parent: sid("unavailable"),
            },
            1,
        ),
        (
            "cycle-a",
            ParentIssue::Cycle {
                session: sid("cycle-a"),
            },
            2,
        ),
    ] {
        let reading = read(&env, &format!("claude-code:{name}"), true, "json", "10000");
        assert_eq!(lineage(&reading), &ValueState::known(false));
        assert_eq!(issues(&reading), [issue]);
        let mut selected = messages(&reading);
        assert_eq!(selected.len(), count);
        selected.sort();
        let mut expected = if name == "cycle-a" {
            vec![
                "claude-code:cycle-a-message".to_owned(),
                "claude-code:cycle-b-message".to_owned(),
            ]
        } else {
            vec![format!("claude-code:{name}-message")]
        };
        expected.sort();
        assert_eq!(
            selected, expected,
            "only the available proven messages may appear"
        );
    }
    let own = read(
        &env,
        "claude-code:missing-branch-point",
        false,
        "json",
        "10000",
    );
    assert_eq!(lineage(&own), &ValueState::NotApplicable);
    assert!(issues(&own).is_empty());
    assert_eq!(messages(&own), ["claude-code:missing-branch-point-message"]);
    for format in ["terminal", "markdown", "html"] {
        let reading = read(
            &env,
            "claude-code:missing-branch-point",
            true,
            format,
            "10000",
        );
        assert_eq!(lineage(&reading), &ValueState::known(false));
        assert_eq!(
            issues(&reading),
            [ParentIssue::MissingBranchPoint {
                child: sid("missing-branch-point"),
                parent: sid("s0"),
                branch_point: Some("claude-code:absent-message".into())
            }]
        );
        assert_eq!(
            texts(&reading),
            ["available λ🙂 --token=synthetic-parents-secret"]
        );
        assert_eq!(
            messages(&reading),
            ["claude-code:missing-branch-point-message"],
            "unproven parent included"
        );
    }
    let paged = read(&env, "claude-code:missing-branch-point", true, "json", "2");
    assert!(paged.pages > 1);
    let issue_position = paged
        .items
        .iter()
        .position(|item| matches!(item.kind, polylogue_model::read::ItemKind::LinkIssue { .. }))
        .unwrap();
    let message_position = paged
        .items
        .iter()
        .position(|item| {
            matches!(
                item.kind,
                polylogue_model::read::ItemKind::MessageHeader { .. }
            )
        })
        .unwrap();
    assert!(
        issue_position < message_position,
        "lineage issue family must precede message family across resume"
    );
    assert_eq!(lineage(&paged), &ValueState::known(false));
    assert_eq!(
        issues(&paged),
        [ParentIssue::MissingBranchPoint {
            child: sid("missing-branch-point"),
            parent: sid("s0"),
            branch_point: Some("claude-code:absent-message".into())
        }]
    );
    assert_eq!(
        messages(&paged),
        ["claude-code:missing-branch-point-message"]
    );
    assert_eq!(
        texts(&paged),
        ["available λ🙂 --token=synthetic-parents-secret"]
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
    let context = cli(
        &env,
        &[
            "--json",
            "session:claude-code:missing-branch-point",
            "brief",
        ],
    );
    assert!(context.status.success(), "{context:?}");
    let context = json(&context)["reply"]["steps"][0]["outcome"]["reply"]["reply"].clone();
    let issue = "fork from claude-code:s0 to claude-code:missing-branch-point has no available branch point (claude-code:absent-message)";
    assert!(
        context["prepared"]["text"]
            .as_str()
            .unwrap()
            .lines()
            .any(|line| line == format!("Parents incomplete: {issue}")),
        "{context}"
    );
    let inherited: Vec<_> = context["prepared"]["left_out"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["item"] == "inherited session content")
        .collect();
    assert_eq!(
        inherited,
        [&json!({"item": "inherited session content", "reason": issue})]
    );
}
