//! An export imported into a fresh archive gives the same sessions and IDs,
//! and the same user state: notes with their revisions, withdrawals and
//! judgments, settings, saved results, deliveries, import
//! jobs, restored as recorded historical effects through the bundle.
use super::*;
use polylogue_model::annotation::{
    AnnotationKind, AnnotationPatch, Change, LinkRole, NewAnnotation, NewAnnotationLink,
};
use polylogue_model::bundle::{
    AuthoredRecord, CopyDeclaration, Counts, Flags, Format, LinkRecord, Manifest, MessageRecord,
    ReadSnapshot, Record, SessionRecord,
};
use polylogue_model::user::{Delivery, UserRequest, UserWrite};
use polylogue_model::user::{ImportJobCounts, ImportJobReport, NewImportJob};
use polylogue_model::{Author, CopyMode, CopyRun, DeliveryOutcome, Reference, Timestamp};
use std::io::Write;

/// The user-state tables, row by row, without commit numbers, which
/// count this archive's own transactions. Whether an action may run here is
/// checked separately: imported deliveries and import jobs are historical.
const USER_STATE: &[(&str, &str)] = &[
    (
        "request",
        "id, content_hash, created_at, request, outcome, effect",
    ),
    (
        "annotation",
        "id,root,kind,key,value,author,via,machine,created_at,valid_until",
    ),
    ("annotation_link", "annotation,role,ref,seen_hash,quote"),
    ("revision_standing", "*"),
    (
        "saved_result",
        "id, name, query, ran_at, read_position, unit, shape, columns_json, match_columns_json, output_json, row_identity, coverage_json, row_count",
    ),
    ("saved_result_row", "*"),
    (
        "delivery",
        "id, recipient_kind, recipient_id, sender, event, cwd, at, content_hash, bytes, body, refs_json, left_out_json, channel, control, chat",
    ),
    (
        "delivery_event",
        "delivery, outcome, at, detail, channel, reason, chat",
    ),
    ("import_job", "id, provider, since, created_at"),
    (
        "import_job_event",
        "job, at, kind, by, provider_position, listed, captured, unchanged, failed, detail",
    ),
];

fn user_state(w: &ClaudeHome) -> Vec<(String, serde_json::Value)> {
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    USER_STATE
        .iter()
        .map(|(table, columns)| {
            let mut rows: Vec<String> = reader
                .query(&format!("SELECT {columns} FROM authored.{table}"), &[])
                .unwrap()
                .iter()
                .map(ToString::to_string)
                .collect();
            rows.sort();
            ((*table).to_owned(), serde_json::json!(rows))
        })
        .collect()
}

fn request(n: u32, write: UserWrite, author: Author) -> UserRequest {
    UserRequest {
        authorship: polylogue_model::authorship::Authorship {
            author,
            via: polylogue_model::authorship::Channel::Cli,
        },
        id: format!("0199d8a0-0000-7000-8000-{n:012}"),
        machine: "synthetic-machine".into(),
        at: Timestamp::from_unix_ms(1_790_000_000_000 + i64::from(n) * 1000).unwrap(),
        write,
    }
}

fn note(kind: AnnotationKind, target: &str, revises: Option<String>) -> UserWrite {
    let value = serde_json::json!(format!("synthetic {}", kind.as_str()));
    if let Some(base) = revises {
        return UserWrite::ReviseAnnotations {
            bases: vec![polylogue_model::RevisionReference::exact(
                base.clone(),
                base,
            )],
            patch: AnnotationPatch {
                value: Change::Set(value),
                ..Default::default()
            },
            patches: Vec::new(),
            additions: Vec::new(),
        };
    }
    UserWrite::Assert {
        annotations: vec![NewAnnotation {
            kind,
            key: if kind == AnnotationKind::Judgment {
                Some("accepted".into())
            } else {
                None
            },
            value: Some(value),
            valid_until: None,
            links: vec![NewAnnotationLink {
                role: LinkRole::About,
                reference: Reference::parse(target).unwrap(),
            }],
        }],
    }
}

fn stored_authored(w: &ClaudeHome) -> Vec<polylogue_model::authored::PreparedRequest> {
    let mut records = Vec::new();
    w.reads()
        .reader()
        .unwrap()
        .visit_authored(&mut |prepared| {
            records.push(prepared.clone());
            Ok(())
        })
        .unwrap();
    records
}

fn export_file(w: &ClaudeHome, sessions: &[&str]) -> std::path::PathBuf {
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let mut records = Vec::new();
    let mut counts = Counts::default();
    let mut seen_links = std::collections::BTreeSet::new();
    for id in sessions {
        let id = SessionId::parse(id).unwrap();
        let session = reader.session(&id).unwrap().unwrap();
        records.push(Record::Session(SessionRecord {
            copy_sources: reader.copy_sources(&id).unwrap(),
            reference: format!("session:{id}"),
            commit: reader.session_commit(&id).unwrap().unwrap(),
            session,
        }));
        counts.sessions += 1;
        for message in reader.messages(&id, false).unwrap() {
            let (message, block_selection) = reader
                .message_with_block_selection(&message.id)
                .unwrap()
                .unwrap();
            records.push(Record::Message(Box::new(MessageRecord {
                reference: format!("message:{}", message.id),
                commit: reader.message_commit(&message.id).unwrap().unwrap(),
                owner: reader.message_session(&message.id).unwrap().unwrap(),
                order: reader.message_order(&message.id).unwrap().unwrap(),
                source_version: block_selection.source_version,
                block_count: block_selection.block_count,
                block_ordinals: block_selection.block_ordinals,
                injections: Vec::new(),
                bindings: Vec::new(),
                copied_for: reader.copied_for(&message.id).unwrap(),
                message,
            })));
            counts.messages += 1;
        }
        reader
            .visit_event_records(&id, 0, |event| {
                records.push(Record::Event(event));
                counts.events += 1;
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        let mut links = Vec::new();
        reader
            .visit_links(&id, 0, |link| {
                links.push(link);
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        for (link, recorded_copy) in links {
            let reference = LinkRecord::reference(&link);
            if seen_links.insert(reference.clone()) {
                records.push(Record::Link(LinkRecord {
                    reference,
                    commit: reader.link_commit(&link).unwrap().unwrap(),
                    link,
                    recorded_copy,
                }));
                counts.links += 1;
            }
        }
    }
    let commits: std::collections::BTreeMap<_, _> = reader
        .query("SELECT id,commit_number FROM authored.request", &[])
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap().to_owned(),
                row["commit_number"].as_u64().unwrap(),
            )
        })
        .collect();
    reader
        .visit_authored(&mut |prepared| {
            records.push(Record::Authored(Box::new(AuthoredRecord {
                reference: format!("request:{}", prepared.request.id),
                commit: commits[&prepared.request.id],
                prepared: prepared.clone(),
            })));
            counts.authored += 1;
            Ok(())
        })
        .unwrap();
    records.sort_by(|a, b| (a.commit(), a.reference()).cmp(&(b.commit(), b.reference())));
    let manifest = Manifest::from_snapshot(
        ReadSnapshot {
            selection: polylogue_model::bundle::BundleSelection::Query {
                query: polylogue_model::BlobHash([0; 32]),
            },
            execution: None,
            selector: "synthetic session and authored state".into(),
            ran_at: Timestamp::from_unix_ms(1_790_000_000_000).unwrap(),
            read_position: reader.read_position().unwrap(),
            missing: Vec::new(),
            enabled_alternates: Vec::new(),
            author: Author::Operator,
            notes: Vec::new(),
            incomplete: Vec::new(),
        },
        counts,
        Flags {
            format: Format::Jsonl,
            with_blobs: false,
            read: polylogue_model::read::ReadOptions::default(),
        },
        None,
    );
    let (mut file, path) = tempfile::Builder::new()
        .prefix("records-")
        .suffix(".jsonl")
        .tempfile_in(&w.dir)
        .unwrap()
        .keep()
        .unwrap();
    for record in std::iter::once(Record::Manifest(Box::new(manifest))).chain(records) {
        record.validate().unwrap();
        serde_json::to_writer(&mut file, &record).unwrap();
        file.write_all(b"\n").unwrap();
    }
    path
}

#[test]
fn an_export_imported_into_a_fresh_archive_gives_the_same_sessions_ids_and_user_state() {
    let w = ClaudeHome::new();
    w.append(
        "s1.jsonl",
        &(user("u1", "s1", "hello") + &assistant("a1", "s1", "hi") + &user("u2", "s1", "more")),
    );
    let (mut e, _lock) = w.engine(64 << 20);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    let writes = e.writer();
    let agent = Author::Agent(Some(SessionId::parse("claude-code:s1").unwrap()));
    let n = std::cell::Cell::new(0);
    let write_as = |w: UserWrite, author: Author| {
        n.set(n.get() + 1);
        writes
            .archive()
            .user(polylogue_store::writer::CheckedRequest {
                request: request(n.get(), w, author),
                scope: None,
                preparation: Some(polylogue_store::user_writes::PreparationContext::new(vec![
                    "claude-code".into(),
                ])),
                parent: None,
            })
            .unwrap()
            .id
    };
    let write = |w| write_as(w, Author::Operator);
    let write_note =
        |kind, author, target: &str, revises| write_as(note(kind, target, revises), author);
    let first = write_note(
        AnnotationKind::Note,
        Author::Operator,
        "session:claude-code:s1",
        None,
    );
    write_note(
        AnnotationKind::Note,
        Author::Operator,
        "session:claude-code:s1",
        Some(first),
    );
    let finding = write_note(
        AnnotationKind::Finding,
        agent.clone(),
        "session:claude-code:s1",
        None,
    );
    write_note(
        AnnotationKind::Judgment,
        Author::Operator,
        &format!("annotation:{finding}@{finding}"),
        None,
    );
    let withdrawn = write_note(AnnotationKind::Lesson, agent, "repo:synthetic", None);
    write(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::Annotation(polylogue_model::RevisionReference {
            root: withdrawn,
            revision: None,
        })],
        reason: Some("superseded".into()),
    });
    // Authored notes keep their explicit session targets.
    write_note(
        AnnotationKind::Note,
        Author::Operator,
        "session:claude-code:s2",
        None,
    );
    write(UserWrite::SetSetting {
        key: "browser.actions".into(),
        value: "on".into(),
        machine: None,
    });
    write(UserWrite::Save(Box::new(polylogue_model::user::Save {
        origin: None,
        name: Some("kept".into()),
        query: "sessions".into(),
        rows_json: "{\"unit\":\"sessions\",\"columns\":[],\"rows\":[]}".into(),
        read_position: "{}".into(),
        denominator: None,
        watch: None,
        outcomes: None,
    })));
    write(UserWrite::Save(Box::new(polylogue_model::user::Save {
        origin: None,
        name: Some("partial".into()),
        query: "sessions | fields id".into(),
        rows_json: serde_json::json!({"unit":"sessions","shape":"rows","columns":[{"name":"id","kind":"text"}],"rows":[{"id":"claude-code:s1"}],"identities":[["claude-code:s1"]],"incomplete":["search_text"]}).to_string(),
        read_position: "{}".into(),
        denominator: None,
        watch: None,
        outcomes: None,
    })));
    let delivery = write(UserWrite::Deliver(Delivery {
        recipient_kind: "session".into(),
        recipient_id: Some("claude-code:s1".into()),
        sender: polylogue_model::DeliverySender::Hook,
        event: polylogue_model::DeliveryEvent::SessionStart,
        cwd: Some("/synthetic".into()),
        text: "a synthetic brief".into(),
        refs: vec!["session:claude-code:s1".into()],
        left_out: vec![],
        read_position: None,
        channel: None,
        control: None,
        chat: None,
    }));
    write(UserWrite::DeliveryEvent {
        delivery,
        outcome: DeliveryOutcome::Delivered,
        channel: None,
        reason: None,
        detail: None,
    });
    write(UserWrite::Deliver(Delivery {
        recipient_kind: "session".into(),
        recipient_id: None,
        sender: polylogue_model::DeliverySender::Act,
        event: polylogue_model::DeliveryEvent::FirstTurn,
        cwd: None,
        text: "synthetic".into(),
        refs: vec![],
        left_out: vec![],
        read_position: None,
        channel: Some(polylogue_model::live::channel::Channel::Browser),
        control: None,
        chat: Some(Box::new(polylogue_model::chat::ChatTurn {
            provider: "chatgpt".into(),
            conversation: None,
            project: None,
            model: None,
            effort: None,
            submit: false,
            needs_approval: false,
            attachments: vec![],
        })),
    }));
    let turn = write(UserWrite::ChatClaim {
        by: "extension-1".into(),
    });
    write(UserWrite::ChatUpdate {
        delivery: turn,
        claim: polylogue_model::chat::ChatClaim {
            by: "extension-1".into(),
            generation: format!("0199d8a0-0000-7000-8000-{:012}", n.get()),
        },
        update: Box::new(polylogue_model::chat::ChatUpdate::Drafted {
            url: "https://chatgpt.com/".into(),
            model: None,
            effort: None,
            project: None,
            attachment_count: 0,
        }),
    });
    write(UserWrite::ImportJobStart(NewImportJob {
        id: "0199d8a0-0000-7000-8000-00000000b001".into(),
        provider: "chatgpt".into(),
        since: None,
    }));
    let job = write(UserWrite::ImportJobClaim {
        by: "extension-1".into(),
        deferred: Vec::new(),
    });
    let generation = format!("0199d8a0-0000-7000-8000-{:012}", n.get());
    for kind in ["verified", "finished"] {
        write(UserWrite::ImportJobReport {
            job: job.clone(),
            by: "extension-1".into(),
            report: ImportJobReport {
                kind: kind.into(),
                generation: generation.clone(),
                scope: Some("workspace-a".into()),
                historical_position: None,
                counts: ImportJobCounts {
                    listed: 2,
                    captured: 1,
                    unchanged: 1,
                    failed: 0,
                },
                detail: None,
            },
        });
    }
    write_note(
        AnnotationKind::Note,
        Author::Operator,
        "session:claude-code:s1",
        None,
    );
    let original = w.export("claude-code:s1");
    assert_eq!(w.count(r#"SELECT count(*) AS n FROM authored.saved_result WHERE name='partial' AND row_count=1 AND coverage_json='["search_text"]'"#),1);
    assert_eq!(w.count("SELECT count(*) AS n FROM authored.saved_result WHERE name='kept' AND row_count=0 AND coverage_json='[]'"),1);
    let source_state = user_state(&w);
    let source_authored = stored_authored(&w);
    let file = export_file(&w, &["claude-code:s1"]);

    let fresh = ClaudeHome::new();
    let (mut e2, _lock2) = fresh.engine(64 << 20);
    // An archive that receives an export is started without sources, and
    // its first pass installs the empty index (docs/operations.md).
    polylogue_testkit::install_empty_index(&mut e2);
    let report = e2.import(std::slice::from_ref(&file)).unwrap();
    assert_eq!(report.imported, std::slice::from_ref(&file), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    let back = fresh.export("claude-code:s1");
    assert_eq!(back, original);
    assert_eq!(user_state(&fresh), source_state);
    assert_eq!(stored_authored(&fresh), source_authored);
    assert_eq!(
        fresh.count("SELECT count(*) AS n FROM authored.delivery WHERE chat IS NOT NULL AND execution='historical'"),
        1
    );
    assert_eq!(
        fresh.count("SELECT count(*) AS n FROM authored.import_job WHERE execution='historical'"),
        1
    );

    // Importing it again changes nothing.
    let again = e2.import(std::slice::from_ref(&file)).unwrap();
    assert_eq!(again.work.authored.applied, 0, "{again:?}");
    assert_eq!(again.work.authored.present, report.work.authored.applied);
    assert_eq!(stored_authored(&fresh), source_authored);
    assert_eq!(user_state(&fresh), source_state);
}

#[test]
fn conflicting_forks_survive_bundle_export_and_import() {
    let original = ClaudeHome::new();
    original.append(
        "parent.jsonl",
        &(user("first", "parent", "first") + &user("second", "parent", "second")),
    );
    for (message, fork_point) in [("child-first", "first"), ("child-second", "second")] {
        let mut record: serde_json::Value =
            serde_json::from_str(&user(message, "child", "own child")).unwrap();
        record["forkedFrom"] = serde_json::json!({"sessionId":"parent","messageUuid":fork_point});
        original.append("child.jsonl", &format!("{record}\n"));
    }
    let (mut source, _lock) = original.engine(64 << 20);
    let pass = source.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let child = SessionId::parse("claude-code:child").unwrap();
    let expected = original.reads().reader().unwrap().links(&child).unwrap();
    assert_eq!(expected.len(), 2);
    assert_ne!(
        LinkRecord::reference(&expected[0]),
        LinkRecord::reference(&expected[1])
    );
    let path = export_file(&original, &["claude-code:child"]);
    let receiving = ClaudeHome::new();
    let (mut target, _target_lock) = receiving.engine(64 << 20);
    let report = target.import(&[path]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    let actual = receiving.reads().reader().unwrap().links(&child).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn earlier_bundle_is_refused_by_version_before_commit() {
    let original = ClaudeHome::new();
    original.append(
        "source.jsonl",
        &user("prompt", "source", "synthetic prompt"),
    );
    let (mut source, _lock) = original.engine(64 << 20);
    assert!(source.run_until_idle().unwrap().errors.is_empty());
    let path = export_file(&original, &["claude-code:source"]);
    let bytes = fs::read_to_string(&path).unwrap();
    let (header, records) = bytes.split_once('\n').unwrap();
    let Record::Manifest(mut manifest) = serde_json::from_str(header).unwrap() else {
        panic!("first record is the manifest")
    };
    manifest.version = 2;
    let old = format!(
        "{}\n{records}",
        serde_json::to_string(&Record::Manifest(manifest)).unwrap()
    );
    fs::write(&path, &old).unwrap();

    let restored = ClaudeHome::new();
    let (mut target, _lock) = restored.engine(64 << 20);
    let report = target.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.imported.is_empty(), "{report:?}");
    let [refusal] = report.refused.as_slice() else {
        panic!("{report:?}")
    };
    assert!(
        refusal
            .reason
            .contains("Polylogue bundle version 2 is unsupported"),
        "{refusal:?}"
    );
    assert_eq!(restored.count("SELECT count(*) AS n FROM input_key"), 0);
    assert_eq!(fs::read_to_string(path).unwrap(), old);
}

fn chatgpt_conversation(id: &str, time: u64, messages: &[(&str, &str)]) -> serde_json::Value {
    let mapping: serde_json::Map<_, _> = messages.iter().enumerate().map(|(i, &(id, text))| {
        let parent = i.checked_sub(1).map(|prior| messages[prior].0);
        (id.to_owned(), serde_json::json!({
            "id": id, "parent": parent, "children": [],
            "message": {"id": id, "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": [text]}, "create_time": i + 1}
        }))
    }).collect();
    serde_json::json!({"id": id, "create_time": time, "current_node": messages.last().map(|&(id, _)| id), "mapping": mapping})
}

#[test]
fn separate_chatgpt_captures_round_trip_as_restatements() {
    let original = ClaudeHome::new();
    let (mut source, _source_lock) = original.engine(64 << 20);
    for (name, start, messages) in [
        (
            "owner",
            1,
            &[
                ("shared", "shared prompt"),
                ("tail", "owner's later prompt"),
            ][..],
        ),
        ("restated", 2, &[("shared", "shared prompt")][..]),
    ] {
        let dir = original.dir.path().join(name);
        fs::create_dir(&dir).unwrap();
        let path = dir.join("conversations.json");
        fs::write(
            &path,
            serde_json::to_vec(&[chatgpt_conversation(name, start, messages)]).unwrap(),
        )
        .unwrap();
        let report = source.import(&[path]).unwrap();
        assert!(
            report.refused.is_empty() && report.work.errors.is_empty(),
            "{report:?}"
        );
    }
    let owner = SessionId::parse("chatgpt:owner").unwrap();
    let child = SessionId::parse("chatgpt:restated").unwrap();
    let shared = polylogue_model::MessageId::parse("chatgpt:shared").unwrap();
    let read_observations = |archive: &ClaudeHome, phase| {
        let pool = archive.reads();
        let reader = pool.reader().unwrap();
        assert!(reader.links(&child).unwrap().is_empty());
        let shown = reader.messages(&child, true).unwrap();
        assert_eq!(
            shown.iter().map(|m| m.id.to_string()).collect::<Vec<_>>(),
            ["chatgpt:shared"]
        );
        assert_eq!(
            reader.message_session(&shared).unwrap().as_ref(),
            Some(&owner),
            "{phase}"
        );
        let (body, _) = reader
            .message_with_block_selection(&shared)
            .unwrap()
            .unwrap();
        assert_eq!(body.session, child, "{phase}: original body donor");
        reader.copied_for(&shared).unwrap()
    };
    let expected = read_observations(&original, "original");
    let [restatement] = expected.as_slice() else {
        panic!("{expected:?}")
    };
    assert_eq!(restatement.run.mode, CopyMode::Restated);
    assert_eq!(restatement.run.child, child);
    assert_eq!(restatement.run.parent, owner);
    assert!(restatement.agreeing_blocks.is_some());

    let sessions = ["chatgpt:owner", "chatgpt:restated"];
    let file = export_file(&original, &sessions);
    let receiving = ClaudeHome::new();
    let (mut target, _target_lock) = receiving.engine(64 << 20);
    let report = target.import(&[file]).unwrap();
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    assert_eq!(read_observations(&receiving, "restored"), expected);

    let second = ClaudeHome::new();
    let file = export_file(&receiving, &sessions);
    let (mut target, _second_lock) = second.engine(64 << 20);
    let report = target.import(&[file]).unwrap();
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    assert_eq!(read_observations(&second, "second transfer"), expected);
}

#[test]
fn copied_subset_survives_whole_parent_bundle_and_later_parent_import() {
    fn inherited(home: &ClaudeHome) -> Vec<String> {
        let pool = home.reads();
        let reader = pool.reader().unwrap();
        let selection = reader
            .select_messages(&SessionId::parse("chatgpt:child").unwrap(), true)
            .unwrap();
        selection.require_complete().unwrap();
        let mut texts = Vec::new();
        selection
            .visit(
                polylogue_store::read::MessagePosition::default(),
                |message| {
                    texts.push(message.text());
                    std::ops::ControlFlow::Continue(())
                },
            )
            .unwrap();
        texts
    }
    let original = ClaudeHome::new();
    let path = original.dir.path().join("conversations.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&vec![
            chatgpt_conversation(
                "parent",
                1,
                &[
                    ("first", "first"),
                    ("uncopied", "uncopied parent middle"),
                    ("third", "third"),
                    ("later", "later parent tail"),
                ],
            ),
            chatgpt_conversation(
                "child",
                2,
                &[("first", "first"), ("third", "third"), ("own", "own child")],
            ),
        ])
        .unwrap(),
    )
    .unwrap();
    let (mut source, _source_lock) = original.engine(64 << 20);
    let report = source.import(&[path]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(inherited(&original), ["first", "third", "own child"]);
    let whole = export_file(&original, &["chatgpt:parent", "chatgpt:child"]);
    let later = export_file(&original, &["chatgpt:parent"]);
    let receiving = ClaudeHome::new();
    let (mut target, _target_lock) = receiving.engine(64 << 20);
    for file in [whole, later] {
        let report = target.import(&[file]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(inherited(&receiving), ["first", "third", "own child"]);
    }
    assert_eq!(
        receiving
            .reads()
            .reader()
            .unwrap()
            .messages(&SessionId::parse("chatgpt:parent").unwrap(), false)
            .unwrap()
            .len(),
        4
    );
    let pool = receiving.reads();
    let reader = pool.reader().unwrap();
    let id = polylogue_model::MessageId::parse("chatgpt:first").unwrap();
    assert_eq!(
        reader.copied_for(&id).unwrap(),
        original.reads().reader().unwrap().copied_for(&id).unwrap()
    );
}

#[test]
fn copied_file_subset_survives_export_with_parent() {
    let original = ClaudeHome::new();
    original.append(
        "parent.jsonl",
        &(user("first", "parent", "copied first") + &user("later", "parent", "uncopied later")),
    );
    original.append(
        "child.jsonl",
        &(user("first", "parent", "copied first") + &user("own", "child", "own child")),
    );
    let (mut source, _source_lock) = original.engine(64 << 20);
    let pass = source.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let child = SessionId::parse("claude-code:child").unwrap();
    let bodies = |home: &ClaudeHome| {
        let pool = home.reads();
        let reader = pool.reader().unwrap();
        let selected = reader.select_messages(&child, true).unwrap();
        selected.require_complete().unwrap();
        let mut texts = Vec::new();
        selected
            .visit(polylogue_store::read::MessagePosition::default(), |m| {
                texts.push(m.text());
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        texts
    };
    assert_eq!(bodies(&original), ["copied first", "own child"]);
    let file = export_file(&original, &["claude-code:parent", "claude-code:child"]);
    let target = ClaudeHome::new();
    let (mut engine, _target_lock) = target.engine(64 << 20);
    let report = engine.import(&[file]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(bodies(&target), ["copied first", "own child"]);
}

#[test]
fn later_copy_annotations_preserve_declared_parent_without_expanding_earlier_bundles() {
    fn view(home: &ClaudeHome) -> (polylogue_model::read::Parents, Vec<String>) {
        let pool = home.reads();
        let reader = pool.reader().unwrap();
        let selected = reader
            .select_messages(&SessionId::parse("claude-code:child").unwrap(), true)
            .unwrap();
        let mut texts = Vec::new();
        selected
            .visit(polylogue_store::read::MessagePosition::default(), |m| {
                texts.push(m.text());
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        (selected.parents().clone(), texts)
    }
    for declared in ["parent", "other"] {
        let original = ClaudeHome::new();
        original.append(
            "parent.jsonl",
            &(user("shared", "parent", "shared") + &user("uncopied", "parent", "uncopied")),
        );
        original.append("other.jsonl", &user("other-own", "other", "other own"));
        original.append("child.jsonl", &user("own", "child", "own"));
        let (mut source, _source_lock) = original.engine(64 << 20);
        assert!(source.run_until_idle().unwrap().errors.is_empty());
        let sessions = [
            "claude-code:parent",
            "claude-code:other",
            "claude-code:child",
        ];
        let base = export_file(&original, &sessions);
        let annotated = export_file(&original, &sessions);
        let mut records: Vec<Record> = fs::read_to_string(&annotated)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let copied_for = polylogue_model::bundle::CopiedFor {
            run: CopyRun {
                parent: SessionId::parse(&format!("claude-code:{declared}")).unwrap(),
                child: SessionId::parse("claude-code:child").unwrap(),
                mode: CopyMode::Listed,
                source: polylogue_model::PrefixSource {
                    input: "supplied-source-reading".into(),
                    chain: 3,
                    parse_version: "copy-reader=1".into(),
                },
            },
            position: [42, 7],
            agreeing_blocks: None,
        };
        for record in &mut records {
            match record {
                Record::Message(record) if record.message.id.native().as_str() == "shared" => {
                    record.copied_for = vec![copied_for.clone()]
                }
                Record::Session(record) if record.session.id.native().as_str() == "child" => {
                    record.copy_sources = vec![CopyDeclaration {
                        run: copied_for.run.clone(),
                        expected_members: Some(1),
                    }]
                }
                _ => {}
            }
        }
        let mut file = fs::File::create(&annotated).unwrap();
        for record in records {
            record.validate().unwrap();
            serde_json::to_writer(&mut file, &record).unwrap();
            file.write_all(b"\n").unwrap();
        }
        drop(file);
        let receiving = ClaudeHome::new();
        let (mut target, _target_lock) = receiving.engine(64 << 20);
        let report = target.import(&[base]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(view(&receiving).1, ["own"]);
        let report = target.import(&[annotated]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        let expected = view(&receiving);
        if declared == "parent" {
            assert!(expected.0.complete(), "{:?}", expected.0);
            assert_eq!(expected.1, ["shared", "own"]);
        } else {
            assert!(
                matches!(expected.0.issues.as_slice(), [polylogue_model::read::ParentIssue::MissingCopiedMessage {run, position: [42, 7], ..}] if run.as_ref() == &copied_for.run)
            );
            assert_eq!(expected.1, ["own"]);
        }
        let id = polylogue_model::MessageId::parse("claude-code:shared").unwrap();
        assert_eq!(
            receiving
                .reads()
                .reader()
                .unwrap()
                .copied_for(&id)
                .unwrap()
                .as_slice(),
            std::slice::from_ref(&copied_for)
        );
        let portable = export_file(&receiving, &sessions);
        let final_home = ClaudeHome::new();
        let (mut final_engine, _final_lock) = final_home.engine(64 << 20);
        let report = final_engine.import(&[portable]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(view(&final_home), expected);
        assert_eq!(
            final_home
                .reads()
                .reader()
                .unwrap()
                .copied_for(&id)
                .unwrap(),
            [copied_for]
        );
    }
}

/// A copy ends at EOF even without a trailing newline. The same copy
/// rebuilt from the archive must finish the record too.
#[test]
fn rebuilding_an_import_keeps_a_record_without_a_final_newline() {
    let w = polylogue_testkit::ClaudeHome::new();
    let file = w.dir.path().join("imported.jsonl");
    let bytes = polylogue_testkit::claude_user("at-eof", "copy", "Last record");
    fs::write(&file, bytes.trim_end_matches('\n')).unwrap();
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let report = engine
            .import_with_options(
                &[file],
                &polylogue_engine::ImportOptions {
                    origin: Some("claude-code".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    }
    let messages = || w.count("SELECT count(*) AS n FROM message WHERE id='claude-code:at-eof'");
    assert_eq!(messages(), 1);
    polylogue_testkit::delete_index(&w.root);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    assert_eq!(messages(), 1);
}

/// Deliveries recorded before their facts were typed, converted when the
/// archive is first opened by this build, export and import into a fresh
/// archive with the same build: the conversion leaves every stored copy of
/// a record (rows, request and effect) in the one shape this build writes
/// (docs/archive.md, Evolution).
#[test]
fn deliveries_converted_to_typed_facts_export_and_import_with_the_same_build() {
    use polylogue_model::DeliveryEvent::{Control, Message, SessionStart};
    use polylogue_model::DeliveryOutcome::*;
    use polylogue_model::DeliverySender;
    use polylogue_store::fixture::old_deliveries::{OldDelivery, replace_with_format_two};
    let w = ClaudeHome::new();
    w.append(
        "s1.jsonl",
        &(user("u1", "s1", "hello") + &assistant("a1", "s1", "hi")),
    );
    {
        let (mut e, _lock) = w.engine(64 << 20);
        assert!(e.run_until_idle().unwrap().errors.is_empty());
    }
    let message = |id, sender, events| OldDelivery {
        id,
        sender,
        event: Message,
        text: "Message from operator:\nhello",
        hook_written: false,
        events,
    };
    replace_with_format_two(
        &w.root,
        &[
            OldDelivery {
                id: "brief",
                sender: DeliverySender::Hook,
                event: SessionStart,
                text: "brief",
                hook_written: true,
                events: &[],
            },
            message(
                "claimed",
                DeliverySender::Send,
                &[
                    (Unknown, "claimed by the session's hook; its receipt has not arrived"),
                    (Delivered, "written to the harness hook output"),
                ],
            ),
            message(
                "refused",
                DeliverySender::Act,
                &[(NotSent, "unsupported: waking is for the operator")],
            ),
            message(
                "unnamed-reason",
                DeliverySender::Send,
                &[(NotSent, "something no reason names")],
            ),
            message(
                "inbox",
                DeliverySender::Act,
                &[
                    (Unknown, "inbox: written to the session's inbox socket, which acknowledges nothing"),
                    (InConversation, "in the recipient's transcript"),
                ],
            ),
            OldDelivery {
                id: "answer",
                sender: DeliverySender::Act,
                event: Control,
                text: r#"{"request":"request:claude-code:s1#5","decision":"approve","text":null,"standing":false,"tool":null,"input":null,"channel":"protocol"}"#,
                hook_written: false,
                events: &[(Delivered, "answered over the hosted connection")],
            },
            OldDelivery {
                id: "interrupt",
                sender: DeliverySender::Act,
                event: Control,
                text: r#"{"interrupt":true}"#,
                hook_written: false,
                events: &[(Delivered, "interrupted over the hosted connection")],
            },
        ],
    )
    .unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        w.count("SELECT count(*) AS n FROM authored.delivery WHERE control IS NOT NULL"),
        2
    );
    let source_state = user_state(&w);
    let source_authored = stored_authored(&w);
    assert_eq!(source_authored.len(), 15);
    let file = export_file(&w, &["claude-code:s1"]);

    let fresh = ClaudeHome::new();
    let (mut e2, _lock2) = fresh.engine(64 << 20);
    polylogue_testkit::install_empty_index(&mut e2);
    let report = e2.import(std::slice::from_ref(&file)).unwrap();
    assert_eq!(report.imported, std::slice::from_ref(&file), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(user_state(&fresh), source_state);
    assert_eq!(stored_authored(&fresh), source_authored);
}
