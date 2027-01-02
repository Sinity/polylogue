use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, ToolOutcome};

fn session(id: &str, kind: SessionKind) -> Session {
    Session::new(SessionId::parse(id).unwrap(), kind)
}

fn all(reader: &Reader<'_>, selection: &str, options: &str) -> (Vec<Value>, Summary) {
    use crate::measure::{Page, Paging};
    in_population(reader, selection, |scope| {
        let rows = Paging::Facets
            .project(reader, scope, Page::default(), options)?
            .rows;
        Ok((rows, summary(reader)?))
    })
}

fn in_population<T>(
    reader: &Reader<'_>,
    selection: &str,
    run: impl FnOnce(&crate::measure::Selection<'_>) -> crate::Result<T>,
) -> T {
    use crate::measure::{Access, Grain, Page, Paging};
    let opts = crate::fixture::options::query_options(
        "2026-10-07T10:00:00Z",
        "UTC",
        0,
        &["claude-code", "codex"],
    );
    let mut program = crate::query::compile("sessions | measure facets", &opts).unwrap();
    // These family fixtures choose a physical set and denominator explicitly.
    program.statements = crate::query::Statements::derived(selection.into(), None, None);
    program.measure.as_mut().unwrap().population_sql =
        Some("SELECT pk AS _pk FROM session WHERE kind='main' AND has_transcript=1".into());
    let page = Page::default();
    reader
        .with_query_context(&program, || {
            reader.with_measure(
                &program,
                Grain::Sessions,
                Access::Page(Paging::Facets),
                page,
                run,
            )
        })
        .unwrap()
}

fn find<'a>(rows: &'a [Value], family: &str, value: Option<&str>) -> &'a Value {
    rows.iter()
        .find(|r| r["family"] == family && r["value"].as_str() == value)
        .unwrap()
}

#[test]
fn facets_group_distinct_sessions_and_compute_idf_and_lift_at_read() {
    let mut f = WriterArchive::new();
    for (id, kind) in [
        ("codex:a", SessionKind::Main),
        ("codex:b", SessionKind::Main),
        ("claude-code:c", SessionKind::Main),
        ("codex:child", SessionKind::Subagent),
    ] {
        // Three responses, each reading a file whose result's status cannot
        // be read.
        let mut messages = vec![];
        for n in 0..3 {
            let call = format!("{id}-read{n}");
            let mut response = message_in(
                id,
                &format!("{id}-{n}"),
                Role::Assistant,
                0,
                vec![Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some(call.clone()),
                    tool: Some("Read".into()),
                    action: polylogue_model::ToolAction::FileRead,
                    input: serde_json::Value::Null,
                    command: None,
                    path: None,
                }],
            );
            response.model = Some("synthetic-model".into());
            messages.push(response);
            messages.push(message_in(
                id,
                &format!("{id}-{n}-result"),
                Role::User,
                0,
                vec![result_block(
                    &call,
                    ToolOutcome::Unknown {
                        reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
                    },
                    "contents",
                )],
            ));
        }
        f.write_session(session(id, kind), messages);
        f.note("tag", Some("common"), None, &format!("session:{id}"));
    }
    f.note("tag", Some("Rare"), None, "session:codex:a");
    f.note("tag", Some("rare"), None, "session:codex:a");
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (mut rows, summary) = all(
        &reader,
        "SELECT pk AS _pk FROM session WHERE id='codex:a'",
        "deep",
    );
    assert_eq!((summary.selected_sessions, summary.global_sessions), (1, 3));
    weights(&mut rows, &summary);
    assert_eq!(find(&rows, "tags", Some("rare"))["selected_count"], 1);
    assert_eq!(find(&rows, "tags", Some("rare"))["global_count"], 1);
    assert_eq!(find(&rows, "roles", Some("assistant"))["selected_count"], 1);
    assert_eq!(find(&rows, "actions", Some("file_read"))["global_count"], 3);
    assert_eq!(find(&rows, "tags", Some("common"))["idf"], 0.0);
    assert!(
        (find(&rows, "tags", Some("rare"))["idf"].as_f64().unwrap() - 3.0_f64.ln()).abs() < 1e-12
    );
    assert_eq!(find(&rows, "tags", Some("rare"))["lift"], 3.0);
    assert_eq!(
        find(&rows, "models", Some("synthetic-model"))["global_count"],
        3
    );
}

#[test]
fn empty_selection_keeps_global_counts_and_unknowns() {
    let mut f = WriterArchive::new();
    f.write_session(
        session("codex:empty", SessionKind::Main),
        vec![message_in(
            "codex:empty",
            "codex:empty-m",
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (mut rows, summary) = all(&reader, "SELECT pk AS _pk FROM session WHERE 0", "basic");
    assert_eq!(summary.outcome, "empty");
    weights(&mut rows, &summary);
    assert_eq!(find(&rows, "origins", Some("codex"))["selected_count"], 0);
    assert_eq!(find(&rows, "repositories", None)["global_count"], 1);
    assert!(rows.iter().all(|r| r["lift"].is_null()));
    assert!(query(reader.conn().unwrap(), "unsupported").is_err());
}

#[test]
fn withdrawn_and_revised_tags_change_counts_without_derivation() {
    use polylogue_model::{
        Reference, RevisionReference,
        annotation::{AnnotationPatch, Change},
        user::UserWrite,
    };
    let mut f = WriterArchive::new();
    f.write_session(
        session("codex:tag", SessionKind::Main),
        vec![message_in(
            "codex:tag",
            "codex:tag-m",
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    let note = f.note("tag", Some("old"), None, "session:codex:tag");
    f.user(UserWrite::ReviseAnnotations {
        bases: vec![RevisionReference::exact(note.clone(), note.clone())],
        patch: AnnotationPatch {
            key: Change::Set("new".into()),
            ..Default::default()
        },
        patches: Vec::new(),
        additions: Vec::new(),
    })
    .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (rows, _) = all(&reader, "SELECT pk AS _pk FROM session", "tags");
    assert!(rows.iter().all(|r| r["value"] != "old"));
    assert_eq!(find(&rows, "tags", Some("new"))["selected_count"], 1);
    drop(reader);
    drop(pool);
    f.user(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::Annotation(RevisionReference {
            root: note,
            revision: None,
        })],
        reason: None,
    })
    .unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        all(&reader, "SELECT pk AS _pk FROM session", "tags")
            .0
            .is_empty()
    );
}

/// Two inputs state one directory's remote in different forms, one with its
/// root commit too: a session under it counts once.
#[test]
fn a_directory_two_lookups_state_counts_its_session_under_one_repository() {
    let mut f = WriterArchive::new();
    let text = |id: &str| {
        vec![message_in(
            id,
            &format!("{id}-m"),
            Role::User,
            0,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )]
    };
    let mut under = session("claude-code:a", SessionKind::Main);
    under.offer_cwd("/r/project/x/sub");
    f.directories.push(crate::fixture::writer::checkout(
        "/r/project/x",
        Some("https://example.com/x"),
        &[],
    ));
    f.write_session(under, text("claude-code:a"));
    let mut elsewhere = session("claude-code:b", SessionKind::Main);
    elsewhere.offer_cwd("/r/other");
    f.directories.push(crate::fixture::writer::checkout(
        "/r/project/x",
        Some("git@example.com:x.git"),
        &["abc"],
    ));
    f.write_session(elsewhere, text("claude-code:b"));
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (rows, _) = all(
        &reader,
        "SELECT pk AS _pk FROM session WHERE id='claude-code:a'",
        "repositories",
    );
    let mut counted: Vec<(Option<&str>, &Value)> = rows
        .iter()
        .map(|r| (r["value"].as_str(), &r["selected_count"]))
        .collect();
    counted.sort_by_key(|(value, _)| *value);
    assert_eq!(
        counted,
        [
            (None, &serde_json::json!(0)),
            (Some("example.com/x"), &serde_json::json!(1))
        ]
    );
}

#[test]
fn model_and_role_facets_keep_authorship_branch_and_unknowns() {
    use polylogue_model::PromptKind;
    let mut f = WriterArchive::new();
    let mut responses: Vec<_> = (0..512)
        .map(|i| {
            let mut m = message_in(
                "codex:main",
                &format!("codex:m{i}"),
                Role::Assistant,
                i,
                vec![],
            );
            m.model = Some("one".into());
            m
        })
        .collect();
    responses[0].model = None;
    responses[1].model = Some(String::new());
    responses[2].model = Some("notice".into());
    responses[2].prompt_kind = Some(PromptKind::Harness);
    for (name, kind) in [
        ("delegated", PromptKind::Model),
        ("human", PromptKind::Prose),
    ] {
        let mut m = message_in(
            "codex:main",
            &format!("codex:{name}"),
            Role::User,
            600,
            vec![],
        );
        m.prompt_kind = Some(kind);
        m.model = Some(name.into());
        responses.push(m);
    }
    f.write_session(session("codex:main", SessionKind::Main), responses);
    f.writer.summarize().unwrap();
    f.writer.stop();
    let pool = f.reads().unwrap();
    let run = |family: &str| {
        let r = pool.reader().unwrap();
        crate::fixture::steps(r.conn().unwrap(), |_| {
            all(&r, "SELECT pk AS _pk FROM session", family).0
        })
    };
    let (current, fast) = run("models");
    let (roles, role_steps) = run("roles");
    assert_eq!(roles.len(), 2);
    for role in ["assistant", "user"] {
        assert_eq!(find(&roles, "roles", Some(role))["global_count"], 1);
    }
    assert_eq!(current.len(), 4, "{current:?}");
    for model in [None, Some(""), Some("one"), Some("delegated")] {
        assert_eq!(find(&current, "models", model)["global_count"], 1);
    }
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    db.execute_batch(
        "INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session",
    )
    .unwrap();
    let (direct, fallback) = run("models");
    let (raw_roles, raw_steps) = run("roles");
    assert_eq!(roles, raw_roles);
    assert!(role_steps * 4 < raw_steps, "{role_steps} vs {raw_steps}");
    assert_eq!(current, direct);
    eprintln!("model facets: current {fast} steps, pending {fallback}");
    assert!(fast * 2 < fallback, "{fast} vs {fallback}");
    db.execute_batch(
        "DELETE FROM summary_pending;
        UPDATE message SET on_active_path=0 WHERE id='codex:m0'",
    )
    .unwrap();
    let (marked, _) = run("models");
    assert_eq!(marked.len(), 3);
    assert!(marked.iter().all(|row| !row["value"].is_null()));
}

// Reference the previous relational shape on the same facts. It combines
// all ungrouped values before joining the two populations once.
fn combined(families: &[&str]) -> String {
    let own = session_sql::own_messages("m", None);
    let parts: Vec<_> = families
        .iter()
        .map(|family| {
            format!(
                "SELECT '{family}' AS family,f.pk,CAST(f.value AS TEXT) AS value FROM ({}) f",
                values(family, &own)
            )
        })
        .collect();
    format!(
        "WITH members AS MATERIALIZED ({})
         SELECT f.family,f.value,count(DISTINCT r.selected) AS selected_count,
                count(DISTINCT r.population) AS global_count
         FROM ({}) f JOIN members r ON r.physical=f.pk
         GROUP BY f.family,f.value ORDER BY family,value",
        members(true),
        parts.join(" UNION ALL ")
    )
}

#[test]
fn a_physical_selection_keeps_children_separate_from_their_logical_root() {
    use crate::fixture::writer::{link, prose};
    use polylogue_model::LinkKind;
    let mut f = WriterArchive::new();
    let parent = "codex:main";
    let mut sessions = vec![(
        session(parent, SessionKind::Main),
        prose(parent, 0, 0, "root"),
        vec![],
    )];
    for n in 1..=128 {
        let id = format!("codex:child{n}");
        sessions.push((
            session(&id, SessionKind::Subagent),
            prose(&id, n, 0, "child"),
            vec![link(LinkKind::Spawn, parent, &id)],
        ));
    }
    f.write_many_linked(sessions);
    for id in ["codex:child1", "codex:child2"] {
        f.note("tag", Some("pair"), None, &format!("session:{id}"));
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (kind, expected) in [("main", 1), ("subagent", 128)] {
        let selection = format!("SELECT pk AS _pk FROM session WHERE kind='{kind}'");
        let (rows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            all(&reader, &selection, "basic").0
        });
        in_population(&reader, &selection, |_| {
            let conn = reader.conn()?;
            let old = combined(BASIC);
            let (before, prior) = crate::fixture::steps(conn, |_| reader.query(&old, &[]).unwrap());
            let (after, keyed) = crate::fixture::steps(conn, |_| {
                let sql = format!("{} ORDER BY family,value", query(conn, "basic").unwrap());
                reader.query(&sql, &[]).unwrap()
            });
            eprintln!(
                "{kind} basic facets {steps} VM steps, combined {prior}, keyed incl preparation {keyed}"
            );
            assert_eq!(before, after);
            assert!(keyed < prior, "{keyed} vs {prior}");
            Ok(())
        });
        let mut separate = 0;
        for family in BASIC {
            let (single, narrow) = crate::fixture::steps(reader.conn().unwrap(), |_| {
                all(&reader, &selection, family).0
            });
            separate += narrow;
            assert_eq!(
                single,
                rows.iter()
                    .filter(|r| r["family"] == *family)
                    .cloned()
                    .collect::<Vec<_>>()
            );
        }
        assert!(steps < separate, "{steps} vs {separate}");
        let tag = find(&rows, "tags", Some("pair"));
        let (selected, global) = if kind == "main" { (1, 1) } else { (2, 0) };
        assert_eq!(tag["selected_count"], selected);
        assert_eq!(tag["global_count"], global);
        let origin = find(&rows, "origins", Some("codex"));
        assert_eq!(origin["selected_count"], expected);
        assert_eq!(origin["global_count"], 1);
    }
}

#[test]
fn facet_membership_ends_with_the_measurement_even_on_interruption() {
    use crate::measure::{Page, Paging};
    let mut f = WriterArchive::new();
    f.write("a", crate::fixture::writer::prose("a", 0, 0, "root"));
    f.note("tag", Some("one"), None, "session:claude-code:a");
    let pool = f.reads().unwrap();
    let mut reader = pool.reader().unwrap();
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let interrupt = Arc::new(AtomicBool::new(false));
    let armed = Arc::clone(&interrupt);
    reader
        .conn_mut()
        .unwrap()
        .progress_handler(1, Some(move || armed.swap(false, Ordering::Relaxed)))
        .unwrap();
    let conn = reader.conn().unwrap();
    let has_members = || conn.table_exists(Some("temp"), "facet_member").unwrap();
    let selection = "SELECT pk AS _pk FROM session";
    in_population(&reader, selection, |scope| {
        let tags = Paging::Facets.project(&reader, scope, Page::default(), "tags")?;
        assert_eq!(find(&tags.rows, "tags", Some("one"))["selected_count"], 1);
        assert!(!has_members());

        let sql = query(conn, "basic")?;
        assert!(has_members());
        interrupt.store(true, Ordering::Relaxed);
        let interrupted = reader.query(&sql, &[]);
        assert!(!interrupt.load(Ordering::Relaxed));
        assert!(interrupted.is_err());
        Ok(())
    });
    assert!(!has_members());
    let empty = "SELECT pk AS _pk FROM session WHERE 0";
    in_population(&reader, empty, |scope| {
        for options in ["basic", "deep"] {
            let result = Paging::Facets.project(&reader, scope, Page::default(), options)?;
            let expected = reader.query(&combined(&families(options)?), &[])?;
            assert_eq!(result.rows, expected);
            assert!(result.rows.iter().all(|row| row["selected_count"] == 0));
        }
        Ok(())
    });
    assert!(!has_members());
    reader
        .conn_mut()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
}

#[test]
fn one_assistant_model_needs_an_active_witness_on_a_marked_path() {
    use polylogue_model::PromptKind;
    for spacing in [1, 86_400_000] {
        let mut f = WriterArchive::new();
        let id = "codex:marked";
        let mut rows = (0..512)
            .map(|i| {
                let mut m = message_in(
                    id,
                    &format!("codex:a{i}"),
                    Role::Assistant,
                    i * spacing,
                    vec![],
                );
                m.model = None;
                m
            })
            .collect::<Vec<_>>();
        for label in ["active", "abandoned"] {
            let mut m = message_in(id, &format!("codex:{label}"), Role::User, 0, vec![]);
            m.model = Some(label.into());
            m.prompt_kind = Some(PromptKind::Model);
            rows.push(m);
        }
        let mut notice = message_in(id, "codex:notice", Role::Assistant, 0, vec![]);
        notice.prompt_kind = Some(PromptKind::Harness);
        rows.push(notice);
        f.write_session(session(id, SessionKind::Main), rows);
        f.writer.summarize().unwrap();
        f.writer.stop();
        let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
        let read = || {
            let pool = f.reads().unwrap();
            let reader = pool.reader().unwrap();
            crate::fixture::steps(reader.conn().unwrap(), |_| {
                all(&reader, "SELECT pk AS _pk FROM session", "models").0
            })
        };
        db.execute_batch(
            "UPDATE message SET on_active_path=0 WHERE id IN ('codex:a0','codex:abandoned')",
        )
        .unwrap();
        let (active, fast) = read();
        assert_eq!(active.len(), 2);
        assert_eq!(find(&active, "models", None)["selected_count"], 1);
        assert_eq!(find(&active, "models", Some("active"))["selected_count"], 1);
        db.execute_batch(
            "INSERT INTO summary_pending(session_pk,from_order) SELECT pk,X'' FROM session",
        )
        .unwrap();
        let (direct, fallback) = read();
        assert_eq!(direct, active);
        eprintln!(
            "Marked model facets spacing {spacing}ms {fallback} raw, {fast} using token groups"
        );
        assert!(fast < fallback);
        db.execute_batch("DELETE FROM summary_pending; UPDATE message SET on_active_path=0 WHERE id GLOB 'codex:a[0-9]*'").unwrap();
        let (abandoned, _) = read();
        assert_eq!(abandoned.len(), 1);
        assert_eq!(
            find(&abandoned, "models", Some("active"))["global_count"],
            1
        );
    }
}

#[test]
fn origin_follows_the_shown_session_even_with_aliases_and_internal_ids() {
    let body = |id: &str| {
        vec![message_in(
            id,
            &format!("{id}:m"),
            Role::User,
            0,
            vec![Block::Text {
                text: "text".into(),
            }],
        )]
    };
    let mut f = WriterArchive::new();
    let alias = "codex:copy:opaque";
    f.write_session(session(alias, SessionKind::Main), body(alias));
    let id = "codex:thread:child";
    let mut named = session(id, SessionKind::Main);
    named.aliases.push(SessionId::parse(alias).unwrap());
    f.write_session(named, body(id));
    for (id, kind) in [
        ("claude-code:agent:internal:1", SessionKind::Compaction),
        ("claude-code:agent:suggest:1", SessionKind::Suggestion),
        ("unknown-7:custom:α:1", SessionKind::Sidechain),
    ] {
        f.write_session(session(id, kind), body(id));
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let origins = reader
        .query(&format!("{ORIGINS} ORDER BY pk"), &[])
        .unwrap();
    let stored = reader
        .query("SELECT pk,origin AS value FROM session ORDER BY pk", &[])
        .unwrap();
    assert_eq!(origins, stored);
    assert_eq!(origins.len(), 4);
    let rows = all(&reader, "SELECT pk AS _pk FROM session", "origins").0;
    for (origin, n) in [("codex", 1), ("claude-code", 2), ("unknown-7", 1)] {
        assert_eq!(find(&rows, "origins", Some(origin))["selected_count"], n);
    }
}

#[test]
fn long_prompt_lists_preserve_delegation_authorship_and_null_models() {
    use polylogue_model::PromptKind;
    let mut f = WriterArchive::new();
    for (label, model) in [
        ("human", Some("human-only")),
        ("missing", None),
        ("empty", Some("")),
        ("mixed", Some("shared")),
    ] {
        let id = format!("codex:{label}");
        let rows = (0..256)
            .map(|i| {
                let mut m = message_in(&id, &format!("{id}-{i}"), Role::User, i, vec![]);
                m.model = model.map(String::from);
                m.prompt_kind = Some(match i {
                    1 if label != "human" => PromptKind::Model,
                    2 => PromptKind::Harness,
                    3 => PromptKind::Command,
                    _ => PromptKind::Prose,
                });
                if i == 1 && label == "mixed" {
                    m.model = Some("delegated".into());
                }
                m
            })
            .collect();
        f.write_session(session(&id, SessionKind::Main), rows);
    }
    f.writer.summarize().unwrap();
    f.writer.stop();
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    let read = || {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            all(&reader, "SELECT pk AS _pk FROM session", "models").0
        })
    };
    let (fast, steps) = read();
    assert_eq!(fast.len(), 3, "{fast:?}");
    for model in [None, Some(""), Some("delegated")] {
        assert_eq!(find(&fast, "models", model)["global_count"], 1);
    }
    db.execute_batch("UPDATE message SET on_active_path=1")
        .unwrap();
    let (marked, direct) = read();
    assert_eq!(fast, marked);
    eprintln!("delegated prompt facets: resolved {steps} steps, marked {direct}");
    assert!(steps < direct, "{steps} vs {direct}");
    db.execute_batch(
        "UPDATE message SET on_active_path=NULL;
        DELETE FROM summary_state WHERE name='ordered';
        UPDATE session SET human_prompt_count=0",
    )
    .unwrap();
    assert_eq!(read().0, fast);
}
