use super::*;
use crate::fixture::writer::link;
use polylogue_model::{LinkKind, ReferenceReason};

/// The session `id` (a full ID) of `kind`, holding one prompt.
fn write(f: &mut WriterArchive, id: &str, kind: SessionKind, derive: bool) {
    let session = Session::new(SessionId::parse(id).unwrap(), kind);
    let messages = vec![prompt(id, &format!("{id}-prompt"), 1_000)];
    if derive {
        f.write_session(session, messages);
    } else {
        f.write_from_underived(&format!("input-{id}"), session, messages);
    }
}

fn mention(parent: &str, child: &str) -> polylogue_model::Link {
    let mut mention = link(LinkKind::Reference, parent, child);
    mention.reason = Some(ReferenceReason::Mention);
    mention
}

#[test]
fn root_and_depth_queries_use_current_explicit_lineage_before_and_after_derivation() {
    let mut f = WriterArchive::new();
    f.links.push(link(LinkKind::Fork, "test:root", "test:fork"));
    f.links
        .push(link(LinkKind::Resume, "test:fork", "test:resume"));
    f.links.push(mention("test:root", "test:reference"));
    // The sessions are written with their derive step held back: the first
    // reads see explicit lineage that no summary pass has folded yet.
    for id in ["test:root", "test:fork", "test:resume", "test:reference"] {
        write(&mut f, id, SessionKind::Main, false);
    }
    for derived in [false, true] {
        if derived {
            f.writer.summarize().unwrap();
        }
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        for (query, expected, depths) in [
            (
                "sessions where root:test:root | sort by id",
                vec!["test:fork", "test:resume", "test:root"],
                vec![1, 2, 0],
            ),
            (
                "sessions where depth=2 | sort by depth",
                vec!["test:resume"],
                vec![2],
            ),
        ] {
            let mut opts = options();
            opts.page_size = Some(20);
            opts.fields = vec!["id".into(), "root".into(), "depth".into()];
            let program = crate::query::compile(query, &opts).unwrap();
            let page = reader.query_page(&program, None).unwrap();
            let ids: Vec<_> = page
                .rows
                .iter()
                .map(|row| row["id"].as_str().unwrap())
                .collect();
            assert_eq!(ids, expected, "{query}, derived={derived}");
            for row in &page.rows {
                assert_eq!(row["root"], "test:root");
            }
            let projected: Vec<_> = page.rows.iter().map(|row| row["depth"].clone()).collect();
            assert_eq!(
                projected,
                depths
                    .iter()
                    .map(|d| serde_json::json!(d))
                    .collect::<Vec<_>>(),
                "{query}, derived={derived}"
            );
        }
    }
    // A known cached root cannot leak through a newly conflicting parent,
    // stated by a later step of the parent's input before any derive.
    f.links
        .push(link(LinkKind::Spawn, "test:reference", "test:fork"));
    f.write_from_underived(
        "input-test:reference",
        Session::new(
            SessionId::parse("test:reference").unwrap(),
            SessionKind::Main,
        ),
        vec![],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options();
    opts.page_size = Some(20);
    opts.fields = vec!["id".into(), "root".into(), "depth".into()];
    let program = crate::query::compile("sessions where root:test:root", &opts).unwrap();
    let page = reader.query_page(&program, None).unwrap();
    assert_eq!(page.rows.len(), 1);
    assert_eq!(page.rows[0]["id"], "test:root");
    let program = crate::query::compile("sessions where root:unknown | sort by id", &opts).unwrap();
    let page = reader.query_page(&program, None).unwrap();
    assert_eq!(
        page.rows
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["test:fork", "test:resume"]
    );
    for row in page.rows {
        assert!(row["root"].is_null());
        assert!(row["depth"].is_null());
    }
    let program = crate::query::compile("sessions where root:known | sort by id", &opts).unwrap();
    let page = reader.query_page(&program, None).unwrap();
    assert_eq!(
        page.rows
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["test:reference", "test:root"]
    );
    // Unresolved sessions count as their own roots until the conflict clears.
    let program = crate::query::compile("sessions", &opts).unwrap();
    assert_eq!(
        reader.query_count(&program).unwrap().map(|counts| counts.0),
        Some(4)
    );
    assert_eq!(reader.status().unwrap().sessions, 4);
}

/// From a subagent, one query lists its parent and its siblings: never the
/// subagent itself, never another parent's children, never a mention.
#[test]
fn family_lists_a_subagents_parent_and_siblings() {
    let mut f = WriterArchive::new();
    for child in ["test:a1", "test:a2", "test:a3"] {
        f.links.push(link(LinkKind::Spawn, "test:main", child));
    }
    f.links.push(link(LinkKind::Spawn, "test:other", "test:b1"));
    // A mention from the parent is not a child of it.
    f.links.push(mention("test:main", "test:mentioned"));
    for (id, kind) in [
        ("test:main", SessionKind::Main),
        ("test:a1", SessionKind::Subagent),
        ("test:a2", SessionKind::Subagent),
        ("test:a3", SessionKind::Subagent),
        ("test:other", SessionKind::Main),
        ("test:b1", SessionKind::Subagent),
        ("test:mentioned", SessionKind::Main),
    ] {
        write(&mut f, id, kind, true);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let ids = |query: &str, me: Option<&str>| {
        let mut opts = options();
        // The shared options ask for `at`, which sessions do not have.
        opts.fields = vec!["id".into()];
        opts.page_size = Some(20);
        opts.self_session = me.map(str::to_owned);
        let program = crate::query::compile(query, &opts).unwrap();
        reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    let family = vec!["test:a2", "test:a3", "test:main"];
    assert_eq!(
        ids("sessions where family:test:a1 | sort by id", None),
        family
    );
    assert_eq!(
        ids("sessions where family:self | sort by id", Some("test:a1")),
        family
    );
    // A main session with no parent has no family.
    assert!(ids("sessions where family:test:main", None).is_empty());
}

#[test]
fn origin_page_finds_descendants_but_excludes_conflicting_and_hidden_matches() {
    let mut f = WriterArchive::new();
    for (parent, child) in [
        ("other:root", "other:middle"),
        ("other:middle", "test:child"),
        ("other:a", "test:conflict"),
        ("other:b", "test:conflict"),
        ("other:c", "test:hidden"),
        ("other:hidden", "test:visible"),
    ] {
        f.links.push(link(LinkKind::Fork, parent, child));
    }
    for id in [
        "other:root",
        "other:middle",
        "test:child",
        "other:a",
        "other:b",
        "test:conflict",
        "other:c",
        "test:hidden",
        "other:hidden",
        "test:visible",
        "test:own",
    ] {
        write(&mut f, id, SessionKind::Main, false);
    }
    f.note("hidden", None, None, "session:test:hidden");
    f.note("hidden", None, None, "session:other:hidden");
    for derived in [false, true] {
        if derived {
            f.writer.summarize().unwrap();
        }
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut opts = options();
        opts.origins.push("other".into());
        opts.fields = vec!["id".into()];
        opts.page_size = Some(20);
        for text in [
            "origin:test",
            "origin:test | sort by last_active desc",
            "origin:test (origin:test origin:test)",
            "origin:test | where origin:test | sort by last_active desc | sort by last_active desc",
        ] {
            let mut program = crate::query::compile(text, &opts).unwrap();
            // Exercise both the sparse origin and recent-root plans against
            // the same independently known rows.
            assert!(!program.statements.candidates.is_empty());
            for _ in 0..2 {
                let page = reader.query_page(&program, None).unwrap();
                let mut ids = page
                    .rows
                    .iter()
                    .map(|row| row["id"].as_str().unwrap())
                    .collect::<Vec<_>>();
                ids.sort_unstable();
                assert_eq!(ids, ["other:root", "test:conflict", "test:own"]);
                assert_eq!(reader.query_count(&program).unwrap().unwrap().0, 3);
                program.statements.candidates.clear();
            }
        }
    }
}

#[test]
fn measured_activity_keeps_partial_families_and_reaches_each_descendant_once() {
    use crate::measure::{Access, Grain, Page};
    let mut f = WriterArchive::new();
    for (parent, child) in [
        ("test:root", "test:fork"),
        ("test:fork", "test:leaf"),
        ("test:root", "test:sibling"),
        ("test:a", "test:conflict"),
        ("test:b", "test:conflict"),
        ("test:absent", "test:orphan"),
    ] {
        f.links.push(link(LinkKind::Fork, parent, child));
    }
    for id in ["test:root", "test:sibling", "test:a", "test:b"] {
        write(&mut f, id, SessionKind::Main, true);
    }
    for id in ["test:fork", "test:leaf", "test:conflict", "test:orphan"] {
        f.write_session(
            Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
            vec![prompt(id, &format!("{id}-row"), 3000)],
        );
    }
    f.note("hidden", None, None, "session:test:root");
    let mut opts = options();
    opts.fields.clear();
    let mut program = crate::query::compile(
        "sessions where since:1970-01-01T00:00:02Z | measure outcomes",
        &opts,
    )
    .unwrap();
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    for pending in [false, true] {
        if pending {
            db.execute_batch(
                "INSERT INTO summary_pending(session_pk,from_order,lineage)
            SELECT pk,X'FF',1 FROM session WHERE id LIKE 'test:%'
            ON CONFLICT(session_pk) DO UPDATE SET lineage=1",
            )
            .unwrap();
        }
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let read = |program: &Program, grain| {
            reader.with_measure(program,grain,Access::Repeated,Page::default(),|_| {
            reader.query("SELECT s.id FROM temp.measure_member m JOIN session s ON s.pk=m.pk ORDER BY s.id",&[])
        }).unwrap().into_iter().map(|r| r["id"].as_str().unwrap().to_owned()).collect::<Vec<_>>()
        };
        let facets = crate::query::compile(
            "sessions where since:1970-01-01T00:00:02Z | measure facets",
            &opts,
        )
        .unwrap();
        let defaults = facets.measure.unwrap().population_sql.unwrap();
        let ordinary = crate::query::compile("sessions | measure outcomes", &opts).unwrap();
        let keys = |sql: &str| {
            reader
                .query(&format!("SELECT _pk FROM ({sql}) ORDER BY _pk"), &[])
                .unwrap()
        };
        assert_eq!(
            keys(&defaults),
            keys(&ordinary.population_sql()),
            "pending={pending}"
        );

        let roots = read(&program, Grain::Sessions);
        let closure = read(&program, Grain::Messages);
        assert_eq!(roots, ["test:conflict", "test:orphan", "test:root"]);
        assert_eq!(
            closure,
            [
                "test:conflict",
                "test:fork",
                "test:leaf",
                "test:orphan",
                "test:root",
                "test:sibling"
            ]
        );
        let source = program
            .measure
            .as_mut()
            .unwrap()
            .activity_roots
            .take()
            .unwrap();
        assert_eq!(roots, read(&program, Grain::Sessions));
        assert_eq!(closure, read(&program, Grain::Messages));
        program.measure.as_mut().unwrap().activity_roots = Some(source);
    }
}
