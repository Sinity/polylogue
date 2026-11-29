use super::*;

#[test]
fn root_and_depth_queries_use_current_explicit_lineage_before_and_after_derivation() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = Fixture::new(dir.path()).unwrap();
    for id in ["test:root", "test:fork", "test:resume", "test:reference"] {
        f.session(SessionFacts {
            id,
            kind: "main",
            ..Default::default()
        })
        .unwrap();
    }
    f.link("test:root", "test:fork", "fork", None).unwrap();
    f.link("test:fork", "test:resume", "resume", None).unwrap();
    f.link("test:root", "test:reference", "reference", Some("mention"))
        .unwrap();
    for derived in [false, true] {
        if derived {
            f.derive().unwrap();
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
    // A known cached root cannot leak through a newly conflicting parent.
    f.link("test:reference", "test:fork", "spawn", None)
        .unwrap();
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
}

/// From a subagent, one query lists its parent and its siblings: never the
/// subagent itself, never another parent's children, never a mention.
#[test]
fn family_lists_a_subagents_parent_and_siblings() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = Fixture::new(dir.path()).unwrap();
    for (id, kind) in [
        ("test:main", "main"),
        ("test:a1", "subagent"),
        ("test:a2", "subagent"),
        ("test:a3", "subagent"),
        ("test:other", "main"),
        ("test:b1", "subagent"),
        ("test:mentioned", "main"),
    ] {
        f.session(SessionFacts {
            id,
            kind,
            ..Default::default()
        })
        .unwrap();
    }
    for child in ["test:a1", "test:a2", "test:a3"] {
        f.link("test:main", child, "spawn", None).unwrap();
    }
    f.link("test:other", "test:b1", "spawn", None).unwrap();
    // A mention from the parent is not a child of it.
    f.link("test:main", "test:mentioned", "reference", Some("mention"))
        .unwrap();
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
