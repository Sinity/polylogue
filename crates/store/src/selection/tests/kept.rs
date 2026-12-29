use super::*;
use serde_json::json;

fn answer(f: &WriterArchive, text: &str) -> Vec<Value> {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader.prepare_query_selection(text, &options()).unwrap();
    all_rows(&reader, &prepared)
        .into_iter()
        .map(|row| row.values)
        .collect()
}

#[test]
fn membership_distinguishes_an_absent_branch_from_a_recorded_one() {
    use crate::fixture::writer::link;
    use polylogue_model::{LinkKind, MessageId};
    let mut f = WriterArchive::new();
    // Both links were saved without a branch point. The writer merges
    // additional evidence of a point into the same link, so only the
    // unchanged parent still agrees with its saved key.
    let plain = link(LinkKind::Resume, "test:unchanged", "test:child");
    let mut branched = link(LinkKind::Resume, "test:parent", "test:child");
    branched.branch_point = Some(MessageId::parse("test:cut").unwrap());
    f.links = vec![plain, branched];
    f.write_session(
        session_of("test:child"),
        vec![said(
            "test:child",
            "test:m",
            Role::User,
            Some(1),
            Some("resume"),
        )],
    );
    let plain = json!(["test:unchanged", "test:child", "resume", null, null, null]);
    let earlier = json!(["test:parent", "test:child", "resume", null, null, null]);
    f.keep_result(
        "plain",
        "session_links",
        &json!({
            "unit":"session_links", "shape":"rows", "columns":[{"name":"child","kind":"text"}],
            "rows":[{"child":"test:child"},{"child":"test:child"}], "identities":[plain, earlier]
        })
        .to_string(),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (condition, expected) in [
        ("in:result:plain", plain),
        (
            "NOT in:result:plain",
            json!([
                "test:parent",
                "test:child",
                "resume",
                null,
                "test:cut",
                null
            ]),
        ),
    ] {
        let query = reader
            .prepare_query_selection(&format!("session_links where {condition}"), &options())
            .unwrap();
        let rows = all_rows(&reader, &query);
        assert_eq!(rows.len(), 1, "{condition}");
        let Some(RowIdentity::Entity { key: found, .. }) = &rows[0].identity else {
            panic!("missing link identity")
        };
        assert_eq!(json!(found), expected, "{condition}");
    }
}

#[test]
fn kept_stages_use_captured_values_after_rows_change() {
    let mut f = fixture();
    let body = {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let prepared = reader
            .prepare_query_selection("sessions | fields id, last_active", &options())
            .unwrap();
        let program = prepared.program();
        let mut rows = reader.query_rows(program).unwrap();
        let identities: Vec<_> = rows
            .iter()
            .map(|row| match &program.row_kind {
                crate::query::compile::RowKind::UnitRows { columns, .. } => columns
                    .iter()
                    .map(|name| row[name].clone())
                    .collect::<Vec<_>>(),
                _ => panic!("unit-row capture"),
            })
            .collect();
        for row in &mut rows {
            crate::query::execute::present(program, row).unwrap();
        }
        json!({"unit":"sessions", "shape":"rows", "columns":program.columns, "rows":rows, "identities":identities})
    };
    let captured = body["rows"].as_array().unwrap().clone();
    f.keep_result(
        "snapshot",
        "sessions | fields id, last_active",
        &body.to_string(),
    );
    f.write_session(
        session_of("test:one"),
        vec![said(
            "test:one",
            "test:one:new",
            Role::Assistant,
            Some(900),
            Some("new content"),
        )],
    );
    assert_eq!(answer(&f, "result:snapshot"), captured);
    assert_eq!(answer(&f, "result:snapshot#1"), [captured[1].clone()]);
    assert!(answer(&f, "result:snapshot#3").is_empty());
    assert_ne!(answer(&f, "sessions | fields id, last_active"), captured);
    assert_eq!(
        answer(
            &f,
            "result:snapshot | fields text(id) as label | where label:ONE"
        ),
        [json!({"label":"test:one"})]
    );
    assert_eq!(
        answer(&f, "result:snapshot | sort by last_active | fields id"),
        [
            json!({"id":"test:one"}),
            json!({"id":"test:two"}),
            json!({"id":"test:three"})
        ]
    );
    assert_eq!(
        answer(
            &f,
            "result:snapshot | group by id | sort by id | fields id, count"
        ),
        [
            json!({"id":"test:one","count":1}),
            json!({"id":"test:three","count":1}),
            json!({"id":"test:two","count":1})
        ]
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        reader
            .prepare_query_selection("result:snapshot | fields origin", &options())
            .is_err()
    );
    let prepared = reader
        .prepare_query_selection("result:snapshot", &options())
        .unwrap();
    reader
        .visit_selection::<StoreError>(&prepared, crate::read::VisitFrom::First, |row| {
            assert!(matches!(row.identity, Some(RowIdentity::Entity { .. })));
            assert!(row.target.is_some());
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
}

#[test]
fn duplicate_kept_items_get_distinct_stable_cursors() {
    let f = fixture();
    f.keep_result(
        "duplicates",
        "synthetic capture",
        &json!({
            "unit":"sessions", "shape":"rows", "columns":[{"name":"label","kind":"text"}],
            "rows":[{"label":"same"},{"label":"same"}]
        })
        .to_string(),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader
        .prepare_query_selection("result:duplicates", &options())
        .unwrap();
    let mut identities = vec![];
    let mut after = None;
    reader
        .visit_selection::<StoreError>(&prepared, crate::read::VisitFrom::First, |row| {
            assert_eq!(row.values, json!({"label":"same"}));
            assert!(row.target.is_none());
            assert!(matches!(row.identity, Some(RowIdentity::Distinct { .. })));
            identities.push(row.identity);
            after = Some(row.position);
            Ok(ControlFlow::Break(()))
        })
        .unwrap();
    reader
        .visit_selection::<StoreError>(
            &prepared,
            after
                .as_ref()
                .map_or(crate::read::VisitFrom::First, crate::read::VisitFrom::After),
            |row| {
                assert_eq!(row.values, json!({"label":"same"}));
                assert!(row.target.is_none());
                identities.push(row.identity);
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
    assert_eq!(identities.len(), 2);
    assert_ne!(identities[0], identities[1]);
    let repeated: Vec<_> = all_rows(&reader, &prepared)
        .into_iter()
        .map(|row| row.identity)
        .collect();
    assert_eq!(identities, repeated);
}

#[test]
fn kept_group_shape_and_private_aliases_are_installed_before_stages() {
    let f = fixture();
    f.keep_result("groups", "synthetic capture", &json!({
        "unit":"sessions", "shape":"groups", "columns":[{"name":"_pk","kind":"text"},{"name":"count","kind":"number"}],
        "rows":[{"_pk":"west","count":2},{"_pk":"east","count":5}]
    }).to_string());
    assert_eq!(
        answer(&f, "result:groups | sort by count desc | fields _pk, count"),
        [
            json!({"_pk":"east","count":5}),
            json!({"_pk":"west","count":2})
        ]
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .prepare_query_selection("result:groups", &options())
            .unwrap()
            .program()
            .shape,
        polylogue_query::Shape::Groups
    );
}

#[test]
fn kept_join_and_aggregate_use_captured_numeric_slots() {
    let f = fixture();
    f.keep_result("numbers", "synthetic capture", &json!({
        "unit":"sessions", "shape":"rows", "columns":[{"name":"id","kind":"text"},{"name":"input_tokens","kind":"number"}],
        "rows":[{"id":"test:one","input_tokens":2},{"id":"test:two","input_tokens":7}]
    }).to_string());
    assert_eq!(
        answer(&f, "result:numbers | agg sum(input_tokens) as total"),
        [json!({"total":9,"unknown_input_tokens":0})]
    );
    assert_eq!(
        answer(
            &f,
            "sessions | join (result:numbers) on id = id | agg sum(match.input_tokens) as total"
        ),
        [json!({"total":9,"unknown_match_input_tokens":0})]
    );
}

/// Every row joins on n = 1. The number of pairs and the number of
/// different pairs therefore follow from the two input populations.
#[test]
fn joins_keep_both_sides_of_the_pair_when_cutting_and_comparing() {
    struct Side {
        now: &'static str,
        prior: &'static str,
        rows: usize,
        entities: Option<usize>,
    }

    let f = fixture();
    for suffix in ["a", "b"] {
        f.keep_result(
            &format!("copies-{suffix}"),
            "sessions | fields messages as n",
            &json!({
                "unit":"sessions", "shape":"rows", "columns":[{"name":"n","kind":"number"}],
                "rows":[{"n":1},{"n":1}], "identities":[["test:one"],["test:one"]]
            })
            .to_string(),
        );
        f.keep_result(
            &format!("unnamed-{suffix}"),
            "synthetic capture",
            &json!({
                "unit":"sessions", "shape":"rows", "columns":[{"name":"n","kind":"number"}],
                "rows":[{"n":1}]
            })
            .to_string(),
        );
    }
    for (suffix, second) in [("a", "west"), ("b", "west"), ("c", "north")] {
        f.keep_result(
            &format!("groups-{suffix}"),
            "sessions | group by repo | agg count() as n",
            &json!({
                "unit":"sessions", "shape":"groups", "output_metadata":{"keys":["repo"]},
                "columns":[{"name":"repo","kind":"text"},{"name":"n","kind":"number"}],
                "rows":[{"repo":"east","n":1},{"repo":second,"n":1}]
            })
            .to_string(),
        );
    }
    let native = "sessions | fields messages as n";
    let grouped = "sessions | group by id | agg count() as n";
    let summary = "sessions where id = test:one | agg count() as n | sort by n";
    let sides = [
        Side {
            now: native,
            prior: native,
            rows: 3,
            entities: Some(3),
        },
        Side {
            now: grouped,
            prior: grouped,
            rows: 3,
            entities: Some(3),
        },
        Side {
            now: "result:copies-a | join (result:groups-a) on n = n | fields n",
            prior: "result:copies-b | join (result:groups-b) on n = n | fields n",
            rows: 4,
            entities: Some(2),
        },
        Side {
            now: "result:copies-a",
            prior: "result:copies-b",
            rows: 2,
            entities: Some(1),
        },
        Side {
            now: "result:groups-a",
            prior: "result:groups-b",
            rows: 2,
            entities: Some(2),
        },
        Side {
            now: "result:unnamed-a",
            prior: "result:unnamed-b",
            rows: 1,
            entities: None,
        },
        Side {
            now: summary,
            prior: summary,
            rows: 1,
            entities: Some(1),
        },
    ];
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let count = |text: &str| {
        let selection = reader
            .prepare_query_selection(text, &options())
            .unwrap_or_else(|error| panic!("{text}: {error}"));
        all_rows(&reader, &selection).len()
    };
    for left in &sides {
        for right in &sides {
            let join = |a, b| format!("{a} | join ({b}) on n = n");
            let pairs = join(left.now, right.now);
            let prior = join(left.prior, right.prior);
            assert_eq!(count(&pairs), left.rows * right.rows, "{pairs}");
            assert_eq!(count(&format!("{pairs} | limit 1")), 1, "{pairs}");
            let diff = format!("{pairs} | diff ({prior})");
            if let (Some(a), Some(b)) = (left.entities, right.entities) {
                assert_eq!(count(&format!("{pairs} | distinct")), a * b, "{pairs}");
                assert_eq!(
                    count(&format!("{pairs} | distinct | limit 1")),
                    1,
                    "{pairs}"
                );
                assert_eq!(count(&diff), 0, "{diff}");
            } else {
                let Err(error) = reader.prepare_query_selection(&diff, &options()) else {
                    panic!("compared unnamed rows in {diff}");
                };
                assert_eq!(error.code(), polylogue_model::Code::InvalidQuery, "{diff}");
                assert!(
                    error.to_string().contains("nothing that names them"),
                    "{diff}: {error}"
                );
            }
        }
    }
    // Replacing a group in the same position changes membership, even
    // with an unchanged join key and the same aggregate values.
    let groups = |id| format!("{summary} | join (result:groups-{id}) on n = n");
    let diff = format!("{} | diff ({})", groups("c"), groups("a"));
    assert_eq!(
        answer(&f, &format!("{diff} | fields change, match.repo")),
        [
            json!({"change":"joined", "match.repo":"north"}),
            json!({"change":"left", "match.repo":"west"}),
        ]
    );
    assert_eq!(count(&format!("{diff} | limit 1")), 1);
    assert_eq!(count(&format!("{diff} | diff ({diff})")), 0);
}

#[test]
fn nearest_match_uses_the_first_saved_occurrence_at_the_closest_source_time() {
    let f = fixture();
    f.keep_result(
        "copies",
        "synthetic capture",
        &json!({
            "unit":"sessions", "shape":"rows",
            "columns":[{"name":"n","kind":"number"},{"name":"label","kind":"text"}],
            "rows":[{"n":1,"label":"z"},{"n":1,"label":"a"}],
            "identities":[["test:one"],["test:one"]]
        })
        .to_string(),
    );
    // Saved values alone carry no source time. Each recorded session
    // supplies its own time and has both copies as matching rows.
    let inner = "sessions | join (result:copies) on messages = n | fields id, match.label as label";
    let outer = "sessions where id = test:three";
    let nearest =
        format!("{outer} AND after({inner}) within 1s | fields id, match.id, match.label");
    assert_eq!(
        answer(&f, &nearest),
        [json!({"id":"test:three", "match.id":"test:two", "match.label":"z"})]
    );
    let pairs = format!("{outer} | join after ({inner}) within 1s");
    let labels = |suffix| {
        answer(
            &f,
            &format!("{pairs} {suffix} | fields match.id, match.label"),
        )
    };
    let expected = [
        json!({"match.id":"test:two", "match.label":"z"}),
        json!({"match.id":"test:two", "match.label":"a"}),
        json!({"match.id":"test:one", "match.label":"z"}),
        json!({"match.id":"test:one", "match.label":"a"}),
    ];
    assert_eq!(labels(""), expected);
    assert_eq!(labels("| limit 1"), expected[..1]);
    assert_eq!(
        labels("| distinct"),
        [expected[0].clone(), expected[2].clone()]
    );
    assert!(answer(&f, &format!("{pairs} | diff ({pairs})")).is_empty());
}

#[test]
fn same_name_text_casts_keep_their_matching_policy() {
    use query_language::catalog::FieldKind;
    let mut fixture = WriterArchive::new();
    for (id, cwd) in [
        ("test:one", "/work/module/src"),
        ("test:two", "/work/module-other"),
    ] {
        let (session, messages) = in_directory(id, cwd, 1);
        fixture.write_session(session, messages);
    }
    let mut physical_paths = vec![];
    for (id, text, id_kind, path_kind) in [
        (
            "typed-policy",
            "sessions | fields id, cwd",
            FieldKind::Reference,
            FieldKind::Subtree,
        ),
        (
            "cast-policy",
            "sessions | fields text(id) as id, text(cwd) as cwd",
            FieldKind::Text,
            FieldKind::Text,
        ),
    ] {
        let body = {
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let prepared = reader.prepare_query_selection(text, &options()).unwrap();
            let schema = prepared.plan().output_schema().unwrap();
            assert_eq!(schema.fields[0].kind, id_kind);
            assert_eq!(schema.fields[1].kind, path_kind);
            let program = prepared.program();
            physical_paths.push(program.columns[1].clone());
            let mut rows = reader.query_rows(program).unwrap();
            for row in &mut rows {
                crate::query::execute::present(program, row).unwrap();
            }
            json!({"unit":"sessions", "shape":"rows", "columns":program.columns, "rows":rows,
                "output_metadata":polylogue_model::saved_result::OutputMetadata::captured(schema, None)})
        };
        fixture.keep_result(id, text, &body.to_string());
    }
    // These physically identical columns need the producer's logical declaration.
    assert_eq!(physical_paths[0], physical_paths[1]);
    assert!(answer(&fixture, "result:typed-policy | where id:one").is_empty());
    assert_eq!(
        answer(&fixture, "result:cast-policy | where id:one | fields id"),
        [json!({"id":"test:one"})]
    );
    assert_eq!(
        answer(
            &fixture,
            "result:typed-policy | where cwd:/work/module | fields id"
        ),
        [json!({"id":"test:one"})]
    );
    assert_eq!(
        answer(
            &fixture,
            "result:cast-policy | where cwd:/work/module | fields id | sort by id"
        ),
        [json!({"id":"test:one"}), json!({"id":"test:two"})]
    );
}

#[test]
fn captured_logical_declarations_must_agree_with_physical_columns_and_reference_hints() {
    use query_language::catalog::{Field, FieldKind, OutputSchema};
    let mut saved_result = polylogue_query::SavedResultSource {
        output_metadata: polylogue_model::saved_result::OutputMetadata::captured(
            OutputSchema {
                fields: vec![Field {
                    name: "id".into(),
                    kind: FieldKind::Text,
                    ..Default::default()
                }],
                ..Default::default()
            },
            None,
        ),
        shape: Some(polylogue_query::Shape::Rows),
        row_identity: false,
        unit: "sessions".into(),
        columns: vec![polylogue_query::Column {
            name: "id".into(),
            kind: polylogue_query::ColKind::Text,
            reference: Some(polylogue_query::ColumnReference::Session),
        }],
        match_columns: vec![],
    };
    assert!(saved_result.validate_output_metadata().is_err());
    saved_result.columns[0].reference = None;
    assert!(saved_result.validate_output_metadata().is_ok());
    saved_result.columns[0].kind = polylogue_query::ColKind::Money;
    assert!(saved_result.validate_output_metadata().is_err());
    saved_result.columns[0].kind = polylogue_query::ColKind::Text;
    saved_result.columns[0].name = "other".into();
    assert!(saved_result.validate_output_metadata().is_err());
}

/// A saved result's rows are stored one per row, so a late page reads by
/// ordinal and costs what the first page costs.
#[test]
fn a_late_page_of_a_saved_result_costs_as_much_as_the_first() {
    let f = fixture();
    let rows: Vec<Value> = (0..3000)
        .map(|n| json!({"id": format!("test:row-{n:05}")}))
        .collect();
    let body = json!({
        "unit": "sessions",
        "shape": "rows",
        "columns": [{"name": "id", "kind": "text"}],
        "rows": rows,
    });
    f.keep_result("large", "sessions | fields id", &body.to_string());
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prepared = reader
        .prepare_query_selection("result:large", &options())
        .unwrap();
    let every = all_rows(&reader, &prepared);
    assert_eq!(every.len(), 3000);
    assert_eq!(every[2001].values, json!({"id": "test:row-02001"}));
    let steps = |from: crate::read::VisitFrom<&OrderPosition>| {
        let counted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&counted);
        reader
            .conn()
            .unwrap()
            .progress_handler(
                10,
                Some(move || {
                    counter.fetch_add(10, std::sync::atomic::Ordering::Relaxed);
                    false
                }),
            )
            .unwrap();
        let mut first = None;
        reader
            .visit_selection::<StoreError>(&prepared, from, |row| {
                first = Some(row.values);
                Ok(ControlFlow::Break(()))
            })
            .unwrap();
        reader
            .conn()
            .unwrap()
            .progress_handler(0, None::<fn() -> bool>)
            .unwrap();
        (first, counted.load(std::sync::atomic::Ordering::Relaxed))
    };
    let (page_one, early) = steps(crate::read::VisitFrom::First);
    let (late_page, late) = steps(crate::read::VisitFrom::After(&every[2000].position));
    assert_eq!(page_one, Some(json!({"id": "test:row-00000"})));
    assert_eq!(late_page, Some(json!({"id": "test:row-02001"})));
    let program = prepared.program();
    let page = program.statements.page(
        &program.order,
        program.params.len(),
        Some(false),
        false,
        crate::query::compile::PageColumns::All,
    );
    assert!(
        late <= early + early / 2 + 200,
        "first page: {early} VM steps; page after row 2000: {late}\n{page}"
    );
}

/// The stored rows are the reply's rows in order, with each unit row's
/// identity beside it, and the header counts them.
#[test]
fn a_saved_result_is_stored_as_a_header_and_one_row_per_reply_row() {
    let f = fixture();
    let body = r#"{
        "unit": "sessions",
        "shape": "rows",
        "columns": [{"name": "id", "kind": "text"}, {"name": "score", "kind": "number"}],
        "rows": [{"id":"test:one", "score":1.00e+2}, {"id":"test:two","score":0}],
        "identities": [["test:\u006fne"], ["test:two"]],
        "matches": [{"id":"test:one"}],
        "match_columns": [{"name": "id", "kind": "text"}],
        "incomplete": [{"kind":"search_text"}]
    }"#;
    f.keep_result("parts", "sessions | fields id", body);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let header: (String, i64, i64, String) = conn
        .query_row(
            "SELECT unit, row_identity, row_count, coverage_json FROM authored.saved_result WHERE id='parts'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(
        header,
        (
            "sessions".into(),
            1,
            2,
            r#"[{"kind":"search_text"}]"#.into()
        )
    );
    let stored: Vec<(String, i64, Option<String>, String)> = conn
        .prepare(
            "SELECT part, ordinal, identity_json, values_json FROM authored.saved_result_row
             WHERE result='parts' ORDER BY part DESC, ordinal",
        )
        .unwrap()
        .query_map([], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        stored,
        [
            (
                "rows".into(),
                0,
                Some(r#"["test:\u006fne"]"#.into()),
                r#"{"id":"test:one", "score":1.00e+2}"#.into()
            ),
            (
                "rows".into(),
                1,
                Some(r#"["test:two"]"#.into()),
                r#"{"id":"test:two","score":0}"#.into()
            ),
            ("matches".into(), 0, None, r#"{"id":"test:one"}"#.into()),
        ]
    );
    // A body whose identities do not match its rows is refused before anything is stored.
    let mut uneven: serde_json::Value = serde_json::from_str(body).unwrap();
    uneven["identities"] = json!([["test:one"]]);
    assert!(
        f.writer
            .archive()
            .user(crate::fixture::authored::operator_request(
                "uneven".into(),
                polylogue_model::user::UserWrite::Save(Box::new(polylogue_model::user::Save {
                    origin: None,
                    name: None,
                    query: "sessions".into(),
                    denominator: None,
                    rows_json: uneven.to_string(),
                    read_position: "{}".into(),
                    watch: None,
                    outcomes: None,
                })),
            ))
            .is_err()
    );
}

#[test]
fn scalar_identities_cannot_disable_row_identity() {
    let body = json!({"unit":"sessions","shape":"rows","columns":[],"rows":[],"identities":7});
    assert!(crate::selection::decode_saved_result_body("bad", &body.to_string()).is_err());
}
