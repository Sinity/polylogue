use super::*;
use polylogue_model::query_objects::QueryEdge;
use query_language::identity;

fn bindings() -> Bindings {
    let mut bindings = Bindings::default();
    for (name, text, revision, root) in [
        (
            "project",
            "sessions where repo:morrow",
            "revision-a",
            "root-a",
        ),
        (
            "alias",
            "sessions where repo:morrow",
            "revision-b",
            "root-b",
        ),
        (
            "nested",
            "query:project | group by origin",
            "revision-c",
            "root-c",
        ),
    ] {
        let plan = prepare(text, &bindings).unwrap();
        bindings.add_saved(name, &plan, revision, root).unwrap();
    }
    bindings
}

/// The plan of what is stored for `plan`, and of nothing else.
fn stored_again(plan: &Plan) -> Plan {
    rerun(
        &plan.query_objects().unwrap(),
        plan.bindings().saved_results.clone(),
    )
    .unwrap()
}

#[test]
fn origin_prefixed_session_reference_replays_as_a_canonical_reference() {
    let options = Bindings {
        origins: vec!["codex".into()],
        ..Bindings::default()
    };
    let compact = prepare("codex:019d0f2a", &options).unwrap();
    let typed = prepare("session:codex:019d0f2a", &options).unwrap();
    assert_eq!(compact.query_id(), typed.query_id());

    assert_eq!(stored_again(&compact).query_id(), typed.query_id());
}

#[test]
fn stored_queries_replay_names_and_shapes_without_a_clock() {
    let bindings = bindings();
    let plan = prepare("query:nested | where count > 1", &bindings).unwrap();
    let objects = plan.query_objects().unwrap();
    let ids = [
        "sessions where repo:morrow",
        "query:project | group by origin",
    ]
    .map(|text| prepare(text, &bindings).unwrap().query_id());
    // Each saved query has a row of its own, and a text names them by identity.
    let stored: Vec<_> = objects.iter().map(|o| (o.id, o.text.clone())).collect();
    assert_eq!(
        stored,
        [
            (ids[0], "sessions where repo:\"morrow\"".to_owned()),
            (ids[1], format!("query:{} | group by origin", ids[0])),
            (
                plan.query_id(),
                format!("query:{} | where count > \"1\"", ids[1])
            ),
        ]
    );
    assert_eq!(
        plan.output_schema()
            .unwrap()
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["origin", "count"]
    );
    let restored = stored_again(&plan);
    assert_eq!(restored.query_id(), plan.query_id());
    assert!(restored.definitions().is_empty());
    assert_eq!(
        identity::normal_form(restored.expanded_query().query(), restored.catalog()).unwrap(),
        identity::normal_form(plan.expanded_query().query(), plan.catalog()).unwrap()
    );
}
#[test]
fn saved_object_ignores_alias_labels_and_registry_help() {
    let a = prepare("query:project", &bindings())
        .unwrap()
        .query_object()
        .unwrap();
    let b = prepare("query:alias", &bindings())
        .unwrap()
        .query_object()
        .unwrap();
    assert_eq!(a, b);
    assert!(!format!("{a:?}").contains("revision-a"));
    assert!(!format!("{a:?}").contains("root-a"));
}
#[test]
fn a_stored_query_that_reads_as_another_one_is_refused() {
    let objects = prepare("query:nested | where count > 1", &bindings())
        .unwrap()
        .query_objects()
        .unwrap();
    let id = objects.last().unwrap().id;
    let refusal = |objects: &[QueryObject]| match rerun(objects, BTreeMap::new()) {
        Err(QueryError::Unavailable { reason }) => reason
            .strip_prefix(&format!("query:{id} cannot be run again: "))
            .unwrap_or_else(|| panic!("{reason}"))
            .to_owned(),
        other => panic!("expected an Unavailable refusal, got {other:?}"),
    };
    let mut changed = objects.clone();
    changed[2].text.push_str(" | limit 1");
    assert_eq!(
        refusal(&changed),
        "its text means something else in this version"
    );
    // A definition whose text means another query is refused where it is named.
    let mut changed = objects.clone();
    changed[0].text = "sessions where repo:other".into();
    assert!(refusal(&changed).contains("declared hash"));
    // A unit or field this build does not have.
    let mut changed = objects.clone();
    changed[2].text = "sessions | sort by invented".into();
    assert!(refusal(&changed).contains("invented"));
    let missing = refusal(&objects[1..]);
    assert!(missing.contains(&objects[0].id.to_string()), "{missing}");
}
#[test]
fn inline_composition_is_part_of_one_stored_query() {
    for text in [
        "sessions | union (sessions where repo:morrow)",
        "sessions where id in (sessions where repo:morrow)",
    ] {
        let plan = prepare(text, &Bindings::default()).unwrap();
        assert_eq!(plan.query_objects().unwrap().len(), 1, "{text}");
        assert_eq!(stored_again(&plan).query_id(), plan.query_id());
    }
}
#[test]
fn saved_outputs_expose_only_defined_columns() {
    let schema = bindings().output_schema("query:project").unwrap();
    assert_eq!(
        schema
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        crate::units::spec(crate::units::Unit::Sessions)
            .columns
            .iter()
            .map(|c| c.name)
            .collect::<Vec<_>>()
    );
}

#[test]
fn kept_replay_keeps_its_typed_columns() {
    let mut bindings = Bindings::default();
    bindings.saved_results.insert(
        "kept-one".into(),
        crate::SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: vec![
                crate::Column {
                    name: "id".into(),
                    kind: crate::ColKind::Text,
                    reference: Some(crate::ColumnReference::Session),
                },
                crate::Column {
                    name: "when".into(),
                    kind: crate::ColKind::Time,
                    reference: None,
                },
                crate::Column {
                    name: "ready".into(),
                    kind: crate::ColKind::Bool,
                    reference: None,
                },
            ],
            match_columns: vec![],
        },
    );
    let plan = prepare("result:kept-one | where ready:true", &bindings).unwrap();
    let restored = stored_again(&plan);
    assert_eq!(
        restored.output_schema().unwrap(),
        plan.output_schema().unwrap()
    );
    assert_eq!(restored.query_id(), plan.query_id());
}

#[test]
fn a_stored_query_records_the_results_its_conditions_read() {
    let mut bindings = Bindings::default();
    bindings.saved_results.insert(
        "kept-one".into(),
        crate::SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: true,
            unit: "sessions".into(),
            columns: vec![],
            match_columns: vec![],
        },
    );
    let plan = prepare("sessions where in:result:kept-one", &bindings).unwrap();
    assert_eq!(
        plan.query_object().unwrap().edges,
        [QueryEdge::Result {
            result: "result:kept-one".into()
        }]
    );
    assert_eq!(stored_again(&plan).query_id(), plan.query_id());
}

#[test]
fn typed_addresses_bind_in_their_row_domains() {
    for (text, expected) in [
        ("events where event:native-event", "events"),
        ("documents where document:test:document", "documents"),
        ("blocks where block:test:message#0", "blocks"),
        ("deliveries where delivery:receipt", "deliveries"),
    ] {
        let plan = prepare(text, &Bindings::default()).unwrap();
        let Source::Unit { unit, .. } = &plan.bound_query().query().source else {
            panic!("unit source")
        };
        assert_eq!(unit, expected);
        assert_eq!(stored_again(&plan).query_id(), plan.query_id());
    }
    let plan = prepare("deliveries where event:session_start", &Bindings::default()).unwrap();
    let Source::Unit {
        unit,
        condition: Some(condition),
        ..
    } = &plan.bound_query().query().source
    else {
        panic!("delivery unit")
    };
    assert_eq!(unit, "deliveries");
    assert!(matches!(&condition.kind,ConditionKind::Match{field,..} if field=="event"));
}

#[test]
fn saved_names_keep_their_dependencies_after_renames() {
    let mut original = bindings();
    let before = prepare("query:nested | where count > 1", &original).unwrap();
    let changed = prepare("sessions where repo:other", &Bindings::default()).unwrap();
    original.saved.remove("project");
    original
        .add_saved("project", &changed, "new-revision", "root-a")
        .unwrap();
    let after = prepare("query:nested | where count > 1", &original).unwrap();
    assert_eq!(before.query_id(), after.query_id());
    assert_eq!(
        before.query_objects().unwrap(),
        after.query_objects().unwrap()
    );
    let mut forged = original;
    forged.saved.get_mut("nested").unwrap()[0].hash = changed.query_id();
    assert!(
        prepare("query:nested", &forged)
            .unwrap_err()
            .to_string()
            .contains("declared hash")
    );
}

#[test]
fn saved_forks_do_not_poison_unit_queries() {
    let mut snapshot = bindings();
    snapshot.saved.get_mut("project").unwrap()[0].body = crate::SavedQueryBody::Unavailable {
        reason: "stored body is absent".into(),
    };
    assert_eq!(
        prepare("query:project", &snapshot).unwrap_err().kind(),
        polylogue_model::Code::NotYetAvailable
    );
    prepare("sessions", &snapshot).unwrap();
    let fork = snapshot.saved.get_mut("alias").unwrap();
    fork[0].conflicts = vec![
        polylogue_model::Reference::parse("annotation:root-b@left").unwrap(),
        polylogue_model::Reference::parse("annotation:root-b@right").unwrap(),
    ];
    let error = prepare("query:alias", &snapshot).unwrap_err();
    assert_eq!(error.kind(), polylogue_model::Code::Ambiguous);
    let QueryError::Ambiguous { candidates, .. } = error else {
        panic!("expected an ambiguous refusal, got {error:?}");
    };
    assert_eq!(candidates.len(), 2);
    assert!(candidates[0].contains("root-b@left") && candidates[1].contains("root-b@right"));
}

#[test]
fn denominator_classification_and_reference_use_the_pure_validated_plan() {
    for (text, required) in [
        ("sessions where repo:morrow", false),
        ("sessions | count", true),
        ("sessions | agg count", true),
        ("sessions | measure time", true),
    ] {
        assert_eq!(
            prepare(text, &Bindings::default())
                .unwrap()
                .requires_denominator(),
            required,
            "{text}"
        );
    }
    let plan = prepare("sessions", &Bindings::default()).unwrap();
    let reference = format!("query:{}", plan.query_id());
    assert_eq!(
        query_id_from_reference(&reference).unwrap(),
        plan.query_id()
    );
    for malformed in [
        plan.query_id().to_string(),
        "query:abc".into(),
        format!("QUERY:{}", plan.query_id()),
        format!("query:{}", plan.query_id().to_string().to_uppercase()),
    ] {
        assert_eq!(
            query_id_from_reference(&malformed).unwrap_err(),
            QueryError::Invalid {
                message: "expected an exact lowercase query:<hash> reference".into(),
                position: 0,
            },
            "{malformed}"
        );
    }
}

#[test]
fn object_requirements_follow_typed_sources_not_scalar_spelling() {
    let id = prepare("sessions", &Bindings::default())
        .unwrap()
        .query_id();
    for text in [
        format!("query:{id} | where repo:morrow"),
        format!("sessions where query:{id}"),
        format!("sessions | union(query:{id})"),
    ] {
        let mut parsed = crate::parse::with_catalog(&text, &Bindings::default().catalog()).unwrap();
        assert_eq!(
            saved_dependencies(&mut parsed)
                .query_ids()
                .collect::<Vec<_>>(),
            [id],
            "{text}"
        );
    }
    for text in [
        format!("sessions where repo:\"query:{id}\""),
        format!("\"query:{id}\""),
        "query:saved-name".into(),
    ] {
        let mut parsed = crate::parse::with_catalog(&text, &Bindings::default().catalog()).unwrap();
        assert!(
            saved_dependencies(&mut parsed).query_ids().next().is_none(),
            "{text}"
        );
    }
}

#[test]
fn saved_name_requirements_follow_typed_nodes_without_rebinding_payloads() {
    let catalog = Bindings::default().catalog();
    let mut parsed = crate::parse::with_catalog(
        "query:Historical(text=\"query:Payload\") | union (sessions where query:Filter AND title:\"query:Scalar\") | intersect (query:Nested)",
        &catalog,
    ).unwrap();
    let dependencies = saved_dependencies(&mut parsed);
    assert_eq!(
        dependencies.names,
        ["Filter", "Historical", "Nested"].map(String::from).into()
    );
    assert!(dependencies.query_ids().next().is_none());
    for text in [
        "sessions where query:Historical AND query:Historical",
        "sessions where id in (query:Historical)",
    ] {
        let mut parsed = crate::parse::with_catalog(text, &catalog).unwrap();
        assert_eq!(
            saved_dependencies(&mut parsed).names,
            [String::from("Historical")].into(),
            "{text}"
        );
    }
    for text in [
        "\"query:Historical\"",
        "sessions where title:\"query:Historical\"",
    ] {
        let mut parsed = crate::parse::with_catalog(text, &catalog).unwrap();
        assert!(saved_dependencies(&mut parsed).names.is_empty(), "{text}");
    }
}

#[test]
fn saved_dependencies_distinguish_results_and_names_in_one_tree() {
    let mut parsed = crate::parse::with_catalog(
        r#"sessions where query:project AND in:result:kept AND title:"result:ignored" | union (result:other) | intersect (result:other)"#,
        &Bindings::default().catalog(),
    ).unwrap();
    let dependencies = saved_dependencies(&mut parsed);
    assert_eq!(dependencies.names, [String::from("project")].into());
    assert_eq!(
        dependencies.results,
        ["kept", "other"].map(String::from).into()
    );
}

#[test]
fn a_saved_source_under_share_expands_in_the_group_input() {
    fn share(query: &mut Query) -> &mut Condition {
        let TransformKind::Aggregate { aggregates } = &mut query.transforms[1].kind else {
            panic!("expected aggregate")
        };
        let AggregateFunction::Share(share) = &mut aggregates[0].function else {
            panic!("expected share")
        };
        share
    }
    let options = bindings();
    let parse = |text| crate::parse::with_catalog(text, &options.catalog()).unwrap();
    let mut query = parse(r#"sessions | group by kind | agg share(cwd = "/wanted") as wanted"#);
    // Construct the nested condition directly so this checks expansion
    // independently of which conditions the grammar admits inside share.
    let nested = parse("sessions where id in (query:project)");
    let Source::Unit {
        condition: Some(condition),
        ..
    } = &nested.source
    else {
        panic!("expected condition")
    };
    *share(&mut query) = condition.clone();
    assert_eq!(
        saved_dependencies(&mut query).names,
        [String::from("project")].into()
    );

    let mut expanded = crate::compile::source::expand_ast(query, &options, None).unwrap();
    let ConditionKind::In { query, .. } = &share(&mut expanded).kind else {
        panic!("expected membership")
    };
    assert!(
        matches!(&query.source, Source::Unit { unit, condition: Some(_), .. } if unit == "sessions")
    );
}

#[test]
fn a_nested_saved_cycle_reports_the_outer_condition_and_chain() {
    let mut options = bindings();
    for (name, body) in [("project", "query:alias"), ("alias", "query:project")] {
        options.saved.get_mut(name).unwrap()[0].body = crate::SavedQueryBody::Available {
            syntax: body.into(),
            parsed: Default::default(),
        };
    }
    let text = "sessions where id in (query:project)";
    let error = crate::compile::source::expand(text, &options).unwrap_err();
    let QueryError::Invalid { message, position } = error else {
        panic!("expected a cycle refusal")
    };
    assert_eq!(&text[position..], "id in (query:project)");
    assert!(message.contains("project -> alias -> project"));
}

mod metadata;

#[test]
fn human_reference_spellings_bind_the_existing_stored_query_identity() {
    let catalog = crate::catalog::catalog(&[]);
    for (surface, stored) in [
        (
            "annotation:root@revision",
            "annotations where annotation:root@revision",
        ),
        (
            "annotations where about:annotation:root@revision",
            "annotations where about:annotation:root@revision",
        ),
        (
            "annotations where links_to:alternate:root@revision#2",
            "annotations where links_to:alternate:root@revision#2",
        ),
        (
            "annotations where reference:annotation:root@revision",
            "annotations where reference:annotation:root@revision",
        ),
        (
            "alternates where source:annotation:root@revision",
            "alternates where source:annotation:root@revision",
        ),
        (
            "deliveries where refs:annotation:root@revision",
            "deliveries where refs:annotation:root@revision",
        ),
        (
            "deliveries where left_out:annotation:root@revision",
            "deliveries where left_out:annotation:root@revision",
        ),
        (
            "feed where ref:annotation:root@revision",
            "feed where ref:annotation:root@revision",
        ),
    ] {
        let plan = prepare(surface, &Bindings::default()).unwrap();
        // Explicit canonical input bypasses the surface normalization being tested.
        let old = query_language::parse::parse(stored, &catalog).unwrap();
        let expected =
            query_language::identity::query_id(&old, &catalog, &BTreeMap::new()).unwrap();
        assert_eq!(plan.query_id(), expected, "{surface}");
        assert_eq!(
            stored_again(&plan).query_object().unwrap(),
            plan.query_object().unwrap()
        );
    }
    let plan = prepare(
        "annotations where root:alternate:opaque",
        &Bindings::default(),
    )
    .unwrap();
    // Opaque root IDs keep their bytes.
    let Source::Unit {
        condition:
            Some(Condition {
                kind:
                    ConditionKind::Match {
                        field,
                        value: Value::Scalar { text, .. },
                    },
                ..
            }),
        ..
    } = &plan.identity_query().source
    else {
        panic!("{:?}", plan.identity_query().source);
    };
    assert_eq!(
        (field.as_str(), text.as_str()),
        ("root", "alternate:opaque")
    );
}

#[test]
fn comparison_values_use_the_normalized_conditions_binding() {
    prepare(
        "tool_calls where action:* NOT (exit_code != 0) AND at < 2026-10-01",
        &Bindings::default(),
    )
    .unwrap();
    let error = prepare(
        "tool_calls where exit_code != invalid",
        &Bindings::default(),
    )
    .unwrap_err();
    let QueryError::Language { error, .. } = error else {
        panic!("expected the shared parser's numeric refusal, got {error:?}");
    };
    assert_eq!(error.kind, query_language::ErrorKind::BadValue);
    assert_eq!(
        error.message,
        "`invalid` is not a Number value for `exit_code`"
    );
}

#[test]
fn a_malformed_session_reference_is_refused() {
    let text = "annotations where   about:\"session:\"";
    let error = prepare(text, &Bindings::default()).unwrap_err();
    let QueryError::BadValue {
        field,
        value,
        position,
        ..
    } = error
    else {
        panic!("expected a refused reference value, got {error:?}");
    };
    assert_eq!((field.as_str(), value.as_str()), ("about", "session:"));
    // The refusal points at the condition holding the value.
    assert_eq!(&text[position..], "about:\"session:\"");
    // Text with no kind, or an unknown kind, is left for the field to compare.
    for value in ["plain", "unknown-kind:value"] {
        prepare(
            &format!("annotations where about:\"{value}\""),
            &Bindings::default(),
        )
        .unwrap();
    }
}

#[test]
fn annotation_history_roots_bind_natural_references_to_the_stored_family_identity() {
    let bare = prepare(
        "annotations where root:first withdrawn:*",
        &Bindings::default(),
    )
    .unwrap();
    for text in [
        "annotations where root:annotation:first withdrawn:*",
        "annotations where root:annotation:first@revision withdrawn:*",
    ] {
        let reference = prepare(text, &Bindings::default()).unwrap();
        assert_eq!(reference.query_id(), bare.query_id(), "{text}");
    }
    for root in ["session:claude-code:first", "alternate:opaque"] {
        let opaque = prepare(
            &format!("annotations where root:{root}"),
            &Bindings::default(),
        )
        .unwrap();
        assert!(
            serde_json::to_string(opaque.identity_query())
                .unwrap()
                .contains(root),
            "opaque roots keep their bytes: {root}"
        );
    }
}

/// `bindings` as a request loads it, with none of its saved texts read yet. A
/// name and the identity it stands for hold one text.
fn unread(bindings: &Bindings) -> Bindings {
    let mut bindings = bindings.clone();
    let mut texts = BTreeMap::new();
    for definition in bindings.saved.values_mut().flatten() {
        if let crate::SavedQueryBody::Available { parsed, .. } = &mut definition.body {
            *parsed = Arc::clone(texts.entry(definition.hash.to_string()).or_default());
        }
    }
    bindings
}

/// How often preparing and binding a query parses, binds and formats it. A
/// query is parsed once, and so is each saved query it is composed of: the
/// count follows how many different definitions are named, not how often, how
/// deep, under which name, or for how many rows. Binding is before and after
/// the values are resolved, once more where a saved source is spliced in.
/// A stored query is its text, so running it again costs what an ordinary one
/// does.
#[test]
fn preparing_a_query_reads_it_this_often() {
    use crate::reads::counted;
    let clock = crate::time::Clock::new(
        jiff::Timestamp::from_millisecond(1_790_000_000_000).unwrap(),
        crate::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::constant(4, 0, 0, 0),
        )
        .unwrap(),
    );
    let mut bindings = bindings();
    // Each definition names the one before it twice: written out, the last
    // one repeats the first 64 times.
    for level in 1..=6 {
        let inner = match level {
            1 => "project".to_owned(),
            _ => format!("twice-{}", level - 1),
        };
        let text = format!("sessions where (query:{inner} OR origin:codex) query:{inner}");
        let plan = prepare(&text, &bindings).unwrap();
        let name = format!("twice-{level}");
        bindings.add_saved(&name, &plan, &name, &name).unwrap();
    }
    for (text, definitions) in [
        ("sessions where repo:morrow origin:codex", 0),
        ("query:project | group by origin", 1),
        ("sessions where query:project origin:codex", 1),
        (
            "sessions where (query:project OR origin:codex) query:project",
            1,
        ),
        (
            "sessions where (query:alias OR origin:codex) query:project",
            1,
        ),
        ("sessions where query:twice-1 query:project", 2),
        ("sessions where query:twice-6", 7),
        (
            "sessions where query:twice-6 query:twice-3 query:project",
            7,
        ),
    ] {
        for page_size in [1, 500] {
            let bindings = unread(&bindings);
            let options = crate::Options {
                page_size: Some(page_size),
                ..crate::Options::fixture(clock.clone(), vec!["codex".into()])
            };
            let (_, reads) = counted(|| prepare(text, &bindings).unwrap().bound(&options).unwrap());
            assert_eq!(reads.parses, 1 + definitions, "{text}: {reads:?}");
            // Two binds for the query and for each definition, two for the
            // spliced query, whose text is written once; the execution writes
            // its own twice. Upper bounds let preparation get cheaper without
            // changing this test.
            assert!(
                reads.binds <= 2 * (1 + definitions) + 2 && reads.formats <= 3,
                "{text}: {reads:?}"
            );
        }
    }
    let objects = prepare("sessions where repo:morrow origin:codex", &bindings)
        .unwrap()
        .query_objects()
        .unwrap();
    let (_, reads) = counted(|| rerun(&objects, BTreeMap::new()).unwrap());
    assert!(
        reads.parses == 1 && reads.binds <= 2 && reads.formats == 0,
        "re-run: {reads:?}"
    );
}

/// Conditions straight after a saved source belong to that source, also when
/// its stored text has to group them.
#[test]
fn conditions_on_a_saved_source_are_stored_and_run_again() {
    for conditions in [
        "origin:codex",
        "origin:codex title:parser",
        "(origin:codex OR title:parser)",
    ] {
        let text = format!("query:project() {conditions}");
        let plan = prepare(&text, &bindings()).unwrap();
        assert_eq!(stored_again(&plan).query_id(), plan.query_id(), "{text}");
    }
}

#[test]
fn deep_normal_form_on_small_stack() {
    let bindings = Bindings::default();
    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(move || {
            let text = format!("sessions where {}origin:codex", "NOT ".repeat(1000));
            let plan = prepare(&text, &bindings).unwrap();
            let objects = plan.query_objects().unwrap();
            assert_eq!(objects, objects.clone());
            assert_eq!(stored_again(&plan).query_id(), plan.query_id());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn a_saved_unquoted_star_reports_the_authored_correction() {
    let mut options = bindings();
    let text = "sessions where repo:morr*";
    options.saved.get_mut("project").unwrap()[0].body = crate::SavedQueryBody::Available {
        syntax: text.into(),
        parsed: Default::default(),
    };
    let error = prepare("query:project", &options).unwrap_err();
    assert_eq!(error.suggestion(), Some(r#"sessions where repo ^ "morr""#));
    prepare(error.suggestion().unwrap(), &options).unwrap();
    assert_eq!(options.saved["project"][0].executable_text().unwrap(), text);
}
