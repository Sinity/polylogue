//! Compiler tests: the SQL a query produces, checked by its shape here and by running it in the daemon tests.

use super::*;
use crate::fixture::writer::{WriterArchive, message_in, result_block, shell_block};
use polylogue_model::{Block, Message, Role, Session, SessionId, SessionKind, ToolOutcome};

/// A session (full ID) with its own facts left empty.
fn session_of(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

/// The assistant message `id` making one successful shell call per
/// command, with call IDs `<id>-<n>`, and the message answering them.
fn shell_turn(session: &str, id: &str, commands: &[&str]) -> Vec<Message> {
    let call = message_in(
        session,
        id,
        Role::Assistant,
        1_000,
        commands
            .iter()
            .enumerate()
            .map(|(n, command)| shell_block(&format!("{id}-{n}"), command))
            .collect(),
    );
    let results = message_in(
        session,
        &format!("{id}-results"),
        Role::User,
        1_001,
        (0..commands.len())
            .map(|n| result_block(&format!("{id}-{n}"), ToolOutcome::Ok, "ok"))
            .collect(),
    );
    vec![call, results]
}

/// A person's prompt in `session` at `at`.
fn prompt_in(session: &str, id: &str, at: i64) -> Message {
    message_in(
        session,
        id,
        Role::User,
        at,
        vec![Block::Text {
            text: "a prompt".into(),
        }],
    )
}

/// An archive of `sessions`, each written through the real writer.
fn written(sessions: Vec<(Session, Vec<Message>)>) -> WriterArchive {
    let mut archive = WriterArchive::new();
    for (session, messages) in sessions {
        archive.write_session(session, messages);
    }
    archive
}

/// A hook event of `session` (full ID): `kind` without its `hook_` prefix.
fn hook_event(session: &str, kind: &str, at: i64) -> polylogue_model::Event {
    polylogue_model::Event {
        session: Some(SessionId::parse(session).unwrap()),
        kind: format!("{}{kind}", polylogue_model::live::HOOK_PREFIX),
        at: polylogue_model::Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        after: None,
        range: None,
        data: serde_json::json!({}),
    }
}

fn opts(saved: &[(&str, &str)]) -> Options {
    Options {
        saved: saved_bindings(saved),
        // 1_790_000_000_000 milliseconds, as `tests/extension_units.rs` `NOW`.
        ..crate::fixture::options::query_options(
            "2026-09-21T14:13:20Z",
            "Europe/Warsaw",
            4,
            &["claude-code", "codex"],
        )
    }
}

// Invalid/cyclic definitions deliberately carry a mismatched declared identity;
// valid definitions below are saved through the production Plan factory.
fn saved_bindings(
    definitions: &[(&str, &str)],
) -> std::collections::BTreeMap<String, Vec<SavedQuery>> {
    let mut bindings = polylogue_query::Bindings::default();
    for (name, text) in definitions {
        bindings.saved.insert(
            (*name).into(),
            vec![SavedQuery {
                text: (*text).into(),
                revision: format!("{name}-revision"),
                root: format!("{name}-first"),
                hash: query_language::identity::QueryId([0; 32]),
                denominator: None,
                conflicts: vec![],
                body: polylogue_query::SavedQueryBody::Available {
                    object: None,
                    syntax: (*text).into(),
                },
            }],
        );
    }
    for _ in 0..definitions.len() {
        for (name, text) in definitions {
            if let Ok(plan) = polylogue_query::plan::prepare(text, &bindings, |_| Ok(())) {
                bindings.saved.remove(*name);
                bindings
                    .add_saved(
                        name,
                        &plan,
                        &format!("{name}-revision"),
                        &format!("{name}-first"),
                    )
                    .unwrap();
            }
        }
    }
    bindings.saved
}

/// Every statement the answer reads, for a test of what the lowering
/// reads at all.
pub(super) fn statements(program: &Program) -> String {
    serde_json::to_string(&program.statements).unwrap()
}

fn c(text: &str) -> Program {
    compile(text, &opts(&[])).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn compile_err(text: &str) -> String {
    compile(text, &opts(&[])).unwrap_err().to_string()
}

fn same(a: &str, b: &str, o: &Options) {
    let (pa, pb) = (compile(a, o).unwrap(), compile(b, o).unwrap());
    assert_eq!(pa.unit, pb.unit, "{a} / {b}");
    // The saved condition keeps its own parentheses; the meaning is equal.
    let strip_parens = |s: &str| s.replace(['(', ')'], "");
    assert_eq!(
        strip_parens(&statements(&pa)),
        strip_parens(&statements(&pb)),
        "{a} / {b}"
    );
    assert_eq!(pa.params, pb.params, "{a} / {b}");
}

/// A saved query selects the same rows used inline or by name.
#[test]
fn a_saved_query_selects_what_it_says_inline_or_by_name() {
    let o = opts(&[
        ("failing", "tool_calls where outcome:error"),
        ("morrow", "tag:project:morrow"),
        ("by-action", "tool_calls | group by action | count"),
    ]);
    // As the source, narrowed by the rest: its text, and its membership with
    // the defaults it bound, so the rest only narrows it (docs/query.md#defaults).
    same(
        "query:failing session.repo:morrow",
        "tool_calls where (outcome:error) query:failing session.repo:morrow",
        &o,
    );
    // As a condition over the same unit.
    // (A condition on a default's field, such as `action:`, would narrow the
    // saved relation instead of lifting its default; see
    // tests::defaults::saved_query_hidden_condition_cannot_widen.)
    same(
        "tool_calls where query:failing tool:Bash",
        "tool_calls where (outcome:error) tool:Bash",
        &o,
    );
    same("query:morrow", "sessions where (tag:project:morrow)", &o);
    // A shaped result is read, then further staged.
    same(
        "query:by-action | limit 2",
        "tool_calls | group by action | count | limit 2",
        &o,
    );
}

#[test]
fn a_saved_query_that_cannot_stand_there_is_refused() {
    let o = opts(&[
        ("failing", "tool_calls where outcome:error"),
        ("by-action", "tool_calls | group by action | count"),
        ("loop", "sessions where query:loop"),
    ]);
    for bad in [
        "tool_calls where query:by-action",
        "messages where query:failing",
        "query:by-action outcome:error",
        "query:nope",
        "query:loop",
    ] {
        assert!(compile(bad, &o).is_err(), "{bad}");
    }
}

#[test]
fn sort_takes_tie_breaking_keys() {
    let now = opts(&[]).clock.now.as_millisecond();
    let mut fixture = WriterArchive::new();
    for (id, elapsed, wait) in [
        ("claude-code:d", 3000, None),
        ("claude-code:c", 2000, Some("permission_request")),
        ("claude-code:b", 1000, None),
        ("claude-code:a", 1000, None),
    ] {
        fixture.write_session(
            session_of(id),
            vec![prompt_in(id, &format!("{id}-prompt"), now - elapsed - 1)],
        );
        // The session's hooks: its turn stopped, and it may then wait.
        let mut events = vec![hook_event(id, "stop", now - elapsed)];
        events.extend(wait.map(|kind| hook_event(id, kind, now - elapsed + 1)));
        fixture.write_output(
            &format!("hooks-{id}"),
            "hook-spool",
            &format!("/hooks/{id}"),
            polylogue_model::Output {
                events,
                ..Default::default()
            },
            1,
        );
    }
    let program = c("sessions | sort by live_rank, last_event_at desc | fields id");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    for row in &mut rows {
        crate::query::execute::present(&program, row).unwrap();
    }
    let ids: Vec<_> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        [
            "claude-code:c",
            "claude-code:a",
            "claude-code:b",
            "claude-code:d"
        ]
    );
    drop(reader);
    let undated = "claude-code:undated";
    fixture.write_session(
        session_of(undated),
        vec![prompt_in(undated, "claude-code:undated-prompt", now)],
    );
    let reader = pool.reader().unwrap();
    let fast = "sessions | sort by last_event_at desc";
    let oracle = "sessions | sort by last_event_at desc, id";
    let options = Options {
        fields: vec!["id".into()],
        page_size: Some(1),
        ..opts(&[])
    };
    let program = compile(fast, &options).unwrap();
    assert!(matches!(program.statements, Statements::Keyed(_)));
    let mut after = None;
    for expected in [
        "claude-code:a",
        "claude-code:b",
        "claude-code:c",
        "claude-code:d",
        undated,
    ] {
        let page = reader.query_page(&program, after.as_deref()).unwrap();
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0]["id"], expected);
        after = Some(
            program
                .order
                .iter()
                .map(|key| page.rows[0][&key.column].clone())
                .collect::<Vec<_>>(),
        );
    }
    assert!(
        reader
            .query_page(&program, after.as_deref())
            .unwrap()
            .rows
            .is_empty()
    );
    let ids = |query| {
        reader
            .query_rows(&compile(query, &options).unwrap())
            .unwrap()
            .into_iter()
            .map(|row| row["id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(fast), ids(oracle));
    c("sessions | group by repo | sort by count, repo");
}

#[test]
fn measure_ends_a_session_query() {
    let p = c("repo:polylogue | measure usage");
    let m = p.measure.expect("measure");
    assert_eq!(m.what, "usage");
    assert!(!m.everything);
    assert!(
        c("sessions | measure daily:tokens")
            .measure
            .unwrap()
            .everything
    );
    assert!(compile_err("messages | measure usage").contains("session query"));
    assert!(compile_err("sessions | measure usage | sort by cost").contains("last transform"));
}

#[test]
fn fields_choose_the_columns() {
    let p = compile(
        "sessions",
        &Options {
            fields: vec!["id".into(), "cost".into(), "repo".into()],
            ..opts(&[])
        },
    )
    .unwrap();
    let names: Vec<&str> = p.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["id", "cost", "repo"]);
}

#[test]
fn changes_continue_from_a_feed_position() {
    let p = c("feed where after:generation:12:9:3:1");
    let sql = statements(&p);
    // Annotations follow the authored.db commit, removals and sessions the index.
    assert!(sql.contains(".seq > 3) OR ("), "{sql}");
    assert!(sql.contains(".seq > 12) OR"), "{sql}");
    assert!(sql.contains(".changed > 12 OR"), "{sql}");
    assert!(
        compile_err("feed where after:generation:12:3")
            .contains("INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES")
    );
}

#[test]
fn deliveries_take_their_outcome_from_the_latest_event() {
    let p = c("deliveries where sender:notice | sort by at desc");
    let sql = statements(&p);
    // The outcome is the latest event's, not a column of the delivery.
    assert!(
        sql.contains("SELECT e.outcome FROM authored.delivery_event e"),
        "{sql}"
    );
}

#[test]
fn every_stored_value_can_be_queried() {
    use polylogue_model::{
        BlockKind, LINK_KIND_NAMES, LINK_REASON_NAMES, LinkKind, PromptKind, Role, SessionKind,
    };
    let closed: &[(&str, &[&str])] = &[
        ("sessions where kind:", SessionKind::NAMES),
        ("messages where role:", Role::NAMES),
        ("messages where prompt_kind:", PromptKind::NAMES),
        ("blocks where kind:", BlockKind::NAMES),
        ("session_links where kind:", LINK_KIND_NAMES),
        ("session_links where reason:", LINK_REASON_NAMES),
    ];
    for (query, names) in closed {
        for name in *names {
            let program = c(&format!("{query}{name}"));
            assert!(
                program.params.contains(&Param::Text((*name).into())),
                "{query}{name} does not bind its value"
            );
        }
        let (unit, field) = query.trim_end_matches(':').split_once(" where ").unwrap();
        let unit = crate::query::ast::Unit::from_name(unit).unwrap();
        let offered = crate::query::fields::lookup(unit, field)
            .unwrap()
            .declaration()
            .values
            .unwrap();
        assert_eq!(offered, *names, "{query}");
    }
    for k in LinkKind::ALL {
        c(&format!("sessions where link:{}", k.as_str()));
    }
    c("sessions where link:fork");
    c("sessions where link:resume");
    let refusal = compile("sessions where kind:chat", &opts(&[])).unwrap_err();
    assert_eq!(refusal.kind(), polylogue_model::Code::BadValue);
    for known in ["chat", "sessions", "main"] {
        assert!(refusal.to_string().contains(known), "{refusal}");
    }
    c("sessions where link:reference");
}

#[test]
fn change_selections_are_output_arrays_not_scalar_operands() {
    for text in [
        "feed where sessions:x",
        "feed where messages > 0",
        "feed | sort by sessions",
        "feed | group by messages | count",
        "feed | agg sum(messages)",
    ] {
        assert!(compile_err(text).contains("selection array"), "{text}");
    }
}

mod documents;

fn not_built_what(text: &str) -> String {
    match compile(text, &opts(&[])) {
        Err(QueryError::NotBuilt { what }) => what,
        other => panic!("{text}: expected not_built, got {other:?}"),
    }
}

/// A query that starts with the bare name of a unit the build lacks asks
/// for that unit, on every surface; quoted, the word is searched for
/// (docs/interfaces.md, the selection word).
#[test]
fn a_bare_unbuilt_unit_name_is_refused_and_a_quoted_one_searched() {
    for (text, unit) in [
        ("pages", "pages"),
        ("  prices", "prices"),
        ("commits since:1d", "commits"),
        ("attachments | count", "attachments"),
    ] {
        match compile(text, &opts(&[])) {
            Err(QueryError::UnbuiltUnit { unit: refused, .. }) => assert_eq!(refused, unit),
            other => panic!("{text}: expected the unbuilt unit, got {other:?}"),
        }
    }
    let error = compile("pages", &opts(&[])).unwrap_err();
    assert_eq!(error.kind(), polylogue_model::Code::NotBuilt);
    assert!(error.to_string().contains("quote it: \"pages\""), "{error}");
    for text in [
        "\"pages\"",
        "sessions where \"pages\"",
        "pagination",
        "since:1d pages",
    ] {
        compile(text, &opts(&[])).unwrap_or_else(|error| panic!("{text}: {error}"));
    }
}

#[test]
fn a_unit_without_a_producer_is_an_unknown_unit() {
    // docs/query.md marks these units not built; the catalog has only the
    // units the build produces, so each is the ordinary unknown-unit error.
    // (A bare leading word before `|` is a search of sessions, so the unit
    // is named with `where`.)
    for (text, unit) in [
        ("pastes where hash:abc", "pastes"),
        ("attachments where supplied_by:model", "attachments"),
    ] {
        let error = compile(text, &opts(&[])).unwrap_err();
        assert!(
            !matches!(error, QueryError::NotBuilt { .. }),
            "{text}: {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains(&format!("`{unit}` is not a unit")),
            "{text}: {error}"
        );
    }
    // A misspelt built unit is corrected from the units that exist.
    let error = compile("sesions", &opts(&[])).unwrap_err();
    assert_eq!(error.suggestion(), Some("sessions"));
}

#[test]
fn a_run_outcome_is_ok_or_error() {
    for state in ["OK", "Error"] {
        assert!(compile(&format!("runs where outcome:{state}"), &opts(&[])).is_ok());
    }
    assert!(compile_err("runs where outcome:pending").contains("ok, error"));
    assert!(compile_err("runs where outcome:okay").contains("ok, error"));
}

#[test]
fn a_session_outcome_accepts_the_note_values_and_absence() {
    for state in ["solved", "partial", "abandoned", "none"] {
        let query = format!("sessions where outcome:{state}");
        assert!(compile(&query, &opts(&[])).is_ok(), "{query}");
    }
    assert!(
        compile_err("sessions where outcome:pending").contains("solved, partial, abandoned, none")
    );
}

#[test]
fn in_result_answers_not_built() {
    for text in [
        "sessions where in:result:abc",
        "messages where in:result:abc role:user",
    ] {
        assert!(not_built_what(text).contains("in:result"), "{text}");
    }
}

#[test]
fn similar_to_a_reference_answers_not_built() {
    let mut options = opts(&[]);
    options.embeddings = true;
    for text in [
        "similar:session:claude-code:abc",
        "similar:claude-code:abc",
        "messages where similar:message:codex:m1",
    ] {
        assert!(
            matches!(compile(text, &options), Err(QueryError::NotBuilt { .. })),
            "{text}"
        );
    }
    compile("similar:dates", &options).unwrap();
    compile("similar:\"timeout: retry later\"", &options).unwrap();
}

#[test]
fn column_references_follow_shown_fields() {
    let kinds = |program: Program| {
        program
            .columns
            .into_iter()
            .map(|c| (c.name, c.reference))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    assert_eq!(kinds(c("sessions"))["id"], Some(ColumnReference::Session));
    assert_eq!(kinds(c("documents"))["id"], Some(ColumnReference::Document));
    assert_eq!(kinds(c("messages"))["id"], Some(ColumnReference::Message));
    assert_eq!(
        kinds(c("messages"))["session"],
        Some(ColumnReference::Session)
    );
    let annotations = kinds(c("annotations"));
    assert_eq!(annotations["id"], None);
    assert_eq!(annotations["root"], None);
    assert_eq!(annotations["reference"], Some(ColumnReference::Annotation));
    let mut options = opts(&[]);
    options.fields = vec!["id".into(), "root".into(), "reference".into()];
    assert_eq!(
        kinds(compile("annotations", &options).unwrap()),
        std::collections::BTreeMap::from([
            ("id".into(), None),
            ("root".into(), None),
            ("reference".into(), Some(ColumnReference::Annotation)),
        ])
    );
    options.fields = vec!["id".into(), "session.id".into(), "session.title".into()];
    let projected = kinds(compile("messages", &options).unwrap());
    assert_eq!(projected["id"], Some(ColumnReference::Message));
    assert_eq!(projected["session_id"], Some(ColumnReference::Session));
    assert_eq!(projected["session_title"], None);
    for (query, field, reference) in [
        ("sessions | group by id", "id", ColumnReference::Session),
        ("documents | group by id", "id", ColumnReference::Document),
        ("sessions | agg min(id)", "min_id", ColumnReference::Session),
    ] {
        let program = c(query);
        assert_eq!(kinds(program.clone())[field], Some(reference), "{query}");
        assert!(
            matches!(program.row_kind, RowKind::Group { .. } | RowKind::Summary),
            "{query}"
        );
    }
}

#[test]
fn kept_rows_preserve_only_recorded_reference_metadata() {
    let mut options = opts(&[]);
    options.saved_results.insert(
        "docs".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "documents".into(),
            columns: c("documents").columns,
            match_columns: vec![],
        },
    );
    assert_eq!(
        compile("result:docs | sort by title", &options)
            .unwrap()
            .columns[0]
            .reference,
        Some(ColumnReference::Document)
    );
    let grouped = compile("result:docs | group by id", &options).unwrap();
    assert_eq!(
        grouped.columns[0].reference,
        Some(ColumnReference::Document)
    );
    assert!(matches!(grouped.row_kind, RowKind::Group { .. }));
    let fields = [("name", "id"), ("kind", "text")].into_iter();
    let without_reference: Column =
        serde::Deserialize::deserialize(serde::de::value::MapDeserializer::<
            _,
            serde::de::value::Error,
        >::new(fields))
        .unwrap();
    options.saved_results.insert(
        "plain".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: vec![without_reference],
            match_columns: vec![],
        },
    );
    assert_eq!(
        compile("result:plain", &options).unwrap().columns[0].reference,
        None
    );
    options.saved_results.insert(
        "group".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: c("sessions | group by id").columns,
            match_columns: vec![],
        },
    );
    assert_eq!(
        compile("result:group", &options).unwrap().columns[0].reference,
        Some(ColumnReference::Session)
    );
}

#[test]
fn near_builds_only_when_an_answer_needs_ranking() {
    for embeddings in [false, true] {
        let mut options = opts(&[]);
        options.embeddings = embeddings;
        for text in [
            "similar:dates | count",
            "similar:dates | group by origin",
            "similar:dates | agg sum(cost)",
            "similar:dates | measure activity",
            "similar:dates | messages",
            "similar:dates | sort by started | limit 1 | count",
        ] {
            let program = compile(text, &options).unwrap();
            assert!(program.near.is_none(), "{text}");
            assert!(program.incomplete.is_empty(), "{text}");
            assert!(!statements(&program).contains("pl_similarity"), "{text}");
        }
        for text in [
            "similar:dates",
            "similar:dates | limit 1 | count",
            "similar:dates | limit 1 | measure sessions",
            "similar:dates | limit 1 | messages",
            "similar:dates | union (origin:codex)",
            "similar:dates | group by origin | first 1 | count",
        ] {
            let program = compile(text, &options).unwrap();
            assert!(program.near.is_some(), "{text}");
            assert!(program.incomplete.is_empty(), "{text}");
        }
        for text in [
            "sessions | where similar:dates",
            "sessions | messages where similar:dates",
            "similar:dates similar:times",
            "sessions where NOT similar:dates",
        ] {
            assert!(compile(text, &options).is_err(), "{text}");
        }
        if embeddings {
            assert!(compile("similar:dates | union (similar:times)", &options).is_err());
        } else {
            let counted =
                compile("similar:dates | union (origin:codex) | count", &options).unwrap();
            assert!(counted.incomplete.is_empty());
        }
    }
    let text = "sessions | messages where similar:dates";
    let QueryError::Invalid { position, .. } = compile(text, &opts(&[])).unwrap_err() else {
        panic!("expected invalid query")
    };
    assert_eq!(position, text.find("similar:").unwrap());
}

#[test]
fn explicit_identity_equality_keeps_case_and_does_not_expand_a_prefix() {
    let exact = c("annotations where root = \"Root:Case\" current:true");
    assert!(exact.params.contains(&Param::Text("Root:Case".into())));
    assert!(!statements(&exact).contains("root LIKE"));
    let prefix = c("annotations where root:Root");
    assert!(statements(&prefix).contains("root LIKE"));
}

#[test]
fn kept_references_use_query_literals_without_splitting_their_ids() {
    let mut options = opts(&[]);
    let id = "source:λ | \"reader\".matches";
    let columns = c("sessions").columns;
    options.saved_results.insert(
        id.into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: columns.clone(),
            match_columns: vec![],
        },
    );
    let reference = r#"result:"source:λ | \"reader\".matches""#;
    let program = compile(&format!("{reference} | sort by id"), &options).unwrap();
    assert!(
        program
            .params
            .iter()
            .any(|p| matches!(p,Param::Text(value) if value==id))
    );
    assert!(statements(&program).contains("j.part='rows'"));
    assert!(!statements(&program).contains("j.part='matches'"));
    assert!(matches!(
        compile(&format!("{reference} title:other"), &options),
        Err(QueryError::Invalid { .. })
    ));
    options.saved_results.insert(
        "simple".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: columns.clone(),
            match_columns: columns,
        },
    );
    assert!(
        statements(&compile("result:simple.matches | count", &options).unwrap())
            .contains("j.part='matches'")
    );
}

#[test]
fn saved_query_parameters_bind_typed_time_bounds() {
    let options = opts(&[("window", "sessions where since:$lower until:$upper")]);
    same(
        "query:window(lower=2026-10-24,upper=2026-10-25)",
        "sessions where since:2026-10-24 until:2026-10-25",
        &options,
    );
}

#[test]
fn nested_saved_condition_uses_its_own_source_coordinates() {
    let options = opts(&[(
        "long",
        "sessions where id in (sessions where title:\"a long synthetic title that extends beyond the calling saved query reference\" repo:morrow | group by id)",
    )]);
    compile("sessions where query:long", &options).unwrap();
}

#[test]
fn saved_kept_source_records_its_resolved_definition() {
    let mut options = opts(&[]);
    options.saved_results.insert(
        "example".into(),
        SavedResultSource {
            output_metadata: Default::default(),
            shape: None,
            row_identity: false,
            unit: "sessions".into(),
            columns: c("sessions").columns,
            match_columns: vec![],
        },
    );
    let mut bindings = options.bindings();
    let plan = polylogue_query::plan::prepare("result:example", &bindings, |_| Ok(())).unwrap();
    bindings
        .add_saved("kept", &plan, "kept-revision", "kept-first")
        .unwrap();
    options.saved = bindings.saved;
    let program = compile("query:kept | sort by id", &options).unwrap();
    assert_eq!(
        program.definitions,
        [Definition {
            name: "kept".into(),
            revision: "kept-revision".into()
        }]
    );
}

#[test]
fn omitted_nested_source_inherits_the_bound_tool_call_unit() {
    same(
        "tool_calls where command in (outcome:error | group by command)",
        "tool_calls where command in (tool_calls where outcome:error | group by command)",
        &opts(&[]),
    );
}

#[test]
fn source_schema_shows_tables_and_only_shaped_columns() {
    let options = opts(&[]);
    let (produced, relation) = options
        .bindings()
        .output_metadata("tool_calls where outcome:$status")
        .unwrap();
    assert_eq!(relation.unit.as_deref(), Some("tool_calls"));
    assert!(
        !produced
            .fields
            .iter()
            .any(|field| field.name == "session.repo")
    );
    assert!(
        relation
            .fields
            .iter()
            .any(|field| field.name == "session.repo")
    );
    let grouped = options
        .output_schema("tool_calls | group by action | count")
        .unwrap();
    assert_eq!(
        grouped
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["action", "count"]
    );
    assert!(grouped.main_time.is_none());
}

#[test]
fn definition_metadata_uses_binding_visitor_and_preserves_quoted_dollars() {
    let text = "tool_calls where tool:$tool AND session.repo:$repo AND command:\"$literal\" | where outcome:$status";
    let options = opts(&[("activity", text)]);
    assert_eq!(
        options.definition_parameters(text).unwrap(),
        ["tool", "repo", "status"]
    );
    let program = compile(
        "query:activity(tool=Bash,repo=morrow,status=error)",
        &options,
    )
    .unwrap();
    assert!(
        program
            .params
            .iter()
            .any(|parameter| matches!(parameter, Param::Text(value) if value.contains("$literal")))
    );
}

mod metadata;

mod defaults;
mod numeric;

mod snippets;

mod titles;

mod references;

mod relations;

mod slots;

mod combine;

mod keyset_pages;

mod stage_filters;

mod extension_units;

#[test]
fn explicit_reference_metadata_shadows_match_sources() {
    for query in [
        "sessions | join (sessions | fields text(id) as id) on id = id | fields match.id",
        "sessions | join (sessions | fields text(id) as id) on id = id | fields match.id as id | fields id",
        "sessions | fields text(id) as id | fields id",
    ] {
        let program = c(query);
        assert_eq!(program.columns.len(), 1, "{query}");
        assert_eq!(program.columns[0].kind, ColKind::Text, "{query}");
        assert_eq!(program.columns[0].reference, None, "{query}");
    }
    let joined = c("sessions | join (sessions | fields id) on id = id | fields match.id");
    assert_eq!(joined.columns[0].reference, Some(ColumnReference::Session));
}

#[test]
fn pull_request_filter_forms() {
    let repo = |name: &str| Some(name.to_owned());
    for (text, expected) in [
        ("42", Some((None, 42))),
        ("o/n#42", Some((repo("o/n"), 42))),
        ("https://github.com/o/n/pull/42", Some((repo("o/n"), 42))),
        (
            "https://github.com/o/n/pull/42/files",
            Some((repo("o/n"), 42)),
        ),
        (
            "https://github.com/o/n/pull/42#discussion_r1",
            Some((repo("o/n"), 42)),
        ),
        ("o/n#abc", None),
        ("https://github.com/o/n/issues/42", None),
    ] {
        assert_eq!(custom_fields::parse_pr(text), expected, "{text}");
    }
}

#[test]
fn a_random_seed_that_is_not_a_number_is_a_bad_value() {
    let refusal = compile("sessions | sort by random(\"alpha\")", &opts(&[])).unwrap_err();
    assert_eq!(refusal.kind(), polylogue_model::Code::BadValue);
    assert!(refusal.to_string().contains("alpha"), "{refusal}");
}

/// A field a top-level comparison tests is shown beside the rows, but never
/// under an attached list's name: only a column the query asks for by that
/// name is refused (docs/query.md, attached rows).
#[test]
fn a_tested_field_never_takes_an_attached_lists_name() {
    let names = |program: &Program| -> Vec<String> {
        program
            .columns
            .iter()
            .map(|column| column.name.clone())
            .collect()
    };
    assert!(names(&c("sessions where messages >= 0")).contains(&"messages".to_owned()));
    let attached = c(
        "sessions where kind:* ((origin:claude-code AND messages >= 0)) with messages(id)[role:assistant]",
    );
    assert!(!names(&attached).contains(&"messages".to_owned()));
    assert_eq!(
        attached
            .attach
            .iter()
            .map(|list| list.name.as_str())
            .collect::<Vec<_>>(),
        ["messages"]
    );
    assert!(
        compile_err("sessions with messages(id) | fields id, title as messages")
            .contains("has the name of the attached messages list")
    );
}

/// `fields` written with `+` on every name add to the unit's own columns,
/// each where the unit has the field: one request shows a session search
/// with message count and cost and still reads over another unit.
#[test]
fn added_fields_sit_beside_the_units_own_columns_where_it_has_them() {
    let names = |query: &str, fields: &[&str]| -> Vec<String> {
        let mut options = opts(&[]);
        options.fields = fields.iter().map(|field| (*field).to_owned()).collect();
        compile(query, &options)
            .unwrap_or_else(|error| panic!("{query} {fields:?}: {error}"))
            .columns
            .into_iter()
            .map(|column| column.name)
            .collect()
    };
    let own = names("sessions", &[]);
    let mut with_figures = own.clone();
    with_figures.extend(["messages".to_owned(), "cost".to_owned()]);
    assert_eq!(names("sessions", &["+messages", "+cost"]), with_figures);
    // A column the unit already shows is not shown twice.
    assert_eq!(names("sessions", &["+title"]), own);
    // Messages have a cost and no field `messages`: that one is left out.
    let messages = names("messages", &[]);
    let mut with_cost = messages.clone();
    with_cost.push("cost".to_owned());
    assert_eq!(names("messages", &["+messages", "+cost"]), with_cost);
    // An attached list keeps its name; the added column gives way to it.
    let mut attached = own.clone();
    attached.push("cost".to_owned());
    assert_eq!(
        names("sessions with messages(id)", &["+messages", "+cost"]),
        attached
    );
    // A list that both names and adds does not say which it means.
    let mut options = opts(&[]);
    options.fields = vec!["id".into(), "+cost".into()];
    let mixed = compile("sessions", &options).unwrap_err();
    assert!(mixed.to_string().contains("not both"), "{mixed}");
}
