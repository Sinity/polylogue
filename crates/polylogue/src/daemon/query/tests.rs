//! What the daemon adds around a query's answer: cursors and `next`, run
//! history, kept results, measures, `why` explanations and the answer
//! document, over the ingested Morrow archive and focused writer cases. What query texts mean is
//! tested in `language`, through the same handler.

use super::*;
use crate::test_daemon::archives::*;
use polylogue_model::{Block, LinkKind, Message, Role, Session, SessionKind, ToolAction};
use query_language::time::Clock;

/// Exercise the same resolution and Keep producer used by a Save step.
fn save_rows(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<Value, Failure> {
    let Accepted {
        retained,
        references,
    } = accept_selection(reader, &ask, None, SelectionUse::Capture(None))?;
    let retained = retained.unwrap();
    save_selected(
        reader,
        ask.text,
        &ask.context,
        &retained,
        references.as_deref(),
    )
}

fn ask(text: &str) -> QueryRequest<'_> {
    QueryRequest {
        text,
        cursor: None,
        page_size: None,
        why: false,
        session: None,
        context: fixture_context(OCT1 + 7 * DAY, "UTC", 0),
        embeddings: false,
        ranking_identity: None,
        near: None,
        fields: &[],
    }
}

fn run_q(w: &WriterArchive, a: QueryRequest<'_>) -> Result<Value, Failure> {
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    run(&r, a)
}

/// The answer document of a query, with the answer's typed outcome beside
/// it under `outcome` so one value carries both for comparison. The product
/// never puts the outcome in the document; [`document`] is the document alone.
fn run(r: &Reader<'_>, a: QueryRequest<'_>) -> Result<Value, Failure> {
    super::run(r, a).map(|answer| {
        let mut value = serde_json::to_value(&answer.value).unwrap();
        value["outcome"] = json!(match &answer.value {
            value if value.is_incomplete() => "incomplete",
            value if value.is_empty() => "empty",
            crate::protocol::query::Answer::Rows(_) => "rows",
            _ => "measure",
        });
        value
    })
}

/// The answer document of a query exactly as surfaces receive it.
fn document(w: &WriterArchive, text: &str) -> Value {
    let pool = w.reads().unwrap();
    let r = pool.reader().unwrap();
    let answer = super::run(&r, ask(text)).unwrap_or_else(|f| panic!("{text}: {}", f.message));
    serde_json::to_value(&answer.value).unwrap()
}

fn q(w: &WriterArchive, text: &str) -> Value {
    run_q(w, ask(text)).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

#[test]
fn accepted_keyed_rows_hydrate_after_their_prefix_becomes_ambiguous() {
    const FIRST: &str = "claude-code:7ea43111-0000-4000-8000-000000000001";
    const SECOND: &str = "claude-code:7ea43222-0000-4000-8000-000000000002";
    let mut archive = WriterArchive::new();
    let write = |archive: &mut WriterArchive, session: &str| {
        let message = crate::test_daemon::archives::message_in(
            session,
            &format!("{session}-message"),
            Role::User,
            OCT1,
            vec![Block::Text {
                text: "A prompt".into(),
            }],
        );
        archive.write(session, vec![message]);
    };
    write(&mut archive, FIRST);
    let text = "sessions where id:claude-code:7ea43";
    let fields = ["id".to_owned()];
    let mut ask = ask(text);
    ask.fields = &fields;
    let listed = run_q(&archive, ask.clone()).unwrap();
    assert_eq!(listed["rows"], json!([{ "id": FIRST }]));
    let Accepted {
        retained,
        references,
    } = {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        accept_selection(&reader, &ask, None, SelectionUse::Capture(None)).unwrap()
    };
    let mut retained = retained.unwrap();
    assert_eq!(retained.current_fields.as_deref(), Some(fields.as_slice()));
    assert_eq!(
        references
            .as_ref()
            .unwrap()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        [format!("session:{FIRST}")]
    );

    // Hydration owns only the accepted projection, even when the definition
    // can no longer be rerun under this compiler or the old prefix is ambiguous.
    retained
        .binding
        .replay
        .context
        .versions
        .insert("catalog".into(), "past-catalog".into());
    assert!(matches!(
        polylogue_query::plan::check_declarations(&retained.binding.replay),
        Err(polylogue_query::QueryError::StaleCursor { .. })
    ));
    write(&mut archive, SECOND);
    assert_eq!(
        run_q(&archive, ask.clone()).unwrap_err().code(),
        "ambiguous"
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let result = save_selected(
        &reader,
        text,
        &ask.context,
        &retained,
        references.as_deref(),
    )
    .unwrap();
    assert_eq!(result["rows"], json!([{ "id": FIRST }]));
    assert_eq!(result["identities"], json!([[FIRST]]));
}

#[test]
fn accepted_derived_rows_do_not_require_a_rerunnable_query() {
    let archive = morrow();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let text = "sessions | count";
    let mut ask = ask(text);
    ask.ranking_identity = Some("historical-ranking-owner".into());
    let displayed = run(&reader, ask.clone()).unwrap();
    let Accepted {
        retained,
        references,
    } = accept_selection(&reader, &ask, None, SelectionUse::Capture(None)).unwrap();
    let mut retained = retained.unwrap();
    retained
        .binding
        .replay
        .context
        .versions
        .insert("catalog".into(), "historical-catalog-edition".into());
    assert!(matches!(
        polylogue_query::plan::check_declarations(&retained.binding.replay),
        Err(polylogue_query::QueryError::StaleCursor { .. })
    ));
    let result = save_selected(
        &reader,
        text,
        &ask.context,
        &retained,
        references.as_deref(),
    )
    .unwrap();
    assert_eq!(result["rows"], displayed["rows"]);
    assert_eq!(result["columns"], displayed["columns"]);
}

/// A query that names no saved result reads none of their bodies: its SQLite
/// work is the same with 500 saved results stored as with none.
#[test]
fn unrelated_query_steps_flat_with_500_kept() {
    let w = morrow();
    let steps = |w: &WriterArchive, text: &str| {
        let limit = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default())
            .with_statement_costs();
        limit.scope(|| {
            let pool = w.reads().unwrap();
            let r = pool.reader().unwrap();
            run(&r, ask(text)).unwrap_or_else(|f| panic!("{text}: {}", f.message));
        });
        limit.statement_steps()
    };
    let saved_result = {
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        save_rows(&r, ask("messages")).unwrap().to_string()
    };
    w.keep_result("0199-named", "messages", &saved_result);
    let unrelated = "sessions where repo:morrow | count";
    let named = "result:0199-named | count";
    let (unrelated_before, named_before) = (steps(&w, unrelated), steps(&w, named));
    assert!(unrelated_before > 0);
    for index in 0..500 {
        w.keep_result(&format!("0199-other-{index:03}"), "messages", &saved_result);
    }
    assert_eq!(steps(&w, unrelated), unrelated_before);
    // A query naming one saved result reads that one alone.
    assert_eq!(steps(&w, named), named_before);
}

#[test]
fn picker_keeps_the_selected_occurrence_of_a_saved_projection() {
    let w = morrow();
    let text = "sessions | fields id, title | first 2";
    let mut body = {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        save_rows(&reader, ask(text)).unwrap()
    };
    let mut other = body["rows"][0].clone();
    other["title"] = json!("Third occurrence");
    let key = body["identities"][0].clone();
    body["rows"].as_array_mut().unwrap().push(other);
    body["identities"].as_array_mut().unwrap().push(key);
    w.keep_result("repeats", text, &body.to_string());
    let request = ask("result:repeats");
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let accepted = accept_selection(&reader, &request, None, SelectionUse::Pick(None)).unwrap();
    let targets = accepted.references.unwrap();
    assert_eq!(targets.len(), 3);
    assert_eq!(targets[0], targets[2]);
    let named = [targets[2].clone(), targets[0].clone()];
    let mut selection = accepted.retained.unwrap();
    assert!(selection.choose(&targets, &[2, 2], &named).is_none());
    selection.choose(&targets, &[2, 0], &named).unwrap();
    let kept = save_selected(
        &reader,
        request.text,
        &request.context,
        &selection,
        Some(&named),
    )
    .unwrap();
    assert_eq!(kept["rows"], json!([body["rows"][2], body["rows"][0]]));
    assert_eq!(
        kept["identities"],
        json!([body["identities"][2], body["identities"][0]])
    );
}

#[test]
fn accepted_occurrences_outlive_a_redefined_alias() {
    let w = morrow();
    language::save_definition(&w, "picked", "sessions | sort by id | first 2");
    let fields = ["id".to_owned(), "title".to_owned()];
    let mut request = ask("query:picked");
    request.fields = &fields;
    let (listed, targets, selection) = {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let listed = run(&reader, request.clone()).unwrap();
        let accepted = accept_selection(&reader, &request, None, SelectionUse::Pick(None)).unwrap();
        (
            listed,
            accepted.references.unwrap(),
            accepted.retained.unwrap(),
        )
    };
    assert_eq!(targets.len(), 2);
    language::save_definition(&w, "picked", "sessions | sort by id desc | first 1");
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let redefined = run(&reader, request.clone()).unwrap();
    assert_eq!(redefined["rows"].as_array().unwrap().len(), 1);
    assert_ne!(redefined["rows"][0], listed["rows"][0]);
    // Save reads the accepted addresses, not the alias's new rows.
    let kept = save_selected(
        &reader,
        request.text,
        &request.context,
        &selection,
        Some(&targets),
    )
    .unwrap();
    assert_eq!(kept["rows"], listed["rows"]);
}

#[test]
fn picker_retains_matches_for_selected_parents_in_mark_order() {
    let w = morrow();
    for text in [
        "sessions where exists tool_calls(action:shell AND outcome:error)",
        "sessions where exists tool_calls(action:shell)",
    ] {
        let request = ask(text);
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let accepted = accept_selection(&reader, &request, None, SelectionUse::Pick(None)).unwrap();
        let targets = accepted.references.unwrap();
        let mut selection = accepted.retained.unwrap();
        let before =
            save_selected(&reader, text, &request.context, &selection, Some(&targets)).unwrap();
        let last = targets.len() - 1;
        let named = &targets[last..];
        selection.choose(&targets, &[last], named).unwrap();
        let kept = save_selected(&reader, text, &request.context, &selection, Some(named)).unwrap();
        let expected: Vec<_> = before["matches"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["parent"] == named[0].to_string())
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(kept["matches"], json!(expected));
        assert_eq!(kept["match_columns"], before["match_columns"]);
        assert_eq!(
            kept["output_metadata"]["matches"],
            before["output_metadata"]["matches"]
        );
        assert_eq!(kept["rows"], json!([before["rows"][last]]));
    }
}

#[test]
fn kept_results_read_back_as_they_were_kept() {
    let w = morrow();
    let saved_result_of = |w: &WriterArchive, text: &str| {
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        save_rows(&r, ask(text)).unwrap()
    };
    let saved_result = saved_result_of(
        &w,
        "sessions where exists tool_calls(action:shell AND outcome:error)",
    );
    assert_eq!(ids(&saved_result), ["#4", "#2"]);
    assert!(
        saved_result["match_columns"].is_array(),
        "match rows kept too"
    );
    w.keep_result(
        "0199-kept",
        "sessions where exists tool_calls(action:shell AND outcome:error)",
        &saved_result.to_string(),
    );
    let v = q(&w, "result:0199-kept");
    assert_eq!(v["unit"], "sessions");
    assert_eq!(ids(&v), ["#4", "#2"]);
    let v = q(&w, "result:0199-kept | count");
    assert_eq!(v["rows"][0]["count"], 2);
    let empty = q(&w, "result:0199-kept | offset 2 | count");
    assert_eq!(empty["rows"][0]["count"], 0);
    let v = q(&w, "result:0199-kept.matches | agg count");
    assert_eq!(
        v["rows"][0]["count"].as_u64(),
        Some(saved_result["matches"].as_array().unwrap().len() as u64)
    );
    // Conditions do not narrow a saved result; stages do.
    let err = run_q(&w, ask("result:0199-kept repo:morrow")).unwrap_err();
    assert_eq!(err.code(), "invalid_query");
    let err = run_q(&w, ask("result:nope")).unwrap_err();
    assert_eq!(err.code(), "not_found");
    assert_eq!(err.message, "no saved result named nope");
}

/// The shared failure as every surface reports it, checked for its code and
/// byte position.
#[track_caller]
fn query_failure_detail(
    failure: &Failure,
    kind: query_language::ErrorKind,
    position: usize,
) -> Value {
    assert_eq!(failure.code(), kind.code());
    assert_eq!(
        failure.kind,
        crate::protocol::kind(
            polylogue_model::Code::from_name(kind.code()).expect("shared language failure code")
        )
    );
    assert_eq!(failure.position.as_ref().unwrap().offset, position);
    let mut detail = serde_json::to_value(&failure.error).unwrap();
    // The message carries the source line and caret below its first line.
    detail["message"] = failure.message.lines().next().unwrap_or_default().into();
    if let Some(suggestion) = crate::protocol::suggestion_text(failure) {
        detail["suggestion"] = suggestion.as_ref().into();
    }
    detail
}

#[track_caller]
fn assert_same_query(actual: &str, expected: &str) {
    let catalog = polylogue_query::catalog::catalog(
        &polylogue_sources::origin::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect::<Vec<_>>(),
    );
    let identity = |text: &str| {
        let query = query_language::parse::parse(text, &catalog).unwrap();
        query_language::identity::query_id(&query, &catalog, &Default::default()).unwrap()
    };
    assert_eq!(identity(actual), identity(expected));
}

fn errors_point_at_the_problem_and_offer_a_fix(w: &WriterArchive) {
    // 35. A correction preserves the intended query and runs as given.
    let f = run_q(w, ask("reop:morrow")).unwrap_err();
    let detail = query_failure_detail(&f, query_language::ErrorKind::UnknownField, 0);
    assert!(
        detail["message"]
            .as_str()
            .unwrap()
            .starts_with("unknown field `reop` on `sessions`")
    );
    // The known names nearest the unknown one travel as typed candidates.
    assert!(f.candidates().contains(&"repo".to_owned()), "{f:?}");
    let suggestion = detail["suggestion"].as_str().unwrap();
    assert_same_query(suggestion, "repo:morrow");
    assert_eq!(ids(&q(w, suggestion)), ids(&q(w, "repo:morrow")));
    // A closed set names the complete declaration and every qualifying field.
    let f = run_q(w, ask("sessions where outcome:error")).unwrap_err();
    let detail = query_failure_detail(
        &f,
        query_language::ErrorKind::BadValue,
        "sessions where outcome:".len(),
    );
    let catalog = polylogue_query::catalog::catalog(&[]);
    let values = &catalog.field("sessions", "outcome").unwrap().values;
    assert_eq!(values, &["solved", "partial", "abandoned", "none"]);
    assert_eq!(
        detail["message"],
        format!(
            "`outcome` on `sessions` is one of: {}; `error` is a value of {}",
            values.join(", "),
            catalog.units_accepting("error").join(", ")
        )
    );
    assert!(
        catalog
            .units_accepting("error")
            .contains(&"tool_calls.outcome".into())
    );
    // Unit typos carry runnable corrections; quoted words remain literal searches.
    for text in ["messges where cargo", "messges cargo"] {
        let f = run_q(w, ask(text)).unwrap_err();
        let detail = query_failure_detail(&f, query_language::ErrorKind::NotAQuery, 0);
        let correction = detail["suggestion"].as_str().unwrap();
        assert_same_query(correction, "messages where cargo");
        assert_eq!(q(w, correction)["unit"], "messages");
    }
    // A quoted word is searched as written, never corrected to "messages".
    assert_eq!(q(w, "\"messges\" cargo")["outcome"], "empty");
    for words in ["brief yesterday", "bug fix", "date parsing"] {
        assert_eq!(q(w, words)["unit"], "sessions", "{words}");
    }
}

fn read_as_matches_the_selection_and_declared_field_phrase(w: &WriterArchive) {
    for (text, expected) in [
        ("chrono", r#"sessions containing the word "chrono""#),
        ("7f3a2c10-0002", "sessions where 7f3a2c10-0002"),
        (
            "repo:morrow",
            "sessions matching repo:morrow (the repository: name, owner/name or URL)",
        ),
    ] {
        assert_eq!(q(w, text)["read_as"], expected);
        let pool = w.reads().unwrap();
        let r = pool.reader().unwrap();
        let plan = explain(&r, ask(text)).unwrap();
        assert_eq!(plan["explanation"]["program"]["read_as"], expected);
    }
}

fn why_names_default_kind(w: &WriterArchive) {
    // `--why` on an answer with rows still names each default it applied.
    let mut a = ask("origin:claude-code");
    a.why = true;
    let v = run_q(w, a).unwrap();
    assert_eq!(ids(&v), ["#4", "#2", "#1"]);
    let logical = v["why"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["clause"].as_str().unwrap().contains("kind:"))
        .expect("the logical-session default is named");
    assert!(
        logical["clause"].as_str().unwrap().contains("id:"),
        "{logical}"
    );
    assert_eq!(logical["matches"], 6);
    assert_eq!(logical["of"], 8);
}

fn an_empty_result_explains_itself(w: &WriterArchive) {
    // 34.
    let mut a = ask("repo:other");
    a.why = true;
    let v = run_q(w, a).unwrap();
    assert_eq!(v["outcome"], "empty");
    let why = v["why"].as_array().unwrap();
    let (defaults, clauses): (Vec<_>, Vec<_>) = why
        .iter()
        .partition(|w| w["clause"].as_str().unwrap().starts_with("default"));
    assert_same_query(clauses[0]["clause"].as_str().unwrap(), "repo:other");
    assert_eq!(clauses[0]["matches"], 0);
    assert_eq!(clauses[0]["of"], 8);
    // The defaults name the six logical roots of eight physical sessions:
    // #3 folds into #2, and fork #6 folds into #5.
    assert!(why[0]["clause"].as_str().unwrap().starts_with("default"));
    let logical = defaults
        .iter()
        .find(|w| w["clause"].as_str().unwrap().contains("kind:"))
        .expect("the logical-session default is named");
    assert_eq!(logical["matches"], 6);
    assert_eq!(logical["of"], 8);
    let failure = run_q(w, ask("similar:\"ambiguous date formats\"")).unwrap_err();
    assert_eq!(failure.code(), "embeddings_off");
    assert_eq!(
        failure.message,
        "semantic search is off; enable it with `polylogue set embed.provider local`"
    );
}

fn pages_continue_with_a_cursor_and_keep_their_now(w: &WriterArchive) {
    let mut a = ask("kind:*");
    a.page_size = Some(3);
    let first = run_q(w, a).unwrap();
    assert_eq!(first["count"], 8);
    assert_eq!(first["rows"].as_array().unwrap().len(), 3);
    assert!(first["resolved"]["context"]["clock"].is_object());
    assert!(first["resolved"]["times"].is_array());
    let mut seen = ids(&first);
    let mut cursor = first["next"].as_str().map(str::to_owned);
    while let Some(c) = cursor {
        let mut a = ask("kind:*");
        a.page_size = Some(3);
        a.cursor = Some(&c);
        // A later request still answers the first one's query.
        std::sync::Arc::make_mut(&mut a.context).clock.now = a
            .context
            .clock
            .now
            .checked_add(jiff::SignedDuration::from_millis(DAY))
            .unwrap();
        let page = run_q(w, a).unwrap();
        assert_eq!(
            page["resolved"]["context"]["clock"],
            first["resolved"]["context"]["clock"]
        );
        assert_eq!(page["resolved"]["times"], first["resolved"]["times"]);
        seen.extend(ids(&page));
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert_eq!(seen.len(), 8);
    let unique: std::collections::HashSet<_> = seen.iter().collect();
    assert_eq!(unique.len(), 8);
    // A cursor continues only its own query.
    let mut a = ask("origin:codex");
    let c = first["next"].as_str().unwrap().to_owned();
    a.cursor = Some(&c);
    let failure = run_q(w, a).unwrap_err();
    let detail = query_failure_detail(&failure, query_language::ErrorKind::InvalidQuery, 0);
    assert_eq!(detail["message"], "the cursor belongs to a different query");
}

mod combine;
mod day;
mod language;
mod live;
mod modes;
mod morrow_examples;
mod seen_by;
mod unknowns;

#[test]
fn kept_results_without_match_rows_do_not_need_match_columns() {
    let fixture = WriterArchive::new();
    let body = {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        save_rows(&reader, ask("sessions")).unwrap()
    };
    assert!(body.get("match_columns").is_none());
    fixture.keep_result("empty", "sessions", &body.to_string());
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let saved_result = reader
        .selection_definitions("result:empty", &[])
        .unwrap()
        .saved_results;
    assert!(saved_result["empty"].match_columns.is_empty());
    assert_eq!(run(&reader, ask("result:empty")).unwrap()["count"], 0);
}

mod pages;
mod search_publication;

mod input_events;

mod measures;

fn fixture_clock(now: i64, zone: &str, start_minutes: u16) -> Clock {
    Clock::new(
        jiff::Timestamp::from_millisecond(now).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get(zone).unwrap(),
            jiff::civil::Time::constant(
                (start_minutes / 60) as i8,
                (start_minutes % 60) as i8,
                0,
                0,
            ),
        )
        .unwrap(),
    )
}

fn fixture_context(
    now: i64,
    zone: &str,
    start_minutes: u16,
) -> std::sync::Arc<polylogue_reading::operation::Context> {
    let clock = fixture_clock(now, zone, start_minutes);
    std::sync::Arc::new(polylogue_reading::operation::Context::standalone(
        polylogue_reading::operation::Invocation::new(
            clock.now.into(),
            "synthetic-query-machine".into(),
            polylogue_reading::operation::Context::worker_authorship("query-fixture"),
        ),
        clock.day,
    ))
}

#[test]
fn shared_query_diagnostics_keep_correction_and_byte_position_at_the_operation_boundary() {
    let invalid = polylogue_query::parse("café boguz:value").unwrap_err();
    let span = crate::protocol::query_failure(&invalid).position.unwrap();
    assert_eq!((span.offset, span.length), (6, 5));
    let error = polylogue_query::parse(r#"repo:"morrow"#).unwrap_err();
    let failure = Failure::from(error);
    assert_eq!(failure.code(), "invalid_query");
    let shared = failure.error;
    assert_eq!(shared.position.unwrap().offset, 5);
    assert_eq!(
        shared.suggestion(),
        Some(&command_surface::Suggestion::Query(
            r#"repo:"morrow""#.into()
        ))
    );
    let query = polylogue_query::parse(r#"repo:"morrow""#).unwrap();
    let polylogue_query::ast::Source::Unit { unit, .. } = query.source else {
        panic!("expected a unit selection");
    };
    assert_eq!(unit, "sessions");
}

fn a_query_document_carries_its_kind_in_its_fields(w: &WriterArchive) {
    let empty = document(w, "id:absent");
    let typed: crate::protocol::query::Answer = serde_json::from_value(empty).unwrap();
    assert_eq!(typed.rows().unwrap().len(), 0);
    let measured = document(w, "sessions | measure time");
    assert!(matches!(
        serde_json::from_value(measured).unwrap(),
        crate::protocol::query::Answer::Measure(_)
            | crate::protocol::query::Answer::PagedMeasure(_)
    ));
}

#[test]
fn keep_holds_bound_declarations_of_same_name_text_casts() {
    use polylogue_model::saved_result::OutputMetadata;
    use query_language::catalog::FieldKind;
    let archive = morrow();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, kinds) in [
        (
            "sessions | fields id, cwd",
            [FieldKind::Reference, FieldKind::Subtree],
        ),
        (
            "sessions | fields text(id) as id, text(cwd) as cwd",
            [FieldKind::Text, FieldKind::Text],
        ),
    ] {
        let body = save_rows(&reader, ask(text)).unwrap();
        let metadata: OutputMetadata =
            serde_json::from_value(body["output_metadata"].clone()).unwrap();
        let schema = metadata.rows.as_ref().expect("producer declaration");
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.kind.clone())
                .collect::<Vec<_>>(),
            kinds
        );
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            ["id", "cwd"]
        );
    }
}

/// An answer cut to a number of rows that fit one page is counted by that
/// page: it carries its count before any count statement runs.
#[test]
fn a_limited_answer_on_one_page_counts_its_own_rows() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session("claude-code:limited"),
        (0..4)
            .map(|n| {
                msg(
                    "claude-code:limited",
                    &format!("claude-code:limited-{n}"),
                    Role::User,
                    "a prompt",
                    Some(1_000 + n),
                )
            })
            .collect(),
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (query, count) in [
        ("messages | limit 3", Some(3)),
        ("messages | limit 9", Some(4)),
        // So does a listing whose first page holds every row.
        ("messages", Some(4)),
        ("messages where zzunwrittenword", Some(0)),
    ] {
        let answer = super::prepare(&reader, ask(query))
            .unwrap()
            .without_exact_count()
            .unwrap();
        assert_eq!(answer.value.count(), count, "{query}");
    }
}

#[test]
fn optional_count_timeout_preserves_a_completed_query_answer() {
    use polylogue_store::{cancellation::Cancellation, read::limit::ReadLimit};
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session("claude-code:only"),
        vec![msg(
            "claude-code:only",
            "claude-code:only-m",
            Role::User,
            "a prompt",
            Some(1_000),
        )],
    );
    fixture.write_session(
        session("claude-code:other"),
        vec![msg(
            "claude-code:other",
            "claude-code:other-m",
            Role::User,
            "another prompt",
            Some(2_000),
        )],
    );
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(std::time::Duration::from_secs(1), Cancellation::default());
    let response = crate::daemon::handler::within_limit(
        &limit,
        true,
        false,
        "query",
        &|| Some("sessions".into()),
        || {
            let reader = pool.reader().unwrap();
            // One row of two, so only the count statement knows the count.
            let mut first = ask("sessions");
            first.page_size = Some(1);
            let mut prepared = super::prepare(&reader, first).unwrap();
            let program = prepared.count_program.as_mut().unwrap();
            match &mut program.statements {
            rows if rows.hydration.is_some() => rows.count = Some("WITH RECURSIVE slow(n) AS (SELECT 0 UNION ALL SELECT n+1 FROM slow WHERE n<1000000000) SELECT count(*), 0 FROM slow".into()),
            _ => panic!("keyed session selection"),
        }
            crate::daemon::handler::hand_over("optional query count").unwrap();
            let answer = prepared.complete_within(&limit).unwrap();
            command_surface::Answer {
                outcome: command_surface::Outcome::Ok(serde_json::to_value(answer.value).unwrap()),
                envelope: Default::default(),
            }
        },
    );
    match response.outcome {
        command_surface::Outcome::Ok(value) => {
            assert!(value["count"].is_null(), "{value}");
            assert_eq!(value["rows"].as_array().unwrap().len(), 1);
            assert!(
                value["notes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|note| note.as_str().unwrap().contains("count deferred"))
            );
        }
        other => panic!("completed rows lost to optional count: {other:?}"),
    }
}

#[test]
fn why_counts_folded_sessions() {
    let w = logical_work();
    let mut request = ask("sessions where cwd:/w/b");
    request.why = true;
    let answer = run_q(&w, request).unwrap();
    let clauses = answer["why"].as_array().unwrap();
    let logical = clauses
        .iter()
        .find(|row| row["clause"].as_str().unwrap().contains("fold into"))
        .unwrap();
    assert_eq!(logical["matches"], 2);
    assert_eq!(logical["of"], 6);
    let cwd = clauses
        .iter()
        .find(|row| row["clause"].as_str().unwrap().starts_with("cwd:"))
        .unwrap();
    assert_eq!(cwd["matches"], 1);
    assert_eq!(cwd["of"], 6);
}

#[test]
fn hidden_logical_root_still_counts_in_a_measurement() {
    let w = logical_work();
    w.note(
        "hidden",
        None,
        Some("hidden work"),
        "session:codex:work-root",
    );
    let usage = q(&w, "sessions where cwd:/w/c | measure usage");
    assert_eq!(usage["data"]["known_response_messages"], 5);
}

#[test]
fn native_hydration_preserves_logical_and_physical_activity_at_the_same_address() {
    let archive = logical_work();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    // The root worked on the first day, and its fork on the fifth.
    for (text, activity) in [
        ("sessions where cwd:/w/a", "2026-10-05T10:00:00Z"),
        (
            "sessions where physical:true cwd:/w/a",
            "2026-10-01T10:00:00Z",
        ),
    ] {
        let saved = save_rows(&reader, ask(text)).unwrap();
        let row = &saved["rows"][0];
        assert_eq!(row["id"], "codex:work-root", "{text}");
        assert_eq!(row["last_active"], activity, "{text}");
    }
    let fields = ["+logical_last_active".to_owned()];
    let mut request = ask("sessions where physical:true cwd:/w/a");
    request.fields = &fields;
    let saved = save_rows(&reader, request).unwrap();
    let root = &saved["rows"][0];
    assert_eq!(root["last_active"], "2026-10-01T10:00:00Z");
    assert_eq!(root["logical_last_active"], "2026-10-05T10:00:00Z");
}

#[test]
fn accepted_rank_and_attached_hits_survive_native_hydration() {
    let archive = morrow();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let text = "sessions where chrono with messages(id, role)[last:1]";
    let listed = run(&reader, ask(text)).unwrap();
    let first = &listed["rows"][0];
    assert!(first["rank"].is_number(), "{listed}");
    assert!(!first["snippet"].is_null(), "{listed}");
    assert_eq!(first["messages"].as_array().unwrap().len(), 1);
    let saved = save_rows(&reader, ask(text)).unwrap();
    assert_eq!(saved["rows"], listed["rows"]);
    drop(reader);
    drop(pool);
    archive.keep_result("ranked-attached", text, &saved.to_string());
    let kept = q(&archive, "result:ranked-attached");
    assert_eq!(kept["rows"], listed["rows"]);
}

fn browser_requires_one_occurrence_even_for_the_same_message(archive: &WriterArchive) {
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let message = polylogue_model::Reference::parse("message:claude-code:repeated").unwrap();
    let session = polylogue_model::Reference::parse("session:claude-code:example").unwrap();
    let refused = check_browser_target(&reader, &[message.clone(), message], &session).unwrap_err();
    assert_eq!(refused.code(), "conflict");
}

#[test]
fn a_continuation_goes_on_only_under_the_price_catalog_it_began_with() {
    let prices = polylogue_store::selection::PRICES_VERSION;
    let under = |hash: Option<&str>| {
        hash.map(|hash| (prices.to_owned(), hash.to_owned()))
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    assert_eq!(pricing_changed(&under(Some("a")), &under(Some("a"))), None);
    assert_eq!(
        pricing_changed(&under(Some("a")), &under(Some("b"))),
        Some("the price catalog changed")
    );
    assert_eq!(
        pricing_changed(&under(None), &under(Some("b"))),
        Some("the index generation changed")
    );
}

/// All read-only daemon cases share the same ingested week. Tests that
/// change notes, vectors or input revisions own their writer separately.
#[test]
fn morrow_query_meaning() {
    let owned = morrow();
    let archive = &owned;
    let pool = archive.reads().unwrap();
    measures::stored_time_matches_morrow_after_the_real_loop(&pool);
    language::morrow_cases(archive, &pool);
    combine::fused_pages_concatenate_to_the_whole_answer(archive);
    day::executions_keep_their_explicit_day_in_the_resolved_context(archive);
    measures::catalog_measures_use_selected_sessions_and_typed_fields(archive);
    measures::time_comparison_and_facets_page_with_the_query_cursor(archive);
    measures::facets_use_the_selection_units_default_population(archive);
    measures::facet_counts_count_logical_sessions(archive);
    measures::paged_measures_preserve_query_order_when_display_fields_omit_the_id(archive);
    measures::comparisons_keep_whole_selection_differences_on_every_page(archive);
    measures::clustered_fields_print_the_parameter_in_query_output(archive);
    measures::sessions_day_includes_subagent_usage(archive);
    measures::responses_are_the_rows_behind_usage(archive);
    pages::continuation_refuses_the_pre_logical_session_compiler(archive);
    pages::count_execution_plans_do_not_change_page_cursor_binding(archive);
    pages::pages_cover_every_shape_and_allow_new_page_sizes_and_the_original_clock(archive);
    pages::continuation_binds_fields_zone_day_and_options(archive);
    pages::random_selection_count_rows_and_pages_use_one_resolved_seed(archive);
    pages::page_cursor_carries_no_query_or_caller_text_and_rejects_other_shapes(archive);
    pages::pages_of_relative_times_keep_the_first_pages_clock(archive);
    pages::continuation_refuses_changed_captured_ranking_inputs(archive);
    pages::an_empty_answer_names_the_condition_that_emptied_it(archive);
    errors_point_at_the_problem_and_offer_a_fix(archive);
    read_as_matches_the_selection_and_declared_field_phrase(archive);
    why_names_default_kind(archive);
    an_empty_result_explains_itself(archive);
    pages_continue_with_a_cursor_and_keep_their_now(archive);
    a_query_document_carries_its_kind_in_its_fields(archive);
    browser_requires_one_occurrence_even_for_the_same_message(archive);
}
