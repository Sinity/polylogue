use super::*;
use serde_json::{Value, json};

/// Four sessions priced under `gpt-4.1` (2 USD per million input tokens, 8
/// per million output tokens): 2 000 and 8 000 nano-USD a token, so the
/// costs are independently 34 000, 54 000 and 50 000 nano-USD. Missing usage
/// stays unknown under the same derivation.
fn fixture() -> WriterArchive {
    let mut fixture = WriterArchive::new();
    for (id, input, output, repo) in [
        ("a", Some(1), Some(4), "east"),
        ("b", Some(3), Some(6), "east"),
        ("c", Some(5), Some(5), "west"),
        ("u", None, None, "west"),
    ] {
        let session_id = format!("claude-code:{id}");
        let mut session = session_of(&session_id);
        session.offer_cwd(&format!("/checkouts/{repo}"));
        session.started = polylogue_model::Timestamp::from_unix_ms(1000);
        session.started_quality = polylogue_model::TimeQuality::Intrinsic;
        session.started_precision = Some(polylogue_model::Precision::Instant);
        let mut message = message_in(
            &session_id,
            &format!("claude-code:message-{id}"),
            Role::Assistant,
            3000,
            vec![],
        );
        message.model = Some("gpt-4.1".into());
        message.usage = polylogue_model::Usage {
            input,
            output,
            ..Default::default()
        };
        fixture.write_session(session, vec![message]);
    }
    fixture
}
fn rows(fixture: &WriterArchive, text: &str) -> Vec<Value> {
    let mut options = opts();
    options.fields = vec!["id".into()];
    let program = compile(text, &options).unwrap_or_else(|error| panic!("{text}: {error}"));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut rows = reader
        .query_rows(&program)
        .unwrap_or_else(|error| panic!("{text}: {error}"));
    for row in &mut rows {
        crate::query::execute::present(&program, row).unwrap();
    }
    rows
}

#[test]
fn scalar_bindings_keep_their_types_in_sql_and_serialized_parameters() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let params = [
        SqlValue::Int(7),
        SqlValue::Real(7.0),
        SqlValue::Text("7".into()),
    ];
    assert_eq!(serde_json::to_string(&params).unwrap(), r#"[7,7.0,"7"]"#);
    let rows = reader
        .query(
            "SELECT typeof(?3) AS t, typeof(?1) AS i, typeof(?2) AS r",
            &params,
        )
        .unwrap();
    assert_eq!(rows, [json!({"t":"text", "i":"integer", "r":"real"})]);
}

#[test]
fn computed_conditions_keep_unknowns_and_units() {
    let fixture = fixture();
    let ids = |text: &str| {
        rows(&fixture, text)
            .into_iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids("sessions where repo = east | sort by id"),
        ["claude-code:a", "claude-code:b"]
    );
    assert!(ids("sessions where repo = EAST").is_empty());
    assert_eq!(
        ids("sessions where repo:EAST | sort by id"),
        ["claude-code:a", "claude-code:b"]
    );
    assert_eq!(
        ids("sessions where input_tokens - output_tokens >= 0"),
        ["claude-code:c"]
    );
    assert_eq!(
        ids("sessions where cost / 2 > 0.00002usd | sort by id"),
        ["claude-code:b", "claude-code:c"]
    );
    // Every session started at 1000 ms and was last active at 3000 ms, a
    // 2 s interval: a bound read in the wrong unit would move it across 3s.
    assert_eq!(
        ids("sessions where last_active - started >= 2s | sort by id"),
        [
            "claude-code:a",
            "claude-code:b",
            "claude-code:c",
            "claude-code:u"
        ]
    );
    assert!(ids("sessions where last_active - started >= 3s").is_empty());
    assert!(ids("sessions where NOT (input_tokens / output_tokens > 0)").is_empty());
    let zero_denominator =
        "sessions | fields id, input_tokens, output_tokens - output_tokens as denominator";
    for condition in [
        "input_tokens / denominator > 0",
        "NOT (input_tokens / denominator > 0)",
    ] {
        let query = format!("{zero_denominator} | where {condition}");
        assert!(ids(&query).is_empty(), "{condition}");
    }
    assert_eq!(
        ids("sessions | sort by input_tokens / output_tokens desc"),
        [
            "claude-code:c",
            "claude-code:b",
            "claude-code:a",
            "claude-code:u"
        ]
    );
}

#[test]
fn numeric_aggregates_execute_expressions_intervals_and_complete_pairs() {
    let fixture = fixture();
    let answer = &rows(
        &fixture,
        "sessions | agg sum(input_tokens + output_tokens) as total, covered(input_tokens,output_tokens) as occupied, corr(input_tokens,output_tokens) as correlation, sum(cost / 2) as half_cost",
    )[0];
    assert_eq!(answer["total"], 24.0);
    assert_eq!(answer["occupied"], 5.0);
    assert!(
        (answer["correlation"].as_f64().unwrap() - 0.5).abs() < 1e-12,
        "{answer}"
    );
    assert_eq!(answer["half_cost"], 0.000069);
    assert_eq!(answer["unknown_input_tokens"], 1);
    assert_eq!(answer["unknown_output_tokens"], 1);
    let bins = &rows(&fixture, "sessions | agg histogram(repo) as repositories")[0]["repositories"];
    assert_eq!(
        *bins,
        json!([{"value":"east","count":2},{"value":"west","count":2}])
    );
    let groups = rows(
        &fixture,
        "sessions | group by input_tokens + output_tokens as total | count | sort by total",
    );
    assert_eq!(
        groups
            .iter()
            .map(|row| row["total"].clone())
            .collect::<Vec<_>>(),
        [json!(5), json!(9), json!(10), Value::Null]
    );
}

#[test]
fn sum_over_no_rows_is_zero() {
    let fixture = fixture();
    let answer = &rows(
        &fixture,
        "sessions where repo:north | agg sum(input_tokens) as total, sum(cost) as spent",
    )[0];
    assert_eq!(answer["total"], 0, "{answer}");
    assert_eq!(answer["spent"], 0, "{answer}");
    assert_eq!(answer["unknown_input_tokens"], 0, "{answer}");
}

#[test]
fn sum_with_unknown_member_stays_unknown() {
    let fixture = fixture();
    let only_unknown = &rows(
        &fixture,
        "sessions where id:claude-code:u | agg sum(input_tokens) as total",
    )[0];
    assert_eq!(only_unknown["total"], Value::Null, "{only_unknown}");
    assert_eq!(only_unknown["unknown_input_tokens"], 1, "{only_unknown}");
    let mixed = &rows(
        &fixture,
        "sessions where repo:west | agg sum(input_tokens) as total",
    )[0];
    assert_eq!(mixed["total"], 5, "{mixed}");
    assert_eq!(mixed["unknown_input_tokens"], 1, "{mixed}");
}

#[test]
fn conditional_is_lazy_and_keeps_the_value_kind() {
    let fixture = fixture();
    let options = opts();
    let bindings = options.bindings();
    let mut compiler = Compiler::new("", &options, &bindings);
    let expression = Expression::Function {
        name: "case_eq".into(),
        arguments: vec![
            Expression::field("repo"),
            Expression::value(crate::query::ast::Value::scalar("east")),
            Expression::field("cost"),
        ],
    };
    let scope = RowContext::plain(Unit::Sessions);
    let (sql, kind) = compiler
        .sql_expression_with(&expression, 0, &mut |compiler, field, at| {
            compiler.expr(field, &scope, at)
        })
        .unwrap();
    assert_eq!(kind, ColKind::Money);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            &format!("SELECT {sql} AS amount FROM session s ORDER BY s.id"),
            &compiler.params.borrow(),
        )
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row["amount"].clone())
            .collect::<Vec<_>>(),
        [json!(34_000), json!(54_000), Value::Null, Value::Null]
    );
    let guarded = Expression::Function {
        name: "case_eq".into(),
        arguments: vec![
            Expression::value(crate::query::ast::Value::scalar("1")),
            Expression::value(crate::query::ast::Value::scalar("2")),
            Expression::Arithmetic {
                operator: Arithmetic::Multiply,
                left: Box::new(Expression::value(crate::query::ast::Value::scalar("1e308"))),
                right: Box::new(Expression::value(crate::query::ast::Value::scalar("1e308"))),
            },
        ],
    };
    let mut compiler = Compiler::new("", &options, &bindings);
    let (sql, kind) = compiler
        .sql_expression_with(&guarded, 0, &mut |compiler, field, at| {
            compiler.expr(field, &scope, at)
        })
        .unwrap();
    assert_eq!(kind, ColKind::Number);
    let rows = reader
        .query(
            &format!("SELECT {sql} AS guarded"),
            &compiler.params.borrow(),
        )
        .unwrap();
    assert_eq!(rows[0]["guarded"], Value::Null);
}

#[test]
fn expression_calendar_values_use_the_programs_logical_day_and_zone() {
    let fixture = fixture();
    let answer = &rows(
        &fixture,
        "sessions | group by year(started),hour(started),weekday(started),month_day(started) | count",
    )[0];
    assert_eq!(answer["year"], 1969);
    assert_eq!(answer["hour"], 1);
    assert_eq!(answer["weekday"], "wed");
    assert_eq!(answer["month_day"], "12-31");
    assert_eq!(answer["count"], 4);
}

#[test]
fn typed_glob_expressions_project_booleans_and_preserve_unknowns_in_filters() {
    let fixture = fixture();
    let selected = rows(
        &fixture,
        "sessions where glob(repo, \"e*\") = true | sort by id | fields id, glob(repo, \"e*\") as eastern",
    );
    assert_eq!(
        selected
            .iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["claude-code:a", "claude-code:b"]
    );
    assert!(selected.iter().all(|row| row["eastern"] == json!(true)));
    assert!(rows(&fixture, "sessions where glob(repo, \"E*\") = true").is_empty());
    assert!(rows(&fixture, "sessions where NOT (glob(cwd, \"*\") = true)").is_empty());
}

#[test]
fn absolute_expressions_preserve_money_and_duration_dimensions() {
    let fixture = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:a | fields abs(input_tokens - output_tokens) as tokens, abs(cost - 0.00005usd) as money, abs(started - last_active) as elapsed"
        ),
        [json!({"tokens":3, "money":0.000016, "elapsed":2000})]
    );
}

#[test]
fn text_cast_returns_plain_strings_without_reference_lineage() {
    let fixture = fixture();
    let text =
        "sessions where id = claude-code:b | fields text(id) as parent_id, text(unknown) as absent";
    let options = opts();
    let program = compile(text, &options).unwrap();
    assert_eq!(program.columns[0].kind, ColKind::Text);
    assert_eq!(program.columns[0].reference, None);
    let schema = options.bindings().output_schema(text).unwrap();
    assert_eq!(
        schema.fields[0].kind,
        query_language::catalog::FieldKind::Text
    );
    assert_eq!(schema.fields[0].unit, None);
    assert_eq!(
        rows(&fixture, text),
        [json!({"parent_id":"claude-code:b", "absent":null})]
    );
    assert!(compile("sessions | fields text(input_tokens)", &options).is_err());
}

#[test]
fn text_cast_refuses_a_json_object_value() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        session_of("claude-code:json"),
        vec![prompt_in(
            "claude-code:json",
            "claude-code:json-prompt",
            1_000,
        )],
    );
    // An event whose data is a JSON object.
    let mut event = hook_event("claude-code:json", "fixture", 1_000);
    event.kind = "fixture".into();
    event.data = json!({"key": "value"});
    fixture.write_output(
        "input-json-events",
        "claude-code",
        "/p/json-events",
        polylogue_model::Output {
            events: vec![event].into_iter().map(Into::into).collect(),
            ..Default::default()
        },
        1,
    );
    let program = compile("events | fields text(data) as value", &opts()).unwrap();
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let error = reader.query_rows(&program).unwrap_err();
    assert!(
        error.to_string().contains("text takes a string value"),
        "{error}"
    );
}

#[test]
fn money_answers_are_exact_decimal_dollars() {
    let fixture = fixture();
    let answer = &rows(
        &fixture,
        "sessions | agg avg(cost) as mean, sum(cost / 3) as thirds, sum(cost) as spent",
    )[0];
    // 34 000, 54 000 and 50 000 nano-USD: the mean is exact, and a third of
    // each amount rounds once per row in nano-USD (11 333 + 18 000 + 16 667).
    assert_eq!(answer["mean"].to_string(), "0.000046", "{answer}");
    assert_eq!(answer["thirds"].to_string(), "0.000046", "{answer}");
    assert_eq!(answer["spent"].to_string(), "0.000138", "{answer}");
    let one = rows(
        &fixture,
        "sessions where cost = 0.000054000usd | fields id, cost / 7 as seventh",
    );
    assert_eq!(one.len(), 1);
    assert_eq!(one[0]["seventh"].to_string(), "0.000007714");
}

#[test]
fn money_average_can_fit_when_its_total_overflows() {
    let fixture = fixture();
    let amounts =
        "sessions where repo:east | fields 9000000000usd as n, 0usd - 9000000000usd as negative";
    assert_eq!(
        rows(
            &fixture,
            &format!("{amounts} | agg avg(n) as mean, avg(negative) as negative_mean")
        ),
        [json!({
            "mean": 9000000000_i64,
            "unknown_n": 0,
            "negative_mean": -9000000000_i64,
            "unknown_negative": 0
        })]
    );

    let sum = compile(&format!("{amounts} | agg sum(n)"), &opts()).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let error = reader.query_rows(&sum).unwrap_err();
    assert!(
        error.to_string().contains("outside the nano-USD range"),
        "{error}"
    );
}

#[test]
fn money_total_and_average_do_not_depend_on_input_order() {
    let fixture = fixture();
    for order in ["id", "id desc"] {
        // Sessions a, b, c, u contribute +5B, +5B, -5B and NULL.
        let answer = &rows(
            &fixture,
            &format!(
                "sessions | sort by {order} | fields output_tokens - 5 as delta \
                 | fields delta * delta * 2 - 1 as sign \
                 | fields sign * 5000000000usd as n \
                 | agg sum(n) as total, avg(n) as mean"
            ),
        )[0];
        assert_eq!(answer["total"].to_string(), "5000000000");
        assert_eq!(answer["mean"].to_string(), "1666666666.666666667");
    }

    let only_unknown = &rows(
        &fixture,
        "sessions where id:claude-code:u | agg sum(cost) as total, avg(cost) as mean",
    )[0];
    assert!(only_unknown["total"].is_null());
    assert!(only_unknown["mean"].is_null());

    let no_rows = &rows(
        &fixture,
        "sessions where repo:north | agg sum(cost) as total, avg(cost) as mean",
    )[0];
    assert_eq!(no_rows["total"], 0);
    assert!(no_rows["mean"].is_null());
}

#[test]
fn star_corrections_compile_and_select_the_intended_values() {
    let fixture = fixture();
    for (field, predicate) in [
        ("repo:e*", r#"repo ^ "e""#),
        ("cwd:/checkouts/e*", r#"glob(cwd, "/checkouts/e*") = true"#),
        ("repo:e*t", r#"glob(repo, "e*t") = true"#),
    ] {
        let text = format!("sessions where {field} | sort by id");
        let error = polylogue_query::parse(&text).unwrap_err();
        let correction = error.suggestion().unwrap();
        assert_eq!(
            correction,
            format!("sessions where {predicate} | sort by id")
        );
        assert_eq!(
            rows(&fixture, correction)
                .iter()
                .map(|r| r["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["claude-code:a", "claude-code:b"]
        );
    }
}

#[test]
fn star_corrections_find_what_the_natural_match_would() {
    use crate::fixture::query_archives::call_block;
    let mut fixture = WriterArchive::new();
    for (name, title, command, path) in [
        ("a", "Deploy the server", "Cargo test", "/src/Tide/a.rs"),
        ("b", "Fix deploy", "just cargo", "/old/src/tide/b.rs"),
        ("c", "Other work", "ls", "/tmp/c.rs"),
    ] {
        let id = format!("claude-code:{name}");
        let mut session = session_of(&id);
        session.title = Some(polylogue_model::Title {
            text: title.into(),
            source: polylogue_model::TitleSource::Generated,
        });
        let calls = message_in(
            &id,
            &format!("claude-code:message-{name}"),
            Role::Assistant,
            3000,
            vec![
                call_block(&format!("{name}-shell"), "Bash", Some(command), None),
                call_block(&format!("{name}-edit"), "Edit", None, Some(path)),
            ],
        );
        fixture.write_session(session, vec![calls]);
    }
    let ids = |text: &str| {
        let mut ids: Vec<_> = rows(&fixture, text)
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    // One star at an end adds nothing to "contains", so the correction
    // selects exactly the rows the field finds without the star.
    for (star, plain, correction) in [
        ("title:deploy*", "title:deploy", r#"title ~ "deploy""#),
        ("title:*DEPLOY*", "title:DEPLOY", r#"title ~ "DEPLOY""#),
        (
            "path:/src/tide*",
            "path:/src/tide",
            r#"exists tool_calls(path ~ "/src/tide")"#,
        ),
    ] {
        let error = polylogue_query::parse(&format!("sessions where {star}")).unwrap_err();
        let query = format!("sessions where {correction}");
        assert_eq!(error.suggestion(), Some(query.as_str()));
        assert_eq!(ids(&query), ["claude-code:a", "claude-code:b"], "{query}");
        assert_eq!(ids(&format!("sessions where {plain}")), ids(&query));
    }
    let error = polylogue_query::parse("sessions where tool:Ed*").unwrap_err();
    let query = r#"sessions where exists tool_calls(tool ^ "Ed")"#;
    assert_eq!(error.suggestion(), Some(query));
    assert_eq!(
        ids(query),
        ["claude-code:a", "claude-code:b", "claude-code:c"]
    );
    let error = polylogue_query::parse("tool_calls where command:cargo*").unwrap_err();
    let query = r#"tool_calls where command ~ "cargo""#;
    assert_eq!(error.suggestion(), Some(query));
    assert_eq!(rows(&fixture, query).len(), 2);
}

/// Conditions without a text value of their own, by the unit that declares
/// them. A star in one is refused with the quoted literal and no query.
const WITHOUT_A_VALUE: &[(&str, &str)] = &[
    (
        "sessions",
        "action commit connected continued_by continues family issue link output parent pr root \
         running seen_by similar since tag thinking until waiting",
    ),
    (
        "messages",
        "code_lang lang output seen_by similar since thinking until",
    ),
    ("blocks", "id seen_by since until"),
    (
        "tool_calls",
        "child head_commit id input next output previous seen_by since until",
    ),
    ("events", "data seen_by since text until"),
    (
        "annotations",
        "about applies basis_of links_to rests_on scope seen_by since until value",
    ),
    ("deliveries", "chat left_out recipient refs"),
    ("session_links", "child parent"),
    ("links", "page record_value since until"),
    ("pages", "shows since until"),
    ("runs", "outcome since until"),
    ("turns", "source_errors"),
    ("intervals", "session"),
    ("live_intervals", "session"),
    ("processes", "session"),
    ("feed", "after"),
    ("alternates", "since until"),
    ("queries", "since until"),
    ("results", "since until"),
    ("slots", "since until"),
    ("import_jobs", "since until"),
    ("documents", "since until"),
];

/// Units whose own field holds text where the session's is a condition.
const OWN_VALUE: &[(&str, &str)] = &[
    ("tool_calls", "path tool"),
    ("files", "path"),
    ("drift", "path"),
    ("slots", "parent root"),
    ("alternates", "root"),
    ("pages", "root"),
    ("annotations", "root"),
];

#[test]
fn every_catalog_field_states_what_an_unquoted_star_does() {
    use query_language::catalog::FieldKind as K;
    let listed = |table: &[(&str, &str)], unit: &str, field: &str| {
        table
            .iter()
            .any(|(name, fields)| *name == unit && fields.split_whitespace().any(|f| f == field))
    };
    let options = opts();
    let catalog = polylogue_query::catalog::catalog(&options.bindings().origins);
    let mut failures = Vec::new();
    let mut corrected = 0;
    for unit in &catalog.units {
        for field in &unit.fields {
            let name = field.name.as_str();
            // The grammar reads these words as time bounds, a ranking or a
            // reference before it looks for a field.
            if matches!(name, "since" | "until" | "similar" | "query" | "answer") {
                continue;
            }
            let (owner, own) = match name.split_once('.') {
                Some(("session" | "parent" | "child" | "recipient", own)) => ("sessions", own),
                Some(("message", own)) => ("messages", own),
                Some(("call" | "next" | "previous", own)) => ("tool_calls", own),
                _ => (unit.name.as_str(), name),
            };
            let related = matches!(name.split_once('.'), Some(("call" | "child", _)));
            let of_session = !listed(OWN_VALUE, owner, own);
            let through_calls = of_session && matches!(own, "tool" | "path");
            let predicate = |star: &str| {
                let inner = star.trim_matches('*');
                match field.kind {
                    _ if inner.contains('*') => format!("glob({name}, \"{star}\") = true"),
                    K::Text | K::Substring | K::Words => format!("{name} ~ \"{inner}\""),
                    K::Exact => format!("{name} ^ \"{inner}\""),
                    _ => format!("glob({name}, \"{star}\") = true"),
                }
            };
            for star in ["pre*", "pre*fix"] {
                let input = format!("{} where {name}:{star}", unit.name);
                let result = polylogue_query::parse::with_catalog(&input, &catalog);
                let (ambiguous, suggestion) = match &result {
                    Ok(_) => (false, None),
                    Err(error) => (
                        error.to_string().contains("is ambiguous"),
                        error.suggestion(),
                    ),
                };
                let text = field.values.is_empty()
                    && matches!(
                        field.kind,
                        K::Text
                            | K::Exact
                            | K::Substring
                            | K::Words
                            | K::Subtree
                            | K::Reference
                            | K::Json
                            | K::List(_)
                    );
                let expected = if !text {
                    (false, None)
                } else if unit.name == "sessions" && through_calls {
                    let inner = predicate(star);
                    (
                        true,
                        Some(format!("sessions where exists tool_calls({inner})")),
                    )
                } else if related
                    || through_calls
                    || matches!(field.kind, K::List(_))
                    || listed(WITHOUT_A_VALUE, owner, own)
                    || of_session && listed(WITHOUT_A_VALUE, "sessions", own)
                {
                    (true, None)
                } else {
                    (
                        true,
                        Some(format!("{} where {}", unit.name, predicate(star))),
                    )
                };
                if text && (ambiguous, suggestion) != (expected.0, expected.1.as_deref())
                    || !text && ambiguous
                {
                    failures.push(format!(
                        "{input}: {ambiguous} {suggestion:?}, not {expected:?}"
                    ));
                } else if let Some(query) = &expected.1 {
                    corrected += 1;
                    if let Err(why) = compile(query, &options) {
                        failures.push(format!("{input} -> {query}: {why}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(corrected > 0);
}
