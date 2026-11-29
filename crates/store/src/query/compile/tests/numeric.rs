use super::*;
use crate::fixture::{Fixture, MessageFacts, SessionFacts};
use serde_json::{Value, json};

fn fixture() -> (tempfile::TempDir, Fixture) {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(dir.path()).unwrap();
    for (id, input, output, repo) in [
        ("a", Some(1), Some(4), "east"),
        ("b", Some(3), Some(6), "east"),
        ("c", Some(5), Some(5), "west"),
        ("u", None, None, "west"),
    ] {
        let session = fixture
            .session(SessionFacts {
                id: &format!("claude-code:{id}"),
                repo: Some(repo),
                started: Some(1000),
                ..Default::default()
            })
            .unwrap();
        let message = fixture
            .message(
                session,
                MessageFacts {
                    id: &format!("claude-code:message-{id}"),
                    role: "assistant",
                    written_by: "model",
                    at: Some(3000),
                    model: Some("numeric-test"),
                    ..Default::default()
                },
            )
            .unwrap();
        fixture
            .usage(
                message,
                &polylogue_model::Usage {
                    input,
                    output,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
    }
    // One dollar per input token, no output charge: costs are independently
    // 1, 3 and 5 USD. Missing usage remains unknown under the same derivation.
    let catalog = serde_json::from_value(json!({
        "version":"numeric-test-prices-v1",
        "models":{"numeric-test":{"input":1_000_000,"output":0}}
    }))
    .unwrap();
    fixture.derive_with_catalog(&catalog).unwrap();
    (dir, fixture)
}
fn rows(fixture: &Fixture, text: &str) -> Vec<Value> {
    let mut options = opts(&[]);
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
fn computed_conditions_keep_unknowns_and_units() {
    let (_dir, fixture) = fixture();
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
        ids("sessions where cost / 2 > 1 | sort by id"),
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
    let (_dir, fixture) = fixture();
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
    assert_eq!(answer["half_cost"], 4.5);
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
    let (_dir, fixture) = fixture();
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
    let (_dir, fixture) = fixture();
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
    let (_dir, fixture) = fixture();
    let options = opts(&[]);
    let mut compiler = Compiler::new("", &options);
    let expression = Expression::Function {
        name: "case_eq".into(),
        arguments: vec![
            Expression::field("repo"),
            Expression::value(crate::query::ast::Value::scalar("east")),
            Expression::field("cost"),
        ],
    };
    let scope = RowContext::plain(Unit::Sessions);
    let (sql, kind) = compiler.sql_expression(&expression, &scope, 0).unwrap();
    assert_eq!(kind, ColKind::Money);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            &format!("SELECT {sql} AS amount FROM session s ORDER BY s.id"),
            &crate::selection::values(&compiler.params),
        )
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row["amount"].clone())
            .collect::<Vec<_>>(),
        [
            json!(1_000_000_000),
            json!(3_000_000_000_u64),
            Value::Null,
            Value::Null
        ]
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
    let mut compiler = Compiler::new("", &options);
    let (sql, kind) = compiler.sql_expression(&guarded, &scope, 0).unwrap();
    assert_eq!(kind, ColKind::Number);
    let rows = reader
        .query(
            &format!("SELECT {sql} AS guarded"),
            &crate::selection::values(&compiler.params),
        )
        .unwrap();
    assert_eq!(rows[0]["guarded"], Value::Null);
}

#[test]
fn expression_calendar_values_use_the_programs_logical_day_and_zone() {
    let (_dir, fixture) = fixture();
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
    let (_dir, fixture) = fixture();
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
    let (_dir, fixture) = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:a | fields abs(input_tokens - output_tokens) as tokens, abs(cost - 2usd) as money, abs(started - last_active) as elapsed"
        ),
        [json!({"tokens":3, "money":1, "elapsed":2000})]
    );
}

#[test]
fn text_cast_returns_plain_strings_without_reference_lineage() {
    let (_dir, fixture) = fixture();
    let text =
        "sessions where id = claude-code:b | fields text(id) as parent_id, text(unknown) as absent";
    let options = opts(&[]);
    let program = compile(text, &options).unwrap();
    assert_eq!(program.columns[0].kind, ColKind::Text);
    assert_eq!(program.columns[0].reference, None);
    let schema = options.output_schema(text).unwrap();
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
            events: vec![event],
            ..Default::default()
        },
        1,
    );
    let program = compile("events | fields text(data) as value", &opts(&[])).unwrap();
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
    let (_dir, fixture) = fixture();
    let answer = &rows(
        &fixture,
        "sessions | agg avg(cost) as mean, sum(cost / 3) as thirds, sum(cost) as spent",
    )[0];
    // 1, 3 and 5 USD: the mean is exact, and a third of each amount rounds
    // once per row in nano-USD (0.333333333 + 1 + 1.666666667).
    assert_eq!(answer["mean"].to_string(), "3", "{answer}");
    assert_eq!(answer["thirds"].to_string(), "3", "{answer}");
    assert_eq!(answer["spent"].to_string(), "9", "{answer}");
    let one = rows(
        &fixture,
        "sessions where cost = 3.000000000usd | fields id, cost / 7 as seventh",
    );
    assert_eq!(one.len(), 1);
    assert_eq!(one[0]["seventh"].to_string(), "0.428571429");
}
