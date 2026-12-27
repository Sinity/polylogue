//! Query-language behavior over the archive built through the real loop.
use polylogue_store::query::{Options, Param, QueryError, compile};
use polylogue_store::{Reader, SqlValue};
use polylogue_testkit::short;
use serde_json::{Value, json};
use std::collections::BTreeSet;

fn options() -> Options {
    Options {
        clock: query_language::time::Clock::new(
            jiff::Timestamp::from_millisecond(1_791_453_600_000).unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::get("Europe/Warsaw").unwrap(),
                jiff::civil::Time::constant(4, 0, 0, 0),
            )
            .unwrap(),
        ),
        origins: polylogue_sources::origin::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect(),
        page_size: None,
        random_seed: Some(7),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: Some(polylogue_model::Author::Operator.to_string()),
        fields: vec![],
        conversation_session: None,
    }
}
fn values(params: &[Param]) -> Vec<SqlValue> {
    params
        .iter()
        .map(|p| match p {
            Param::Int(n) => SqlValue::Int(*n),
            Param::Real(n) => SqlValue::Real(*n),
            Param::Text(s) => SqlValue::Text(s.clone()),
        })
        .collect()
}
fn run(reader: &Reader<'_>, text: &str) -> Result<Value, QueryError> {
    let program = compile(text, &options())?;
    let mut rows = reader
        .query_rows(&program)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    for row in &mut rows {
        polylogue_store::query::execute::present(&program, row)
            .unwrap_or_else(|error| panic!("{text}: {error}"));
    }
    Ok(json!({"rows": rows, "outcome": if rows.is_empty() {"empty"} else {"rows"}}))
}
fn q(reader: &Reader<'_>, text: &str) -> Value {
    run(reader, text).unwrap_or_else(|e| panic!("{text}: {e}"))
}
fn rows(value: &Value) -> &[Value] {
    value["rows"].as_array().unwrap()
}
fn s(value: &Value) -> String {
    short(value.as_str().unwrap_or(""))
}
fn ids(value: &Value) -> Vec<String> {
    rows(value)
        .iter()
        .map(|r| {
            s(if r["session"].is_string() {
                &r["session"]
            } else {
                &r["id"]
            })
        })
        .collect()
}
fn group_key(row: &Value) -> String {
    row.as_object()
        .unwrap()
        .iter()
        .find(|(key, _)| key.as_str() != "count")
        .map(|(_, v)| s(v))
        .unwrap()
}

/// A grouped result is rows. `limit`, `where` and `sort` after a
/// group act on the groups, never on the ungrouped rows.
fn a_grouped_result_is_rows(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let base = "tool_calls | group by action | count";
    let all: Vec<(String, u64)> = rows(&q(&r, base))
        .iter()
        .map(|g| (group_key(g), g["count"].as_u64().unwrap()))
        .collect();
    assert!(all.len() > 2, "{all:?}");
    let limited: Vec<String> = rows(&q(&r, &format!("{base} | limit 1")))
        .iter()
        .map(group_key)
        .collect();
    assert_eq!(limited, [all[0].0.clone()]);
    let mut big: Vec<String> = rows(&q(&r, &format!("{base} | where count >= 6")))
        .iter()
        .map(group_key)
        .collect();
    let mut want: Vec<String> = all
        .iter()
        .filter(|(_, c)| *c >= 6)
        .map(|(k, _)| k.clone())
        .collect();
    big.sort();
    want.sort();
    assert_eq!(big, want);
    let asc: Vec<u64> = rows(&q(&r, &format!("{base} | sort by count asc")))
        .iter()
        .map(|g| g["count"].as_u64().unwrap())
        .collect();
    assert_eq!(asc.len(), all.len());
    assert!(asc.windows(2).all(|w| w[0] <= w[1]), "{asc:?}");
}

/// Three-valued filters. `U where C`, `U where NOT C` and
/// `U where F:unknown` partition U; no row matches both `exists` and
/// `NOT exists`.
fn three_valued_filters_partition(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let all: BTreeSet<String> = ids(&q(&r, "kind:*")).into_iter().collect();
    assert_eq!(all.len(), 8);
    for (c, unknown) in [
        ("model:claude-fable-5-1", "model:unknown"),
        ("cost > 1", "cost:unknown"),
        ("repo:morrow", "repo:unknown"),
    ] {
        let yes: BTreeSet<String> = ids(&q(&r, &format!("kind:* {c}"))).into_iter().collect();
        let no: BTreeSet<String> = ids(&q(&r, &format!("kind:* NOT {c}")))
            .into_iter()
            .collect();
        let unk: BTreeSet<String> = ids(&q(&r, &format!("kind:* {unknown}")))
            .into_iter()
            .collect();
        assert!(
            yes.is_disjoint(&no) && yes.is_disjoint(&unk) && no.is_disjoint(&unk),
            "{c}: overlap {yes:?} {no:?} {unk:?}"
        );
        let union: BTreeSet<String> = yes.union(&no).chain(&unk).cloned().collect();
        assert_eq!(
            union, all,
            "{c}: the three results do not cover every session"
        );
    }
    let top: BTreeSet<String> = ids(&q(&r, "sessions where physical:true"))
        .into_iter()
        .collect();
    // Every one of Morrow's eight sessions is a physical session.
    assert_eq!(top, all);
    let has: BTreeSet<String> = ids(&q(
        &r,
        "sessions where physical:true exists tool_calls(outcome:error)",
    ))
    .into_iter()
    .collect();
    let hasnt: BTreeSet<String> = ids(&q(
        &r,
        "sessions where physical:true NOT exists tool_calls(outcome:error)",
    ))
    .into_iter()
    .collect();
    assert!(has.is_disjoint(&hasnt), "{has:?} {hasnt:?}");
    // The rest have no failing call but a call whose outcome is unknown:
    // `exists` is unknown for them, so neither form returns them.
    let unknown: BTreeSet<String> = ids(&q(
        &r,
        "sessions where physical:true exists tool_calls(outcome:unknown)",
    ))
    .into_iter()
    .filter(|s| !has.contains(s))
    .collect();
    assert_eq!(
        has.union(&hasnt)
            .chain(&unknown)
            .cloned()
            .collect::<BTreeSet<_>>(),
        top,
        "{has:?} {hasnt:?} {unknown:?}"
    );
    assert!(hasnt.is_disjoint(&unknown), "{hasnt:?} {unknown:?}");
}

/// Defaults are bound once, from the selection's top-level conditions. A
/// condition every row satisfies, nested where it is not a top-level
/// condition, leaves the rows unchanged.
fn a_nested_condition_does_not_drop_a_default(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let count = |text: &str| rows(&q(&r, text))[0]["count"].as_u64().unwrap();
    assert_eq!(count("tool_calls | agg count"), 37);
    assert_eq!(
        count("tool_calls where (action:shell OR NOT action:shell) | agg count"),
        37
    );
    assert_eq!(
        count("tool_calls where NOT NOT (action:* OR action:shell) | agg count"),
        37
    );
    // The same field at the top level, or `F:*`, drops the default: the
    // code-mode wrappers whose commands are counted come back.
    let every_call = count("tool_calls where action:* | agg count");
    // 37 calls plus the 5 `exec` wrappers (3 in #5, 2 in #6; FACTS.md).
    assert_eq!(every_call, 42);
    assert_eq!(
        count("tool_calls where (action:shell OR NOT action:shell) action:* | agg count"),
        every_call
    );
    // A `| where` straight after the source is part of the selection and
    // binds its defaults as the source does; one after another stage
    // filters that stage's rows and binds none.
    assert_eq!(count("tool_calls | where action:* | agg count"), every_call);
    assert_eq!(
        count("tool_calls | limit 100 | where action:* | agg count"),
        37
    );
    let chrono = |text: &str| rows(&q(&r, text)).len();
    let human = r#"messages where written_by:human "chrono""#;
    assert_eq!(chrono(human), 2);
    for nested in [
        "(duplicate:true OR NOT duplicate:true)",
        // `active` is three-valued: the tautology names its unknown too.
        "(active:true OR NOT active:true OR active:unknown)",
        "NOT (kind:subagent AND kind:main)",
    ] {
        assert_eq!(chrono(&format!("{human} {nested}")), 2, "{nested}");
    }
    assert_eq!(chrono(&format!("{human} duplicate:*")), 2);
}

/// A value outside a field's closed set is refused, never an empty
/// answer; every value of the set, `*` and `unknown` (where allowed) pass.
fn a_value_outside_a_closed_set_is_refused(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let options = options();
    let catalog = polylogue_query::catalog::catalog(&options.origins);
    // A value of another unit's field of the same name, and the unit that has it.
    for (bad, unit, field, elsewhere) in [
        (
            "sessions where outcome:error",
            "sessions",
            "outcome",
            Some("tool_calls"),
        ),
        (
            "tool_calls where outcome:solved",
            "tool_calls",
            "outcome",
            Some("sessions"),
        ),
        (
            "deliveries where outcome:ok",
            "deliveries",
            "outcome",
            Some("tool_calls"),
        ),
        ("messages where role:asistant", "messages", "role", None),
        (
            "kind:continuation",
            "sessions",
            "kind",
            Some("session_links"),
        ),
        ("kind:mian", "sessions", "kind", None),
        ("feed where since:7d", "feed", "since", None),
    ] {
        let f = run(&r, bad)
            .map(|v| panic!("{bad} was answered ({}) instead of refused", v["outcome"]))
            .unwrap_err();
        assert_eq!(
            f.kind().as_str(),
            query_language::ErrorKind::BadValue.code(),
            "{bad}"
        );
        let detail = f.detail().unwrap();
        assert_eq!(detail["kind"], "bad_value");
        assert_eq!(detail["position"], bad.rfind(':').unwrap() + 1);
        let values = &catalog.field(unit, field).unwrap().values;
        assert!(
            !values.is_empty(),
            "{unit}.{field} has a closed declaration"
        );
        let value = bad.rsplit_once(':').unwrap().1;
        let accepting = catalog.units_accepting(value);
        let mut message = format!("`{field}` on `{unit}` is one of: {}", values.join(", "));
        if !accepting.is_empty() {
            message.push_str(&format!(
                "; `{value}` is a value of {}",
                accepting.join(", ")
            ));
        }
        assert_eq!(
            detail["message"], message,
            "{bad}: complete closed set and qualified value locations"
        );
        if let Some(elsewhere) = elsewhere {
            assert!(
                accepting.contains(&format!("{elsewhere}.{field}")),
                "{bad}: missing {elsewhere}.{field}"
            );
        }
    }
    // Every value of every closed set, `*`, and `unknown` where the set
    // has it, runs as a query.
    let mut ran = 0;
    for field in polylogue_query::fields::FIELDS {
        let Some(values) = field.values else {
            continue;
        };
        let unit = field.unit.name();
        for value in values.iter().chain(["*"].iter()) {
            let text = format!("{unit} where {}:{value}", field.name);
            if let Err(f) = run(&r, &text) {
                assert!(
                    f.kind() == polylogue_model::Code::NotBuilt,
                    "{text} refused: {} {}",
                    f.kind().as_str(),
                    f
                );
            }
            ran += 1;
        }
    }
    assert!(ran > 50, "{ran}");
}

/// The turns unit on Morrow: a turn's identity is one of its messages, its
/// span is ordered, and the prompts the turns count add up to the human
/// prompts.
fn turns_count_every_human_prompt_once(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let turns = q(&r, "turns | limit 1000");
    let ts = rows(&turns);
    assert!(!ts.is_empty(), "{turns}");
    for t in ts {
        let id = s(&t["id"]);
        assert!(!id.is_empty(), "{t}");
        let one = q(&r, &format!("messages where id:{id}"));
        assert_eq!(rows(&one).len(), 1, "turn id {id} is a message: {t}");
        if let (Some(a), Some(b)) = (t["start"].as_i64(), t["end"].as_i64()) {
            assert!(a <= b, "{t}");
        }
        assert!(
            matches!(s(&t["path"]).as_str(), "active" | "unknown"),
            "{t}"
        );
    }
    // Every on-path human prompt is counted in exactly one turn.
    let burst: u64 = ts.iter().map(|t| t["burst"].as_u64().unwrap_or(0)).sum();
    let prompts = q(&r, "messages where written_by:human | agg count");
    assert_eq!(
        Some(burst),
        rows(&prompts).first().and_then(|g| g["count"].as_u64()),
        "{prompts}"
    );
    // The session prefix narrows them.
    let scoped = q(&r, "turns where session.kind:main | agg count");
    assert!(!rows(&scoped).is_empty(), "{scoped}");
}

/// A cursor carries its order values as text, so every sort key whose
/// values are bytes is declared as one, which a continuation binds back as
/// bytes.
fn every_sort_key_holding_bytes_is_declared_as_bytes(pool: &polylogue_store::ReadPool) {
    let reader = pool.reader().unwrap();
    let opts = options();
    let mut checked = 0;
    for unit in polylogue_query::units::UNITS {
        let queries = std::iter::once(unit.name.to_owned()).chain(
            polylogue_store::query::fields::FieldId::ALL
                .iter()
                .filter(|id| {
                    id.declaration().unit == unit.unit
                        && polylogue_store::query::fields::rule(**id).sql.is_some()
                })
                .map(|id| format!("{} | sort by {}", unit.name, id.declaration().name)),
        );
        for query in queries {
            let Ok(program) = polylogue_store::query::compile(&query, &opts) else {
                continue;
            };
            if program.order.is_empty() {
                continue;
            }
            let bytes = program
                .order
                .iter()
                .filter(|key| !key.bytes)
                .map(|key| format!("typeof(\"{}\") = 'blob'", key.column))
                .collect::<Vec<_>>()
                .join(" OR ");
            if bytes.is_empty() {
                checked += 1;
                continue;
            }
            let mut params = values(&program.params);
            // The page's row limit.
            params.push(SqlValue::Int(i64::MAX));
            let rows = reader
                .with_clock(&program.clock, || {
                    reader.query(
                        &format!(
                            "SELECT count(*) AS n FROM ({}) WHERE {bytes}",
                            program.statements.page(
                                &program.order,
                                program.params.len(),
                                None,
                                false,
                                polylogue_store::query::PageColumns::All,
                            )
                        ),
                        &params,
                    )
                })
                .unwrap_or_else(|e| panic!("{query}: {e}"));
            assert_eq!(rows[0]["n"], 0, "{query}");
            checked += 1;
        }
    }
    assert!(checked > 100, "{checked}");
}

fn shared_prefix_text_mode_selects_prefixes_while_a_word_stays_exact(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    assert!(rows(&q(&reader, "messages where chron")).is_empty());
    let partial = q(&reader, "messages where chron*");
    let full = q(&reader, "messages where chrono");
    assert!(!rows(&full).is_empty());
    let matches = rows(&partial);
    for row in rows(&full) {
        assert!(matches.iter().any(|candidate| candidate["id"] == row["id"]));
    }
}

fn repo_condition_matches_ssh_and_https_spellings_of_one_repository(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    for remote in [
        "https://github.com/op/morrow",
        "git@github.com:op/morrow.git",
    ] {
        let found = ids(&q(
            &reader,
            &format!(r#"sessions where physical:true origin:codex repo:"{remote}" | sort by id"#),
        ));
        assert_eq!(found, ["#5", "#6"], "{remote}");
    }
}

fn search_terms_split_on_tab_and_newline(pool: &polylogue_store::ReadPool) {
    let reader = pool.reader().unwrap();
    for sep in [" ", "\t", "\n"] {
        let found = ids(&q(&reader, &format!("sessions where chrono{sep}time")));
        let expected = ids(&q(&reader, "sessions where chrono AND time"));
        assert!(expected.contains(&"#2".to_owned()));
        assert_eq!(found, expected);
    }
}

/// `FACTS.md`, reference links: the prompt that names another session.
fn reference_links_say_how_each_was_found(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let found = q(&r, "session_links where kind:reference");
    let [link] = rows(&found) else {
        panic!("one reference link: {found}");
    };
    assert_eq!(
        (s(&link["parent"]), s(&link["child"])),
        ("#4".into(), "#2".into())
    );
    assert_eq!(link["reason"], "mention");
    assert_eq!(link["evidence"], "a session named in the message's text");
}

pub(super) fn morrow_query_meaning(pool: &polylogue_store::ReadPool) {
    super::counts::counting_ranked_rows_does_not_sort_the_answer(pool);
    super::counts::counting_fused_rows_does_not_sort_the_answer(pool);
    super::counts::counts_preserve_selected_rows_across_limits_offsets_and_shapes(pool);
    super::metadata::stored_counts_match_morrow_after_the_real_loop(pool);
    super::super::morrow_examples::codex_message_counts_include_script_commands(pool);
    a_grouped_result_is_rows(pool);
    let reader = pool.reader().unwrap();
    assert_eq!(
        ids(&q(
            &reader,
            "sessions where physical:true harness:codex-tui | sort by id"
        )),
        ["#5", "#6"]
    );
    assert!(rows(&q(&reader, "sessions where harness:codex")).is_empty());
    assert_eq!(
        ids(&q(&reader, "sessions where origin:chatgpt harness:unknown")),
        ["#7"]
    );
    let known = q(&reader, "tool_calls where result_at.time_quality:intrinsic");
    assert!(!rows(&known).is_empty());
    assert_eq!(
        rows(&known).len(),
        rows(&q(&reader, "tool_calls where result_at:known")).len()
    );
    drop(reader);
    three_valued_filters_partition(pool);
    a_nested_condition_does_not_drop_a_default(pool);
    a_value_outside_a_closed_set_is_refused(pool);
    turns_count_every_human_prompt_once(pool);
    every_sort_key_holding_bytes_is_declared_as_bytes(pool);
    reference_links_say_how_each_was_found(pool);
    shared_prefix_text_mode_selects_prefixes_while_a_word_stays_exact(pool);
    repo_condition_matches_ssh_and_https_spellings_of_one_repository(pool);
    search_terms_split_on_tab_and_newline(pool);
}

#[test]
fn aggregate_schema_lists_the_emitted_unknown_columns() {
    for unit in ["sessions", "turns"] {
        let text = format!("{unit} | agg sum(input_tokens), avg(input_tokens)");
        let declared = options().bindings().output_schema(&text).unwrap();
        assert_eq!(
            declared
                .fields
                .iter()
                .filter(|f| f.name == "partial_input_tokens"
                    && f.kind == query_language::catalog::FieldKind::Number)
                .count(),
            1
        );
    }
    for function in ["count", "sum", "p95"] {
        let text = format!("messages | agg {function}(input_tokens)");
        let declared = options().bindings().output_schema(&text).unwrap();
        let actual = compile(&text, &options()).unwrap();
        let field = declared
            .fields
            .iter()
            .find(|f| f.name == "unknown_input_tokens")
            .unwrap();
        assert_eq!(field.kind, query_language::catalog::FieldKind::Number);
        assert!(
            actual
                .columns
                .iter()
                .any(|c| c.name == field.name && c.kind == polylogue_query::ColKind::Number)
        );
    }
}
