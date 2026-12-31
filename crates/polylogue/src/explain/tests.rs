use super::*;

fn answer(
    subject: &str,
    unit: Option<&str>,
    page_size: Option<u64>,
    cursor: Option<&str>,
) -> Result<Value, Failure> {
    let topic = if subject == "syntax" {
        "query"
    } else {
        subject
    };
    help(
        &json!({"topic":topic,"unit":unit,"page_size":page_size}),
        cursor,
    )
}

fn explain(expression: Option<&str>) -> crate::test_daemon::Call {
    crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":expression,"explain":true}),
    )
}

#[test]
fn declaration_pages_preserve_every_entry() {
    for subject in ["syntax", "units", "fields", "transforms", "capabilities"] {
        let expected = entries(subject, None).unwrap();
        let mut seen = Vec::new();
        let mut cursor = None;
        loop {
            let page = answer(subject, None, Some(1), cursor.as_deref()).unwrap();
            assert_eq!(page["subject"], subject);
            assert_eq!(page["total"], expected.len());
            assert!(page.get("syntax").is_none());
            seen.extend(page["entries"].as_array().unwrap().iter().cloned());
            let next = page["next"].as_str().map(str::to_owned);
            assert!(next.is_none() || next != cursor);
            cursor = next;
            if cursor.is_none() {
                break;
            }
            assert!(seen.len() <= expected.len());
        }
        assert_eq!(seen, expected);
    }
    let page = answer("fields", Some("messages"), Some(u64::MAX), None).unwrap();
    assert_eq!(
        page["entries"].as_array().unwrap().len(),
        fields::names(Unit::Messages).count()
    );
    let refusal = |result: Result<Value, crate::daemon::Failure>| result.unwrap_err().error.message;
    assert_eq!(
        refusal(answer("fields", None, Some(0), None)),
        "page_size must be positive so the declarations can advance"
    );
    assert_eq!(
        refusal(answer("fields", None, None, Some("units//1"))),
        "cursor belongs to another subject or is invalid"
    );
    assert_eq!(
        refusal(answer("fields", Some("bananas"), None, None)),
        "unknown unit \"bananas\""
    );
    let capabilities = entries("capabilities", None).unwrap();
    let views: Vec<_> = capabilities
        .iter()
        .filter(|v| v["kind"] == "read_view")
        .map(|v| v["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        views,
        [
            "transcript",
            "dialogue",
            "overview",
            "context",
            "tree",
            "changes",
            "live",
            "time",
            "raw",
            "trace",
            "compare",
            "contents"
        ]
    );
}

#[test]
fn syntax_lists_time_functions_and_the_sort_transform_and_distinct_count() {
    let page = answer("syntax", None, None, None).unwrap();
    let keywords = page["entries"][0]["keywords"].as_array().unwrap();
    for function in [
        "day",
        "hour",
        "week",
        "weekday",
        "month",
        "month_day",
        "program",
    ] {
        assert!(keywords.contains(&json!(function)), "missing {function}");
    }
    assert!(
        page["entries"][0]["transforms"]
            .as_array()
            .unwrap()
            .contains(&json!("sort by"))
    );
    assert!(
        page["entries"][0]["aggregates"]
            .as_array()
            .unwrap()
            .contains(&json!("count_distinct"))
    );
}

#[test]
fn query_explanation_uses_archive_definitions_session_and_day_without_writes() {
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::get("Pacific/Kiritimati").unwrap(),
        jiff::civil::Time::constant(7, 30, 0, 0),
    )
    .unwrap();
    let w = crate::test_daemon::start_with_clock_and_day(
        "synthetic query explanation",
        polylogue_model::WallClock::fixed("2026-10-29T08:00:00Z".parse().unwrap()),
        day,
    );
    let save = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":"self","steps":[{"verb":"save","name":"mine"}]}),
    )
    .id("save-explain");
    let caller = polylogue_model::authorship::Authorship {
        author: polylogue_model::Author::Agent(Some(
            polylogue_model::SessionId::parse("claude-code:s1").unwrap(),
        )),
        via: polylogue_model::authorship::Channel::Mcp,
    };
    let as_caller = |call: crate::test_daemon::Call| {
        call.authorship(caller.clone())
            .calling_session("claude-code:s1")
    };
    crate::test_answers::ok(as_caller(save).answer(&w.daemon));
    let kept = crate::test_answers::step(
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection":"sessions","steps":[{"verb":"save"}]}),
        )
        .id("keep-explain")
        .answer(&w.daemon),
    );
    let crate::protocol::line::StepAnswer::Saved(kept) = kept else {
        panic!("expected saved result")
    };
    let position = w.daemon.reads.reader().unwrap().read_position().unwrap();
    for expression in [
        "tool_calls where outcome:error | group by session | count".to_owned(),
        "sessions where exists tool_calls(outcome:error)".into(),
        "messages where written_by:human chrono".into(),
        "sessions where cost:unknown".into(),
        "tool_calls | union (outcome:error)".into(),
        "sessions | tool_calls | union (outcome:error)".into(),
        "query:mine".into(),
        kept.saved_rows.result.clone(),
    ] {
        let result =
            crate::test_answers::ok(as_caller(explain(Some(&expression))).answer(&w.daemon));
        let explanation = &result["reply"]["plan"]["explanation"];
        let program = &explanation["program"];
        // A unit's rows are read key first; a derived relation whole.
        let statements = &program["statements"];
        let selecting = match statements["kind"].as_str().unwrap() {
            "keyed" => &statements["keys"],
            "derived" => &statements["rows"],
            kind => panic!("{expression}: {kind}"),
        };
        assert!(!selecting.as_str().unwrap().is_empty(), "{expression}");
        assert!(explanation["parsed"].is_object());
        let clock: query_language::time::ClockWire =
            serde_json::from_value(program["clock"].clone()).unwrap();
        assert_eq!(
            clock.now,
            "2026-10-29T08:00:00Z".parse::<jiff::Timestamp>().unwrap()
        );
        assert_eq!(clock.day.zone, "Pacific/Kiritimati");
        assert_eq!(clock.day.start, jiff::civil::Time::constant(7, 30, 0, 0));
        assert!(program["incomplete"].is_array());
        assert!(program["params"].is_array());
        if expression == "query:mine" {
            assert_eq!(program["definitions"][0]["name"], "mine");
            assert!(program["params"].to_string().contains("claude-code:s1"));
        }
        if expression.starts_with("tool_calls") {
            assert_eq!(explanation["units"], json!(["tool_calls"]));
        }
        if expression.contains("exists") || expression.starts_with("sessions |") {
            assert_eq!(explanation["units"], json!(["sessions", "tool_calls"]));
        }
    }
    // No archive file gained a commit. The index's own counter is left
    // out: its background work (the saves taken in, summaries, search)
    // commits whenever it runs.
    let after = w.daemon.reads.reader().unwrap().read_position().unwrap();
    assert_eq!(
        (after.inputs, after.authored, after.queries),
        (position.inputs, position.authored, position.queries)
    );
    let none = crate::test_answers::ok(explain(None).answer(&w.daemon));
    assert_eq!(none["reply"]["form"], "none");
    assert!(none["reply"]["plan"].is_null());
    for expression in [
        Some(""),
        Some("messages where nonsense:x"),
        Some("bananas where role:user"),
    ] {
        assert!(
            matches!(
                (explain(expression)).answer(&w.daemon),
                command_surface::Answer {
                    outcome: command_surface::Outcome::Error(_),
                    ..
                }
            ),
            "{expression:?}"
        );
    }
}

#[test]
fn fields_expose_their_construct() {
    let page = answer("fields", Some("sessions"), Some(1000), None).unwrap();
    let field = page["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "clustered_time")
        .unwrap();
    assert_eq!(field["construct"], "session_span");
    let declarations: Vec<_> = page["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["construct_declaration"]["name"] == "session_span")
        .collect();
    assert_eq!(declarations.len(), 1);
    assert!(
        declarations[0]["construct_declaration"]
            .get("tests")
            .is_none()
    );
}

/// `help capabilities` (docs/interfaces.md, Operation table) publishes what
/// the MCP tool list leaves out: each command's and verb's unlisted
/// arguments and each command's answer schema.
#[test]
fn help_capabilities_lists_unlisted_arguments() {
    let w = crate::test_daemon::start("help capabilities");
    let page = crate::test_answers::ok(
        crate::test_daemon::Call::new("help", json!({"topic": "capabilities", "page_size": 1000}))
            .answer(&w.daemon),
    );
    assert_eq!(page["next"], Value::Null);
    let entries = page["entries"].as_array().unwrap();
    let entry = |kind: &str, name: &str| {
        entries
            .iter()
            .find(|entry| entry["kind"] == kind && entry["name"] == name)
            .unwrap_or_else(|| panic!("no {kind} {name}"))
    };
    let rows = entry("command", "rows");
    assert_eq!(rows["tool"], "polylogue_read");
    assert_eq!(rows["unlisted"], json!(["references", "picked"]));
    assert!(rows["arguments"]["properties"]["steps"].is_object());
    assert!(rows["answer"].is_object());
    assert_eq!(
        entry("command", "status")["unlisted"],
        json!(["verify", "index", "manifest", "watch"])
    );
    assert_eq!(entry("command", "status")["tool"], "polylogue_read");
    assert_eq!(entry("verb", "read")["unlisted"], json!(["delivery"]));
    assert_eq!(
        entry("verb", "brief")["unlisted"],
        json!(["mentions", "source"])
    );
    assert_eq!(entry("verb", "tag")["signature"], "tag(name)");
    let envelope = entries
        .iter()
        .find(|entry| entry["kind"] == "answer")
        .unwrap();
    assert_eq!(
        envelope["schema"],
        schemars::schema_for!(command_surface::Answer<Value>).to_value()
    );
}

#[test]
fn transforms_subject_lists_the_pipe_stages() {
    let page = answer("transforms", None, Some(100), None).unwrap();
    let completions: Vec<_> = page["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["completion"].as_str())
        .collect();
    for stage in ["where", "sort by", "group by"] {
        assert!(completions.contains(&stage), "{completions:?}");
    }
}

#[test]
fn transforms_list_every_measure_with_its_help() {
    let entries = entries("transforms", None).unwrap();
    for m in crate::daemon::measure::MEASURES {
        let name = format!("measure {}", m.name);
        let entry = entries
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap_or_else(|| panic!("{name} is not listed"));
        assert_eq!(entry["help"], m.help);
    }
}

#[test]
fn help_for_a_unit_opens_its_field_catalog() {
    let page = answer("tool_calls", None, Some(1000), None).unwrap();
    assert_eq!(
        page,
        answer("fields", Some("tool_calls"), Some(1000), None).unwrap()
    );
    assert!(
        page["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["name"] == "tool")
    );
}

#[test]
fn help_topics_print_declared_registries() {
    for (topic, expected) in [
        ("read", "tools:full"),
        ("read", "spawns:card|full|N"),
        ("read", "dialogue"),
        ("origins", "codex"),
        ("derived", "session_span"),
        ("settings", "browser.actions"),
        ("channels", "codex_app_server"),
        ("kinds", "highlight"),
        ("keys", "Tab mark"),
        (
            "saved",
            polylogue_model::saved_queries::SHIPPED_QUERIES[0].name,
        ),
    ] {
        let page = help(&json!({"topic":topic,"page_size":10000}), None).unwrap();
        let text = print(
            &serde_json::from_value(page).unwrap(),
            command_surface::TextStyle::Plain,
        );
        assert!(text.contains(expected), "{topic} missing {expected}");
    }
}

#[test]
fn help_all_json_lists_every_operation_and_step_schema() {
    let all = help(&json!({"all":true}), None).unwrap();
    let entries = all["capabilities"].as_array().unwrap();
    for op in commands::declarations().descriptions() {
        let row = entries
            .iter()
            .find(|e| e["kind"] == "command" && e["name"] == op.spec.name)
            .unwrap();
        assert!(row["arguments"].is_object(), "{}", op.spec.name);
        assert_eq!(row["answer"], op.output_schema, "{}", op.spec.name);
    }
    for verb in crate::protocol::verbs::declarations().verbs() {
        assert!(
            entries.iter().any(|row| row["kind"] == "verb"
                && row["name"] == verb.verb()
                && row["arguments"].is_object()),
            "{}",
            verb.verb()
        );
    }
}

#[test]
fn the_manual_lists_each_tool_with_its_operations_and_arguments() {
    let manual = text();
    assert!(manual.starts_with(card()));
    // Each operation is listed under its own tool's heading, which is the
    // last occurrence of the heading (the guide comes first).
    let section = |tool: crate::commands::ToolAccess| {
        let heading = format!("\n### `{}`\n", tool.name());
        let start = manual
            .rfind(&heading)
            .unwrap_or_else(|| panic!("{} has no section", tool.name()))
            + heading.len();
        let rest = &manual[start..];
        &rest[..rest.find("\n### `").unwrap_or(rest.len())]
    };
    for &tool in crate::commands::ToolAccess::ALL {
        let body = section(tool);
        for verb in crate::protocol::verbs::declarations().verbs() {
            if verb.offered_to_agents() && verb.access() == tool.surface() {
                let signature = verb.signature();
                assert!(body.contains(&signature), "{signature}");
                assert_eq!(manual.matches(&signature).count(), 1, "{signature}");
                for example in crate::protocol::verbs::examples(verb.verb()) {
                    assert!(body.contains(*example), "{example}");
                }
            }
        }
        for command in crate::mcp::operations(tool) {
            let cli = if command.cli == crate::commands::Cli::Line {
                "polylogue 'SELECTION' [VERB …]".to_owned()
            } else {
                format!("polylogue {}", command.cli_words().join(" "))
            };
            let prefix = format!("- `{}` (CLI `{cli}`): ", command.name);
            let line = body
                .lines()
                .find(|line| line.starts_with(&prefix))
                .unwrap_or_else(|| {
                    panic!(
                        "{} has no runnable CLI spelling under {}",
                        command.name,
                        tool.name()
                    )
                });
            // Every argument is named, unlisted ones included.
            let (_, named) = line.rsplit_once("; arguments: ").unwrap();
            let named: Vec<&str> = named.split(", ").collect();
            let input = &crate::commands::declarations()
                .descriptions()
                .iter()
                .find(|description| description.spec.name == command.name)
                .unwrap()
                .input_schema;
            for name in input["properties"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(name, _)| name)
            {
                if name != "request_id" {
                    assert!(named.contains(&name.as_str()), "{} {}", command.name, name);
                }
            }
        }
    }
}

#[test]
fn measure_reply_schemas_are_published() {
    let all = help(&json!({"all":true}), None).unwrap();
    let capabilities = all["capabilities"].as_array().unwrap();
    for m in crate::daemon::measure::MEASURES {
        let schema = &capabilities
            .iter()
            .find(|row| row["kind"] == "measure" && row["name"] == m.name)
            .unwrap()["reply_schema"];
        assert!(
            schema["type"] == "object" || schema["type"] == "array" || schema["oneOf"].is_array(),
            "{}: {schema}",
            m.name
        );
    }
}
