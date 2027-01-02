//! Each operation is declared once with its row; every surface reaches the
//! same typed operation through one `answer`.
mod feeds;
mod panics;
mod setting;
use super::*;

use polylogue_model::authorship::Channel;
use serde_json::json;

fn request(
    operation: &str,
    arguments: Value,
    request_id: &str,
) -> command_surface::RunnableRequest {
    let mut request = command_surface::RunnableRequest::new(operation, arguments, request_id);
    request.deadline = command_surface::Deadline::None;
    request
}

fn description(name: &str) -> &'static command_surface::OperationDescription {
    crate::commands::declarations()
        .descriptions()
        .iter()
        .find(|description| description.spec.name == name)
        .unwrap()
}

fn policy(name: &str, arguments: Value, channel: Channel) -> Result<Policy, Failure> {
    super::policy(crate::commands::command(name).unwrap(), &arguments, channel)
}

#[test]
fn typed_query_runs_through_one_answer_in_process_and_on_the_socket() {
    let daemon = crate::test_daemon::start("typed operation example");
    let envelope = request("rows", json!({"selection":"sessions"}), "query-example");
    let answer = crate::test_daemon::Call::from_request(&envelope).answer(&daemon.daemon);
    assert_eq!(answer.exit_code(), 0, "{answer:?}");
    let crate::protocol::line::LineAnswer::Listing(typed) =
        serde_json::from_value(answer.value().unwrap().clone()).unwrap()
    else {
        panic!("expected a listing")
    };
    assert_eq!(typed.rows().unwrap().len(), 1);
    let socket = crate::client::call_ready(&daemon.daemon.address(), &envelope).unwrap();
    assert_eq!(
        socket.value().unwrap()["reply"]["rows"],
        answer.value().unwrap()["reply"]["rows"]
    );
    assert_eq!(socket.value().unwrap()["reply"]["count"], 1);
}

#[test]
fn a_page_whose_count_runs_past_the_deadline_answers_rows_and_count_deferred() {
    use polylogue_store::fault::{self, Action};
    use std::time::Duration;

    // More sessions than the page holds, so only the count statement knows
    // how many there are.
    let daemon = crate::test_daemon::start_over_morrow(&|_| {});
    let socket = daemon.daemon.address().socket;

    let mut clipped = request(
        "rows",
        json!({"selection":"sessions | group by origin | count"}),
        "clipped",
    );
    clipped.budget_tokens = command_surface::TokenBudget::Tokens(5);
    fault::arm("query.count", "", Action::Record, 0, 1);
    let response = crate::client::call(&socket, &clipped).unwrap();
    let counted = fault::recorded("query.count");
    fault::clear();
    let page = &response.value().unwrap()["reply"];
    assert_eq!(page["rows"].as_array().unwrap().len(), 1);
    // This native-only fixture includes Claude Code and Codex.
    assert_eq!(page["count"], 2);
    assert!(page["next"].is_string());
    assert!(counted.is_empty());

    // The count of the population is held until the time left for it (the
    // deadline less the reply's fifth) has passed.
    let mut listing = request(
        "rows",
        json!({"selection":"sessions", "page_size":1}),
        "count-past-its-time",
    );
    listing.deadline = command_surface::Deadline::Milliseconds(1_000);
    fault::arm("query.count", "", Action::Hold, 0, 1);
    let answer = std::thread::scope(|scope| {
        let call = scope.spawn(|| crate::client::call(&socket, &listing));
        assert!(
            fault::wait_held_within(Duration::from_secs(60)),
            "the count never ran"
        );
        std::thread::sleep(Duration::from_millis(850));
        fault::release();
        call.join().unwrap()
    });
    fault::clear();
    daemon.assert_reads_released();
    let answer = answer.unwrap();
    let reply = &answer
        .value()
        .unwrap_or_else(|| panic!("the late count hid the completed page: {answer:?}"))["reply"];
    assert_eq!(reply["rows"].as_array().unwrap().len(), 1);
    assert!(reply["count"].is_null());
    assert!(reply["notes"].as_array().unwrap().contains(&json!(
        "count deferred; run 'sessions | count' on the same archive with no deadline"
    )));

    listing.deadline = command_surface::Deadline::None;
    let retry = crate::client::call(&socket, &listing).unwrap();
    let counted = &retry.value().expect("listing with an exact count")["reply"];
    assert_eq!(counted["rows"], reply["rows"]);
    assert!(counted["count"].as_u64().unwrap() > 1, "{counted}");
}

/// Under the default deadline a ready page leaves inside its class: the
/// count ends with the listing's page budget, long before the deadline.
#[test]
fn a_ready_page_under_the_default_deadline_is_not_held_for_its_count() {
    use polylogue_store::fault::{self, Action};
    use std::time::Duration;

    // More sessions than the page holds, so only the count statement knows
    // how many there are.
    let daemon = crate::test_daemon::start_over_morrow(&|_| {});
    let socket = daemon.daemon.address().socket;
    let mut listing = request(
        "rows",
        json!({"selection":"sessions", "page_size":1}),
        "count-past-its-class",
    );
    listing.deadline = command_surface::Deadline::Default;
    fault::arm("query.count", "", Action::Hold, 0, 1);
    let answer = std::thread::scope(|scope| {
        let call = scope.spawn(|| crate::client::call(&socket, &listing));
        assert!(
            fault::wait_held_within(Duration::from_secs(60)),
            "the count never ran"
        );
        // Past the listing's 250 ms page budget, well inside the two
        // seconds of its default deadline.
        std::thread::sleep(Duration::from_millis(400));
        fault::release();
        call.join().unwrap()
    });
    fault::clear();
    daemon.assert_reads_released();
    let answer = answer.unwrap();
    let reply = &answer
        .value()
        .unwrap_or_else(|| panic!("the count hid the completed page: {answer:?}"))["reply"];
    assert_eq!(reply["rows"].as_array().unwrap().len(), 1);
    assert!(reply["count"].is_null(), "{reply}");
    assert!(reply["notes"].as_array().unwrap().contains(&json!(
        "count deferred; run 'sessions | count' on the same archive with no deadline"
    )));
}

#[test]
fn typed_query_refuses_unknown_fields_and_another_operations_arguments() {
    let daemon = crate::test_daemon::start("typed operation refusal");
    for arguments in [
        json!({"author":"operator"}),
        json!({"paths":["some-input"]}),
        json!({"selection":42}),
    ] {
        let answer = crate::test_daemon::Call::new("rows", arguments)
            .channel(command_surface::Via::Mcp)
            .answer(&daemon.daemon);
        assert_eq!(answer.exit_code(), 2, "{answer:?}");
        assert!(answer.value().is_none());
    }
}

#[test]
fn status_operation_uses_its_typed_answer_on_the_shared_socket_path() {
    let daemon = crate::test_daemon::start("typed status example");
    let answer = crate::client::call_ready(
        &daemon.daemon.address(),
        &request("status", json!({}), "status-wire"),
    )
    .unwrap();
    assert_eq!(answer.exit_code(), 0, "{answer:?}");
    let status: crate::protocol::status::Answer =
        serde_json::from_value(answer.value().unwrap().clone()).unwrap();
    assert_eq!(status.pid, std::process::id());
    assert_eq!(status.version.polylogue, env!("CARGO_PKG_VERSION"));
    if let Some(counts) = status.store {
        assert_eq!(counts.totals.unwrap().messages, 1);
    }
    assert!(
        serde_json::from_value::<crate::protocol::status::Arguments>(json!({"author":"operator"}))
            .is_err()
    );
}

fn closed_argument_names(
    root: &serde_json::Value,
    schema: &serde_json::Value,
) -> std::collections::BTreeSet<String> {
    if let Some(reference) = schema["$ref"].as_str() {
        let pointer = reference.strip_prefix('#').expect("local schema reference");
        return closed_argument_names(
            root,
            root.pointer(pointer).expect("declared argument shape"),
        );
    }
    if let Some(branches) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(serde_json::Value::as_array)
    {
        return branches
            .iter()
            .flat_map(|branch| closed_argument_names(root, branch))
            .collect();
    }
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    schema["properties"]
        .as_object()
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default()
}

/// Every typed request refuses fields it does not declare.
#[test]
fn each_typed_request_is_closed() {
    for command in crate::commands::COMMANDS
        .iter()
        .filter(|command| command.operation().is_some())
    {
        let schema = &description(command.name).input_schema;
        closed_argument_names(schema, schema);
    }
}

#[test]
fn typed_sql_empty_rows_are_successful_empty_reads() {
    let daemon = crate::test_daemon::start("SQL operation example");
    let socket = crate::client::call(
        &daemon.daemon.address().socket,
        &request(
            "dev sql",
            json!({"statement": "SELECT 1 AS example WHERE 0"}),
            "sql-empty",
        ),
    )
    .unwrap();
    assert_eq!(socket.exit_code(), 1, "{socket:?}");
    assert_eq!(socket.http_status(), Some(200));
    assert_eq!(socket.value(), Some(&json!([])));
}

#[test]
fn the_socket_rejects_another_operations_arguments_before_execution() {
    let daemon = crate::test_daemon::start("typed socket validation");
    let answer = crate::client::call_ready(
        &daemon.daemon.address(),
        &request("status", json!({"query":"sessions"}), "bad-status-wire"),
    )
    .unwrap();
    assert!(matches!(
        answer,
        command_surface::Answer {
            outcome: command_surface::Outcome::Error(_),
            ..
        }
    ));
    assert_eq!(answer.http_status(), Some(400));
}

#[test]
fn typed_schema_selection_refuses_conflicting_origin_controls_on_the_socket() {
    let daemon = crate::test_daemon::start("typed schema selection");
    let answer = crate::client::call_ready(
        &daemon.daemon.address(),
        &request(
            "dev schema infer",
            json!({"origin":"claude-code", "all":true}),
            "schema-selection-wire",
        ),
    )
    .unwrap();
    assert_eq!(answer.http_status(), Some(400));
    assert!(matches!(
        answer,
        command_surface::Answer {
            outcome: command_surface::Outcome::Error(_),
            ..
        }
    ));
}

#[test]
fn local_schema_output_path_stays_out_of_the_typed_request() {
    let (_, _, arguments) = crate::cli::request_arguments(&[
        "polylogue",
        "dev",
        "schema",
        "infer",
        "--all",
        "--to",
        "/synthetic/schema.json",
    ])
    .unwrap();
    assert!(arguments.get("to").is_none());
    assert!(
        serde_json::from_value::<crate::protocol::schema::InferArguments>(Value::Object(arguments))
            .is_ok()
    );
}

#[test]
fn typed_setting_catalog_is_a_real_table_answer() {
    let daemon = crate::test_daemon::start("typed settings catalog example");
    let raw = crate::test_daemon::call(&daemon.daemon, "set", json!({}));
    let Some(data) = raw.value().cloned() else {
        panic!("catalog producer failed: {raw:?}");
    };
    let _: crate::protocol::setting::Answer =
        serde_json::from_value(data).expect("catalog producer emits its declared answer");
    let answer = crate::test_daemon::Call::new("set", json!({})).answer(&daemon.daemon);
    let catalog: Vec<polylogue_model::settings::SettingValue> = serde_json::from_value(
        answer
            .value()
            .unwrap_or_else(|| panic!("catalog failed: {answer:?}"))
            .clone(),
    )
    .unwrap();
    assert!(
        catalog
            .iter()
            .any(|current| current.key == "browser.actions")
    );
    let wrong_type =
        crate::test_daemon::Call::new("set", json!({"key":"browser.actions", "machine":true}))
            .answer(&daemon.daemon);
    assert!(wrong_type.value().is_none(), "{wrong_type:?}");
    let all_hosts =
        crate::test_daemon::Call::new("set", json!({"machine":"*"})).answer(&daemon.daemon);
    assert_eq!(
        all_hosts
            .failure()
            .and_then(|failure| failure.code.as_deref()),
        Some("bad_value"),
        "{all_hosts:?}"
    );
}

#[test]
fn typed_import_uses_the_same_path_and_answer_schema() {
    let relative = std::path::Path::new("relative.json");
    assert!(resolve_path(None, relative, "import path").is_err());
    assert_eq!(
        resolve_path(
            Some(std::path::Path::new("/synthetic/native")),
            relative,
            "import path"
        )
        .unwrap(),
        std::path::PathBuf::from("/synthetic/native/relative.json")
    );
    let daemon = crate::test_daemon::start("relative import refusal");
    let refused = crate::test_daemon::Call::new("import", json!({"paths":["relative.json"]}))
        .channel(command_surface::Via::Mcp)
        .answer(&daemon.daemon);
    assert_eq!(
        refused
            .failure()
            .and_then(|failure| failure.code.as_deref()),
        Some("bad_request"),
        "{refused:?}"
    );
    let schema = &description("import").output_schema;
    let defs = &schema["$defs"];
    assert!(
        defs["Answer"]["anyOf"]
            .as_array()
            .unwrap()
            .contains(&json!({"$ref": "#/$defs/ImportReport"}))
    );
    let report = &defs["ImportReport"];
    let fields = &report["properties"];
    let required = report["required"].as_array().unwrap();
    for field in [
        "packages",
        "refused",
        "members",
        "imported",
        "already_stored",
    ] {
        assert_eq!(fields[field]["type"], "array", "{field}");
        assert!(required.contains(&json!(field)), "{field}");
    }
    assert!(required.contains(&json!("work")));
    assert_eq!(fields["work"]["$ref"], "#/$defs/Report");
    assert!(defs["Report"]["properties"]["authored"].is_object());
    assert_eq!(fields["dry_run"]["type"], "boolean");
    assert_eq!(fields["record_outcomes"]["type"], "array");
    for field in [
        "dry_run",
        "record_outcomes",
        "packs",
        "readable",
        "position",
    ] {
        assert!(fields[field].is_object(), "{field}");
        assert!(!required.contains(&json!(field)), "{field}");
    }
    assert!(
        policy(
            "import",
            json!({"paths":[],"author":"operator"}),
            Channel::Mcp
        )
        .is_err()
    );
}

#[test]
fn mixed_setting_reads_use_scope_fences_from_the_decoded_request() {
    assert!(crate::commands::command("set").unwrap().writes);
    let read = policy("set", json!({}), Channel::Web).unwrap();
    let write = policy(
        "set",
        json!({"key":"browser.actions","value":"on"}),
        Channel::Web,
    )
    .unwrap();
    // A read takes a read scope and keeps the caller's read deadline; a
    // write keeps its result instead of inheriting one.
    assert!(!read.changes_archive && read.bound == ReadTimeLimit::Whole);
    assert!(write.changes_archive && write.bound == ReadTimeLimit::None);
}

#[test]
fn typed_write_identity_comes_from_the_request_on_every_surface() {
    for surface in [Channel::Cli, Channel::Web, Channel::Mcp] {
        assert!(policy("set", json!({}), surface).is_ok());
        assert!(
            policy(
                "set",
                json!({"key":"browser.actions","request_id":"in-arguments"}),
                surface
            )
            .is_err()
        );
    }
    let daemon = crate::test_daemon::start("write identity from the request");
    let written =
        crate::test_daemon::Call::new("set", json!({"key":"browser.actions","value":"on"}))
            .id("write-request-id")
            .by_operator()
            .answer(&daemon.daemon);
    crate::test_answers::ok(written);
    assert!(
        daemon
            .daemon
            .reads
            .reader()
            .unwrap()
            .user_request("write-request-id")
            .unwrap()
            .is_some()
    );
}

#[test]
fn measurement_answers_keep_resolved_context_on_shared_socket() {
    let daemon = crate::test_daemon::start_with_clock(
        "measurement source example",
        polylogue_model::WallClock::fixed("2026-03-01T12:00:00Z".parse().unwrap()),
    );
    for (text, paged) in [
        ("sessions | measure usage", false),
        ("sessions | measure time", true),
    ] {
        let answer = crate::client::call_ready(
            &daemon.daemon.address(),
            &request(
                "rows",
                json!({"selection":text}),
                &format!("measurement-context-{paged}"),
            ),
        )
        .unwrap();
        let value = answer
            .value()
            .unwrap_or_else(|| panic!("{text}: {answer:?}"));
        let value = &value["reply"];
        let typed: crate::protocol::query::Answer = serde_json::from_value(value.clone()).unwrap();
        match &typed {
            crate::protocol::query::Answer::Measure(measure) => {
                assert!(!paged);
                assert_eq!(
                    measure.resolved.context.ran_at.to_string(),
                    "2026-03-01T12:00:00Z"
                );
            }
            crate::protocol::query::Answer::PagedMeasure(measure) => {
                assert!(paged);
                assert_eq!(
                    measure.resolved.context.ran_at.to_string(),
                    "2026-03-01T12:00:00Z"
                );
                for field in ["count", "next"] {
                    let mut missing = value.clone();
                    missing.as_object_mut().unwrap().remove(field);
                    assert!(
                        serde_json::from_value::<crate::protocol::query::Answer>(missing).is_err(),
                        "paged measurement requires {field}, even when null"
                    );
                }
            }
            _ => panic!("unexpected measurement answer: {typed:?}"),
        }
        assert_eq!(serde_json::to_value(&typed).unwrap(), *value);
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove("resolved");
        assert!(serde_json::from_value::<crate::protocol::query::Answer>(missing).is_err());
        let mut unknown = value.clone();
        unknown["caller_supplied_source"] = json!(true);
        assert!(serde_json::from_value::<crate::protocol::query::Answer>(unknown).is_err());
    }
    for schema in [
        schemars::schema_for!(crate::protocol::query::Measure).to_value(),
        schemars::schema_for!(crate::protocol::query::PagedMeasure).to_value(),
    ] {
        assert!(schema["properties"]["resolved"].is_object());
        assert!(
            schema["required"]
                .as_array()
                .unwrap()
                .contains(&json!("resolved"))
        );
        assert_eq!(schema["additionalProperties"], false);
    }
    let paged = schemars::schema_for!(crate::protocol::query::PagedMeasure).to_value();
    for field in ["count", "next"] {
        assert!(
            paged["required"]
                .as_array()
                .unwrap()
                .contains(&json!(field))
        );
        assert!(
            paged["properties"][field]["type"]
                .as_array()
                .unwrap()
                .contains(&json!("null"))
        );
    }
}

#[test]
fn named_context_budget_and_identity_survive_the_socket() {
    let daemon = crate::test_daemon::start("context budget example");
    let mut envelope = request(
        "rows",
        json!({"steps":[{"verb":"brief","cwd":"/synthetic","source":"resume"}]}),
        "context-budget-example",
    );
    envelope.budget_tokens = command_surface::TokenBudget::Tokens(200);
    // A hook's brief writes nothing: its delivery is recorded from the
    // hook's receipt (agent-context.md#deliveries). It has a deadline.
    let hook = policy("rows", envelope.arguments.clone(), Channel::Hook).unwrap();
    assert!(!hook.changes_archive && hook.bound == ReadTimeLimit::Whole);
    let person = policy("rows", envelope.arguments.clone(), Channel::Cli).unwrap();
    assert!(!person.changes_archive);
    for (budget, option) in [
        (command_surface::TokenBudget::Default, None),
        (command_surface::TokenBudget::Unlimited, Some("none")),
        (command_surface::TokenBudget::Tokens(200), Some("200")),
    ] {
        let mut selected = envelope.clone();
        selected.budget_tokens = budget;
        let encoded = serde_json::to_value(&selected).unwrap();
        match budget {
            command_surface::TokenBudget::Default => {
                assert!(encoded.get("budget_tokens").is_none())
            }
            command_surface::TokenBudget::Unlimited => assert!(encoded["budget_tokens"].is_null()),
            command_surface::TokenBudget::Tokens(tokens) => {
                assert_eq!(encoded["budget_tokens"], tokens)
            }
        }
        let mut words = Vec::new();
        if let Some(option) = option {
            words.extend(["--budget", option]);
        }
        words.extend(["brief", "--cwd", "/synthetic"]);
        let words = words.into_iter().map(str::to_owned).collect::<Vec<_>>();
        let parsed = crate::cli::line::parse(&words, true).unwrap();
        let actual = parsed.sent().unwrap();
        // Hook source is accepted over the typed protocol, not exposed as a CLI option.
        selected.arguments["steps"][0]
            .as_object_mut()
            .unwrap()
            .remove("source");
        assert_eq!(
            serde_json::from_value::<crate::protocol::line::Rows>(actual.arguments).unwrap(),
            serde_json::from_value::<crate::protocol::line::Rows>(selected.arguments).unwrap()
        );
        assert_eq!(actual.budget_tokens, budget);
    }
    let answer = crate::client::call_ready(&daemon.daemon.address(), &envelope).unwrap();
    assert_eq!(answer.exit_code(), 0, "{answer:?}");
    let crate::protocol::line::StepAnswer::Brief(prepared) = crate::test_answers::step(answer)
    else {
        panic!("expected a brief")
    };
    assert!(prepared.prepared.text.len() <= 800);
    // A brief the caller asks for records no delivery, so it names none.
    assert!(prepared.delivery.is_none());
    assert!(!prepared.prepared.text.contains("context-budget-example"));
    let mut unsupported = envelope;
    unsupported.operation = "status".into();
    unsupported.arguments = json!({});
    let refused = crate::client::call_ready(&daemon.daemon.address(), &unsupported).unwrap();
    assert_eq!(
        refused.failure().map(|failure| failure.message.as_str()),
        Some("status does not take budget_tokens"),
        "{refused:?}"
    );
}

#[test]
fn brief_arguments_carry_the_start_source() {
    let arguments: crate::protocol::steps::BriefStep =
        serde_json::from_value(json!({"cwd":"/x","source":"resume"})).unwrap();
    assert_eq!(arguments.source, crate::brief::StartSource::Resume);
}

#[test]
fn answer_serialization_keeps_source_values_keys_and_empty_fields() {
    let token = format!("sk-ant-api03-{}-AAAAAAAA", "A".repeat(94));
    let data = json!({
        "nested": [token.clone(), ""], (token.clone()): {"code": 0, "known": false},
        "cursor": token.clone(), "authored": {"cursor": token.clone()}
    });
    let response = command_surface::Answer::ok(data.clone());
    let encoded = serde_json::to_vec(&response).unwrap();
    let decoded: command_surface::Answer<Value> = serde_json::from_slice(&encoded).unwrap();
    let command_surface::Answer {
        outcome: command_surface::Outcome::Ok(actual),
        ..
    } = decoded
    else {
        panic!("expected success");
    };
    assert_eq!(actual, data);
    assert_eq!(
        actual["nested"][0].as_str().unwrap().as_bytes(),
        token.as_bytes()
    );
}

#[test]
fn answer_errors_keep_credential_shaped_messages_and_hints() {
    let token = format!("ghp_{}", "q".repeat(36));
    let mut failure = crate::protocol::failure(polylogue_model::Code::BadRequest, token.clone());
    failure.hint = Some(token.clone());
    let response = command_surface::Answer::<Value>::error(failure);
    let encoded = serde_json::to_value(response).unwrap();
    assert_eq!(encoded["error"]["message"], token);
    assert_eq!(encoded["error"]["hint"], token);
}

#[test]
fn setting_write_returns_its_result_and_value() {
    let daemon = crate::test_daemon::start("setting transport example");
    let (_, _, arguments) =
        crate::cli::request_arguments(&["polylogue", "set", "reading.alternates", "[]"]).unwrap();
    let ready = request("set", Value::Object(arguments), "setting-cli-socket");
    let first = crate::client::call_ready(&daemon.daemon.address(), &ready).unwrap();
    let crate::protocol::setting::Answer::Outcome(write_result) =
        serde_json::from_value(first.value().unwrap().clone()).unwrap()
    else {
        panic!("write must return a write result: {first:?}")
    };
    assert!(!write_result.repeat);
    let repeated = crate::client::call_ready(&daemon.daemon.address(), &ready).unwrap();
    let crate::protocol::setting::Answer::Outcome(repeat) =
        serde_json::from_value(repeated.value().unwrap().clone()).unwrap()
    else {
        panic!("repeat must return a write result: {repeated:?}")
    };
    assert_eq!(repeat.id, write_result.id);
    assert!(repeat.repeat);
    let shown = crate::client::call_ready(
        &daemon.daemon.address(),
        &request(
            "set",
            json!({"key":"reading.alternates"}),
            "setting-socket-read",
        ),
    )
    .unwrap();
    let crate::protocol::setting::Answer::Current(current) =
        serde_json::from_value(shown.value().unwrap().clone()).unwrap()
    else {
        panic!("read must return its current setting: {shown:?}")
    };
    assert_eq!(current.current.key, "reading.alternates");
    assert!(current.allowed_values.is_empty());
    assert_eq!(current.history.len(), 1);
    assert_eq!(
        current.history[0].value,
        polylogue_model::settings::Value::Alternates(vec![])
    );
    assert_eq!(
        current.current.authored.as_ref().unwrap().reference,
        current.history[0].authored.reference
    );
}

/// An MCP call's derived request ID is scoped by the author the daemon
/// computed: two subagents of one session asking the same thing are two
/// requests, one asking it twice is a repeat; an ID the caller chose, and
/// any other channel, are left as they are.
#[test]
fn a_derived_mcp_request_id_belongs_to_its_author() {
    let caller = |via, session: &str| {
        let mut caller = crate::operation::Caller::local(via, Default::default());
        caller.authorship.author = polylogue_model::Author::Agent(Some(
            polylogue_model::SessionId::parse(session).unwrap(),
        ));
        caller
    };
    let derived = request(
        "rows",
        json!({}),
        &format!("{}same-call", command_surface::DERIVED_REQUEST),
    );
    let one = caller(command_surface::Via::Mcp, "claude-code:agent-a1");
    let other = caller(command_surface::Via::Mcp, "claude-code:agent-a2");
    let first = scoped(&derived, &one).request_id;
    assert_ne!(first, derived.request_id);
    assert_eq!(scoped(&derived, &one).request_id, first);
    assert_ne!(scoped(&derived, &other).request_id, first);
    assert_eq!(
        scoped(&request("rows", json!({}), "chosen"), &one).request_id,
        "chosen"
    );
    let cli = caller(command_surface::Via::Cli, "claude-code:s1");
    assert_eq!(scoped(&derived, &cli).request_id, derived.request_id);
}

#[test]
fn failed_report_delivery_retains_the_committed_write_and_skips_the_read() {
    #[derive(Default)]
    struct RejectReport(Option<Answer<Value>>);
    impl Output for RejectReport {
        fn events(&mut self, _: &[u8]) -> std::io::Result<()> {
            Err(std::io::Error::other("report refused"))
        }
        fn answer(
            &mut self,
            answer: Answer<Value>,
            _: Option<std::time::Instant>,
        ) -> std::io::Result<()> {
            assert!(self.0.replace(answer).is_none());
            Ok(())
        }
    }

    let daemon = crate::test_daemon::start("receipt fixture");
    let call = crate::test_daemon::Call::new(
        "rows",
        json!({
            "selection": "session:claude-code:s1",
            "steps": [{"verb":"note","text":"retained"}, {"verb":"read","delivery":"stream"}]
        }),
    )
    .id("receipt")
    .channel(command_surface::Via::Cli);
    let mut sink = RejectReport::default();
    super::answer(&daemon.daemon, &call.request, &call.caller, &mut sink);
    let answer = sink.0.unwrap();
    assert_eq!(answer.failure().unwrap().message, "report refused");
    let reports = &answer.value().unwrap()["reply"]["steps"];
    assert_eq!(reports[0]["outcome"]["status"], "done");
    assert_eq!(reports[0]["request_id"], "receipt-1");
    assert_eq!(reports[0]["outcome"]["undo"].as_array().unwrap().len(), 1);
    assert_eq!(reports[1]["outcome"]["status"], "not_run");
}

#[test]
fn a_late_deadline_does_not_discard_a_partial_outcome() {
    let limit = ReadLimit::without_deadline(Default::default());
    let answer = within_limit(&limit, true, false, "rows", &|| None, || {
        limit.stop_by(std::time::Instant::now());
        Answer::from(Outcome::ErrorAfter {
            value: "retained receipt",
            error: Failure::bad_request("failed next step").error,
        })
    });
    assert!(limit.check().is_err());
    assert_eq!(answer.value(), Some(&"retained receipt"));
    assert_eq!(answer.failure().unwrap().message, "failed next step");
}

#[test]
fn step_completion_rejects_a_partial_failure() {
    use crate::daemon::verbs::StepDone;
    use crate::protocol::line::StepAnswer;
    let step = StepDone::from(Answer::from(Outcome::ErrorAfter {
        value: StepAnswer::Acted(Vec::new()),
        error: Failure::bad_request("recipient refused").error,
    }));
    let Err(error) = step.checked() else {
        panic!("a partial error cannot complete a step")
    };
    assert_eq!(error.message, "recipient refused");
}
