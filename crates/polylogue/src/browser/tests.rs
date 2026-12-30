//! The browser host as the extension uses it: whole native messaging
//! exchanges against a real daemon on a temporary home.

use super::native::{read_frame, serve, write_frame};
use super::*;
use crate::test_daemon::{self, TestDaemon};
use base64::Engine as _;
use command_surface::FailureKind;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

#[test]
fn extension_id_matches_the_manifest_key() {
    use sha2::{Digest, Sha256};
    let manifest: Value =
        serde_json::from_str(include_str!("../../../../extension/manifest.json")).unwrap();
    let key = B64.decode(manifest["key"].as_str().unwrap()).unwrap();
    let id: String = Sha256::digest(key)[..16]
        .iter()
        .flat_map(|byte| [byte >> 4, byte & 15])
        .map(|digit| char::from(b'a' + digit))
        .collect();
    assert_eq!(id, super::native::CHROME_EXTENSION_ID);
}

fn host(w: &TestDaemon) -> BrowserHost {
    BrowserHost::at(&w.config, w.daemon.address().socket).unwrap()
}

type Reply = Result<Value, command_surface::Failure>;

fn exchange(host: &BrowserHost, message: Value) -> Reply {
    let mut input = Vec::new();
    super::native::write_message(&mut input, &message).unwrap();
    let mut out = Vec::new();
    serve(host, &mut input.as_slice(), &mut out).unwrap();
    let mut response = out.as_slice();
    let mut frame = native::read_message(&mut response).unwrap().unwrap();
    assert!(response.is_empty());
    assert_eq!(frame["type"], "answer");
    crate::protocol::into_value(serde_json::from_value(frame["answer"].take()).unwrap())
}
fn call(host: &BrowserHost, operation: &str, arguments: Value) -> Reply {
    exchange(
        host,
        json!({"version":2,"type":"call","operation":operation,
        "arguments":arguments,"request_id":uuid::Uuid::now_v7().to_string()}),
    )
}
fn store_capture(host: &BrowserHost, bytes: &[u8]) -> Reply {
    exchange(
        host,
        json!({"version":2,"type":"capture","capture":std::str::from_utf8(bytes).unwrap()}),
    )
}
fn inspect(host: &BrowserHost, receipt: &Value) -> Reply {
    exchange(
        host,
        json!({"version":2,"type":"inspect","receipt":receipt}),
    )
}
fn save_note(host: &BrowserHost, note: &Value) -> Reply {
    let mut args = note["source"].clone();
    args["body"] = note["body"].clone();
    args["quote"] = note["quote"].clone();
    exchange(
        host,
        json!({"version":2,"type":"call","operation":"internal selection-note",
        "arguments":args,"request_id":note["request_id"]}),
    )
}

fn capture(provider_session: &str, text: &str) -> Vec<u8> {
    json!({
        "capture_id": format!("extension-01800000-0000-7000-8000-000000000000:{}",uuid::Uuid::now_v7()),
        "polylogue_capture_kind": "browser_observation",
        "schema_version": 2,
        "provenance": {"captured_at": "2026-03-01T10:00:00Z", "source_url": format!("https://chatgpt.com/c/{provider_session}")},
        "session": {
            "provider": "chatgpt",
            "provider_session_id": provider_session,
            "title": "captured",
            "turns": [{"provider_turn_id": "t1", "role": "user", "text": text}]
        }
    })
    .to_string()
    .into_bytes()
}

/// Polls `answer` until `done` holds of it: the daemon's loop reads the
/// spool in its own time.
fn until(mut answer: impl FnMut() -> Value, done: impl Fn(&Value) -> bool) -> Value {
    for _ in 0..600 {
        let v = answer();
        if done(&v) {
            return v;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the daemon never reached the expected state");
}

fn conversations(host: &BrowserHost, ids: &[&str]) -> Value {
    call(
        host,
        "internal conversations",
        json!({"provider": "chatgpt", "ids": ids}),
    )
    .unwrap()
}

#[test]
fn a_capture_is_stored_durably_and_archived_by_the_loop() {
    let w = test_daemon::start("x");
    let host = host(&w);
    let status = call(&host, "set", json!({"key":"browser.actions"})).unwrap();
    assert_eq!(status["value"]["type"], "boolean");
    assert_eq!(status["value"]["value"], false);

    // A large logical message arrives whole.
    let text = "captured in the browser ".repeat(5000);
    let bytes = capture("conv-1", &text);
    assert!(bytes.len() > 64 * 1024);
    let stored = store_capture(&host, &bytes).unwrap();
    assert_eq!(stored["new"], true);
    assert_eq!(stored["receipt"]["conversation"], "conv-1");
    assert_eq!(
        stored["receipt"]["digest"],
        blake3::hash(&bytes).to_hex().as_str()
    );
    let log = host.capture_log("chatgpt", "conv-1");
    let on_disk = std::fs::read(&log).unwrap();
    let body_start =
        polylogue_model::capture_log::MAGIC.len() + polylogue_model::capture_log::HEADER_LEN;
    assert_eq!(&on_disk[body_start..], bytes);
    assert!(log.starts_with(w.home.join(".local/state/polylogue/browser-capture")));
    // The same bytes again, as an extension resending what it still holds
    // after a restart, change nothing.
    let again = store_capture(&host, &bytes);
    assert_eq!(again.unwrap()["new"], false);
    assert_eq!(std::fs::read(&log).unwrap(), on_disk);

    // The daemon's loop reads the spool; the conversation's state follows.
    let state = until(
        || conversations(&host, &["conv-1", "never"]),
        |v| v["conversations"][0]["messages"].is_number(),
    );
    let row = &state["conversations"][0];
    assert_eq!(row["session"], "chatgpt:conv-1");
    assert_eq!(row["messages"], 1);
    let captured_at = "2026-03-01T10:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    assert_eq!(row["last_captured_at"], captured_at);
    assert_eq!(state["conversations"][1]["messages"], Value::Null);
}

/// Settings that read only a home under `dir`.
fn config_at(dir: &std::path::Path) -> polylogue_engine::Config {
    crate::test_daemon::empty_home(dir.join("home"), 2)
}

fn host_without_daemon(dir: &std::path::Path) -> BrowserHost {
    let config = config_at(dir);
    // No daemon answers on this socket.
    BrowserHost::at(&config, dir.join("daemon.sock")).unwrap()
}

#[test]
fn native_host_reports_its_revision_without_the_daemon() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let status = exchange(&host, json!({"version":2,"type":"status"})).unwrap();
    assert_eq!(
        status,
        json!({"revision": option_env!("POLYLOGUE_REVISION").filter(|revision| *revision != "unavailable")})
    );
}

fn chat_request(conversation: Option<&str>, submit: bool) -> actions::ChatRequest {
    actions::ChatRequest {
        provider: "chatgpt".into(),
        conversation: conversation.map(str::to_owned),
        project: None,
        text: "summarize this".into(),
        model: Some("GPT X".into()),
        effort: Some("Standard".into()),
        submit,
    }
}

/// Queues an action as the operator does: `start --in chatgpt` for a new
/// conversation, `send` on its session for an existing one. The action, or
/// the refusal's code.
fn send(
    w: &TestDaemon,
    key: &str,
    action: actions::ChatRequest,
    files: Vec<actions::ChatFile>,
) -> Result<Value, String> {
    let dir = w.home.join("attached");
    std::fs::create_dir_all(&dir).unwrap();
    let attach: Vec<String> = files
        .iter()
        .map(|file| {
            let path = dir.join(&file.name);
            std::fs::write(&path, &file.bytes).unwrap();
            path.to_string_lossy().into_owned()
        })
        .collect();
    let request = match &action.conversation {
        None => crate::test_daemon::Call::new(
            "start",
            json!({"text": action.text, "in": action.provider, "model": action.model,
                   "effort": action.effort, "submit": action.submit, "attach": attach}),
        ),
        Some(conversation) => crate::test_daemon::Call::new(
            "rows",
            json!({"selection": format!("session:{}:{conversation}", action.provider),
                   "steps": [{"verb": "send", "text": action.text, "attach": attach}]}),
        ),
    };
    // The operator queues these, as on the command line; only an operator's
    // submit of a new conversation goes out without an answer.
    let operator = polylogue_model::authorship::Authorship {
        author: polylogue_model::authorship::Author::Operator,
        via: polylogue_model::authorship::Channel::Cli,
    };
    let data = match request.id(key).authorship(operator).answer(&w.daemon) {
        command_surface::Answer {
            outcome: command_surface::Outcome::Ok(data),
            ..
        } => data,
        command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } => return Err(error.code.unwrap_or_default()),
        other => panic!("a queued action is ok or refused, got {other:?}"),
    };
    if action.conversation.is_none() {
        return Ok(data["action"].clone());
    }
    let step = &data["reply"]["steps"][0]["outcome"];
    match step["error"]["code"].as_str() {
        Some(code) => Err(code.to_owned()),
        None => Ok(step["reply"]["reply"]["reached"][0]["action"].clone()),
    }
}

fn report(host: &BrowserHost, id: &str, claim: &Value, update: Value) -> Reply {
    call(
        host,
        "internal chat report",
        json!({"id":id,"claim":claim,"update":update}),
    )
}

#[test]
fn the_extension_claims_and_reports_actions_the_operator_queued() {
    let w = test_daemon::start("x");
    let host = host(&w);
    let claim = |by: &str| call(&host, "internal chat claim", json!({"by":by})).unwrap();
    // Off by default: nothing queues and nothing is handed out.
    assert_eq!(
        send(&w, "k1", chat_request(None, false), vec![]).unwrap_err(),
        "browser_actions_off"
    );
    w.set("browser.actions", "on");
    assert_eq!(
        call(&host, "set", json!({"key":"browser.actions"})).unwrap()["value"]["value"],
        true
    );
    let file = actions::ChatFile {
        name: "notes.txt".into(),
        media_type: "text/plain".into(),
        bytes: b"attached bytes".to_vec(),
    };
    let a = send(&w, "k1", chat_request(None, false), vec![file.clone()]).unwrap();
    let a_id = a["id"].as_str().unwrap().to_owned();
    // The listing the popup shows names each file the turn sends.
    let listed = call(
        &host,
        "rows",
        json!({"selection": "deliveries where NOT chat_state:unknown"}),
    )
    .unwrap();
    let row = listed["reply"]["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("{listed}"))
        .iter()
        .find(|row| row["id"] == a_id.as_str())
        .unwrap_or_else(|| panic!("{listed}"))
        .clone();
    assert_eq!(
        row["chat"]["attachments"],
        json!([{"name": "notes.txt", "media_type": "text/plain", "size": 14}])
    );
    // The same request again is the same action.
    let again = send(&w, "k1", chat_request(None, false), vec![file]).unwrap();
    assert_eq!(again["id"], a_id.as_str());

    let got = claim("tab-a");
    assert_eq!(got["action"]["id"], a_id.as_str());
    assert_eq!(got["action"]["status"], "claimed");
    assert_eq!(got["action"]["model"], "GPT X");
    let attachment = &got["action"]["attachments"][0];
    let owner = &got["grant"]["claim"];
    let mut wrong = owner.clone();
    wrong["by"] = json!("tab-b");
    let attachment_request =
        |claim: &Value| json!({"id":a_id,"attachment":attachment["id"],"claim":claim});
    assert_eq!(
        call(
            &host,
            "internal chat attachment",
            attachment_request(&wrong)
        )
        .unwrap_err()
        .kind,
        FailureKind::Conflict
    );
    w.set("browser.actions", "off");
    assert_eq!(
        call(&host, "internal chat attachment", attachment_request(owner))
            .unwrap_err()
            .code
            .as_deref(),
        Some("browser_actions_off")
    );
    w.set("browser.actions", "on");
    let bytes = call(&host, "internal chat attachment", attachment_request(owner)).unwrap();
    assert_eq!(
        B64.decode(bytes["bytes"].as_str().unwrap()).unwrap(),
        b"attached bytes"
    );
    assert_eq!(bytes["media_type"], "text/plain");
    // One action out at a time.
    let b = send(&w, "k2", chat_request(None, false), vec![]).unwrap();
    let b_id = b["id"].as_str().unwrap().to_owned();
    assert_eq!(claim("tab-b")["action"], Value::Null);

    // Only the holder reports; a draft-only action cannot submit.
    let draft = json!({"outcome":"drafted", "model":"GPT X", "url":"https://chatgpt.com/", "attachment_count":1});
    assert_eq!(
        report(&host, &a_id, &wrong, draft.clone())
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    assert_eq!(
        report(
            &host,
            &a_id,
            owner,
            json!({"outcome":"begin_submit","binding":{"tab":1,"document":"doc","scope":"account"}})
        )
        .unwrap_err()
        .kind,
        FailureKind::Conflict
    );
    let done = report(&host, &a_id, owner, draft).unwrap();
    assert_eq!(done["action"]["status"], "drafted");
    let second = claim("tab-b");
    assert_eq!(second["action"]["id"], b_id.as_str());

    // A submit into an existing conversation waits for the operator.
    let held = send(&w, "k3", chat_request(Some("conv-9"), true), vec![]).unwrap();
    assert_eq!(held["status"], "awaiting_approval");
    let held_id = held["id"].as_str().unwrap().to_owned();
    // The popup lists what waits for the operator among the deliveries.
    let listed = call(
        &host,
        "rows",
        json!({"selection":"deliveries where chat_state:awaiting_approval"}),
    )
    .unwrap();
    assert_eq!(
        listed["reply"]["rows"].as_array().unwrap().len(),
        1,
        "{listed}"
    );
    assert_eq!(listed["reply"]["rows"][0]["id"], held_id.as_str());
    assert_eq!(
        listed["reply"]["rows"][0]["chat"]["state"],
        "awaiting_approval"
    );
    assert_eq!(listed["reply"]["rows"][0]["chat"]["conversation"], "conv-9");
    report(
        &host,
        &b_id,
        &second["grant"]["claim"],
        json!({"outcome":"failed_before_transfer","reason":"network_error","detail":"offline"}),
    )
    .unwrap();
    assert_eq!(claim("tab-a")["action"], Value::Null);
    // In-process framing has the test process as its socket peer. Exercise
    // the popup's authenticated channel explicitly here. The native-host
    // integration test covers the actual peer classification.
    let decide = |value: &str, author| {
        crate::test_daemon::Call::new("internal chat answer", json!({"id":held_id,"value":value}))
            .id(&format!("chat-answer/{held_id}/{value}"))
            .authorship(polylogue_model::authorship::Authorship {
                author,
                via: polylogue_model::authorship::Channel::Extension,
            })
            .answer(&w.daemon)
    };
    let refused =
        crate::test_answers::refusal(decide("allow", polylogue_model::Author::Agent(None)));
    assert_eq!(refused.code.as_deref(), Some("refused"));
    let approve = crate::test_answers::ok(decide("allow", polylogue_model::Author::Operator));
    assert_eq!(approve["action"]["status"], "queued");
    let repeated = crate::test_answers::ok(decide("allow", polylogue_model::Author::Operator));
    assert_eq!(repeated["action"], approve["action"]);
    let action = w
        .daemon
        .reads
        .reader()
        .unwrap()
        .chat_turn(&held_id)
        .unwrap()
        .unwrap();
    assert_eq!(
        action
            .chat_steps()
            .filter(|(_, step)| step.step == polylogue_model::chat::ChatStepKind::Approved)
            .count(),
        1
    );
    let late = crate::test_answers::refusal(decide("deny", polylogue_model::Author::Operator));
    assert_eq!(late.code.as_deref(), Some("conflict"));
    assert!(late.message.starts_with(&format!(
        "already_answered: the held turn {held_id} was allowed by "
    )));

    // The switch: nothing is handed out once the setting is off.
    w.set("browser.actions", "off");
    let v = claim("tab-a");
    assert_eq!(v["action"], Value::Null);
    assert_eq!(v["enabled"], false);
    w.set("browser.actions", "on");
    assert_eq!(claim("tab-a")["action"]["id"], held_id.as_str());
    let listed = call(
        &host,
        "rows",
        json!({"selection":"deliveries where chat_state:awaiting_approval"}),
    )
    .unwrap();
    assert_eq!(listed["reply"]["rows"], json!([]));
}

fn import_job_report(host: &BrowserHost, id: &str, by: &str, body: Value) -> Reply {
    call(
        host,
        "internal import report",
        json!({"id":id,"by":by,"report":body}),
    )
}

#[test]
fn status_names_extension_version_mismatch_and_its_problems() {
    let w = test_daemon::start("x");
    let host = host(&w);
    let mut observation: Value = serde_json::from_slice(&capture("c1", "first")).unwrap();
    observation["provenance"]["extension_version"] = json!("1.2");
    let stored = store_capture(&host, &serde_json::to_vec(&observation).unwrap()).unwrap();
    assert_eq!(stored["capture_version"], "1.2");
    let poll = |installed: &str, version: Value, problems: Value| {
        call(
            &host,
            "internal import claim",
            json!({
                "by": "profile", "installed_version": installed,
                "capture_version": version, "problems": problems
            }),
        )
        .unwrap();
        let reply = test_daemon::Call::new("status", json!({})).answer(&w.daemon);
        reply.value().unwrap()["extensions"]["profile"].clone()
    };
    let problems = json!([{"at":"2026-03-01T10:00:00Z","text":"File delivery interrupted"}]);
    let old = poll("2.0", stored["capture_version"].clone(), problems.clone());
    assert_eq!(old["installed_version"], "2.0");
    assert_eq!(old["capture_version"], "1.2");
    assert_eq!(old["version_mismatch"], true);
    assert_eq!(old["problems"], problems);
    let current = poll("2.0", json!("2.0"), json!([]));
    assert_eq!(current["version_mismatch"], false);
    assert_eq!(current["problems"], json!([]));
    assert!(poll("2.0", Value::Null, json!([]))["version_mismatch"].is_null());
}

#[test]
fn a_import_job_runs_through_the_daemon_and_survives_an_extension_restart() {
    let w = test_daemon::start("x");
    let host = host(&w);
    let start = |provider: &str| {
        crate::test_daemon::Call::new(
            "import",
            serde_json::json!({"paths": [provider], "since": Some("2026-01-01")}),
        )
        .answer(&w.daemon)
    };
    let Some(data) = start("chatgpt").value().cloned() else {
        panic!("the job did not start")
    };
    let id = data["job"]["id"].as_str().unwrap().to_owned();
    assert_eq!(data["job"]["status"], "waiting");
    let claim = |by: &str| call(&host, "internal import claim", json!({"by": by})).unwrap();
    let job = claim("ext-1");
    assert_eq!(job["job"]["id"], id.as_str());
    let first = &job["claim"]["generation"];
    assert!(first.is_string());
    assert_eq!(job["claim"]["binding"]["kind"], "unbound");
    let verified = |generation: &Value, scope: &str| {
        json!({
            "generation": generation, "kind": "verified", "scope": scope,
            "counts": {"listed": 28, "captured": 0, "unchanged": 0, "failed": 0}
        })
    };
    import_job_report(&host, &id, "ext-1", verified(first, "workspace-a")).unwrap();

    // The extension captures what the provider listed and reports.
    let bytes = capture("listed-1", "an older conversation");
    store_capture(&host, &bytes).unwrap();
    let progress = json!({"kind": "progress", "generation": first, "scope": "workspace-a",
        "counts": {"listed": 28, "captured": 1, "unchanged": 27, "failed": 0}});
    import_job_report(&host, &id, "ext-1", progress.clone()).unwrap();
    assert_eq!(
        import_job_report(&host, &id, "ext-2", progress)
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    // The check before each provider request writes nothing.
    let check = |by: &str, generation: &Value| {
        call(
            &host,
            "internal import check",
            json!({"id": id, "by": by, "generation": generation}),
        )
    };
    let held = check("ext-1", first).unwrap();
    let remaining = held["expires_in_ms"].as_i64().unwrap();
    assert!(remaining > 0 && remaining <= polylogue_model::user::IMPORT_JOB_CLAIM_MS);
    assert_eq!(
        check("ext-2", first).unwrap_err().kind,
        FailureKind::Conflict
    );
    let before = call(&host, "rows", json!({"selection":"import_jobs"})).unwrap();
    check("ext-1", first).unwrap();
    assert_eq!(
        call(&host, "rows", json!({"selection":"import_jobs"})).unwrap()["reply"]["rows"],
        before["reply"]["rows"]
    );

    // A restarted worker must verify even if it has all the listed IDs.
    let job = claim("ext-1");
    assert_eq!(job["job"]["id"], id.as_str());
    assert!(job["job"].get("position").is_none());
    assert_eq!(
        job["claim"]["binding"],
        json!({"kind":"provider","scope":"workspace-a"})
    );
    let next = &job["claim"]["generation"];
    assert_ne!(next, first);
    // A successor claim, even by the same instance, ends the earlier one.
    assert_eq!(
        check("ext-1", first).unwrap_err().kind,
        FailureKind::Conflict
    );
    check("ext-1", next).unwrap();
    assert_eq!(job["job"]["captured"], 1);
    // Another instance has nothing to take.
    assert_eq!(claim("ext-2")["job"], Value::Null);

    let finished = json!({"kind": "finished", "generation": next, "scope": "workspace-a",
        "counts": {"listed": 40, "captured": 2, "unchanged": 38, "failed": 0}});
    assert_eq!(
        import_job_report(&host, &id, "ext-1", verified(first, "workspace-a"))
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    assert_eq!(
        import_job_report(&host, &id, "ext-1", verified(next, "workspace-b"))
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    assert_eq!(
        import_job_report(&host, &id, "ext-1", finished.clone())
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    import_job_report(&host, &id, "ext-1", verified(next, "workspace-a")).unwrap();
    // A failed item, a missing item and a double count must all leave
    // this same verified claim available for the corrected report.
    for (unchanged, failed) in [(37, 1), (37, 0), (39, 0), (38, 1)] {
        let mut partial = finished.clone();
        partial["counts"]["unchanged"] = json!(unchanged);
        partial["counts"]["failed"] = json!(failed);
        assert_eq!(
            import_job_report(&host, &id, "ext-1", partial)
                .unwrap_err()
                .kind,
            FailureKind::BadRequest
        );
        check("ext-1", next).unwrap();
    }
    let done = import_job_report(&host, &id, "ext-1", finished).unwrap();
    assert_eq!(done["job"]["status"], "finished");
    let listed = call(&host, "rows", json!({"selection":"import_jobs"})).unwrap();
    assert_eq!(listed["reply"]["rows"][0]["id"], id.as_str());
    assert_eq!(listed["reply"]["rows"][0]["state"], "finished");
    assert_eq!(listed["reply"]["rows"][0]["listed"], 40);
    assert!(listed["reply"]["rows"][0].get("position").is_none());
    assert_eq!(listed["reply"]["rows"][0]["claimed_by"], Value::Null);
    // The conversation it captured is archived like any other capture.
    until(
        || conversations(&host, &["listed-1"]),
        |v| v["conversations"][0]["messages"].is_number(),
    );
    let command_surface::Answer {
        outcome: command_surface::Outcome::Error(error),
        ..
    } = crate::test_daemon::Call::new("import", serde_json::json!({"provider": "ai-studio"}))
        .answer(&w.daemon)
    else {
        panic!("AI Studio has no conversation list the extension reads")
    };
    assert_eq!(error.code.as_deref(), Some("unsupported_provider"));
}

#[test]
fn the_host_manifest_allows_only_the_named_extension() {
    let m = native::manifest(std::path::Path::new("/bin/polylogue"), "abcdefghijklmnop");
    assert_eq!(m["name"], HOST_NAME);
    assert_eq!(m["type"], "stdio");
    assert_eq!(
        m["allowed_origins"],
        json!(["chrome-extension://abcdefghijklmnop/"])
    );
}

#[test]
fn inspection_is_pinned_to_synced_bytes_without_the_daemon() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let mut receipt =
        store_capture(&host, &capture("files-session", "first")).unwrap()["receipt"].clone();
    store_capture(&host, &capture("files-session", "later")).unwrap();
    let answer = inspect(&host, &receipt).unwrap();
    assert_eq!(answer["conversation"]["messages"], 1);
    receipt["start"] = json!(0);
    assert_eq!(
        inspect(&host, &receipt).unwrap_err().kind,
        FailureKind::BadRequest
    );
}

/// law: capture-holds-conversation
#[test]
fn a_capture_without_conversation_content_is_refused_and_not_spooled() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    // What a stale extension background sent: identity and provenance only.
    let empty = json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "provenance": {"captured_at": "2026-11-02T16:20:59Z", "source_url": "https://chatgpt.com/c/empty"},
        "session": {"provider": "chatgpt", "provider_session_id": "empty", "session_kind": "standard", "attachments": []}
    });
    let error = store_capture(&host, empty.to_string().as_bytes()).unwrap_err();
    assert_eq!(error.kind, FailureKind::BadRequest);
    assert_eq!(error.reason().unwrap().name, "capture_has_no_conversation");
    let mut empty_raw = empty.clone();
    empty_raw["raw_provider_payload"] = json!({});
    let b = store_capture(&host, empty_raw.to_string().as_bytes());
    assert_eq!(
        b.unwrap_err().reason().unwrap().name,
        "capture_has_no_conversation"
    );
    assert_eq!(
        exchange(
            &host,
            json!({"version":2,"type":"spooled","provider":"chatgpt","ids":["empty"]})
        )
        .unwrap()["spooled"],
        json!([false])
    );
}

#[test]
fn a_large_capture_is_accepted() {
    let w = test_daemon::start("x");
    let host = host(&w);
    let bytes = capture("conv-large", &"a long conversation ".repeat(200_000));
    assert!(bytes.len() > 3 * 1024 * 1024);
    let sent = store_capture(&host, &bytes).unwrap();
    assert_eq!(sent["new"], true);
    inspect(&host, &sent["receipt"]).unwrap();
}

/// A Grok capture whose question names one file, `raw-file`.
fn grok_capture() -> Value {
    json!({
        "polylogue_capture_kind":"browser_llm_session", "schema_version":1,
        "session":{"provider":"grok", "provider_session_id":"grok-raw", "turns":[]},
        "raw_provider_payload":{
            "conversation":{"conversationId":"grok-raw", "title":"Grok fixture"},
            "responses":{"responses":[{"responseId":"raw-r1", "sender":"human", "message":"raw provider question", "fileAttachmentsMetadata":[{"fileMetadataId":"raw-file", "fileName":"notes.txt", "fileMimeType":"text/plain", "fileUri":"users/u/raw-file/content"}]}]}
        }
    })
}

/// The file blobs of the Grok fixture's question once the loop has read
/// a capture holding `text`.
fn grok_file_blobs(
    w: &TestDaemon,
    host: &BrowserHost,
    text: &str,
) -> Vec<Option<polylogue_model::BlobHash>> {
    let session = polylogue_model::SessionId::parse("grok:grok-raw").unwrap();
    until(
        || match crate::client::call(
            &host.socket,
            &command_surface::RunnableRequest::new(
                "rows",
                serde_json::json!({"selection": format!("session:{session}"), "steps":[{"verb":"read", "format":"markdown"}]}),
                uuid::Uuid::now_v7().to_string(),
            ),
        ) {
            Ok(answer)
                if answer.value().is_some_and(|value| {
                    value["reply"]["steps"][0]["outcome"]["status"] == "done"
                }) =>
            {
                let page = crate::test_answers::read(answer);
                let mut output = Vec::new();
                polylogue_render::encode_document(
                    &page.document,
                    polylogue_render::Format::Markdown,
                    polylogue_render::EncodeOptions {
                        commands: Some(crate::commands::declarations()),
                        ..Default::default()
                    },
                    &mut output,
                )
                .unwrap();
                Value::String(String::from_utf8(output).unwrap())
            }
            _ => Value::Null,
        },
        |content| content.as_str().is_some_and(|t| t.contains(text)),
    );
    let messages = w
        .daemon
        .reads
        .reader()
        .unwrap()
        .messages(&session, false)
        .unwrap();
    messages[0]
        .blocks
        .iter()
        .filter_map(|block| match block {
            polylogue_model::Block::File(file) => Some(file.blob),
            _ => None,
        })
        .collect()
}

#[test]
fn grok_capture_with_fetched_file_bytes_reaches_an_archive_read() {
    let w = test_daemon::start("fixture");
    let host = host(&w);
    let mut capture = grok_capture();
    capture["session"]["attachments"] = json!([{"provider_attachment_id":"raw-file", "message_provider_id":"raw-r1", "content_base64":B64.encode(b"fetched file bytes")}]);
    historical(&host, &capture);
    let hash = polylogue_model::BlobHash::of(b"fetched file bytes");
    assert_eq!(
        grok_file_blobs(&w, &host, "raw provider question"),
        [Some(hash)]
    );
}

fn historical(host: &BrowserHost, value: &Value) {
    use polylogue_model::capture_log::{Header, MAGIC};
    use std::io::Write as _;
    let path = host.capture_log("grok", "grok-raw");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let bytes = serde_json::to_vec(value).unwrap();
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    if log.metadata().unwrap().len() == 0 {
        log.write_all(MAGIC).unwrap();
    }
    log.write_all(&Header::of(&bytes).encode()).unwrap();
    log.write_all(&bytes).unwrap();
    log.sync_all().unwrap();
}

#[test]
fn historical_captures_with_a_reused_hash_remain_readable() {
    let w = test_daemon::start("fixture");
    let host = host(&w);
    let mut first = grok_capture();
    first["session"]["attachments"] = json!([{"provider_attachment_id":"raw-file", "message_provider_id":"raw-r1", "content_base64":B64.encode(b"fetched file bytes")}]);
    historical(&host, &first);
    let hash = polylogue_model::BlobHash::of(b"fetched file bytes");
    grok_file_blobs(&w, &host, "raw provider question");

    let mut later = grok_capture();
    later["raw_provider_payload"]["responses"]["responses"][0]["message"] =
        json!("raw provider question, edited");
    later["session"]["attachments"] = json!([{"provider_attachment_id":"raw-file", "message_provider_id":"raw-r1", "blob": hash.to_string(), "size_bytes": 18}]);
    historical(&host, &later);
    assert_eq!(grok_file_blobs(&w, &host, "edited"), [Some(hash)]);
}

#[test]
fn native_parts_check_the_transport_bound_before_reading_the_payload() {
    let mut oversized = u32::MAX.to_ne_bytes().to_vec();
    oversized.extend_from_slice(b"{}x");
    let mut input = oversized.as_slice();
    assert_eq!(
        read_frame(&mut input).unwrap_err().kind(),
        std::io::ErrorKind::InvalidData
    );
    assert_eq!(input, b"{}x");
    let mut truncated = 40_u32.to_ne_bytes().to_vec();
    truncated.extend_from_slice(b"{}x");
    let error = read_frame(&mut truncated.as_slice()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
    assert_eq!(error.to_string(), "frame ended after 3 of 40 bytes");
    let mut whole = Vec::new();
    write_frame(
        &mut whole,
        &json!({"version":2,"type":"spooled","provider":"chatgpt","ids":[]}),
    )
    .unwrap();
    assert_eq!(
        read_frame(&mut whole.as_slice()).unwrap(),
        Some(json!({"version":2,"type":"spooled","provider":"chatgpt","ids":[]}))
    );
}

mod notes;
mod repeated_captures;

#[test]
fn expired_sending_action_accepts_only_its_holders_late_confirmation() {
    use std::sync::atomic::{AtomicI64, Ordering};
    let now = Arc::new(AtomicI64::new(1_800_000_000_000));
    let clock = Arc::clone(&now);
    let w = test_daemon::start_with_clock(
        "synthetic chat context",
        polylogue_model::WallClock::new(move || {
            jiff::Timestamp::from_millisecond(clock.load(Ordering::SeqCst)).unwrap()
        }),
    );
    w.set("browser.actions", "on");
    let host = host(&w);
    let queued = send(&w, "late-capture", chat_request(None, true), vec![]).unwrap();
    let id = queued["id"].as_str().unwrap();
    let by = "extension-01800000-0000-7000-8000-000000000000";
    let generation = uuid::Uuid::now_v7().to_string();
    let take = || {
        exchange(
            &host,
            json!({"version":2, "type":"call","operation":"internal chat claim","arguments":{"by":by},"request_id":generation}),
        )
    };
    let first = take().unwrap();
    assert_eq!(first["action"]["id"], id);
    let claim = &first["grant"]["claim"];
    assert_eq!(claim["generation"], generation);
    assert_eq!(take().unwrap()["grant"], Value::Null);
    let binding = json!({"tab":7,"document":"doc","scope":"workspace"});
    let update = json!({"outcome":"begin_submit", "binding":binding});
    let grant_request = uuid::Uuid::now_v7().to_string();
    let begin = || {
        exchange(
            &host,
            json!({"version":2,"type":"call","operation":"internal chat report",
        "arguments":{"id":id,"claim":claim,"update":update},"request_id":grant_request}),
        )
    };
    assert_eq!(
        begin().unwrap()["grant"],
        json!({"kind":"submit","claim":claim,"binding":binding})
    );
    assert_eq!(begin().unwrap()["grant"], Value::Null);
    assert_eq!(
        report(&host, id, claim, update.clone()).unwrap_err().kind,
        FailureKind::Conflict
    );
    now.fetch_add(polylogue_model::chat::CHAT_CLAIM_MS + 1, Ordering::SeqCst);
    let listed = crate::test_daemon::Call::new(
        "rows",
        json!({"selection": "deliveries where NOT chat_state:unknown"}),
    )
    .answer(&w.daemon);
    let action = &listed.value().expect("chat turns")["reply"]["rows"][0]["chat"];
    assert_eq!(action["state"], "outcome_unknown");
    assert_eq!(action["claimed_by"], Value::Null);
    assert_eq!(
        call(&host, "internal chat claim", json!({"by":"tab-b"})).unwrap()["action"],
        Value::Null
    );
    assert_eq!(
        report(&host, id, claim, json!({"outcome":"renew"}))
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    let observation = format!("{by}:{generation}");
    let envelope = json!({
        "capture_id":observation, "polylogue_capture_kind":"browser_llm_session","schema_version":2,
        "provenance":{"scope":"workspace", "captured_at":"2026-03-01T10:00:00Z"},
        "session":{"provider":"chatgpt","provider_session_id":"conversation-1"},
        "raw_provider_payload":{"conversation_id":"conversation-1","current_node":"m",
            "mapping":{"m":{"message":{"id":"captured-turn","author":{"role":"user"},"content":{"parts":["summarize  ", "this"]}}}}}
    });
    // The confirmation can be surrounded by ordinary observations. Only
    // this generation's original provider response authorizes the event.
    let previous = store_capture(&host, &capture("conversation-1", "earlier")).unwrap();
    let receipt =
        &store_capture(&host, &serde_json::to_vec(&envelope).unwrap()).unwrap()["receipt"];
    assert_eq!(receipt["observation_id"], observation);
    let later = store_capture(&host, &capture("conversation-1", "later")).unwrap();
    let confirmation = json!({"outcome":"submitted", "binding":binding,
        "conversation":"conversation-1", "turn":"captured-turn","capture":receipt,"evidence":{"current_node":"m"}});
    let mut stale = claim.clone();
    stale["generation"] = json!("other");
    assert_eq!(
        report(&host, id, &stale, confirmation.clone())
            .unwrap_err()
            .kind,
        FailureKind::Conflict
    );
    let request = uuid::Uuid::now_v7().to_string();
    let confirm = |update: &Value| {
        exchange(
            &host,
            json!({"version":2,"type":"call","operation":"internal chat report",
            "arguments":{"id":id,"claim":claim,"update":update},"request_id":request}),
        )
    };
    // Even an authentic receipt for this generation must establish the
    // named turn, scope and text in its own provider response.
    for (conversation, field, value) in [
        ("wrong-account", "/provenance/scope", "other"),
        (
            "wrong-conversation",
            "/raw_provider_payload/conversation_id",
            "other",
        ),
        (
            "wrong-author",
            "/raw_provider_payload/mapping/m/message/author/role",
            "assistant",
        ),
        (
            "wrong-text",
            "/raw_provider_payload/mapping/m/message/content/parts/0",
            "other",
        ),
    ] {
        let mut other = envelope.clone();
        other["session"]["provider_session_id"] = json!(conversation);
        other["raw_provider_payload"]["conversation_id"] = json!(conversation);
        *other.pointer_mut(field).unwrap() = json!(value);
        let stored = store_capture(&host, &serde_json::to_vec(&other).unwrap()).unwrap();
        let mut changed = confirmation.clone();
        changed["conversation"] = json!(conversation);
        changed["capture"] = stored["receipt"].clone();
        assert_eq!(
            confirm(&changed).unwrap_err().code.as_deref(),
            Some("submission_receipt_required"),
            "{conversation}"
        );
    }
    for wrong in [&previous, &later] {
        let mut changed = confirmation.clone();
        changed["capture"] = wrong["receipt"].clone();
        changed["capture"]["observation_id"] = json!(observation);
        assert_eq!(
            confirm(&changed).unwrap_err().code.as_deref(),
            Some("submission_receipt_required")
        );
    }
    for (field, value) in [
        ("digest", json!("ab".repeat(32))),
        ("start", json!(receipt["start"].as_u64().unwrap() + 1)),
        ("end", json!(receipt["end"].as_u64().unwrap() - 1)),
    ] {
        let mut changed = confirmation.clone();
        changed["capture"][field] = value;
        assert_eq!(
            confirm(&changed).unwrap_err().code.as_deref(),
            Some("submission_receipt_required"),
            "{field}"
        );
    }
    let response = confirm(&confirmation).unwrap();
    assert_eq!(response["action"]["status"], "submitted");
    assert_eq!(response["action"]["receipt"], confirmation);
    let retry = confirm(&confirmation).unwrap();
    assert_eq!(retry["action"]["receipt"], confirmation);
    assert_eq!(retry["grant"], Value::Null);
    let mut changed = confirmation;
    changed["evidence"]["current_node"] = json!("different");
    assert_eq!(confirm(&changed).unwrap_err().kind, FailureKind::Conflict);
}

#[test]
fn malformed_captures_and_spool_symlinks_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let refused = store_capture(&host, b"[1]").unwrap_err();
    assert_eq!(
        serde_json::to_value(refused.reason()).unwrap(),
        json!({"name":"capture_not_json","fields":{}})
    );
    let log = host.capture_log("chatgpt", "linked");
    let target = dir.path().join("elsewhere");
    std::fs::write(&target, b"untouched").unwrap();
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&target, &log).unwrap();
    assert_eq!(
        store_capture(&host, &capture("linked", "x"))
            .unwrap_err()
            .code
            .as_deref(),
        Some("io")
    );
    assert_eq!(std::fs::read(&target).unwrap(), b"untouched");
}

fn exchange_frames(host: &BrowserHost, frames: &[Value]) -> Vec<Value> {
    let mut request = Vec::new();
    for frame in frames {
        write_frame(&mut request, frame).unwrap();
    }
    let mut response = Vec::new();
    serve(host, &mut request.as_slice(), &mut response).unwrap();
    let mut response = response.as_slice();
    let mut frames = Vec::new();
    while let Some(frame) = read_frame(&mut response).unwrap() {
        frames.push(frame);
    }
    frames
}

#[test]
fn independent_raw_file_has_one_synced_receipt_across_interruption_and_lost_ack() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let mut capture = grok_capture();
    capture["capture_id"] = json!(
        "extension-01800000-0000-7000-8000-000000000000:01800000-0000-7000-8000-000000000001"
    );
    capture["schema_version"] = json!(2);
    // capture_id is the first envelope field even with insertion-ordered JSON.
    let mut envelope = json!({"capture_id":capture["capture_id"]});
    envelope
        .as_object_mut()
        .unwrap()
        .extend(capture.as_object().unwrap().clone());
    let receipt =
        store_capture(&host, &serde_json::to_vec(&envelope).unwrap()).unwrap()["receipt"].clone();
    let read = inspect(&host, &receipt).unwrap();
    let slot = &read["files"][0]["slot"];
    assert_eq!(
        slot["field"],
        "/raw_provider_payload/responses/responses/0/fileAttachmentsMetadata/0"
    );
    let log = host.capture_log("grok", "grok-raw");
    let before = std::fs::read(&log).unwrap();
    let result = json!({"receipt":receipt,"slot":slot,"scope":null,"refusal":null});
    let mut frames = [
        json!({"version":2,"type":"file","result":result,"length":3}),
        json!({"version":2,"type":"data","offset":0,"data":"AA=="}),
        json!({"version":2,"type":"data","offset":1,"data":"/wE="}),
        json!({"version":2,"type":"finish","offset":3,"checksum":"MJFrw5ice6xzYJqFw7/LSBEJq568nZ62i2amnmpiPK8="}),
    ];
    let count = || {
        std::fs::read_dir(log.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().extension().is_some_and(|e| e == "pfile"))
            .count()
    };
    for cut in 1..frames.len() {
        let reply = exchange_frames(&host, &frames[..cut]);
        assert_eq!(reply.last().unwrap()["answer"]["outcome"], "error");
        assert_eq!(count(), 0);
    }
    for (i, key, value) in [
        (2, "offset", json!(0)),
        (0, "length", json!(4)),
        (3, "checksum", json!("different")),
    ] {
        let mut invalid = frames.clone();
        invalid[i][key] = value;
        let reply = exchange_frames(&host, &invalid);
        assert_eq!(reply.last().unwrap()["answer"]["outcome"], "error");
        assert_eq!(count(), 0);
    }
    let stored = |host: &BrowserHost| {
        inspect(host, &receipt).unwrap()["files"][0]
            .get("result")
            .cloned()
    };
    assert_eq!(stored(&host), None);
    // A refusal is held until a later retrieval brings the bytes.
    let mut refusal = result.clone();
    refusal["refusal"] = json!("gone");
    let refused = [
        json!({"version":2,"type":"file","result":refusal,"length":0}),
        json!({"version":2,"type":"finish","offset":0,"checksum":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}),
    ];
    for new in [true, false] {
        let reply = exchange_frames(&host, &refused);
        assert_eq!(reply.last().unwrap()["answer"]["value"]["new"], new);
        assert_eq!(count(), 1);
    }
    assert_eq!(stored(&host), Some(json!({"refusal":"gone"})));
    let frames_out = exchange_frames(&host, &frames);
    assert_eq!(
        frames_out
            .iter()
            .filter_map(|row| row["offset"].as_u64())
            .collect::<Vec<_>>(),
        [0, 1, 3]
    );
    let ack = &frames_out.last().unwrap()["answer"]["value"];
    assert_eq!(ack["new"], true);
    let path = host.spool.join(ack["input"].as_str().unwrap());
    let bytes = std::fs::read(&path).unwrap();
    let verified = polylogue_sources::browser_file::verify(bytes.as_slice()).unwrap();
    assert_eq!(&bytes[verified.body_offset as usize..], &[0, 255, 1]);
    let restarted = host_without_daemon(dir.path());
    assert_eq!(stored(&restarted), Some(json!({"refusal":null})));
    let mut again = ack.clone();
    again["new"] = json!(false);
    assert_eq!(
        exchange_frames(&restarted, &frames).last().unwrap()["answer"]["value"],
        again
    );
    frames[0]["result"]["scope"] = json!("other");
    assert_eq!(
        exchange_frames(&restarted, &frames).last().unwrap()["answer"]["outcome"],
        "error"
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(count(), 2);
    // An earlier extension named its results by a random ID.
    let name = path.file_name().unwrap().to_str().unwrap();
    let earlier = name.replace("body", "01800000-0000-7000-8000-000000000002");
    std::fs::rename(&path, path.with_file_name(earlier)).unwrap();
    assert_eq!(stored(&restarted), Some(json!({"refusal":null})));
    assert_eq!(std::fs::read(&log).unwrap(), before);
}

#[test]
fn native_spool_reply_preserves_order_and_unicode_across_parts() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let ids: Vec<_> = (0..4096).map(|i| format!("conversation-🦀-{i}")).collect();
    let path = host.capture_log("chatgpt", &ids[2048]);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, []).unwrap();
    let reply = exchange(
        &host,
        json!({"version":2,"type":"spooled","provider":"chatgpt","ids":ids}),
    )
    .unwrap();
    assert_eq!(reply["ids"], json!(ids));
    let spooled = reply["spooled"].as_array().unwrap();
    assert_eq!(spooled.len(), ids.len());
    for (i, held) in spooled.iter().enumerate() {
        assert_eq!(held, &(i == 2048));
    }
}

#[test]
fn oversized_decoded_part_is_refused_even_when_its_base64_length_fits() {
    let dir = tempfile::tempdir().unwrap();
    let host = host_without_daemon(dir.path());
    let mut payload = br#"{"version":2,"type":"status"}"#.to_vec();
    payload.resize(65537, b' ');
    let part =
        json!({"version":2,"type":"part","sequence":0,"last":true,"data":B64.encode(payload)});
    let reply = exchange_frames(&host, &[part]);
    assert_eq!(
        reply[0]["answer"]["error"]["reason"]["name"],
        "native_message_invalid"
    );
}
