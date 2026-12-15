//! `import PROVIDER`: the browser extension's import job for a web chat,
//! started, stopped and waited for through the `import` row
//! (docs/extension.md, Importing a provider).
use crate::test_daemon::{self, Call, TestDaemon};
use serde_json::{Value, json};

fn import(d: &TestDaemon, arguments: Value) -> command_surface::Answer<Value> {
    Call::new("import", arguments).answer(&d.daemon)
}

fn claim(d: &TestDaemon, by: &str) -> Value {
    crate::test_answers::ok(Call::new("internal import claim", json!({"by": by})).answer(&d.daemon))
}

#[test]
fn import_provider_cancel_stops_job() {
    let d = test_daemon::start("import provider");
    let started = crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"]})));
    let id = started["job"]["id"].as_str().unwrap().to_owned();
    assert_eq!(started["job"]["status"], "waiting");
    // Starting again while it runs shows the same job.
    let again = crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"]})));
    assert_eq!(again["job"]["id"], id.as_str());
    assert_eq!(claim(&d, "ext-1")["job"]["id"], id.as_str());

    let cancelled =
        crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"], "cancel": true})));
    assert_eq!(cancelled["job"]["id"], id.as_str());
    assert_eq!(cancelled["job"]["status"], "cancelled");
    // Nothing is left to hand out or to cancel.
    assert_eq!(claim(&d, "ext-1")["job"], Value::Null);
    let refused =
        crate::test_answers::refusal(import(&d, json!({"paths": ["chatgpt"], "cancel": true})));
    assert_eq!(refused.code.as_deref(), Some("not_found"));
    assert_eq!(
        refused.message,
        "no import of chatgpt is running; start one with `polylogue import chatgpt`"
    );
}

#[test]
fn import_dot_slash_name_reads_file() {
    let d = test_daemon::start("import a path named like a provider");
    let dir = tempfile::tempdir().unwrap();
    // A ChatGPT export unpacked into a directory that happens to be called
    // `chatgpt`.
    let conversation = json!([{"id": "s9", "title": "A directory named chatgpt", "mapping": {"node": {
        "id": "node", "parent": null, "children": [], "message": {"id": "m9",
        "author": {"role": "user"}, "create_time": 1700000000,
        "content": {"content_type": "text", "parts": ["a directory named chatgpt"]}, "metadata": {}}}},
        "current_node": "node"}]);
    std::fs::create_dir(dir.path().join("chatgpt")).unwrap();
    std::fs::write(
        dir.path().join("chatgpt/conversations.json"),
        serde_json::to_vec(&conversation).unwrap(),
    )
    .unwrap();
    let call = Call::new("import", json!({"paths": ["./chatgpt"]})).cwd(dir.path().to_owned());
    let report = crate::test_answers::ok(call.answer(&d.daemon));
    assert!(report.get("job").is_none(), "{report}");
    assert_eq!(report["refused"], json!([]), "{report}");
    assert_eq!(report["packages"][0]["sessions"], 1, "{report}");
    assert!(
        d.daemon
            .reads
            .reader()
            .unwrap()
            .import_jobs()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn import_provider_wait_continuations_observe_the_same_finished_or_parked_job() {
    for kind in ["finished", "paused"] {
        let d = test_daemon::start("import provider wait");
        let initial = import(
            &d,
            json!({"paths": ["grok"], "since": "2026-01-01", "wait": "1s"}),
        );
        let next = initial
            .envelope
            .next
            .first()
            .expect("a next call")
            .request
            .clone();
        let waited = crate::test_answers::empty(initial);
        let id = waited["job"]["id"].as_str().unwrap();
        assert_eq!(waited["job"]["status"], "waiting");
        assert_eq!(next.operation, "import");
        assert_eq!(next.arguments["job"], id);
        assert_eq!(next.arguments["since"], Value::Null);
        let claimed = claim(&d, "ext-1");
        assert_eq!(claimed["job"]["id"], id);
        for report in ["verified", kind] {
            crate::test_answers::ok(
                Call::new(
                    "internal import report",
                    json!({
                        "id": id, "by": "ext-1",
                        "report": {"kind": report, "generation": claimed["claim"]["generation"],
                            "counts": {"listed": 3, "captured": 1, "unchanged": 2, "failed": 0}},
                    }),
                )
                .answer(&d.daemon),
            );
        }
        let done = crate::test_answers::ok(Call::from_request(&next).answer(&d.daemon));
        assert_eq!(done["job"]["id"], id);
        assert_eq!(done["job"]["status"], kind);
        let jobs = d.daemon.reads.reader().unwrap().import_jobs().unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].events.len(), 4);
    }
}

#[test]
fn import_provider_wait_leaves_the_claim_on_deadline_and_disconnect() {
    use polylogue_store::{cancellation::Cancellation, read::limit::ReadLimit};
    use std::time::{Duration, Instant};

    let d = test_daemon::start("import provider deadline");
    let started = crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})));
    let id = started["job"]["id"].as_str().unwrap();
    assert_eq!(claim(&d, "ext-1")["job"]["id"], id);
    let wait = || {
        Call::new(
            "import",
            json!({"paths": ["grok"], "job": id, "wait": "1m"}),
        )
    };
    let deadline = ReadLimit::new(Duration::from_millis(600), Cancellation::default());
    let answer = wait().within(&deadline).answer(&d.daemon);
    assert!(
        deadline
            .stage_timings()
            .iter()
            .any(|(stage, _)| *stage == "import wait")
    );
    assert_eq!(
        crate::test_answers::empty(answer)["job"]["claimed_by"],
        "ext-1"
    );

    let disconnected = ReadLimit::without_deadline(Cancellation::default());
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| wait().within(&disconnected).answer(&d.daemon));
        let deadline = Instant::now() + Duration::from_secs(5);
        while disconnected.stage() != Some("import wait") && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let was_waiting = disconnected.stage() == Some("import wait");
        disconnected.cancellation.cancel();
        let reply = crate::test_answers::refusal(waiting.join().unwrap());
        assert_eq!(reply.code.as_deref(), Some("cancelled"));
        assert!(was_waiting);
    });
    let jobs = d.daemon.reads.reader().unwrap().import_jobs().unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].events.len(), 2);
    let current = crate::test_answers::ok(import(&d, json!({"paths": ["grok"], "job": id})));
    assert_eq!(current["job"]["claimed_by"], "ext-1");
}

#[test]
fn exact_cancellation_never_stops_a_new_import_using_the_same_provider() {
    let d = test_daemon::start("import provider cancellation");
    let cancelled = crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})))["job"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    crate::test_answers::ok(import(
        &d,
        json!({"paths": ["grok"], "job": cancelled, "cancel": true}),
    ));
    let new = crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})))["job"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let refused = crate::test_answers::refusal(import(
        &d,
        json!({"paths": ["grok"], "job": cancelled, "cancel": true}),
    ));
    assert_eq!(refused.code.as_deref(), Some("job_ended"));
    let refused = crate::test_answers::refusal(import(
        &d,
        json!({"paths": ["claude-ai"], "job": new, "cancel": true}),
    ));
    assert_eq!(refused.code.as_deref(), Some("unknown_import_job"));
    let jobs = d.daemon.reads.reader().unwrap().import_jobs().unwrap();
    assert_eq!(jobs.len(), 2);
    assert_eq!(jobs[0].events.len(), 2);
    assert_eq!(jobs[1].events.len(), 1);
}

/// A reused request ID replays its receipt, however late, with `repeat`
/// and a note that a new request ID acts again: a replayed stop leaves a
/// newer job running, and a replayed start answers its own, ended job.
#[test]
fn a_reused_request_id_replays_its_import_receipt_and_says_so() {
    let d = test_daemon::start("import retries");
    let start = || Call::new("import", json!({"paths": ["chatgpt"]})).id("start-1");
    let started = crate::test_answers::ok(start().answer(&d.daemon));
    let id = started["job"]["id"].as_str().unwrap().to_owned();
    assert!(started.get("repeat").is_none(), "{started}");

    let stop = || Call::new("import", json!({"paths": ["chatgpt"], "cancel": true})).id("stop-1");
    let stopped = crate::test_answers::ok(stop().answer(&d.daemon));
    assert_eq!(stopped["job"]["id"], id.as_str());
    let newer = crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"]})));
    let newer = newer["job"]["id"].as_str().unwrap().to_owned();
    assert_ne!(newer, id);

    let replayed = stop().answer(&d.daemon);
    let shown = format!("{replayed:?}");
    assert!(shown.contains("a new request ID acts again"), "{shown}");
    let replayed = crate::test_answers::ok(replayed);
    assert_eq!(replayed["repeat"], true);
    assert_eq!(replayed["job"]["id"], id.as_str());
    assert_eq!(replayed["job"]["status"], "cancelled");

    // The start's job has ended; replaying the start answers it, not the
    // newer job, and says it is a repeat.
    let restarted = crate::test_answers::ok(start().answer(&d.daemon));
    assert_eq!(restarted["repeat"], true);
    assert_eq!(restarted["job"]["id"], id.as_str());
    assert_eq!(restarted["job"]["status"], "cancelled");
    let current = crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"]})));
    assert_eq!(current["job"]["id"], newer.as_str());
    assert_eq!(current["job"]["status"], "waiting");
}

/// A stop whose request ID already stopped another provider's job is a
/// conflict, not a replay under the wrong provider.
#[test]
fn a_reused_stop_for_another_provider_conflicts() {
    let d = test_daemon::start("import stop provider");
    crate::test_answers::ok(import(&d, json!({"paths": ["chatgpt"]})));
    crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})));
    let stop = |provider: &str| {
        Call::new("import", json!({"paths": [provider], "cancel": true}))
            .id("stop-1")
            .answer(&d.daemon)
    };
    crate::test_answers::ok(stop("chatgpt"));
    let refused = crate::test_answers::refusal(stop("grok"));
    assert_eq!(refused.code.as_deref(), Some("conflict"), "{refused:?}");
    let grok = crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})));
    assert_eq!(grok["job"]["status"], "waiting");
}

#[test]
fn import_check_answers_the_held_job_until_cancelled_and_records_nothing() {
    let d = test_daemon::start("import provider check");
    let started = crate::test_answers::ok(import(&d, json!({"paths": ["grok"]})));
    let id = started["job"]["id"].as_str().unwrap().to_owned();
    let claimed = claim(&d, "ext-1");
    let generation = claimed["claim"]["generation"].clone();
    let check = |by: &str| {
        Call::new(
            "internal import check",
            json!({"id": id, "by": by, "generation": generation}),
        )
        .answer(&d.daemon)
    };
    let events = || {
        d.daemon.reads.reader().unwrap().import_jobs().unwrap()[0]
            .events
            .len()
    };
    let before = events();
    let held = crate::test_answers::ok(check("ext-1"));
    assert_eq!(held["job"]["status"], "running");
    assert_eq!(held["job"]["claimed_by"], "ext-1");
    assert!(held["job"]["claim_expires_at"].is_string(), "{held}");
    assert_eq!(events(), before);
    let other = crate::test_answers::refusal(check("ext-2"));
    assert_eq!(other.code.as_deref(), Some("not_the_claimant"), "{other:?}");
    crate::test_answers::ok(import(&d, json!({"paths": ["grok"], "cancel": true})));
    let ended = crate::test_answers::refusal(check("ext-1"));
    assert_eq!(ended.code.as_deref(), Some("job_ended"), "{ended:?}");
}
