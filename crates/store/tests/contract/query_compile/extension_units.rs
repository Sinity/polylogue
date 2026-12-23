//! What the browser extension was asked to do: the unit `import_jobs`, and
//! the web-chat turns among `deliveries`, each row standing where its events
//! leave it at the query's instant (docs/query.md, units and fields).
use super::*;
use polylogue_model::chat::{ChatBinding, ChatClaim, ChatStepKind, ChatTurn, ChatUpdate};
use polylogue_model::user::{Delivery, ImportJobCounts, ImportJobReport, NewImportJob, UserWrite};
use polylogue_store::fixture::writer::WriterArchive;
use serde_json::{Value, json};

/// The instant `opts` resolves queries at.
const NOW: i64 = 1_790_000_000_000;

fn rows(fixture: &WriterArchive, text: &str) -> Vec<Value> {
    let program = compile(text, &opts(&[])).unwrap_or_else(|error| panic!("{text}: {error}"));
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    for row in &mut rows {
        polylogue_store::query::execute::present(&program, row).unwrap();
    }
    rows
}

/// Each row's values of `columns`, in the unit's order.
fn table(rows: &[Value], columns: &[&str]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|row| columns.iter().map(|c| row[*c].clone()).collect())
        .collect()
}

fn at(fixture: &mut WriterArchive, before_now: i64, write: UserWrite) {
    fixture
        .user_at(
            write,
            polylogue_model::Timestamp::from_unix_ms(NOW - before_now).unwrap(),
        )
        .unwrap();
}

fn job(id: &str, provider: &str) -> UserWrite {
    UserWrite::ImportJobStart(NewImportJob {
        id: id.into(),
        provider: provider.into(),
        since: None,
    })
}

fn claim_job(by: &str) -> UserWrite {
    UserWrite::ImportJobClaim {
        by: by.into(),
        deferred: Vec::new(),
    }
}

fn claim_generation(f: &WriterArchive, id: &str) -> String {
    f.reads()
        .unwrap()
        .reader()
        .unwrap()
        .current_import_job(id)
        .unwrap()
        .unwrap()
        .events
        .pop()
        .unwrap()
        .request
}

fn report_job(job: &str, by: &str, kind: &str, generation: &str, captured: u64) -> UserWrite {
    UserWrite::ImportJobReport {
        job: job.into(),
        by: by.into(),
        report: ImportJobReport {
            kind: kind.into(),
            generation: generation.into(),
            scope: None,
            historical_position: None,
            counts: ImportJobCounts {
                listed: captured + 2,
                captured,
                unchanged: 2,
                failed: 0,
            },
            detail: None,
        },
    }
}

#[test]
fn import_jobs_unit_lists_provider_imports() {
    let mut f = WriterArchive::new();
    // Finished.
    at(&mut f, 950_000, job("job-finished", "chatgpt"));
    at(&mut f, 940_000, claim_job("ext-1"));
    let finished = claim_generation(&f, "job-finished");
    // The later commit wins even if the wall clock moves backwards.
    at(
        &mut f,
        920_000,
        report_job("job-finished", "ext-1", "verified", &finished, 0),
    );
    at(
        &mut f,
        930_000,
        report_job("job-finished", "ext-1", "finished", &finished, 40),
    );
    // Claimed long ago and quiet since: the claim has expired.
    at(&mut f, 900_000, job("job-quiet", "claude-ai"));
    at(&mut f, 800_000, claim_job("ext-2"));
    // Claimed and renewed by reports within each claim's lifetime.
    at(&mut f, 750_000, job("job-running", "grok"));
    at(&mut f, 700_000, claim_job("ext-3"));
    let running = claim_generation(&f, "job-running");
    at(
        &mut f,
        690_000,
        report_job("job-running", "ext-3", "verified", &running, 0),
    );
    for before in [560_000, 400_000, 240_000, 80_000] {
        at(
            &mut f,
            before,
            report_job("job-running", "ext-3", "progress", &running, 26),
        );
    }
    let columns = [
        "id",
        "provider",
        "state",
        "listed",
        "captured",
        "claimed_by",
    ];
    assert_eq!(
        table(&rows(&f, "import_jobs"), &columns),
        [
            vec![
                json!("job-running"),
                json!("grok"),
                json!("running"),
                json!(28),
                json!(26),
                json!("ext-3")
            ],
            vec![
                json!("job-quiet"),
                json!("claude-ai"),
                json!("waiting"),
                json!(0),
                json!(0),
                Value::Null
            ],
            vec![
                json!("job-finished"),
                json!("chatgpt"),
                json!("finished"),
                json!(42),
                json!(40),
                Value::Null
            ],
        ]
    );
    let ids = |text: &str| {
        rows(&f, text)
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids("import_jobs where state:waiting"), ["job-quiet"]);
    assert_eq!(
        ids("import_jobs where NOT state:(finished|failed|cancelled)"),
        ["job-running", "job-quiet"]
    );
    assert_eq!(ids("import_jobs where claimed_by:ext-3"), ["job-running"]);
}

/// Queues a turn and gives its delivery's ID.
fn queue(
    f: &mut WriterArchive,
    before: i64,
    text: &str,
    conversation: Option<&str>,
    submit: bool,
) -> String {
    let turn = UserWrite::Deliver(Delivery {
        recipient_kind: "session".into(),
        recipient_id: conversation.map(|id| format!("chatgpt:{id}")),
        sender: polylogue_model::DeliverySender::Act,
        event: polylogue_model::DeliveryEvent::Message,
        cwd: None,
        text: text.into(),
        refs: Vec::new(),
        left_out: Vec::new(),
        read_position: None,
        channel: Some(polylogue_model::live::channel::Channel::Browser),
        control: None,
        chat: Some(Box::new(ChatTurn {
            provider: "chatgpt".into(),
            conversation: conversation.map(str::to_owned),
            project: None,
            model: Some("synthetic-model".into()),
            effort: None,
            submit,
            needs_approval: submit && conversation.is_some(),
            attachments: Vec::new(),
        })),
    });
    let at = polylogue_model::Timestamp::from_unix_ms(NOW - before).unwrap();
    f.user_at(turn, at).unwrap()
}

fn claim_action(by: &str) -> UserWrite {
    UserWrite::ChatClaim { by: by.into() }
}

fn report_action(f: &WriterArchive, id: &str, by: &str, update: ChatUpdate) -> UserWrite {
    let reads = f.reads().unwrap();
    let turn = reads.reader().unwrap().chat_turn(id).unwrap().unwrap();
    let (claimed, _) = turn
        .chat_steps()
        .find(|(_, step)| step.step == ChatStepKind::Claimed)
        .unwrap();
    UserWrite::ChatUpdate {
        delivery: id.into(),
        claim: ChatClaim {
            by: by.into(),
            generation: claimed.request.clone(),
        },
        update: Box::new(update),
    }
}

/// The `chat` object of each row `text` selects, with these parts of it.
fn turns(f: &WriterArchive, text: &str, parts: &[&str]) -> Vec<Vec<Value>> {
    let chats: Vec<Value> = rows(f, text)
        .iter()
        .map(|row| row["chat"].clone())
        .collect();
    table(&chats, parts)
}

#[test]
fn deliveries_list_web_chat_turns_where_they_stand() {
    let mut f = WriterArchive::new();
    f.setting("browser.actions", "on");
    let drafted = queue(&mut f, 950_000, "drafted", None, false);
    at(&mut f, 940_000, claim_action("tab-a"));
    let report = report_action(
        &f,
        &drafted,
        "tab-a",
        ChatUpdate::Drafted {
            url: "https://chatgpt.com/".into(),
            model: None,
            effort: None,
            project: None,
            attachment_count: 0,
        },
    );
    at(&mut f, 930_000, report);
    // A submit into an existing conversation waits for the operator.
    queue(&mut f, 900_000, "held", Some("conv-9"), true);
    // Sending began after the clock stepped back, then the claim expired.
    let sent = queue(&mut f, 800_000, "sent", None, true);
    at(&mut f, 790_000, claim_action("tab-b"));
    let begin = report_action(
        &f,
        &sent,
        "tab-b",
        ChatUpdate::BeginSubmit {
            binding: ChatBinding {
                tab: 7,
                document: "document".into(),
                scope: "account".into(),
            },
        },
    );
    at(&mut f, 790_001, begin);
    // Claimed once the sending claim lapsed, before sending, and quiet
    // since: back in the queue. One turn is out at a time, so a held claim
    // is its own fixture below.
    queue(&mut f, 590_000, "returned", None, false);
    at(&mut f, 580_000, claim_action("tab-d"));
    // Another delivery is no turn.
    at(
        &mut f,
        570_000,
        UserWrite::Delivered(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("codex:one".into()),
            sender: polylogue_model::DeliverySender::Hook,
            event: polylogue_model::DeliveryEvent::SessionStart,
            cwd: None,
            text: "a brief".into(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        }),
    );
    let listed = rows(&f, "deliveries");
    let outcomes: Vec<_> = table(&listed, &["outcome", "recipient"]);
    assert_eq!(
        outcomes,
        [
            [json!("delivered"), Value::Null],
            [json!("prepared"), json!("chatgpt:conv-9")],
            [json!("unknown"), Value::Null],
            [json!("prepared"), Value::Null],
            [json!("delivered"), json!("codex:one")],
        ]
    );
    assert_eq!(listed[4]["chat"], Value::Null);
    let parts = ["text", "submit", "state", "conversation", "claimed_by"];
    let null = Value::Null;
    assert_eq!(
        turns(&f, "deliveries where NOT chat_state:unknown", &parts),
        [
            [
                json!("drafted"),
                json!(false),
                json!("drafted"),
                null.clone(),
                null.clone()
            ],
            [
                json!("held"),
                json!(true),
                json!("awaiting_approval"),
                json!("conv-9"),
                null.clone()
            ],
            [
                json!("sent"),
                json!(true),
                json!("outcome_unknown"),
                null.clone(),
                null.clone()
            ],
            [
                json!("returned"),
                json!(false),
                json!("queued"),
                null.clone(),
                null
            ],
        ]
    );
    assert_eq!(
        turns(
            &f,
            "deliveries where chat_state:(awaiting_approval|blocked)",
            &["text"]
        ),
        [[json!("held")]]
    );
}

#[test]
fn a_renewed_claim_on_a_turn_names_its_holder() {
    let mut f = WriterArchive::new();
    f.setting("browser.actions", "on");
    let claimed = queue(&mut f, 650_000, "claimed", None, false);
    at(&mut f, 640_000, claim_action("tab-c"));
    // Each renewal falls within the lifetime of the claim before it.
    for before in [500_000, 350_000, 200_000, 60_000] {
        let renew = report_action(&f, &claimed, "tab-c", ChatUpdate::Renew {});
        at(&mut f, before, renew);
    }
    assert_eq!(
        turns(&f, "deliveries", &["state", "claimed_by"]),
        [[json!("claimed"), json!("tab-c")]]
    );
}
