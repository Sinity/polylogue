use super::super::run_line::Delivery;
use super::*;
use polylogue_model::bundle::Record;
use std::path::Path;

fn begin() -> serde_json::Value {
    serde_json::json!({
        "target":"query:synthetic", "view":"transcript",
        "title":{"state":"value", "value":"Synthetic session"},
        "kind":{"kind":"query", "query":"sessions"}, "figures":[],
        "snapshot": {
            "selection":{"kind":"query","query":"a".repeat(64)},"selector":"sessions",
            "ran_at": "2026-01-01T00:00:00Z",
            "read_position": {"index_instance":"synthetic", "index":1, "inputs":1, "authored":1, "queries":1},
            "enabled_alternates":[], "author":"operator"
        },
        "options": ReadOptions::default()
    })
}

fn deliver(
    destination: &Path,
    format: &str,
    failed: bool,
    output: &mut Vec<u8>,
) -> Result<u8, Stop> {
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots::new(destination.parent().unwrap().to_owned()),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let startup = crate::config::Startup::for_test(engine, destination);
    let mut parsed = super::super::line::parse(
        &[
            "sessions".into(),
            "read".into(),
            "--json".into(),
            "--format".into(),
            format.into(),
            "--to".into(),
            destination.to_str().unwrap().into(),
        ],
        true,
    )
    .unwrap();
    super::super::run_line::resolve_read_paths(&mut parsed);
    let mut bytes = Vec::new();
    crate::protocol::stream::event(&mut bytes, "begin", &begin()).unwrap();
    crate::protocol::stream::event(
        &mut bytes,
        "record",
        &serde_json::json!({
            "kind":"original", "record":{"record":"session", "data":{
                "ref":"session:codex:synthetic", "commit":1,
                "session":{"id":"codex:synthetic", "kind":"main"}
            }}, "parts":[]
        }),
    )
    .unwrap();
    if failed {
        let answer: command_surface::Answer<serde_json::Value> =
            command_surface::Answer::error(crate::protocol::failure(
                polylogue_model::Code::ReadOutput,
                "synthetic stream interrupted",
            ));
        crate::protocol::stream::event(&mut bytes, "answer", &answer).unwrap();
    } else {
        let complete = ReadFooter {
            counts: Counts {
                sessions: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        crate::protocol::stream::event(&mut bytes, "complete", &complete).unwrap();
        let answer = command_surface::Answer::ok(serde_json::json!({
            "kind":"steps", "reply":{"resolved":null, "steps":[{
                "verb":"read", "request_id":null,
                "outcome":{"status":"done", "reply":{"kind":"streamed", "reply":complete}, "undo":[]}
            }]}
        }));
        crate::protocol::stream::event(&mut bytes, "steps", &answer).unwrap();
        crate::protocol::stream::event(&mut bytes, "answer", &answer).unwrap();
    }
    Publication::default().receive(
        &startup.client,
        &Delivery::words(&parsed.sent().unwrap(), &parsed.request.arguments, &parsed),
        &mut Default::default(),
        output,
        |callback| {
            if format != "jsonl" {
                // The grouped bundle's destination disappears after admission.
                std::fs::remove_dir(destination).unwrap();
            }
            crate::client::receive(&mut bytes.as_slice(), None, callback)
        },
    )
}

#[test]
fn a_streamed_bundle_over_current_data_carries_no_missing_work() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    std::fs::create_dir(&destination).unwrap();
    assert_eq!(
        deliver(&destination, "jsonl", false, &mut Vec::new()).unwrap(),
        0
    );
    let records: Vec<Record> = serde_json::Deserializer::from_reader(
        std::fs::File::open(destination.join("records.jsonl")).unwrap(),
    )
    .into_iter()
    .map(Result::unwrap)
    .collect();
    assert_eq!(records.len(), 2);
    let Record::Manifest(manifest) = &records[0] else {
        panic!("manifest first")
    };
    assert!(manifest.missing.is_empty());
    assert!(
        serde_json::to_value(manifest)
            .unwrap()
            .get("missing")
            .is_none()
    );
    assert_eq!(records[1].reference(), Some("session:codex:synthetic"));
}

#[test]
fn grouped_bundles_keep_the_requested_members_when_the_directory_disappears() {
    use polylogue_model::bundle::{InventoryRecord, MemberKind};
    let root = tempfile::tempdir().unwrap();
    for (format, extension) in [("json", "json"), ("html", "html"), ("markdown", "md")] {
        let destination = root.path().join(format);
        std::fs::create_dir(&destination).unwrap();
        assert_eq!(
            deliver(&destination, format, false, &mut Vec::new()).unwrap(),
            0
        );
        let inventory: Vec<InventoryRecord> = serde_json::Deserializer::from_reader(
            std::fs::File::open(destination.join("members.jsonl")).unwrap(),
        )
        .into_iter()
        .map(Result::unwrap)
        .collect();
        let path = format!("codex/synthetic.{extension}");
        let member = std::fs::read(destination.join(&path)).unwrap();
        if format == "json" {
            assert_eq!(inventory.len(), 1);
            assert_eq!(inventory[0].kind, MemberKind::Records);
            assert_eq!(inventory[0].file.path, path);
            let records: Vec<Record> = serde_json::from_slice(&member).unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].reference(), Some("session:codex:synthetic"));
        } else {
            assert_eq!(inventory.len(), 3);
            assert_eq!(inventory[0].file.path, "records.jsonl");
            assert_eq!(inventory[1].kind, MemberKind::Rendered);
            assert_eq!(
                inventory[1].reference.as_deref(),
                Some("session:codex:synthetic")
            );
            assert_eq!(inventory[1].file.path, path);
            let index = format!("index.{extension}");
            assert_eq!(inventory[2].file.path, index);
            assert!(
                std::fs::read_to_string(destination.join(index))
                    .unwrap()
                    .contains(&path)
            );
        }
        for entry in inventory {
            let bytes = std::fs::read(destination.join(entry.file.path)).unwrap();
            assert_eq!(entry.file.size, bytes.len() as u64);
            assert_eq!(entry.file.hash, polylogue_model::BlobHash::of(&bytes));
        }
    }
}

#[test]
fn streamed_primary_bundle_preserves_terminal_error_without_publication() {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("bundle");
    std::fs::create_dir(&destination).unwrap();
    let mut output = Vec::new();
    let code = deliver(&destination, "jsonl", true, &mut output).unwrap();
    let events = serde_json::Deserializer::from_slice(&output)
        .into_iter::<serde_json::Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| event["event"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["begin", "record", "answer"]
    );
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_value(events[2]["data"].clone()).unwrap();
    assert_eq!(code, answer.exit_code());
    let command_surface::Outcome::Error(error) = answer.outcome else {
        panic!("a failure answer is required")
    };
    assert_eq!(error.code.as_deref(), Some("read_output"));
    assert_eq!(error.message, "synthetic stream interrupted");
    assert!(
        answer
            .envelope
            .notes
            .iter()
            .any(|note| note.contains("staged bundle kept at"))
    );
    assert!(!destination.join("manifest.json").exists());
    assert!(!destination.join("records.jsonl").exists());
    let kept: Vec<_> = std::fs::read_dir(root.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".polylogue-bundle-")
        })
        .collect();
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert!(kept[0].join("_staging/begin.json").is_file());
}

/// Runs a streamed line, printed for a person, over the given events.
fn stream_line(
    root: &Path,
    words: &[&str],
    events: &[(&str, serde_json::Value)],
) -> Result<u8, Stop> {
    observe_stream_line(root, words, events, &mut Vec::new(), |_| {})
}

fn observe_stream_line(
    root: &Path,
    words: &[&str],
    events: &[(&str, serde_json::Value)],
    output: &mut Vec<u8>,
    mut after: impl FnMut(&str),
) -> Result<u8, Stop> {
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots::new(root.to_owned()),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let startup = crate::config::Startup::for_test(engine, &root.join("archive"));
    let words: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
    let parsed = super::super::line::parse(&words, true).unwrap();
    let mut bytes = Vec::new();
    for (event, data) in events {
        crate::protocol::stream::event(&mut bytes, event, data).unwrap();
    }
    Publication::default().receive(
        &startup.client,
        &Delivery::words(&parsed.sent().unwrap(), &parsed.request.arguments, &parsed),
        &mut Default::default(),
        output,
        |callback| {
            crate::client::receive(&mut bytes.as_slice(), None, |frame| {
                let event = frame.event.clone();
                let stop = callback(frame)?;
                after(&event);
                Ok(stop)
            })
        },
    )
}

#[test]
fn a_read_file_encodes_during_transfer_and_publishes_only_after_completion() {
    let text = ReadItem {
        source: Source::record("session:codex:synthetic"),
        kind: ItemKind::Text {
            text: "archived synthetic text\n".repeat(4096),
        },
    };
    let item = ReadPart::Item(text);
    let record = serde_json::to_value(ReadRecord::Presentation {
        parts: vec![item.clone()],
    })
    .unwrap();
    let footer = ReadFooter {
        shown: 1,
        count: ValueState::known(1),
        ..Default::default()
    };
    let mismatched = ReadFooter {
        counts: Counts {
            sessions: 1,
            ..Default::default()
        },
        ..footer.clone()
    };
    for (ending, failure) in [
        (None, Some("connection closed before the final answer")),
        (Some(&mismatched), Some("counts disagree")),
        (Some(&footer), None),
    ] {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("reading.jsonl");
        std::fs::write(&destination, b"previous reading").unwrap();
        let mut events = vec![("begin", begin()), ("record", record.clone())];
        if let Some(ending) = ending {
            events.push(("complete", serde_json::to_value(ending).unwrap()));
            let answer = serde_json::to_value(command_surface::Answer::ok(serde_json::json!({
                "kind":"steps", "reply":{"resolved":null, "steps":[{
                    "verb":"read", "request_id":null,
                    "outcome":{"status":"done", "reply":{"kind":"streamed", "reply":ending}, "undo":[]}
                }]}
            })))
            .unwrap();
            events.push(("steps", answer.clone()));
            events.push(("answer", answer));
        }
        let temporary = || {
            std::fs::read_dir(root.path())
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .find(|path| {
                    path.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(".tmp")
                })
        };
        let mut output = Vec::new();
        let result = observe_stream_line(
            root.path(),
            &[
                "sessions",
                "read",
                "--format",
                "jsonl",
                "--to",
                destination.to_str().unwrap(),
                "--json",
            ],
            &events,
            &mut output,
            |event| {
                if event == "record" {
                    let partial = std::fs::read(temporary().expect("a staged reading")).unwrap();
                    let text = b"archived synthetic text";
                    assert!(partial.windows(text.len()).any(|window| window == text));
                    assert_eq!(std::fs::read(&destination).unwrap(), b"previous reading");
                }
            },
        );
        assert!(temporary().is_none());
        if let Some(failure) = failure {
            let error = match result {
                Err(Stop::Local(error)) => error,
                Err(Stop::Refused(answer)) => answer.failure().unwrap().message.clone(),
                Ok(6) => {
                    let event: serde_json::Value = serde_json::from_slice(
                        output
                            .trim_ascii_end()
                            .rsplit(|&c| c == b'\n')
                            .next()
                            .unwrap(),
                    )
                    .unwrap();
                    assert_eq!(event["event"], "answer");
                    assert_eq!(event["data"]["error"]["kind"], "not_running");
                    event["data"]["error"]["message"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                }
                Ok(code) => panic!("the incomplete reading must fail, got {code}"),
            };
            assert!(error.contains(failure), "{error}");
            assert_eq!(std::fs::read(&destination).unwrap(), b"previous reading");
        } else {
            assert_eq!(result.unwrap(), 0);
            let output = std::fs::read_to_string(&destination).unwrap();
            let parts: Vec<ReadPart> = serde_json::Deserializer::from_str(&output)
                .into_iter()
                .collect::<Result<_, _>>()
                .unwrap();
            let mut header: ReadHeader = serde_json::from_value(begin()).unwrap();
            header.snapshot = None;
            header.options = None;
            assert_eq!(
                parts,
                [
                    ReadPart::Header(header),
                    item.clone(),
                    ReadPart::Footer(Box::new(footer.clone()))
                ]
            );
        }
    }
}

/// docs/interfaces.md#exit-codes: a line exits with its failed step's
/// code, and a step whose output cannot be delivered here has failed.
#[test]
fn streamed_line_with_failed_delivery_exits_nonzero() {
    use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome, StepReport, StepsAnswer};
    let root = tempfile::tempdir().unwrap();
    let steps = command_surface::Answer::ok(LineAnswer::Steps(StepsAnswer {
        resolved: None,
        steps: vec![StepReport {
            verb: "read".into(),
            request_id: None,
            outcome: StepOutcome::Done {
                reply: StepAnswer::Attachment(Box::new(crate::protocol::line::BytePage {
                    descriptor: None,
                    input: None,
                    blob: polylogue_model::BlobHash::of(b"synthetic attachment"),
                    size: 20,
                    offset: 0,
                    content_base64: "c3ludGhldGljIGF0dGFjaG1lbnQ=".into(),
                    next: None,
                })),
                undo: vec![],
            },
        }],
    }));
    let steps = serde_json::to_value(steps).unwrap();
    assert_eq!(
        stream_line(
            root.path(),
            // An attachment's bytes are one text reply, which a directory
            // cannot take.
            &["sessions", "read", "--to", "out/"],
            &[("steps", steps.clone()), ("answer", steps)],
        )
        .unwrap(),
        2
    );
}

/// A read this stream received degraded keeps the line degraded (5), even
/// when the line's final answer is ok.
#[test]
fn write_out_keeps_the_earlier_failure_status() {
    let mut header = begin();
    header["snapshot"]["incomplete"] = serde_json::json!(["synthetic missing index"]);
    assert_eq!(write_with_snapshot(header), 5);
}

#[test]
fn write_out_of_a_read_with_missing_work_is_degraded() {
    use polylogue_model::missing::{Missing, MissingKind};
    let mut header = begin();
    header["snapshot"]["missing"] =
        serde_json::to_value([Missing::counted(MissingKind::SearchText, 3, false)]).unwrap();
    assert_eq!(write_with_snapshot(header), 5);
}

fn write_with_snapshot(header: serde_json::Value) -> u8 {
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("reading.jsonl");
    let complete = ReadFooter {
        counts: Counts {
            sessions: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let answer = serde_json::to_value(command_surface::Answer::ok(serde_json::json!({
        "kind":"steps", "reply":{"resolved":null, "steps":[{
            "verb":"read", "request_id":null,
            "outcome":{"status":"done", "reply":{"kind":"streamed", "reply":complete}, "undo":[]}
        }]}
    })))
    .unwrap();
    let code = stream_line(
        root.path(),
        &[
            "sessions",
            "read",
            "--format",
            "jsonl",
            "--to",
            destination.to_str().unwrap(),
        ],
        &[
            ("begin", header),
            (
                "record",
                serde_json::json!({
                    "kind":"original", "record":{"record":"session", "data":{
                        "ref":"session:codex:synthetic", "commit":1,
                        "session":{"id":"codex:synthetic", "kind":"main"}
                    }}, "parts":[]
                }),
            ),
            ("complete", serde_json::to_value(&complete).unwrap()),
            ("steps", answer.clone()),
            ("answer", answer),
        ],
    )
    .unwrap();
    assert!(destination.is_file());
    code
}

/// A read the client stops at its socket deadline is the daemon's timeout.
/// A reference is offered again without a deadline; a query, which may rank
/// its rows, is told to narrow instead (docs/query.md, Deadlines).
#[test]
fn a_client_read_deadline_keeps_the_timeout_and_next_request() {
    let root = tempfile::tempdir().unwrap();
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots::new(root.path().to_owned()),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let startup = crate::config::Startup::for_test(engine, root.path());
    for (words, lifted, hint) in [
        (
            &["session:claude-code:ID", "read", "--follow"][..],
            true,
            "rerun without a deadline (`deadline: null`; `--deadline none` on the command line)",
        ),
        (
            &["messages where synthetic"][..],
            false,
            "narrow to one session or a shorter time range",
        ),
        (
            &["messages where session:claude-code:ID synthetic"][..],
            false,
            "narrow to a shorter time range",
        ),
    ] {
        let mut line: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
        line.extend(["--deadline".into(), "200".into()]);
        let parsed = super::super::line::parse(&line, false).unwrap();
        for remaining in [
            std::time::Duration::ZERO,
            std::time::Duration::from_millis(1),
        ] {
            let (mut socket, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
            let until = std::time::Instant::now() + remaining;
            let call = parsed.sent().unwrap();
            let result = Publication::default().receive(
                &startup.client,
                &Delivery::words(&call, &parsed.request.arguments, &parsed),
                &mut Default::default(),
                &mut Vec::new(),
                |callback| crate::client::receive(&mut socket, Some(until), callback),
            );
            let Err(Stop::Refused(answer)) = result else {
                panic!("a client deadline must return the read deadline reply");
            };
            let error = answer.failure().unwrap();
            assert_eq!(
                (
                    error.code.as_deref(),
                    error.kind,
                    error.retryable,
                    answer.exit_code(),
                    answer.http_status()
                ),
                (
                    Some("deadline_exceeded"),
                    command_surface::FailureKind::Timeout,
                    true,
                    7,
                    Some(504)
                )
            );
            assert_eq!(error.message, "the read deadline was exceeded");
            assert_eq!(error.hint.as_deref(), Some(hint), "{line:?}");
            if !lifted {
                assert!(answer.envelope.next.is_empty(), "{line:?}");
                continue;
            }
            assert_eq!(answer.envelope.next.len(), 1);
            let mut expected = call;
            expected.deadline = command_surface::Deadline::None;
            assert_eq!(
                answer.envelope.next[0].request.arguments,
                expected.arguments
            );
            assert_eq!(answer.envelope.next[0].request, expected);
        }
    }
}

#[test]
fn terminal_failure_keeps_the_first_file_and_aborts_the_open_file() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let first = root.path().join("first.jsonl");
    let second = root.path().join("second.jsonl");
    std::fs::write(&second, "original").unwrap();
    let footer = ReadFooter::default();
    let prefix = command_surface::Answer::ok(
        json!({"kind":"steps","reply":{"resolved":null,"steps":[
            {"verb":"read","request_id":"line-1","outcome":{"status":"done","reply":{"kind":"streamed","reply":footer}}}
        ]}}),
    );
    let error =
        crate::protocol::failure(polylogue_model::Code::BadRequest, "interrupted second read");
    let terminal = command_surface::Answer::from(command_surface::Outcome::ErrorAfter {
        value: json!({"kind":"steps","reply":{"resolved":null,"steps":[
            {"verb":"read","request_id":"line-2","outcome":{"status":"failed","error":error}},
            {"verb":"read","request_id":null,"outcome":{"status":"not_run"}}
        ]}}),
        error,
    });
    let mut output = Vec::new();
    let code = observe_stream_line(
        root.path(),
        &[
            "sessions",
            "read",
            "--to",
            first.to_str().unwrap(),
            "read",
            "--to",
            second.to_str().unwrap(),
            "read",
            "--json",
        ],
        &[
            ("begin", begin()),
            ("complete", json!(footer)),
            ("steps", json!(prefix)),
            ("begin", begin()),
            ("answer", json!(terminal)),
        ],
        &mut output,
        |_| {},
    )
    .unwrap();
    assert_eq!(code, 2);
    assert!(first.is_file());
    assert_eq!(std::fs::read_to_string(second).unwrap(), "original");
    let events = serde_json::Deserializer::from_slice(&output)
        .into_iter::<serde_json::Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| event["event"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["begin", "complete", "written", "steps", "begin", "answer"]
    );
    assert_eq!(events.last().unwrap()["data"], json!(terminal));
}

#[test]
fn written_and_exit_agree_on_empty_and_incomplete_readings() {
    for (incomplete, expected) in [(false, 1), (true, 5)] {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("reading.jsonl");
        let mut header = begin();
        if incomplete {
            header["snapshot"]["incomplete"] = serde_json::json!(["index behind"]);
        }
        let footer = ReadFooter::default();
        let answer = serde_json::to_value(command_surface::Answer::ok(serde_json::json!({
            "kind":"steps","reply":{"resolved":null,"steps":[{"verb":"read","request_id":null,
            "outcome":{"status":"done","reply":{"kind":"streamed","reply":footer},"undo":[]}}]}
        })))
        .unwrap();
        let mut output = Vec::new();
        let exit = observe_stream_line(
            root.path(),
            &[
                "sessions",
                "read",
                "--json",
                "--format",
                "jsonl",
                "--to",
                file.to_str().unwrap(),
            ],
            &[
                ("begin", header),
                ("complete", serde_json::to_value(footer).unwrap()),
                ("steps", answer.clone()),
                ("answer", answer),
            ],
            &mut output,
            |_| {},
        )
        .unwrap();
        let written = serde_json::Deserializer::from_slice(&output)
            .into_iter::<serde_json::Value>()
            .map(Result::unwrap)
            .find(|v| v["event"] == "written")
            .unwrap();
        let receipt: command_surface::Answer<serde_json::Value> =
            serde_json::from_value(written["data"].clone()).unwrap();
        assert_eq!((receipt.exit_code(), exit), (expected, expected));
        assert!(file.is_file());
    }
}

#[test]
fn document_encoding_and_destination_bind_delivery_before_sending() {
    use super::super::{line::parse, run_line::resolve_read_paths};
    use crate::daemon::service::line::streams;
    use crate::protocol::line::Rows;
    for (options, expected) in [
        ("--format citation", ReadDelivery::Stream),
        ("--format csv", ReadDelivery::Stream),
        ("--format json", ReadDelivery::Page),
        ("--to sample.md", ReadDelivery::Stream),
        ("--to .", ReadDelivery::Bundle),
        ("--dry-run --format citation", ReadDelivery::Page),
    ] {
        for machine in [false, true] {
            let mut args = vec!["sessions".to_owned(), "read".to_owned()];
            args.extend(options.split_whitespace().map(str::to_owned));
            if machine {
                args.push("--json".into());
            }
            let mut parsed = parse(&args, true).unwrap();
            resolve_read_paths(&mut parsed);
            let request = parsed.sent().unwrap();
            let rows: Rows = serde_json::from_value(request.arguments.clone()).unwrap();
            let delivery = Delivery::words(&request, &parsed.request.arguments, &parsed);
            let read = delivery.read(0).unwrap();
            assert_eq!(read.delivery, expected, "{args:?}");
            assert_eq!(streams(&rows), expected.streams(), "{args:?}");
            assert_eq!(streams(&parsed.request.arguments), streams(&rows));
            if expected == ReadDelivery::Bundle {
                assert!(read.options.show.iter().any(|name| name == "inherited"));
                assert_eq!(
                    request.arguments["steps"][0]["show"],
                    serde_json::json!(read.options.show)
                );
            }
        }
    }
}

#[test]
fn rejected_frames_never_reach_json_or_publish_a_file() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("reading.jsonl");
    let empty = json!(command_surface::Answer::ok(json!({
        "kind":"steps","reply":{"resolved":null,"steps":[]}
    })));
    for (started, event, data) in [
        (false, "record", json!({"kind":"presentation","parts":[]})),
        (false, "complete", json!(ReadFooter::default())),
        (false, "unknown", json!({})),
        (true, "begin", begin()),
        (true, "steps", empty.clone()),
        (true, "candidate", json!({})),
        (false, "steps", empty),
    ] {
        let mut frames = Vec::new();
        if started {
            frames.push(("begin", begin()));
        }
        frames.push((event, data));
        let mut output = Vec::new();
        let result = observe_stream_line(
            root.path(),
            &[
                "sessions",
                "read",
                "--to",
                destination.to_str().unwrap(),
                "--json",
            ],
            &frames,
            &mut output,
            |_| {},
        );
        assert!(result.is_err(), "{event}");
        assert_eq!(
            output.iter().filter(|&&byte| byte == 10).count(),
            usize::from(started),
            "{event}"
        );
        assert!(!destination.exists());
    }
}

#[test]
fn reconnect_after_publication_keeps_the_file_and_its_degraded_exit() {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("reading.jsonl");
    let engine = polylogue_engine::Config::new(
        polylogue_engine::Roots::new(root.path().to_owned()),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-01-01T00:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let startup = crate::config::Startup::for_test(engine, &root.path().join("archive"));
    let words = [
        "session:codex:synthetic",
        "note",
        "accepted",
        "read",
        "--to",
        path.to_str().unwrap(),
    ]
    .map(str::to_owned);
    let mut parsed = super::super::line::parse(&words, true).unwrap();
    // Only the confirmed suffix of a durable picker (or its prefix)
    // is eligible for reconnect. A plain read must keep the disconnect.
    parsed.request.arguments.picked = Some(crate::protocol::line::Picked {
        line: "pick".into(),
        ordinals: vec![1],
    });
    let request = parsed.sent().unwrap();
    let delivery = Delivery::words(&request, &parsed.request.arguments, &parsed);
    assert!(delivery.reconnect());
    let mut publication = Publication::default();
    let mut state = Default::default();
    let mut header = begin();
    header["snapshot"]["incomplete"] = json!(["missing index"]);
    let footer = ReadFooter::default();
    let mut bytes = Vec::new();
    let prior = command_surface::Answer::ok(
        json!({"kind":"steps","reply":{"resolved":null,"steps":[
            {"verb":"note","request_id":"line-1","outcome":{"status":"done","reply":{"kind":"wrote","reply":{"id":"n1","repeat":false}}}}
        ]}}),
    );
    crate::protocol::stream::event(&mut bytes, "steps", &prior).unwrap();
    crate::protocol::stream::event(&mut bytes, "begin", &header).unwrap();
    crate::protocol::stream::event(&mut bytes, "complete", &footer).unwrap();
    let mut receive = |mut wire: &[u8]| {
        publication.receive(
            &startup.client,
            &delivery,
            &mut state,
            &mut Vec::new(),
            |callback| crate::client::receive(&mut wire, None, callback),
        )
    };
    assert!(matches!(receive(&bytes), Err(Stop::Refused(_))));
    assert!(path.exists());
    std::fs::write(&path, "already delivered").unwrap();
    let steps = command_surface::Answer::ok(
        json!({"kind":"steps","reply":{"resolved":null,"steps":[
            {"verb":"read","request_id":"line-2","outcome":{"status":"done","reply":{"kind":"streamed","reply":footer}}}
        ]}}),
    );
    crate::protocol::stream::event(&mut bytes, "steps", &steps).unwrap();
    let end =
        command_surface::Answer::ok(json!({"kind":"steps","reply":{"resolved":null,"steps":[]}}));
    crate::protocol::stream::event(&mut bytes, "answer", &end).unwrap();
    assert_eq!(receive(&bytes).unwrap(), 5);
    assert_eq!(state.offset, 2);
    assert_eq!(std::fs::read_to_string(path).unwrap(), "already delivered");
}
