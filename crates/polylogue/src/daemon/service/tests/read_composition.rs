//! A stream of a reading and the pages of the same reading come from one
//! composition (docs/reading.md, Paging and budgets).
mod bundles;
mod joint;
mod long_answer;
mod recorded_request;
use crate::daemon::service::{Daemon, Runtime};
use crate::operation::Caller;
use crate::test_daemon::{Call, read_call};
use polylogue_model::Reference;
use polylogue_model::read::*;
use polylogue_reading::ReadRequest;
use polylogue_testkit::{ClaudeHome, Morrow, MorrowSet, read::Items, session};

fn morrow() -> (Morrow, Runtime) {
    let archive = Morrow::build(MorrowSet::Main);
    let runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    (archive, runtime)
}

fn captured(home: &ClaudeHome, chunk: u64) -> Runtime {
    {
        let (mut engine, _lock) = home.engine(chunk);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let mut config = home.config(chunk);
    config.captures = false;
    crate::test_daemon::start_runtime(&home.root, config).unwrap()
}

fn request(target: &str, view: View, delivery: ReadDelivery, budget: ReadBudget) -> ReadRequest {
    ReadRequest {
        delivery,
        budget,
        format: if delivery == ReadDelivery::Page {
            Format::Json
        } else {
            Format::Jsonl
        },
        ..ReadRequest::new(
            target,
            ReadOptions {
                view,
                ..ReadOptions::default()
            },
        )
    }
}

fn check_page(page: ReadPage) -> ReadPage {
    if page.document.header.view != View::Tree {
        let bytes = polylogue_render::json_bytes(&page).unwrap().len();
        assert!(
            bytes <= PageBudget::default().bytes.get(),
            "page is {bytes} bytes"
        );
    }
    page
}

fn page(d: &Daemon, call: Call) -> ReadPage {
    check_page(crate::test_answers::read(call.answer(d)))
}

fn ready_page(d: &Daemon, ready: &ReadyCall) -> ReadPage {
    let caller = Caller::local(command_surface::Via::Daemon, Default::default());
    page(d, Call::from_request(&ready.request).caller(caller))
}

/// The items of every page reached by following `next` from the first page.
fn paged(d: &Daemon, target: &str, view: View, budget: u64) -> Vec<ReadItem> {
    let mut current = page(
        d,
        read_call(request(
            target,
            view,
            ReadDelivery::Page,
            ReadBudget::Tokens(budget),
        )),
    );
    let mut items = Items::default();
    loop {
        items.extend(&current.document.items);
        let Some(next) = current.document.footer.next else {
            break;
        };
        current = ready_page(d, &next);
    }
    items.finish()
}

/// The typed records delivered by the line's streamed read.
fn stream_records(d: &Daemon, call: Call) -> Vec<ReadRecord> {
    let (bytes, answer) = call.answer_with_events(d);
    delivered_records(&bytes, &answer)
}

fn delivered_records(
    bytes: &[u8],
    answer: &command_surface::Answer<serde_json::Value>,
) -> Vec<ReadRecord> {
    assert!(!answer.is_error(), "{answer:?}");
    let frames = command_surface::SseDecoder::new().push(bytes).unwrap();
    assert_eq!(
        frames.first().map(|frame| frame.event.as_str()),
        Some("begin")
    );
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame.event == "complete")
            .count(),
        1
    );
    frames
        .into_iter()
        .filter(|frame| frame.event == "record")
        .map(|frame| serde_json::from_str(&frame.data).unwrap())
        .collect()
}

/// The items a stream of the reading sends, in order.
fn stream_of(d: &Daemon, request: ReadRequest) -> Vec<ReadItem> {
    let request = ReadRequest {
        delivery: ReadDelivery::Stream,
        format: Format::Jsonl,
        ..request
    };
    stream_records(d, read_call(request))
        .into_iter()
        .filter_map(|record| match record {
            ReadRecord::Presentation { parts } => Some(parts),
            _ => None,
        })
        .flatten()
        .map(|part| match part {
            ReadPart::Item(item) => item,
            other => panic!("a streamed record holds an item: {other:?}"),
        })
        .collect()
}

#[test]
fn stream_equals_concatenated_pages() {
    let (_archive, runtime) = morrow();
    let d = &runtime.daemon;
    for n in 1..=8 {
        let target = Reference::Session(session(n)).to_string();
        for view in [View::Transcript, View::Dialogue, View::Context, View::Tree] {
            let stream = stream_of(
                d,
                request(&target, view, ReadDelivery::Stream, ReadBudget::Default),
            );
            assert!(!stream.is_empty(), "{target} {view}");
            // Small pages cut the reading in many places and items into
            // fragments; the default page is the common case.
            for budget in [150, 4000] {
                assert_eq!(
                    paged(d, &target, view, budget),
                    stream,
                    "{target} in the {view} view, pages of {budget} tokens"
                );
            }
        }
    }
}

#[test]
fn backward_pages_number_from_the_end() {
    let (_archive, runtime) = morrow();
    let d = &runtime.daemon;
    let first = || {
        read_call(request(
            "sessions",
            View::Transcript,
            ReadDelivery::Page,
            ReadBudget::Tokens(150),
        ))
    };
    // Forward to the last page.
    let mut forward = Items::default();
    let mut current = page(d, first());
    let last = loop {
        forward.extend(&current.document.items);
        match &current.document.footer.next {
            Some(next) => current = ready_page(d, next),
            None => break current,
        }
    };
    let forward = forward.finish();
    // Back from the last page to the first, through `previous`.
    let mut backward = vec![last];
    while let Some(previous) = &backward.last().unwrap().document.footer.previous {
        let page = ready_page(d, previous);
        backward.push(page);
    }
    assert!(backward.len() > 2, "the reading spans several pages");
    backward.reverse();
    let mut walked = Items::default();
    for page in &backward {
        // A page numbers its rows from its first row, whichever way it was
        // read: the first fragment on a page is in its row 0, and rows only
        // grow through the page.
        let rows: Vec<u64> = page
            .document
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Fragment { position, .. } => Some(position.selection.row),
                _ => None,
            })
            .collect();
        if let Some(first_row) = rows.first()
            && matches!(
                page.document.items.first().map(|item| &item.kind),
                Some(ItemKind::Fragment { .. })
            )
        {
            assert_eq!(*first_row, 0);
        }
        assert!(rows.windows(2).all(|pair| pair[0] <= pair[1]), "{rows:?}");
        walked.extend(&page.document.items);
    }
    assert_eq!(walked.finish(), forward);
}

fn with_outer_options(
    mut request: command_surface::RunnableRequest,
) -> command_surface::RunnableRequest {
    request.arguments["all"] = true.into();
    request.deadline = command_surface::Deadline::None;
    request.budget_tokens = command_surface::TokenBudget::Tokens(8192);
    request.format = command_surface::Format::Json;
    request
}

fn assert_outer_options(ready: &ReadyCall, deadline: command_surface::Deadline) {
    let request = &ready.request;
    assert_eq!(request.operation, "rows");
    assert_eq!(request.arguments["all"], true);
    assert_eq!(request.deadline, deadline);
    assert_eq!(
        request.budget_tokens,
        command_surface::TokenBudget::Tokens(8192)
    );
    assert!(!request.fresh);
    assert_eq!(request.format, command_surface::Format::Json);
    assert!(request.cursor.is_none());
}

#[test]
fn fixed_read_continuations_carry_the_accepted_outer_options_and_owner() {
    use serde_json::json;

    let home = ClaudeHome::new();
    for (id, text) in [
        ("first", "First source prose. "),
        ("second", "Second source prose. "),
    ] {
        home.append(
            "fixed.jsonl",
            &polylogue_testkit::claude_user(id, "fixed", &text.repeat(40)),
        );
    }
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let call = Call::new(
        "rows",
        json!({
            "references": ["message:claude-code:second", "message:claude-code:first", "message:claude-code:second"],
            "steps": [{"verb": "read", "view": "dialogue", "budget": 350}]
        }),
    );
    let mut caller = call.caller.clone();
    caller.allows_read_effects = false;
    let first = with_outer_options(call.request.clone());
    let mut current =
        crate::test_answers::read(Call::from_request(&first).caller(caller.clone()).answer(d));
    let next = current
        .document
        .footer
        .next
        .as_ref()
        .expect("fixed rows continue");
    let run = next.request.arguments["steps"][0]["fixed_run"]
        .as_str()
        .unwrap()
        .to_owned();
    let other_reader = Call::new("rows", json!(null)).by_operator().caller;
    assert_eq!(
        crate::test_answers::refusal(
            Call::from_request(&next.request)
                .caller(other_reader.clone())
                .answer(d)
        )
        .code
        .as_deref(),
        Some("not_found")
    );

    let mut items = Items::default();
    for _ in 0..20 {
        items.extend(&current.document.items);
        let Some(next) = current.document.footer.next else {
            let items = items.finish();
            let prose: Vec<_> = items
                .iter()
                .filter_map(|item| match &item.kind {
                    ItemKind::Text { text }
                        if text.starts_with("First source")
                            || text.starts_with("Second source") =>
                    {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                prose,
                [
                    "Second source prose. ".repeat(40),
                    "First source prose. ".repeat(40),
                    "Second source prose. ".repeat(40),
                ]
            );
            return;
        };
        assert_outer_options(&next, command_surface::Deadline::None);
        assert!(next.request.arguments["selection"].is_null());
        assert!(next.request.arguments["references"].is_null());
        assert_eq!(next.request.arguments["steps"][0]["fixed_run"], run);
        assert!(next.request.arguments["steps"][0]["cursor"].is_string());
        current = crate::test_answers::read(
            Call::from_request(&next.request)
                .caller(caller.clone())
                .answer(d),
        );
    }
    panic!("the fixed population should finish within twenty pages");
}

#[test]
fn streamed_child_open_inherits_outer_options_with_its_own_target_and_deadline() {
    let (_archive, runtime) = morrow();
    let d = &runtime.daemon;
    let mut read = request(
        &Reference::Session(session(2)).to_string(),
        View::Dialogue,
        ReadDelivery::Stream,
        ReadBudget::Default,
    );
    read.options.show.push("spawns:card".into());
    let call = read_call(read);
    let parent = with_outer_options(call.request.clone());
    let (bytes, answer) = Call::from_request(&parent)
        .caller(call.caller.clone())
        .answer_with_events(d);
    let child = Reference::Session(session(3)).to_string();
    let open = delivered_records(&bytes, &answer)
        .into_iter()
        .find_map(|record| {
            let ReadRecord::Presentation { parts } = record else {
                return None;
            };
            parts.into_iter().find_map(|part| {
                let ReadPart::Item(ReadItem {
                    kind: ItemKind::Card { card },
                    ..
                }) = part
                else {
                    return None;
                };
                match *card {
                    Card::Delegation { card } if card.child == child => card.open,
                    _ => None,
                }
            })
        })
        .expect("the parent stream shows its delegation card");
    assert_outer_options(&open, command_surface::Deadline::Default);
    assert_eq!(open.request.arguments["selection"], child);
    let step = &open.request.arguments["steps"][0];
    assert!(step["cursor"].is_null());
    assert!(step["fixed_run"].is_null());
    assert_eq!(step["view"], "dialogue");
    let opened = crate::test_answers::read(
        Call::from_request(&open.request)
            .caller(call.caller.clone())
            .answer(d),
    );
    assert!(
        matches!(opened.document.header.kind, HeaderKind::Session { session: shown } if shown.id == session(3))
    );
}

#[test]
fn html_links_a_delegation_only_when_the_export_includes_its_session() {
    let (_archive, runtime) = morrow();
    let export = |selected: &[u8]| {
        let mut read = request(
            "",
            View::Dialogue,
            ReadDelivery::Stream,
            ReadBudget::Default,
        );
        read.references = Some(
            selected
                .iter()
                .map(|&n| Reference::Session(session(n)))
                .collect(),
        );
        read.options.show.push("spawns:card".into());
        read.format = Format::Html;
        let (bytes, answer) = read_call(read).answer_with_events(&runtime.daemon);
        let records = delivered_records(&bytes, &answer);
        let frames = command_surface::SseDecoder::new().push(&bytes).unwrap();
        let header = serde_json::from_str(&frames[0].data).unwrap();
        let mut encoder = polylogue_render::Encoder::new(
            &header,
            Format::Html,
            polylogue_render::EncodeOptions {
                standalone_html: true,
                commands: Some(crate::commands::declarations()),
                ..Default::default()
            },
            Vec::new(),
        )
        .unwrap();
        for record in records {
            if let ReadRecord::Presentation { parts } = record {
                for part in parts {
                    if let ReadPart::Item(item) = part {
                        encoder.push(&item).unwrap();
                    }
                }
            }
        }
        String::from_utf8(encoder.finish(&ReadFooter::default()).unwrap()).unwrap()
    };
    let child = Reference::Session(session(3)).to_string();
    let link = format!("href=\"#{}\"", child.replace(':', "%3A"));
    let single = export(&[2]);
    assert!(single.contains("<code class=\"ready-call\">"), "{single}");
    assert!(!single.contains(&link));
    let together = export(&[2, 3, 3]);
    assert!(together.contains(&link), "{together}");
    assert_eq!(together.matches(&format!("id=\"{child}\"")).count(), 1);
    assert!(!together.contains("href=\"/"));
}

#[test]
fn page_slot_requests_continue_with_the_same_options_in_both_directions() {
    use serde_json::{Value, json};

    let home = ClaudeHome::new();
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let target = "page:continuing-slots";
    let write = |step: Value| {
        crate::test_answers::step(
            Call::new("rows", json!({"selection": target, "steps": [step]}))
                .by_operator()
                .answer(d),
        );
    };
    write(json!({"verb": "note", "as": "page", "text": "A page with three sections"}));
    for title in ["A first heading", "A second heading", "A third heading"] {
        write(
            json!({"verb": "note", "as": "heading", "text": format!("{title} {}", "section ".repeat(48))}),
        );
    }

    let call = read_call(request(
        target,
        View::Transcript,
        ReadDelivery::Page,
        ReadBudget::Tokens(220),
    ))
    .by_operator();
    let first = with_outer_options(call.request.clone());
    let first = page(d, Call::from_request(&first).caller(call.caller.clone()));
    let next = first
        .document
        .footer
        .next
        .as_ref()
        .expect("the slots are paged");
    assert_outer_options(next, command_surface::Deadline::None);
    assert_eq!(next.request.arguments["selection"], target);
    assert!(next.request.arguments["steps"][0]["cursor"].is_string());
    assert_eq!(first.document.footer.count, ValueState::known(3));

    let mut later = call.caller.clone();
    later.accepted_at =
        Some(polylogue_model::Timestamp::parse_rfc3339("2026-10-08T10:00:00Z").unwrap());
    let second = page(d, Call::from_request(&next.request).caller(later.clone()));
    assert_eq!(second.snapshot.ran_at, first.snapshot.ran_at);
    let previous = second
        .document
        .footer
        .previous
        .as_ref()
        .expect("the first slots can be reopened");
    assert_outer_options(previous, command_surface::Deadline::None);
    let returned = page(d, Call::from_request(&previous.request).caller(later));
    assert_eq!(returned.document.items, first.document.items);
    assert_eq!(returned.document.footer.count, first.document.footer.count);
}

#[test]
fn ready_read_keeps_freshness_and_delivery_checks_the_envelope() {
    use polylogue_reading::ReadServices;

    let home = ClaudeHome::new();
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let request = request(
        "sessions",
        View::Transcript,
        ReadDelivery::Page,
        ReadBudget::Default,
    );
    let call = read_call(request.clone());
    let standalone = d.invocation(&call.caller.authorship);
    let context = d.resolve_operation_context(standalone).unwrap();
    let ready = d
        .continuation(&request, None, &context, command_surface::Deadline::Default)
        .unwrap();
    assert!(ready.request.arguments["all"].is_null());
    assert_eq!(
        ready.request.budget_tokens,
        command_surface::TokenBudget::Default
    );
    assert_eq!(ready.request.format, command_surface::Format::Text);
    assert!(!ready.request.fresh);

    // The producer carries the accepted envelope. Polylogue's declaration
    // currently refuses fresh on delivery.
    let mut outer = with_outer_options(call.request.clone());
    outer.fresh = true;
    let invocation = call.caller.invocation(d, &outer);
    let context = d.resolve_operation_context(invocation).unwrap();
    let ready = d
        .continuation(&request, None, &context, outer.deadline)
        .unwrap();
    assert!(ready.request.fresh);
    let failure = crate::test_answers::refusal(
        Call::from_request(&ready.request)
            .caller(call.caller.clone())
            .answer(d),
    );
    assert_eq!(failure.code.as_deref(), Some("bad_request"));
    assert!(failure.message.contains("does not take fresh"));
}

#[test]
fn zero_budget_splits_the_opening_card_and_can_resume_under_a_new_limit() {
    let (_archive, runtime) = morrow();
    let d = &runtime.daemon;
    let target = Reference::Session(session(1)).to_string();
    let original = request(
        &target,
        View::Dialogue,
        ReadDelivery::Page,
        ReadBudget::Default,
    );
    let root = read_call(ReadRequest {
        budget: ReadBudget::Tokens(0),
        ..original.clone()
    });
    let caller = root.caller.clone();
    let first = page(d, root);
    assert!(first.document.footer.previous.is_none());
    assert_eq!(first.document.footer.position, Some(0));
    assert_eq!(
        first.document.footer.ended_by,
        Some(PageEnd::Tokens { limit: 0 })
    );
    let [
        ReadItem {
            kind:
                ItemKind::Fragment {
                    position,
                    until,
                    text,
                    ..
                },
            ..
        },
    ] = first.document.items.as_slice()
    else {
        panic!("one scalar of the session card")
    };
    assert_eq!((position.character, *until, text.as_str()), (0, 1, "{"));
    let mut resume = first.document.footer.next.unwrap().request;
    assert_eq!(resume.arguments["steps"][0]["budget"], 0);
    let second = page(d, Call::from_request(&resume).caller(caller.clone()));
    let back = second.document.footer.previous.unwrap();
    assert_eq!(
        page(d, Call::from_request(&back.request).caller(caller.clone()))
            .document
            .items,
        first.document.items
    );
    resume.arguments["steps"][0]["budget"] = serde_json::Value::Null;
    let mut rest = page(d, Call::from_request(&resume).caller(caller.clone()));
    let mut items = Items::default();
    items.extend(&first.document.items);
    let mut calls = std::collections::HashSet::new();
    loop {
        items.extend(&rest.document.items);
        let Some(next) = rest.document.footer.next else {
            break;
        };
        assert!(
            calls.insert(
                next.request.arguments["steps"][0]["cursor"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            )
        );
        rest = page(d, Call::from_request(&next.request).caller(caller.clone()));
    }
    assert_eq!(items.finish(), stream_of(d, original));
}

/// Vectors belong to a directory's stored records. A stream, and a
/// directory that holds a composed reading, refuse them by name.
#[test]
fn vectors_are_refused_where_no_stored_records_are_written() {
    let (_archive, runtime) = morrow();
    for (delivery, view, from) in [
        (ReadDelivery::Stream, View::Transcript, None),
        (ReadDelivery::Bundle, View::Context, None),
        (ReadDelivery::Bundle, View::Transcript, Some("seen")),
    ] {
        let mut read = request(
            &Reference::Session(session(1)).to_string(),
            view,
            delivery,
            ReadBudget::Default,
        );
        read.options.with_vectors = true;
        read.options.from = from.map(str::to_owned);
        let (_, answer) = read_call(read).answer_with_events(&runtime.daemon);
        let failure = crate::test_answers::refusal(answer);
        assert!(
            failure.message.contains("--with-vectors"),
            "{delivery:?} {view}: {failure:?}"
        );
    }
}

#[test]
fn read_header_has_time_line() {
    let (_archive, runtime) = morrow();
    let target = Reference::Session(session(2)).to_string();
    let p = page(
        &runtime.daemon,
        read_call(request(
            &target,
            View::Transcript,
            ReadDelivery::Page,
            ReadBudget::Tokens(4096),
        )),
    );
    let header = serde_json::to_value(&p.document.header.figures).unwrap();
    for name in ["wall_span", "clustered_time", "time_parties"] {
        assert!(
            header.as_array().unwrap().iter().any(|f| f["name"] == name),
            "{header}"
        );
    }
}

#[test]
fn read_view_time_lists_longest_waits_first() {
    let (_archive, runtime) = morrow();
    let target = Reference::Session(session(2)).to_string();
    let rows = paged(&runtime.daemon, &target, View::Time, 4096);
    let times = rows
        .iter()
        .filter_map(|row| match &row.kind {
            ItemKind::Card { card } => match &**card {
                Card::Interval { interval } => interval.duration_ms(),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(times.len() > 2);
    assert!(times.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn mcp_read_time_reply_matches_cli() {
    let (_archive, runtime) = morrow();
    let target = Reference::Session(session(2)).to_string();
    let read = |via| {
        page(
            &runtime.daemon,
            read_call(request(
                &target,
                View::Time,
                ReadDelivery::Page,
                ReadBudget::Tokens(8192),
            ))
            .caller(Caller::local(via, Default::default())),
        )
        .document
    };
    let cli = read(command_surface::Via::Daemon);
    let mcp = read(command_surface::Via::Mcp);
    assert!(!cli.items.is_empty());
    assert_eq!(cli.header.figures, mcp.header.figures);
    assert_eq!(cli.items, mcp.items);
}
