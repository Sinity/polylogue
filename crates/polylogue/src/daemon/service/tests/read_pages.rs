use super::*;
use command_surface::RunnableRequest as ResumeArguments;
use polylogue_model::read::{
    ItemKind, ReadDelivery, ReadItem, ReadOptions, ReadPage, ValueState, View,
};

use polylogue_testkit::read::Items;

fn request(
    target: &str,
    inherited: bool,
    view: View,
    budget: usize,
    cursor: Option<&ResumeArguments>,
) -> crate::test_daemon::Call {
    if let Some(resume) = cursor {
        let mut resume = resume.clone();
        resume.request_id = polylogue_store::user_writes::new_request_id();
        resume.arguments["steps"][0]["budget"] = serde_json::json!(budget);
        return crate::test_daemon::Call::from_request(&resume);
    }
    crate::test_daemon::read_call(polylogue_reading::ReadRequest {
        start: Default::default(),
        references: None,
        accepted_question: None,
        fixed_run: None,
        target: target.into(),
        options: ReadOptions {
            view,
            show: if inherited {
                vec!["inherited".into()]
            } else {
                Vec::new()
            },
            ..Default::default()
        },
        delivery: ReadDelivery::Page,
        format: polylogue_model::read::Format::Json,
        budget: polylogue_model::read::ReadBudget::Tokens(budget as u64),
        alternates: Vec::new(),
        cursor: None,
    })
}
fn page(
    d: &Daemon,
    target: &str,
    inherited: bool,
    view: View,
    budget: usize,
    cursor: Option<&ResumeArguments>,
) -> ReadPage {
    let response = (request(target, inherited, view, budget, cursor)).answer(d);
    crate::test_answers::read(response)
}
fn refused(response: command_surface::Answer<serde_json::Value>, expected: &str) {
    assert_eq!(
        crate::test_answers::refusal(response).code.as_deref(),
        Some(expected)
    );
}
fn call_cursor(call: &polylogue_model::read::ReadyCall) -> ResumeArguments {
    let envelope: command_surface::RunnableRequest = call.request.clone();
    assert_eq!(envelope.operation, "rows");
    envelope
}
fn next(page: &ReadPage) -> Option<ResumeArguments> {
    page.document.footer.next.as_ref().map(call_cursor)
}

#[test]
fn provider_conversation_urls_read_original_capture_ids_and_ignore_page_fragments() {
    let daemon = test_daemon::start("unrelated session");
    let spool = daemon
        .config
        .spool_dir(polylogue_sources::browser_capture::ORIGIN)
        .join("chatgpt");
    std::fs::create_dir_all(&spool).unwrap();
    for (index, native_id) in ["a%2Fb", "a%2fb", "a%61b", "a%25b", "a@b"]
        .into_iter()
        .enumerate()
    {
        let text = format!("original text {index}");
        let raw = (index % 2 == 0).then(|| {
            serde_json::json!({
                "id": native_id, "conversation_id": native_id, "title": "original conversation",
                "create_time": 1_700_000_000.0, "current_node": "n1",
                "mapping": {"n1": {"id": "n1", "parent": null, "children": [],
                    "message": {"id": format!("turn-{index}"), "author": {"role": "user"},
                        "create_time": 1_700_000_000.0,
                        "content": {"content_type": "text", "parts": [&text]},
                        "status": "finished_successfully", "metadata": {}}}}
            })
        });
        let collector_id = if raw.is_some() {
            "collector-metadata-id"
        } else {
            native_id
        };
        let capture = serde_json::json!({
            "polylogue_capture_kind": "browser_llm_session", "schema_version": 1,
            "provenance": {"captured_at": "2026-03-01T10:00:00Z"},
            "raw_provider_payload": raw,
            "session": {"provider": "chatgpt", "provider_session_id": collector_id,
                "turns": [{"provider_turn_id": format!("turn-{index}"), "role": "user",
                    "text": text}]}
        });
        std::fs::write(
            spool.join(format!("capture-{index}.json")),
            capture.to_string(),
        )
        .unwrap();
    }
    daemon.wait_for(|status| {
        status["store"]["messages"] == 6 && status["store"]["search_pending"] == 0
    });
    for (index, native_id) in ["a%2Fb", "a%2fb", "a%61b", "a%25b", "a@b"]
        .into_iter()
        .enumerate()
    {
        let url = format!("https://chatgpt.com/g/project/c/{native_id}/?model=x#turn");
        assert_eq!(
            all(&daemon.daemon, &url, false, View::Transcript),
            format!("original text {index}")
        );
    }
}
fn all(d: &Daemon, target: &str, inherited: bool, view: View) -> String {
    let mut cursor = None;
    let mut text = Items::default();
    loop {
        let page = page(d, target, inherited, view, 8, cursor.as_ref());
        assert!(serde_json::to_vec(&page).unwrap().len() <= 25_000);
        text.extend(&page.document.items);
        let continued = next(&page);
        if let (Some(previous), Some(next)) = (&cursor, &continued) {
            assert_eq!(
                next.arguments["selection"], previous.arguments["selection"],
                "a continuation reads the same target"
            );
        }
        cursor = continued;
        if cursor.is_none() {
            break;
        }
    }
    read_text(&text.finish())
}

#[test]
fn read_without_budget_pages_with_next() {
    let original = format!("{}🙂 end", "λ ".repeat(4200));
    assert!(polylogue_model::read::estimate_tokens(&original) > 4000);
    let d = test_daemon::start(&original);
    let mut call = test_daemon::Call::new(
        "rows",
        serde_json::json!({
            "selection": "session:claude-code:s1",
            "steps": [{"verb": "read"}]
        }),
    );
    let mut text = Items::default();
    let mut first = None;
    let mut pages = 0;
    loop {
        let page = crate::test_answers::read(call.answer(&d.daemon));
        assert!(!page.document.items.is_empty());
        if pages == 1 {
            let previous = page.document.footer.previous.as_ref().unwrap();
            let before = crate::test_answers::read(
                test_daemon::Call::from_request(&previous.request).answer(&d.daemon),
            );
            assert_eq!(Some(before.document.items), first);
        }
        if pages == 0 {
            assert!(page.document.footer.next.is_some());
            first = Some(page.document.items.clone());
        }
        text.extend(&page.document.items);
        pages += 1;
        let Some(next) = page.document.footer.next else {
            break;
        };
        call = test_daemon::Call::from_request(&next.request);
    }
    assert!(pages > 1);
    assert_eq!(read_text(&text.finish()), original);
}

/// A read's budget is a token allowance (docs/reading.md): `none` lifts it
/// but keeps the transfer bound, so a large session still continues, and
/// every continuation in either direction carries `none` again; `0` still
/// moves forward, is not the default, and its continuations keep `0`, also
/// after the daemon restarts. One handler answers every transport, so this
/// holds for the command line, MCP and HTTP alike.
#[test]
fn read_budgets_none_and_zero_carry_through_continuations_and_a_restart() {
    let text = "λ🙂 finite transfer ".repeat(2500);
    let mut d = test_daemon::start(&text);
    let read = |d: &test_daemon::TestDaemon, budget: serde_json::Value| {
        let step = serde_json::json!({"verb": "read", "budget": budget});
        crate::test_answers::read(
            test_daemon::Call::new(
                "rows",
                serde_json::json!({"selection": "session:claude-code:s1", "steps": [step]}),
            )
            .answer(&d.daemon),
        )
    };
    let follow = |d: &test_daemon::TestDaemon, call: &polylogue_model::read::ReadyCall| {
        crate::test_answers::read(test_daemon::Call::from_request(&call.request).answer(&d.daemon))
    };
    let budget_of = |call: &polylogue_model::read::ReadyCall| {
        let step = call.request.arguments["steps"][0]
            .as_object()
            .unwrap()
            .clone();
        assert!(step.contains_key("budget"), "{step:?}");
        step["budget"].clone()
    };
    let default = crate::test_answers::read(
        test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": "session:claude-code:s1", "steps": [{"verb": "read"}]}),
        )
        .answer(&d.daemon),
    );
    assert!(
        default.document.footer.next.is_some(),
        "the default is finite"
    );

    let unlimited = read(&d, serde_json::Value::Null);
    let next = unlimited
        .document
        .footer
        .next
        .clone()
        .expect("none lifts tokens, not the transfer bound");
    assert_eq!(budget_of(&next), serde_json::Value::Null);
    let second = follow(&d, &next);
    let previous = second
        .document
        .footer
        .previous
        .clone()
        .expect("a previous transfer");
    assert_eq!(budget_of(&previous), serde_json::Value::Null);
    assert_eq!(
        follow(&d, &previous).document.items,
        unlimited.document.items
    );
    let mut whole = Items::default();
    let mut page = unlimited;
    loop {
        whole.extend(&page.document.items);
        let Some(next) = page.document.footer.next.clone() else {
            break;
        };
        assert_eq!(budget_of(&next), serde_json::Value::Null);
        page = follow(&d, &next);
    }
    assert_eq!(read_text(&whole.finish()), text);

    let zero = read(&d, serde_json::json!(0));
    assert!(!zero.document.items.is_empty(), "zero still moves forward");
    assert_ne!(
        zero.document.items, default.document.items,
        "zero is not the default"
    );
    let zero_next = zero.document.footer.next.clone().expect("zero continues");
    assert_eq!(budget_of(&zero_next), serde_json::json!(0));
    d.restart();
    d.wait_for(|status| status["store"]["messages"] == 1);
    let continued = follow(&d, &zero_next);
    let back = continued
        .document
        .footer
        .previous
        .clone()
        .expect("a previous zero page");
    assert_eq!(budget_of(&back), serde_json::json!(0));
    assert_eq!(follow(&d, &back).document.items, zero.document.items);
}

/// The session's rewrite version: what a cursor binds.
fn selected_fingerprint(d: &test_daemon::TestDaemon, session: &str) -> String {
    let reader = d.daemon.reads.reader().unwrap();
    let index = reader
        .item_index(&polylogue_model::SessionId::parse(session).unwrap())
        .unwrap()
        .unwrap();
    format!("{}:{}", index.rewrite_version, index.entries.len())
}

fn replace(d: &test_daemon::TestDaemon, texts: &[(&str, &str)]) {
    let previous = selected_fingerprint(d, "claude-code:s1");
    let source = texts
        .iter()
        .map(|(id, text)| polylogue_testkit::claude_user(id, "s1", text))
        .collect::<String>();
    std::fs::write(d.home.join(".claude/projects/-p/s1.jsonl"), source).unwrap();
    let started = std::time::Instant::now();
    d.wait_for(|status| {
        let ready = status["store"]["messages"] == texts.len()
            && status["store"]["search_pending"] == 0
            && selected_fingerprint(d, "claude-code:s1") != previous;
        assert!(
            ready || started.elapsed() < std::time::Duration::from_secs(20),
            "replacement did not reach {} messages with no pending search work; final status: {status}",
            texts.len()
        );
        ready
    });
}

// The daemon's seeded S1 remains historical; these records belong to a fresh S2.
fn add_selected_session(d: &test_daemon::TestDaemon, texts: &[(&str, &str)]) {
    let source = texts
        .iter()
        .map(|(id, text)| polylogue_testkit::claude_user(id, "s2", text))
        .collect::<String>();
    std::fs::write(d.home.join(".claude/projects/-p/s2.jsonl"), source).unwrap();
    let total = texts.len() + 1;
    let started = std::time::Instant::now();
    d.wait_for(|status| {
        let ready = status["store"]["messages"] == total && status["store"]["search_pending"] == 0;
        assert!(
            ready || started.elapsed() < std::time::Duration::from_secs(20),
            "fresh selected session did not reach {total} archival messages; final status: {status}"
        );
        ready
    });
}

#[test]
fn read_pages_refuse_malformed_cross_view_and_tampered_positions() {
    let d = test_daemon::start("a synthetic prompt long enough for many pages λ🙂");
    let first = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        None,
    );
    let token = next(&first).expect("real continuation");
    for malformed in ["broken", "m0.b0.c0", "m0.b0.c0.extra", "m999.b0.c0"] {
        let mut malformed_resume = token.clone();
        malformed_resume.arguments["steps"][0]["cursor"] = serde_json::json!(malformed);
        refused(
            (request(
                "session:claude-code:s1",
                false,
                View::Transcript,
                1,
                Some(&malformed_resume),
            ))
            .answer(&d.daemon),
            "invalid_query",
        );
    }
    for (field, value) in [
        ("show", serde_json::json!(["inherited"])),
        ("view", serde_json::json!("dialogue")),
        ("target", serde_json::json!("message:claude-code:u1")),
    ] {
        // A cursor is bound to its reading: other arguments are refused
        // when the page is read (docs/reading.md, Budgets).
        let mut changed = token.clone();
        changed.request_id = polylogue_store::user_writes::new_request_id();
        if field == "target" {
            changed.arguments["selection"] = value;
            changed.arguments["references"] = serde_json::json!([]);
        } else {
            changed.arguments["steps"][0][field] = value;
        }
        let request = crate::test_daemon::Call::from_request(&changed);
        refused((request).answer(&d.daemon), "invalid_query");
    }
    let wire = token.arguments["steps"][0]["cursor"]
        .as_str()
        .unwrap()
        .to_owned();
    for at in [0, wire.len() / 2, wire.len() - 1] {
        let mut changed = wire.as_bytes().to_vec();
        changed[at] = if changed[at] == b'a' { b'b' } else { b'a' };
        let mut changed_resume = token.clone();
        changed_resume.arguments["steps"][0]["cursor"] =
            serde_json::json!(String::from_utf8(changed).unwrap());
        refused(
            (request(
                "session:claude-code:s1",
                false,
                View::Transcript,
                1,
                Some(&changed_resume),
            ))
            .answer(&d.daemon),
            "invalid_query",
        );
    }
}

#[test]
fn read_pages_survive_unrelated_writes_and_refuse_changed_earlier_content() {
    let d = test_daemon::start("the original synthetic prompt λ🙂 has enough text");
    let token = next(&page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        None,
    ))
    .unwrap();
    d.set("browser.actions", "on");
    let _ = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        Some(&token),
    );
    replace(
        &d,
        &[("u1", "rewritten earlier content before the continuation")],
    );
    let response = (request(
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        Some(&token),
    ))
    .answer(&d.daemon);
    assert_eq!(
        crate::test_answers::refusal(response).code.as_deref(),
        Some("stale_cursor")
    );
}

#[test]
fn display_order_and_references_survive_page_breaks() {
    let d = test_daemon::start("placeholder");
    add_selected_session(
        &d,
        &[
            ("z-first", "ZETA_FIRST λ🙂"),
            ("a-second", "ALPHA_SECOND λ🙂"),
        ],
    );
    for inherited in [false, true] {
        assert_eq!(
            all(
                &d.daemon,
                "session:claude-code:s2",
                inherited,
                View::Transcript
            ),
            "ZETA_FIRST λ🙂ALPHA_SECOND λ🙂"
        );
    }
    assert_eq!(
        all(
            &d.daemon,
            "message:claude-code:z-first",
            false,
            View::Transcript
        ),
        "ZETA_FIRST λ🙂"
    );
    assert_eq!(
        all(
            &d.daemon,
            "block:claude-code:a-second#0",
            false,
            View::Transcript
        ),
        "ALPHA_SECOND λ🙂"
    );
}

#[test]
fn paged_views_preserve_source_text_across_credential_looking_boundaries() {
    let d = test_daemon::start("placeholder");
    let texts = [
        (
            "u1",
            "λ🙂 prefix -----BEGIN VENDOR PRIVATE KEY-----private-one-----END VEND",
        ),
        ("u2", "OR PRIVATE KEY----- visible tail λ🙂"),
        ("u3", "ordinary third message"),
    ];
    replace(&d, &texts);
    let expected = texts.iter().map(|(_, text)| *text).collect::<String>();
    let source = std::fs::read(d.home.join(".claude/projects/-p/s1.jsonl")).unwrap();
    for inherited in [false, true] {
        for view in [View::Transcript, View::Dialogue] {
            assert_eq!(
                all(&d.daemon, "session:claude-code:s1", inherited, view),
                expected
            );
        }
        assert_eq!(
            all(
                &d.daemon,
                "session:claude-code:s1",
                inherited,
                View::Changes
            ),
            ""
        );
    }
    assert_eq!(
        std::fs::read(d.home.join(".claude/projects/-p/s1.jsonl")).unwrap(),
        source
    );
}

#[test]
fn direct_references_keep_their_text_and_refuse_missing_sources() {
    let d = test_daemon::start("placeholder");
    let source = "-----BEGIN PRIVATE KEY-----synthetic-only-----END PRIVATE KEY-----";
    replace(&d, &[("u1", "before"), ("u2", source), ("u3", "after")]);
    assert_eq!(
        all(&d.daemon, "message:claude-code:u2", false, View::Transcript),
        source
    );
    assert_eq!(
        all(&d.daemon, "block:claude-code:u2#0", false, View::Transcript),
        source
    );
    let missing = request(
        "message:claude-code:missing",
        false,
        View::Transcript,
        10,
        None,
    )
    .answer(&d.daemon);
    assert_eq!(
        crate::test_answers::refusal(missing).code.as_deref(),
        Some("not_found")
    );
}

/// Pages and direct jumps over a session of many one-token pages. Paging
/// reads by keyset and a jump reads one message, so no property depends on
/// a larger session. A first page that carried five bytes for each of
/// the 5,000 messages would break its 25 kB bound.
#[test]
fn many_message_pages_and_direct_jumps_keep_source_identity() {
    const MESSAGES: u64 = 5_000;
    let d = test_daemon::start("placeholder");
    let path = d.home.join(".claude/projects/-p/s2.jsonl");
    {
        use std::io::Write;
        let mut source = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        for n in 0..MESSAGES {
            source
                .write_all(
                    polylogue_testkit::claude_user(
                        &format!("large-{n}"),
                        "s2",
                        &format!("source {n} λ🙂"),
                    )
                    .as_bytes(),
                )
                .unwrap();
        }
        source.flush().unwrap();
    }
    d.wait_for(|status| status["store"]["messages"] == MESSAGES + 1);
    let selected = d
        .daemon
        .reads
        .reader()
        .unwrap()
        .select_messages(
            &polylogue_model::SessionId::parse("claude-code:s2").unwrap(),
            false,
        )
        .unwrap()
        .len()
        .unwrap();
    assert_eq!(selected, MESSAGES as usize);
    let first = page(
        &d.daemon,
        "session:claude-code:s2",
        false,
        View::Transcript,
        1,
        None,
    );
    assert!(next(&first).is_some());
    assert!(serde_json::to_vec(&first).unwrap().len() <= 25_000);
    for n in [0, MESSAGES / 2, MESSAGES - 1] {
        assert_eq!(
            all(
                &d.daemon,
                &format!("message:claude-code:large-{n}"),
                false,
                View::Transcript
            ),
            format!("source {n} λ🙂")
        );
    }
}

#[test]
fn previous_pages_end_at_the_current_start_and_next_reopens_it() {
    let d = test_daemon::start("a long synthetic λ🙂 prompt with enough text for several pages");
    let first = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        None,
    );
    let continuation = next(&first).unwrap();
    let second = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        Some(&continuation),
    );
    let previous = call_cursor(
        second
            .document
            .footer
            .previous
            .as_ref()
            .expect("previous page is required after a continuation"),
    );
    let prior = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        Some(&previous),
    );
    assert_eq!(prior.document.items, first.document.items);
    let reopened = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        1,
        Some(&call_cursor(prior.document.footer.next.as_ref().unwrap())),
    );
    assert_eq!(reopened.document.items, second.document.items);

    let mut record: serde_json::Value = serde_json::from_str(&polylogue_testkit::claude_user(
        "issue-own",
        "issue-child",
        "available child body",
    ))
    .unwrap();
    record["resumeSessionId"] = serde_json::json!("missing-parent");
    std::fs::write(
        d.home.join(".claude/projects/-p/issue-child.jsonl"),
        format!("{record}\n"),
    )
    .unwrap();
    d.wait_for(|status| {
        status["store"]["messages"] == 2
            && status["store"]["search_pending"] == 0
            && status["caught_up"] == true
    });
    let target = "session:claude-code:issue-child";
    let whole = page(&d.daemon, target, true, View::Transcript, 4000, None);
    assert!(whole.document.footer.next.is_none());
    let boundary = whole
        .document
        .items
        .iter()
        .position(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .unwrap();
    assert!(boundary > 0);
    assert!(
        matches!(&whole.document.items[boundary-1].kind, ItemKind::LinkIssue { issue: polylogue_model::read::ParentIssue::MissingBranchPoint { child, parent, branch_point: None } }
        if child.to_string() == "claude-code:issue-child" && parent.to_string() == "claude-code:missing-parent")
    );
    // Calibrate the payload cap through the public encoder and sole estimator,
    // so the next ordinary item begins exactly at the family boundary.
    let item_tokens = |item: &ReadItem| {
        let mut prefix = Vec::new();
        polylogue_render::Encoder::new(
            &whole.document.header,
            polylogue_model::read::Format::Json,
            Default::default(),
            &mut prefix,
        )
        .unwrap();
        let mut encoded = Vec::new();
        {
            let mut encoder = polylogue_render::Encoder::new(
                &whole.document.header,
                polylogue_model::read::Format::Json,
                Default::default(),
                &mut encoded,
            )
            .unwrap();
            encoder.push(item).unwrap();
        }
        assert!(encoded.starts_with(&prefix));
        let encoded = std::str::from_utf8(&encoded[prefix.len()..]).unwrap();
        polylogue_model::read::estimate_tokens(encoded)
    };
    let budget = whole.document.items[..boundary]
        .iter()
        .map(item_tokens)
        .sum();
    let first = page(&d.daemon, target, true, View::Transcript, budget, None);
    assert_eq!(first.document.items, whole.document.items[..boundary]);
    let second = page(
        &d.daemon,
        target,
        true,
        View::Transcript,
        budget,
        Some(&next(&first).unwrap()),
    );
    assert!(matches!(
        second.document.items.first().unwrap().kind,
        ItemKind::MessageHeader { .. }
    ));
    let prior = page(
        &d.daemon,
        target,
        true,
        View::Transcript,
        budget,
        Some(&call_cursor(
            second.document.footer.previous.as_ref().unwrap(),
        )),
    );
    assert_eq!(
        prior.document.items.last(),
        Some(&whole.document.items[boundary - 1])
    );
    assert!(!prior.document.items.iter().any(|item| matches!(
        item.kind,
        ItemKind::MessageHeader { .. } | ItemKind::Text { .. }
    )));
    // Footer reservation may trim the earlier session card. The fixed upper
    // content boundary must still reopen the next message page.
    let reopened = page(
        &d.daemon,
        target,
        true,
        View::Transcript,
        budget,
        Some(&call_cursor(prior.document.footer.next.as_ref().unwrap())),
    );
    assert_eq!(reopened.document.items, second.document.items);
}

#[test]
fn inherited_source_text_survives_parent_child_page_boundaries() {
    let parent = "inherited -----BEGIN VENDOR PRIVATE KEY-----synthetic";
    let child = "still synthetic -----END VENDOR PRIVATE KEY----- visible λ🙂";
    let d = test_daemon::start(parent);
    let mut record: serde_json::Value = serde_json::from_str(&polylogue_testkit::claude_user(
        "child-copy",
        "child",
        parent,
    ))
    .unwrap();
    record["forkedFrom"] = serde_json::json!({"sessionId":"s1", "messageUuid":"u1"});
    std::fs::write(
        d.home.join(".claude/projects/-p/child.jsonl"),
        format!(
            "{record}\n{}",
            polylogue_testkit::claude_user("child-u1", "child", child)
        ),
    )
    .unwrap();
    d.wait_for(|status| {
        status["store"]["sessions_physical"] == 2 && status["store"]["messages"] == 2
    });
    assert_eq!(
        all(
            &d.daemon,
            "session:claude-code:child",
            false,
            View::Transcript
        ),
        child
    );
    assert_eq!(
        all(
            &d.daemon,
            "session:claude-code:child",
            true,
            View::Transcript
        ),
        format!("{parent}{child}")
    );
    let source = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        300,
        None,
    );
    let from = source
        .document
        .items
        .iter()
        .find(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .unwrap()
        .source
        .reference
        .clone();
    let mut read = polylogue_reading::ReadRequest::new(
        "session:claude-code:child",
        ReadOptions {
            from: Some(from),
            ..Default::default()
        },
    );
    read.budget = polylogue_model::read::ReadBudget::Unlimited;
    let ranged = crate::test_answers::read(crate::test_daemon::read_call(read).answer(&d.daemon));
    let mut text = Items::default();
    text.extend(&ranged.document.items);
    assert_eq!(read_text(&text.finish()), format!("{parent}{child}"));
}

#[test]
fn selected_latest_user_message_does_not_include_later_assistant_bodies() {
    let d = test_daemon::start("first prompt");
    let source = [
        polylogue_testkit::claude_user("u1", "s1", "first prompt"),
        polylogue_testkit::claude_assistant("a1", "s1", "earlier assistant answer"),
        polylogue_testkit::claude_user("u2", "s1", "latest human prompt λ🙂")
            .replace("2026-03-01T10:00:00Z", "2026-03-01T10:00:02Z"),
        polylogue_testkit::claude_assistant("a2", "s1", "later assistant body")
            .replace("2026-03-01T10:00:01Z", "2026-03-01T10:00:03Z"),
    ]
    .concat();
    std::fs::write(d.home.join(".claude/projects/-p/s1.jsonl"), source).unwrap();
    d.wait_for(|status| status["store"]["messages"] == 4);
    assert_eq!(
        all(
            &d.daemon,
            "messages where role:user | sort by at desc, id desc | limit 1",
            false,
            View::Transcript
        ),
        "latest human prompt λ🙂"
    );
}

#[test]
fn first_and_last_select_messages_and_report_the_exact_omission() {
    let d = test_daemon::start("placeholder");
    add_selected_session(
        &d,
        &[
            ("m1", "alpha"),
            ("m2", "beta"),
            ("m3", "gamma"),
            ("m4", "delta"),
        ],
    );
    for (first, last, expected, omitted) in [
        (Some(1), Some(1), "alphadelta", 2),
        (Some(2), None, "alphabeta", 2),
        (None, Some(2), "gammadelta", 2),
        (Some(3), Some(3), "alphabetagammadelta", 0),
        (Some(0), Some(0), "", 4),
    ] {
        let mut read = polylogue_reading::ReadRequest::new(
            "session:claude-code:s2",
            ReadOptions {
                view: View::Dialogue,
                first,
                last,
                ..Default::default()
            },
        );
        read.budget = polylogue_model::read::ReadBudget::Unlimited;
        let page = crate::test_answers::read(crate::test_daemon::read_call(read).answer(&d.daemon));
        let mut text = Items::default();
        text.extend(&page.document.items);
        assert_eq!(read_text(&text.finish()), expected);
        let counts: Vec<_> = page
            .document
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Omission {
                    count: ValueState::Value { value },
                    why,
                    ..
                } if why == "outside the requested message window" => Some(*value),
                _ => None,
            })
            .collect();
        assert_eq!(counts, if omitted == 0 { vec![] } else { vec![omitted] });
    }
}

#[test]
fn tail_pages_keep_their_original_end_after_an_append() {
    let d = test_daemon::start("placeholder");
    add_selected_session(
        &d,
        &[
            ("m1", "alpha"),
            ("m2", "beta"),
            ("m3", "gamma"),
            ("m4", "delta"),
        ],
    );
    let target = "session:claude-code:s2";
    let mut read = polylogue_reading::ReadRequest::new(
        target,
        ReadOptions {
            view: View::Dialogue,
            last: Some(2),
            ..Default::default()
        },
    );
    read.budget = polylogue_model::read::ReadBudget::Tokens(8);
    let opening = crate::test_answers::read(crate::test_daemon::read_call(read).answer(&d.daemon));
    let mut cursor = Some(next(&opening).expect("the tail takes multiple pages"));
    let path = d.home.join(".claude/projects/-p/s2.jsonl");
    let mut source = std::fs::read_to_string(&path).unwrap();
    source.push_str(&polylogue_testkit::claude_user("m5", "s2", "epsilon"));
    std::fs::write(path, source).unwrap();
    d.wait_for(|status| status["store"]["messages"] == 6 && status["store"]["search_pending"] == 0);
    let mut text = Items::default();
    text.extend(&opening.document.items);
    while let Some(current) = cursor {
        let continued = page(&d.daemon, target, false, View::Dialogue, 8, Some(&current));
        text.extend(&continued.document.items);
        cursor = next(&continued);
    }
    assert_eq!(read_text(&text.finish()), "gammadelta");
}

#[test]
fn a_cursor_on_a_live_session_continues_after_appended_messages() {
    let d = test_daemon::start("placeholder");
    let first: Vec<(String, String)> = (0..6)
        .map(|n| {
            (
                format!("live-{n}"),
                format!("message {n} before the append"),
            )
        })
        .collect();
    let borrowed: Vec<(&str, &str)> = first
        .iter()
        .map(|(id, text)| (id.as_str(), text.as_str()))
        .collect();
    add_selected_session(&d, &borrowed);
    let opening = page(
        &d.daemon,
        "session:claude-code:s2",
        false,
        View::Transcript,
        8,
        None,
    );
    let cursor = next(&opening).expect("a second page");
    let mut source = std::fs::read_to_string(d.home.join(".claude/projects/-p/s2.jsonl")).unwrap();
    for n in 6..9 {
        source.push_str(&polylogue_testkit::claude_user(
            &format!("live-{n}"),
            "s2",
            &format!("message {n} after the append"),
        ));
    }
    std::fs::write(d.home.join(".claude/projects/-p/s2.jsonl"), source).unwrap();
    d.wait_for(|status| {
        status["store"]["messages"] == 10 && status["store"]["search_pending"] == 0
    });
    let mut text = Items::default();
    text.extend(&opening.document.items);
    let mut cursor = Some(cursor);
    while let Some(current) = cursor {
        let continued = page(
            &d.daemon,
            "session:claude-code:s2",
            false,
            View::Transcript,
            8,
            Some(&current),
        );
        text.extend(&continued.document.items);
        cursor = next(&continued);
    }
    let mut expected = String::new();
    for n in 0..6 {
        expected.push_str(&format!("message {n} before the append"));
    }
    for n in 6..9 {
        expected.push_str(&format!("message {n} after the append"));
    }
    assert_eq!(read_text(&text.finish()), expected);
}

#[test]
fn continuation_pages_write_nothing() {
    let d = test_daemon::start("a synthetic prompt long enough for several pages of reading");
    let first = page(
        &d.daemon,
        "session:claude-code:s1",
        false,
        View::Transcript,
        8,
        None,
    );
    // The first page's run record enters the writer's queue before the page
    // answers; a blocking write queued after it commits after it. The index
    // takes in those archive commits with a commit of its own, after them:
    // the read position is taken once it has.
    d.set("browser.actions", "on");
    let writes = &d.daemon.writer();
    writes
        .followed(writes.archive().committed_position(), None)
        .unwrap();
    let before = d.daemon.reads.reader().unwrap().read_position().unwrap();
    let mut cursor = next(&first);
    let mut pages = 0;
    while let Some(current) = cursor {
        let continued = page(
            &d.daemon,
            "session:claude-code:s1",
            false,
            View::Transcript,
            8,
            Some(&current),
        );
        pages += 1;
        cursor = next(&continued);
    }
    assert!(pages > 0);
    let after = d.daemon.reads.reader().unwrap().read_position().unwrap();
    assert_eq!(before, after);
}

/// Shown entries a page lays out in a transcript of plain prompts: one
/// header and one text each.
fn entries_on(page: &ReadPage) -> u64 {
    page.document
        .items
        .iter()
        .filter(|item| {
            matches!(
                item.kind,
                ItemKind::MessageHeader { .. } | ItemKind::Text { .. }
            )
        })
        .count() as u64
}

#[test]
fn middle_page_start_does_not_visit_prefix() {
    const MESSAGES: u64 = 400;
    let d = test_daemon::start("placeholder");
    let path = d.home.join(".claude/projects/-p/s2.jsonl");
    let write = |range: std::ops::Range<u64>| {
        use std::io::Write;
        let mut source = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap();
        for n in range {
            source
                .write_all(
                    polylogue_testkit::claude_user(&format!("m{n}"), "s2", &format!("prompt {n}"))
                        .as_bytes(),
                )
                .unwrap();
        }
    };
    write(0..MESSAGES);
    d.wait_for(|status| status["store"]["messages"] == MESSAGES + 1);
    let target = "session:claude-code:s2";
    // Every page from the start, with where each begins.
    let mut pages = Vec::new();
    let mut cursor = None;
    let mut before = 0;
    loop {
        let page = page(
            &d.daemon,
            target,
            false,
            View::Transcript,
            60,
            cursor.as_ref(),
        );
        assert_eq!(page.document.footer.position, Some(before));
        assert_eq!(
            page.document.footer.count,
            polylogue_model::read::ValueState::known(2 * MESSAGES)
        );
        before += entries_on(&page);
        let continued = next(&page);
        pages.push((cursor, page));
        cursor = continued;
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(before, 2 * MESSAGES, "the pages tile the reading");
    assert!(pages.len() > 20);
    // A page starting in the middle reads its own entries and the unit it
    // starts in, not the entries before it.
    let (start, expected) = &pages[pages.len() * 3 / 4];
    let position = expected.document.footer.position.unwrap();
    assert!(position > MESSAGES);
    let decoded = polylogue_store::items::entries_decoded();
    let again = page(
        &d.daemon,
        target,
        false,
        View::Transcript,
        60,
        start.as_ref(),
    );
    let visited = polylogue_store::items::entries_decoded() - decoded;
    assert_eq!(again.document.items, expected.document.items);
    assert_eq!(again.document.footer.position, Some(position));
    assert!(
        visited <= 4 * entries_on(&again) + 32,
        "{visited} entries read for a page of {} at {position}",
        entries_on(&again)
    );
    // Appended messages extend the counts the reading reports.
    write(MESSAGES..MESSAGES + 10);
    d.wait_for(|status| status["store"]["messages"] == MESSAGES + 11);
    let last = page(
        &d.daemon,
        target,
        false,
        View::Transcript,
        60,
        start.as_ref(),
    );
    assert_eq!(last.document.footer.position, Some(position));
    assert_eq!(
        last.document.footer.count,
        polylogue_model::read::ValueState::known(2 * (MESSAGES + 10))
    );
}

#[test]
fn session_ranges_use_message_time_and_compaction_boundaries() {
    let d = test_daemon::start("placeholder");
    let target = "session:claude-code:range";
    let message = |id: &str, second: u32, text: &str| {
        let mut line: serde_json::Value =
            serde_json::from_str(&polylogue_testkit::claude_user(id, "range", text)).unwrap();
        line["timestamp"] = serde_json::json!(format!("2026-03-01T10:00:{second:02}Z"));
        format!("{line}\n")
    };
    let compaction = |id: &str, parent: &str, second: u32| {
        let line = serde_json::json!({
            "type": "system", "subtype": "compact_boundary", "uuid": id, "sessionId": "range",
            "logicalParentUuid": parent, "timestamp": format!("2026-03-01T10:00:{second:02}Z"),
            "compactMetadata": {"trigger": "auto", "preTokens": 1000}
        });
        format!("{line}\n")
    };
    let path = d.home.join(".claude/projects/-p/range.jsonl");
    let mut source = [
        message("a", 0, "alpha"),
        compaction("ab", "a", 1),
        message("b", 2, "beta"),
        message("c", 3, "gamma"),
    ]
    .concat();
    std::fs::write(&path, &source).unwrap();
    d.wait_for(|status| status["store"]["messages"] == 4);
    let read = |from: Option<String>, until: Option<String>, budget| {
        let mut read = polylogue_reading::ReadRequest::new(
            target,
            ReadOptions {
                view: View::Dialogue,
                from,
                until,
                ..Default::default()
            },
        );
        read.budget = budget;
        crate::test_answers::read(crate::test_daemon::read_call(read).answer(&d.daemon))
    };
    let all = read(None, None, polylogue_model::read::ReadBudget::Unlimited);
    let last = all
        .document
        .items
        .iter()
        .rfind(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .unwrap()
        .source
        .reference
        .clone();
    for (until, expected) in [
        ("compaction", "alpha"),
        ("2026-03-01T10:00:02Z", "alpha"),
        ("2s", "alpha"),
        (last.as_str(), "alphabeta"),
    ] {
        let mut text = Items::default();
        text.extend(
            &read(
                None,
                Some(until.into()),
                polylogue_model::read::ReadBudget::Unlimited,
            )
            .document
            .items,
        );
        assert_eq!(read_text(&text.finish()), expected, "end before {until}");
    }
    for (from, until, expected) in [
        ("2026-03-01T10:00:02Z", None, "betagamma"),
        ("2s", Some(last.as_str()), "beta"),
        (last.as_str(), None, "gamma"),
        (last.as_str(), Some("2s"), ""),
    ] {
        let mut text = Items::default();
        text.extend(
            &read(
                Some(from.into()),
                until.map(str::to_owned),
                polylogue_model::read::ReadBudget::Unlimited,
            )
            .document
            .items,
        );
        assert_eq!(
            read_text(&text.finish()),
            expected,
            "start at {from}, end at {until:?}"
        );
    }
    let first = read(
        None,
        Some("compaction".into()),
        polylogue_model::read::ReadBudget::Tokens(8),
    );
    let mut cursor = Some(next(&first).expect("the range takes multiple pages"));
    source.push_str(&compaction("bc", "c", 4));
    source.push_str(&message("d", 5, "delta"));
    std::fs::write(path, source).unwrap();
    d.wait_for(|status| status["store"]["messages"] == 5);
    let mut text = Items::default();
    text.extend(&first.document.items);
    while let Some(current) = cursor {
        let continued = page(&d.daemon, target, false, View::Dialogue, 8, Some(&current));
        text.extend(&continued.document.items);
        cursor = next(&continued);
    }
    assert_eq!(read_text(&text.finish()), "alpha");
    let mut latest = Items::default();
    latest.extend(
        &read(
            None,
            Some("compaction".into()),
            polylogue_model::read::ReadBudget::Unlimited,
        )
        .document
        .items,
    );
    assert_eq!(read_text(&latest.finish()), "alphabetagamma");
}

#[test]
fn context_pages_visit_kept_messages_after_the_summary_without_decoding_evicted_history() {
    let d = test_daemon::start("placeholder");
    let path = d.home.join(".claude/projects/-p/compact.jsonl");
    let user = |id: &str| polylogue_testkit::claude_user(id, "compact", id);
    let mut source: String = (0..600).map(|i| user(&format!("old{i}"))).collect();
    source.push_str(&user("kept"));
    source.push_str(&format!(
        "{}\n{}\n",
        serde_json::json!({
            "type":"system","subtype":"compact_boundary","uuid":"boundary","sessionId":"compact",
            "timestamp":"2026-03-01T10:00:00Z","logicalParentUuid":"kept",
            "compactMetadata":{"trigger":"auto","preTokens":182000,
                "preservedSegment":{"headUuid":"kept","tailUuid":"kept","anchorUuid":"summary"}}
        }),
        serde_json::json!({
            "type":"user","uuid":"summary","parentUuid":"boundary","sessionId":"compact",
            "timestamp":"2026-03-01T10:00:00Z","isCompactSummary":true,
            "message":{"role":"user","content":"summary"}
        })
    ));
    let mut expected = vec!["summary".to_owned(), "kept".to_owned()];
    for i in 0..20 {
        let id = format!("new{i}");
        source.push_str(&user(&id));
        expected.push(id);
    }
    std::fs::write(path, source).unwrap();
    d.wait_for(|status| status["store"]["messages"] == 623);
    let mut cursor = None;
    let mut seen = Vec::new();
    let mut pages = 0;
    loop {
        let before = polylogue_store::items::entries_decoded();
        let result = if cursor.is_none() {
            let mut ask = polylogue_reading::ReadRequest::new(
                "session:claude-code:compact",
                ReadOptions {
                    view: View::Context,
                    show: vec!["harness:full".into()],
                    ..Default::default()
                },
            );
            ask.budget = polylogue_model::read::ReadBudget::Tokens(70);
            crate::test_answers::read(crate::test_daemon::read_call(ask).answer(&d.daemon))
        } else {
            page(
                &d.daemon,
                "session:claude-code:compact",
                false,
                View::Context,
                70,
                cursor.as_ref(),
            )
        };
        let visited = polylogue_store::items::entries_decoded() - before;
        assert!(visited < 400, "decoded {visited} entries on page {pages}");
        for item in &result.document.items {
            if let ItemKind::Text { text } = &item.kind {
                seen.push(text.clone())
            }
        }
        pages += 1;
        cursor = next(&result);
        if cursor.is_none() {
            break;
        }
        assert!(pages < 100);
    }
    assert!(pages > 1);
    assert_eq!(seen, expected);
}
