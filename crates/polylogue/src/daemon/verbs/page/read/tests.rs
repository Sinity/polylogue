use super::*;
use crate::protocol::line::StepAnswer;
use crate::test_answers::{listing, ok, read, step};
use crate::test_daemon::{self, Call, TestDaemon};
use polylogue_model::read::{ReadPage, SlotQueryEvaluation, SlotRow, SlotTable};
use serde_json::{Value, json};
use std::path::Path;

fn line(selection: &str, verb: Value) -> Call {
    Call::new("rows", json!({"selection": selection, "steps": [verb]}))
}

fn page(budget: u64) -> Call {
    line("page:triage", json!({"verb": "read", "budget": budget}))
}

fn cursor_call(call: &polylogue_model::read::ReadyCall) -> Call {
    Call::from_request(&call.request)
}

#[test]
fn authored_page_obeys_a_one_token_budget_and_resumes_the_slot() {
    let test = test_daemon::start("seed");
    let daemon = &test.daemon;
    let note = "Check the next line against the original. Æ\n".repeat(45);
    for verb in [
        json!({"verb": "note", "text": "Triage", "as": "page"}),
        json!({"verb": "note", "text": note, "section": "Evidence"}),
        json!({"verb": "note", "text": "After the note", "as": "heading"}),
    ] {
        step(line("page:triage", verb).answer(daemon));
    }

    // Evidence heading takes a page at one token. Its next page resumes
    // with the remainder, then eventually reaches the text in order.
    let first = read(page(1).answer(daemon));
    let [
        ReadItem {
            kind:
                ItemKind::Fragment {
                    text,
                    position,
                    until,
                    ..
                },
            source,
        },
    ] = first.document.items.as_slice()
    else {
        panic!("expected one bounded fragment: {:?}", first.document.items);
    };
    assert_eq!(position.character, 0);
    assert!((1..=8).contains(until));
    assert!(text.starts_with('{'));
    let first_until = *until;
    assert!(source.reference.starts_with("page:"));
    let next = first.document.footer.next.as_ref().unwrap();

    let mut follow = cursor_call(next);
    follow.request.arguments["steps"][0]["budget"] = json!(4000);
    let continued = read(follow.answer(daemon));
    let ItemKind::Fragment {
        position,
        until,
        total,
        ..
    } = &continued.document.items[0].kind
    else {
        panic!("expected the rest of the original fragment");
    };
    assert_eq!(position.character, first_until);
    assert_eq!(until, total);
    let mut items = polylogue_testkit::read::Items::default();
    items.extend(&first.document.items);
    items.extend(&continued.document.items);
    let complete = items.finish();
    let [
        ReadItem {
            kind: ItemKind::Slot { slot: heading },
            ..
        },
        ReadItem {
            kind: ItemKind::Slot { slot: body },
            ..
        },
        ReadItem {
            kind: ItemKind::Slot { slot: following },
            ..
        },
    ] = complete.as_slice()
    else {
        panic!("expected three authored slots: {complete:?}");
    };
    assert!(matches!(&heading.shows, SlotContent::Heading { text, .. } if text == "Evidence"));
    assert!(matches!(&body.shows, SlotContent::Text { text, .. } if text == &note));
    assert!(
        matches!(&following.shows, SlotContent::Heading { text, .. } if text == "After the note")
    );
    let previous = continued.document.footer.previous.as_ref().unwrap();
    let previous = read(cursor_call(previous).answer(daemon));
    assert_eq!(previous.document.items, first.document.items);

    step(
        line(
            "page:triage",
            json!({"verb": "note", "text": "New slot", "as": "heading"}),
        )
        .answer(daemon),
    );
    let stale = cursor_call(next).answer(daemon);
    assert_eq!(
        stale.failure().and_then(|failure| failure.code.as_deref()),
        Some("stale_cursor")
    );
}

fn session(home: &Path, workspace: &str, id: &str, title: &str) {
    let directory = home.join(".claude/projects/neutral");
    let cwd = home.join(workspace);
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    let mut prompt: Value =
        serde_json::from_str(&polylogue_testkit::claude_user(id, id, "Review input")).unwrap();
    prompt["cwd"] = json!(cwd);
    let title = json!({"type": "custom-title", "customTitle": title, "sessionId": id});
    std::fs::write(
        directory.join(format!("{id}.jsonl")),
        format!("{prompt}\n{title}\n"),
    )
    .unwrap();
}

fn slots(page: &ReadPage) -> Vec<&SlotContent> {
    page.document
        .items
        .iter()
        .map(|item| {
            let ItemKind::Slot { slot } = &item.kind else {
                panic!("expected complete slots, got {item:?}");
            };
            &slot.shows
        })
        .collect()
}

fn shown(table: &ValueState<SlotTable>) -> Vec<(String, String)> {
    table
        .value()
        .unwrap()
        .rows
        .iter()
        .map(|SlotRow { reference, cells }| {
            (
                reference.as_ref().unwrap().to_string(),
                cells[0].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

fn place(test: &TestDaemon, query: &str, live: bool) {
    step(
        line(
            query,
            json!({"verb":"save","name":"page:triage","live":live,"fixed":!live}),
        )
        .answer(&test.daemon),
    );
}

#[test]
fn authored_page_keeps_viewer_scope_and_saved_rows_after_source_changes() {
    let test = test_daemon::start_over_morrow(&|home| {
        session(home, "alpha", "alpha-one", "Same title");
        session(home, "alpha", "alpha-two", "Same title");
        session(home, "beta", "beta-one", "Beta title");
    });
    let daemon = &test.daemon;
    let alpha = test.home.join("alpha");
    let beta = test.home.join("beta");
    let query = "sessions where repo:here | sort by id | fields title";
    place(&test, query, true);
    let StepAnswer::Saved(saved) = step(
        Call::new(
            "rows",
            json!({"selection":query,"all":true,"steps":[{"verb":"save"}]}),
        )
        .cwd(alpha.clone())
        .answer(daemon),
    ) else {
        panic!("expected kept rows");
    };
    let result = &saved.saved_rows.result;
    place(&test, result, false);

    let query_position = || {
        daemon
            .reads
            .reader()
            .unwrap()
            .read_position()
            .unwrap()
            .queries
    };
    let before = query_position();
    let from_alpha = read(page(4000).cwd(alpha.clone()).answer(daemon));
    let shown_alpha = [
        ("session:claude-code:alpha-one".into(), "Same title".into()),
        ("session:claude-code:alpha-two".into(), "Same title".into()),
    ];
    let contents = slots(&from_alpha);
    let [
        SlotContent::Query {
            evaluation: SlotQueryEvaluation::Live { here, query_id },
            table,
            open,
            ..
        },
        SlotContent::Query {
            evaluation: SlotQueryEvaluation::Saved { result: source },
            table: kept,
            ..
        },
    ] = contents.as_slice()
    else {
        panic!("expected live and saved slots: {contents:?}");
    };
    assert!(query_id.is_some());
    assert!(
        here.value()
            .unwrap()
            .paths
            .iter()
            .any(|path| Path::new(path) == alpha)
    );
    assert_eq!(shown(table), shown_alpha);
    assert_eq!(shown(kept), shown_alpha);
    assert_eq!(source.to_string(), *result);
    assert!(!open.request.fresh);
    assert_eq!(open.request.arguments, json!({"selection": query}));
    assert!(open.request.cursor.is_none());
    let html = polylogue_render::html::reader_items(
        &from_alpha.document,
        Some(crate::commands::declarations()),
    )
    .unwrap()
    .into_iter()
    .map(|item| item.into_string())
    .collect::<String>();
    assert!(html.contains("session:claude-code:alpha-one</a>"), "{html}");
    assert!(html.contains("session:claude-code:alpha-two</a>"), "{html}");
    assert!(
        html.contains("Run a fresh search using your context</a>"),
        "{html}"
    );
    assert!(html.contains("Open saved result</a>"), "{html}");

    let from_beta = read(
        page(4000)
            .cwd(beta.clone())
            .channel(command_surface::Via::Mcp)
            .answer(daemon),
    );
    let contents = slots(&from_beta);
    let [
        SlotContent::Query {
            evaluation: SlotQueryEvaluation::Live { here, .. },
            table,
            ..
        },
        SlotContent::Query { table: kept, .. },
    ] = contents.as_slice()
    else {
        panic!("expected live and saved slots: {contents:?}");
    };
    assert!(
        here.value()
            .unwrap()
            .paths
            .iter()
            .any(|path| Path::new(path) == beta)
    );
    assert_eq!(
        shown(table),
        [("session:claude-code:beta-one".into(), "Beta title".into())]
    );
    assert_eq!(shown(kept), shown_alpha);

    let from_web = read(page(4000).channel(command_surface::Via::Web).answer(daemon));
    let contents = slots(&from_web);
    assert!(
        matches!(
            contents[0], SlotContent::Query {
                evaluation: SlotQueryEvaluation::Live { here: ValueState::Unavailable { .. }, .. },
                table: ValueState::Error { reason }, ..
            } if reason.contains("working directory")
        ),
        "{contents:?}"
    );
    assert!(matches!(contents[1], SlotContent::Query { table, .. } if shown(table) == shown_alpha));
    assert_eq!(
        query_position(),
        before,
        "passive previews write no public runs"
    );

    // Change a selected title and grow the source beyond the preview.
    session(&test.home, "alpha", "alpha-one", "Updated title");
    for index in 0..8 {
        session(&test.home, "alpha", &format!("alpha-z{index}"), "New title");
    }
    let last = polylogue_model::SessionId::parse("claude-code:alpha-z7").unwrap();
    let first = polylogue_model::SessionId::parse("claude-code:alpha-one").unwrap();
    test.wait_for(|_| {
        let reader = daemon.reads.reader().unwrap();
        reader.session(&last).unwrap().is_some()
            && reader
                .session(&first)
                .unwrap()
                .and_then(|session| session.title)
                .is_some_and(|title| title.text == "Updated title")
    });
    let changed = read(page(4000).cwd(alpha.clone()).answer(daemon));
    let contents = slots(&changed);
    let [
        SlotContent::Query { table: current, .. },
        SlotContent::Query {
            table: kept,
            open: saved_action,
            ..
        },
    ] = contents.as_slice()
    else {
        panic!("expected live and saved slots: {contents:?}");
    };
    let preview = shown(current);
    assert_eq!(preview.len(), 8);
    assert_eq!(
        preview[0],
        (shown_alpha[0].0.clone(), "Updated title".into())
    );
    assert_eq!(preview[1], shown_alpha[1]);
    assert_eq!(
        preview[2],
        ("session:claude-code:alpha-z0".into(), "New title".into())
    );
    assert!(current.value().unwrap().more);
    assert_eq!(shown(kept), shown_alpha);

    let fresh = ok(listing(cursor_call(open).cwd(alpha).answer(daemon)));
    assert_eq!(fresh["count"], 10);
    assert!(
        fresh["resolved"]["run"]
            .as_str()
            .unwrap()
            .starts_with("run:")
    );
    let stored = ok(listing(cursor_call(saved_action).answer(daemon)));
    assert_eq!(stored["count"], 2);
    assert_eq!(
        stored["rows"],
        json!([{"title": "Same title"}, {"title": "Same title"}])
    );
}

/// The text slots of a page read in full, in order.
fn texts(page: &ReadPage) -> Vec<&SlotContent> {
    slots(page)
        .into_iter()
        .filter(|shows| matches!(shows, SlotContent::Text { .. }))
        .collect()
}

#[test]
fn a_citation_reads_current_then_changed_when_its_source_text_changes() {
    let test = test_daemon::start("the valve was closed at noon");
    let daemon = &test.daemon;
    let span = "span:message:claude-code:u1#c=0-20";
    let note = format!("The valve was shut.[^1]\n\n[^1]: \"the valve was closed\" <{span}>");
    for verb in [
        json!({"verb": "note", "text": "Valve", "as": "page"}),
        json!({"verb": "note", "text": note, "section": "Findings"}),
        json!({"verb": "note", "text": "Elsewhere.[^1]\n\n[^1]: <url:https://example.org/>", "section": "Findings"}),
    ] {
        step(line("page:valve", verb).answer(daemon));
    }
    let valve = || line("page:valve", json!({"verb": "read", "budget": 4000}));
    let citations = |page: &ReadPage| -> Vec<Citation> {
        texts(page)
            .into_iter()
            .flat_map(|shows| match shows {
                SlotContent::Text { citations, .. } => citations.clone(),
                _ => Vec::new(),
            })
            .collect()
    };

    let before = citations(&read(valve().answer(daemon)));
    let [cited, outside] = before.as_slice() else {
        panic!("expected two citations: {before:?}");
    };
    assert_eq!(cited.reference, span);
    assert_eq!(cited.state, TargetState::Current);
    assert_eq!(cited.quote.as_deref(), Some("the valve was closed"));
    // The citation stored the parser version its text was read under.
    let version = cited.cited_under.clone().expect("a reading version");
    assert!(version.contains("claude-code="), "{version}");
    assert_eq!(
        (cited.now.as_ref(), cited.read_under.as_ref()),
        (None, None)
    );
    assert_eq!(outside.state, TargetState::Outside);

    // The same message now reads differently: the citation says so and
    // shows both texts; nothing about the state was stored.
    std::fs::write(
        test.home.join(".claude/projects/-p/s1.jsonl"),
        polylogue_testkit::claude_user("u1", "s1", "the valve was opened at noon"),
    )
    .unwrap();
    test.wait_for(|_| {
        let reader = daemon.reads.reader().unwrap();
        let mut text = String::new();
        reader
            .visit_reference_text(&Reference::parse(span).unwrap(), |piece| {
                text.push_str(piece);
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        text == "the valve was opened"
    });
    let after = citations(&read(valve().answer(daemon)));
    let cited = &after[0];
    assert_eq!(cited.state, TargetState::Changed);
    assert_eq!(cited.quote.as_deref(), Some("the valve was closed"));
    assert_eq!(cited.now.as_deref(), Some("the valve was opened"));
    // The same parser read both texts: the source changed, not its reading.
    assert_eq!(cited.cited_under.as_deref(), Some(version.as_str()));
    assert_eq!(cited.read_under, None);
}

#[test]
fn historical_citations_compare_the_authored_revision_that_stood_then() {
    let test = test_daemon::start("seed");
    let daemon = &test.daemon;
    let write = |verb| step(line("page:plan", verb).answer(daemon));
    write(json!({"verb":"note", "text":"Plan", "as":"page"}));
    write(json!({"verb":"note", "text":"Original", "section":"Evidence"}));
    let now = || read(line("page:plan", json!({"verb":"read", "budget":4000})).answer(daemon));
    let changed = |at: Option<&str>| {
        let mut verb = json!({"verb":"read", "budget":4000, "view":"contents"});
        if let Some(position) = at {
            verb["at"] = json!(position);
        }
        let contents = read(line("page:plan", verb).answer(daemon));
        slots(&contents)
            .into_iter()
            .filter_map(|slot| {
                let SlotContent::Card { card } = slot else {
                    return None;
                };
                let Card::Fields { figures, .. } = card.as_ref() else {
                    return None;
                };
                let number = |name| {
                    figures
                        .iter()
                        .find(|f| f.name == name)?
                        .value
                        .value()?
                        .as_u64()
                };
                (number("citations") == Some(2)).then(|| number("changed").unwrap())
            })
            .collect::<Vec<_>>()
    };
    let original = now();
    let SlotContent::Text { annotation, .. } = texts(&original)[0] else {
        panic!("note")
    };
    let (family, _) = annotation.split_once('@').unwrap();
    let note = format!("Current.[^one] Fixed.[^two]\n\n[^one]: <{family}>\n[^two]: <{annotation}>");
    write(json!({"verb":"note", "text":note, "section":"Findings"}));
    let then = daemon
        .reads
        .reader()
        .unwrap()
        .read_position()
        .unwrap()
        .to_string();
    let states = |page: &ReadPage| {
        texts(page)
            .into_iter()
            .flat_map(|slot| {
                let SlotContent::Text { citations, .. } = slot else {
                    unreachable!()
                };
                citations.iter().map(|c| (c.reference.clone(), c.state))
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let before = states(&now());
    assert_eq!(before.len(), 2);
    assert_eq!(before[family], TargetState::Current);
    assert_eq!(before[annotation], TargetState::Current);
    step(line(annotation, json!({"verb":"edit", "text":"Revised"})).answer(daemon));
    let after = states(&now());
    assert_eq!(after[family], TargetState::Changed);
    assert_eq!(after[annotation], TargetState::Current);
    let past = read(
        line(
            "page:plan",
            json!({"verb":"read", "budget":4000, "at":then}),
        )
        .answer(daemon),
    );
    assert_eq!(states(&past), before);
    assert_eq!(changed(None), [1]);
    assert_eq!(changed(Some(&then)), [0]);
}

#[test]
fn an_exact_annotation_span_waits_until_its_revision_was_written() {
    let test = test_daemon::start("seed");
    let daemon = &test.daemon;
    step(
        line(
            "page:plan",
            json!({"verb":"note", "text":"Plan", "as":"page"}),
        )
        .answer(daemon),
    );
    let before = daemon
        .reads
        .reader()
        .unwrap()
        .read_position()
        .unwrap()
        .authored;
    step(
        line(
            "page:plan",
            json!({"verb":"note", "text":"Later", "section":"Evidence"}),
        )
        .answer(daemon),
    );
    let page = read(line("page:plan", json!({"verb":"read", "budget":4000})).answer(daemon));
    let SlotContent::Text { annotation, .. } = texts(&page)[0] else {
        panic!("note")
    };
    let link = AnnotationLink {
        reference: Reference::parse(&format!("span:{annotation}#c=0-5")).unwrap(),
        role: LinkRole::Cites,
        seen_hash: Some(BlobHash::of(b"Later")),
        quote: None,
        reading_version: None,
    };
    let reader = daemon.reads.reader().unwrap();
    let at = Some(AnnotationAt::Position(before));
    assert_eq!(
        citation(&reader, &link, at).unwrap().state,
        TargetState::Waiting
    );
    assert_eq!(
        citation(&reader, &link, None).unwrap().state,
        TargetState::Current
    );
}

#[test]
fn page_as_of_and_page_version_show_the_slots_and_text_that_stood() {
    let test = test_daemon::start("seed");
    let daemon = &test.daemon;
    for verb in [
        json!({"verb": "note", "text": "Plan", "as": "page"}),
        json!({"verb": "note", "text": "First draft", "section": "Steps"}),
    ] {
        step(line("page:plan", verb).answer(daemon));
    }
    let then = daemon
        .reads
        .reader()
        .unwrap()
        .read_position()
        .unwrap()
        .to_string();
    let shown = |call: Call| -> Vec<String> {
        slots(&read(call.answer(daemon)))
            .into_iter()
            .map(|shows| match shows {
                SlotContent::Heading { text, .. } => format!("# {text}"),
                SlotContent::Text { text, .. } => text.clone(),
                other => panic!("unexpected slot {other:?}"),
            })
            .collect()
    };
    let now = || line("page:plan", json!({"verb": "read", "budget": 4000}));
    let past = || {
        line(
            "page:plan",
            json!({"verb": "read", "budget": 4000, "at": then}),
        )
    };
    let before = shown(now());
    assert_eq!(before, ["# Steps", "First draft"]);

    // Revise the shown note and place another slot after the position.
    let draft = slots(&read(now().answer(daemon)))
        .into_iter()
        .find_map(|shows| match shows {
            SlotContent::Text { annotation, .. } => Some(annotation.clone()),
            _ => None,
        })
        .unwrap();
    step(line(&draft, json!({"verb": "edit", "text": "Second draft"})).answer(daemon));
    step(
        line(
            "page:plan",
            json!({"verb": "note", "text": "Later", "section": "Steps"}),
        )
        .answer(daemon),
    );
    assert_eq!(shown(now()), ["# Steps", "Second draft", "Later"]);

    // The same page at the earlier position: the revision that stood then
    // and none of the later slots. The read names its position.
    assert_eq!(shown(past()), before);
    let header = read(past().answer(daemon)).document.header;
    assert!(
        header
            .figures
            .iter()
            .any(|figure| figure.name == "at" && figure.value == ValueState::known(json!(then))),
        "{:?}",
        header.figures
    );
}

/// The page as its working copy, printed as `read --format markdown` does.
fn working_copy(test: &TestDaemon, name: &str) -> String {
    let page = read(line(name, json!({"verb": "read", "budget": 100_000})).answer(&test.daemon));
    let mut out = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        polylogue_render::Format::Markdown,
        polylogue_render::EncodeOptions::default(),
        &mut out,
    )
    .unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn a_working_copy_checks_in_block_by_block() {
    let test = test_daemon::start("seed");
    let daemon = &test.daemon;
    for verb in [
        json!({"verb": "note", "text": "Plan", "as": "page"}),
        json!({"verb": "note", "text": "First step", "section": "Steps"}),
        json!({"verb": "note", "text": "Second step", "section": "Steps"}),
    ] {
        step(line("page:plan", verb).answer(daemon));
    }
    let check_in =
        |copy: &str| line("page:plan", json!({"verb": "edit", "text": copy})).answer(daemon);
    let read_out = working_copy(&test, "page:plan");

    // Unchanged, nothing is written.
    assert!(check_in(&read_out).is_error());

    // Two edited blocks: one revision each, one undo for both.
    let edited = read_out
        .replace("## Steps", "## Next steps")
        .replace("First step", "First step, revised");
    let StepAnswer::Revised(report) = step(check_in(&edited)) else {
        panic!("expected a revision report");
    };
    assert_eq!((report.written, report.refused.len()), (2, 0));
    let now = working_copy(&test, "page:plan");
    assert!(now.contains("## Next steps\n"), "{now}");
    assert!(now.contains("First step, revised\n"), "{now}");
    assert!(now.contains("Second step\n"), "{now}");

    // The first copy again, now stale for the first note: that block is
    // refused alone and the second one commits.
    let stale = read_out
        .replace("First step", "First step, from a stale copy")
        .replace("Second step", "Second step, revised");
    let StepAnswer::Revised(report) = step(check_in(&stale)) else {
        panic!("expected a revision report");
    };
    assert_eq!((report.written, report.refused.len()), (1, 1));
    let now = working_copy(&test, "page:plan");
    assert!(now.contains("First step, revised\n"), "{now}");
    assert!(now.contains("Second step, revised\n"), "{now}");
}

#[test]
fn check_out_edit_check_in_preserves_moved_slots_and_inserts_new_text_once() {
    use polylogue_model::markdown::{Block, BlockBody, parse_working_copy, print_working_copy};
    let test = test_daemon::start("seed");
    for verb in [
        json!({"verb":"note","text":"Plan","as":"page"}),
        json!({"verb":"note","text":"First step","section":"Steps"}),
        json!({"verb":"note","text":"Second step","section":"Steps"}),
    ] {
        step(line("page:plan", verb).answer(&test.daemon));
    }
    let mut copy = parse_working_copy(&working_copy(&test, "page:plan")).unwrap();
    let first = copy.blocks[1].slot.clone().unwrap();
    let source = print_working_copy(&copy);
    step(
        line(
            "page:plan",
            json!({"verb":"edit","text":source.replace("First step","Elsewhere")}),
        )
        .answer(&test.daemon),
    );
    copy.blocks.swap(1, 2);
    copy.blocks.insert(
        1,
        Block {
            slot: None,
            body: BlockBody::New {
                text: "Before both".into(),
            },
        },
    );
    let edited = print_working_copy(&copy).replace("First step", "My proposal");
    let action = || {
        line("page:plan", json!({"verb":"edit","text":edited}))
            .id("check-in")
            .answer(&test.daemon)
    };
    for repeat in [false, true] {
        let answer = action();
        assert_eq!(
            answer.value().unwrap()["reply"]["steps"][0]["outcome"]["undo"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let StepAnswer::Revised(report) = step(answer) else {
            panic!("expected edit")
        };
        assert_eq!(report.repeat, repeat);
        assert_eq!(report.refused.len(), 1);
        assert_eq!(report.written, 3);
    }
    let current = working_copy(&test, "page:plan");
    assert_eq!(current.matches("Before both").count(), 1);
    assert!(current.find("Before both").unwrap() < current.find("Second step").unwrap());
    assert!(current.find("Second step").unwrap() < current.find("Elsewhere").unwrap());
    assert!(current.contains(first.split_once('@').unwrap().0));
    assert!(!current.contains("My proposal"));
}

#[test]
fn markdown_import_and_checkout_checkin() {
    let test = test_daemon::start("seed");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plan.md");
    let import = || Call::new("import", json!({"paths":[path]})).answer(&test.daemon);
    std::fs::write(
        &path,
        "# Plan\n\nSee [[Next steps]].\n\nA source.[^a]\n\n[^a]: [Outside](https://example.org/)\n",
    )
    .unwrap();
    ok(import());
    let copy = working_copy(&test, "page:plan");
    let parsed = polylogue_model::markdown::parse_working_copy(&copy).unwrap();
    assert_eq!(parsed.blocks.len(), 3, "{copy}");
    assert!(copy.contains("[Next steps](page:next-steps)"), "{copy}");
    assert!(copy.contains("[Outside](https://example.org/)"), "{copy}");
    std::fs::write(&path, copy.replace("A source.", "Another source.")).unwrap();
    ok(import());
    let revised = working_copy(&test, "page:plan");
    assert!(revised.contains("Another source."), "{revised}");
    assert_eq!(revised.matches("Another source.").count(), 1);
}

#[test]
fn working_copy_roundtrip() {
    let test = test_daemon::start_over_morrow(&|_| {});
    let sample = "First paragraph.\n\n```html\n<!-- slot example@example heading -->\n```\n\nLast paragraph.";
    for verb in [
        json!({"verb":"note","text":"Triage","as":"page"}),
        json!({"verb":"note","text":sample,"section":"Findings"}),
        json!({"verb":"note","text":"At the root"}),
    ] {
        step(line("page:triage", verb).answer(&test.daemon));
    }
    place(&test, "sessions", true);
    let copy = working_copy(&test, "page:triage");
    assert!(
        copy.contains(sample) && copy.contains(" generated "),
        "{copy}"
    );
    let response = line("page:triage", json!({"verb":"edit","text":copy}))
        .id("unchanged")
        .answer(&test.daemon);
    let error = crate::test_answers::refusal(response);
    assert!(error.message.contains("unchanged"), "{error:?}");
    assert!(
        test.daemon
            .reads
            .reader()
            .unwrap()
            .user_request("unchanged-1")
            .unwrap()
            .is_none()
    );
    assert_eq!(working_copy(&test, "page:triage"), copy);
}

#[test]
fn excerpt_trim_narrows_on_checkin_and_retains_the_source() {
    let test = test_daemon::start("Å 夏 café end");
    step(
        line(
            "page:quote",
            json!({"verb":"note","as":"page","text":"Quote"}),
        )
        .answer(&test.daemon),
    );
    step(
        line(
            "message:claude-code:u1",
            json!({"verb":"save","name":"page:quote","as":"excerpt"}),
        )
        .answer(&test.daemon),
    );
    let copy = working_copy(&test, "page:quote");
    assert!(
        copy.contains("> Å 夏 café end") && copy.contains("message:claude-code:u1"),
        "{copy}"
    );
    let check =
        |text: String| line("page:quote", json!({"verb":"edit","text":text})).answer(&test.daemon);
    let invalid = crate::test_answers::refusal(check(copy.replace("café", "made up")));
    assert!(
        invalid.message.contains("not in the excerpt"),
        "{invalid:?}"
    );
    let StepAnswer::Revised(report) = step(check(copy.replace("Å 夏 café end", "夏 café")))
    else {
        panic!("expected a revision")
    };
    assert_eq!(report.written, 1);
    let narrowed = working_copy(&test, "page:quote");
    assert!(
        narrowed.contains("> 夏 café\n") && narrowed.contains("span:message:claude-code:u1#c=2-8"),
        "{narrowed}"
    );
}

#[test]
fn markdown_import_binds_files_before_links_and_keeps_front_matter() {
    let test = test_daemon::start("seed");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("first.md"),"---\ntitle: Release notes\ntags: [review, guide]\naliases: [old]\n---\n# Changes\n\nRead [the guide](second.md).\n\n`[sample](second.md)`\n").unwrap();
    std::fs::write(dir.path().join("second.md"), "The guide.\n").unwrap();
    let imported = Call::new("import", json!({"paths":[dir.path()]})).answer(&test.daemon);
    assert!(
        serde_json::to_string(&imported)
            .unwrap()
            .contains("aliases")
    );
    ok(imported);
    let guide = working_copy(&test, "page:second");
    let second = polylogue_model::markdown::parse_working_copy(&guide).unwrap();
    let root = second.record.split_once('@').unwrap().0;
    let first = working_copy(&test, "page:first");
    assert!(first.contains("title: Release notes"), "{first}");
    assert!(first.contains(&format!("[the guide]({root})")), "{first}");
    assert!(first.contains("`[sample](second.md)`"), "{first}");
    let tags =
        Call::new("rows", json!({"selection":"annotations where kind:tag"})).answer(&test.daemon);
    assert_eq!(tags.value().unwrap()["reply"]["count"], 2);
}

#[test]
fn absent_slot_is_reported_without_withdrawing_it() {
    use polylogue_model::markdown::{parse_working_copy, print_working_copy};
    let test = test_daemon::start("seed");
    for verb in [
        json!({"verb":"note","text":"Plan","as":"page"}),
        json!({"verb":"note","text":"Still here","section":"Steps"}),
    ] {
        step(line("page:plan", verb).answer(&test.daemon));
    }
    let mut copy = parse_working_copy(&working_copy(&test, "page:plan")).unwrap();
    copy.blocks.pop().expect("placed note");
    copy.title = "Revised plan".into();
    let answer = line(
        "page:plan",
        json!({"verb":"edit","text":print_working_copy(&copy)}),
    )
    .answer(&test.daemon);
    assert!(crate::protocol::notes(&answer).any(|note| note == "1 slot missing, not withdrawn"));
    step(answer);
    let current = working_copy(&test, "page:plan");
    assert!(
        current.contains("Still here") && current.contains("Revised plan"),
        "{current}"
    );
}
