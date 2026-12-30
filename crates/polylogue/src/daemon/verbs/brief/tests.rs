use crate::protocol::line::{Rows, Step, StepAnswer};
use crate::protocol::steps::BriefStep;
use crate::test_daemon::{self, Call};
use command_surface::{RunnableRequest, TokenBudget};
use polylogue_model::read::ReadBudget;
use serde_json::{Value, json};

fn brief_request(id: &str, selection: Option<&str>, step: BriefStep) -> RunnableRequest {
    let rows = Rows {
        selection: selection.map(str::to_owned),
        steps: vec![Step::Brief(step)],
        ..Default::default()
    };
    RunnableRequest::new("rows", serde_json::to_value(rows).unwrap(), id)
}

#[test]
fn brief_routes_by_selection_form() {
    let d = test_daemon::start("a clock discussion");
    let brief = |selection: Option<&str>| {
        let mut rows = json!({"steps": [{"verb": "brief", "cwd": d.home}]});
        if let Some(selection) = selection {
            rows["selection"] = Value::from(selection);
        }
        crate::test_answers::line(Call::new("rows", rows).answer(&d.daemon))
    };
    let directory = brief(None);
    assert_eq!(
        directory["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_start",
        "{directory}"
    );
    let session = brief(Some("session:claude-code:s1"));
    assert_eq!(
        session["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_brief",
        "{session}"
    );
    let words = brief(Some("clock"));
    assert_eq!(
        words["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "search_brief",
        "{words}"
    );
    let selected = brief(Some("messages where clock"));
    let reply = &selected["reply"]["steps"][0]["outcome"]["reply"]["reply"];
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("rows brief")
    );
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("a clock discussion")
    );
    assert!(reply["record"].is_null());
    let rows = brief(Some("sessions"));
    assert_eq!(
        rows["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_brief",
        "{rows}"
    );
}

#[test]
fn standalone_brief_resolves_short_ids_and_saved_names() {
    let d = test_daemon::start("a clock discussion");
    let short = brief_request("short", Some("session:claude-code:s"), BriefStep::default());
    let answer = crate::test_answers::ok(Call::from_request(&short).answer(&d.daemon));
    assert_eq!(
        answer["reply"]["resolved"],
        json!({"query":null, "named":true, "count":1, "first":["session:claude-code:s1"]})
    );
    let prepared = &answer["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"];
    assert!(
        prepared["text"]
            .as_str()
            .unwrap()
            .contains("a clock discussion")
    );

    let save = Call::new(
        "rows",
        json!({
            "selection":"sessions where id:claude-code:s1",
            "steps":[{"verb":"save","name":"investigation"}]
        }),
    )
    .by_operator();
    crate::test_answers::step(save.answer(&d.daemon));
    let request = brief_request("saved", Some("investigation"), BriefStep::default());
    let StepAnswer::Brief(reply) =
        crate::test_answers::step(Call::from_request(&request).answer(&d.daemon))
    else {
        panic!("expected a takeover from the saved selection");
    };
    assert_eq!(
        reply.prepared.event,
        polylogue_model::DeliveryEvent::SessionBrief
    );
    assert!(reply.prepared.text.contains("a clock discussion"));
}

#[test]
fn pasted_mentions_share_one_brief_and_report_unresolved_prefixes() {
    let daemon = test_daemon::start("a clock discussion");
    let rows = json!({"steps": [{"verb": "brief", "mentions": [
        "session:claude-code:s1", "session:claude-code:s1", "badc0dea"
    ]}]});
    let answer = crate::test_answers::line(Call::new("rows", rows).answer(&daemon.daemon));
    let prepared = &answer["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"];
    assert_eq!(prepared["event"], "session_brief", "{answer}");
    let text = prepared["text"].as_str().unwrap();
    assert_eq!(
        text.matches("Polylogue takeover of session claude-code:s1")
            .count(),
        1
    );
    assert!(
        prepared["left_out"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["item"] == "badc0dea"),
        "{answer}"
    );
}

/// A commit's short hash is not a question about a session; a full
/// reference that names none is answered.
#[test]
fn a_bare_id_that_names_no_session_prepares_nothing() {
    let daemon = test_daemon::start("a clock discussion");
    let prepared = |mentions: &[&str]| {
        let rows = json!({"steps": [{"verb": "brief", "mentions": mentions}]});
        let answer = crate::test_answers::line(Call::new("rows", rows).answer(&daemon.daemon));
        answer["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"].clone()
    };
    assert_eq!(prepared(&["badc0dea", "f00ba123"])["empty"], true);
    let named = prepared(&["badc0dea", "session:codex:none"]);
    assert_eq!(named["empty"], false);
    assert_eq!(
        named["text"],
        "session codex:none is not in the archive (yet)"
    );
}

#[test]
fn brief_keeps_envelope_budget_until_step_overrides_it() {
    let d = test_daemon::start("a clock discussion");
    let authorship = polylogue_reading::operation::Context::worker_authorship("brief-test");
    let brief = |id, budget| {
        let mut request = brief_request(
            id,
            None,
            BriefStep {
                budget,
                ..Default::default()
            },
        );
        request.budget_tokens = TokenBudget::Tokens(0);
        Call::from_request(&request)
            .authorship(authorship.clone())
            .cwd(d.home.clone())
            .answer(&d.daemon)
    };
    let inherited = brief("inherited-budget", ReadBudget::Default);
    let reports = inherited.value().expect("the line was accepted");
    assert_eq!(reports["reply"]["steps"][0]["outcome"]["status"], "failed");
    let failure = crate::test_answers::refusal(inherited);
    assert_eq!(failure.code.as_deref(), Some("bad_request"), "{failure:?}");
    let reason = failure.reason().expect("typed budget refusal");
    assert_eq!(reason.name, "budget_too_small");
    assert_eq!(reason.fields["part"], "the required header");
    let StepAnswer::Brief(reply) =
        crate::test_answers::step(brief("overridden-budget", ReadBudget::Tokens(10_000)))
    else {
        panic!("expected a directory brief")
    };
    assert_eq!(
        reply.prepared.event,
        polylogue_model::DeliveryEvent::SessionStart
    );
}

#[test]
fn session_query_keeps_its_next_page_and_order() {
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for n in 2..=23 {
                let id = format!("s{n}");
                std::fs::write(
                    home.join(format!(".claude/projects/-p/{id}.jsonl")),
                    polylogue_testkit::claude_user(&format!("u{n}"), &id, "synthetic prompt"),
                )
                .unwrap();
            }
        },
        22,
        2,
    );
    let page = |cursor: Option<String>| {
        let request = brief_request(
            if cursor.is_some() {
                "next-page"
            } else {
                "first-page"
            },
            Some("sessions | sort by id"),
            BriefStep {
                budget: ReadBudget::Tokens(10_000),
                cursor,
                ..Default::default()
            },
        );
        let StepAnswer::Brief(reply) =
            crate::test_answers::step(Call::from_request(&request).answer(&d.daemon))
        else {
            panic!("expected index")
        };
        assert!(reply.record.is_none());
        reply.prepared
    };
    let ambiguous = brief_request("short", Some("session:claude-code:s"), BriefStep::default());
    let refusal = crate::test_answers::refusal(Call::from_request(&ambiguous).answer(&d.daemon));
    assert_eq!(refusal.code.as_deref(), Some("ambiguous"));
    assert_eq!(refusal.candidates().len(), 5);
    let first = page(None);
    assert_eq!(first.refs.len(), 20);
    let next = first.next.expect("more session rows");
    assert!(first.text.contains(&next));
    let second = page(Some(next));
    assert!(second.next.is_none());
    let mut wanted: Vec<_> = (1..=23)
        .map(|n| format!("session:claude-code:s{n}"))
        .collect();
    wanted.sort();
    assert_eq!([first.refs, second.refs].concat(), wanted);
}

#[test]
fn a_brief_after_a_note_reads_its_own_line_write() {
    let d = test_daemon::start("synthetic task");
    let request = Call::new(
        "rows",
        json!({"selection":"session:claude-code:s1",
        "steps":[{"verb":"note","as":"lesson","text":"record the time zone"},{"verb":"brief"}]}),
    )
    .authorship(test_daemon::operator());
    let result = crate::test_answers::line(request.answer(&d.daemon));
    let reply = &result["reply"]["steps"][1]["outcome"]["reply"]["reply"];
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .is_some_and(|text| text.contains("record the time zone")),
        "{result}"
    );
    assert!(reply["record"].is_null());
}

#[test]
fn selection_and_hook_record_keep_the_read_before_a_new_note() {
    use polylogue_model::{
        ReadPosition, Reference,
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        user::UserWrite,
    };
    use polylogue_store::fault::{self, Action};

    let d = test_daemon::start_with_workers("synthetic task", 1);
    // Leave one ordinary reader available to the entire brief.
    let busy = d.daemon.reads.reader().unwrap();
    let hook = |id| {
        let request = brief_request(id, Some("sessions"), BriefStep::default());
        let answer = Call::from_request(&request)
            .channel(command_surface::Via::Hook)
            .answer(&d.daemon);
        let StepAnswer::Brief(reply) = crate::test_answers::step(answer) else {
            panic!("expected a session brief")
        };
        reply
    };
    fault::clear();
    fault::arm("brief.selected", "", Action::Hold, 0, 1);
    let (reply, committed) = std::thread::scope(|scope| {
        let pending = scope.spawn(|| hook("pinned-context"));
        let release = fault::ReleaseOnDrop;
        fault::wait_held();
        // Another line would need the reader held by the paused hook.
        // The independent authored writer needs no request reader.
        let note = NewAnnotation {
            kind: AnnotationKind::Lesson,
            key: None,
            value: Some(json!("written after selection")),
            valid_until: None,
            links: vec![NewAnnotationLink {
                role: LinkRole::About,
                reference: Reference::parse("session:claude-code:s1").unwrap(),
            }],
        };
        let request = polylogue_store::fixture::authored::operator_request(
            "after-selection".into(),
            UserWrite::Assert {
                annotations: vec![note],
            },
        );
        let committed = d
            .daemon
            .writer()
            .archive()
            .submit(request, None)
            .unwrap()
            .position
            .authored;
        drop(release);
        (pending.join().unwrap(), i64::try_from(committed).unwrap())
    });
    drop(busy);
    let selected = ReadPosition::parse(&fault::recorded("brief.selected")[0].0).unwrap();
    fault::clear();
    assert!(reply.prepared.text.contains("synthetic task"));
    assert!(!reply.prepared.text.contains("written after selection"));
    let record = reply.record.unwrap();
    assert_eq!(record.text, reply.prepared.text);
    assert_eq!(record.read_position.as_ref(), Some(&selected));
    assert!(selected.authored < committed);
    d.assert_reads_released();

    let fresh = hook("fresh-context");
    assert!(fresh.prepared.text.contains("written after selection"));
    assert!(fresh.record.unwrap().read_position.unwrap().authored >= committed);
}

fn scoped_page(mode: &str, selection: Option<&str>, text: &str, budget: u64) -> String {
    let d = test_daemon::start("original passage");
    let scope = format!("cwd:{}", d.home.display());
    for step in [
        json!({"verb":"note","as":"page","text":"Team work","brief":mode,"scope":[scope]}),
        json!({"verb":"note","section":"Evidence","text":text}),
    ] {
        crate::test_answers::step(
            Call::new("rows", json!({"selection":"page:team","steps":[step]}))
                .by_operator()
                .answer(&d.daemon),
        );
    }
    let mut args = json!({"steps":[{"verb":"brief","cwd":d.home,"budget":budget}]});
    if let Some(page) = selection {
        args["selection"] = json!(page)
    }
    let result = crate::test_answers::line(Call::new("rows", args).by_operator().answer(&d.daemon));
    result["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["text"]
        .as_str()
        .unwrap()
        .into()
}

#[test]
fn brief_full_page_cited_within_budget() {
    let text = scoped_page("full", None, "Held evidence", 2000);
    assert!(
        text.contains("Held evidence") && text.contains("annotation:") && text.len() <= 8000,
        "{text}"
    );
    let overflow = scoped_page("full", None, &"excess ".repeat(2000), 1000);
    assert!(
        overflow.contains("(its first ")
            && overflow.contains("all of it: `polylogue page:")
            && overflow.len() <= 4000,
        "{overflow}"
    );
    assert!(!scoped_page("off", None, "Held evidence", 2000).contains("Team work"));
}

#[test]
fn contents_pages_listed_with_open_items_and_changes() {
    let text = scoped_page("contents", None, "Hidden text", 2000);
    assert!(
        text.contains("Team work")
            && text.contains("open")
            && text.contains("changed sources")
            && text.contains("no seen mark")
            && !text.contains("Hidden text"),
        "{text}"
    );
}

#[test]
fn page_brief_is_a_context_bundle() {
    let text = scoped_page(
        "off",
        Some("page:team"),
        "Read [the source](session:claude-code:s1)",
        2000,
    );
    assert!(
        text.contains("Read [the source]")
            && text.contains("session:claude-code:s1")
            && text.contains("annotation:"),
        "{text}"
    );
}

#[test]
fn expanding_recall_reopens_the_same_page_instead_of_the_first_or_next() {
    let d = test_daemon::start_with_sources_and_workers(
        "unrelated",
        &|home| {
            let messages: String = (0..45)
                .map(|n| {
                    polylogue_testkit::claude_user(
                        &format!("book-{n}"),
                        "book",
                        &format!("wombat burrow {n}"),
                    )
                })
                .collect();
            std::fs::write(home.join(".claude/projects/-p/book.jsonl"), messages).unwrap();
        },
        45,
        2,
    );
    let read = |request: &RunnableRequest| {
        let StepAnswer::Brief(reply) =
            crate::test_answers::step(Call::from_request(request).answer(&d.daemon))
        else {
            panic!("expected a search brief")
        };
        reply.prepared
    };
    let request = |id, cursor, budget| {
        brief_request(
            id,
            Some("wombat burrow"),
            BriefStep {
                cwd: Some(d.home.clone()),
                for_session: Some("claude-code:s1".into()),
                cursor,
                budget,
                ..Default::default()
            },
        )
    };
    let first = read(&request("first", None, ReadBudget::Unlimited));
    let cursor = first.next.clone().unwrap();
    let small = read(&request(
        "second",
        Some(cursor.clone()),
        ReadBudget::Tokens(768),
    ));
    assert!(small.text.len() <= 768 * 4);
    assert!(small.next.is_some() && small.next.as_ref() != Some(&cursor));
    let expand = small
        .left_out
        .iter()
        .find_map(|left| left.reason.split_once("expand: ").map(|(_, cmd)| cmd))
        .expect("omitted hits");
    assert!(small.text.contains(&format!("expand: `{expand}`")));
    let (words, _) = crate::cli::line::tests::shell_arguments(expand);
    let shown = crate::cli::line::parse(&words, false)
        .unwrap()
        .sent()
        .unwrap();
    let expected = request("expected", Some(cursor), ReadBudget::Unlimited);
    let rows = |r: &RunnableRequest| serde_json::from_value::<Rows>(r.arguments.clone()).unwrap();
    assert_eq!(rows(&shown), rows(&expected));
    let full = read(&shown);
    assert_eq!(full.next, small.next);
    assert_ne!(full.refs, first.refs);
    assert!(full.refs.len() > small.refs.len());
    assert_eq!(full.refs, read(&expected).refs);
}

/// A receiving session may not have had its first capture yet. A partial
/// spelling of an existing ID is a different exact recipient too.
#[test]
fn recall_for_a_new_recipient_neither_requires_it_nor_excludes_its_namesake() {
    let d = test_daemon::start("a clock discussion");
    for id in ["claude-code:newcomer", "claude-code:s"] {
        let request = brief_request(
            id,
            Some("clock"),
            BriefStep {
                for_session: Some(id.into()),
                ..Default::default()
            },
        );
        let StepAnswer::Brief(reply) =
            crate::test_answers::step(Call::from_request(&request).answer(&d.daemon))
        else {
            panic!("expected recall")
        };
        assert!(
            reply.prepared.text.contains("a clock discussion"),
            "{id}: {:?}",
            reply.prepared
        );
    }
}

#[test]
fn unpaged_briefs_refuse_a_cursor_instead_of_starting_over() {
    let d = test_daemon::start("a clock discussion");
    for (id, selection, mentions) in [
        ("directory", None, vec![]),
        ("mentions", None, vec!["session:claude-code:s1".to_owned()]),
        ("session", Some("session:claude-code:s1"), vec![]),
        ("row", Some("message:claude-code:u1"), vec![]),
        ("alias", Some("latest"), vec![]),
    ] {
        let request = brief_request(
            id,
            selection,
            BriefStep {
                cwd: Some(d.home.clone()),
                cursor: Some("other-page".into()),
                mentions,
                ..Default::default()
            },
        );
        let failure = crate::test_answers::refusal(Call::from_request(&request).answer(&d.daemon));
        assert_eq!(
            failure.code.as_deref(),
            Some("bad_request"),
            "{id}: {failure:?}"
        );
        assert!(
            failure.message.contains("brief cursor"),
            "{id}: {failure:?}"
        );
    }
}
