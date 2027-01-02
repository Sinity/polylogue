use super::*;
use crate::protocol::line::{LineAnswer, StepAnswer};
use command_surface::{Format, Via};
use polylogue_store::read::limit::ReadLimit;

fn cli(d: &TestDaemon, args: &[&str]) -> command_surface::Answer<Value> {
    let words = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let parsed = crate::cli::line::parse(&words, false).unwrap();
    Call::from_request(&parsed.sent().unwrap())
        .channel(Via::Cli)
        .answer(&d.daemon)
}

#[test]
fn discovery_opens_each_morrow_title_without_changing_content_rows() {
    let d = test_daemon::start_over_morrow(&|_| {});
    // Native capture does not collect web exports. Add sessions 7 and 8
    // through the same import command as the demo.
    let sessions = |status: &Value| status["store"]["sessions_physical"].as_u64().unwrap();
    let before = sessions(&crate::test_answers::ok(
        Call::new("status", json!({})).answer(&d.daemon),
    ));
    let paths = ["chatgpt", "claude-ai"].map(|provider| {
        polylogue_testkit::morrow_dir()
            .join(provider)
            .join("export/conversations.json")
    });
    crate::test_answers::ok(
        Call::new("import", json!({"paths": paths}))
            .by_operator()
            .answer(&d.daemon),
    );
    d.wait_for(|status| sessions(status) == before + 2);
    for (title, numbers) in [
        ("Project skeleton", &[1][..]),
        ("Date parsing", &[2, 4]),
        ("Review parser", &[5]),
        ("Review parser (try strict mode)", &[6]),
        ("Date format edge cases", &[7]),
        ("README wording", &[8]),
        ("\"Date parsing\"", &[2, 4]),
    ] {
        let answer = cli(&d, &[title]);
        let LineAnswer::Discovery(found) = crate::cli::run_line::decoded(&answer).unwrap() else {
            panic!("{title}: {answer:?}")
        };
        let mut ids = found
            .titles
            .iter()
            .map(|hit| hit.reference.to_string())
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(
            ids,
            numbers
                .iter()
                .map(|n| format!("session:{}", polylogue_testkit::session(*n)))
                .collect::<Vec<_>>(),
            "{title}"
        );
        if numbers.len() == 2 {
            assert_ne!(found.titles[0].label, found.titles[1].label);
        }
        let exact = cli(&d, &["--json", title]);
        assert_eq!(exact.value().unwrap()["kind"], "listing");
        let primary = &exact.value().unwrap()["reply"];
        let shown = &answer.value().unwrap()["reply"]["content"];
        assert_eq!(shown["references"], primary["references"], "{title}");
        assert_eq!(shown["count"], primary["count"], "{title}");
    }
    let preview = cli(&d, &["Date parsing", "note", "check", "--dry-run"]);
    let step = &preview.value().unwrap()["reply"]["steps"][0]["outcome"];
    let would = step["would"].as_str().unwrap();
    assert!(
        would.contains("README wording")
            && would.contains(&format!("session:{}", polylogue_testkit::session(8))),
        "{preview:?}"
    );
    for n in [2, 4] {
        assert!(!would.contains(&polylogue_testkit::session(n).to_string()));
    }
    for selection in [
        "sessions where title:\"Date parsing\"",
        "Date parsing | count",
        "Date AND parsing",
        "Review parser (try AND strict mode)",
        "sessions",
        "recent",
    ] {
        let answer = cli(&d, &[selection]);
        assert_eq!(answer.value().unwrap()["kind"], "listing", "{selection}");
    }
    for format in [Format::Json, Format::Text] {
        let limit = ReadLimit::new(
            crate::daemon::execution::default_read_deadline(),
            Default::default(),
        )
        .with_statement_costs();
        let mut request = command_surface::RunnableRequest::new(
            "rows",
            json!({"selection":"absentwordmorrow"}),
            format!("miss-{format:?}"),
        );
        request.format = format;
        let started = std::time::Instant::now();
        let answer = Call::from_request(&request)
            .within(&limit)
            .channel(Via::Cli)
            .answer(&d.daemon);
        assert_eq!(answer.value().unwrap()["kind"], "listing");
        assert_eq!(answer.value().unwrap()["reply"]["rows"], json!([]));
        eprintln!(
            "Morrow miss {format:?}: {:?}, {} SQLite steps",
            started.elapsed(),
            limit.statement_steps()
        );
    }
}

#[test]
fn discovery_distinguishes_decisions_and_never_targets_them_by_search() {
    let d = two_sessions();
    for (name, value) in [
        ("alpha", "radishcycle use Monday"),
        ("beta", "radishcycle use Tuesday"),
    ] {
        crate::test_answers::step(line(
            &d,
            name,
            json!({
                "selection":"session:claude-code:s1",
                "steps":[{"verb":"note","as":"decision","text":value}]
            }),
        ));
    }
    let listing = cli(&d, &["radishcycle"]);
    let LineAnswer::Discovery(found) = crate::cli::run_line::decoded(&listing).unwrap() else {
        panic!("{listing:?}")
    };
    assert_eq!(found.authored.len(), 2);
    let print = crate::print::discovery(&found, crate::print::DiscoveryView::References);
    for phrase in ["Monday", "Tuesday", "session:claude-code:s1"] {
        assert!(print.contains(phrase), "{print}");
    }
    let reference = found.authored[0].reference.to_string();
    assert!(reference.contains('@'));
    assert_ne!(found.authored[0].reference, found.authored[1].reference);
    // A later edit must not move either the reference shown or the evidence
    // it opens. The next discovery sees only the current decision.
    let old_text = if found.authored[0].label.contains("Monday") {
        "Monday"
    } else {
        "Tuesday"
    };
    let edit = crate::test_answers::step(line(
        &d,
        "revise",
        json!({"selection":reference,"steps":[{"verb":"edit","text":"Changed to Wednesday"}]}),
    ));
    assert!(matches!(edit, StepAnswer::Revised(_)));
    let read = crate::test_answers::step(line(
        &d,
        "open",
        json!({"selection":reference,"steps":[{"verb":"read"}]}),
    ));
    let StepAnswer::Read(page) = read else {
        panic!()
    };
    let opened = serde_json::to_string(&page).unwrap();
    assert!(opened.contains(old_text), "{opened}");
    let again = cli(&d, &["radishcycle"]);
    let hits = again.value().unwrap()["reply"]["authored"]
        .as_array()
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_ne!(hits[0]["reference"], reference);
    assert_eq!(
        cli(&d, &["--json", "radishcycle"]).value().unwrap()["reply"]["count"],
        0
    );
    let preview = Call::new("rows",json!({"selection":"radishcycle","all":true,"dry_run":true,"steps":[{"verb":"tag","name":"check"}]})).channel(Via::Cli).answer(&d.daemon);
    assert_eq!(
        preview.value().unwrap()["reply"]["resolved"]["count"],
        0,
        "{preview:?}"
    );
    steps(
        &d,
        "save-collision",
        json!({"selection":"sessions where id:claude-code:s2","steps":[{"verb":"save","name":"radishcycle"}]}),
    );
    let saved = cli(&d, &["radishcycle"]);
    assert_eq!(saved.value().unwrap()["kind"], "listing");
    assert_eq!(
        saved.value().unwrap()["reply"]["references"],
        json!(["session:claude-code:s2"])
    );
    let mut extra = *found;
    extra.content = None;
    let answer = super::super::discovery::finish(
        extra,
        Err(super::super::Failure::new(
            polylogue_model::Code::DeadlineExceeded,
            "content",
        )),
    )
    .unwrap();
    assert!(
        matches!(answer.outcome,command_surface::Outcome::Degraded{value:LineAnswer::Discovery(ref found),..} if found.authored.len()==2 && found.content.is_none())
    );
}

#[test]
fn discovery_promotes_only_the_display_and_keeps_content_without_previews() {
    let d = two_sessions();
    let plain = "first prompt";
    let answer = cli(&d, &[plain]);
    let LineAnswer::Discovery(found) = crate::cli::run_line::decoded(&answer).unwrap() else {
        panic!("{answer:?}");
    };
    let shown = crate::print::discovery(
        &found,
        crate::print::DiscoveryView::Cli {
            width: Some(80),
            style: command_surface::TextStyle::Plain,
        },
    );
    assert_eq!(shown.matches("@1").count(), 1, "{shown}");
    assert_eq!(
        shown.matches("Exact title and content").count(),
        1,
        "{shown}"
    );
    let expected = json!(["session:claude-code:s1"]);
    assert_eq!(
        answer.value().unwrap()["reply"]["content"]["references"],
        expected
    );

    let limit = ReadLimit::new(
        crate::daemon::execution::default_read_deadline(),
        Default::default(),
    )
    .with_optional_until(std::time::Instant::now());
    let partial = Call::new("rows", json!({"selection":plain}))
        .within(&limit)
        .channel(Via::Cli)
        .answer(&d.daemon);
    let shown = &partial.value().unwrap()["reply"];
    assert_eq!(shown["content"]["references"], expected);
    assert_eq!(
        shown["missing"],
        json!(["titles timed out", "annotations timed out"])
    );
}
