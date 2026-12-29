use crate::test_daemon;
use command_surface::Suggestion;
use polylogue_model::read::View;

fn replace(daemon: &test_daemon::TestDaemon, source: String) {
    let status = test_daemon::Call::new("status", serde_json::json!({})).answer(&daemon.daemon);
    let before = status.value().unwrap()["store"]["stored_bytes"]
        .as_u64()
        .unwrap();
    std::fs::write(daemon.home.join(".claude/projects/-p/s1.jsonl"), source).unwrap();
    daemon.wait_for(|status| {
        status["store"]["stored_bytes"].as_u64().unwrap() > before
            && status["store"]["search_pending"] == 0
    });
}

#[test]
fn stale_cursor_failures_suggest_rerun() {
    for (case, target, view) in [
        (
            "rewritten session",
            "session:claude-code:s1",
            View::Transcript,
        ),
        (
            "removed row",
            "messages where words >= 5 | sort by id",
            View::Transcript,
        ),
        (
            "rewritten session in a row",
            "messages | sort by id",
            View::Transcript,
        ),
        ("changed links", "session:claude-code:s1", View::Tree),
    ] {
        let daemon =
            test_daemon::start("the original synthetic question has enough text to continue");
        let user = |id: &str, text: &str| polylogue_testkit::claude_user(id, "s1", text);
        let link = |child: &str| {
            format!(
                "{}\n",
                serde_json::json!({"type":"continued-in", "sessionId":"s1", "continuedInSessionId":child})
            )
        };
        if case == "changed links" {
            replace(
                &daemon,
                format!("{}{}", user("u1", "the root session"), link("first-child")),
            );
        }
        let response = test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": target, "steps":[{"verb":"read", "view": view, "budget":1}]}),
        )
        .answer(&daemon.daemon);
        let page = crate::test_answers::read(response);
        let cursor = page.document.footer.next.expect(case).request;
        match case {
            "rewritten session" | "rewritten session in a row" => replace(
                &daemon,
                user("u1", "the question was rewritten after its first page"),
            ),
            "removed row" => replace(&daemon, user("u1", "short")),
            "changed links" => replace(
                &daemon,
                format!("{}{}", user("u1", "the root session"), link("second-child")),
            ),
            _ => unreachable!(),
        }
        let response = test_daemon::Call::from_request(&cursor).answer(&daemon.daemon);
        let diagnostic = crate::print::failure(&response, false);
        let failure = crate::test_answers::refusal(response);
        assert_eq!(
            failure.code.as_deref(),
            Some("stale_cursor"),
            "{case}: {failure:?}"
        );
        // A single runnable line should restart the same read, including
        // its format and budget, even for a query with spaces.
        let lines: Vec<_> = diagnostic
            .lines()
            .filter_map(|line| line.strip_prefix("polylogue: did you mean: "))
            .collect();
        let [command] = lines.as_slice() else {
            panic!("{diagnostic}")
        };
        let Some(Suggestion::Request(repeated)) = failure.suggestion() else {
            panic!("{case}: {failure:?}")
        };
        assert_eq!(repeated.operation, cursor.operation, "{case}");
        assert_ne!(repeated.request_id, cursor.request_id);
        let shown = crate::cli::line::tests::round_trip(command, repeated);
        let expected = crate::protocol::line::Rows {
            selection: Some(target.into()),
            steps: vec![crate::protocol::verbs::Step::Read(Box::new(
                crate::protocol::steps::ReadStep {
                    options: polylogue_model::read::ReadOptions {
                        view,
                        ..Default::default()
                    },
                    format: Some("json".into()),
                    budget: polylogue_model::read::ReadBudget::Tokens(1),
                    ..Default::default()
                },
            ))],
            ..Default::default()
        };
        let actual: crate::protocol::line::Rows =
            serde_json::from_value(repeated.arguments.clone()).unwrap();
        assert_eq!(actual, expected, "{case}");
        assert_eq!(repeated.cursor, None, "{case}");
        let restarted = test_daemon::Call::from_request(&shown).answer(&daemon.daemon);
        assert!(restarted.value().is_some(), "{case}: {restarted:?}");
        if case == "removed row" {
            let restarted = crate::test_answers::read(restarted);
            assert_eq!(restarted.document.items, []);
        }
    }
}
