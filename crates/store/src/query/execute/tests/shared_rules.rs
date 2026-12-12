use super::*;
use crate::fixture::writer::event;
use polylogue_model::{MessageId, Usage, live};

/// A hook event of `session` (a full ID) at `at` ms from the harness
/// process `test-boot`/1, with the hook's `data` besides.
fn hook(session: &str, kind: &str, at: i64, mut data: serde_json::Value) -> polylogue_model::Event {
    let object = data.as_object_mut().unwrap();
    object.insert("boot_id".into(), "test-boot".into());
    object.insert("harness_pid".into(), 1.into());
    object.insert("harness_start".into(), 1.into());
    let mut line = event(session, &format!("{}{kind}", live::HOOK_PREFIX), at, None);
    line.data = data;
    line
}

#[test]
fn an_idle_live_root_is_running_in_every_live_read() {
    let mut f = WriterArchive::new();
    let now = options().clock.now.as_millisecond();
    let at = now - 2 * live::STALE_FOR_MS;
    // A structured edit, then the turn's stop, both from a live harness
    // process: the root is alive and idle long after its last event.
    f.events.push(hook(
        "test:idle",
        "post_tool_use",
        at - 1,
        serde_json::json!({"tool_name": "Edit", "tool_input": {"file_path": "src/main.rs"}}),
    ));
    f.events
        .push(hook("test:idle", "stop", at, serde_json::json!({})));
    let mut session = Session::new(SessionId::parse("test:idle").unwrap(), SessionKind::Main);
    session.offer_cwd("/a/b");
    f.write_session(session, vec![prompt("test:idle", "test:idle-prompt", at)]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let candidates = r.running_candidates(now).unwrap();
    assert_eq!(candidates.at(now)[0].state, live::LiveState::Idle);
    assert_eq!(candidates.roots()[0].session, "test:idle");
    let peers = r.live_under(&["/a".into()], None, now).unwrap();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].state, live::LiveState::Idle);
    assert_eq!(peers[0].session.session.id.to_string(), "test:idle");
    assert_eq!(candidates.edited_files(now)[0].files, ["src/main.rs"]);
    assert!(candidates.untils(now).is_empty());
    assert_eq!(
        group_rows(&r, "sessions where running:true | count")[0]["count"],
        1
    );
}

/// A response of `codex:cost` after `parent`, by `model`, with `input` and
/// `output` tokens.
fn response(id: &str, parent: &str, model: &str, input: u64, output: u64) -> Message {
    let mut m = message_in("codex:cost", id, Role::Assistant, 1_000, vec![]);
    m.parent = Some(MessageId::parse(parent).unwrap());
    m.model = Some(model.into());
    m.usage = Usage {
        input: Some(input),
        output: Some(output),
        ..Usage::default()
    };
    m
}

#[test]
fn a_one_turn_session_costs_what_its_turn_costs() {
    // The built-in price of this model: 250 nano-USD an input token, 1 250
    // an output token.
    const PRICED: &str = "claude-3-haiku-20240307";
    let session = || Session::new(SessionId::parse("codex:cost").unwrap(), SessionKind::Main);
    let mut f = WriterArchive::new();
    // One turn: a priced answer, an answer of a model no price is known for,
    // and a priced answer on a branch the active leaf does not reach.
    f.events.push(event(
        "codex:cost",
        "active_leaf",
        1_000,
        Some("codex:unpriced"),
    ));
    f.write_session(
        session(),
        vec![
            prompt("codex:cost", "codex:prompt", 1_000),
            response("codex:priced", "codex:prompt", PRICED, 3, 5),
            response("codex:other-branch", "codex:prompt", PRICED, 5, 1),
            response("codex:unpriced", "codex:priced", "synthetic-unpriced", 1, 9),
        ],
    );
    {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        let mut opts = options();
        opts.origins.push("codex".into());
        opts.fields = ["cost", "cost_complete", "input_tokens", "output_tokens"]
            .map(str::to_owned)
            .to_vec();
        let rows = |text| {
            r.query_page(&crate::query::compile(text, &opts).unwrap(), None)
                .unwrap()
                .rows
        };
        let session = rows("sessions");
        let turn = rows("turns");
        // 7 000 for the priced answer and 2 500 for the branch's.
        assert_eq!(turn[0]["cost"], 9_500);
        assert_eq!(turn[0]["cost_complete"], 0);
        assert_eq!(turn[0]["cost"], session[0]["cost"]);
        assert_eq!(turn[0]["cost_complete"], session[0]["cost_complete"]);
        let mut turn_options = opts.clone();
        turn_options.fields = vec!["answer".into()];
        let answers = r
            .query_page(
                &crate::query::compile("turns", &turn_options).unwrap(),
                None,
            )
            .unwrap();
        assert_eq!(answers.rows[0]["answer"], "codex:unpriced");
        assert_eq!(
            group_rows(&r, "turns | agg sum(cost)")[0]["partial_cost"],
            1
        );

        for (column, expected) in [("input_tokens", 9), ("output_tokens", 15)] {
            assert_eq!(turn[0][column], expected);
            assert_eq!(turn[0][column], session[0][column]);
        }
    }
    // A second turn on the active path, answered at a known price.
    f.events.push(event(
        "codex:cost",
        "active_leaf",
        2_000,
        Some("codex:priced-two"),
    ));
    let mut prompt_two = prompt("codex:cost", "codex:prompt-two", 2_000);
    prompt_two.parent = Some(MessageId::parse("codex:unpriced").unwrap());
    let mut priced_two = response("codex:priced-two", "codex:prompt-two", PRICED, 4, 0);
    priced_two.at = polylogue_model::Timestamp::from_unix_ms(2_000);
    f.write_session(session(), vec![prompt_two, priced_two]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let mut opts = options();
    opts.origins.push("codex".into());
    opts.page_size = Some(20);
    opts.fields = vec!["cost".into(), "cost_complete".into()];
    let rows = r
        .query_page(
            &crate::query::compile("turns | sort by id", &opts).unwrap(),
            None,
        )
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["cost"], 9_500);
    assert_eq!(rows[0]["cost_complete"], 0);
    assert_eq!(rows[1]["cost"], 1_000);
    assert_eq!(rows[1]["cost_complete"], 1);
}

#[test]
fn a_resume_row_always_names_its_reason() {
    let mut command = prompt("test:slash", "test:command", 1_000);
    command.prompt_kind = Some(polylogue_model::PromptKind::Command);
    command.blocks = vec![Block::Text {
        text: "/clear".into(),
    }];
    let f = archive_of(vec![("test:slash", vec![command])]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    assert!(
        !r.open_items("test:slash")
            .unwrap()
            .unwrap()
            .unanswered_prompt
    );
    assert!(
        !r.session_summary(&polylogue_model::SessionId::parse("test:slash").unwrap())
            .unwrap()
            .unwrap()
            .unanswered_prompt
    );
    assert_eq!(
        group_rows(&r, "sessions where ends_open:true | count")[0]["count"],
        0
    );
}

#[test]
fn path_under_agrees_in_every_read() {
    use crate::fixture::writer::{WriterArchive, prose, sid};
    use polylogue_model::{RepoLookup, Session, SessionKind};
    let mut w = WriterArchive::new();
    for (path, root) in [("/", "root"), ("/a/b/", "nested")] {
        w.repo_lookups.push(RepoLookup {
            path: path.into(),
            remote: None,
            root_commits: vec![root.into()],
        });
    }
    for (n, path) in ["/", "/a/b", "/a/b/", "/a/b/c", "/a/bc"].iter().enumerate() {
        let id = format!("path{n}");
        let mut session = Session::new(sid(&id), SessionKind::Main);
        session.offer_cwd(path);
        w.write_session(session, prose(&id, 1, 1000, "synthetic prompt"));
    }
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    for (directory, expected) in [
        ("/", vec![0, 1, 2, 3, 4]),
        ("/a/b", vec![1, 2, 3]),
        ("/a/b/", vec![1, 2, 3]),
    ] {
        let mut opts = options();
        opts.fields = vec!["id".into()];
        opts.page_size = Some(20);
        let page = r
            .query_page(
                &crate::query::compile(
                    &format!("sessions where cwd:{directory} | sort by id"),
                    &opts,
                )
                .unwrap(),
                None,
            )
            .unwrap();
        let wanted: Vec<_> = expected
            .iter()
            .map(|n| sid(&format!("path{n}")).to_string())
            .collect();
        assert_eq!(
            page.rows
                .iter()
                .map(|row| row["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>(),
            wanted
        );
        let mut scoped: Vec<_> = r
            .sessions_under(&[directory.into()], None, None)
            .unwrap()
            .iter()
            .map(|s| s.session.id.to_string())
            .collect();
        scoped.sort();
        assert_eq!(scoped, wanted);
        for n in 0..5 {
            let path = ["/", "/a/b", "/a/b/", "/a/b/c", "/a/bc"][n];
            let under: bool = r
                .conn()
                .unwrap()
                .query_row(
                    "SELECT pl_query_under(?1,?2)",
                    rusqlite::params![path, directory],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(under, expected.contains(&n));
        }
    }
    assert_eq!(
        w.rows("SELECT repo_root FROM session ORDER BY id"),
        ["root", "nested", "nested", "nested", "root"]
            .map(|root| serde_json::json!({"repo_root":root}))
    );
    use crate::measure::{Access, Grain, Page, Paging};
    let mut opts = options();
    opts.fields.clear();
    let program = crate::query::compile("sessions | measure facets:repositories", &opts).unwrap();
    let page = Page::default();
    let counts: Vec<(String, i64)> = r
        .with_measure(
            &program,
            Grain::Sessions,
            Access::Page(Paging::Facets),
            page,
            |scope| Paging::Facets.project(&r, scope, page, "repositories"),
        )
        .unwrap()
        .rows
        .into_iter()
        .map(|row| {
            (
                row["value"].as_str().unwrap().to_owned(),
                row["selected_count"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(counts, [("nested".into(), 3), ("root".into(), 2)]);
}

#[test]
fn session_measurement_windows_round_as_the_session_conditions_do() {
    let mut opts = options();
    opts.fields.clear();
    let program = crate::query::compile(
        "sessions where since:2026-10-29T12:00:00.0002Z until:2026-10-29T12:00:00.0012Z | measure usage",
        &opts,
    )
    .unwrap();
    let measure = program.measure.unwrap();
    let start = "2026-10-29T12:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    // A stored millisecond `t` is at or after a bound exactly when `t` is at
    // or after the bound's ceiling, for both the condition and the window.
    assert_eq!(
        (measure.since, measure.until),
        (Some(start + 1), Some(start + 2))
    );
}
