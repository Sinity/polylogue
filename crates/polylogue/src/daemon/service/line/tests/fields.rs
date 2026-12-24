use super::*;
use crate::{protocol::line::StepAnswer, test_answers::step};
use polylogue_model::{
    Origin,
    authorship::{Author, Authorship, Channel},
};

fn agent(origin: &str) -> Authorship {
    Authorship {
        author: Author::AgentOrigin(Origin::new(origin).unwrap()),
        via: Channel::Mcp,
    }
}

fn by(d: &TestDaemon, author: Authorship, id: &str, rows: Value) -> StepAnswer {
    step(
        Call::new("rows", rows)
            .id(id)
            .authorship(author)
            .answer(&d.daemon),
    )
}

fn define(d: &TestDaemon, id: &str, rest: Value) -> command_surface::Answer<Value> {
    let mut step = json!({"verb":"field","name":"work/done"});
    for (name, value) in rest.as_object().unwrap() {
        step[name] = value.clone();
    }
    line(d, id, json!({ "steps": [step] }))
}

fn asked(d: &TestDaemon) {
    step(define(
        d,
        "define",
        json!({"instruction":"Was the work finished?","type":"enum","values":["yes","no"],"on":["sessions"]}),
    ));
}

fn sheet(
    d: &TestDaemon,
    author: Authorship,
    id: &str,
    rest: Value,
) -> crate::protocol::line::Sheet {
    let mut step = json!({"verb":"sheet","fields":["work/done"]});
    for (name, value) in rest.as_object().unwrap() {
        step[name] = value.clone();
    }
    let answer = Call::new("rows", json!({"selection":"sessions","steps":[step]}))
        .id(id)
        .authorship(author)
        .answer(&d.daemon);
    let steps = match answer.outcome {
        command_surface::Outcome::Ok(steps) | command_surface::Outcome::Empty(steps) => steps,
        other => panic!("expected a sheet: {other:?}"),
    };
    let reply = steps["reply"]["steps"][0]["outcome"]["reply"].clone();
    let StepAnswer::Sheet(sheet) = serde_json::from_value(reply).unwrap() else {
        panic!("expected a sheet: {steps}")
    };
    *sheet
}

/// Answers as the lines `fill` takes.
fn lines(answers: Value) -> String {
    let answers = answers.as_array().unwrap().iter();
    answers.map(|answer| format!("{answer}\n")).collect()
}

fn answer(session: &str, value: &str) -> Value {
    json!({"target":format!("session:claude-code:{session}"),"field":"work/done","value":value})
}

fn ids(d: &TestDaemon, query: &str) -> Value {
    let listed = crate::test_answers::ok(line(
        d,
        query,
        json!({"selection":format!("{query} | sort by id"),"fields":["id"]}),
    ));
    listed["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].clone())
        .collect()
}

#[test]
fn two_agents_differ_and_the_operator_settles_it() {
    let d = two_sessions();
    asked(&d);
    let first = sheet(&d, agent("codex"), "sheet", json!({}));
    assert_eq!((first.left, first.selected, first.rows.len()), (2, 2, 2));
    assert_eq!(first.fields[0].instruction, "Was the work finished?");
    assert!(first.reading.is_some(), "the rows can be read");

    let StepAnswer::Annotated {
        accepted, refused, ..
    } = by(
        &d,
        agent("codex"),
        "fill",
        json!({"steps":[{"verb":"fill","lines":lines(json!([
            answer("s1", "yes"),
            answer("s2", "perhaps"),
            {"target":"message:claude-code:u1","field":"work/done","value":"yes"},
            {"target":"session:claude-code:s2","field":"work/other","value":"yes"},
            {"target":"session:claude-code:s2","field":"work/done"},
        ]))}]}),
    )
    else {
        panic!("expected answers")
    };
    assert_eq!(accepted, [1]);
    assert_eq!(
        refused.iter().map(|line| line.line).collect::<Vec<_>>(),
        [2, 3, 4, 5],
        "{refused:?}"
    );
    let rest = sheet(&d, agent("codex"), "sheet-again", json!({}));
    assert_eq!((rest.left, rest.rows.len()), (1, 1));
    assert_eq!(rest.rows[0].target, "session:claude-code:s2");

    assert_eq!(
        ids(&d, "sessions where work/done:yes"),
        json!(["claude-code:s1"])
    );
    for without in [
        "work/done.why:not_asked",
        "work/done:unknown",
        "NOT work/done:known",
        "NOT work/done.why:answered",
    ] {
        assert_eq!(
            ids(&d, &format!("sessions where {without}")),
            json!(["claude-code:s2"]),
            "{without}"
        );
    }
    let theirs = sheet(&d, agent("claude-code"), "theirs", json!({}));
    assert_eq!(theirs.left, 2, "each author answers for themselves");
    assert!(theirs.rows.iter().all(|row| row.answers.is_empty()));
    let material = serde_json::to_string(&theirs).unwrap();
    assert!(
        !material.contains("work/done=") && !material.contains("codex:"),
        "{material}"
    );
    let shown = sheet(
        &d,
        agent("claude-code"),
        "shown",
        json!({"with_answers":true}),
    );
    let shown: Vec<_> = shown.rows.iter().flat_map(|row| &row.answers).collect();
    assert_eq!(shown.len(), 1);

    by(
        &d,
        agent("claude-code"),
        "fill-lines",
        json!({"steps":[{"verb":"fill","lines":lines(json!([answer("s1", "no"), answer("s2", "no")]))}]}),
    );
    assert_eq!(
        ids(&d, "sessions where work/done.why:disagree"),
        json!(["claude-code:s1"])
    );
    assert_eq!(
        ids(&d, "sessions where work/done:unknown"),
        json!(["claude-code:s1"])
    );
    by(
        &d,
        test_daemon::operator(),
        "settle",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"set","answer":"work/done=yes"}]}),
    );
    assert_eq!(
        ids(&d, "sessions where work/done:yes"),
        json!(["claude-code:s1"])
    );
    let grouped = crate::test_answers::ok(line(
        &d,
        "grouped",
        json!({"selection":"sessions | group by work/done | count"}),
    ));
    let mut rows = grouped["reply"]["rows"].as_array().unwrap().clone();
    rows.sort_by_key(|row| row["work/done"].to_string());
    assert_eq!(
        rows,
        [
            json!({"work/done":"no","count":1}),
            json!({"work/done":"yes","count":1})
        ]
    );
}

#[test]
fn new_words_say_whether_earlier_answers_still_count() {
    let d = two_sessions();
    asked(&d);
    by(
        &d,
        agent("codex"),
        "fill",
        json!({"steps":[{"verb":"fill","lines":lines(json!([answer("s1","yes")]))}]}),
    );
    let silent = define(&d, "silent", json!({"instruction":"Is the work finished?"}));
    let refused = crate::test_answers::refusal(silent);
    assert!(refused.message.contains("meaning"), "{refused:?}");
    step(define(
        &d,
        "same",
        json!({"instruction":"Is the work finished?","meaning":"same"}),
    ));
    assert_eq!(count(&d, "sessions where work/done:yes"), 1);
    step(define(
        &d,
        "changed",
        json!({"instruction":"Is the work merged?","meaning":"changed"}),
    ));
    assert_eq!(count(&d, "sessions where work/done:yes"), 0);
    assert_eq!(
        ids(&d, "sessions where work/done.why:earlier_wording"),
        json!(["claude-code:s1"])
    );
    assert_eq!(count(&d, "annotations where kind:value"), 1);
    assert_eq!(sheet(&d, agent("codex"), "again", json!({})).left, 2);
}

#[test]
fn parts_are_disjoint_and_together_everything() {
    let d = two_sessions();
    asked(&d);
    let mut seen: Vec<String> = ["1/3", "2/3", "3/3"]
        .into_iter()
        .flat_map(|part| sheet(&d, agent("codex"), part, json!({"part":part})).rows)
        .map(|row| row.target)
        .collect();
    seen.sort();
    assert_eq!(seen, ["session:claude-code:s1", "session:claude-code:s2"]);
}

#[test]
fn a_saved_query_keeps_the_field_it_was_written_over() {
    let d = two_sessions();
    asked(&d);
    step(line(
        &d,
        "answer",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"set","answer":"work/done=yes"}]}),
    ));
    step(line(
        &d,
        "save",
        json!({"selection":"sessions where work/done:yes","steps":[{"verb":"save","name":"finished"}]}),
    ));
    assert_eq!(count(&d, "query:finished"), 1);
    step(define(
        &d,
        "more",
        json!({"values":["yes","no","partly"],"meaning":"same"}),
    ));
    assert_eq!(count(&d, "query:finished"), 1);
    step(define(
        &d,
        "retyped",
        json!({"type":"text","meaning":"changed"}),
    ));
    let refused = refusal(line(&d, "stale", json!({"selection":"query:finished"})));
    assert!(
        refused.message.contains("save the query again"),
        "{refused:?}"
    );
}

#[test]
fn the_next_page_of_a_listing_keeps_the_asked_columns() {
    let d = two_sessions();
    asked(&d);
    by(
        &d,
        agent("codex"),
        "fill",
        json!({"steps":[{"verb":"fill","lines":lines(json!([answer("s1", "yes"), answer("s2", "no")]))}]}),
    );
    // The query names no asked field: only the listing's columns do.
    let page = |cursor: Option<&str>| {
        let answer = Call::new(
            "rows",
            json!({"selection":"sessions | sort by id","fields":["id","work/done"],"page_size":1}),
        )
        .cursor(cursor)
        .answer(&d.daemon);
        crate::test_answers::ok(crate::test_answers::listing(answer))
    };
    let first = page(None);
    assert_eq!(
        first["rows"],
        json!([{"id":"claude-code:s1","work/done":"yes"}])
    );
    let second = page(first["next"].as_str());
    assert_eq!(
        second["rows"],
        json!([{"id":"claude-code:s2","work/done":"no"}])
    );
}

/// One session of one priced response, as its log holds it.
fn priced(session: &str) -> String {
    let mut record: Value = serde_json::from_str(
        polylogue_testkit::claude_assistant(&format!("{session}-reply"), session, "done").trim(),
    )
    .unwrap();
    record["message"]["model"] = json!("synthetic-price");
    record["message"]["usage"] = json!({"input_tokens": 10, "output_tokens": 2});
    format!("{record}\n")
}

fn save_costs(d: &TestDaemon, id: &str) -> String {
    let saved = &steps(
        d,
        id,
        json!({"selection":"sessions where model:synthetic-price | sort by id",
               "fields":["id","cost","work/done"],"steps":[{"verb":"save"}],"all":true}),
    )[0];
    saved["outcome"]["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap_or_else(|| panic!("{saved}"))
        .to_owned()
}

#[test]
fn two_kept_results_name_the_new_row_the_changed_answer_and_the_new_price() {
    let write = |home: &std::path::Path, session: &str| {
        let file = home.join(format!(".claude/projects/-p/{session}.jsonl"));
        std::fs::write(file, priced(session)).unwrap();
    };
    let price = |config: &mut crate::config::Config, input: u64| {
        let rows = json!({"synthetic-price": {"input": input, "output": 2}});
        config.prices = Ok(std::sync::Arc::new(
            polylogue_model::Catalog::builtin()
                .with_overrides(serde_json::from_value(rows).unwrap()),
        ));
    };
    let mut d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| ["p1", "p2"].iter().for_each(|session| write(home, session)),
        2,
        2,
    );
    d.restart_deployed(|| {}, |config| price(config, 1));
    asked(&d);
    let fill = |d: &TestDaemon, id: &str, answers: Value| {
        by(
            d,
            agent("codex"),
            id,
            json!({"steps":[{"verb":"fill","lines":lines(answers)}]}),
        )
    };
    fill(
        &d,
        "fill",
        json!([answer("p1", "yes"), answer("p2", "yes")]),
    );
    let before = save_costs(&d, "before");
    let kept = crate::test_answers::ok(line(
        &d,
        "chosen",
        json!({"selection": before, "fields": ["work/done"]}),
    ));
    assert_eq!(
        kept["reply"]["rows"],
        json!([{"work/done":"yes"}, {"work/done":"yes"}]),
        "a kept result has the columns its listing had and shows those asked for"
    );
    let same = save_costs(&d, "same");
    let compared = |d: &TestDaemon, after: &str, before: &str| {
        let answer = line(
            d,
            &format!("{after}-{before}"),
            json!({"selection": format!("{after} | diff ({before})")}),
        );
        let text = format!("{answer:?}");
        let rows: Vec<Value> = match answer.outcome {
            command_surface::Outcome::Ok(value) => {
                value["reply"]["rows"].as_array().unwrap().clone()
            }
            command_surface::Outcome::Empty(_) => Vec::new(),
            other => panic!("{other:?}"),
        };
        (rows, text)
    };
    let (rows, text) = compared(&d, &same, &before);
    assert!(rows.is_empty(), "{rows:?}");
    assert!(
        text.contains("the same prices, wordings and derivations"),
        "{text}"
    );

    // One answer changes, and nothing else.
    fill(&d, "again", json!([answer("p2", "no")]));
    let answered = save_costs(&d, "answered");
    let (rows, _) = compared(&d, &answered, &before);
    let changes = |rows: &[Value]| -> Vec<Value> {
        rows.iter()
            .map(|row| json!([row["id"], row["change"], row["changed_fields"]]))
            .collect()
    };
    assert_eq!(
        changes(&rows),
        [json!(["claude-code:p2", "changed", "work/done"])],
        "{rows:?}"
    );

    // One session is new, and the price is another.
    let home = d.home.clone();
    d.restart_deployed(|| write(&home, "p3"), |config| price(config, 3));
    d.wait_for(|status| status["store"]["messages"].as_u64() == Some(4));
    let after = save_costs(&d, "after");
    let (rows, text) = compared(&d, &after, &answered);
    assert_eq!(
        changes(&rows),
        [
            json!(["claude-code:p1", "changed", "cost"]),
            json!(["claude-code:p2", "changed", "cost"]),
            json!(["claude-code:p3", "joined", null]),
        ],
        "{rows:?}"
    );
    assert!(
        text.contains("computed under different: prices\""),
        "{text}"
    );
}

#[test]
fn kept_groups_are_compared_by_what_names_them() {
    let d = two_sessions();
    asked(&d);
    let fill = |id: &str, answers: Value| {
        by(
            &d,
            agent("codex"),
            id,
            json!({"steps":[{"verb":"fill","lines":lines(answers)}]}),
        )
    };
    let save = |id: &str| {
        let saved = &steps(
            &d,
            id,
            json!({"selection":"sessions | group by work/done | count","steps":[{"verb":"save"}],"all":true}),
        )[0];
        saved["outcome"]["reply"]["reply"]["saved_rows"]["result"]
            .as_str()
            .unwrap_or_else(|| panic!("{saved}"))
            .to_owned()
    };
    fill("fill", json!([answer("s1", "yes")]));
    let before = save("before");
    fill("more", json!([answer("s2", "yes")]));
    let after = save("after");
    let listed = crate::test_answers::ok(line(
        &d,
        "compare",
        json!({"selection": format!("{after} | diff ({before})")}),
    ));
    let changes: Vec<Value> = listed["reply"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            json!([
                row["work/done"],
                row["count"],
                row["change"],
                row["changed_fields"]
            ])
        })
        .collect();
    assert_eq!(
        changes,
        [
            json!(["yes", 2, "changed", "count"]),
            json!([null, 1, "left", null])
        ],
        "{listed}"
    );
}
