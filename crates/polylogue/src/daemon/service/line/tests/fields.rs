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
        json!({"steps":[{"verb":"fill","answers":[
            answer("s1", "yes"),
            answer("s2", "perhaps"),
            {"target":"message:claude-code:u1","field":"work/done","value":"yes"},
            {"target":"session:claude-code:s2","field":"work/other","value":"yes"},
            {"target":"session:claude-code:s2","field":"work/done"},
        ]}]}),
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
    let theirs = sheet(&d, agent("claude-code"), "theirs", json!({}));
    assert_eq!(theirs.left, 2, "each author answers for themselves");
    assert!(theirs.rows.iter().all(|row| row.answers.is_empty()));
    let shown = sheet(
        &d,
        agent("claude-code"),
        "shown",
        json!({"with_answers":true}),
    );
    let shown: Vec<_> = shown.rows.iter().flat_map(|row| &row.answers).collect();
    assert_eq!(shown.len(), 1);

    let lines = [answer("s1", "no"), answer("s2", "no")].map(|line| line.to_string());
    by(
        &d,
        agent("claude-code"),
        "fill-lines",
        json!({"steps":[{"verb":"fill","answers":lines.join("\n")}]}),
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
        json!({"steps":[{"verb":"fill","answers":[answer("s1","yes")]}]}),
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
