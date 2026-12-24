use super::*;
use crate::test_answers::ok;

const HASH: &str = "5f0c3a1b5f0c3a1b5f0c3a1b5f0c3a1b5f0c3a1b5f0c3a1b5f0c3a1b5f0c3a1b";

fn keep(d: &TestDaemon, id: &str, table: &str, rest: Value) -> command_surface::Answer<Value> {
    let mut step = json!({"verb":"save","name":"scores","table":table,
                          "program":format!("score.py@{HASH}")});
    for (name, value) in rest.as_object().unwrap() {
        step[name] = value.clone();
    }
    line(d, id, json!({ "steps": [step] }))
}

fn listed(d: &TestDaemon, query: &str, fields: &[&str]) -> Value {
    ok(line(d, query, json!({"selection":query,"fields":fields})))["reply"]["rows"].clone()
}

fn result(answer: command_surface::Answer<Value>) -> String {
    ok(answer)["reply"]["steps"][0]["outcome"]["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn a_table_from_outside_is_joined_selected_and_traced_to_its_program() {
    let d = two_sessions();
    let read = result(line(
        &d,
        "read",
        json!({"selection":"sessions","steps":[{"verb":"save","name":"both-sessions"}],"all":true}),
    ));
    let table = "{\"target\":\"session:claude-code:s1\",\"score\":7,\"why\":\"short\"}\n\
                 {\"target\":\"session:claude-code:s2\",\"score\":3,\"why\":null}\n";
    let kept = result(keep(
        &d,
        "keep",
        table,
        json!({"input":["result:both-sessions"]}),
    ));

    let joined = ok(line(
        &d,
        "join",
        json!({"selection":"sessions | join (result:scores) on id = id | where match.score > 5 | fields id, match.score, match.why"}),
    ))["reply"]["rows"]
        .clone();
    assert_eq!(
        joined,
        json!([{"id":"claude-code:s1","match.score":7,"match.why":"short"}])
    );
    let lowest = listed(&d, &format!("{kept} | sort by score | limit 1"), &["score"]);
    assert_eq!(lowest[0]["score"], 3);
    let population = listed(
        &d,
        &format!("sessions where in:{kept} | sort by id"),
        &["id"],
    );
    assert_eq!(
        population,
        json!([{"id":"claude-code:s1"},{"id":"claude-code:s2"}])
    );
    let other = refusal(line(
        &d,
        "unit",
        json!({"selection":format!("messages where in:{kept}")}),
    ));
    assert!(
        other.message.contains("holds sessions, not messages"),
        "{other:?}"
    );
    let origin = listed(
        &d,
        "results where program:score.py",
        &["id", "query", "program_hash", "inputs", "rows"],
    );
    assert_eq!(
        origin,
        json!([{"id":kept,"query":null,"program_hash":HASH,"inputs":read,"rows":2}])
    );
}

#[test]
fn a_table_about_no_rows_of_the_archive_is_kept_as_it_is() {
    let d = two_sessions();
    let kept = result(keep(
        &d,
        "keep",
        "{\"run\":1,\"seconds\":2.5}\n{\"run\":2,\"seconds\":1.5}\n",
        json!({}),
    ));
    let total = listed(
        &d,
        &format!("{kept} | agg sum(seconds) as seconds"),
        &["seconds"],
    );
    assert_eq!(total, json!([{"seconds":4.0,"unknown_seconds":0}]));
}

#[test]
fn a_table_says_which_line_is_wrong_and_needs_its_program() {
    let d = two_sessions();
    let mixed = keep(
        &d,
        "mixed",
        "{\"score\":1}\n{\"score\":\"one\"}\n",
        json!({}),
    );
    assert!(format!("{mixed:?}").contains("line 2"), "{mixed:?}");
    let some = keep(
        &d,
        "some",
        "{\"target\":\"session:claude-code:s1\"}\n{\"score\":2}\n",
        json!({}),
    );
    assert!(format!("{some:?}").contains("row 2: no target"), "{some:?}");
    let unnamed = keep(
        &d,
        "unnamed",
        "{\"score\":1}\n",
        json!({"program":"score.py"}),
    );
    assert!(
        format!("{unnamed:?}").contains("NAME@BLAKE3"),
        "{unnamed:?}"
    );
}
