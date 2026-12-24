//! Rows dealt to arms, and what the outline says of them.
use super::*;

const ASSIGNED: &str = "2030-01-01T00:00:00Z";

/// A trial of six tasks, each a question of the study.
fn trial() -> TestDaemon {
    let d = test_daemon::start_over_morrow(&|_| {});
    note(
        &d,
        "ask",
        "study:morrow/trial",
        json!({"text":"Does the history help?","as":"study"}),
    );
    for n in 0..6 {
        note(
            &d,
            &format!("task-{n}"),
            "study:morrow/trial",
            json!({"text":format!("Task {n}"),"as":"question"}),
        );
    }
    for (name, kind) in [("trial/session", "ref"), ("trial/landed", "bool")] {
        let step = json!({"verb":"field","name":name,"instruction":"What came of the task?",
                          "type":kind,"on":["annotations"]});
        let asked = Call::new("rows", json!({ "steps": [step] })).id(name);
        crate::test_answers::line(asked.answer(&d.daemon));
    }
    d
}

const TASKS: &str = "annotations where scope:study:morrow/trial kind:question";

#[track_caller]
fn deal(d: &TestDaemon, id: &str, at: &str, step: Value) -> Value {
    let answer = Call::new(
        "rows",
        json!({"selection":TASKS,"fields":["id","kind"],"steps":[step],"all":true}),
    )
    .id(id)
    .at(at.parse::<jiff::Timestamp>().unwrap().into())
    .answer(&d.daemon);
    crate::test_answers::line(answer)["reply"]["steps"][0]["outcome"].clone()
}

#[track_caller]
fn kept(outcome: &Value) -> String {
    outcome["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap_or_else(|| panic!("{outcome}"))
        .to_owned()
}

fn arms(d: &TestDaemon, result: &str) -> Vec<(String, String)> {
    let mut arms: Vec<_> = rows(d, result, &["id", "arm"])
        .iter()
        .map(|row| {
            let text = |name: &str| row[name].as_str().unwrap().to_owned();
            (text("id"), text("arm"))
        })
        .collect();
    arms.sort();
    arms
}

#[test]
fn an_experiment_reports_its_arms_its_order_and_what_is_not_known() {
    let d = trial();
    let step = json!({"verb":"save","name":"trial-arms","arms":["brief","history"],"seed":7,"within":"kind"});
    let result = kept(&deal(&d, "deal", ASSIGNED, step));
    note(
        &d,
        "run",
        "study:morrow/trial",
        json!({"text":"Do the tasks","as":"run","population":result,
               "fields":["trial/session","trial/landed"]}),
    );
    let outline = |id: &str| shown(&d, id, "study:morrow/trial", "read");
    let nothing = outline("nothing");
    for said in [
        "experiment: rows were dealt to arms",
        "dealt to brief, history by seed 7 within kind: brief 3, history 3",
        "assigned before the work began 0, after 0, order unknown 6",
    ] {
        assert!(nothing.contains(said), "{said}: {nothing}");
    }

    // As a sheet names them.
    let tasks: Vec<String> = rows(&d, &format!("{result} | where arm:brief"), &["id"])
        .iter()
        .map(|row| {
            let id = row["id"].as_str().unwrap();
            format!("annotation:{id}@{id}")
        })
        .collect();
    assert_eq!(tasks.len(), 3);
    let session = rows(&d, "sessions | sort by started | limit 1", &["id"])[0]["id"].clone();
    let session = format!("session:{}", session.as_str().unwrap());
    for (n, answer) in [
        format!("trial/session={session}"),
        "trial/landed=yes".into(),
    ]
    .into_iter()
    .enumerate()
    {
        let set = act(
            &d,
            &format!("set-{n}"),
            &tasks[0],
            json!({"verb":"set","answer":answer}),
        );
        assert_eq!(set["status"], "done", "{set}");
    }
    let set = act(
        &d,
        "set-no",
        &tasks[1],
        json!({"verb":"set","answer":"trial/landed=no"}),
    );
    assert_eq!(set["status"], "done", "{set}");
    let some = outline("some");
    for said in [
        // The fixture's sessions are older than the assignment.
        "assigned before the work began 0, after 1, order unknown 5",
        "trial/landed=true: brief 1 to 2 of 3 (33 to 67%), history 0 to 3 of 3 (0 to 100%)",
    ] {
        assert!(some.contains(said), "{said}: {some}");
    }

    let early = json!({"verb":"save","arms":["brief","history"],"seed":7,"within":"kind"});
    let early = kept(&deal(&d, "early", "2020-01-01T00:00:00Z", early));
    assert_eq!(
        arms(&d, &early),
        arms(&d, &result),
        "the seed deals the same arms again"
    );
    note(
        &d,
        "run-early",
        "study:morrow/trial",
        json!({"text":"Do the tasks","as":"run","population":early,"fields":["trial/session"]}),
    );
    let both = outline("both");
    assert!(
        both.contains("assigned before the work began 1, after 0, order unknown 5"),
        "{both}"
    );

    let edited = act(
        &d,
        "word-anew",
        &tasks[0],
        json!({"verb":"edit","text":"The same task in other words"}),
    );
    assert_eq!(edited["status"], "done", "{edited}");
    let landed = rows(&d, &format!("{TASKS} trial/landed:true"), &["id"]);
    assert_eq!(
        landed.len(),
        1,
        "an answer stays with a record that is worded anew"
    );
}

#[test]
fn rows_nobody_dealt_are_only_observed() {
    let d = trial();
    let result = kept(&deal(&d, "keep", ASSIGNED, json!({"verb":"save"})));
    note(
        &d,
        "run",
        "study:morrow/trial",
        json!({"text":"Do the tasks","as":"run","population":result,"fields":["trial/landed"]}),
    );
    let outline = shown(&d, "read", "study:morrow/trial", "read");
    assert!(
        outline.contains("observational: no rows were dealt to arms"),
        "{outline}"
    );
    let brief = shown(&d, "brief", "study:morrow/trial", "brief");
    assert!(brief.contains("Design: observational"), "{brief}");
}

#[test]
fn a_blind_judge_is_not_told_the_arms() {
    let d = trial();
    let step = json!({"verb":"save","arms":["alder","birch"]});
    let answer = Call::new(
        "rows",
        json!({"selection":"sessions | sort by id | limit 2","steps":[step],"all":true}),
    )
    .id("deal")
    .answer(&d.daemon);
    let result = kept(&crate::test_answers::line(answer)["reply"]["steps"][0]["outcome"]);
    let dealt = rows(&d, &result, &["arm"]);
    assert_eq!(dealt.len(), 2);
    assert_ne!(dealt[0]["arm"], dealt[1]["arm"]);
    let compare = json!({"verb":"read","view":"compare","blind":true,"seed":3});
    let blind = shown(&d, "blind", &result, compare);
    for arm in ["alder", "birch"] {
        assert!(!blind.contains(arm), "{blind}");
    }
}

#[test]
fn arms_need_rows_two_names_and_a_kept_block() {
    let d = trial();
    for (id, step, said) in [
        (
            "one",
            json!({"verb":"save","arms":["brief"]}),
            "two or more",
        ),
        (
            "same",
            json!({"verb":"save","arms":["brief","brief"]}),
            "two or more",
        ),
        ("seed", json!({"verb":"save","seed":7}), "--arms A,B"),
        (
            "block",
            json!({"verb":"save","arms":["a","b"],"within":"size"}),
            "--fields id,size",
        ),
    ] {
        let refused = deal(&d, id, ASSIGNED, step);
        assert_eq!(refused["status"], "failed", "{refused}");
        assert!(refused.to_string().contains(said), "{refused}");
    }
}
