//! A study as its writers use it: every record goes in through the line,
//! and the outline and the brief come back out of it.
use crate::test_daemon::{self, Call, TestDaemon};
use serde_json::{Value, json};

mod experiments;

fn act(d: &TestDaemon, id: &str, selection: &str, step: Value) -> Value {
    let answer = Call::new("rows", json!({"selection": selection, "steps": [step]}))
        .id(id)
        .answer(&d.daemon);
    let line = crate::test_answers::line(answer);
    line["reply"]["steps"][0]["outcome"].clone()
}

#[track_caller]
fn note(d: &TestDaemon, id: &str, selection: &str, mut step: Value) -> String {
    step["verb"] = json!("note");
    let outcome = act(d, id, selection, step);
    assert_eq!(outcome["status"], "done", "{outcome}");
    // The undo line names the revision the note wrote, as a link needs it.
    let undo = outcome["undo"][0]
        .as_str()
        .unwrap_or_else(|| panic!("{outcome}"));
    let written = undo
        .split('\'')
        .find(|word| word.starts_with("annotation:"))
        .unwrap_or_else(|| panic!("{undo}"));
    written.to_owned()
}

#[track_caller]
fn rows(d: &TestDaemon, selection: &str, fields: &[&str]) -> Vec<Value> {
    let answer =
        Call::new("rows", json!({"selection": selection, "fields": fields})).answer(&d.daemon);
    let value = answer
        .value()
        .cloned()
        .unwrap_or_else(|| panic!("{answer:?}"));
    value["reply"]["rows"].as_array().unwrap().clone()
}

/// The exact revisions a query lists.
#[track_caller]
fn references(d: &TestDaemon, selection: &str) -> Vec<String> {
    rows(d, selection, &["reference"])
        .iter()
        .map(|row| row["reference"].as_str().unwrap().to_owned())
        .collect()
}

/// The text a verb's reply shows, as one string.
#[track_caller]
fn shown(d: &TestDaemon, id: &str, selection: &str, step: impl Into<Value>) -> String {
    let step = match step.into() {
        Value::String(verb) => json!({"verb": verb}),
        step => step,
    };
    let outcome = act(d, id, selection, step);
    assert_eq!(outcome["status"], "done", "{outcome}");
    outcome["reply"].to_string()
}

#[track_caller]
fn standing(d: &TestDaemon, reference: &str) -> String {
    rows(
        d,
        &format!("annotations where reference:\"{reference}\""),
        &["standing"],
    )[0]["standing"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn tides() -> TestDaemon {
    let d = test_daemon::start("What moves the tide gauge?");
    note(
        &d,
        "ask",
        "study:morrow/tides",
        json!({"text":"What moves the tide gauge?","as":"study","answer_shape":"one cause with a measurement"}),
    );
    d
}

#[test]
fn a_changed_study_restarts_at_the_first_page_of_its_new_outline() {
    use crate::test_answers::{read, refusal};
    let d = tides();
    let study = "study:morrow/tides";
    let claim = |id, text: &str| note(&d, id, study, json!({"text":text,"as":"claim"}));
    claim("moon", "The moon moves it");
    let first = |id: &str| {
        read(
            Call::new(
                "rows",
                json!({
                    "selection":study, "steps":[{"verb":"read","budget":1}]
                }),
            )
            .id(id)
            .answer(&d.daemon),
        )
    };
    let next = first("before").document.footer.next.unwrap().request;
    claim("wind", "Wind also matters");
    let error = refusal(Call::from_request(&next).answer(&d.daemon));
    assert_eq!(error.code.as_deref(), Some("stale_cursor"));
    let Some(command_surface::Suggestion::Request(restart)) = error.suggestion() else {
        panic!("{error:?}")
    };
    assert_ne!(restart.request_id, next.request_id);
    assert_eq!(restart.arguments["selection"], study);
    assert!(restart.arguments["steps"][0]["cursor"].is_null());
    assert_eq!(restart.arguments["steps"][0]["budget"], 1);
    let restarted = read(Call::from_request(restart).answer(&d.daemon));
    let current = first("after");
    assert_eq!(
        restarted.document.header.figures,
        current.document.header.figures
    );
    assert_eq!(restarted.document.items, current.document.items);
}

#[test]
fn a_note_on_a_study_or_on_a_record_in_it_belongs_to_the_study() {
    let d = tides();
    let claim = note(
        &d,
        "moon",
        "study:morrow/tides",
        json!({"text":"The moon moves it","as":"claim"}),
    );
    note(
        &d,
        "wind",
        &claim,
        json!({"text":"Wind moves it as well","as":"finding"}),
    );
    note(
        &d,
        "elsewhere",
        &claim,
        json!({"text":"Kept apart","as":"finding","scope":["repo:morrow"]}),
    );
    let values: Vec<Value> = rows(
        &d,
        "annotations where scope:study:morrow/tides | sort by at asc",
        &["value"],
    )
    .into_iter()
    .map(|row| row["value"].clone())
    .collect();
    assert_eq!(values.len(), 2, "{values:?}");
}

#[test]
fn a_refuted_claim_shows_on_everything_built_on_it() {
    let d = tides();
    let claim = note(
        &d,
        "moon",
        "study:morrow/tides",
        json!({"text":"The moon moves it","as":"claim"}),
    );
    let built = note(
        &d,
        "table",
        &claim,
        json!({"text":"So a moon table predicts it","as":"finding","derived_from":[claim]}),
    );
    let further = note(
        &d,
        "plan",
        &built,
        json!({"text":"So the harbour can plan by it","as":"finding","derived_from":[built]}),
    );
    for record in [&claim, &built, &further] {
        assert_eq!(standing(&d, record), "stands");
    }
    let refuted = note(
        &d,
        "flat",
        &claim,
        json!({"text":"The gauge is flat at new moon","as":"finding","challenges":[claim]}),
    );
    assert_eq!(standing(&d, &claim), "challenged");
    assert_eq!(standing(&d, &built), "undermined");
    assert_eq!(standing(&d, &further), "undermined");
    assert_eq!(standing(&d, &refuted), "stands");
    let on = references(
        &d,
        &format!("annotations where rests_on:\"{claim}\" | sort by at asc"),
    );
    assert_eq!(on, [built.clone(), further.clone()]);
    let basis = references(
        &d,
        &format!("annotations where basis_of:\"{further}\" | sort by at asc"),
    );
    assert_eq!(basis, [claim.clone(), built.clone()]);
    // Withdrawing the refutation lifts the mark everywhere at once.
    assert_eq!(
        act(&d, "undo", &refuted, json!({"verb":"withdraw"}))["status"],
        "done"
    );
    for record in [&claim, &built, &further] {
        assert_eq!(standing(&d, record), "stands");
    }
}

#[test]
fn the_outline_and_the_brief_carry_the_question_answers_and_open_questions() {
    let d = tides();
    let open = note(
        &d,
        "why",
        "study:morrow/tides",
        json!({"text":"Does wind matter?","as":"question"}),
    );
    let settled = note(
        &d,
        "when",
        "study:morrow/tides",
        json!({"text":"Is the gauge calibrated?","as":"question"}),
    );
    note(
        &d,
        "yes",
        &settled,
        json!({"text":"Checked against the harbour mark","as":"finding","replies_to":[settled]}),
    );
    note(
        &d,
        "answer",
        "study:morrow/tides",
        json!({"text":"The moon, by two metres","as":"finding","replies_to":["study:morrow/tides"]}),
    );
    for verb in ["read", "brief"] {
        let text = shown(&d, &format!("show-{verb}"), "study:morrow/tides", verb);
        let at = |needle: &str| {
            text.find(needle)
                .unwrap_or_else(|| panic!("{verb} lacks {needle:?}: {text}"))
        };
        assert!(at("What moves the tide gauge?") < at("The moon, by two metres"));
        assert!(at("The moon, by two metres") < at("Does wind matter?"));
        assert!(at("Does wind matter?") < at("Is the gauge calibrated?"));
        assert!(at("Is the gauge calibrated?") < at("Checked against the harbour mark"));
        at("one cause with a measurement");
    }
    let listed = references(&d, "annotations where scope:study:morrow/tides open:true");
    assert_eq!(listed, [open]);
}

#[test]
fn a_record_cannot_belong_to_a_study_nobody_started() {
    let d = tides();
    let outcome = act(
        &d,
        "lost",
        "study:morrow/tides",
        json!({"verb":"note","text":"x","as":"claim","scope":["study:morrow/tide"]}),
    );
    assert_eq!(outcome["status"], "failed", "{outcome}");
    assert!(rows(&d, "annotations where kind:claim", &["id"]).is_empty());
}

#[test]
fn wording_a_question_anew_keeps_the_study_and_what_an_answer_is() {
    let d = tides();
    note(
        &d,
        "moon",
        "study:morrow/tides",
        json!({"text":"The moon moves it","as":"claim"}),
    );
    note(
        &d,
        "again",
        "study:morrow/tides",
        json!({"text":"What moves the gauge at Morrow?","as":"study"}),
    );
    let text = shown(&d, "show", "study:morrow/tides", "read");
    assert!(text.contains("What moves the gauge at Morrow?"), "{text}");
    assert!(text.contains("one cause with a measurement"), "{text}");
    assert!(text.contains("The moon moves it"), "{text}");
}

#[test]
fn a_half_finished_run_shows_how_far_its_rows_are_answered() {
    let d = test_daemon::start_over_morrow(&|_| {});
    note(
        &d,
        "ask",
        "study:morrow/tides",
        json!({"text":"What moves the tide gauge?","as":"study"}),
    );
    let asked = Call::new(
        "rows",
        json!({"steps":[{"verb":"field","name":"gauge/read","instruction":"Was the gauge read?",
                         "type":"bool","on":["sessions"]}]}),
    )
    .id("define")
    .answer(&d.daemon);
    crate::test_answers::line(asked);
    let sessions: Vec<String> = rows(&d, "sessions | sort by id", &["id"])
        .iter()
        .map(|row| format!("session:{}", row["id"].as_str().unwrap()))
        .collect();
    assert!(sessions.len() >= 2, "{sessions:?}");
    let kept = Call::new(
        "rows",
        json!({"selection":"sessions","steps":[{"verb":"save"}],"all":true}),
    )
    .id("keep")
    .answer(&d.daemon);
    let kept = crate::test_answers::line(kept)["reply"]["steps"][0]["outcome"].clone();
    let population = kept["reply"]["reply"]["saved_rows"]["result"]
        .as_str()
        .unwrap_or_else(|| panic!("{kept}"))
        .to_owned();

    let refused = act(
        &d,
        "no-rows",
        "study:morrow/tides",
        json!({"verb":"note","text":"Read them all","as":"run","fields":["gauge/read"]}),
    );
    assert!(refused.to_string().contains("--population"), "{refused}");
    note(
        &d,
        "open",
        "study:morrow/tides",
        json!({"text":"Read them all","as":"run","population":population,"fields":["gauge/read"]}),
    );
    let outline = shown(&d, "before", "study:morrow/tides", "read");
    let none = format!("gauge/read: 0 of {} answered", sessions.len());
    assert!(outline.contains(&none), "{outline}");

    let sheet = shown(
        &d,
        "sheet",
        &population,
        json!({"verb":"sheet","fields":["gauge/read"]}),
    );
    assert!(
        sheet.contains(&format!("\"left\":{}", sessions.len())),
        "{sheet}"
    );

    let answered = act(
        &d,
        "answer",
        &sessions[0],
        json!({"verb":"set","answer":"gauge/read=yes"}),
    );
    assert_eq!(answered["status"], "done", "{answered}");
    let outline = shown(&d, "after", "study:morrow/tides", "read");
    let one = format!("gauge/read: 1 of {} answered · 1 by ", sessions.len());
    assert!(outline.contains(&one), "{outline}");
    let brief = shown(&d, "brief", "study:morrow/tides", "brief");
    assert!(brief.contains(&one), "{brief}");
}

#[test]
fn an_imported_line_of_a_study_is_about_the_study() {
    let d = test_daemon::start("first prompt");
    note(
        &d,
        "ask",
        "study:morrow/tides",
        json!({"text":"What moves the tide gauge?","as":"study"}),
    );
    let line = json!({"kind":"claim","value":"The moon moves it",
                      "links":[{"role":"scope","reference":"study:morrow/tides"}]});
    let answer = Call::new(
        "rows",
        json!({"steps":[{"verb":"import-lines","lines":line.to_string()}]}),
    )
    .id("import")
    .answer(&d.daemon);
    let outcome = crate::test_answers::line(answer)["reply"]["steps"][0]["outcome"].clone();
    assert_eq!(
        outcome["reply"]["reply"]["accepted"],
        json!([1]),
        "{outcome}"
    );
    let kept = references(&d, "annotations where scope:study:morrow/tides open:false");
    assert_eq!(kept, ["annotation:import-1@import-1"], "{kept:?}");
}

#[test]
fn a_report_over_sessions_cites_the_exact_results_it_rests_on() {
    let d = test_daemon::start_over_morrow(&|_| {});
    note(
        &d,
        "ask",
        "study:morrow/work",
        json!({"text":"What failed on the way?","as":"study"}),
    );
    let save = |id: &str, step: Value| {
        let answer = Call::new(
            "rows",
            json!({"selection":"sessions | measure outcomes","steps":[step],"all":true}),
        )
        .id(id)
        .answer(&d.daemon);
        crate::test_answers::line(answer)["reply"]["steps"][0]["outcome"].clone()
    };
    let refused = save("no-rows", json!({"verb":"save","name":"outcomes"}));
    assert!(refused.to_string().contains("--denominator"), "{refused}");
    let kept = |id: &str| {
        let saved = save(
            id,
            json!({"verb":"save","name":"outcomes","denominator":"sessions"}),
        );
        saved["reply"]["reply"]["saved_rows"]["result"]
            .as_str()
            .unwrap_or_else(|| panic!("{saved}"))
            .to_owned()
    };
    let first = kept("first");
    let finding = json!({"text":"Few calls failed","as":"finding","replies_to":["study:morrow/work"],
                         "evidence":["result:outcomes"]});
    note(&d, "answer", "study:morrow/work", finding);
    let named = "annotations where kind:finding links_to:result:outcomes";
    assert_eq!(references(&d, named).len(), 1);
    // Another result takes the name; the finding keeps the one it used.
    let second = kept("second");
    assert_ne!(first, second);
    assert!(references(&d, named).is_empty());
    let outline = shown(&d, "read", "study:morrow/work", "read");
    assert!(outline.contains(&format!("rests on {first}")), "{outline}");
    assert!(!outline.contains("proposed"), "{outline}");

    let unknown = act(
        &d,
        "unknown",
        "study:morrow/work",
        json!({"verb":"note","text":"From nowhere","as":"finding","evidence":["result:nothing"]}),
    );
    assert!(
        unknown
            .to_string()
            .contains("no saved result named nothing"),
        "{unknown}"
    );
}

#[test]
fn an_outline_pages_in_written_order_while_other_records_are_written() {
    let d = tides();
    let lines: Vec<String> = (1..=30)
        .map(|n| {
            json!({"kind":"finding","value":format!("Reading {n:02} {}", "of the gauge ".repeat(40)),
                   "links":[{"role":"about","reference":"study:morrow/tides"},{"role":"scope","reference":"study:morrow/tides"}]})
            .to_string()
        })
        .collect();
    let written = Call::new(
        "rows",
        json!({"steps":[{"verb":"import-lines","lines":lines.join("\n")}]}),
    )
    .id("many")
    .answer(&d.daemon);
    crate::test_answers::line(written);
    let mut text = String::new();
    let mut step = json!({"verb":"read","budget":1500});
    let mut pages = 0;
    loop {
        let outcome = act(&d, &format!("page-{pages}"), "study:morrow/tides", step);
        assert_eq!(outcome["status"], "done", "{outcome}");
        text.push_str(&outcome["reply"].to_string());
        pages += 1;
        note(
            &d,
            &format!("other-{pages}"),
            "study:morrow/tides",
            json!({"text":"Not of the study","as":"finding","scope":["repo:morrow"]}),
        );
        let next =
            &outcome["reply"]["reply"]["document"]["footer"]["next"]["arguments"]["steps"][0];
        if next.is_null() {
            break;
        }
        step = next.clone();
    }
    assert!(pages > 1, "{text}");
    let at: Vec<usize> = (1..=30)
        .map(|n| {
            text.find(&format!("Reading {n:02}"))
                .unwrap_or_else(|| panic!("no reading {n} in {pages} pages"))
        })
        .collect();
    assert!(at.is_sorted(), "{at:?}");
}

#[test]
fn a_brief_names_every_record_and_keeps_the_open_questions_together() {
    let d = tides();
    let claim = note(
        &d,
        "moon",
        "study:morrow/tides",
        json!({"text":format!("The moon moves it\n\n{}", "Long reasoning. ".repeat(4000)),"as":"claim"}),
    );
    note(
        &d,
        "ask-under",
        &claim,
        json!({"text":"Does it hold in winter?","as":"question","derived_from":[claim]}),
    );
    for n in 0..180 {
        note(
            &d,
            &format!("reading-{n}"),
            "study:morrow/tides",
            json!({"text":format!("Reading {n:03}\n\n{}", "of the gauge ".repeat(20)),"as":"finding"}),
        );
    }
    let text = shown(&d, "brief", "study:morrow/tides", "brief");
    let open = text.find("Open questions:").unwrap();
    let others = text.find("Other records:").unwrap();
    let nested = text.find("Does it hold in winter?").unwrap();
    assert!(open < nested && nested < others, "{text}");
    for n in 0..180 {
        assert!(text.contains(&format!("Reading {n:03}")), "no reading {n}");
    }
}

#[test]
fn a_sheet_asks_about_orders_and_about_a_kept_sample_of_them() {
    let d = test_daemon::start_over_morrow(&|_| {});
    let asked = Call::new(
        "rows",
        json!({"steps":[{"verb":"field","name":"order/kind","instruction":"What kind of work was it?",
                         "type":"enum","values":["build","review"],"on":["orders"]}]}),
    )
    .id("define")
    .answer(&d.daemon);
    crate::test_answers::line(asked);
    let orders = rows(&d, "orders", &["id"]);
    assert!(!orders.is_empty());
    let kept = Call::new(
        "rows",
        json!({"selection":"orders","fields":["id","cost"],"all":true,
               "steps":[{"verb":"save","name":"sample"}]}),
    )
    .id("keep")
    .answer(&d.daemon);
    crate::test_answers::line(kept);
    let left = format!("\"left\":{}", orders.len());
    for (id, selection) in [("live", "orders"), ("kept", "result:sample")] {
        let sheet = shown(
            &d,
            id,
            selection,
            json!({"verb":"sheet","fields":["order/kind"]}),
        );
        assert!(sheet.contains(&left), "{selection}: {sheet}");
    }
    let order = format!("message:{}", orders[0]["id"].as_str().unwrap());
    let answered = act(
        &d,
        "answer",
        &order,
        json!({"verb":"set","answer":"order/kind=build"}),
    );
    assert_eq!(answered["status"], "done", "{answered}");
    let costs = rows(&d, "orders | group by order/kind | agg count()", &[]);
    assert_eq!(costs[0]["count"], json!(1), "{costs:?}");
}
