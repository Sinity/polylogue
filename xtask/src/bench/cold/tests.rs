use super::*;

fn workload() -> Foreground {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("questions.json");
    let questions = json!({
        "recent": "codex:recent", "cwd": "/project",
        "old": "codex:old", "citation": "block:codex:message#2",
        "search": "sessions where repo:morrow needle", "hit": "codex:hit"
    });
    fs::write(&file, questions.to_string()).unwrap();
    Foreground::load(&file).unwrap()
}

fn reply(code: i32, outcome: &str, body: Value) -> daemon::Reply {
    daemon::Reply {
        code: Some(code),
        seconds: 0.1,
        value: Some(json!({"outcome": outcome, "value": {"reply": body}})),
        error: String::new(),
    }
}

#[test]
fn first_useful_and_complete_are_observed_answers_on_the_launch_clock() {
    let workload = workload();
    let query = &workload.probes[2];
    let listing = |rows| json!({"unit":"sessions", "rows":rows, "incomplete":[], "read_position":{"index":2}});
    let hit = || listing(json!([{"id":"codex:hit"}]));
    let timings = [
        (1.0, reply(4, "error", hit())),
        (2.0, reply(1, "empty", listing(json!([])))),
        (
            3.0,
            reply(
                0,
                "ok",
                listing(json!([{"id":"codex:other"},{"id":"codex:hit"}])),
            ),
        ),
        (4.0, reply(5, "degraded", hit())),
        (8.0, reply(0, "ok", hit())),
    ]
    .map(|(at, reply)| {
        let answer = query.judge(&reply, at);
        let mut timing = ReadTiming::from_reply(query.class, reply);
        timing.observation = Some(answer);
        timing
    });
    let mut figures = Figures::default();
    let attempts = workload.figures(&mut figures, &timings, 4);
    assert_eq!(
        figures.get("foreground.search.first_useful_seconds"),
        Some(4.0)
    );
    assert_eq!(
        figures.get("foreground.search.first_complete_seconds"),
        Some(8.0)
    );
    assert_eq!(figures.get("foreground.list.first_useful_seconds"), None);
    assert_eq!(attempts[0]["failure"]["exit_code"], 4);
    assert_eq!(attempts[3]["complete"], false);
    assert_eq!(attempts[4]["final_check"], true);
}

#[test]
fn a_link_needs_a_cited_body_and_a_brief_needs_its_own_coverage() {
    let workload = workload();
    let step = |turn: usize, page: &Value| {
        let body = json!({"steps":[{"outcome":{"reply":{"reply":page}}}]});
        workload.probes[turn].judge(&reply(0, "ok", body), 1.0)
    };
    let mut page = json!({
        "snapshot":{"read_position":{"index":2},"incomplete":[]},
        "document":{"header":{"target":"session:codex:old"}, "items":[
            {"source":{"ref":"block:codex:message#2"}, "kind":{"kind":"message_header"}}
        ]}
    });
    assert!(!step(1, &page).useful);
    page["document"]["items"][0]["kind"] = json!({"kind":"text","text":"old body"});
    assert!(step(1, &page).complete);
    page["snapshot"]["missing"] = json!([{"kind":"files_not_read"}]);
    assert!(!step(1, &page).complete);
    page["document"]["items"][0]["source"]["ref"] = json!("block:codex:other#2");
    assert!(!step(1, &page).useful);

    page["document"]["header"]["target"] = json!("session:codex:recent");
    assert!(!step(4, &page).useful);
    page["document"]["items"][0]["source"] = json!({
        "ref":"block:codex:other#2","source_session":"codex:recent","block":2
    });
    assert!(step(4, &page).useful);
    assert!(!step(4, &page).complete);

    let mut brief =
        json!({"prepared":{"empty":false, "refs":["session:codex:recent"], "left_out":[]}});
    assert!(step(3, &brief).useful);
    assert!(!step(3, &brief).complete);
    brief["coverage"] = json!({"position":{"index":3}});
    assert!(step(3, &brief).complete);
    brief["prepared"]["left_out"] = json!([{"item":"recent sessions","reason":"deadline"}]);
    assert!(!step(3, &brief).complete);
}
