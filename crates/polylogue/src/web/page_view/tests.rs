//! `/page/NAME` over a real daemon: a synthetic investigation of the Morrow
//! sessions, drawn in each arrangement from the same stored page.
use super::*;
use crate::test_daemon::{self, Call, TestDaemon};
use axum::body::{Body, to_bytes};
use polylogue_model::page::look::DIMENSIONS;
use serde_json::json;
use tower::ServiceExt;

struct Fixture {
    daemon: TestDaemon,
    router: Router,
}

const PAGE: &str = "/page/morrow%2Fweekdays";

fn write(daemon: &TestDaemon, mut step: Value) {
    let selection = step.as_object_mut().unwrap().remove("selection").unwrap();
    crate::test_answers::step(
        Call::new("rows", json!({"selection": selection, "steps": [step]})).answer(&daemon.daemon),
    );
}

fn served(daemon: TestDaemon) -> Fixture {
    let router = super::super::router(Arc::new(Web {
        daemon: Arc::clone(&daemon.daemon),
        key: "synthetic".into(),
        token: Some("synthetic".into()),
        port: 8765,
    }));
    Fixture { daemon, router }
}

fn investigation() -> Fixture {
    let daemon = test_daemon::start_over_morrow(&|_| {});
    // The web chat it cites is an export, which enters by import.
    let sessions = |status: &Value| status["store"]["sessions_physical"].as_u64().unwrap();
    let before = sessions(&crate::test_answers::ok(
        Call::new("status", json!({})).answer(&daemon.daemon),
    ));
    let export = polylogue_testkit::morrow_dir().join("chatgpt/export/conversations.json");
    crate::test_answers::ok(
        Call::new("import", json!({"paths": [export]}))
            .by_operator()
            .answer(&daemon.daemon),
    );
    daemon.wait_for(|status| sessions(status) == before + 1);
    let steps: Vec<Value> = serde_json::from_str(include_str!("tests/investigation.json")).unwrap();
    for step in steps {
        write(&daemon, step);
    }
    served(daemon)
}

fn get(fixture: &Fixture, path: &str) -> (StatusCode, String) {
    let request = axum::http::Request::get(path)
        .header(header::HOST, "127.0.0.1:8765")
        .header(header::ACCEPT, "text/html")
        .header(header::COOKIE, "polylogue_synthetic=synthetic")
        .body(Body::empty())
        .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let response = fixture.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    })
}

fn shown(fixture: &Fixture, query: &str) -> String {
    let (status, body) = get(fixture, &format!("{PAGE}{query}"));
    assert_eq!(status, StatusCode::OK, "{query}: {body}");
    assert_eq!(body.matches("role=\"alert\"").count(), 0, "{query}: {body}");
    body
}

/// The values of one attribute, in document order.
fn values(html: &str, attribute: &str) -> Vec<String> {
    html.split(&format!(" {attribute}=\""))
        .skip(1)
        .map(|rest| rest.split_once('"').unwrap().0.replace("&amp;", "&"))
        .collect()
}

/// The page's slots that are not headings, as the ordinary read lists them.
fn statements(fixture: &Fixture) -> Vec<String> {
    use polylogue_model::read::SlotContent;
    let page = crate::test_answers::read(
        Call::new(
            "rows",
            json!({"selection": "page:morrow/weekdays", "steps": [{"verb": "read", "budget": null}]}),
        )
        .answer(&fixture.daemon.daemon),
    );
    page.document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Slot { slot } if !matches!(slot.shows, SlotContent::Heading { .. }) => {
                Some(slot.slot.strip_prefix("annotation:").unwrap().to_owned())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn every_arrangement_draws_every_statement_and_keeps_the_selection() {
    let fixture = investigation();
    let statements = statements(&fixture);
    assert_eq!(statements.len(), 6);
    let chosen = &statements[3];
    for arrange in ["themes", "timeline", "split"] {
        let html = shown(&fixture, &format!("?arrange={arrange}&selected={chosen}"));
        let mut ids = values(&html, "id");
        for statement in &statements {
            let drawn = ids.iter().filter(|id| *id == statement).count();
            assert_eq!(drawn, 1, "{statement} in {arrange}");
        }
        ids.sort();
        let count = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), count, "an ID is used twice in {arrange}");
        // The selection is marked, and every way to another look keeps it.
        let marked: Vec<&str> = html
            .split("data-statement=\"")
            .skip(1)
            .filter(|rest| {
                rest.split_once('>')
                    .unwrap()
                    .0
                    .contains("aria-current=\"true\"")
            })
            .map(|rest| rest.split_once('"').unwrap().0)
            .collect();
        assert_eq!(marked, [chosen], "{arrange}");
        let looks: Vec<String> = values(&html, "href")
            .into_iter()
            .filter(|href| href.starts_with(PAGE))
            .collect();
        assert!(looks.len() > DIMENSIONS.len(), "{arrange}: {looks:?}");
        for arrangement in ["timeline", "split"] {
            let there = looks
                .iter()
                .find(|href| {
                    href.contains(&format!("arrange={arrangement}"))
                        && href.ends_with(&format!("#{chosen}"))
                })
                .unwrap_or_else(|| panic!("{arrange} to {arrangement}: {looks:?}"));
            let (status, _) = get(&fixture, there.split_once('#').unwrap().0);
            assert_eq!(status, StatusCode::OK, "{there}");
        }
    }
}

#[test]
fn the_timeline_orders_by_when_the_cited_words_were_written() {
    let fixture = investigation();
    let statements = statements(&fixture);
    let html = shown(&fixture, "?arrange=timeline");
    let place = |id: &str| html.find(&format!(" id=\"{id}\"")).unwrap();
    // chrono on 2 October, the refusal rule on the 4th, the bug on the 5th,
    // strict mode on the 6th; the question rests on nothing.
    let [bug, strict, asked, chrono, refusal, question] =
        <[String; 6]>::try_from(statements).unwrap();
    let order = [&chrono, &refusal, &bug, &asked, &strict, &question].map(|id| place(id));
    assert!(order.is_sorted(), "{order:?}");
    let undated = html.find("Without a time").unwrap();
    assert!(order[4] < undated && undated < order[5]);
    assert!(
        html.contains("Nothing is written under: Paths not taken."),
        "{html}"
    );
    // The rule's second source is later: it links back from there.
    let again = &html[place(&asked)..place(&strict)];
    assert!(
        again.contains(&format!("data-selects=\"{refusal}\"")),
        "{again}"
    );

    let newest = shown(&fixture, "?arrange=timeline&order=newest");
    let place = |id: &str| newest.find(&format!(" id=\"{id}\"")).unwrap();
    assert!(
        [&strict, &bug, &refusal, &chrono]
            .map(|id| place(id))
            .is_sorted()
    );
}

#[test]
fn a_decision_shows_its_alternatives_its_reversal_and_the_words_it_rests_on() {
    let fixture = investigation();
    let html = shown(&fixture, "");
    for said in [
        "Stay with the time crate, which the first version used",
        "Weekday arithmetic comes from the library",
        "chrono drops its weekday helpers",
        "let's use chrono, not time",
        "claude-code:7f3a2c10-0002…",
        "2026-10-02 08:56",
    ] {
        let escaped = polylogue_render::html::escape(said);
        assert!(html.contains(&escaped), "{said}: {html}");
    }
    // The footnote's marker leads to the words, and its definition is not
    // printed a second time as text.
    assert!(!html.contains("[^1]"), "{html}");
    let marker = html.split("statement-text").nth(1).unwrap();
    let target = marker
        .split("href=\"#")
        .nth(1)
        .unwrap()
        .split_once('"')
        .unwrap()
        .0;
    assert!(
        values(&html, "id")
            .iter()
            .any(|id| *id == target.replace("%7E", "~")),
        "{target}"
    );

    // Places are numbered as the text cites them, whatever order they are
    // stored in.
    let refused = html
        .split("statement-text")
        .skip(1)
        .find(|part| part.contains("An ambiguous weekday is refused"))
        .unwrap();
    let numbers: Vec<&str> = refused
        .split("~")
        .skip(1)
        .take(2)
        .map(|rest| rest.split_once('"').unwrap().0)
        .collect();
    assert_eq!(numbers, ["1", "2"], "{refused}");
    let cited = |words: &str| refused.find(words).unwrap();
    assert!(cited("rejects ambiguous weekdays") < cited("least surprising for a library"));

    let folded = shown(&fixture, "?alternatives=folded&evidence=folded");
    assert!(
        folded.contains("<summary>1 alternative, 1 constraint, what would reverse it</summary>"),
        "{folded}"
    );
    assert!(
        folded.contains("<summary>2 cited places</summary>"),
        "{folded}"
    );
}

#[test]
fn the_look_is_a_setting_that_an_address_overrides_and_its_button_can_take_back() {
    let fixture = investigation();
    let arrangement = |query: &str| values(&shown(&fixture, query), "data-arrange").remove(0);
    assert_eq!(arrangement(""), "themes");
    assert!(shown(&fixture, "").contains("Drawn in the built-in look"));
    let answer = Call::new("set", json!({"key": "page.look", "value": "arrange=split"}))
        .answer(&fixture.daemon.daemon);
    assert!(!answer.is_error(), "{answer:?}");
    assert_eq!(arrangement(""), "split");
    assert!(shown(&fixture, "").contains("Drawn in your usual look"));
    let other = shown(&fixture, "?arrange=timeline");
    assert_eq!(values(&other, "data-arrange"), ["timeline"]);
    let refused = Call::new("set", json!({"key": "page.look", "value": "arrange=board"}))
        .answer(&fixture.daemon.daemon);
    assert!(refused.is_error());
    assert_eq!(arrangement(""), "split");
    // The button writes the look on screen, then the one it replaced.
    for (attribute, arranged) in [
        ("data-usual-look", "timeline"),
        ("data-former-look", "split"),
    ] {
        let look = values(&other, attribute).remove(0);
        let answer = Call::new("set", json!({"key": "page.look", "value": look}))
            .answer(&fixture.daemon.daemon);
        assert!(!answer.is_error(), "{answer:?}");
        assert_eq!(arrangement(""), arranged);
    }
}

#[test]
fn an_address_that_names_nothing_a_page_has_is_refused_with_what_there_is() {
    let fixture = investigation();
    for (query, says) in [
        (
            "?arrange=board",
            "arrange is themes or timeline or split, not board",
        ),
        ("?colour=blue", "colour"),
        ("?at=not-a-position", "at"),
    ] {
        let (status, body) = get(&fixture, &format!("{PAGE}{query}"));
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert!(body.contains(says), "{query}: {body}");
    }
    let (status, body) = get(&fixture, "/page/not-written");
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    // A selection that is gone is said, not guessed.
    assert!(shown(&fixture, "?selected=gone").contains("is not on this page as it reads now"));
    // The read's own arguments give the read's own page.
    assert!(shown(&fixture, "?view=contents").contains("read-document"));
}

/// A step that failed answers with its report beside the error; the read
/// that names a place of a changed page begins again either way.
#[test]
fn a_changed_page_is_noticed_in_both_forms_of_a_failed_answer() {
    let mut failure = Failure::new(FailureKind::StaleCursor, "the page changed");
    failure.code = Some(polylogue_model::Code::StaleCursor.as_str().to_owned());
    let alone: Answer<Value> = Answer::error(failure.clone());
    let mut beside = alone.clone();
    beside.outcome = command_surface::Outcome::ErrorAfter {
        value: json!({"kind": "steps"}),
        error: failure,
    };
    for answer in [alone, beside] {
        assert!(stale(&answer));
        assert!(read_page(&answer).is_none());
    }
}

/// A page longer than one reply, with a slot longer than one reply.
#[test]
fn a_page_of_several_replies_is_drawn_whole() {
    let daemon = test_daemon::start("seed");
    let long: String = (0..1500)
        .map(|n| format!("Line {n:04} of a synthetic note.\n\n"))
        .collect();
    write(
        &daemon,
        json!({"selection": "page:morrow/weekdays", "verb": "note", "as": "page", "text": "Long"}),
    );
    write(
        &daemon,
        json!({"selection": "page:morrow/weekdays", "verb": "note", "text": long, "section": "Notes"}),
    );
    for n in 0..30 {
        write(
            &daemon,
            json!({"selection": "page:morrow/weekdays", "verb": "note", "text": format!("Short {n:02}. {}", "Words. ".repeat(150)), "section": "Notes"}),
        );
    }
    let fixture = served(daemon);
    let html = shown(&fixture, "");
    assert_eq!(html.matches("Line 0000 of").count(), 1);
    assert_eq!(html.matches("Line 1499 of").count(), 1);
    assert_eq!(values(&html, "data-statement").len(), 31);
    assert!(html.contains("31 statements"));
}
