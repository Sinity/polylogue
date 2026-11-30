use super::*;

#[test]
fn session_query_uses_the_derived_title_without_replacing_recorded_values() {
    let mut fx = WriterArchive::new();
    for (id, title) in [
        ("claude-code:derived", None),
        ("claude-code:recorded", Some("Provider title")),
        ("claude-code:empty", Some("")),
    ] {
        let mut s = session(id);
        s.title = title.map(|text: &str| polylogue_model::Title {
            text: text.into(),
            source: polylogue_model::TitleSource::Generated,
        });
        fx.write_session(
            s,
            vec![msg(
                id,
                &format!("{id}-prompt"),
                Role::User,
                "First human question\nextra detail",
                at(1, 1),
            )],
        );
    }
    // A session no person prompted has no title to derive.
    fx.write_session(
        session("claude-code:unknown"),
        vec![msg(
            "claude-code:unknown",
            "claude-code:unknown-answer",
            Role::Assistant,
            "an answer",
            at(1, 2),
        )],
    );
    let w = TestArchive { fx };
    let rows = q(&w, "sessions")["rows"].as_array().unwrap().clone();
    let row = |id: &str| rows.iter().find(|r| r["id"] == id).unwrap();
    assert_eq!(row("claude-code:derived")["title"], "First human question");
    assert_eq!(row("claude-code:recorded")["title"], "Provider title");
    assert_eq!(row("claude-code:empty")["title"], "");
    assert!(row("claude-code:unknown")["title"].is_null());
    let filtered = q(&w, r#"sessions where title:"First human question""#);
    assert_eq!(filtered["count"], 1);
    assert_eq!(filtered["rows"][0]["id"], "claude-code:derived");
    let fields = vec!["id".into(), "title".into()];
    let selected = run_q(
        &w,
        QueryRequest {
            fields: &fields,
            ..ask("sessions")
        },
    )
    .unwrap();
    assert_eq!(selected["rows"].as_array().unwrap().len(), 4, "{selected}");
    for shown in selected["rows"].as_array().unwrap() {
        assert_eq!(shown["title"], row(shown["id"].as_str().unwrap())["title"]);
        assert_eq!(shown.as_object().unwrap().len(), 2);
    }
    let pool = w.fx.reads().unwrap();
    let reader = pool.reader().unwrap();
    let recorded = reader
        .query(
            "SELECT title, prompt_title FROM session WHERE id='claude-code:derived'",
            &[],
        )
        .unwrap();
    for shown in &rows {
        let id = polylogue_model::SessionId::parse(shown["id"].as_str().unwrap()).unwrap();
        let title = reader.display_title(&id).unwrap();
        assert_eq!(serde_json::to_value(&title).unwrap(), shown["title"]);
        let source = reader.session(&id).unwrap().unwrap();
        let expected = match shown["id"].as_str().unwrap() {
            "claude-code:recorded" => Some("Provider title"),
            "claude-code:empty" => Some(""),
            _ => None,
        };
        assert_eq!(
            source.title.as_ref().map(|title| title.text.as_str()),
            expected
        );
        assert_eq!(
            source.title.as_ref().map(|title| title.source),
            expected.map(|_| polylogue_model::TitleSource::Generated)
        );
    }
    let empty = reader
        .query(
            "SELECT title, title_source FROM session WHERE id='claude-code:empty'",
            &[],
        )
        .unwrap();
    assert_eq!(empty[0]["title"], "");
    assert_eq!(empty[0]["title_source"], "generated");
    assert!(recorded[0]["title"].is_null());
    assert_eq!(recorded[0]["prompt_title"], "First human question");
}
