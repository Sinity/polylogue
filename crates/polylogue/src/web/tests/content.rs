//! Stored content as the reader shows it, and the controls beside it: each
//! is followed as a browser would follow it.
use super::*;

/// The `href` values inside the first element that starts with `opening`.
fn hrefs_in(html: &str, opening: &str, closing: &str) -> Vec<String> {
    html_elements(html, opening, closing)
        .first()
        .map(|element| {
            element
                .split("href=\"")
                .skip(1)
                .map(|rest| rest.split_once('"').unwrap().0.replace("&amp;", "&"))
                .collect()
        })
        .unwrap_or_default()
}

/// The `href` of the link labelled `label`.
fn link(html: &str, label: &str) -> String {
    let end = html
        .find(&format!("\">{label}</a>"))
        .unwrap_or_else(|| panic!("no link {label}: {html}"));
    let (_, path) = html[..end].rsplit_once("href=\"").unwrap();
    path.replace("&amp;", "&")
}

async fn ok(r: &Reader, path: &str) -> String {
    let (status, _, body) = send_html(r, path).await;
    assert_eq!(status, StatusCode::OK, "{path}: {body}");
    assert_eq!(body.matches("role=\"alert\"").count(), 0, "{path}: {body}");
    body
}

#[test]
fn a_note_reads_as_its_text_and_leads_to_its_page_target_and_revisions() {
    let r = reader();
    rt().block_on(async {
        let (status, _, body) = send(
            &r,
            own_origin(authed(post("/api/v1/rows")))
                .body(Body::from(
                    serde_json::json!({
                        "references": ["session:claude-code:s1"],
                        "steps": [{"verb": "note", "as": "decision",
                            "text": "First line.\n\nSecond \"quoted\" line."}],
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        // Beside its session the note is its text, not its JSON encoding.
        let session = ok(&r, "/s/claude-code:s1").await;
        let notes = html_elements(&session, "<aside class=\"note\">", "</aside>");
        assert_eq!(notes.len(), 1, "{session}");
        assert!(
            notes[0].ends_with(concat!(
                "<div class=\"archived-text\"><p>First line.</p>\n",
                "<p>Second \"quoted\" line.</p>\n</div></aside>"
            )),
            "{}",
            notes[0]
        );

        // Its own page shows the note, links what it is about, and lists
        // its revisions.
        let note = ok(&r, &link(&session, "open note")).await;
        let shown = html_elements(&note, "<article class=\"note\"", "</article>");
        assert_eq!(shown.len(), 1, "{note}");
        assert!(
            shown[0].contains("<p>Second \"quoted\" line.</p>"),
            "{}",
            shown[0]
        );
        assert!(
            shown[0].contains(
                "<li>about <a href=\"/s/claude-code%3As1\">session:claude-code:s1</a></li>"
            ),
            "{}",
            shown[0]
        );
        let revisions = ok(&r, &link(&note, "Revisions of this note")).await;
        assert_eq!(
            revisions.matches("<tr class=\"hit\"").count(),
            1,
            "{revisions}"
        );
        assert!(revisions.contains("First line. Second"), "{revisions}");
    });
}

#[test]
fn every_view_the_switcher_offers_and_every_item_link_answers() {
    let r = reader();
    rt().block_on(async {
        for (page, offered) in [("/s/claude-code:s1", 8), ("/m/claude-code:u1", 5)] {
            let body = ok(&r, page).await;
            let views = hrefs_in(&body, "<nav class=\"read-views\"", "</nav>");
            assert_eq!(views.len(), offered, "{page}: {views:?}");
            for view in views {
                ok(&r, &view).await;
            }
            // A message header's own page and its neighbourhood.
            for path in hrefs_in(&body, "<nav class=\"message-controls\"", "</nav>") {
                ok(&r, &path).await;
            }
        }
        // Where a collapsed tool call and collapsed thinking lead.
        ok(&r, "/m/claude-code:u1?show=tools%3Afull").await;
        ok(&r, "/m/claude-code:u1?show=thinking").await;
    });
}

#[test]
fn search_shows_a_measure_as_the_report_the_command_line_prints() {
    let r = reader();
    rt().block_on(async {
        let body = ok(&r, "/search?q=sessions%20%7C%20measure%20usage").await;
        let report = html_elements(&body, "<pre class=\"report\">", "</pre>");
        assert_eq!(report.len(), 1, "{body}");
        assert!(report[0].contains("in 1 session"), "{}", report[0]);
        assert!(report[0].contains("prices: "), "{}", report[0]);
        assert!(!body.contains("Use copy as CLI"), "{body}");
    });
}

#[test]
fn reader_offers_raw_runs_and_traces_only_for_original_message_content() {
    let r = reader();
    rt().block_on(async {
        let listing = crate::test_answers::listing(
            test_daemon::Call::new("rows", serde_json::json!({"selection":"sessions"}))
                .by_operator()
                .answer(&r.web.daemon),
        );
        let run = listing.value().unwrap()["resolved"]["run"]
            .as_str()
            .unwrap();
        let card = ok(&r, &read_url(run, &[])).await;
        let raw = link(&card, "raw");
        let request = linked_request(&raw);
        assert_eq!(request.arguments["selection"], run);
        assert_eq!(request.arguments["steps"][0]["view"], "raw");
        let shown = ok(&r, &raw).await;
        assert!(shown.contains(r#"aria-current="page">raw"#), "{shown}");

        let span = "span:message:claude-code:u1#c=0-4";
        let path = polylogue_render::html::reference_url(span).unwrap();
        assert_eq!(
            path,
            "/rows?selection=span%3Amessage%3Aclaude-code%3Au1%23c%3D0-4&steps=read"
        );
        let body = ok(&r, &path).await;
        let trace = link(&body, "trace");
        let request = linked_request(&trace);
        assert_eq!(request.arguments["selection"], span);
        assert_eq!(request.arguments["steps"][0]["view"], "trace");
        let shown = ok(&r, &trace).await;
        assert!(shown.contains(r#"aria-current="page">trace"#), "{shown}");
        assert!(
            polylogue_render::html::reference_url("span:document:claude-ai:doc#c=0-4").is_none()
        );

        let named = "/m/claude-code:u1?alternate=translation%3Apl";
        let body = ok(&r, named).await;
        assert!(!body.contains(">trace</a>"), "{body}");
        let dialogue = link(&body, "dialogue");
        assert_eq!(
            linked_request(&dialogue).arguments["steps"][0]["alternate"],
            "translation:pl"
        );
        ok(&r, &dialogue).await;
        let (status, _, refused) = send_html(&r, &format!("{named}&view=trace")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        assert!(
            refused.contains("trace shows original source evidence; alternates are unsupported"),
            "{refused}"
        );
        let original = ok(&r, "/m/claude-code:u1?alternate=none").await;
        ok(&r, &link(&original, "trace")).await;
    });
}
