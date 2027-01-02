//! The reader keeps the user's place as they move: a hit opens at its
//! message, results page both ways, a section continues, another view
//! starts where the page was, and sign-in returns to the page asked for.
use super::*;

/// The `href` of the link labelled `label`, if the page has one.
fn link(html: &str, label: &str) -> Option<String> {
    let end = html.find(&format!("\">{label}</a>"))?;
    let (_, path) = html[..end].rsplit_once("href=\"")?;
    Some(path.split('"').next()?.replace("&amp;", "&"))
}

/// The rows of a listing: a table's, or the hits of rows found by their text.
fn rows(html: &str) -> Vec<&str> {
    let hits = html_elements(html, "<li class=\"hit\"", "</li>");
    if hits.is_empty() {
        html_elements(html, "<tr class=\"hit\"", "</tr>")
    } else {
        hits
    }
}

fn range(html: &str) -> &str {
    let range = html_elements(html, "<span class=\"range\">", "</span>");
    range[0]
        .strip_prefix("<span class=\"range\">")
        .unwrap()
        .strip_suffix("</span>")
        .unwrap()
}

async fn page(r: &Reader, path: &str) -> String {
    let (status, _, body) = send_html(r, path).await;
    assert_eq!(status, StatusCode::OK, "{path}: {body}");
    assert_eq!(body.matches("role=\"alert\"").count(), 0, "{path}: {body}");
    body
}

/// A reader over `sessions` more sessions of one message each.
fn reader_with(sessions: usize) -> Reader {
    let r = reader();
    for n in 0..sessions {
        let name = format!("extra-{n:03}");
        std::fs::write(
            r.w.home.join(format!(".claude/projects/-p/{name}.jsonl")),
            polylogue_testkit::claude_user(
                &format!("u-{name}"),
                &name,
                "one more synthetic prompt",
            ),
        )
        .unwrap();
    }
    let messages = sessions as u64 + 1;
    r.w.wait_for(|data| data["store"]["messages"] == messages);
    r
}

#[test]
fn results_page_both_ways_and_say_which_rows_they_show() {
    let r = reader_with(130);
    rt().block_on(async {
        let first = page(&r, "/search?q=messages").await;
        let size = rows(&first).len();
        assert!(size > 0 && size < 66, "{size} rows on the first page");
        assert_eq!(range(&first), format!("Rows 1–{size}"));
        assert_eq!(link(&first, "Previous"), None);
        assert_eq!(link(&first, "First"), None);

        let second = page(&r, &link(&first, "Next").unwrap()).await;
        assert_eq!(range(&second), format!("Rows {}–{}", size + 1, 2 * size));
        // The second page's way back already is the first page.
        assert_eq!(link(&second, "First"), None);
        // Back from the second page is the first page's rows and range.
        let start = page(&r, &link(&second, "Previous").unwrap()).await;
        assert_eq!(rows(&start), rows(&first));
        assert_eq!(range(&start), range(&first));
        assert_eq!(link(&start, "Previous"), None);

        let third = page(&r, &link(&second, "Next").unwrap()).await;
        assert_eq!(
            range(&third),
            format!("Rows {}–{}", 2 * size + 1, 2 * size + rows(&third).len())
        );
        // Back from the third page is the second page: the same rows, the
        // same range, and its own way back and forward.
        let back = page(&r, &link(&third, "Previous").unwrap()).await;
        assert_eq!(rows(&back), rows(&second));
        assert_eq!(range(&back), range(&second));
        assert_eq!(
            rows(&page(&r, &link(&back, "Previous").unwrap()).await),
            rows(&first)
        );
        assert_eq!(
            rows(&page(&r, &link(&back, "Next").unwrap()).await),
            rows(&third)
        );
        let first_call = linked_request(&link(&third, "First").unwrap());
        assert_eq!(
            first_call.arguments,
            serde_json::json!({"selection":"messages","fields":["+messages"]})
        );
        assert_eq!(first_call.cursor, None);
        assert_eq!(
            rows(&page(&r, &link(&third, "First").unwrap()).await),
            rows(&first)
        );
    });
}

#[test]
fn a_section_of_home_continues_in_search_with_the_options_it_was_listed_with() {
    let r = reader_with(40);
    rt().block_on(async {
        let home = page(&r, "/").await;
        assert_eq!(rows(&home).len(), 30, "{home}");
        let sessions = page(&r, "/search?q=sessions&page_size=30").await;
        let conversation_links = |html: &str| {
            rows(html)
                .into_iter()
                .flat_map(session_hrefs)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let shown = conversation_links(&home);
        assert_eq!(shown.len(), 30);
        assert_eq!(shown, conversation_links(&sessions));
        assert!(
            home.contains("class=\"hit-title\"")
                && (home.contains("Last active") || home.contains("Last activity unknown")),
            "{home}"
        );
        let next = link(&home, "Next").expect("Home continues");
        let request = linked_request(&next);
        assert_eq!(
            request.arguments,
            serde_json::json!({"selection":"query:recent","page_size":30})
        );
        assert!(request.cursor.is_some());
        let more = page(&r, &next).await;
        assert_eq!(rows(&more).len(), 11, "{more}");
        assert_eq!(range(&more), "Rows 31–41");
        // None of the first page's sessions is repeated.
        for row in rows(&more) {
            assert!(!rows(&home).contains(&row), "{row}");
        }
    });
}

#[test]
fn a_hit_opens_at_its_message_with_the_messages_around_it() {
    let r = reader();
    use std::io::Write as _;
    let mut source = std::fs::OpenOptions::new()
        .append(true)
        .open(r.w.home.join(".claude/projects/-p/s1.jsonl"))
        .unwrap();
    source
        .write_all(
            polylogue_testkit::claude_assistant("a1", "s1", &"a later synthetic reply. ".repeat(8))
                .as_bytes(),
        )
        .unwrap();
    r.w.wait_for(|data| data["store"]["messages"] == 2);
    rt().block_on(async {
        let found = page(&r, "/search?q=parser").await;
        let hit = html_elements(&found, "<a href=\"/m/", "</a>");
        assert_eq!(
            hit,
            ["<a href=\"/m/claude-code%3Au1?around=3#focus=block%3Aclaude-code%3Au1%230\">…alert(1)&lt;/script&gt; &amp; the <mark>parser</mark></a>"],
            "{found}"
        );
        let opened = page(&r, "/m/claude-code%3Au1?around=3").await;
        assert!(opened.contains("data-reference=\"message:claude-code:u1\""), "{opened}");
        assert!(opened.contains("data-reference=\"block:claude-code:u1#0\""), "{opened}");
        assert!(opened.contains("a later synthetic reply"), "{opened}");

        let views = html_elements(&opened, "<nav class=\"read-views\"", "</nav>")[0];
        let context = page(&r, &link(views, "context").unwrap()).await;
        assert!(context.contains("data-reference=\"message:claude-code:u1\""), "{context}");
        assert!(!context.contains("a later synthetic reply"), "{context}");

        let explicit = page(&r, "/m/claude-code%3Au1?view=context&around=3").await;
        assert!(explicit.contains("a later synthetic reply"), "{explicit}");

        // Navigate to a page whose first entry follows the selected message.
        let mut current = read_page(
            &r,
            "message:claude-code:u1",
            &[("around", "3"), ("budget", "8")],
        ).await;
        let later = loop {
            let next = current.document.footer.next.expect("a later reply");
            current = follow_read(&r, &next).await;
            if current.document.footer.place.as_ref().is_some_and(|id| id.to_string() == "claude-code:a1") {
                break polylogue_render::ready::reader_url(
                    crate::commands::declarations(), &next.request,
                ).unwrap();
            }
        };
        let continued = page(&r, &later).await;
        let context = link(&continued, "context").unwrap();
        let request = linked_request(&context);
        let step = &request.arguments["steps"][0];
        assert_eq!(step["view"], "context");
        for field in ["from", "around", "cursor"] {
            assert!(step.get(field).is_none(), "{request:?}");
        }
        let shown = page(&r, &context).await;
        assert!(shown.contains(r#"aria-current="page">context"#), "{shown}");
    });
}

#[test]
fn explaining_a_continued_search_restarts_with_explained_rows() {
    let r = reader_with(1);
    rt().block_on(async {
        let first = page(&r, "/search?q=messages%20where%20role:user&page_size=1").await;
        let second = page(&r, &link(&first, "Next").unwrap()).await;
        assert_eq!(range(&second), "Rows 2–2");
        assert!(rows(&second)[0] != rows(&first)[0], "{second}");

        let first_explained = page(&r, &link(&first, "Explain these rows").unwrap()).await;
        let restart = link(&second, "Explain from the first page").unwrap();
        assert_eq!(link(&second, "Explain these rows"), None);
        let explained = page(&r, &restart).await;
        assert_eq!(range(&explained), "Rows 1–1");
        assert_eq!(rows(&explained), rows(&first_explained));
        assert!(
            !explained.contains(">Explain these rows</a>"),
            "{explained}"
        );
        let explained_second = page(&r, &link(&explained, "Next").unwrap()).await;
        assert_eq!(range(&explained_second), "Rows 2–2");
        assert!(
            !explained_second.contains(">Explain from the first page</a>"),
            "{explained_second}"
        );
    });
}

#[test]
fn another_view_of_a_continued_page_starts_at_the_same_message() {
    let r = reader();
    std::fs::write(
        r.w.home.join(".claude/projects/-p/long.jsonl"),
        (0..12)
            .map(|n| {
                polylogue_testkit::claude_user(
                    &format!("long-{n:02}"),
                    "long",
                    &format!("synthetic prompt number {n}"),
                )
            })
            .collect::<String>(),
    )
    .unwrap();
    r.w.wait_for(|data| data["store"]["messages"] == 13);
    rt().block_on(async {
        // Follow the reading to a page that starts past the first message.
        let first_message = |page: &polylogue_model::read::ReadPage| {
            page.document
                .items
                .iter()
                .find_map(|item| item.source.message.as_ref())
                .map(ToString::to_string)
        };
        let mut current = read_page(&r, "session:claude-code:long", &[("budget", "40")]).await;
        let (next, starts_at) = loop {
            let next = current.document.footer.next.clone().expect("a next page");
            current = follow_read(&r, &next).await;
            match first_message(&current) {
                Some(message) if message != "claude-code:long-00" => break (next, message),
                _ => {}
            }
        };
        let path =
            polylogue_render::ready::http_url(crate::commands::declarations(), &next.request)
                .unwrap();
        assert_eq!(
            current
                .document
                .footer
                .place
                .as_ref()
                .map(ToString::to_string),
            Some(starts_at.clone())
        );
        let body = page(&r, &path).await;
        let views = html_elements(&body, "<nav class=\"read-views\"", "</nav>")[0];
        let view = |name: &str| {
            let href = link(views, name).unwrap();
            let arguments = href
                .split_once("arguments=")
                .unwrap()
                .1
                .split('&')
                .next()
                .unwrap()
                .to_owned();
            let arguments = percent_encoding::percent_decode_str(&arguments)
                .decode_utf8()
                .unwrap();
            let arguments: serde_json::Value = serde_json::from_str(&arguments).unwrap();
            (href, arguments["steps"][0].clone())
        };
        let (dialogue, step) = view("dialogue");
        assert_eq!(step["from"], format!("message:{starts_at}"));
        assert_eq!(step.get("cursor"), None);
        // The dialogue reading starts at that message: the first message of
        // its pages, read as the typed reply the page renders.
        page(&r, &dialogue).await;
        let (status, _, body) = send(
            &r,
            authed(get(&format!("/api/v1{dialogue}")))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let mut shown: polylogue_model::read::ReadPage = serde_json::from_str(&body).unwrap();
        let first_shown = loop {
            if let Some(message) = first_message(&shown) {
                break message;
            }
            let next = shown.document.footer.next.clone().expect("a next page");
            shown = follow_read(&r, &next).await;
        };
        assert_eq!(first_shown, starts_at);
        // A view of the whole session takes no place, and still answers.
        let (overview, step) = view("overview");
        assert_eq!(step.get("from"), None);
        page(&r, &overview).await;
        // The first page keeps its links free of a place.
        let start = page(&r, "/s/claude-code:long").await;
        let views = html_elements(&start, "<nav class=\"read-views\"", "</nav>")[0];
        assert!(!views.contains("from"), "{views}");
    });
}

#[test]
fn the_query_field_holds_the_selection_as_it_was_sent() {
    let r = reader();
    rt().block_on(async {
        let body = page(
            &r,
            "/rows?selection=messages%20where%20%22parser%22&steps=read",
        )
        .await;
        assert!(
            body.contains("name=\"q\" type=\"search\" value=\"messages where &quot;parser&quot;\""),
            "{body}"
        );
    });
}

#[test]
fn a_read_stopped_by_its_deadline_offers_the_rerun_as_a_link() {
    let r = reader();
    rt().block_on(async {
        let (status, _, body) = send_html(&r, "/rows?selection=messages&deadline=0").await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
        let rerun = link(&body, "complete without a deadline").expect("a link");
        assert!(rerun.starts_with("/rows?"), "{rerun}");
        let request_id = rerun
            .split(['?', '&'])
            .find_map(|field| field.strip_prefix("request_id="))
            .expect("rerun link carries the request identity");
        uuid::Uuid::parse_str(request_id).expect("generated request ID is a UUID");
        assert!(
            body.contains(&format!(
                "<code>polylogue --corpus CHOOSE --request-id {request_id} --deadline none -- messages</code>"
            )),
            "{body}"
        );
        let listed = page(&r, &rerun).await;
        assert_eq!(rows(&listed).len(), 1, "{listed}");
        // The listing is the search page's table: its row links to its message.
        assert!(listed.contains("href=\"/m/claude-code%3Au1\""), "{listed}");
    });
}

#[test]
fn a_session_page_offers_its_start_its_latest_messages_a_date_and_a_search_within_it() {
    let r = reader();
    rt().block_on(async {
        let body = page(&r, "/s/claude-code:s1").await;
        let jumps = html_elements(&body, "<nav class=\"read-jumps\"", "</nav>");
        assert_eq!(jumps.len(), 1, "{body}");
        for label in ["Start", "Latest", "Turns"] {
            page(&r, &link(jumps[0], label).unwrap()).await;
        }
        assert!(
            jumps[0].contains("value=\"messages where session:claude-code:s1 \""),
            "{}",
            jumps[0]
        );
        // What the two forms send.
        page(&r, "/s/claude-code%3As1?view=transcript&from=2026-03-01").await;
        let found = page(
            &r,
            "/search?q=messages%20where%20session%3Aclaude-code%3As1%20parser",
        )
        .await;
        assert_eq!(rows(&found).len(), 1, "{found}");
        // A message's page is not a session reading and has no such places.
        assert!(!page(&r, "/m/claude-code:u1").await.contains("read-jumps"));
    });
}

#[test]
fn session_range_jumps_keep_historical_annotations() {
    use crate::test_daemon::Call;
    use serde_json::json;

    let r = reader();
    let write = |id, arguments| {
        crate::test_answers::step(
            Call::new("rows", arguments)
                .id(id)
                .by_operator()
                .answer(&r.w.daemon),
        );
    };
    write(
        "original-note",
        json!({
            "references": ["message:claude-code:u1"],
            "steps": [{"verb":"note","text":"the original note"}]
        }),
    );
    let position = r.w.daemon.reads.reader().unwrap().read_position().unwrap();
    write(
        "revised-note",
        json!({
            "selection": "annotation:original-note-1",
            "steps": [{"verb":"edit","text":"the revised note"}]
        }),
    );

    rt().block_on(async {
        let session = "/s/claude-code%3As1";
        let current = page(&r, session).await;
        assert!(current.contains("the revised note"), "{current}");
        assert!(!current.contains("the original note"), "{current}");

        let at = web_shell::encode_url_component(&position.to_string());
        let historical = page(&r, &format!("{session}?at={at}")).await;
        let assert_original = |body: &str| {
            assert!(body.contains("the original note"), "{body}");
            assert!(!body.contains("the revised note"), "{body}");
        };
        assert_original(&historical);
        let jumps = html_elements(&historical, "<nav class=\"read-jumps\"", "</nav>")[0];
        for label in ["Start", "Latest"] {
            assert_original(&page(&r, &link(jumps, label).unwrap()).await);
        }

        let form = html_elements(jumps, "<form method=\"get\" action=\"/s/", "</form>")[0];
        let action = form
            .split_once("action=\"")
            .unwrap()
            .1
            .split('"')
            .next()
            .unwrap();
        assert!(form.contains("type=\"date\" name=\"from\""), "{form}");
        let mut from_date = format!("{action}?from=2026-03-01");
        for hidden in form.split("<input type=\"hidden\" name=\"").skip(1) {
            let (name, value) = hidden.split_once("\" value=\"").unwrap();
            let value = value.split('"').next().unwrap();
            from_date.push_str(&format!(
                "&{name}={}",
                web_shell::encode_url_component(value)
            ));
        }
        assert_original(&page(&r, &from_date).await);
    });
}

/// A session's jumps keep the reading's display choices and the instant a
/// relative `at` resolved to, replacing only the range.
#[test]
fn session_jumps_keep_the_reading_they_were_read_from() {
    let r = reader();
    rt().block_on(async {
        let body = page(&r, "/s/claude-code%3As1?show=inherited&at=now").await;
        let jumps = html_elements(&body, "<nav class=\"read-jumps\"", "</nav>")[0];
        let start = link(jumps, "Start").unwrap();
        assert!(start.contains("show=inherited"), "{start}");
        assert!(!start.contains("at=now"), "{start}");
        let at = start
            .split("at=")
            .nth(1)
            .unwrap()
            .split('&')
            .next()
            .unwrap();
        assert!(at.starts_with("20"), "the resolved instant: {start}");
        let form = html_elements(jumps, "<form method=\"get\" action=\"/s/", "</form>")[0];
        assert!(form.contains("name=\"show\" value=\"inherited\""), "{form}");
    });
}

#[test]
fn only_the_page_asked_for_is_where_sign_in_returns_to() {
    let r = reader();
    rt().block_on(async {
        let unsigned = |path: &str, destination: &str, accept: &str| {
            get(path)
                .header("sec-fetch-dest", destination)
                .header(header::ACCEPT, accept)
                .body(Body::empty())
                .unwrap()
        };
        let (status, headers, _) = send(
            &r,
            unsigned("/s/claude-code:s1?view=dialogue", "document", "text/html"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let cookie = headers[header::SET_COOKIE].to_str().unwrap();
        assert!(
            cookie.starts_with(
                "polylogue_abc123def456_page=%2Fs%2Fclaude-code%3As1%3Fview%3Ddialogue;"
            ),
            "{cookie}"
        );
        // The favicon the browser asks for beside the page is sent to
        // sign-in too, and leaves the destination alone.
        let (status, headers, _) = send(&r, unsigned("/favicon.ico", "image", "image/*,*/*")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(headers.get(header::SET_COOKIE), None);
        // A client that names no destination asks for a page by accepting HTML.
        let (_, headers, _) = send(
            &r,
            get("/cost")
                .header(header::ACCEPT, "text/html,*/*")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert!(headers.contains_key(header::SET_COOKIE));
        let (_, headers, _) = send(
            &r,
            get("/favicon.ico")
                .header(header::ACCEPT, "image/avif,image/webp,*/*;q=0.8")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(headers.get(header::SET_COOKIE), None);
    });
}

#[test]
fn listing_links_execute_with_the_accepted_options_and_exact_identity() {
    let r = reader_with(2);
    rt().block_on(async {
        let tail = "/rows?selection=messages&fields=id&page_size=1&request_id=web-listing&budget_tokens=null&deadline=null";
        let first = page(&r, tail).await;
        let next = link(&first, "Next").unwrap();
        let accepted = linked_request(tail);
        let mut continued = linked_request(&next);
        let cursor = continued.cursor.take().expect("signed cursor");
        assert_eq!(continued, accepted);
        let second = page(&r, &next).await;
        assert_eq!(range(&second), "Rows 2–2");
        // Its previous page is the first, so it needs no separate link.
        assert_eq!(link(&second, "First"), None);
        let previous = link(&second, "Previous").unwrap();
        let mut back = linked_request(&previous);
        assert_ne!(back.cursor.take().unwrap(), cursor);
        assert_eq!(back, accepted);
        assert_eq!(rows(&page(&r, &previous).await), rows(&first));
        let mut why = linked_request(&link(&second, "Explain from the first page").unwrap());
        assert_eq!(why.arguments.as_object_mut().unwrap().remove("why"), Some(Value::Bool(true)));
        assert_eq!(why, accepted);
    });
}

#[test]
fn projected_session_cell_does_not_replace_the_message_action() {
    let r = reader();
    rt().block_on(async {
        let html = page(
            &r,
            "/rows?selection=messages%20%7C%20fields%20session%2C%20id",
        )
        .await;
        let row = rows(&html)[0];
        assert!(
            row.contains(r#"data-reference="message:claude-code:u1""#),
            "{row}"
        );
        let first_link = row
            .split_once("href=\"")
            .unwrap()
            .1
            .split_once('"')
            .unwrap()
            .0;
        assert_eq!(first_link, "/m/claude-code%3Au1");
        assert_eq!(session_hrefs(row), ["/s/claude-code%3As1"]);
        let grouped = page(&r, "/rows?selection=messages%20%7C%20group%20by%20session").await;
        let group = rows(&grouped)[0];
        assert_eq!(session_hrefs(group), ["/s/claude-code%3As1"]);
        assert!(!group.contains("data-row"), "{group}");
    });
}

#[test]
fn alternate_views_use_the_named_place_even_when_the_payload_cites_another_message() {
    use polylogue_model::read::View;
    let r = reader();
    rt().block_on(async {
        let mut page = read_page(&r, "session:claude-code:s1", &[]).await;
        let place = polylogue_model::MessageId::parse("claude-code:u1").unwrap();
        page.document.footer.place = Some(place);
        for item in &mut page.document.items {
            item.source.message =
                Some(polylogue_model::MessageId::parse("claude-code:quoted").unwrap());
        }
        let accepted = linked_request(
            "/rows?selection=session%3Aclaude-code%3As1&steps=read&cursor=opaque&budget=128",
        );
        let rows = Rows::deserialize(&accepted.arguments).unwrap();
        let calls =
            crate::daemon::verbs::read::views::calls(&r.web.daemon, &page, &accepted, &rows)
                .unwrap();
        let dialogue = &calls
            .iter()
            .find(|(view, _)| *view == View::Dialogue)
            .unwrap()
            .1
            .request;
        assert_eq!(dialogue.arguments["selection"], "session:claude-code:s1");
        let step = &dialogue.arguments["steps"][0];
        assert_eq!(step["from"], "message:claude-code:u1");
        assert!(step.get("cursor").is_none());
        assert_eq!(step["budget"], 128);
        assert!(dialogue.cursor.is_none());
        let overview = &calls
            .iter()
            .find(|(view, _)| *view == View::Overview)
            .unwrap()
            .1
            .request;
        assert!(overview.arguments["steps"][0].get("from").is_none());
    });
}

#[test]
fn stale_listing_restarts_the_accepted_request_from_the_first_row() {
    let r = reader_with(2);
    rt().block_on(async {
        let path = "/rows?selection=messages&fields=id&page_size=1&why=true&deadline=null&budget_tokens=0&request_id=listing";
        let first = page(&r, path).await;
        let next = link(&first, "Next").unwrap();
        assert_eq!(range(&first), "Rows 1–1");
        // The cursor is authentic but names a previous index generation.
        let conn = rusqlite::Connection::open(r.w.daemon.archive.index_db()).unwrap();
        conn.execute(
            "UPDATE meta SET value=?1 WHERE key='index_instance'",
            [uuid::Uuid::now_v7().to_string()],
        ).unwrap();
        let (status, _, failed) = send_html(&r, &next).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{failed}");
        assert!(failed.contains("stale_cursor"), "{failed}");
        let retry = link(&failed, "this request").expect("restart the listing");
        let request = linked_request(&retry);
        assert_ne!(request.request_id, "listing");
        assert!(request.cursor.is_none());
        assert_eq!(request.arguments, serde_json::json!({
            "selection":"messages", "fields":["id"], "page_size":1, "why":true
        }));
        assert_eq!(request.deadline, command_surface::Deadline::None);
        assert_eq!(request.budget_tokens, command_surface::TokenBudget::Tokens(0));
        let restarted = page(&r, &retry).await;
        assert_eq!(rows(&restarted), rows(&first));
        assert_eq!(range(&restarted), "Rows 1–1");
        assert_eq!(range(&page(&r, &link(&restarted, "Next").unwrap()).await), "Rows 2–2");
    });
}

#[test]
fn changed_page_restarts_the_read_without_its_expired_step_cursor() {
    use serde_json::json;
    let r = reader();
    let write = |step| {
        crate::test_answers::step(
            test_daemon::Call::new("rows", json!({"selection":"page:triage","steps":[step]}))
                .answer(&r.web.daemon),
        );
    };
    write(json!({"verb":"note","as":"page","text":"Triage"}));
    write(json!({"verb":"note","as":"heading","text":"Review the evidence. ".repeat(120)}));
    // A heading is not cut, so what continues is the slot after it.
    write(json!({"verb":"note","as":"heading","text":"Second section"}));
    rt().block_on(async {
        let url = "/rows?selection=page%3Atriage&steps=read";
        let first = page(
            &r,
            &format!("{url}&budget=16&budget_tokens=500&deadline=null"),
        )
        .await;
        let next = link(&first, "Next").unwrap();
        let mut expected = linked_request(&next);
        assert!(
            expected.arguments["steps"][0]
                .as_object_mut()
                .unwrap()
                .remove("cursor")
                .is_some()
        );
        write(json!({"verb":"note","as":"heading","text":"New slot"}));
        let (status, _, failed) = send_html(&r, &next).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{failed}");
        assert!(failed.contains("stale_cursor"), "{failed}");
        let retry = link(&failed, "this request").expect("restart the Page");
        let request = linked_request(&retry);
        assert_ne!(request.request_id, expected.request_id);
        expected.request_id.clone_from(&request.request_id);
        assert_eq!(request, expected);
        assert_eq!(request.arguments["steps"][0]["budget"], 16);
        let restarted = page(&r, &retry).await;
        let next = link(&restarted, "Next").unwrap();
        assert!(link(&restarted, "Previous").is_none());
        let continued = page(&r, &next).await;
        assert!(link(&continued, "Previous").is_some(), "{continued}");
    });
}
