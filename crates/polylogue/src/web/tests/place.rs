//! The reader keeps the user's place as they move: a hit opens at its
//! message, results page both ways, a section continues, another view
//! starts where the page was, and sign-in returns to the page asked for.
use super::*;

/// The `href` of the link labelled `label`, if the page has one.
fn link(html: &str, label: &str) -> Option<String> {
    let end = html.find(&format!("\">{label}</a>"))?;
    let (_, path) = html[..end].rsplit_once("href=\"")?;
    Some(path.replace("&amp;", "&"))
}

fn percent_decoded(text: &str) -> String {
    let mut bytes = vec![];
    let mut input = text.bytes();
    while let Some(byte) = input.next() {
        if byte == b'%' {
            let digits = [input.next().unwrap(), input.next().unwrap()];
            bytes.push(u8::from_str_radix(std::str::from_utf8(&digits).unwrap(), 16).unwrap());
        } else {
            bytes.push(byte);
        }
    }
    String::from_utf8(bytes).unwrap()
}

fn rows(html: &str) -> Vec<&str> {
    html_elements(html, "<tr class=\"hit\"", "</tr>")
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
        assert_eq!(
            link(&second, "First").as_deref(),
            Some("/search?q=messages")
        );
        assert_eq!(
            link(&second, "Previous").as_deref(),
            Some("/search?q=messages")
        );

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
            link(&back, "Previous").as_deref(),
            Some("/search?q=messages")
        );
        assert_eq!(
            rows(&page(&r, &link(&back, "Next").unwrap()).await),
            rows(&third)
        );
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
        let next = link(&home, "Next").expect("Home continues");
        assert!(
            next.starts_with("/search?q=sessions&why=false&page_size=30&cursor="),
            "{next}"
        );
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
    rt().block_on(async {
        let found = page(&r, "/search?q=parser").await;
        let hit = html_elements(&found, "<a href=\"/m/", "</a>");
        assert_eq!(
            hit,
            ["<a href=\"/m/claude-code%3Au1?around=3\">…alert(1)&lt;/script&gt; &amp; the <mark>parser</mark></a>"],
            "{found}"
        );
        let opened = page(&r, "/m/claude-code%3Au1?around=3").await;
        assert!(opened.contains("data-reference=\"message:claude-code:u1\""), "{opened}");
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
            let arguments: serde_json::Value =
                serde_json::from_str(&percent_decoded(&arguments)).unwrap();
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
        assert!(
            body.contains("<code>polylogue --deadline none -- messages</code>"),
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
fn today_and_the_date_picker_open_a_day_and_the_navigation_names_today() {
    let r = reader();
    rt().block_on(async {
        // The picker sends a date; the route opens that day.
        let (status, headers, _) = send(
            &r,
            authed(get("/day?date=2026-03-01"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(headers[header::LOCATION], "/day/2026-03-01");
        // With no date it is the logical day now, which the day's own page
        // then marks as today.
        let (status, headers, _) = send(&r, authed(get("/day")).body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let today = headers[header::LOCATION].to_str().unwrap().to_owned();
        let date = today.strip_prefix("/day/").expect("a day");
        assert!(date.parse::<jiff::civil::Date>().is_ok(), "{today}");
        let body = page(&r, &today).await;
        assert!(
            body.contains("<span aria-current=\"date\">Today</span>"),
            "{body}"
        );
        assert!(
            body.contains("<a href=\"/day\" data-go=\"d\">Today</a>"),
            "{body}"
        );
        let (status, _, body) = send(
            &r,
            authed(get("/day?date=soon")).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    });
}

#[test]
fn a_page_whose_every_panel_ran_out_of_time_keeps_its_frame_and_offers_each_again() {
    let r = reader();
    rt().block_on(async {
        for (path, panels) in [("/", 2), ("/day/2026-03-01", 4), ("/cost", 2)] {
            let (status, _, body) = send(
                &r,
                authed(get(path))
                    .header("x-polylogue-deadline-ms", "0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{path}: {body}");
            // Each section fails in its own place, under its own heading.
            assert_eq!(
                body.matches("<section class=\"panel\">").count() + usize::from(path == "/"),
                panels,
                "{path}: {body}"
            );
            assert_eq!(
                body.matches("This section could not be read").count(),
                panels,
                "{path}: {body}"
            );
            assert!(!body.contains("<h1>Read failed</h1>"), "{path}: {body}");
        }
        // Cost keeps its period links and scope editor on the way.
        let (_, _, body) = send(
            &r,
            authed(get("/cost?q=sessions"))
                .header("x-polylogue-deadline-ms", "0")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert!(body.contains("aria-label=\"Period\""), "{body}");
        assert!(body.contains("name=\"q\" value=\"sessions\""), "{body}");
        assert!(body.contains(">complete without a deadline</a>"), "{body}");
    });
}
