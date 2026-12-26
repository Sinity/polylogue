use super::*;

#[test]
fn unknown_paths_have_a_reader_page() {
    let r = reader();
    rt().block_on(async {
        let (status, headers, body) =
            send(&r, authed(get("/nosuch")).body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers[header::CONTENT_TYPE], "text/html; charset=utf-8");
        assert!(
            body.contains(
                "<p>/nosuch is not a page. Use Home, Search or Cost in the navigation.</p>"
            )
        );
        assert!(body.contains("href=\"/cost\""));
        assert!(body.contains("href=\"/search\""));
    });
}

#[test]
fn a_late_reader_page_keeps_the_deadline_hint_and_next_command() {
    let r = reader();
    rt().block_on(async {
        let (status, _, body) = send(
            &r,
            authed(get("/rows?selection=sessions"))
                .header("x-polylogue-deadline-ms", "0")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
        let (id, _) = body.split_once("Command: <code>polylogue --request-id ")
            .expect("failed command with request identity").1.split_once(' ').unwrap();
        uuid::Uuid::parse_str(id).expect("generated request ID");
        assert!(
            body.contains("<p>the read deadline was exceeded</p>"),
            "{body}"
        );
        assert!(
            body.contains("<p>rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session</p>"),
            "{body}"
        );
        let link = body.split_once("\">complete without a deadline</a>").unwrap().0
            .rsplit_once("href=\"").unwrap().1;
        assert!(link.split("&amp;").any(|arg| arg == format!("request_id={id}")), "{link}");
        // The rerun is a link to follow, with the line to type beside it.
        assert!(
            body.contains(&format!(
                "\">complete without a deadline</a> <code>polylogue --request-id {id} --deadline none -- sessions</code>"
            )),
            "{body}"
        );
        assert!(
            body.contains(&format!("Command: <code>polylogue --request-id {id} -- sessions</code>")),
            "{body}"
        );
    });
}

#[test]
fn stale_sign_in_keeps_the_requested_session() {
    let r = reader();
    rt().block_on(async {
        let (status, headers, _) = send(&r, get("/s/claude-code:s1?view=dialogue")
            .header(header::COOKIE, "polylogue_abc123def456=stale").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(headers[header::LOCATION], "/auth");
        let next_cookie = headers[header::SET_COOKIE].to_str().unwrap();
        assert_eq!(next_cookie, "polylogue_abc123def456_page=%2Fs%2Fclaude-code%3As1%3Fview%3Ddialogue; Path=/auth; HttpOnly; SameSite=Strict");
        let (_, _, body) = send(&r, get(headers[header::LOCATION].to_str().unwrap()).body(Body::empty()).unwrap()).await;
        assert!(body.contains("Sign-in is needed. The daemon may have restarted. Run <code>polylogue web</code> again to sign in and return to your page."));
        let (status, signed_in, _) = send(&r, own_origin(post("/auth"))
            .header(header::COOKIE, next_cookie.split(';').next().unwrap())
            .body(Body::from(format!("token={TOKEN}"))).unwrap()).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert_eq!(signed_in["x-polylogue-return-to"], "%2Fs%2Fclaude-code%3As1%3Fview%3Ddialogue");
        assert_eq!(signed_in.get_all(header::SET_COOKIE).iter().nth(1).unwrap(), "polylogue_abc123def456_page=; Path=/auth; HttpOnly; SameSite=Strict; Max-Age=0");
        let token_cookie = signed_in[header::SET_COOKIE].to_str().unwrap().split(';').next().unwrap();
        let (status, _, body) = send(&r, get("/s/claude-code:s1?view=dialogue")
            .header(header::COOKIE, token_cookie).body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    });
}

#[test]
fn partial_pages_show_all_missing_reasons_notes_and_next_calls() {
    let answer = command_surface::Answer {
        outcome: command_surface::Outcome::Degraded {
            value: serde_json::json!({"reply":{"columns":[],"rows":[],"count":0}}),
            missing: vec![
                "The index is catching up.".into(),
                "Usage is unavailable.".into(),
            ],
        },
        envelope: command_surface::Envelope {
            notes: vec!["Counts are lower bounds.".into()],
            ..Default::default()
        },
    }
    .with_next(
        "Read sessions",
        command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection":"sessions"}),
            "next",
        ),
    );
    let response = answer_page(&maud::html! {}, &[(&answer, "polylogue sessions")], || {
        crate::web::pages::search(
            "sessions",
            &answer.value().unwrap()["reply"],
            &answer.envelope.next,
            "",
            "polylogue sessions",
        )
    });
    rt().block_on(async {
        assert_eq!(response.status(), StatusCode::OK);
        let body = String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        assert!(body.contains("<p>Partial results</p><ul><li>The index is catching up.</li><li>Usage is unavailable.</li></ul>"), "{body}");
        assert!(body.contains("<p class=\"note\">Counts are lower bounds.</p>"));
        assert!(
            body.contains(concat!(
                "<p><a class=\"follow\" href=\"/rows?operation=rows&amp;arguments=%7B%22selection%22%3A%22sessions%22%7D&amp;request_id=next\">Read sessions</a> ",
                "<code>polylogue --request-id next -- sessions</code></p>"
            )),
            "{body}"
        );
    });
}

#[test]
fn listings_and_read_pages_name_an_unparsed_file() {
    use polylogue_store::fault::{self, Action};
    use std::time::{Duration, Instant};

    let r = reader();
    let d = &r.w.daemon;
    // Let capture commit and keep that input unparsed for every route.
    // A running parser could otherwise advance past the measured counts.
    fault::clear();
    fault::arm("parse", "pending.jsonl", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let origin = "synthetic-unregistered";
    let mut batch = polylogue_store::fixture::writer::step(
        origin,
        origin,
        "/home/op/unknown.jsonl",
        Default::default(),
        0,
        0,
    );
    let unknown = b"unknown format\n";
    batch.length = unknown.len() as u64;
    batch.parse.clear();
    let prepared = d.archive.prepare_bytes(unknown.as_slice()).unwrap();
    d.writer().store_bytes(prepared, batch).unwrap();
    let path = r.w.dir.path().join("pending.jsonl");
    std::fs::write(
        &path,
        polylogue_testkit::claude_user("pending", "s-pending", "not parsed yet"),
    )
    .unwrap();
    std::fs::rename(path, r.w.home.join(".claude/projects/-p/pending.jsonl")).unwrap();
    fault::wait_held();

    // Wait for the status worker's own publication, including the unknown
    // origin. A second refresh here could race an older in-flight sample.
    let commits = d.writer().commits_made();
    let until = Instant::now() + Duration::from_secs(30);
    let mut seen = d.status.changes();
    while d.status_snapshot.due_at(commits).is_some() {
        assert!(Instant::now() < until, "status did not cover capture");
        seen = d.status.wait_past(seen, until, None);
    }
    rt().block_on(async {
        for path in [
            "/search?q=sessions",
            "/rows?selection=sessions",
            "/s/claude-code:s1",
            "/cost",
            "/day/2026-03-01",
            "/",
        ] {
            let (status, _, body) = send(&r, authed(get(path)).body(Body::empty()).unwrap()).await;
            assert_eq!(status, StatusCode::OK, "{path}: {body}");
            let details = body
                .split_once("aria-label=\"Answer details\">")
                .unwrap()
                .1
                .split_once("</section>")
                .unwrap()
                .0;
            assert!(
                details.contains("<p>Partial results</p>"),
                "{path}: {details}"
            );
            // A file of an origin this version does not know is a status
            // problem, which only the overview (status) shows.
            assert_eq!(
                details.contains("<li>1 stored file is of an origin this version does not know (synthetic-unregistered); a newer Polylogue stored them</li>"),
                path == "/",
                "{path}: {details}"
            );
            // Work still to do makes a listing partial, and is no status
            // problem: the overview says it at the sessions it lists.
            let waiting = "<li>1 file is stored but not parsed yet; it is being parsed now, newest first</li>";
            assert_eq!(details.contains(waiting), path != "/", "{path}: {details}");
            assert!(body.contains(waiting), "{path}: {body}");
        }
    });
    drop(release);
    drop(r);
    fault::clear();
}

#[test]
fn a_failed_search_or_cost_page_keeps_what_the_user_asked() {
    let r = reader();
    rt().block_on(async {
        for (path, kept) in [
            (
                "/cost?q=repo%3Asynthetic",
                "<input id=\"scope\" name=\"q\" value=\"repo:synthetic\">",
            ),
            ("/search?q=neutral%20words", "value=\"neutral words\""),
        ] {
            let (status, _, body) = send(
                &r,
                authed(get(path))
                    .header("x-polylogue-deadline-ms", "0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{path}: {body}");
            assert!(body.contains(kept), "{path}: {body}");
        }
    });
}

#[test]
fn failure_pages_show_the_suggested_shorter_period() {
    let failure = crate::protocol::failure(
        polylogue_model::Code::DeadlineExceeded,
        "the read deadline was exceeded",
    )
    .with_hint("restrict the query to a shorter time range or one session")
    .with_suggestion(command_surface::Suggestion::Query(
        "sessions since:7d".into(),
    ));
    let answer = Answer::<Value>::error(failure);
    let status = Answer::ok(Value::Null);
    let response = answer_page(
        &maud::html! {},
        &[
            (&status, "polylogue status"),
            (&answer, "polylogue -- sessions"),
        ],
        no_view,
    );
    rt().block_on(async {
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        let body = String::from_utf8(
            to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(body.contains("data-copy-forms="), "{body}");
        assert!(body.contains(r#"<code id="page-command">polylogue -- sessions</code>"#), "{body}");
        assert!(body.contains("<p><code>deadline_exceeded</code></p>"));
        assert!(body.contains("<p>restrict the query to a shorter time range or one session</p>"));
        assert!(body.contains("<p>Try <a href=\"/search?q=sessions%20since%3A7d\"><code>sessions since:7d</code></a></p>"));
    });
}

#[test]
fn failed_search_commands_keep_option_words_in_the_selection() {
    let r = reader();
    rt().block_on(async {
        let (status, _, body) = send(
            &r,
            authed(get("/search?q=--bad%20%28"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_copy_command(&body, "polylogue --fields '+messages' -- '--bad ('");
    });
}
