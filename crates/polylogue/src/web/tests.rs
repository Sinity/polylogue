//! The HTTP port over a real daemon on a temporary archive and home:
//! access rules, the reader's pages and its JSON API.

use super::*;
use crate::test_daemon::{self, TestDaemon};
use axum::body::{Body, to_bytes};
use axum::http::Request as Http;
use tower::ServiceExt;

const PORT: u16 = 8765;
const TOKEN: &str = "t0ken";

struct Reader {
    w: TestDaemon,
    web: Arc<Web>,
}

fn reader() -> Reader {
    let w = test_daemon::start("look at <script>alert(1)</script> & the parser");
    let web = Arc::new(Web {
        daemon: Arc::clone(&w.daemon),
        key: "abc123def456".into(),
        token: Some(TOKEN.into()),
        port: PORT,
    });
    Reader { w, web }
}

fn get(path: &str) -> axum::http::request::Builder {
    Http::get(path).header(header::HOST, format!("127.0.0.1:{PORT}"))
}

fn post(path: &str) -> axum::http::request::Builder {
    Http::post(path)
        .header(header::HOST, format!("127.0.0.1:{PORT}"))
        .header(
            header::CONTENT_TYPE,
            if path == "/auth" {
                "application/x-www-form-urlencoded"
            } else {
                "application/json"
            },
        )
}

fn authed(b: axum::http::request::Builder) -> axum::http::request::Builder {
    b.header(header::COOKIE, format!("polylogue_abc123def456={TOKEN}"))
}

fn setting_request(id: &str) -> String {
    serde_json::to_string(&command_surface::Request {
        operation: "set".into(),
        arguments: serde_json::json!({"key":"reading.alternates", "value":"[]"}),
        request_id: id.into(),
        deadline: command_surface::Deadline::Default,
        budget_tokens: Default::default(),
        cursor: None,
        fresh: false,
        format: Default::default(),
    })
    .unwrap()
}

fn html_elements<'a>(html: &'a str, opening: &str, closing: &str) -> Vec<&'a str> {
    let tag = closing
        .strip_prefix("</")
        .unwrap()
        .strip_suffix('>')
        .unwrap();
    let tag_open = format!("<{tag}");
    html.match_indices(opening)
        .map(|(start, _)| {
            // Read cards can nest sections inside an item.
            let mut depth = 0;
            let end = html[start..]
                .match_indices('<')
                .find_map(|(at, _)| {
                    let rest = &html[start + at..];
                    if rest.starts_with(&tag_open)
                        && matches!(rest.as_bytes().get(tag_open.len()), Some(b' ' | b'>'))
                    {
                        depth += 1;
                    } else if rest.starts_with(closing) {
                        depth -= 1;
                        if depth == 0 {
                            return Some(start + at + closing.len());
                        }
                    }
                    None
                })
                .expect("element closes");
            &html[start..end]
        })
        .collect()
}

fn linked_request(url: &str) -> RunnableRequest {
    assert!(url.starts_with("/rows?"), "{url}");
    let Query(pairs) = Query::<Vec<(String, String)>>::try_from_uri(&url.parse().unwrap()).unwrap();
    api::get_request(line_row(), &pairs).unwrap()
}

fn session_hrefs(html: &str) -> Vec<&str> {
    html.split("href=\"")
        .skip(1)
        .map(|value| value.split_once('"').unwrap().0)
        .filter(|href| href.starts_with("/s/"))
        .collect()
}

fn assert_reader_items(html: &str, page: &polylogue_model::read::ReadPage) {
    assert_eq!(html.matches("role=\"alert\"").count(), 0, "{html}");
    let expected =
        polylogue_render::html::reader_items(&page.document, Some(crate::commands::declarations()))
            .unwrap()
            .into_iter()
            .map(|section| section.into_string())
            .collect::<Vec<_>>();
    assert_eq!(
        html_elements(html, "<section class=\"read-item\"", "</section>"),
        expected
    );
}

fn assert_reader_navigation(html: &str, page: &polylogue_model::read::ReadPage) {
    let mut expected = String::from("<nav class=\"paging\" aria-label=\"Content pages\">");
    for (call, rel, label) in [
        (&page.document.footer.previous, "prev", "Previous"),
        (&page.document.footer.next, "next", "Next"),
    ] {
        if let Some(call) = call {
            let url =
                polylogue_render::ready::reader_url(crate::commands::declarations(), &call.request)
                    .unwrap();
            expected.push_str(&format!(
                "<a href=\"{}\" rel=\"{rel}\">{label}</a>",
                polylogue_render::html::escape(&url)
            ));
        }
    }
    expected.push_str("</nav>");
    assert_eq!(
        html_elements(html, "<nav class=\"paging\"", "</nav>"),
        [expected.as_str(), expected.as_str()]
    );
}

fn assert_copy_command(html: &str, command: &str) {
    assert!(html.contains("data-copy-forms="), "{html}");
    let actual = code_contents(html, "page-command");
    let (_, rest) = actual
        .split_once(" --request-id ")
        .expect("copy includes the request ID");
    let (id, _) = rest.split_once(' ').expect("copy has a selection");
    uuid::Uuid::parse_str(id).expect("generated request ID is a UUID");
    let (options, selection) = command
        .split_once(" -- ")
        .expect("expected command has a selection");
    assert_eq!(
        actual,
        format!(
            "polylogue --corpus CHOOSE{} --request-id {id} -- {selection}",
            options.strip_prefix("polylogue").unwrap()
        )
    );
    if html.contains("<code id=\"page-tool-call\">") {
        let call = code_contents(html, "page-tool-call");
        let (_, arguments) = call.split_once(' ').expect("tool and arguments");
        let arguments: Value = serde_json::from_str(arguments).unwrap();
        assert_eq!(
            arguments["request_id"], id,
            "both copy forms identify the same request"
        );
    }
}

fn code_contents(html: &str, id: &str) -> String {
    let text = html
        .split_once(&format!("<code id=\"{id}\">"))
        .expect("code block")
        .1
        .split_once("</code>")
        .unwrap()
        .0;
    unescape(text)
}

fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn command_request(command: &str) -> RunnableRequest {
    let shell = std::process::Command::new("sh")
        .args(["-c", &format!("printf '%s\\0' {command}")])
        .output()
        .unwrap();
    assert!(shell.status.success());
    let words = shell
        .stdout
        .strip_suffix(&[0])
        .unwrap()
        .split(|byte| *byte == 0)
        .map(|word| String::from_utf8(word.to_vec()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(&words[..3], ["polylogue", "--corpus", "CHOOSE"]);
    let parsed = crate::cli::line::parse(&words[3..], false).unwrap();
    parsed.sent().unwrap()
}

fn assert_read_command(html: &str, selection: &str) {
    let request = command_request(&code_contents(html, "page-command"));
    assert_eq!(request.operation, "rows");
    let rows: crate::protocol::line::Rows = serde_json::from_value(request.arguments).unwrap();
    assert_eq!(
        rows,
        crate::protocol::line::Rows {
            selection: Some(selection.into()),
            steps: vec![crate::protocol::verbs::Step::Read(Default::default())],
            ..Default::default()
        }
    );
}

fn own_origin(b: axum::http::request::Builder) -> axum::http::request::Builder {
    b.header(header::ORIGIN, format!("http://127.0.0.1:{PORT}"))
}

async fn send(r: &Reader, req: Http<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = router(Arc::clone(&r.web)).oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8_lossy(&body).into_owned();
    (status, headers, application_body(body))
}

/// Domain annotations use the payload; protocol tests inspect the wire envelope.
pub(super) fn application_body(body: String) -> String {
    let Ok(answer) = serde_json::from_str::<command_surface::Answer<serde_json::Value>>(&body)
    else {
        return body;
    };
    match answer {
        command_surface::Answer { outcome: command_surface::Outcome::Error(error), .. } => serde_json::json!({
            "error": error.code, "message": error.message,
            "detail": {"position": error.position, "suggestion": error.suggestion(), "hint": error.hint, "retryable": error.retryable},
        }).to_string(),
        answer => {
            let value = answer.value().unwrap();
            let value = match value["kind"].as_str() {
                Some("listing") => &value["reply"],
                Some("steps") => {
                    let step = &value["reply"]["steps"][0]["outcome"];
                    if step["status"] == "failed" {
                        return serde_json::json!({"error":step["error"]["code"],"message":step["error"]["message"]}).to_string();
                    }
                    &step["reply"]["reply"]
                },
                _ => value,
            };
            value.to_string()
        },
    }
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
}

#[test]
fn clean_http_stop_removes_its_access_files() {
    let daemon = test_daemon::start("Web shutdown");
    let directory = daemon
        .daemon
        .config
        .paths
        .runtime_dir(&daemon.daemon.archive.root);
    let runtime = directory.parent().unwrap();
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    // A loopback listener has no token to hand out.
    assert!(!directory.join("token").exists());
    for name in ["port", "origin"] {
        assert_eq!(
            std::fs::symlink_metadata(directory.join(name))
                .map(|metadata| metadata.is_file())
                .map_err(|error| error.kind()),
            Ok(true),
            "{name} while HTTP is running"
        );
    }
    server.shutdown().unwrap();
    assert!(runtime.is_dir());
    for name in ["port", "origin"] {
        assert_eq!(
            std::fs::symlink_metadata(directory.join(name))
                .map(|metadata| metadata.is_file())
                .map_err(|error| error.kind()),
            Err(std::io::ErrorKind::NotFound),
            "{name} after HTTP shutdown"
        );
    }
}

#[test]
fn access_rules() {
    let r = reader();
    rt().block_on(async {
        // DNS rebinding: another Host is refused before anything else.
        let req = Http::get("/")
            .header(header::HOST, "evil.example:8765")
            .body(Body::empty())
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::MISDIRECTED_REQUEST);

        // No token: a page sends the browser to sign in, the API refuses.
        let (s, h, _) = send(&r, get("/").body(Body::empty()).unwrap()).await;
        assert_eq!(s, StatusCode::SEE_OTHER);
        assert_eq!(h[header::LOCATION], "/auth");
        let req = get("/api/v1/status").body(Body::empty()).unwrap();
        let (s, h, body) = send(&r, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        // The API's refusal is the shared JSON error envelope with its code.
        assert_eq!(h[header::CONTENT_TYPE], "application/json");
        let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(answer["error"], "refused", "{body}");
        let req = get("/api/v1/status")
            .header(header::AUTHORIZATION, "Bearer nope")
            .body(Body::empty())
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::UNAUTHORIZED);

        // The cookie and the bearer header both work.
        let (s, h, _) = send(&r, authed(get("/")).body(Body::empty()).unwrap()).await;
        assert_eq!(s, StatusCode::OK);
        let csp = h[header::CONTENT_SECURITY_POLICY].to_str().unwrap();
        assert!(csp.contains("script-src 'self'"), "{csp}");
        assert!(h.get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
        let req = get("/api/v1/status")
            .header(header::AUTHORIZATION, format!("Bearer {TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::OK);
        // The scheme name is case-insensitive and extra spaces are allowed.
        for value in [format!("bearer {TOKEN}"), format!("Bearer   {TOKEN}")] {
            let req = get("/api/v1/status")
                .header(header::AUTHORIZATION, value)
                .body(Body::empty())
                .unwrap();
            assert_eq!(send(&r, req).await.0, StatusCode::OK);
        }

        // A write from another origin is refused even with the cookie.
        let req = authed(post("/api/v1/set"))
            .header(header::ORIGIN, "https://evil.example")
            .body(Body::from(setting_request("access-setting")))
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::FORBIDDEN);
        let req = own_origin(authed(post("/api/v1/set")))
            .body(Body::from(setting_request("access-setting")))
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::OK);

        // Excision is not offered over HTTP.
        let req = own_origin(authed(post("/api/v1/excise")))
            .body(Body::from(
                r#"{"target":"session:claude-code:s1","yes":true}"#,
            ))
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::NOT_FOUND);

        // Sign-in: the token buys the archive's cookie.
        let req = own_origin(post("/auth"))
            .body(Body::from(format!("token={TOKEN}")))
            .unwrap();
        let (s, h, _) = send(&r, req).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        let cookie = h[header::SET_COOKIE].to_str().unwrap();
        assert!(cookie.starts_with("polylogue_abc123def456="), "{cookie}");
        assert!(cookie.contains("SameSite=Strict") && cookie.contains("HttpOnly"));
        let req = own_origin(post("/auth"))
            .body(Body::from("token=wrong"))
            .unwrap();
        assert_eq!(send(&r, req).await.0, StatusCode::UNAUTHORIZED);
    });
}

#[test]
fn an_error_answer_never_carries_the_archive_path() {
    let root = std::path::Path::new("/home/op/archive");
    let failure = command_surface::Failure::new(
        command_surface::FailureKind::BadRequest,
        "cannot open /home/op/archive/index.db",
    )
    .with_hint("look in /home/op/archive");
    let answer = browser_response(
        command_surface::Answer::<Value>::error(failure).with_note("see /home/op/archive/log"),
        root,
    );
    assert_eq!(answer.envelope.notes, ["see [archive]/log"]);
    let command_surface::Outcome::Error(error) = answer.outcome else {
        panic!("the answer stays an error");
    };
    assert_eq!(error.message, "cannot open [archive]/index.db");
    assert_eq!(error.hint.as_deref(), Some("look in [archive]"));
}

#[test]
fn a_blank_search_returns_to_the_overview() {
    let r = reader();
    rt().block_on(async {
        let req = authed(get("/search?q=%20")).body(Body::empty()).unwrap();
        let (status, headers, _) = send(&r, req).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(headers[header::LOCATION], "/");
    });
}

#[test]
fn pages_and_api_never_carry_the_archive_path() {
    let r = reader();
    let root = r.web.daemon.archive.root.to_string_lossy().into_owned();
    r.w.wait_for(|status| status["caught_up"] == true);
    rt().block_on(async {
        let req = authed(get("/api/v1/status")).body(Body::empty()).unwrap();
        let (s, _, body) = send(&r, req).await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(v.get("archive").is_none(), "{body}");
        assert!(!body.contains(&root), "{body}");
        assert_eq!(v["store"]["messages"], 1);
        // The headline the daemon composed, as the socket gives it.
        let socket = crate::test_answers::ok(
            crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&r.web.daemon),
        );
        assert!(v["headline"]["line"].is_string(), "{body}");
        assert_eq!(v["headline"], socket["headline"], "{body}");
        let (_, _, page) = send(&r, authed(get("/")).body(Body::empty()).unwrap()).await;
        assert!(!page.contains(&root));
        assert!(page.contains("/s/claude-code%3As1"), "{page}");
    });
}

#[test]
fn the_session_page_escapes_archive_text_and_matches_the_socket() {
    let mut r = reader();
    // Signal commits advance the archive independently of this read comparison.
    r.w.pause_notices();
    let wait_for_runs = |expected| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let completed = r
                .w
                .daemon
                .reads
                .reader()
                .unwrap()
                .query(
                    "SELECT count(*) AS n FROM queries.query_run WHERE outcome_record IS NOT NULL",
                    &[],
                )
                .unwrap()[0]["n"]
                .as_u64()
                .unwrap();
            if completed == expected {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "expected {expected} completed read runs, found {completed}"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    rt().block_on(async {
        let (status, _, page) = send_html(&r, "/s/claude-code%3As1").await;
        assert_eq!(status, StatusCode::OK, "{page}");
        assert!(
            page.contains("&lt;script&gt;alert(1)&lt;/script&gt; &amp; the parser"),
            "{page}"
        );
        assert!(!page.contains("<script>alert"));
        assert_read_command(&page, "session:claude-code:s1");
        assert!(page.contains("/assets/shell.js"));
        // A first page records its run after answering. Finish the previous
        // reading before comparing the next reading's exact snapshot position.
        wait_for_runs(1);
        // A summary or search commit after the parse moves the index
        // position; take it once the loop is at rest.
        crate::test_daemon::wait_until_idle(&r.w.daemon);
        let api_read_position = {
            r.w.daemon
                .reads
                .reader()
                .unwrap()
                .read_position()
                .unwrap()
        };
        let api = read_page(&r, "session:claude-code:s1", &[]).await;
        assert_eq!(api.snapshot.read_position, api_read_position);
        wait_for_runs(2);
        crate::test_daemon::wait_until_idle(&r.w.daemon);
        let socket_read_position = {
            r.w.daemon
                .reads
                .reader()
                .unwrap()
                .read_position()
                .unwrap()
        };
        let socket = crate::test_answers::read(crate::test_daemon::Call::new("rows",
            serde_json::json!({"selection":"session:claude-code:s1","steps":[{"verb":"read","format":"json"}]})).answer(&r.web.daemon));
        assert_eq!(api.document.items, socket.document.items);
        assert_eq!(api.document.header, socket.document.header);
        assert_eq!(socket.snapshot.read_position, socket_read_position);
        let (status, _, page) = send_html(&r, "/s/claude-code%3Anope").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(page.contains("not_found"));
    });
}

#[test]
fn a_deadline_header_that_is_not_unix_milliseconds_is_refused() {
    let r = reader();
    rt().block_on(async {
        let req = authed(get("/api/v1/status"))
            .header("x-polylogue-deadline-ms", "soon")
            .body(Body::empty())
            .unwrap();
        let (s, _, body) = send(&r, req).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("x-polylogue-deadline-ms must be Unix milliseconds"),
            "{body}"
        );
    });
}

#[test]
fn search_renders_the_cli_answer_with_session_links() {
    let r = reader();
    rt().block_on(async {
        let req = authed(get("/search?q=parser")).body(Body::empty()).unwrap();
        let (s, _, page) = send(&r, req).await;
        assert_eq!(s, StatusCode::OK, "{page}");
        assert_eq!(page.matches("role=\"alert\"").count(), 0, "{page}");
        assert_eq!(session_hrefs(&page), ["/s/claude-code%3As1"]);
        assert_eq!(
            html_elements(&page, "<mark>", "</mark>"),
            ["<mark>parser</mark>"]
        );
        // The search page asks what every client asks, and its command
        // repeats the request; the reasons for the rows are one link away.
        // It adds the message count to the unit's own columns.
        assert_copy_command(&page, "polylogue --fields '+messages' -- parser");
        let href = page
            .split_once("\">Explain these rows</a>")
            .unwrap()
            .0
            .rsplit_once("href=\"")
            .unwrap()
            .1
            .replace("&amp;", "&");
        let why = linked_request(&href);
        assert_eq!(
            why.arguments,
            serde_json::json!({"selection":"parser", "why":true,"fields":["+messages"]})
        );
        let req = authed(get(&href)).body(Body::empty()).unwrap();
        let (status, _, explained) = send(&r, req).await;
        assert_eq!(status, StatusCode::OK, "{explained}");
        assert_eq!(
            command_request(&code_contents(&explained, "page-command")),
            why
        );
        let tool = code_contents(&explained, "page-tool-call");
        let (tool, arguments) = tool.split_once(' ').unwrap();
        let arguments: Value = serde_json::from_str(arguments).unwrap();
        assert_eq!(arguments["request_id"], why.request_id);
        assert_eq!(
            crate::commands::declarations()
                .parse_mcp_call(tool, arguments)
                .unwrap()
                .arguments,
            why.arguments
        );
        assert!(!explained.contains("Explain these rows"), "{explained}");
        // A query error shows its message with the failure status.
        let req = authed(get("/search?q=repo%3A%28"))
            .body(Body::empty())
            .unwrap();
        let (s, _, page) = send(&r, req).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(page.contains("role=\"alert\""), "{page}");
    });
}

/// `start --in chatgpt` over HTTP: a new web conversation drafted by the extension.
fn web_start(body: &serde_json::Value) -> axum::http::Request<Body> {
    own_origin(authed(post("/api/v1/start")))
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[test]
fn the_operator_queues_chat_actions_only_while_switched_on() {
    let r = reader();
    let body = serde_json::json!({
        "request_id": "draft-1",
        "in": "chatgpt",
        "text": "summarize this",
        "model": "GPT X",
    });
    rt().block_on(async {
        let (s, _, refused) = send(&r, web_start(&body)).await;
        assert_eq!(s, StatusCode::CONFLICT, "{refused}");
        assert!(refused.contains("browser_actions_off"));
        r.w.set("browser.actions", "on");
        let (s, _, created) = send(&r, web_start(&body)).await;
        assert_eq!(s, StatusCode::OK, "{created}");
        let v: serde_json::Value = serde_json::from_str(&created).unwrap();
        assert_eq!(v["action"]["status"], "queued");
        assert_eq!(v["action"]["submit"], false);
        // The same request again, as after a lost reply, is the same action.
        let (s, _, again) = send(&r, web_start(&body)).await;
        assert_eq!(s, StatusCode::OK);
        let again: serde_json::Value = serde_json::from_str(&again).unwrap();
        assert_eq!(again["action"]["id"], v["action"]["id"]);
        // The same request ID with other content is refused.
        let mut changed = body.clone();
        changed["text"] = "Different draft".into();
        let (s, _, raw) = send(&r, web_start(&changed)).await;
        assert_eq!(s, StatusCode::CONFLICT);
        assert!(raw.contains("conflict"), "{raw}");
    });
    assert_eq!(
        r.w.daemon
            .reads
            .reader()
            .unwrap()
            .chat_turns()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn web_start_needs_the_origin_and_token() {
    let r = reader();
    rt().block_on(async {
        let path = "/api/v1/start";
        assert_eq!(
            send(&r, own_origin(post(path)).body(Body::from("{}")).unwrap())
                .await
                .0,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            send(&r, authed(post(path)).body(Body::from("{}")).unwrap())
                .await
                .0,
            StatusCode::FORBIDDEN
        );
    });
}

#[test]
fn web_start_answer_preserves_draft_credentials_as_data() {
    let r = reader();
    r.w.set("browser.actions", "on");
    let text = format!("Keep this draft {}", "AKIAIOSFODNN7EXAMPLE");
    let body = serde_json::json!({"in":"chatgpt", "text":text, "model":"X"});
    rt().block_on(async {
        let (status, _, shown) = send(&r, web_start(&body)).await;
        assert_eq!(status, StatusCode::OK);
        let shown: serde_json::Value = serde_json::from_str(&shown).unwrap();
        assert_eq!(shown["action"]["text"], text);
    });
    let queued = r.w.daemon.reads.reader().unwrap().chat_turns().unwrap();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0].prepared.text, text);
}

#[test]
fn import_jobs_start_over_http_and_list_as_the_unit() {
    let r = reader();
    rt().block_on(async {
        let start = own_origin(authed(post("/api/v1/import")))
            .body(Body::from(r#"{"paths":["claude-ai"]}"#))
            .unwrap();
        let (s, _, started) = send(&r, start).await;
        assert_eq!(s, StatusCode::OK, "{started}");
        let started: serde_json::Value = serde_json::from_str(&started).unwrap();
        assert_eq!(started["job"]["status"], "waiting");
        let (s, _, listed) = send(
            &r,
            authed(get("/api/v1/rows?selection=import_jobs"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{listed}");
        let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
        // The test client hands back a listing's reply.
        assert_eq!(listed["rows"][0]["id"], started["job"]["id"]);
        assert_eq!(listed["rows"][0]["state"], "waiting");
    });
}

#[test]
fn every_http_command_is_served_and_nothing_else() {
    use crate::commands::COMMANDS;
    let r = reader();
    rt().block_on(async {
        for c in COMMANDS.iter() {
            let path = format!("/api/v1{}", c.http_path());
            let mut object = serde_json::Map::new();
            for argument in crate::commands::declarations()
                .cli_arguments(c.name)
                .unwrap()
                .into_iter()
                .filter(|argument| argument.required)
            {
                let value = match argument.kind {
                    command_surface::ValueKind::List(_) => {
                        serde_json::json!(["session:claude-code:s1"])
                    }
                    _ => serde_json::json!("claude-code:s1"),
                };
                object.insert(argument.spec.name, value);
            }
            let req = if c.writes {
                own_origin(authed(post(&path)))
                    .body(Body::from(serde_json::Value::Object(object).to_string()))
                    .unwrap()
            } else {
                let query: Vec<String> = object
                    .iter()
                    .map(|(k, v)| {
                        let v = v
                            .as_str()
                            .map_or_else(|| v[0].as_str().unwrap().to_owned(), str::to_owned);
                        format!("{k}={}", v.replace(':', "%3A"))
                    })
                    .collect();
                authed(get(&format!("{path}?{}", query.join("&"))))
                    .body(Body::empty())
                    .unwrap()
            };
            let (status, _, body) = send(&r, req).await;
            if c.http {
                // A 404 is an answer about an unknown ID, not a missing route.
                assert!(
                    status != StatusCode::NOT_FOUND
                        || body.contains("not_found")
                        || body.contains("\"error\":\"unknown_"),
                    "{path}: {status} {body}"
                );
                assert_ne!(status, StatusCode::METHOD_NOT_ALLOWED, "{path}");
                assert!(
                    !body.contains("has no argument") && !body.contains("needs `"),
                    "{path}: {body}"
                );
            } else {
                assert_eq!(status, StatusCode::NOT_FOUND, "{path} is served");
            }
        }
    });
}

#[test]
fn owned_http_shutdown_closes_partial_peers_and_releases_daemon() {
    use std::io::Write;
    let daemon = test_daemon::start("HTTP lifecycle fixture");
    let weak = Arc::downgrade(&daemon.daemon);
    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    let idle = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    let mut partial = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    partial
        .write_all(b"GET /api/v1/status HTTP/1.1\r\n")
        .unwrap();
    // Joining the worker requests a stop again. It must not restart the
    // drain timer or give partial requests a second grace period.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
    server.stop_by(deadline);
    server.shutdown().unwrap();
    assert_eq!(*server.stop.borrow(), Some(deadline));
    assert!(std::time::Instant::now() < deadline + std::time::Duration::from_secs(2));
    for mut peer in [idle, partial] {
        use std::io::Read;
        peer.set_read_timeout(Some(std::time::Duration::from_secs(1)))
            .unwrap();
        let mut response = Vec::new();
        if let Err(error) = peer.read_to_end(&mut response) {
            assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
        }
    }
    drop(daemon);
    assert!(weak.upgrade().is_none());
}

#[test]
fn application_shutdown_joins_http_handlers_while_all_reader_slots_remain_held() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let config = crate::test_daemon::empty_home(dir.path().to_owned(), 1);
    let mut runtime =
        crate::test_daemon::start_runtime(&dir.path().join("archive"), config).unwrap();
    let daemon = Arc::clone(&runtime.daemon);
    let reader = daemon.reads.reader().unwrap();
    assert_eq!(reader.query("SELECT 42 AS n", &[]).unwrap()[0]["n"], 42);
    let mut server = start_on(Arc::clone(&daemon), 0).unwrap();
    let mut peer = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    write!(
        peer,
        "GET /api/v1/status HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
        server.origin.port
    )
    .unwrap();
    runtime.stop_accepting();
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
    // A reader held across the stop ends with it.
    assert!(matches!(
        reader.query("SELECT 42 AS n", &[]),
        Err(polylogue_store::StoreError::Stopped)
    ));
}

#[test]
fn shutdown_cancels_a_started_http_read_before_joining_its_transport() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let config = crate::test_daemon::empty_home(dir.path().to_owned(), 1);
    let mut runtime =
        crate::test_daemon::start_runtime(&dir.path().join("archive"), config).unwrap();
    let mut server = start_on(Arc::clone(&runtime.daemon), 0).unwrap();
    let mut peer = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    let sql = "WITH%20RECURSIVE%20n(x)%20AS%20(SELECT%201%20UNION%20ALL%20SELECT%20x%2B1%20FROM%20n%20WHERE%20x%3C2000000000)%20SELECT%20count(*)%20FROM%20n";
    write!(
        peer,
        "GET /api/v1/dev/sql?statement={sql} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
        server.origin.port
    )
    .unwrap();
    assert!(
        runtime
            .daemon
            .reads
            .wait_for_checkouts(1.., std::time::Duration::from_secs(5)),
        "the HTTP read never took a reader"
    );
    runtime.stop_accepting();
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
    assert_eq!(runtime.daemon.reads.checked_out(), 0);
}

#[test]
fn a_request_the_stop_cancels_still_gets_its_reply_over_http() {
    use std::io::{Read, Write};
    let dir = tempfile::tempdir().unwrap();
    let mut config = crate::test_daemon::engine_config(dir.path().to_owned());
    config.roots.tool_dirs.clear();
    config.workers = 1;
    let mut runtime =
        crate::test_daemon::start_runtime(&dir.path().join("archive"), config).unwrap();
    let mut server = start_on(Arc::clone(&runtime.daemon), 0).unwrap();
    let mut peer = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
    let sql = "WITH%20RECURSIVE%20n(x)%20AS%20(SELECT%201%20UNION%20ALL%20SELECT%20x%2B1%20FROM%20n%20WHERE%20x%3C2000000000)%20SELECT%20count(*)%20FROM%20n";
    write!(peer, "GET /api/v1/dev/sql?statement={sql} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", server.origin.port).unwrap();
    assert!(
        runtime
            .daemon
            .reads
            .wait_for_checkouts(1.., std::time::Duration::from_secs(5)),
        "the HTTP read never took a reader"
    );
    // The read the reader serves is the admitted HTTP request's.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while runtime.daemon.requests.running() == 0 {
        assert!(
            std::time::Instant::now() < until,
            "the HTTP request was never admitted"
        );
        std::thread::yield_now();
    }
    runtime.stop_accepting();
    server.request_stop();
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
    peer.set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    let mut response = Vec::new();
    let read = peer.read_to_end(&mut response);
    let response = String::from_utf8_lossy(&response);
    assert!(read.is_ok(), "{read:?} after {response:?}");
    assert!(response.starts_with("HTTP/1.1 "), "{response}");
    assert!(response.contains("shutting_down"), "{response}");
}

#[test]
fn session_html_and_json_read_routes_preserve_stored_titles_and_message_content() {
    use std::io::Write;
    let r = reader();
    let literal = "AKIAIOSFODNN7EXAMPLE";
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(r.w.home.join(".claude/projects/-p/s1.jsonl"))
        .unwrap();
    writeln!(file,"{}",serde_json::json!({"type":"custom-title","sessionId":"s1","customTitle":format!("Synthetic title {literal}")})).unwrap();
    write!(
        file,
        "{}",
        polylogue_testkit::claude_user("u2", "s1", literal)
    )
    .unwrap();
    drop(file);
    r.w.wait_for(|status| {
        status["store"]["messages"] == 2 && status["store"]["search_pending"] == 0
    });
    rt().block_on(async {
        let (status, _, html) = send_html(&r, "/s/claude-code:s1").await;
        assert_eq!(status, StatusCode::OK, "{html}");
        assert!(html.contains(literal), "{html}");
        assert!(
            html.contains("Synthetic title AKIAIOSFODNN7EXAMPLE"),
            "{html}"
        );
        let page = read_page(&r, "session:claude-code:s1", &[]).await;
        let payload = serde_json::to_string(&page.document).unwrap();
        assert!(payload.contains(literal));
        assert!(payload.contains("Synthetic title AKIAIOSFODNN7EXAMPLE"));
        let invalid = read_url(
            "session:claude-code:s1",
            &[("view", "unsupported-synthetic-view")],
        );
        let (status, _, body) = send(&r, authed(get(&invalid)).body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    });
}

/// `/day/DATE` lists the sessions the day's query and its `month_day`
/// query return, each section with the line that reproduces it.
#[test]
fn day_page_equals_month_day_query() {
    let r = reader();
    rt().block_on(async {
        let rows = |selection: String| {
            let answer = crate::test_daemon::Call::new(
                "rows",
                serde_json::json!({ "selection": selection }),
            )
            .answer(&r.web.daemon);
            crate::protocol::into_value(answer).unwrap()["reply"].clone()
        };
        let sessions = rows("sessions".into());
        let id = sessions["rows"][0]["id"].as_str().unwrap().to_owned();
        let date = sessions["rows"][0]["last_active"].as_str().unwrap()[..10].to_owned();
        let (status, headers, html) = send(
            &r,
            authed(get(&format!("/day/{date}")))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{html}");
        assert_eq!(headers[header::CACHE_CONTROL], "no-store");
        let link = format!("/s/{}", web_shell::encode_url_component(&id));
        assert_eq!(date, "2026-03-01");
        let queries = [
            "sessions where since:2026-03-01 until:2026-03-01",
            "sessions where since:2026-03-01 until:2026-03-01 | measure usage",
            "messages where since:2026-03-01 until:2026-03-31 active:* | group by day(at) | count",
            "sessions where month_day:03-01 NOT (since:2026-03-01 until:2026-03-01)",
        ];
        let commands = html_elements(&html, r#"<p class="meta"><code>"#, "</p>");
        assert_eq!(commands.len(), queries.len(), "{html}");
        for (element, query) in commands.iter().zip(queries) {
            let command = element
                .split_once("<code>")
                .unwrap()
                .1
                .split_once("</code>")
                .unwrap()
                .0;
            let command = unescape(command);
            let request = command_request(&command);
            uuid::Uuid::parse_str(&request.request_id).unwrap();
            assert!(command.contains(&format!("--request-id {}", request.request_id)));
            assert_eq!(request.operation, "rows");
            assert_eq!(request.arguments, serde_json::json!({"selection": query}));
        }
        for (query, expected) in [(queries[0], true), (queries[3], false)] {
            let listed = rows(query.into());
            assert!(
                listed["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|row| row["id"] == id.as_str())
                    == expected,
                "{query}: {listed}"
            );
        }
        assert!(html.contains(&link), "{html}");
        assert!(
            !html
                .split_once("This day in other years")
                .unwrap()
                .1
                .contains(&link)
        );
        assert!(html.contains("type=\"date\"") && html.contains(">Today</a>"));
        let usage = rows(queries[1].into());
        assert!(
            html.contains(&polylogue_render::html::escape(
                &polylogue_render::measures::usage(&usage["data"])
            )),
            "{html}"
        );
        assert!(html.contains(&format!("href=\"/day/{date}\"")), "{html}");
        let (status, _, _) = send(
            &r,
            authed(get("/day/2023-02-29")).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    });
}

#[test]
fn cost_uses_public_accounting_and_session_scope() {
    let r = reader();
    rt().block_on(async {
        let (status, _, _) = send(&r, get("/cost").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        for (path, scope) in [
            // With no scope the view measures the last thirty days.
            ("/cost", "sessions where since:30d"),
            ("/cost?q=sessions", "sessions"),
            ("/cost?q=id%3Aclaude-code%3As1", "id:claude-code:s1"),
        ] {
            let (status, headers, html) =
                send(&r, authed(get(path)).body(Body::empty()).unwrap()).await;
            assert_eq!(status, StatusCode::OK, "{html}");
            assert_eq!(headers[header::CACHE_CONTROL], "no-store");
            let Ok(data) = crate::protocol::into_value(crate::test_daemon::Call::new("rows", serde_json::json!({"selection": format!("{scope} | measure usage")})).answer(&r.web.daemon)) else {
                panic!("usage failed")
            };
            let report =
                polylogue_render::html::escape(&polylogue_render::measures::usage(&data["reply"]["data"]));
            assert!(html.contains(&report), "{html}");
            assert!(html.contains("API-equivalent unknown"), "{html}");
            assert!(html.contains("Browse selected sessions"));
            // The full listing keeps the preview's columns, cost among them.
            let all = html.split("\">All sessions by cost").next().unwrap().rsplit("href=\"").next().unwrap();
            assert!(all.ends_with("&amp;fields=id&amp;fields=title&amp;fields=last_active&amp;fields=cost&amp;fields=tree_cost"), "{all}");
            assert_copy_command(
                &html,
                &format!(
                    "polylogue -- {}",
                    polylogue_render::shell_quote(&format!("{scope} | measure usage"))
                ),
            );
        }
        let (status, _, html) = send(
            &r,
            authed(get("/cost?q=messages")).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{html}");
        // Accounting is checked against the exact scoped cost report above;
        // the typed reading declares the session's lineage.
        use polylogue_model::read::{Card, ItemKind, ValueState};
        let items = read_items(&r, "session:claude-code:s1", &[("show", "inherited")]).await;
        assert!(items.iter().any(|item| matches!(&item.kind,
            ItemKind::Card { card } if matches!(card.as_ref(), Card::Session { session, lineage_complete, .. }
                if session.id.to_string()=="claude-code:s1" && lineage_complete==&ValueState::known(true)))));
        assert!(!items.iter().any(|item| matches!(item.kind, ItemKind::LinkIssue { .. })));
    });
}

#[test]
fn session_parent_links_are_scoped_and_missing_branch_point_stays_incomplete() {
    let r = reader();
    for (child, parent) in [
        ("child", "s1"),
        ("orphan", "missing"),
        ("other", "unrelated"),
    ] {
        let mut record: serde_json::Value = serde_json::from_str(&polylogue_testkit::claude_user(
            &format!("u-{child}"),
            child,
            "synthetic child",
        ))
        .unwrap();
        let input = if child == "orphan" {
            record["resumeSessionId"] = serde_json::json!(parent);
            format!("{record}\n")
        } else {
            let (uuid, text) = if child == "child" {
                ("u1", "look at <script>alert(1)</script> & the parser")
            } else {
                ("unrelated-prompt", "synthetic unrelated parent")
            };
            let mut copy: serde_json::Value = serde_json::from_str(
                &polylogue_testkit::claude_user(&format!("copy-{child}"), child, text),
            )
            .unwrap();
            copy["forkedFrom"] = serde_json::json!({"sessionId": parent, "messageUuid": uuid});
            format!("{copy}\n{record}\n")
        };
        std::fs::write(
            r.w.home.join(format!(".claude/projects/-p/{child}.jsonl")),
            input,
        )
        .unwrap();
    }
    r.w.wait_for(|status| status["store"]["messages"] == 5);
    rt().block_on(async {
        use polylogue_model::read::{Card, ItemKind, ParentIssue, ReadRecord, ValueState};
        let (status, _, html) = send_html(&r, "/s/claude-code:child?view=tree").await;
        assert_eq!(status, StatusCode::OK, "{html}");
        assert!(html.contains("href=\"/s/claude-code%3As1\""), "{html}");
        assert!(!html.contains("claude-code:other"), "{html}");
        let scoped=read_items(&r,"session:claude-code:child",&[("view","tree")]).await;
        let edges:Vec<_>=scoped.iter().filter_map(|item| match &item.kind {
            ItemKind::Card {card} => match card.as_ref() { Card::LinkEdge {from,to,relation,reason,..} => Some((from.as_str(),to.as_str(),relation.as_str(),reason.as_deref())), _=>None }, _=>None,
        }).collect();
        assert_eq!(edges,[("session:claude-code:s1","session:claude-code:child","fork",None)]);
        // The source's fork marker and branch point are stored link facts, not invented HTML text.
        let path=read_url("session:claude-code:child",&[("view","tree"),("delivery","stream")]);
        let (status,_,body)=send(&r,authed(get(&path)).body(Body::empty()).unwrap()).await;
        assert_eq!(status,StatusCode::OK,"{body}");
        let frames=command_surface::SseDecoder::new().push(body.as_bytes()).unwrap();
        assert_eq!(frames.first().unwrap().event,"begin");
        assert_eq!(frames.iter().filter(|frame|frame.event=="complete").count(),1);
        assert_eq!(frames.last().unwrap().event,"answer");
        let links:Vec<_>=frames.iter().filter(|frame|frame.event=="record").filter_map(|frame| {
            match serde_json::from_str::<ReadRecord>(&frame.data).unwrap() {
                ReadRecord::Original {record,..} => match *record {polylogue_model::bundle::Record::Link(row)=>Some(row.link),_=>None}, _=>None,
            }
        }).collect();
        assert_eq!(links.len(),1);
        assert_eq!(links[0].parent.to_string(),"claude-code:s1");
        assert_eq!(links[0].child.to_string(),"claude-code:child");
        assert_eq!(links[0].kind,polylogue_model::LinkKind::Fork);
        assert_eq!(links[0].branch_point.as_ref().unwrap().to_string(),"claude-code:u1");
        assert_eq!(links[0].evidence,"forkedFrom");
        let (status, _, html) = send_html(&r, "/s/claude-code:orphan?view=tree").await;
        assert_eq!(status, StatusCode::OK, "{html}");
        assert!(html.contains("href=\"/s/claude-code%3Amissing\""), "{html}");
        let items=read_items(&r,"session:claude-code:orphan",&[("show","inherited")]).await;
        let issues:Vec<_>=items.iter().filter_map(|item|match &item.kind {ItemKind::LinkIssue {issue}=>Some(issue.clone()),_=>None}).collect();
        assert_eq!(issues,[ParentIssue::MissingBranchPoint {child:polylogue_model::SessionId::parse("claude-code:orphan").unwrap(),parent:polylogue_model::SessionId::parse("claude-code:missing").unwrap(),branch_point:None}]);
        assert_eq!(serde_json::to_value(&issues[0]).unwrap()["kind"],"missing_branch_point");
        assert!(items.iter().any(|item|matches!(&item.kind,ItemKind::Card {card} if matches!(card.as_ref(),Card::Session {lineage_complete,..} if lineage_complete==&ValueState::known(false)))));
        let (status,_,html)=send_html(&r,"/s/claude-code:orphan?show=inherited").await;
        assert_eq!(status,StatusCode::OK,"{html}");
        assert!(html.contains("Parents incomplete"),"{html}");

    });
}

#[test]
fn cost_is_served_through_the_owned_loopback_http_listener() {
    use std::io::{Read, Write};
    let r = reader();
    let mut server = start_on(Arc::clone(&r.web.daemon), 0).unwrap();
    let exchange = |request: &str| {
        let mut peer = std::net::TcpStream::connect(("127.0.0.1", server.origin.port)).unwrap();
        write!(peer, "{request}").unwrap();
        let mut response = String::new();
        peer.read_to_string(&mut response).unwrap();
        response
    };
    // The peer check is the guard on loopback: no sign-in, no credential.
    let port = server.origin.port;
    let signin = exchange(&format!(
        "GET /auth HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    ));
    assert!(signin.starts_with("HTTP/1.1 303"), "{signin}");
    assert!(
        signin.to_ascii_lowercase().contains("\r\nlocation: /\r\n"),
        "{signin}"
    );
    let rebound = exchange(&format!(
        "GET /cost HTTP/1.1\r\nHost: evil.example:{port}\r\nConnection: close\r\n\r\n"
    ));
    assert!(rebound.starts_with("HTTP/1.1 421"), "{rebound}");
    let foreign = exchange(&format!(
        "POST /api/v1/set HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    ));
    assert!(foreign.starts_with("HTTP/1.1 403"), "{foreign}");
    let response = exchange(&format!(
        "GET /cost?q=id%3Aclaude-code%3As1 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    ));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains("0 known response records"), "{response}");
    assert!(response.contains("API-equivalent unknown"), "{response}");
    assert!(response.contains("Browse selected sessions"), "{response}");
    server.shutdown().unwrap();
}

#[test]
fn priced_usage_and_drilldown_keep_selected_sessions() {
    use std::io::Write;
    let r = reader();
    let assistant = |session: &str, input: u64| {
        let mut record: serde_json::Value =
            serde_json::from_str(&polylogue_testkit::claude_assistant(
                &format!("a-{session}"),
                session,
                "Synthetic priced response",
            ))
            .unwrap();
        record["message"]["model"] = "claude-opus-4-1".into();
        record["message"]["usage"] = serde_json::json!({
            "input_tokens": input, "output_tokens": 0,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
        });
        format!("{record}\n")
    };
    std::fs::OpenOptions::new()
        .append(true)
        .open(r.w.home.join(".claude/projects/-p/s1.jsonl"))
        .unwrap()
        .write_all(assistant("s1", 1_000_000).as_bytes())
        .unwrap();
    std::fs::write(
        r.w.home.join(".claude/projects/-p/other.jsonl"),
        assistant("other", 2_000_000),
    )
    .unwrap();
    r.w.wait_for(|status| status["store"]["messages"] == 3);
    rt().block_on(async {
        let (status, _, page) = send(
            &r,
            authed(get("/cost?q=id%3Aclaude-code%3As1"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{page}");
        let (status, _, api) = send(
            &r,
            authed(get(
                "/api/v1/rows?selection=id%3Aclaude-code%3As1%20%7C%20measure%20usage",
            ))
            .body(Body::empty())
            .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{api}");
        let api: serde_json::Value = serde_json::from_str(&api).unwrap();
        let usage = &api["data"];
        assert_eq!(usage["sessions"], 1);
        assert_eq!(usage["messages"], 1);
        assert_eq!(usage["tokens"]["input"]["tokens"], 1_000_000);
        assert_eq!(usage["api_cost"]["known"]["nusd"], 15_000_000_000_i64);
        assert_eq!(usage["api_cost"]["priced_messages"], 1);
        assert_eq!(usage["api_cost"]["unpriced_messages"], 0);
        assert_eq!(usage["by_model"][0]["model"], "claude-opus-4-1");
        assert_eq!(usage["by_model"][0]["messages"], 1);
        assert_eq!(
            usage["by_model"][0]["api_cost"]["known"]["nusd"],
            15_000_000_000_i64
        );
        assert!(page.contains("API-equivalent $15.00"), "{page}");
        assert!(page.contains("1 known response records"), "{page}");
        assert!(
            page.contains("1 responses in 1 sessions · input 1.0M · cached"),
            "{page}"
        );
        assert!(
            page.contains("href=\"/search?q=id%3Aclaude-code%3As1\">Browse selected sessions"),
            "{page}"
        );
        let (status, _, selected) = send(
            &r,
            authed(get("/search?q=id%3Aclaude-code%3As1"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{selected}");
        assert!(
            selected.contains("href=\"/s/claude-code%3As1\""),
            "{selected}"
        );
        assert!(!selected.contains("claude-code:other"), "{selected}");
    });
}

mod documents;
mod frame;

mod pages;

mod authorship;
mod content;
mod notes;
mod place;
mod search_api;
mod stops;
mod tls;

fn read_url(target: &str, extra: &[(&str, &str)]) -> String {
    let encode = web_shell::encode_url_component;
    let mut path = format!("/api/v1/rows?steps=read&selection={}", encode(target));
    for (key, value) in extra {
        path.push('&');
        path.push_str(&encode(key));
        path.push('=');
        path.push_str(&encode(value));
    }
    path
}
/// The reader's HTML for `path`: an API read path is shown at its reader route.
async fn send_html(r: &Reader, path: &str) -> (StatusCode, HeaderMap, String) {
    let mut path = path
        .strip_prefix("/api/v1")
        .filter(|path| path.starts_with("/rows"))
        .unwrap_or(path)
        .to_owned();
    for _ in 0..4 {
        let reply = send(
            r,
            authed(get(&path))
                .header(header::ACCEPT, "text/html")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        if reply.0 == StatusCode::TEMPORARY_REDIRECT || reply.0 == StatusCode::SEE_OTHER {
            path = reply.1[header::LOCATION].to_str().unwrap().to_owned();
            assert!(path.starts_with('/') && !path.starts_with("//"));
        } else {
            return reply;
        }
    }
    panic!("object URL redirect loop")
}
async fn read_page(
    r: &Reader,
    target: &str,
    extra: &[(&str, &str)],
) -> polylogue_model::read::ReadPage {
    let path = read_url(target, extra);
    let (status, _, body) = send(r, authed(get(&path)).body(Body::empty()).unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    serde_json::from_str(&body).unwrap()
}
async fn follow_read(
    r: &Reader,
    call: &polylogue_model::read::ReadyCall,
) -> polylogue_model::read::ReadPage {
    let path =
        polylogue_render::ready::http_url(crate::commands::declarations(), &call.request).unwrap();
    let (status, _, body) = send(r, authed(get(&path)).body(Body::empty()).unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    serde_json::from_str(&body).unwrap()
}

async fn read_items(
    r: &Reader,
    target: &str,
    extra: &[(&str, &str)],
) -> Vec<polylogue_model::read::ReadItem> {
    let mut items = polylogue_testkit::read::Items::default();
    let mut calls = std::collections::BTreeSet::new();
    let mut page = read_page(r, target, extra).await;
    loop {
        items.extend(&page.document.items);
        let Some(next) = page.document.footer.next.as_ref() else {
            break;
        };
        assert!(
            calls.insert(serde_json::to_string(&next.request).unwrap()),
            "repeated continuation"
        );
        assert!(
            !page.document.items.is_empty(),
            "continuation without item progress"
        );
        page = follow_read(r, next).await;
    }
    items.finish()
}

mod failure_pages;

#[test]
fn reader_address_operation_requires_a_running_web_listener() {
    let daemon = test_daemon::start("Reader address fixture");
    let ask = || {
        serde_json::to_value(
            crate::test_daemon::Call::new("internal reader-url", serde_json::json!({}))
                .answer(&daemon.daemon),
        )
        .unwrap()
    };
    let refused = serde_json::json!({
        "name": "reader_not_running", "fields": {}
    });
    let answer = ask();
    assert_eq!(answer["outcome"], "error");
    assert_eq!(answer["error"]["code"], "reader_unavailable");
    assert_eq!(answer["error"]["reason"], refused);
    assert_eq!(
        answer["error"]["message"],
        "the reader is not running; start it with `polylogue web`"
    );

    let mut server = start_on(Arc::clone(&daemon.daemon), 0).unwrap();
    let directory = daemon
        .daemon
        .config
        .paths
        .runtime_dir(&daemon.daemon.archive.root);
    assert!(!directory.join("token").exists());
    let answer = ask();
    assert_eq!(answer["outcome"], "ok");
    assert_eq!(
        answer["value"],
        serde_json::json!({
            "url": format!("http://127.0.0.1:{}/", server.origin.port)
        })
    );
    let page = serde_json::to_value(
        crate::test_daemon::Call::new(
            "internal reader-url",
            serde_json::json!({"session": "claude-code:s1"}),
        )
        .answer(&daemon.daemon),
    )
    .unwrap();
    assert_eq!(
        page["value"]["url"],
        format!("http://127.0.0.1:{}/s/claude-code:s1", server.origin.port)
    );
    server.shutdown().unwrap();
    assert_eq!(ask()["error"]["reason"], refused);
}

#[test]
fn pending_summaries_keep_status_busy_across_socket_mcp_and_http() {
    let r = reader();
    let daemon = &r.w;
    daemon.wait_for(|s| s["caught_up"] == true);
    let d = &daemon.daemon;
    let pause = d.writer().pause_summary_for_test();
    std::fs::write(
        daemon.home.join(".claude/projects/-p/second.jsonl"),
        polylogue_testkit::claude_user("second", "second", "new session"),
    )
    .unwrap();
    pause.wait().unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let socket = loop {
        let seen = d.status.changes();
        let reply = test_daemon::Call::new("status", serde_json::json!({})).answer(d);
        if reply.value().unwrap()["store"]["summaries_pending"] == 1 {
            break reply;
        }
        assert!(std::time::Instant::now() < until, "{reply:?}");
        d.status.wait_past(seen, until, None);
    };
    let archive = polylogue_store::paths::HomePaths::of(&d.archive.root);
    let mcp = crate::mcp::tests::structured_call_as(
        &archive,
        "status",
        serde_json::Map::new(),
        "status-pending",
    );
    let (code, _, body) = rt().block_on(send(
        &r,
        authed(get("/api/v1/status")).body(Body::empty()).unwrap(),
    ));
    let (_, _, page) = rt().block_on(send(&r, authed(get("/")).body(Body::empty()).unwrap()));
    pause.release();
    assert_eq!(code, StatusCode::OK);
    assert!(
        page.contains("Last summaries · messages 1 · tool calls 0"),
        "{page}"
    );
    assert_eq!(socket.exit_code(), 0, "{socket:?}");
    assert_eq!(mcp.exit_code(), 0, "{mcp:?}");
    let http: serde_json::Value = serde_json::from_str(&body).unwrap();
    for s in [socket.value().unwrap(), mcp.value().unwrap(), &http] {
        assert_eq!(s["caught_up"], false);
        assert_eq!(s["headline"]["state"], "working");
        assert_eq!(s["store"]["last_summaries"]["messages"], 1);
        assert!(s["store"].get("messages").is_none());
        assert!(s["store"].get("tool_calls").is_none());
    }
    daemon.wait_for(|s| s["caught_up"] == true && s["store"]["messages"] == 2);
}

fn reader_warning(prefix: &str) -> bool {
    use polylogue_store::log::{KEPT, Priority, recent};
    recent(KEPT)
        .iter()
        .any(|record| record.priority == Priority::Warning && record.text.starts_with(prefix))
}

#[test]
fn failed_accept_is_reported() {
    use std::os::fd::OwnedFd;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let local = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let control = std::net::TcpStream::from(OwnedFd::from(listener.try_clone().unwrap()));
        let inner = tokio::net::TcpListener::from_std(listener).unwrap();
        control.shutdown(std::net::Shutdown::Both).unwrap();
        let warning = "web reader accept failed: ";
        assert!(!reader_warning(warning));
        let _reader: OwnerListener =
            OwnerListener::start(inner, local, 0, Default::default(), None, None);
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !reader_warning(warning) {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the failed accept should emit a warning");
    });
}

#[test]
fn failed_connection_registration_is_reported() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (stream, _) = listener.accept().unwrap();
    stream.set_nonblocking(true).unwrap();
    let handle = runtime.handle().clone();
    let _entered: tokio::runtime::EnterGuard<'_> = handle.enter();
    let stream = tokio::net::TcpStream::from_std(stream).unwrap();
    drop(runtime);
    let error = connection::Connection::new(connection::Stream::Plain(stream), Default::default())
        .err()
        .expect("registration on a stopped runtime should fail");
    assert!(reader_warning(&format!(
        "web reader connection setup failed: {error}"
    )));
}
