//! A dashboard has a primary answer (the HTTP status and footer) and
//! independently addressable sections. Non-browser readers get all sections.
use super::*;
use pages::{Page, Section};

async fn dashboard<const N: usize>(
    web: Arc<Web>,
    lifetime: Lifetime,
    headers: HeaderMap,
    mut page: Page,
    queries: [(&str, ViewRequest); N],
    render: impl Fn(usize, &Asked) -> String,
) -> HttpResponse {
    let fragment = headers.get("x-polylogue-panel");
    let deferred = headers
        .get("sec-fetch-dest")
        .is_some_and(|dest| dest == "document");
    let mut tasks = tokio::task::JoinSet::new();
    let mut parts = Vec::new();
    for (index, (name, request)) in queries.into_iter().enumerate() {
        let run = fragment.map_or(!deferred || index == 0, |target| target == name);
        if run {
            let web = web.clone();
            let lifetime = lifetime.clone();
            tasks.spawn(async move { (index, ask(&web, &lifetime, request).await) });
        }
        parts.push(
            maud::html! {
                div data-panel=(name) aria-busy="true" role="status" { "Loading " (name) "…" }
            }
            .into_string(),
        );
    }
    if tasks.is_empty() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let mut strip = maud::html! {};
    let mut status = StatusCode::OK;
    while let Some(done) = tasks.join_next().await {
        let Ok((index, asked)) = done else {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        };
        let mut content = render(index, &asked);
        if index == 0 || fragment.is_some() {
            status = answer_status(&asked.answer);
        }
        if fragment.is_some() {
            if index == N - 1 && page.section == Some(Section::Home) {
                content = maud::html! { (pages::status_strip(&asked.answer)) template { (maud::PreEscaped(content)) } }.into_string();
            }
            return (
                status,
                [("x-polylogue-panel", "ready")],
                Html(polylogue_render::terminal::escape(&content)),
            )
                .into_response();
        }
        if index == 0 && page.section != Some(Section::Home) {
            page.command = asked.command;
            page.tool_call = asked.tool_call;
        }
        if index == N - 1 {
            strip = pages::status_strip(&asked.answer);
        }
        parts[index] = content;
    }
    if deferred {
        strip = maud::html! { span data-panel="status" aria-busy="true" { "Checking status…" } };
        parts.pop();
        if page.section == Some(Section::Home) {
            parts.push("<div id=\"overview\"></div>".into());
        }
    } else if page.section != Some(Section::Home) {
        parts.pop();
    }
    page.body = maud::html! { (page.body) (maud::PreEscaped(parts.concat())) };
    (status, Html(page.render(&strip))).into_response()
}

pub(super) async fn home(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    headers: HeaderMap,
) -> HttpResponse {
    let zone = web
        .daemon
        .config
        .standalone_day()
        .map_or(jiff::tz::TimeZone::UTC, |day| day.zone().clone());
    let sessions = |query| listing(query, Some(pages::RECENT_SESSIONS), &[]);
    let page = pages::layout(
        "Home",
        "",
        "polylogue",
        "<h1 class=\"visually-hidden\">Home</h1>",
    )
    .in_section(Section::Home);
    dashboard(
        web,
        lifetime,
        headers,
        page,
        [
            (
                "recent",
                ViewRequest::Listing(Rows::recent(pages::RECENT_SESSIONS)),
            ),
            ("waiting", sessions(pages::WAITING)),
            ("running", sessions(pages::RUNNING)),
            ("status", ViewRequest::Status),
        ],
        |i, a| match i {
            0 => pages::section("Recent", &a.listed(), true),
            1 => pages::section("Waiting on you", &a.listed(), false),
            2 => pages::section("Running", &a.listed(), false),
            _ => pages::overview(&a.listed(), &zone),
        },
    )
    .await
}

pub(super) async fn cost(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    Query(p): Query<CostQuery>,
    headers: HeaderMap,
) -> HttpResponse {
    let scope = if p.q.trim().is_empty() {
        pages::DEFAULT_SCOPE
    } else {
        p.q.trim()
    };
    let [usage, daily, expensive] = pages::cost_queries(scope);
    let scope = access::scrub(scope, &web.daemon.archive.root);
    let page = pages::layout("Cost", "", "", &pages::cost_form(&scope)).in_section(Section::Cost);
    dashboard(
        web,
        lifetime,
        headers,
        page,
        [
            ("usage", listing(usage, None, &[])),
            ("daily", listing(daily, None, &[])),
            (
                "sessions",
                listing(
                    expensive,
                    Some(pages::MOST_EXPENSIVE),
                    &pages::EXPENSIVE_FIELDS,
                ),
            ),
            ("status", ViewRequest::Status),
        ],
        |i, a| pages::cost_part(i, &scope, &a.listed()),
    )
    .await
}

#[derive(Deserialize)]
pub(super) struct DateQuery {
    date: Option<String>,
}

pub(super) async fn today(State(web): State<Arc<Web>>, Query(p): Query<DateQuery>) -> HttpResponse {
    let date = match p.date {
        Some(text) => text.parse().ok(),
        None => web
            .daemon
            .config
            .standalone_day()
            .ok()
            .and_then(|day| day.logical_day(web.daemon.clock.now()).ok()),
    };
    match date {
        Some(date) => Redirect::to(&format!("/day/{date}")).into_response(),
        None => failed(
            &maud::html! {},
            StatusCode::BAD_REQUEST,
            "Day unavailable",
            "Check the day setting or enter a date as YYYY-MM-DD.",
        ),
    }
}

pub(super) async fn day(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(date): UrlPath<String>,
    headers: HeaderMap,
) -> HttpResponse {
    let Ok(date) = date.parse::<jiff::civil::Date>() else {
        return failed(
            &maud::html! {},
            StatusCode::BAD_REQUEST,
            "bad_request",
            "a day is written YYYY-MM-DD",
        );
    };
    let [sessions, usage, month, years] = pages::day_queries(date);
    let page = pages::layout(&date.to_string(), &sessions, "", &pages::day_form(date))
        .in_section(Section::Day);
    dashboard(
        web,
        lifetime,
        headers,
        page,
        [
            ("sessions", listing(sessions, None, &[])),
            ("usage", listing(usage, None, &[])),
            ("calendar", listing(month, None, &[])),
            ("years", listing(years, None, &[])),
            ("status", ViewRequest::Status),
        ],
        |i, a| pages::day_part(i, date, &a.listed()),
    )
    .await
}

pub(super) async fn waiting(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    headers: HeaderMap,
) -> HttpResponse {
    let page = pages::layout(
        "Waiting",
        "",
        "",
        "<h1>Waiting</h1><p role=\"status\" id=\"decision\"></p>",
    )
    .in_section(Section::Waiting);
    dashboard(
        web,
        lifetime,
        headers,
        page,
        [
            (
                "held",
                listing(
                    "deliveries where chat_state:awaiting_approval",
                    None,
                    &["id", "chat"],
                ),
            ),
            ("permissions", ViewRequest::Pending),
            ("waiting", listing(pages::WAITING, None, &[])),
            ("status", ViewRequest::Status),
        ],
        |i, a| match i {
            0 => pages::held(&a.listed()),
            1 => pages::permissions(&a.listed()),
            2 => pages::section("Sessions waiting on you", &a.listed(), true),
            _ => pages::status_strip(&a.answer).into_string(),
        },
    )
    .await
}
