use super::*;
/// The queries `/day/DATE` shows, in its order: the day's sessions, their
/// usage during the day, the month's messages by logical day, and the same
/// day in the years before and after. Each section prints its own line.
pub fn day_queries(date: jiff::civil::Date) -> [String; 4] {
    let day = format!("since:{date} until:{date}");
    let month_day = format!("month_day:{:02}-{:02}", date.month(), date.day());
    // The selected day itself is left out of the other years: everything up
    // to the day before it, or from the day after it.
    let other_years = match (date.yesterday(), date.tomorrow()) {
        (Ok(before), Ok(after)) => format!("{month_day} (until:{before} OR since:{after})"),
        (Ok(before), Err(_)) => format!("{month_day} until:{before}"),
        (Err(_), Ok(after)) => format!("{month_day} since:{after}"),
        (Err(_), Err(_)) => month_day,
    };
    [
        format!("sessions where {day}"),
        format!("sessions where {day} | measure usage"),
        format!(
            "messages where since:{} until:{} active:* | group by day(at) | count",
            date.first_of_month(),
            date.last_of_month()
        ),
        format!("sessions where {other_years}"),
    ]
}
/// One logical day: its sessions and usage, its month's calendar, and the
/// same day in other years. `panels` answer [`day_queries`], each shown by
/// itself; `today` is the logical day now, when it is known.
pub fn day(
    date: jiff::civil::Date,
    today: Option<jiff::civil::Date>,
    panels: &[Panel<'_>; 4],
) -> String {
    let queries = day_queries(date);
    let [sessions, usage, calendar, other_years] = panels;
    let line = |query: &str| {
        format!(
            "<p class=\"meta\"><code>{}</code></p>",
            esc(&query_command(query, false, None))
        )
    };
    let link = |day: Option<jiff::civil::Date>, label: &str| {
        day.map(|day| format!("<a href=\"/day/{day}\">{label}</a>"))
            .unwrap_or_default()
    };
    let today = match today {
        Some(today) if today == date => "<span aria-current=\"date\">Today</span>".to_owned(),
        _ => "<a href=\"/day\">Today</a>".to_owned(),
    };
    let mut body = format!(
        "<h1>{date}</h1><nav class=\"paging\" aria-label=\"Days\">{} {} {today} \
         <form method=\"get\" action=\"/day\"><label>Go to day <input type=\"date\" name=\"date\" value=\"{date}\" required></label> <button>Go</button></form></nav>",
        link(date.yesterday().ok(), "Previous day"),
        link(date.tomorrow().ok(), "Next day"),
    );
    body.push_str(&sessions.section("Sessions", |sessions| {
        format!(
            "{}{}{}",
            rows_or_none(sessions),
            next_results(&queries[0], None, &[], sessions),
            line(&queries[0])
        )
    }));
    body.push_str(&usage.section("Usage during the day", |usage| {
        format!(
            "<pre>{}</pre>{}",
            esc(&polylogue_render::measures::usage(usage)),
            line(&queries[1])
        )
    }));
    body.push_str(&calendar.section(
        &format!("Messages by day in {}", date.strftime("%Y-%m")),
        |calendar| format!("{}{}", month(date, calendar), line(&queries[2])),
    ));
    body.push_str(
        &other_years.section("This day in other years", |other_years| {
            format!(
                "{}{}{}",
                rows_or_none(other_years),
                next_results(&queries[3], None, &[], other_years),
                line(&queries[3])
            )
        }),
    );
    layout(
        &date.to_string(),
        &queries[0],
        &query_command(&queries[0], false, None),
        &body,
    )
}
/// Every day of the month with its count, each linking to its day; a day
/// with no row counts none.
fn month(date: jiff::civil::Date, calendar: &Value) -> String {
    let rows = calendar["rows"].as_array().map_or(&[][..], Vec::as_slice);
    let mut table = String::from(
        "<table class=\"results\"><thead><tr><th scope=\"col\">day</th><th scope=\"col\">messages</th></tr></thead><tbody>",
    );
    let mut cell = date.first_of_month();
    loop {
        let label = cell.to_string();
        let count = rows
            .iter()
            .find(|row| row["day"].as_str() == Some(label.as_str()))
            .and_then(|row| row["count"].as_u64())
            .unwrap_or(0);
        let current = if cell == date {
            " aria-current=\"date\""
        } else {
            ""
        };
        let _ = write!(
            table,
            "<tr{current}><td><a href=\"/day/{label}\">{label}</a></td><td>{count}</td></tr>"
        );
        match cell.tomorrow() {
            Ok(next) if next.month() == date.month() => cell = next,
            _ => break,
        }
    }
    table.push_str("</tbody></table>");
    table
}
