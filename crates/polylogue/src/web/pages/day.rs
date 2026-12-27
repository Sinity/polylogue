use super::*;

/// The queries `/day/DATE` shows, in its order: the day's sessions, their
/// usage during the day, the month's messages by logical day, and the same
/// day in other years. Each section prints its own line.
pub fn day_queries(date: jiff::civil::Date) -> [String; 4] {
    let day = format!("since:{date} until:{date}");
    [
        format!("sessions where {day}"),
        format!("sessions where {day} | measure usage"),
        format!(
            "messages where since:{} until:{} active:* | group by day(at) | count",
            date.first_of_month(),
            date.last_of_month()
        ),
        format!(
            "sessions where month_day:{:02}-{:02} NOT ({day})",
            date.month(),
            date.day()
        ),
    ]
}

pub fn day_form(date: jiff::civil::Date) -> String {
    maud::html! {
        h1 { (date) }
        nav class="paging" aria-label="Days" {
            @if let Ok(prev) = date.yesterday() { a href=(format!("/day/{prev}")) { "Previous day" } }
            a href="/day" { "Today" }
            @if let Ok(next) = date.tomorrow() { a href=(format!("/day/{next}")) { "Next day" } }
            form action="/day" method="get" {
                label { "Date " input type="date" name="date" required value=(date.to_string()); }
                button { "Go" }
            }
        }
    }.into_string()
}

pub fn day_part(index: usize, date: jiff::civil::Date, listed: &Listed<'_>) -> String {
    match index {
        0 => section("Sessions", listed, true),
        1 => part("Usage during the day", listed, |reply| {
            format!(
                "<pre>{}</pre>",
                esc(&polylogue_render::measures::usage(&reply["data"]))
            )
        }),
        2 => part(
            &format!("Messages by day in {}", date.strftime("%Y-%m")),
            listed,
            |reply| {
                let complete = matches!(
                    listed.answer.outcome,
                    command_surface::Outcome::Ok(_) | command_surface::Outcome::Empty(_)
                ) && crate::protocol::query::paging::call(
                    &listed.answer.envelope.next,
                    crate::protocol::query::paging::NEXT,
                )
                .is_none();
                month(date, reply, complete)
            },
        ),
        3 => section("This day in other years", listed, true),
        _ => status_strip(listed.answer).into_string(),
    }
}

/// Every day of the month with its count, each linking to its day; a day
/// with no row counts none only when the month is complete.
fn month(date: jiff::civil::Date, calendar: &Value, complete: bool) -> String {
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
            .map_or_else(
                || {
                    if complete {
                        "0".into()
                    } else {
                        "unknown".into()
                    }
                },
                |count| count.to_string(),
            );
        let current = if cell == date {
            " aria-current=\"date\""
        } else {
            ""
        };
        write!(
            table,
            "<tr{current}><td><a href=\"/day/{label}\">{label}</a></td><td>{count}</td></tr>"
        )
        .expect("writing to a String");
        match cell.tomorrow() {
            Ok(next) if next.month() == date.month() => cell = next,
            _ => break,
        }
    }
    table.push_str("</tbody></table>");
    table
}
