use super::*;
/// `report` is the reply as the command line prints it, shown when the
/// reply is not rows: a measure's report reads here as it does there.
pub fn search(query: &str, data: &Value, cursor: Option<&str>, report: &str) -> String {
    let cli = query_command(query, true, cursor);
    let mut body = format!("<h1>Results for <code>{}</code></h1>", esc(query));
    match results_table(data) {
        Some(table) => body.push_str(&table),
        None => {
            let _ = write!(body, "<pre class=\"report\">{}</pre>", esc(report));
        }
    }
    body.push_str(&next_results(query, data));
    layout(&format!("Search: {query}"), query, &cli, &body)
}
