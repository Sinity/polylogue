use super::*;

pub fn search(query: &str, data: &Value, cursor: Option<&str>) -> String {
    let cli = query_command(query, true, cursor);
    let mut body = format!("<h1>Results for <code>{}</code></h1>", esc(query));
    body.push_str(&results_table(data));
    body.push_str(&next_results(query, data));
    layout(&format!("Search: {query}"), query, &cli, &body)
}
