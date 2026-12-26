//! Which live line records a follow shows.
use crate::protocol::follow::Line;
use polylogue_model::read::ReadOptions;
use std::io::{self, Write};

pub(crate) fn record(
    client: &crate::config::Client,
    options: &ReadOptions,
    data: &str,
    json: bool,
) -> io::Result<()> {
    let line: Line = serde_json::from_str(data).map_err(io::Error::other)?;
    let kind = match &line {
        Line::State { .. } | Line::Replaced { .. } => "state",
        Line::Message { .. } => "text",
        Line::ToolCall { .. } => "tool",
        Line::Marks { .. } => "marks",
    };
    let named = |words: &[String]| words.iter().any(|word| word == kind || word == "all");
    if (options.show.is_empty() || named(&options.show) || kind == "state") && !named(&options.hide)
    {
        if json {
            writeln!(
                io::stdout().lock(),
                "{}",
                serde_json::json!({"event":"record","data":line})
            )?;
        } else {
            if let Some(text) = line.text(&client.zone()) {
                let mut output = io::stdout().lock();
                writeln!(output, "{}", polylogue_render::terminal::escape(&text))?;
                output.flush()?;
            }
        }
    }
    Ok(())
}
