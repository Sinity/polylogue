//! Agent guidance: the short card MCP sends as its instructions, and the
//! full manual (`polylogue help --all`): the card, the guide and the operation
//! reference.
use std::fmt::Write;

/// The card every MCP session receives; detail is in `help --all`.
pub fn card() -> &'static str {
    include_str!("../../../docs/agent-manual.md")
}

/// The card, the guide, and every tool operation with its CLI spelling,
/// help and arguments, unlisted ones included, and every verb the tool adds
/// with its signature.
pub fn text() -> String {
    let mut text = format!(
        "{}\n{}",
        card(),
        include_str!("../../../docs/agent-guide.md")
    );
    let verbs = crate::daemon::verbs::declarations();
    for &tool in crate::commands::ToolAccess::ALL {
        writeln!(text, "\n### `{}`\n", tool.name()).expect("writing to a String");
        for verb in verbs.verbs() {
            if verb.offered_to_agents() && verb.access() == tool.surface() {
                writeln!(text, "- step `{}`: {}", verb.signature(), verb.sentence())
                    .expect("writing to a String");
            }
        }
        for command in crate::mcp::operations(tool) {
            let arguments: Vec<&str> = crate::commands::declarations()
                .spec_named(command.name)
                .map(|spec| spec.arguments.as_slice())
                .unwrap_or_default()
                .iter()
                .filter(|arg| !arg.calling_process && arg.name != "request_id")
                .map(|arg| arg.name.as_str())
                .collect();
            // The line has no command word: its CLI form is the selection
            // and its verbs.
            let cli = if command.cli == crate::commands::Cli::Line {
                "polylogue 'SELECTION' [VERB …]".to_owned()
            } else {
                format!("polylogue {}", command.cli_words().join(" "))
            };
            writeln!(
                text,
                "- `{}` (CLI `{cli}`): {}; arguments: {}",
                command.name,
                command.help,
                if arguments.is_empty() {
                    "none".to_owned()
                } else {
                    arguments.join(", ")
                }
            )
            .expect("writing to a String");
        }
    }
    text
}

#[cfg(test)]
mod tests;
