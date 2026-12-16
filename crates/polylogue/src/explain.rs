//! `help`: its topics, read from the declarations used by commands and
//! query execution.

use crate::commands::{self, COMMANDS};
use crate::daemon::Failure;
use polylogue_query::{ast::Unit, fields, units};
use serde::{Deserialize as _, Serialize};
use serde_json::{Value, json};

const SYNTAX: &str = "FIELD:VALUE matches by the field's kind; * includes every value, including unknown; unknown matches missing values. Comparisons use = != < <= > >=. Adjacent conditions and uppercase AND mean both, OR means either, NOT or - negates; parentheses group conditions. exists UNIT(CONDITION) tests related rows; count(UNIT where CONDITION) compares their count. seq(CONDITION -> CONDITION) follows tool calls. FIELD in (QUERY) matches a grouped query's values. Pipe transforms sort by, group by, agg, count, limit, offset, distinct and matches shape rows; a unit transform selects related rows; union, intersect, except and fuse combine queries; measure ends a sessions query.";

/// What `help` answers, from the declarations alone. The command line
/// answers it in its own process, without the daemon; MCP and HTTP reach the
/// same function through the daemon's operation.
pub fn help(arguments: &Value, cursor: Option<&str>) -> Result<Value, Failure> {
    let arguments = crate::protocol::help::Arguments::deserialize(arguments)
        .map_err(|error| Failure::bad_request(error.to_string()))?;
    if arguments.all {
        return Ok(json!({"manual": crate::manual::text()}));
    }
    let Some(topic) = arguments.topic.as_deref() else {
        return Ok(json!({"manual": summary()}));
    };
    let subject = match topic {
        "units" | "fields" | "transforms" | "capabilities" | "views" => topic,
        "query" => "syntax",
        // Help and completion name the brief's forms by what they do.
        "takeover" | "recall" => return help(&json!({"topic": "brief"}), cursor),
        "kinds" | "keys" | "saved" => {
            return Err(
                crate::protocol::not_built(&format!("help {topic}"), "terminal.md#help").into(),
            );
        }
        _ => {
            let steps = crate::daemon::verbs::declarations();
            if let Some(verb) = steps.verbs().iter().find(|verb| verb.verb() == topic) {
                return Ok(json!({
                    "verb": topic,
                    "signature": verb.signature(),
                    "arguments": verb.arguments(),
                    "fields": verb.input_schema()["properties"],
                    "examples": crate::daemon::verbs::examples(topic),
                }));
            }
            if commands::is_cli_command(topic.split(' ').next().unwrap_or(topic))
                && let Some(help) = command_help(topic)
            {
                return Ok(help);
            }
            return Err(Failure::bad_value(format!(
                "help {topic}: no such topic, verb or command; topics: query, units, fields, transforms, views, capabilities"
            )));
        }
    };
    answer(
        subject,
        arguments.unit.as_deref(),
        arguments.page_size,
        cursor,
    )
}

/// `help COMMAND`: each row of the command (`dev` has several) with its
/// sentence, why it is a command, its options and its examples.
fn command_help(command: &str) -> Option<Value> {
    let rows: Vec<Value> = COMMANDS
        .iter()
        .filter(|row| {
            matches!(row.cli, commands::Cli::Subcommand | commands::Cli::Hidden)
                && (row.name == command || row.name.starts_with(&format!("{command} ")))
        })
        .map(|row| {
            let arguments: Vec<_> = crate::cli::arguments_of(row)
                .into_iter()
                .map(|argument| argument.spec)
                .collect();
            json!({
                "name": row.name,
                "help": row.help,
                "reason": row.reason,
                "arguments": arguments,
                "examples": row.examples,
            })
        })
        .collect();
    (!rows.is_empty()).then(|| json!({"command": command, "rows": rows}))
}

/// What each view of `read` shows and what it reads, as docs/reading.md
/// gives them.
fn view_help(view: polylogue_model::read::View) -> (&'static str, &'static str) {
    use polylogue_model::read::View;
    match view {
        View::Transcript => (
            "sessions, messages, documents, query rows",
            "the default: the active path; tool calls on one line, thinking collapsed, indicators in place",
        ),
        View::Dialogue => (
            "sessions, messages, query rows",
            "the human's messages and the model's prose only: no thinking, calls or harness messages",
        ),
        View::Overview => (
            "sessions",
            "the header block: when, where, model, tools with error counts, tokens, cost, how the session ends, files written, annotations and subagents; never the transcript",
        ),
        View::Context => (
            "a message, or a session's latest message",
            "what the model had at that message; --diff shows what left and entered between two places",
        ),
        View::Tree => (
            "sessions",
            "the session's continuations, subagents and forks as a tree",
        ),
        View::Changes => (
            "sessions",
            "per file, the edits in order; commands run with outcomes",
        ),
        View::Live => (
            "sessions",
            "live state, what it waits on, the open call, the task and the process tree",
        ),
        View::Raw => (
            "messages, sessions, documents",
            "the stored input records of the selected messages as the provider wrote them",
        ),
        View::Contents => ("page", "list slots without running embedded queries"),
        View::Compare => ("sessions or messages", "align answers by prompt"),
        View::Trace => ("a message, span, block or tool call", "where it came from"),
    }
}

/// A verb as it is typed: its name and the words it takes, an optional word
/// in brackets. Its options are in `help VERB`.
fn typed_form(verb: &command_surface::StepDeclaration) -> String {
    let required = verb.input_schema()["required"].as_array();
    std::iter::once(verb.verb().to_owned())
        .chain(
            verb.arguments()
                .iter()
                .filter(|argument| argument.form == command_surface::ArgumentForm::Positional)
                .map(|argument| {
                    let word = argument.name.to_uppercase();
                    if required.is_some_and(|names| names.iter().any(|name| name == &argument.name))
                    {
                        word
                    } else {
                        format!("[{word}]")
                    }
                }),
        )
        .collect::<Vec<_>>()
        .join(" ")
}

/// `help` with no topic: the line's form, each command with its one line,
/// and each verb's signature.
fn summary() -> String {
    use crate::commands::ToolAccess;
    // The cheatsheet of docs/terminal.md#help: one screen, the verbs grouped
    // by what they do (a verb only a person runs, `pick`, looks), the
    // commands and built-in saved queries from their tables.
    let verbs = crate::daemon::verbs::declarations();
    let group = |access: ToolAccess| {
        verbs
            .verbs()
            .iter()
            .filter(|verb| verb.access() == access.surface())
            .map(typed_form)
            .collect::<Vec<_>>()
            .join("   ")
    };
    let commands = COMMANDS
        .iter()
        .filter(|command| command.cli == commands::Cli::Subcommand)
        .map(|command| command.name.split(' ').next().unwrap_or(command.name))
        .fold(Vec::<&str>::new(), |mut names, name| {
            if !names.contains(&name) {
                names.push(name);
            }
            names
        })
        .join(" · ");
    let saved = polylogue_model::saved_queries::SHIPPED_QUERIES
        .iter()
        .map(|query| query.name)
        .collect::<Vec<_>>()
        .join(" · ");
    [
        "polylogue 'QUERY' [VERB …]   the quotes hold which rows; the words after say what to do".to_owned(),
        "polylogue REF [VERB …]       one thing: @3  latest  self  here  7f3a2c10  a chat URL  query:NAME  result:ID".to_owned(),
        "polylogue read · resume      pick from recent sessions, or from sessions that ended open".to_owned(),
        "polylogue brief              what to know here; SESSION brief: take it over; 'words' brief: recall".to_owned(),
        format!("look      {}", group(ToolAccess::Read)),
        format!("annotate  {}", group(ToolAccess::Write)),
        format!("act       {}", group(ToolAccess::Act)),
        "queries   'rate limit'   'repo:sinex since:7d'   'tool_calls where outcome:error | group by tool | count'".to_owned(),
        format!("saved     {saved}"),
        format!("commands  {commands}"),
        "rows      @3  @2-5  @1,4  @all   (this terminal)     a plain word searches; Tab completes everything".to_owned(),
        "any line  --explain (how it is read, runs nothing) · --dry-run (what it would do) · --all (every matched row)".to_owned(),
        "words     a word that is also a command runs the command; inner quotes search for it: polylogue '\"status\"'".to_owned(),
        "try       polylogue 'repo:polylogue since:7d'  ·  polylogue @1 note 'jittered backoff' --as decision".to_owned(),
        "more      polylogue help VERB · help query · help fields · help units · help transforms · help views · help capabilities · help --all".to_owned(),
    ]
    .join("\n")
        + "\n"
}

/// A help answer as text: a manual or a line as it is; a verb as its
/// signature and listed options; a page of declarations as JSON.
pub fn print(value: &Value, style: command_surface::TextStyle) -> String {
    if let Some(manual) = value.get("manual").and_then(Value::as_str) {
        return polylogue_render::terminal::escape(manual);
    }
    if let (Some(signature), Some(arguments)) = (
        value.get("signature").and_then(Value::as_str),
        value.get("arguments").and_then(Value::as_array),
    ) {
        let mut text = format!("{signature}\n");
        for argument in arguments {
            if argument.get("listed") == Some(&Value::Bool(false)) {
                continue;
            }
            let name = argument["name"].as_str().unwrap_or_default();
            let help = argument["help"].as_str().unwrap_or_default();
            text.push_str(&format!("  {}  {help}\n", name.replace('_', "-")));
        }
        for example in value["examples"].as_array().into_iter().flatten() {
            if let Some(example) = example.as_str() {
                text.push_str(&format!("  e.g. {example}\n"));
            }
        }
        return polylogue_render::terminal::escape(&text);
    }
    if let (Some(command), Some(rows)) = (
        value.get("command").and_then(Value::as_str),
        value.get("rows").and_then(Value::as_array),
    ) {
        let mut text = String::new();
        for row in rows {
            let name = row["name"].as_str().unwrap_or(command);
            text.push_str(&format!(
                "polylogue {name}\n  {}\n",
                row["help"].as_str().unwrap_or_default()
            ));
            if let Some(reason) = row["reason"].as_str().filter(|reason| !reason.is_empty()) {
                text.push_str(&format!("  why a command: {reason}\n"));
            }
            for argument in row["arguments"].as_array().into_iter().flatten() {
                if argument.get("listed") == Some(&Value::Bool(false)) {
                    continue;
                }
                let name = argument["name"].as_str().unwrap_or_default();
                let help = argument["help"].as_str().unwrap_or_default();
                let word = match argument["form"].as_str() {
                    Some("positional" | "words" | "rest") => name.to_uppercase(),
                    _ => format!("--{}", name.replace('_', "-")),
                };
                text.push_str(&format!("  {word}  {help}\n"));
            }
            for example in row["examples"].as_array().into_iter().flatten() {
                if let Some(example) = example.as_str() {
                    text.push_str(&format!("  e.g. {example}\n"));
                }
            }
        }
        return polylogue_render::terminal::escape(&text);
    }
    if value.get("subject").and_then(Value::as_str) == Some("views") {
        let mut text = String::new();
        for entry in value["entries"].as_array().into_iter().flatten() {
            text.push_str(&format!(
                "{}  ({})\n  {}\n",
                entry["view"].as_str().unwrap_or_default(),
                entry["reads"].as_str().unwrap_or_default(),
                entry["shows"].as_str().unwrap_or_default()
            ));
        }
        return polylogue_render::terminal::escape(&text);
    }
    crate::cli::print::json(value, style)
}

#[derive(Serialize)]
struct Page {
    subject: String,
    unit: Option<String>,
    entries: Vec<Value>,
    total: usize,
    next: Option<String>,
}

fn answer(
    subject: &str,
    unit: Option<&str>,
    page_size: Option<u64>,
    cursor: Option<&str>,
) -> Result<Value, Failure> {
    declarations(subject, unit, page_size, cursor).map_err(Failure::bad_request)
}

fn declarations(
    subject: &str,
    unit: Option<&str>,
    page_size: Option<u64>,
    cursor: Option<&str>,
) -> Result<Value, String> {
    if unit.is_some() && subject != "fields" {
        return Err("unit applies to fields".into());
    }
    let unit = unit
        .map(|name| Unit::from_name(name).ok_or_else(|| format!("unknown unit {name:?}")))
        .transpose()?;
    let entries = entries(subject, unit)?;
    let prefix = format!("{subject}/{}/", unit.map_or("", Unit::name));
    let offset = match cursor {
        None => 0,
        Some(text) => text
            .strip_prefix(&prefix)
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or("cursor belongs to another subject or is invalid")?,
    };
    if offset > entries.len() {
        return Err("cursor is past the declarations".into());
    }
    let page_size = usize::try_from(page_size.unwrap_or(20)).unwrap_or(usize::MAX);
    if page_size == 0 {
        return Err("page_size must be positive so the declarations can advance".into());
    }
    let total = entries.len();
    let end = offset.saturating_add(page_size).min(total);
    Ok(json!(Page {
        subject: subject.into(),
        unit: unit.map(|u| u.name().into()),
        total,
        entries: entries
            .into_iter()
            .skip(offset)
            .take(end - offset)
            .collect(),
        next: (end < total).then(|| format!("{prefix}{end}")),
    }))
}

fn entries(subject: &str, unit: Option<Unit>) -> Result<Vec<Value>, String> {
    Ok(match subject {
        "syntax" => {
            let catalog = polylogue_query::catalog::catalog(&[]);
            let keywords: Vec<_> = polylogue_query::catalog::FUNCTIONS.iter().copied()
                .chain(catalog.functions.iter().map(|function| function.name.as_str()))
                .collect();
            vec![json!({"syntax": SYNTAX, "transforms": polylogue_query::catalog::TRANSFORMS.iter().map(|s| s.completion).collect::<Vec<_>>(), "aggregates": polylogue_query::catalog::AGGREGATES, "keywords": keywords})]
        },
        "units" => units::UNITS.iter().map(|u| json!({
            "name": u.name,
            "columns": u.columns.iter().map(|c| c.name).collect::<Vec<_>>(),
            "session_fields": u.in_session,
            "relations": u.relations.iter().map(|r| json!({"prefix": r.prefix, "unit": r.target})).collect::<Vec<_>>(),
        })).collect(),
        // A construct is declared on the first field it computes; later
        // fields name it.
        "fields" => {
            let mut declared = std::collections::BTreeSet::new();
            fields::FIELDS.iter().filter(|f| unit.is_none_or(|u| u == f.unit)).map(|f| {
                let construct = fields::construct(f);
                let mut entry = json!({
                    "unit": f.unit, "name": f.name, "kind": f.kind, "values": f.values, "help": f.help,
                    "construct": construct.map(|c| c.name),
                });
                if let Some(construct) = construct.filter(|c| declared.insert(c.name)) {
                    entry["construct_declaration"] = json!(construct);
                }
                entry
            }).collect()
        },
        // The measures follow the transforms: `| measure NAME` ends a query.
        "transforms" => polylogue_query::catalog::TRANSFORMS
            .iter()
            .map(|t| json!({"name": t.name, "completion": t.completion}))
            .chain(crate::daemon::measure::MEASURES.iter().map(|m| json!({
                "name": format!("measure {}", m.name), "help": m.help, "argument": m.argument,
                "metrics": m.metrics, "whole_archive": m.whole_archive,
            })))
            .collect(),
        "views" => polylogue_model::read::View::ALL
            .into_iter()
            .map(|view| {
                let (reads, shows) = view_help(view);
                json!({"view": view.name(), "reads": reads, "shows": shows})
            })
            .collect(),
        "capabilities" => {
            // MCP tools list only their operations' common arguments and
            // carry no answer schema; both are published here in full, with
            // the arguments each command and verb leaves out of the tool list.
            let declarations = commands::declarations();
            let unlisted = |arguments: &[command_surface::ArgumentSpec]| {
                arguments
                    .iter()
                    .filter(|argument| !argument.listed && !argument.calling_process)
                    .map(|argument| argument.name.clone())
                    .collect::<Vec<_>>()
            };
            let mut entries: Vec<_> = COMMANDS
                .iter()
                .map(|c| {
                    let description = declarations
                        .descriptions()
                        .iter()
                        .find(|description| description.spec.name == c.name);
                    json!({
                        "kind": "command", "name": c.name, "help": c.help,
                        "tool": c.tool.map(commands::ToolAccess::name), "http": c.http, "writes": c.writes,
                        "arguments": description.map(|d| d.input_schema.clone()),
                        "unlisted": description.map(|d| unlisted(&d.spec.arguments)).unwrap_or_default(),
                        "answer": description.map(|d| d.output_schema.clone()),
                    })
                })
                .collect();
            entries.extend(crate::daemon::verbs::declarations().verbs().iter().map(|verb| {
                json!({
                    "kind": "verb", "name": verb.verb(), "signature": verb.signature(),
                    "arguments": verb.input_schema(), "unlisted": unlisted(verb.arguments()),
                })
            }));
            entries.push(json!({"kind": "answer", "schema": schemars::schema_for!(command_surface::Answer<Value>).to_value()}));
            entries.extend(polylogue_model::read::View::NAMES.iter().map(|name| json!({"kind": "read_view", "name": name})));
            entries.extend(polylogue_render::Format::NAMES.iter().map(|name| json!({"kind": "format", "name": name})));
            entries
        }
        _ => return Err(format!("unknown declaration subject {subject:?}")),
    })
}

#[cfg(test)]
mod tests;
