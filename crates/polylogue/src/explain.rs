//! `help`: its topics, read from the declarations used by commands and
//! query execution.

use crate::commands::{self, COMMANDS};
use crate::daemon::Failure;
use polylogue_query::{ast::Unit, fields, units};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt::Write;

/// The card every MCP session receives; detail is in `help --all`.
pub fn card() -> &'static str {
    include_str!("explain/card.md")
}

/// The card, the guide, and every tool operation with its CLI spelling,
/// help and arguments, unlisted ones included, and every verb the tool adds
/// with its signature.
pub fn text() -> &'static str {
    // All inputs are compiled declarations. Startup briefs, skill installs
    // and the manual resource share the same rendering.
    static MANUAL: std::sync::LazyLock<String> = std::sync::LazyLock::new(render_manual);
    &MANUAL
}

fn render_manual() -> String {
    let mut text = format!("{}\n{}", card(), include_str!("explain/guide.md"));
    let verbs = crate::protocol::verbs::declarations();
    let mut summarized = std::collections::BTreeSet::new();
    for &tool in crate::commands::ToolAccess::ALL {
        writeln!(text, "\n### `{}`\n", tool.name()).expect("writing to a String cannot fail");
        for verb in verbs.verbs() {
            if verb.offered_to_agents() && verb.access() == tool.surface() {
                writeln!(text, "- step `{}`: {}", verb.signature(), verb.sentence())
                    .expect("writing to a String cannot fail");
                details(
                    &mut text,
                    verb.arguments(),
                    crate::protocol::verbs::examples(verb.verb()),
                    false,
                );
            }
        }
        for command in crate::mcp::operations(tool) {
            summarized.insert(command.name);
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
            .expect("writing to a String cannot fail");
        }
    }
    for command in COMMANDS
        .iter()
        .filter(|row| row.cli == commands::Cli::Subcommand)
    {
        // The tool index already carries the operation's full description.
        // Repeating it here takes room from session entries in every brief.
        text.push('\n');
        command_details(
            &mut text,
            &command_row(command),
            !summarized.contains(command.name),
        );
    }
    for verb in verbs.verbs() {
        if !verb.offered_to_agents() {
            text.push('\n');
            text.push_str(&print(&verb_help(verb), command_surface::TextStyle::Plain));
        }
    }
    polylogue_render::terminal::escape(&text)
}

const SYNTAX: &str = "FIELD:VALUE matches by the field's kind; * includes every value, including unknown; unknown matches missing values. Comparisons use = != < <= > >=. Adjacent conditions and uppercase AND mean both, OR means either, NOT or - negates; parentheses group conditions. exists UNIT(CONDITION) tests related rows; count(UNIT where CONDITION) compares their count. seq(CONDITION -> CONDITION) follows tool calls. FIELD in (QUERY) matches a grouped query's values. Pipe transforms sort by, group by, agg, count, limit, offset, distinct and matches shape rows; a unit transform selects related rows; union, intersect, except and fuse combine queries; measure ends a sessions query.";

/// What `help` answers, from the declarations alone. The command line
/// answers it in its own process, without the daemon; MCP and HTTP reach the
/// same function through the daemon's operation.
pub fn help(arguments: &Value, cursor: Option<&str>) -> Result<Value, Failure> {
    let arguments = crate::protocol::help::Arguments::deserialize(arguments)
        .map_err(|error| Failure::bad_request(error.to_string()))?;
    serde_json::to_value(page(arguments, cursor)?).map_err(Failure::internal)
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub(crate) enum HelpPage {
    Reference {
        manual: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        capabilities: Vec<Value>,
    },
    Verb {
        verb: String,
        signature: String,
        arguments: Vec<command_surface::ArgumentSpec>,
        fields: Value,
        examples: Vec<String>,
        /// A word can also be a command when it comes first (set).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        command: Option<CommandHelp>,
    },
    Command {
        command: String,
        rows: Vec<CommandHelp>,
    },
    Catalog {
        subject: String,
        unit: Option<String>,
        entries: Vec<Value>,
        total: usize,
        next: Option<String>,
    },
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub(crate) struct CommandHelp {
    name: String,
    help: String,
    reason: String,
    arguments: Vec<command_surface::ArgumentSpec>,
    examples: Vec<String>,
}

pub(crate) fn page(
    arguments: crate::protocol::help::Arguments,
    cursor: Option<&str>,
) -> Result<HelpPage, Failure> {
    if arguments.all {
        let capabilities = entries("capabilities", None).map_err(Failure::internal)?;
        return Ok(HelpPage::Reference {
            manual: text().to_owned(),
            capabilities,
        });
    }
    let Some(topic) = arguments.topic.as_deref() else {
        return Ok(summary());
    };
    let subject = match topic {
        "units" | "fields" | "transforms" | "capabilities" | "views" | "origins" | "settings"
        | "channels" | "derived" | "kinds" | "saved" | "keys" => topic,
        "query" => "syntax",
        "rows" | "search" => "rows",
        // Help and completion name the brief's forms by what they do.
        "takeover" | "recall" => {
            return page(
                crate::protocol::help::Arguments {
                    topic: Some("brief".into()),
                    ..arguments
                },
                cursor,
            );
        }
        _ => {
            let steps = crate::protocol::verbs::declarations();
            if let Some(verb) = steps.verbs().iter().find(|verb| verb.verb() == topic) {
                return Ok(verb_help(verb));
            }
            if commands::is_cli_command(topic.split(' ').next().unwrap_or(topic))
                && let Some(help) = command_help(topic)
            {
                return Ok(help);
            }
            if arguments.unit.is_none() && Unit::from_name(topic).is_some() {
                return declarations("fields", Some(topic), arguments.page_size, cursor)
                    .map_err(Failure::bad_request);
            }
            return Err(Failure::bad_value(format!(
                "help {topic}: no such topic, unit, verb or command; topics: rows, search, query, units, fields, transforms, views, capabilities, origins, settings, channels, derived, kinds, saved, keys"
            )));
        }
    };
    declarations(
        subject,
        arguments.unit.as_deref(),
        arguments.page_size,
        cursor,
    )
    .map_err(Failure::bad_request)
}

fn verb_help(verb: &command_surface::StepDeclaration) -> HelpPage {
    HelpPage::Verb {
        verb: verb.verb().into(),
        signature: verb.signature(),
        arguments: verb.arguments().to_vec(),
        fields: verb.input_schema()["properties"].clone(),
        command: commands::command(verb.verb())
            .filter(|row| row.cli == commands::Cli::Subcommand)
            .map(command_row),
        examples: crate::protocol::verbs::examples(verb.verb())
            .iter()
            .map(|e| e.to_string())
            .collect(),
    }
}

fn command_row(row: &'static commands::Command) -> CommandHelp {
    CommandHelp {
        name: row.name.into(),
        help: row.help.into(),
        reason: row.reason.into(),
        arguments: crate::cli::arguments_of(row)
            .into_iter()
            .map(|a| a.spec)
            .collect(),
        examples: row.examples.iter().map(|e| e.to_string()).collect(),
    }
}

/// `help COMMAND`: each row of the command (`dev` has several) with its
/// sentence, why it is a command, its options and its examples.
fn command_help(command: &str) -> Option<HelpPage> {
    let rows: Vec<CommandHelp> = COMMANDS
        .iter()
        .filter(|row| {
            matches!(row.cli, commands::Cli::Subcommand | commands::Cli::Hidden)
                && (row.name == command || row.name.starts_with(&format!("{command} ")))
        })
        .map(command_row)
        .collect();
    (!rows.is_empty()).then(|| HelpPage::Command {
        command: command.into(),
        rows,
    })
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
        View::Time => (
            "sessions",
            "recorded intervals, longest waits first, with endpoint evidence",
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
        View::Trace => (
            "a message, span, block, tool call, file line or single matching message or block",
            "where it came from",
        ),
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
pub(crate) fn summary() -> HelpPage {
    use crate::commands::ToolAccess;
    // The cheatsheet of docs/terminal.md#help: one screen, the verbs grouped
    // by what they do (a verb only a person runs, `pick`, looks), the
    // commands and built-in saved queries from their tables.
    let verbs = crate::protocol::verbs::declarations();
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
    let mut text = String::new();
    let mut line = |label: &str, words: &str, separator: &str| {
        let mut row = format!("{label:<10}");
        for word in words.split(separator) {
            if row.chars().count() + separator.chars().count() + word.chars().count() > 80 {
                text.push_str(&row);
                text.push('\n');
                row = "          ".to_owned();
            }
            if row.len() > 10 {
                row.push_str(separator);
            }
            row.push_str(word);
        }
        text.push_str(&row);
        text.push('\n');
    };
    line(
        "polylogue",
        "'QUERY' [VERB …]   select rows, then say what to do",
        " ",
    );
    line(
        "polylogue",
        "REF [VERB …]   @3  latest  self  here  chat URL  query:NAME  result:ID",
        " ",
    );
    line(
        "polylogue",
        "read · resume   pick recent or unfinished sessions",
        " ",
    );
    line(
        "polylogue",
        "brief  context here · SESSION brief  take over · 'words' brief  recall",
        " ",
    );
    line("look", &group(ToolAccess::Read), "   ");
    line("annotate", &group(ToolAccess::Write), "   ");
    line("act", &group(ToolAccess::Act), "   ");
    line(
        "queries",
        "'rate limit'  'tool_calls where outcome:error | group by tool | count'",
        " ",
    );
    line("saved", &saved, " · ");
    line("commands", &commands, " · ");
    line(
        "rows",
        "@3  @2-5  @1,4  @all   in this terminal · Tab completes",
        " ",
    );
    line(
        "selection",
        "--explain parses · --dry-run previews · --all confirms all rows",
        " ",
    );
    line(
        "words",
        "inner quotes search for a command name: polylogue '\"status\"'",
        " ",
    );
    line(
        "try",
        "polylogue recent · polylogue @1 read --view dialogue",
        " · ",
    );
    line(
        "catalog",
        "help origins · derived · settings · channels · kinds · keys · saved",
        " ",
    );
    line(
        "more",
        "help VERB · rows · query · fields · units · transforms · views · --all",
        " ",
    );
    HelpPage::Reference {
        manual: text,
        capabilities: Vec::new(),
    }
}

/// A help answer as text: a manual or a line as it is; a verb as its
/// signature and listed options; a page of declarations as JSON.
fn details(
    text: &mut String,
    arguments: &[command_surface::ArgumentSpec],
    examples: &[impl AsRef<str>],
    command: bool,
) {
    for argument in arguments {
        if !argument.listed {
            continue;
        }
        let name = &argument.name;
        let help = &argument.help;
        use command_surface::ArgumentForm;
        let word = match argument.form {
            _ if !command => name.replace('_', "-"),
            ArgumentForm::Positional | ArgumentForm::Words | ArgumentForm::Rest => {
                name.to_uppercase()
            }
            _ => format!("--{}", name.replace('_', "-")),
        };
        crate::print::prose(text, &format!("  {word}  {help}"));
    }
    if !examples.is_empty() {
        text.push_str("Examples:\n");
        for example in examples {
            writeln!(text, "  {}", example.as_ref()).expect("writing to a String");
        }
    }
}

fn command_details(text: &mut String, row: &CommandHelp, summary: bool) {
    writeln!(text, "polylogue {}", row.name).expect("writing to a String");
    if summary {
        writeln!(text, "  {}", row.help).expect("writing to a String");
    }
    if !row.reason.is_empty() {
        writeln!(text, "  why a command: {}", row.reason).expect("writing to a String");
    }
    details(text, &row.arguments, &row.examples, true);
}

const ROW_EXAMPLES: &[&str] = &[
    "polylogue 'sessions where title = \"Date parsing\"'",
    "polylogue 'messages where \"Date parsing\"'",
    "polylogue 'sessions where NOT title:unknown'",
    "polylogue 'sessions where title:unknown'",
    "polylogue query:recent",
    "polylogue '\"recent\"'",
    "polylogue latest note 'Check the date' --dry-run",
    "polylogue 'annotations where kind:note'",
    "polylogue latest read --to notes.md",
];

pub(crate) fn print(value: &HelpPage, style: command_surface::TextStyle) -> String {
    let mut text = String::new();
    match value {
        HelpPage::Reference { manual, .. } => return polylogue_render::terminal::escape(manual),
        HelpPage::Verb {
            signature,
            arguments,
            examples,
            command,
            ..
        } => {
            crate::print::prose(&mut text, signature);
            details(&mut text, arguments, examples, false);
            if let Some(row) = command {
                text.push_str("\nAs the first word:\n");
                command_details(&mut text, row, true);
            }
        }
        HelpPage::Command { rows, .. } => {
            for row in rows {
                command_details(&mut text, row, true);
            }
        }
        HelpPage::Catalog {
            subject, entries, ..
        } if subject == "views" => {
            for entry in entries {
                text.push_str(&format!(
                    "{}  ({})\n  {}\n",
                    entry["view"].as_str().unwrap_or_default(),
                    entry["reads"].as_str().unwrap_or_default(),
                    entry["shows"].as_str().unwrap_or_default()
                ));
            }
        }
        HelpPage::Catalog {
            subject, entries, ..
        } if matches!(subject.as_str(), "syntax" | "rows") && !entries.is_empty() => {
            text.push_str("polylogue 'QUERY' [VERB …]   Put the whole query in one argument.\n");
            if subject == "syntax" {
                text.push_str("Adjacent conditions require both. Use OR for either and NOT to exclude.\nPipe transforms go inside the quotes. See help fields and help transforms.\n");
            } else {
                text.push_str("MCP rows takes a selection and optional steps. Try polylogue_read with\n  {\"operation\":\"rows\",\"arguments\":{\"selection\":\"repo:morrow\"}}\n");
            }
            for (heading, examples) in [
                "Exact title / message text",
                "Known / missing title",
                "Saved query / literal word",
                "Preview a note / find notes",
                "Export to a file",
            ]
            .into_iter()
            .zip(ROW_EXAMPLES.chunks(2))
            {
                writeln!(text, "{heading}").expect("writing to a String");
                for example in examples {
                    writeln!(text, "  {example}").expect("writing to a String");
                }
            }
            text.push_str(
                "Use --explain on a selection or --json help query for the full grammar.\n",
            );
        }
        HelpPage::Catalog { .. } => return crate::print::json(value, style),
    }
    polylogue_render::terminal::escape(&text)
}

fn declarations(
    subject: &str,
    unit: Option<&str>,
    page_size: Option<u64>,
    cursor: Option<&str>,
) -> Result<HelpPage, String> {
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
    Ok(HelpPage::Catalog {
        subject: subject.into(),
        unit: unit.map(|u| u.name().into()),
        total,
        entries: entries
            .into_iter()
            .skip(offset)
            .take(end - offset)
            .collect(),
        next: (end < total).then(|| format!("{prefix}{end}")),
    })
}

fn entries(subject: &str, unit: Option<Unit>) -> Result<Vec<Value>, String> {
    Ok(match subject {
        "origins" => polylogue_sources::ORIGINS.iter().map(|o|json!({
            "name":o.name,"root":o.root.default,"environment":o.root.env,"locations":o.locations
        })).collect(),
        "derived" => polylogue_model::derived::PRODUCTS.iter().map(|product| {
            let mut entry=json!(product);
            entry["tests"]=json!(product.tests);
            entry["figures"]=json!(product.figures);
            entry
        }).collect(),
        "settings" => polylogue_model::settings::CATALOG.iter().map(|item|json!(item)).collect(),
        "keys" => vec![json!({"picker":crate::cli::picker::footer("")})],
        "saved" => polylogue_model::saved_queries::SHIPPED_QUERIES.iter().map(|q|json!({"name":q.name,"query":q.text,"help":q.help})).collect(),
        "kinds" => polylogue_model::annotation::AnnotationKind::ALL.iter().map(|kind| {
            let spec=kind.spec();
            json!({"name":kind.as_str(),"key":format!("{:?}",spec.key),"about":format!("{:?}",spec.about),"value":format!("{:?}",spec.value)})
        }).collect(),
        "channels" => {
            use polylogue_model::live::{LiveState,channel::{HARNESSES,SessionAct,declared_probe,channel}};
            let mut rows=Vec::new();
            for harness in HARNESSES {
                for hosted in [false,true] {
                    if hosted && harness.host.is_none() {continue;}
                    let route=|act,state|match channel(act,state,&declared_probe(harness,hosted,state)) {
                        Ok(c)=>json!(c.as_str()),
                        Err(e)=>json!({"refused":e.reason}),
                    };
                    let send=SessionAct::Send{live:false};
                    rows.push(json!({"harness":harness.name,"hosted":hosted,"protocol":harness.host.filter(|_|hosted).map(|p|p.as_str()),
                        "send_running":route(send,LiveState::Working),"send_ended":route(send,LiveState::Ended),
                        "notice":route(SessionAct::Notice,LiveState::Working),"answer":route(SessionAct::Answer,LiveState::Waiting),
                        "interrupt":route(SessionAct::Interrupt,LiveState::Working),"resume":route(SessionAct::Resume,LiveState::Ended),
                        "context_events":harness.hook_events.iter().filter(|event|event.takes_mail()).map(|event|event.name).collect::<Vec<_>>(),
                        "permission_hook":harness.permission_hook().map(|event|event.name)}));
                }
            }
            rows
        },
        "rows" => {
            let rows = commands::declarations().spec_named("rows").expect("rows operation");
            vec![json!({"operation":"rows","arguments":rows.arguments,"examples":ROW_EXAMPLES})]
        }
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
                "metrics": m.metrics, "whole_archive": m.whole_archive,"reply_schema":m.schema(),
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
            entries.extend(crate::protocol::verbs::declarations().verbs().iter().map(|verb| {
                json!({
                    "kind": "verb", "name": verb.verb(), "signature": verb.signature(),
                    "arguments": verb.input_schema(), "unlisted": unlisted(verb.arguments()),
                })
            }));
            entries.extend(crate::daemon::measure::MEASURES.iter().map(|m|json!({"kind":"measure","name":m.name,"reply_schema":m.schema()})));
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
