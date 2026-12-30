//! The command table: every operation once, with its help and the
//! surfaces that offer it. The CLI and its completions, the MCP tools and
//! the HTTP API under `/api/v1/` are built from it, and its command names
//! are the words a query may not start with.
//!
//! A row's arguments are declared on its request type
//! ([`command_surface::arguments_from_schema`]): a
//! field's doc comment is its help, its serde default its default. An
//! argument has one name everywhere: `--name` on the command line (with
//! `-` for `_`), the property of an MCP tool's input, the field of an HTTP
//! request. Arguments become one checked JSON object by the shared parser.
//! Options acting on the calling machine are typed structs too
//! (`cli::calling_process`). HTTP-only structured bodies use their owning
//! request type; binary inputs reach the daemon directly as bytes.

use crate::cli::{calling_process, local};
use crate::daemon::handler::{Row, daemon};
use crate::daemon::service::handlers as H;
use crate::daemon::service::{acts, browser, feeds, line};
use serde_json::Value;
use std::process::ExitCode;
use std::sync::LazyLock;

/// An operation's home MCP tool. Larger tools also accept smaller tools'
/// operations.
impl ToolAccess {
    pub fn name(self) -> &'static str {
        match self {
            ToolAccess::Read => "polylogue_read",
            ToolAccess::Write => "polylogue_write",
            ToolAccess::Act => "polylogue_act",
        }
    }

    /// The fixed sentences of the tool's description; the lines between
    /// them are generated from the declarations
    /// ([`command_surface::OperationDeclarations::tool_description`]).
    pub fn text(self) -> command_surface::ToolText {
        let (opening, closing, example) = match self {
            ToolAccess::Read => (
                "Read the archive. A call is {operation, arguments}; operation defaults to rows.\n\
                 selection is one query or reference: \"repo:polylogue since:7d\", \"rate limit\", \"tool_calls where outcome:error | group by tool | count\", session:codex:019d..., a chat URL, latest, self, query:NAME, result:ID. No steps lists the rows; each step acts on the same rows, in order. Steps:",
                "explain: true says how a call is read and what it would do, running nothing; dry_run: true resolves the rows and says what each step would do.",
                r#"{"arguments":{"selection":"tool_calls where outcome:error since:1d","steps":[{"verb":"read","around":2}]}}"#,
            ),
            ToolAccess::Write => (
                "Everything polylogue_read does, plus annotations: notes, tags, judgments and saved queries, recorded with you as author. Steps add:",
                "A query matching several rows needs all: true. Each write that changes the archive returns the call that undoes it.",
                r#"{"arguments":{"selection":"self","steps":[{"verb":"note","text":"Catalog stays SQLite","as":"decision"}]}}"#,
            ),
            ToolAccess::Act => (
                "Everything polylogue_write does, plus acts that reach live sessions, web chats and paid providers. Each act is recorded; a sent message cannot be taken back. Post into web chats only on the operator's word. Steps add:",
                "",
                r#"{"arguments":{"selection":"session:codex:019d0f2a","steps":[{"verb":"send","text":"rebase on master first"}]}}"#,
            ),
        };
        command_surface::ToolText {
            opening: opening.into(),
            closing: closing.into(),
            example: example.into(),
        }
    }

    /// A call may have effects that cannot be taken back. Annotation writes
    /// add revisions and every one has its undo; the act tool's acts (a sent
    /// message, an interrupted turn, an answered permission, a paid embedding)
    /// cannot be undone.
    pub fn destructive(self) -> bool {
        matches!(self, ToolAccess::Act)
    }

    /// Writes with the same request ID are applied once.
    pub fn idempotent(self) -> bool {
        !matches!(self, ToolAccess::Act)
    }

    /// Its operations act outside the archive (a web chat, a harness).
    pub fn open_world(self) -> bool {
        matches!(self, ToolAccess::Act)
    }
}

polylogue_model::stored_names! {
    /// The smallest MCP tool that may run a request: one that reads, one
    /// that also writes the archive, or one that also acts outside it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub enum ToolAccess {
        Read => "read",
        Write => "write",
        Act => "act",
    }
}

impl ToolAccess {
    /// The shared access level: acting outside the archive cannot be taken
    /// back, so the act tool holds permanent access.
    pub fn surface(self) -> command_surface::Access {
        match self {
            ToolAccess::Read => command_surface::Access::Read,
            ToolAccess::Write => command_surface::Access::Write,
            ToolAccess::Act => command_surface::Access::Permanent,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cli {
    Subcommand,
    /// A subcommand left out of help: programs run it, people do not.
    Hidden,
    /// A selection and the verbs after it, read by the line parser
    /// (`cli/line.rs`); it is not a subcommand.
    Line,
}
/// The first word of an actual command, from the same table as CLI parsing.
pub(crate) fn is_cli_command(word: &str) -> bool {
    COMMANDS.iter().any(|row| {
        matches!(row.cli, Cli::Subcommand | Cli::Hidden) && row.name.split(' ').next() == Some(word)
    })
}

impl Cli {
    /// Left out of help and completion.
    pub fn hidden(self) -> bool {
        matches!(self, Cli::Hidden | Cli::Line)
    }
}

pub type OutputHandler = fn(
    &command_surface::ParsedCommand,
    &command_surface::Answer<Value>,
    &crate::config::Client,
    bool,
) -> ExitCode;

/// What the command line does in place of one request and its answer: it
/// writes a file or a directory, or follows a stream.
pub type LocalDelivery = fn(
    &command_surface::ParsedCommand,
    &crate::config::Client,
    &command_surface::RunnableRequest,
) -> ExitCode;

/// What runs a command.
#[derive(Clone, Copy)]
pub enum CommandRunner {
    /// The daemon answers through the row's operation.
    Daemon(&'static dyn Row),
    /// Runs in the calling process (the CLI only), with `--json`.
    Local(&'static dyn LocalCommand),
}

/// A command the calling process runs, declared and decoded through its
/// argument type.
pub trait LocalCommand: Sync {
    fn declare(
        &self,
        declarations: &mut command_surface::DeclarationsBuilder,
        row: &'static Command,
    );
    /// Decodes the arguments and runs the command.
    fn run(&self, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode>;
}

/// A local command's function. Its arguments are decoded before it runs, and
/// only it asks for a configuration, so a malformed command line fails even
/// where the configuration would. `Err` is the exit of a failure it printed.
pub struct Local<A>(pub fn(A, &LocalCall<'_>) -> Result<ExitCode, ExitCode>);

/// What a local command runs with. A call that needs no machine identity
/// loads only the client's configuration, so it runs where there is none,
/// such as a package build.
pub struct LocalCall<'a> {
    pub parsed: &'a command_surface::ParsedCommand,
    pub output: crate::config::OutputConfig,
    /// Loads the paths, the archive and the output settings.
    pub client: &'a dyn Fn() -> Result<crate::config::Client, ExitCode>,
    /// Loads the whole deployment.
    pub startup: &'a dyn Fn() -> Result<crate::config::Startup, ExitCode>,
    /// Loads what a harness hook reads.
    pub hook: &'a dyn Fn() -> Result<crate::hook::Setup, ExitCode>,
}

impl<A> LocalCommand for Local<A>
where
    A: command_surface::JsonSchema + serde::de::DeserializeOwned + 'static,
{
    fn declare(
        &self,
        declarations: &mut command_surface::DeclarationsBuilder,
        row: &'static Command,
    ) {
        let mut spec = specification::<A>(row);
        spec.kind = command_surface::OperationKind::Local;
        spec.http_route = None;
        if spec.reason.is_empty() {
            spec.reason = row.help.into();
        }
        declarations
            .declare_local::<A>(spec)
            .expect("local arguments match their declaration");
    }

    fn run(&self, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
        let arguments = A::deserialize(&call.parsed.request.arguments).map_err(|error| {
            crate::cli::fail(
                call.output,
                call.parsed.json,
                polylogue_model::Code::BadRequest,
                &error.to_string(),
            )
        })?;
        (self.0)(arguments, call)
    }
}

/// An argument, the larger tool it may need, and when it needs it.
pub type ArgumentAccess = (&'static str, ToolAccess, fn(&Value) -> bool);

/// The call gives the argument.
fn given(value: &Value) -> bool {
    !value.is_null()
}

/// The paths are one web chat's name, so the browser extension imports
/// that chat's history (`protocol::import::Arguments::provider`).
fn names_a_web_chat(value: &Value) -> bool {
    match value.as_array().map(Vec::as_slice) {
        Some([Value::String(name)]) => polylogue_sources::origin::web_chat_name(name).is_some(),
        _ => false,
    }
}

#[derive(Clone, Copy)]
pub struct Command {
    pub reason: &'static str,
    pub latency: command_surface::LatencyClass,
    pub failures: &'static [command_surface::FailureKind],
    /// The command-line words (`dev sql`), also the operation's name
    /// within its MCP tool; the HTTP route joins them with `/`.
    pub name: &'static str,
    pub help: &'static str,
    /// Options acting on the calling machine (`--to DIR`, `--exec`): the
    /// command line reads them and keeps them out of the request.
    pub calling_process: Option<fn() -> schemars::Schema>,
    /// Read the operation's whole argument object from standard input.
    pub read_stdin: Option<fn() -> Result<Value, crate::daemon::Failure>>,
    /// Command lines on the Morrow archive that help shows under the row.
    pub examples: &'static [&'static str],
    pub run: CommandRunner,
    pub cli: Cli,
    /// The MCP tool that offers this command as an operation.
    pub tool: Option<ToolAccess>,
    pub http: bool,
    /// Mutates state: POST over HTTP, where the origin is checked.
    pub writes: bool,
    /// Arguments that need a larger tool than the row's own: a call whose
    /// argument passes the test (it sees null when the argument is left out)
    /// needs that tool. When one of them needs only the write tool, it is
    /// what writes, and the row without them reads.
    pub argument_access: &'static [ArgumentAccess],
    /// What the command line does with the answer in place of printing it
    /// (`dev schema` writes its result where `--to` names, `status` prints
    /// its own view).
    pub output: Option<OutputHandler>,
    /// What the command line does in place of one request and its printed
    /// answer: `dev feed` follows its events.
    pub deliver: Option<LocalDelivery>,
    /// Answers the command line in its own process, without the daemon,
    /// from the declarations alone (`help`); MCP and HTTP reach the same
    /// function through the row's operation.
    pub answer_here: Option<AnswerHere>,
}

/// An answer computed from a request's arguments and cursor alone.
pub type AnswerHere = fn(&Value, Option<&str>) -> Result<Value, crate::daemon::Failure>;

impl Command {
    /// The access the row needs without its larger arguments: a row of the
    /// read or act tool needs that tool's access, a writing row writes unless
    /// the arguments that write are declared apart, and any other row reads.
    pub fn access(&self) -> ToolAccess {
        let writing_arguments = self
            .argument_access
            .iter()
            .any(|(_, access, _)| *access == ToolAccess::Write);
        match self.tool {
            Some(tool @ (ToolAccess::Read | ToolAccess::Act)) => tool,
            _ if !self.writes || writing_arguments => ToolAccess::Read,
            _ => ToolAccess::Write,
        }
    }

    /// The operation of a row the daemon answers.
    pub(crate) fn operation(&self) -> Option<&'static dyn Row> {
        match self.run {
            CommandRunner::Daemon(operation) => Some(operation),
            CommandRunner::Local(_) => None,
        }
    }

    pub fn cli_words(&self) -> Vec<String> {
        self.name.split(' ').map(str::to_owned).collect()
    }

    pub fn http_path(&self) -> String {
        format!("/{}", self.name.replace(' ', "/"))
    }
}

/// A word that groups commands on the command line (`dev`, `dev schema`).
pub struct Group {
    pub name: &'static str,
    pub help: &'static str,
}

/// A command on the command line only, run by `run`.
const fn cli(run: CommandRunner) -> Command {
    Command {
        reason: "",
        latency: command_surface::LatencyClass::Local,
        failures: &command_surface::FailureKind::ALL,
        name: "",
        help: "",
        calling_process: None,
        read_stdin: None,
        examples: &[],
        run,
        cli: Cli::Subcommand,
        tool: None,
        http: false,
        writes: false,
        argument_access: &[],
        output: None,
        deliver: None,
        answer_here: None,
    }
}

pub const GROUPS: &[Group] = &[
    Group {
        name: "corpus",
        help: "Separate archives of other people's traces, selected with --corpus",
    },
    Group {
        name: "dev",
        help: "Developer queries, schema descriptions and change feed",
    },
    Group {
        name: "dev schema",
        help: "Structure, counts and unread paths from stored revisions",
    },
];

/// Every command, in help order.
pub static COMMANDS: &[Command] = &[
    Command {
        name: "help",
        examples: &["polylogue help units"],
        help: "Read a topic or verb's help, or the full reference with --all",
        reason: "Describe the command and query language",
        answer_here: Some(crate::explain::help),
        tool: Some(ToolAccess::Read),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<H::Help>()))
    },
    Command {
        name: "embed",
        examples: &[
            "polylogue embed",
            "polylogue embed --query 'sessions where physical:true | limit 5'",
        ],
        reason: "Preview embedding work and build it only after confirmation",
        help: "Preview selected texts and cost; --query selects sessions (including | limit N), --yes builds their embedding vectors",
        tool: Some(ToolAccess::Act),
        http: true,
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<H::Embed>()))
    },
    Command {
        name: "install",
        help: "Install harness hooks, Chrome or shell integration, or authorize Google Drive; --dry-run prints what it would write and writes nothing",
        examples: &["polylogue install zsh --dry-run"],
        ..cli(CommandRunner::Local(&Local(local::install)))
    },
    Command {
        name: "rows",
        argument_access: &[("steps", ToolAccess::Act, crate::protocol::verbs::needs_act)],
        reason: "Acts on selected rows with verbs, in order, on every surface",
        // The class of a given line follows its steps (`line::latency`).
        latency: command_surface::LatencyClass::Search,
        help: "Select rows and act on them with verbs, in order; the same line works in the CLI, MCP and the web",
        cli: Cli::Line,
        tool: Some(ToolAccess::Read),
        http: true,
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<line::Line>()))
    },
    Command {
        name: "dev schema infer",
        examples: &["polylogue dev schema infer codex"],
        reason: "Observe stored wire structure that parsed query rows cannot reconstruct",
        latency: command_surface::LatencyClass::Local,
        help: "Infer the structure of stored inputs in the background; by default the latest revision of every origin",
        calling_process: Some(calling_process::schema::<calling_process::SchemaOutput>),
        output: Some(crate::cli::schema::output),
        tool: Some(ToolAccess::Read),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<H::SchemaInfer>()))
    },
    Command {
        name: "dev schema unread",
        examples: &["polylogue dev schema unread codex"],
        reason: "Expose stored wire paths outside the parser coverage",
        latency: command_surface::LatencyClass::Read,
        help: "List the fields of stored inputs that Polylogue neither reads nor keeps, with how often each occurs and whether it is new",
        calling_process: Some(calling_process::schema::<calling_process::SchemaOutput>),
        output: Some(crate::cli::schema::output),
        tool: Some(ToolAccess::Read),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<H::SchemaUnread>()))
    },
    Command {
        name: "dev schema diff",
        examples: &["polylogue dev schema diff /home/op/before.json /home/op/after.json"],
        help: "Compare explicit inferred schema files recursively, with sample differences labeled",
        calling_process: Some(calling_process::schema::<calling_process::SchemaOutput>),
        ..cli(CommandRunner::Local(&Local(crate::cli::schema::diff)))
    },
    Command {
        name: "dev verify",
        examples: &["polylogue dev verify /home/op/restored --manifest revisions.tsv --json"],
        help: "Check a stopped archive without an index or daemon, optionally against an earlier copy",
        ..cli(CommandRunner::Local(&Local(local::verify)))
    },
    Command {
        name: "dev discover",
        examples: &["polylogue dev discover /home/op --json"],
        help: "List every file the daemon's discovery finds with ROOT as home, newest first, without an archive or daemon",
        ..cli(CommandRunner::Local(&Local(local::discover)))
    },
    Command {
        name: "dev recompute",
        examples: &["polylogue dev recompute summary --json"],
        help: "Compute one group of index tables (summary, live, capture_facts, search) again and report how it ended and how long it took",
        reason: "Measure or redo the recompute of one index table group on demand",
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<H::Recompute>()))
    },
    Command {
        name: "dev reparse",
        examples: &["polylogue dev reparse codex --json"],
        help: "Parse every stored input of one origin again, newest first, and report how long it took",
        reason: "Measure or redo the parse of one origin's stored inputs on demand",
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<H::Reparse>()))
    },
    Command {
        name: "corpus create",
        examples: &[
            "polylogue corpus create morrow-study",
            "polylogue corpus create trace-commons --dataset trace-commons",
        ],
        help: "Make an empty corpus: an archive for external traces with its own settings and state. Delete its directory to remove it",
        ..cli(CommandRunner::Local(&Local(
            crate::corpus::commands::create,
        )))
    },
    Command {
        name: "corpus list",
        examples: &["polylogue corpus list --json"],
        help: "List the corpora with their directory, size and dataset",
        ..cli(CommandRunner::Local(&Local(crate::corpus::commands::list)))
    },
    Command {
        name: "corpus datasets",
        examples: &["polylogue corpus datasets trace-commons"],
        help: "List public trace datasets, each at a pinned revision with its license, size and digests, and the commands that fetch and import one",
        ..cli(CommandRunner::Local(&Local(
            crate::corpus::commands::datasets,
        )))
    },
    Command {
        name: "demo",
        examples: &["polylogue demo /home/op/morrow-demo"],
        help: "Prepare a separate Morrow archive and walk through search, tool outcomes, parents, costs and notes",
        ..cli(CommandRunner::Local(&Local(crate::demo::tour)))
    },
    Command {
        name: "status",
        examples: &[
            "polylogue status",
            "polylogue status --vectors",
            "polylogue status --verify --manifest /home/op/archive.tsv",
        ],
        help: "What the archive holds and what the daemon is doing; --vectors counts stored vectors, --verify checks every stored byte in the background (CLI only)",
        reason: "Orient the caller with measured archive and daemon state",
        latency: command_surface::LatencyClass::Status,
        output: Some(crate::cli::status_output),
        tool: Some(ToolAccess::Read),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<H::Status>()))
    },
    Command {
        name: "assistant-event",
        examples: &["polylogue assistant-event"],
        help: "Store one versioned shell assistant event from standard input",
        reason: "Store the first-party shell assistant's events in the archive and say where they are",
        read_stdin: Some(local::assistant_frame),
        writes: true,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<H::AssistantEvent>()))
    },
    Command {
        name: "rebuild-index",
        examples: &["polylogue rebuild-index"],
        help: "Build an index from stored inputs while the existing one serves, then install the replacement",
        reason: "Replace the installed index from the archive's originals while capture and reads continue",
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<H::RebuildIndex>()))
    },
    Command {
        name: "hold-writes",
        examples: &["polylogue hold-writes"],
        help: "Have the stopped archive hold authored writes from its next start: it captures, indexes and answers, and takes no notes, settings, requests or messages until accept-writes",
        ..cli(CommandRunner::Local(&Local(local::hold_writes)))
    },
    Command {
        name: "accept-writes",
        examples: &["polylogue accept-writes"],
        help: "Have an archive that holds authored writes accept them, for good; the operator only",
        reason: "End the trial of a new archive by the operator's one explicit action",
        latency: command_surface::LatencyClass::Write,
        writes: true,
        ..cli(CommandRunner::Daemon(daemon::<H::AcceptWrites>()))
    },
    Command {
        name: "daemon",
        examples: &["polylogue daemon"],
        help: "Run the daemon in the foreground",
        ..cli(CommandRunner::Local(&Local(local::daemon)))
    },
    Command {
        name: "import",
        examples: &[
            "polylogue import /home/op/morrow/export.json --origin chatgpt",
            "polylogue import chatgpt --since 2026-01-01",
        ],
        help: "Store explicit files, directories and bundles through the daemon. The typed report lists imported and already stored paths, classifications and refusals, packages and authored restoration counts. Primary authored restores awaiting confirmation are pending. One web chat's name (chatgpt, claude-ai, gemini, grok) has the browser extension import its history instead: one job per provider, --since, --cancel, --wait; a file named like one is ./chatgpt",
        reason: "Capture explicitly selected source bytes and restore the notes and other user records a bundle carries",
        latency: command_surface::LatencyClass::Aggregate,
        tool: Some(ToolAccess::Write),
        http: true,
        writes: true,
        argument_access: &[
            ("provider", ToolAccess::Act, given),
            ("paths", ToolAccess::Act, names_a_web_chat),
        ],
        ..cli(CommandRunner::Daemon(daemon::<H::Import>()))
    },
    Command {
        name: "internal advisory",
        reason: "Offer one operator-judged file pointer without delaying the prompt",
        latency: command_surface::LatencyClass::Read,
        help: "One current operator-judged decision or correction for a file named in a prompt; silent when unavailable within 20 ms or on cooldown",
        tool: None,
        http: true,
        cli: Cli::Hidden,
        ..cli(CommandRunner::Daemon(daemon::<H::Advisory>()))
    },
    Command {
        name: "set",
        examples: &["polylogue set browser.actions"],
        help: "List the typed runtime settings catalog, read KEY, or write KEY VALUE. Includes reading.alternates, browser.actions, embed.* and plan.*. Attention settings are kept in this archive",
        reason: "Inspect declared runtime settings and author changes at their declared scope",
        latency: command_surface::LatencyClass::Write,
        tool: Some(ToolAccess::Write),
        http: true,
        writes: true,
        argument_access: &[("value", ToolAccess::Write, given)],
        ..cli(CommandRunner::Daemon(daemon::<H::Setting>()))
    },
    Command {
        name: "dev feed",
        reason: "Give a consumer every change since its last applied position, once",
        examples: &["polylogue dev feed"],
        help: "A finite JSON-lines change feed; persist its new position only after applying the complete batch",
        deliver: Some(crate::cli::changes::run),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<feeds::Changes>()))
    },
    Command {
        name: "start",
        examples: &[
            "polylogue start 'Summarize the current work' --in codex --cwd /home/op/morrow",
            "polylogue start 'Summarize the attached notes' --in chatgpt --attach /home/op/morrow/notes.md",
        ],
        help: "Start a session Polylogue hosts on the harness's control protocol (Codex's app-server, Claude Code stream-json, Gemini CLI and Hermes ACP): its approvals, questions and turns can then be answered, steered and interrupted from anywhere, and it survives a daemon restart. With --role, an instance of that role: its harness, with its instructions. With --in chatgpt, the browser extension drafts a new web conversation (--model, --effort, --project, --attach); --submit sends it, held for the operator's answer when anyone else asks",
        reason: "Starts a harness session; no query selects one that does not exist yet",
        tool: Some(ToolAccess::Act),
        http: true,
        writes: true,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<acts::StartSession>()))
    },
    Command {
        name: "dev import-status",
        examples: &[
            "polylogue dev import-status 0000000000000000000000000000000000000000000000000000000000000000",
        ],
        help: "Check recorded inputs by their BLAKE3 addresses and report their parser and readability state from the serving index",
        reason: "Recover the current state of an import after a lost reply without importing its bytes again",
        ..cli(CommandRunner::Daemon(daemon::<H::ImportStatus>()))
    },
    Command {
        name: "dev pack-stopped",
        examples: &[
            "polylogue dev pack-stopped /home/op/restored unique.pack --external-from /home/op/ordinary",
        ],
        help: "Write a recovery pack directly from a stopped home without opening an index or starting a daemon",
        ..cli(CommandRunner::Local(&Local(local::pack_stopped)))
    },
    Command {
        name: "dev pack",
        examples: &[
            "polylogue dev pack archive.pack",
            "polylogue dev pack unique.pack --external-from /home/op/ordinary",
            "polylogue dev pack later.pack --since archive.pack",
        ],
        help: "Write the archive's evidence as one pack: every stored input with its history, notes, queries and paid vectors. `polylogue import` reads it into another archive",
        reason: "Move or keep an archive's evidence apart from the layout of its files",
        ..cli(CommandRunner::Daemon(daemon::<H::Pack>()))
    },
    Command {
        name: "dev input",
        examples: &[
            "polylogue dev input 0000000000000000000000000000000000000000000000000000000000000000 --to original.jsonl",
        ],
        help: "The stored bytes of one input, whether or not a parser reads it",
        reason: "Read an original no parser reads, or compare a parsed one with its source",
        calling_process: Some(calling_process::schema::<calling_process::StoredInputOutput>),
        output: Some(crate::cli::stored_input::output),
        tool: Some(ToolAccess::Read),
        http: true,
        ..cli(CommandRunner::Daemon(daemon::<H::StoredInput>()))
    },
    Command {
        name: "dev sql",
        examples: &["polylogue dev sql 'SELECT id FROM v1_sessions'"],
        help: "Read-only SQL. Programs read the views v1_sessions, v1_messages, v1_tool_calls, v1_links and v1_annotations, whose names and columns stay; the tables change with the index format",
        reason: "Run expert read-only queries over the stable archive views",
        latency: command_surface::LatencyClass::Aggregate,
        http: true,
        tool: Some(ToolAccess::Read),
        ..cli(CommandRunner::Daemon(daemon::<H::Sql>()))
    },
    Command {
        name: "web",
        examples: &["polylogue web"],
        help: "Open the web reader",
        ..cli(CommandRunner::Local(&Local(local::web)))
    },
    Command {
        name: "internal browser-host",
        help: "The browser extension's native messaging host; Chrome starts it",
        cli: Cli::Hidden,
        tool: None,
        ..cli(CommandRunner::Local(&Local(local::browser_host)))
    },
    Command {
        name: "mcp",
        examples: &["polylogue mcp"],
        help: "Serve MCP over stdio",
        ..cli(CommandRunner::Local(&Local(local::mcp)))
    },
    Command {
        name: "internal hook",
        help: "Called by a harness hook; reads the event from stdin and answers with context when the event takes it: the brief at session start, the brief of a session whose ID or supported web link is pasted",
        tool: None,
        cli: Cli::Hidden,
        ..cli(CommandRunner::Local(&Local(local::hook)))
    },
    Command {
        name: "internal host",
        help: "Started by the daemon for a session it hosts over stdio (Claude Code stream-json, Gemini CLI and Hermes ACP): holds the agent's stdin and stdout so a daemon restart never ends it, and relays them to the daemon's connection",
        tool: None,
        cli: Cli::Hidden,
        ..cli(CommandRunner::Local(&Local(local::host)))
    },
    Command {
        name: "internal complete",
        reason: "Complete an unfinished query at its cursor position",
        latency: command_surface::LatencyClass::Completion,
        help: "Complete a query at a UTF-8 byte offset using its full scope and suffix",
        cli: Cli::Hidden,
        http: true,
        tool: None,
        ..cli(CommandRunner::Daemon(daemon::<H::CompleteOperation>()))
    },
    // Rows the hooks, the browser extension's host and the operator's own
    // pages ask; no person types them.
    Command {
        name: "internal delivery-event",
        reason: "A hook reports what happened to a delivery it was handed",
        help: "Record what happened to a delivery after it was handed out",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<H::DeliveryEvent>()))
    },
    Command {
        name: "internal mail-claim",
        reason: "A session's hook takes the messages and notices waiting for it",
        help: "Take the messages and notices pending for a session",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<acts::MailClaim>()))
    },
    Command {
        name: "internal permission",
        reason: "The synchronous permission hook asks for a decision given ahead",
        help: "A decision given ahead for a session's pending tool request",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<acts::StandingPermission>()))
    },
    Command {
        name: "internal chat claim",
        reason: "The extension takes the oldest queued chat action",
        help: "Take the oldest queued chat action for an extension instance",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<browser::ChatClaim>()))
    },
    Command {
        name: "internal chat report",
        reason: "The extension reports the progress or outcome of a chat action",
        help: "Report a held chat action's progress or outcome",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<browser::ChatReport>()))
    },
    Command {
        name: "internal pending",
        help: "Show the permission requests held by hosted sessions",
        reason: "Waiting shows the exact permission an answer can reach",
        cli: Cli::Hidden,
        http: true,
        latency: command_surface::LatencyClass::Read,
        ..cli(CommandRunner::Daemon(daemon::<browser::Pending>()))
    },
    Command {
        name: "internal chat answer",
        http: true,
        reason: "The extension's popup gives the operator's answer to a held turn",
        help: "Allow or deny a held chat action, as `answer allow|deny` does",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<browser::HeldTurnAnswer>()))
    },
    Command {
        name: "internal chat attachment",
        reason: "The extension fetches the bytes of a file a chat action attaches",
        help: "The bytes of a chat action's attachment, base64",
        cli: Cli::Hidden,
        tool: None,
        ..cli(CommandRunner::Daemon(daemon::<browser::ChatAttachment>()))
    },
    Command {
        name: "internal import claim",
        reason: "The extension takes the import job it holds or the oldest waiting one",
        help: "Take an import job for an extension instance",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<browser::ImportJobClaim>()))
    },
    Command {
        name: "internal import check",
        reason: "The extension confirms it still holds an import job before each provider request",
        help: "Check a held import job's claim without writing",
        cli: Cli::Hidden,
        tool: None,
        ..cli(CommandRunner::Daemon(daemon::<browser::ImportJobCheck>()))
    },
    Command {
        name: "internal import report",
        reason: "The extension reports an import job's progress",
        help: "Report a held import job's progress or outcome",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<browser::ImportJobReport>()))
    },
    Command {
        name: "internal conversations",
        reason: "The extension asks what the archive holds of the conversations it lists",
        help: "What the archive holds of some of a web chat's conversations",
        cli: Cli::Hidden,
        tool: None,
        ..cli(CommandRunner::Daemon(daemon::<browser::Conversations>()))
    },
    Command {
        name: "internal reader-url",
        reason: "The extension opens the running reader",
        help: "The running reader's address, with its sign-in where the listener has a token",
        cli: Cli::Hidden,
        tool: None,
        ..cli(CommandRunner::Daemon(daemon::<browser::ReaderUrl>()))
    },
    Command {
        name: "internal selection-note",
        reason: "A selection in a chat web page becomes the operator's note on its message",
        help: "Save a browser selection as a note on its message",
        cli: Cli::Hidden,
        writes: true,
        tool: None,
        latency: command_surface::LatencyClass::Write,
        ..cli(CommandRunner::Daemon(daemon::<H::SelectionNote>()))
    },
];

/// The command called `name` (`dev sql`).
pub fn command(name: &str) -> Option<&'static Command> {
    COMMANDS.iter().find(|c| c.name == name)
}

pub const PRODUCT: &str = "polylogue";

/// The default read deadline of each latency class.
pub fn deadlines() -> command_surface::Deadlines {
    let mut deadlines = command_surface::Deadlines::default();
    for (class, milliseconds) in [
        (command_surface::LatencyClass::Status, 80),
        // A read's budget is 100 ms, but reads of long sessions and
        // filtered listings over a large archive take a second or more
        // today; a deadline at the budget would refuse them.
        (command_surface::LatencyClass::Read, 2000),
        (command_surface::LatencyClass::Search, 2000),
        (command_surface::LatencyClass::Brief, 2000),
        (command_surface::LatencyClass::Aggregate, 400),
    ] {
        deadlines.set(class, Some(std::time::Duration::from_millis(milliseconds)));
    }
    deadlines
}

/// The time a latency class gives the first page of a paged answer, end to
/// end: the budget an optional part of the reply must not take it past.
pub fn first_page_budget(class: command_surface::LatencyClass) -> Option<std::time::Duration> {
    let milliseconds = match class {
        command_surface::LatencyClass::Read => 100,
        command_surface::LatencyClass::Search => 250,
        _ => return None,
    };
    Some(std::time::Duration::from_millis(milliseconds))
}

/// One row as the shared declarations describe it, its arguments read
/// from its request type `A` and its calling-process options.
pub(crate) fn specification<A: command_surface::JsonSchema>(
    command: &Command,
) -> command_surface::OperationSpec {
    let mut arguments = if command.read_stdin.is_some() {
        Vec::new()
    } else {
        command_surface::arguments_from_schema(schemars::schema_for!(A).as_value(), false)
            .unwrap_or_else(|failure| panic!("{}: {}", command.name, failure.message))
    };
    if let Some(calling_process) = command.calling_process {
        arguments.extend(
            command_surface::arguments_from_schema(calling_process().as_value(), true)
                .unwrap_or_else(|failure| panic!("{}: {}", command.name, failure.message)),
        );
    }
    command_surface::OperationSpec {
        name: command.name.into(),
        command: command.cli_words(),
        summary: command.help.into(),
        reason: command.reason.into(),
        kind: command_surface::OperationKind::Request {
            tool: command.tool.map(|tool| tool.as_str().into()),
        },
        http_route: command
            .http
            .then(|| format!("/api/v1{}", command.http_path())),
        latency: command.latency,
        failures: command.failures.to_vec(),
        access: command.access().surface(),
        arguments,
        listed: !command.cli.hidden(),
    }
}

/// The operation declarations: schemas, help, MCP tools and rendering,
/// without handlers. Clients use them without a daemon.
pub fn declarations() -> &'static std::sync::Arc<command_surface::OperationDeclarations> {
    static DECLARATIONS: LazyLock<std::sync::Arc<command_surface::OperationDeclarations>> =
        LazyLock::new(|| {
            let steps = crate::protocol::verbs::declarations();
            let mut declarations =
                command_surface::OperationDeclarations::builder(PRODUCT, deadlines());
            declarations.accept(command_surface::RequestOption::Cursor);
            declarations.accept(command_surface::RequestOption::BudgetTokens);
            declarations.accept(command_surface::RequestOption::Format);
            for code in polylogue_model::Code::ALL {
                declarations
                    .register_failure_code(code.as_str(), crate::protocol::kind(*code))
                    .expect("failure classification is unique");
            }
            let mut declared_tools = Vec::new();
            for &tool in ToolAccess::ALL {
                if COMMANDS
                    .iter()
                    .any(|command| command.tool == Some(tool) && command.operation().is_some())
                {
                    declarations
                        .declare_tool(command_surface::ToolFamily {
                            name: tool.as_str().into(),
                            access: tool.surface(),
                            // Replaced by the generated description once
                            // the rows and verbs are declared.
                            description: tool.text().opening,
                            open_world: tool.open_world(),
                            idempotent: tool.idempotent(),
                            destructive: tool.destructive(),
                        })
                        .expect("declared tool is unique");
                    declared_tools.push(tool);
                }
            }
            for command in COMMANDS.iter() {
                match command.run {
                    CommandRunner::Local(local) => local.declare(&mut declarations, command),
                    CommandRunner::Daemon(operation) => {
                        operation.declare(&mut declarations, command)
                    }
                }
                if command.cli == Cli::Line {
                    declarations
                        .declare_steps(command.name, "steps", steps.clone())
                        .expect("the line's steps are declared once");
                }
                for (argument, access, needs) in command.argument_access {
                    declarations
                        .declare_argument_access(command.name, argument, access.surface(), *needs)
                        .unwrap_or_else(|failure| {
                            panic!("{} {argument}: {}", command.name, failure.message)
                        });
                }
            }
            // A comparison is one more piece of evidence each time, unlike the
            // other verdicts of `judge`.
            declarations
                .state_request_ids(
                    "rows",
                    |arguments| {
                        !arguments["steps"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .any(|step| {
                                step["verb"] == "judge"
                                    && !(step["on"].is_null() && step["seed"].is_null())
                            })
                    },
                    polylogue_store::user_writes::new_request_id,
                )
                .expect("the line declares its state writes once");
            for &tool in ToolAccess::ALL {
                if declared_tools.contains(&tool) {
                    declarations
                        .describe_tool(tool.as_str(), &tool.text())
                        .expect("a declared tool is described");
                }
            }
            declarations
                .set_tool_default("read", "rows")
                .expect("rows belongs to the read tool");
            declarations.finish()
        });
    &DECLARATIONS
}

#[cfg(test)]
mod tests;
