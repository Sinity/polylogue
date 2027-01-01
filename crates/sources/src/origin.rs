//! The origin table: one declaration per origin, naming where its files
//! live, how a file is recognized and which parser reads it.

use crate::locations::{SideFile, SideKind};
use crate::parse::Parse;
use polylogue_model::{QuotaLimit, Route};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Parsed into sessions and messages.
    Parsed,
    /// Collected as original bytes or committed row dumps, with parse state
    /// `no_parser_yet` until the origin has a parser.
    NoParser,
    /// Bytes kept with no records in them: the images, audio and HTML an
    /// export carries beside its conversations. Messages refer to them.
    Kept,
}

/// How an input reaches Polylogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arrival {
    /// A file the tool keeps writing at a fixed location.
    Live,
    /// An export the operator brings in with `polylogue import`.
    Import,
    /// A spool Polylogue's own hook, process watcher or browser extension
    /// writes.
    Spool,
    /// An in-process receiver admits original records directly to the archive.
    Receiver,
}

/// What names an input, which decides whether a move, a recompression or a
/// second machine continues it or starts another one.
#[derive(Debug, Clone, Copy)]
pub enum InputIdentity {
    /// The machine and the path: `blake3(machine \0 path bytes)`, the first
    /// 32 hex digits. A file the tool keeps at one place.
    Location,
    /// An ID the provider writes into the file, with the machine
    /// (`codex:rollout:<session id>@<machine>`), for a tool that moves or
    /// compresses its own files. A complete first record without an ID is
    /// kept at its location with a refusal.
    ProviderId(ProviderId),
    /// The bytes: the full BLAKE3 hex of an imported file.
    Content,
}

impl InputIdentity {
    /// The input a provider's own ID names on `machine`: no two machines
    /// write chains of one input.
    pub fn provider_named(id: &str, machine: &str) -> String {
        format!("{id}@{machine}")
    }
}

/// How a file names itself by the ID its provider writes into it.
#[derive(Debug, Clone, Copy)]
pub struct ProviderId {
    /// Whether the file at a path is one named by the ID it states; the
    /// origin's other files are named by their location.
    pub named: fn(&Path) -> bool,
    /// How the decoded file names its input, from its first record.
    pub read: fn(&mut dyn std::io::BufRead) -> std::io::Result<RecordedId>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum RecordedId {
    Named(String),
    Incomplete,
    Unrecognized,
}

/// Visits the local file paths written in a source record.
pub(crate) type VisitLocalReferences =
    fn(&polylogue_model::Json, &mut dyn FnMut(&str) -> std::io::Result<()>) -> std::io::Result<()>;

/// Local files an origin's records refer to (images attached by path),
/// captured when the record is read.
#[derive(Clone, Copy)]
pub struct LocalReferences {
    /// The working directory a record states for the records after it,
    /// against which a relative reference resolves.
    pub directory: fn(&polylogue_model::Json) -> Option<&str>,
    /// Each local file a record refers to, as the record writes it.
    pub each: VisitLocalReferences,
}

/// The origin of a tool's context files no parser reads.
pub const TOOL_CONTEXT: &str = "tool-context";
/// The origin of a tool's databases no parser reads.
pub const TOOL_DATABASE: &str = "tool-database";

/// How `polylogue import` recognizes an origin's files (docs/capture.md,
/// Import). One rule per origin: its `recognize`, given the whole document.
pub struct Import {
    /// A file on its own, or a member of a package that is no provider's
    /// export.
    pub alone: StandaloneRule,
    /// The provider export this origin's files arrive in, and which of its
    /// members are this origin's.
    pub member: Option<Member>,
    /// Whether a file this origin recognizes on its own makes the files
    /// beside it members of its package, kept with it.
    pub holds_package: fn(&Path) -> bool,
}

/// How a file on its own is recognized as an origin's.
pub enum StandaloneRule {
    /// Never on its own.
    No,
    /// Wherever it lies, by the origin's `recognize`: a declared structure,
    /// named among the structures a refusal lists as tried.
    Structure(&'static str),
    /// When its path keeps one of the origin's locations and `recognize`
    /// accepts it: a tool's file outside the tool's root.
    Layout,
    /// As `Layout`, and also wherever it lies when its file name is one the
    /// provider names by the ID its first record states and that record
    /// states one ([`OriginSpec::states_its_id`]): a copied folder of a
    /// tool's files under any name. Import only; named among the structures
    /// a refusal lists as tried.
    LayoutOrRecordedId(&'static str),
    /// Only with `--origin NAME`: the shape has no reliable structure.
    Named,
}

/// Which members of a provider export are an origin's.
pub struct Member {
    pub package: Package,
    /// From the member's path inside the import (`export.zip!/a/b.json`),
    /// its file name, and whether this origin recognizes it on its own.
    pub is: fn(&str, &str, bool) -> bool,
}

/// The provider exports import knows by their structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Package {
    ChatGpt,
    ClaudeAi,
    Takeout,
    AiderPair,
}

impl Package {
    /// The structure's name among the structures a refusal lists as tried.
    pub fn structure(self) -> &'static str {
        match self {
            Package::ChatGpt => "ChatGPT export",
            Package::ClaudeAi => "claude.ai export",
            Package::Takeout => "Google Takeout",
            Package::AiderPair => "Aider paired histories",
        }
    }

    pub const ALL: [Package; 4] = [
        Package::ChatGpt,
        Package::ClaudeAi,
        Package::Takeout,
        Package::AiderPair,
    ];

    /// Whether a member named `name` makes its directory the root of a
    /// package, whose deeper members (assets, sidecars) join it.
    pub fn root_name(name: &str) -> bool {
        conversations_name(name)
            || name == crate::grok::EXPORT
            || name == crate::codex_cloud::EXPORT
            || name == crate::aider::HISTORY
    }

    /// The directory name that roots a Google Takeout part.
    pub const TAKEOUT: &str = "Takeout";

    /// The package the members under one root form, from each member's file
    /// name and the origin that recognizes it on its own; an error when the
    /// members declare two exports at once.
    pub fn of(
        root: &Path,
        members: &[(&str, Option<&OriginSpec>)],
    ) -> Result<Option<Package>, &'static str> {
        if root.file_name().is_some_and(|name| name == Self::TAKEOUT) {
            return Ok(Some(Package::Takeout));
        }
        let has = |name: &str| members.iter().any(|(member, _)| *member == name);
        // An export's conversations, recognized as its provider's, or named
        // beside the export's account file.
        let conversations = |package: Package, account: &str| {
            members.iter().any(|(name, origin)| {
                conversations_name(name)
                    && (origin.is_some_and(|origin| {
                        origin
                            .import
                            .member
                            .as_ref()
                            .is_some_and(|member| member.package == package)
                    }) || has(account))
            })
        };
        let chatgpt = conversations(Package::ChatGpt, "user.json");
        let claude = conversations(Package::ClaudeAi, "users.json");
        match (chatgpt, claude) {
            (true, true) => {
                Err("export package declares conflicting ChatGPT and claude.ai structures")
            }
            (false, true) => Ok(Some(Package::ClaudeAi)),
            (true, false) => Ok(Some(Package::ChatGpt)),
            (false, false) if has(crate::aider::HISTORY) && has(crate::aider::COMPANION) => {
                Ok(Some(Package::AiderPair))
            }
            (false, false) => Ok(None),
        }
    }

    /// What becomes of a member of this package that no origin's member
    /// rule takes.
    pub fn others(self, path: &str) -> UnclaimedMemberRule {
        match self {
            Package::ChatGpt | Package::ClaudeAi => UnclaimedMemberRule::Kept,
            // Other Takeout products are refused members.
            Package::Takeout if TAKEOUT_KEPT.iter().any(|product| path.contains(product)) => {
                UnclaimedMemberRule::Kept
            }
            Package::Takeout => UnclaimedMemberRule::Refused,
            Package::AiderPair => UnclaimedMemberRule::Alone,
        }
    }
}

/// The Takeout products whose files are kept: Gemini Apps activity, AI
/// Studio prompts, Gems and NotebookLM.
const TAKEOUT_KEPT: &[&str] = &[
    "My Activity/Gemini Apps/",
    "Drive/Google AI Studio/",
    "Gemini/",
    "NotebookLM/",
];

/// `conversations.json`, or a shard `conversations-NNN.json`.
pub(crate) fn conversations_name(name: &str) -> bool {
    name.starts_with("conversations") && name.ends_with(".json")
}

/// What becomes of a package member no origin's member rule takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnclaimedMemberRule {
    /// Stored as a member of the export, with no parser.
    Kept,
    /// Refused: counted and not stored.
    Refused,
    /// Recognized as if it were on its own.
    Alone,
}

fn always(_: &Path) -> bool {
    true
}

impl Import {
    /// A file import never takes on its own; no export holds it.
    pub(crate) const NOT_IMPORTED: Import = Import {
        alone: StandaloneRule::No,
        member: None,
        holds_package: always,
    };

    /// A tool's file, recognized outside its root by its layout.
    pub const LAYOUT: Import = Import {
        alone: StandaloneRule::Layout,
        member: None,
        holds_package: always,
    };
}

/// The directory an origin's locations are relative to: the tool's own
/// override variable when it is set, otherwise a directory under home.
/// Exactly where the tool itself writes: Claude Code
/// honours `CLAUDE_CONFIG_DIR`, Codex `CODEX_HOME`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Root {
    pub env: Option<&'static str>,
    /// Relative to home; empty for home itself.
    pub default: &'static str,
}

impl Root {
    pub const HOME: Root = Root {
        env: None,
        default: "",
    };
    /// The root of Polylogue's own state directory ([`STATE_DIR`] under
    /// it): the spools its hook, browser host and collectors write.
    pub const STATE: Root = Root {
        env: Some("XDG_STATE_HOME"),
        default: ".local/state",
    };
}

/// A root a tool lets its own configuration file move: the tool reads
/// `key` from `file` (under the root `file_root`) first, then the root's
/// variable, and otherwise uses the root `otherwise`. Polylogue resolves it
/// the same way, once, where it reads the environment.
#[derive(Debug, Clone, Copy)]
pub struct RootSetting {
    pub root: Root,
    pub file_root: Root,
    pub file: &'static str,
    pub key: &'static str,
    pub otherwise: Root,
}

/// Every root a tool's configuration can move.
pub static ROOT_SETTINGS: &[RootSetting] = &[crate::codex::database::SQLITE_HOME];

/// Where `root` lies, given the absolute directories the root variables
/// name (`dirs`, by variable) and `home`.
pub(crate) fn root_dir(
    root: Root,
    home: &Path,
    dirs: &std::collections::BTreeMap<String, PathBuf>,
) -> PathBuf {
    match root.env.and_then(|variable| dirs.get(variable)) {
        Some(dir) => dir.clone(),
        None => home.join(root.default),
    }
}

impl RootSetting {
    /// The directory this root lies in. `configured` reads the setting from
    /// the tool's configuration file at the path it is given; a relative
    /// value is relative to that file's directory.
    pub fn resolve(
        &self,
        home: &Path,
        dirs: &std::collections::BTreeMap<String, PathBuf>,
        configured: impl FnOnce(&Path, &str) -> Option<String>,
    ) -> PathBuf {
        let directory = root_dir(self.file_root, home, dirs);
        if let Some(value) = configured(&directory.join(self.file), self.key) {
            return directory.join(value);
        }
        match self.root.env.and_then(|variable| dirs.get(variable)) {
            Some(dir) => dir.clone(),
            None => root_dir(self.otherwise, home, dirs),
        }
    }
}

/// Polylogue's own directory under [`Root::STATE`]. Every spool origin's
/// locations lie under it.
pub const STATE_DIR: &str = "polylogue";

/// Every root an override variable can move, once each, from the origins and
/// the tools' own homes: the variables a deployment reads to find inputs.
pub fn variable_roots() -> Vec<(&'static str, Root)> {
    let mut roots: Vec<(&'static str, Root)> = ORIGINS
        .iter()
        .map(|origin| origin.root)
        .chain(crate::locations::TOOLS.iter().map(|tool| tool.root))
        .filter_map(|root| Some((root.env?, root)))
        .collect();
    roots.sort_by_key(|(variable, _)| *variable);
    roots.dedup_by_key(|(variable, _)| *variable);
    roots
}

/// Which evidence a database contributes. Derived tables can establish
/// membership independently of the original records they repeat.
#[derive(Debug, Clone, Copy)]
pub enum DatabaseRows {
    All,
    Membership {
        tables: &'static [&'static str],
        column: &'static str,
    },
}

/// What is stored for a file found at an origin's location.
#[derive(Debug, Clone, Copy)]
pub enum Capture {
    /// The file's bytes.
    Bytes,
    /// A tool's SQLite database: a typed row dump of its rows,
    /// written by the store and parsed in place of the database, never
    /// page images. `is_input` says which found files are databases; the
    /// origin's other files are stored as bytes.
    RowDump {
        is_input: fn(&Path) -> bool,
        rows: fn(&Path) -> DatabaseRows,
    },
}

impl Capture {
    pub fn is_row_dump(&self) -> bool {
        matches!(self, Capture::RowDump { .. })
    }
}
/// A part of the parsers with its own version: one origin's parser, or a
/// piece several parsers share. Its name is written beside the code it
/// versions and never derived from where that code lives, so moving or
/// renaming a module changes no stored parser version. A shared module
/// without its own part says in its module documentation which part
/// versions it. The format fixtures catch an origin whose output changes
/// while its version does not, which is also what an origin that omits a
/// shared part it reads shows when that part changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserPart {
    /// Lowercase words joined by hyphens; never holds `=` or `,`.
    pub name: &'static str,
    pub version: u32,
}

impl ParserPart {
    pub const fn new(name: &'static str, version: u32) -> Self {
        Self { name, version }
    }
}

/// What a new version of one part reads differently from the listed
/// versions: chains it does not touch keep their parse and
/// take the new version, and only the others are read again. It is declared
/// beside the part and removed when the part changes again.
pub struct NarrowChange {
    pub part: ParserPart,
    /// Earlier versions covered by this change, oldest first.
    pub from: &'static [u32],
    /// Previously unreadable records can now yield rows.
    pub retry_unreadable: bool,
    /// Whether a prompt of this text may be read otherwise. A chain that
    /// states such a prompt is read again.
    /// With no predicate the upgrade needs no message bodies.
    pub prompt: Option<fn(&str) -> bool>,
    /// The declarations that only read more than before, each with the kind
    /// of the records it is compared with. What a chain's records held is
    /// restated under them ([`crate::fields::Fields::restate`]).
    pub fields: &'static [(&'static str, &'static crate::fields::Fields)],
}

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: ParserPart = ParserPart::new("origin-table", 1);

/// The command line reader every parser classifies prompts with.
const COMMANDS: ParserPart = ParserPart::new("commands", polylogue_model::command::VERSION);

/// The parts an origin's parser is made of: the shared record readers and
/// command reader, then (for an origin with a parser) content names, the
/// export reader and this table, then the origin's own parts.
macro_rules! parts {
    (@no_parser $($part:expr),* $(,)?) => {
        &[crate::parse::PART, COMMANDS, $($part),*]
    };
    ($($part:expr),* $(,)?) => {
        &[
            crate::parse::PART,
            COMMANDS,
            crate::content_ids::PART,
            crate::export::PART,
            PART,
            $($part),*
        ]
    };
}

type RecognizeLines = fn(&Path, &mut dyn std::io::BufRead) -> std::io::Result<bool>;

/// Whether an origin takes a file found at one of its locations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Claim {
    Taken,
    /// What the file holds is not of the origin's format.
    OtherFormat,
    /// The file is not read for this reason, which a later delivery can end.
    Withheld(&'static str),
}

/// How files are read that arrive with a description beside each.
pub struct DescribedFiles {
    /// The record for a description, or the description for a record.
    /// Either arrival brings both files up for comparison.
    pub described: fn(&Path) -> Option<PathBuf>,
    /// Why neither the file at this path nor its description is read, or
    /// `None` when they agree.
    pub withheld: fn(&Path) -> std::io::Result<Option<&'static str>>,
}

/// Where a parser writes subscription readings. Report events are read
/// across all origins. Only embedded samples require opening messages.
#[derive(Clone, Copy)]
pub enum QuotaSource {
    Reports,
    Messages(&'static [QuotaLimit]),
}

/// One origin's whole declaration: where its files live, how they are
/// recognized, parsed, resumed and collected.
pub struct OriginSpec {
    /// The parts of the parsers that read this origin's inputs, each with
    /// its version: together they are the parser version of its chains.
    pub parts: &'static [ParserPart],
    /// Independent changes whose effects can be checked on the stored parse.
    pub narrow_changes: &'static [NarrowChange],
    pub name: &'static str,
    pub support: Support,
    pub arrival: Arrival,
    /// Which route its parses of a conversation are, for the route
    /// precedence that composes a message seen through several routes
    /// (docs/sessions.md).
    pub route: Route,
    /// What names this origin's inputs.
    pub input_identity: InputIdentity,
    pub root: Root,
    /// Glob patterns relative to `root`, exactly the layout the tool
    /// writes. Empty for imports.
    pub locations: &'static [&'static str],
    pub capture: Capture,
    /// Whether a file is this origin's, from its path and first bytes. Runs
    /// after the location pattern matched and before the file is tracked; a
    /// suffix alone never decides it.
    pub recognize: fn(&Path, &crate::document::Head<'_>) -> bool,
    /// For line formats whose valid records may follow unreadable ones.
    recognize_lines: Option<RecognizeLines>,
    /// For files that are read only with the description beside them.
    pub described_files: Option<DescribedFiles>,
    /// For JSON documents, inspect their shape when the prefix is inconclusive.
    pub recognize_shape: bool,
    /// The parser for one input, which also says whether the input is read
    /// line by line or whole; `None` when the path is not one this origin
    /// parses.
    pub open: fn(&Path) -> Option<Parse>,
    /// The subscription readings this origin supplies, if any.
    pub quota: Option<QuotaSource>,
    /// The web chat whose conversation pages hold this origin's sessions.
    pub web: Option<WebChat>,
    /// How files beside this origin's export name the assets its messages
    /// attach.
    pub assets: Option<ExportAssets>,
    /// How `polylogue import` recognizes this origin's files.
    pub import: Import,
    /// The local files this origin's records refer to, captured beside them.
    pub local_references: Option<LocalReferences>,
    /// The origin whose parser reads this origin's files once decoded, when
    /// they are its files compressed (a `.zst` Codex rollout).
    pub compressed_form_of: Option<&'static str>,
    /// True when Polylogue itself is the sole append-only writer for this
    /// origin's live spool directory, allowing same-inode appends under that
    /// spool directory to verify continuity via the trailing boundary instead
    /// of re-reading the whole prefix on every append.
    pub owned_append_only: bool,
    /// What this origin's files are when they are side files (stored, not
    /// read as sessions), from the path they were found at.
    pub side_file: Option<SideFileOf>,
    /// Native instructions and memories among the files this origin keeps.
    pub native_documents: bool,
    /// How the store finds the stored bytes an attachment of this origin's
    /// messages names.
    pub attachments: AttachmentRule,
}

/// How a message's attachment identifier is matched to stored bytes. The
/// store applies the rule its message's origin declares and names no origin.
#[derive(Clone, Copy)]
pub enum AttachmentRule {
    /// Members of the import that read the message, named by the asset ID
    /// with the size its record declares.
    ImportMembers,
    /// Bodies a collector captured beside the exact prompt revision, and
    /// members of the export container that held the prompt, named by its
    /// asset sidecars.
    PromptRevision(&'static PromptAttachments),
}

impl AttachmentRule {
    pub fn prompt_revision(self) -> Option<&'static PromptAttachments> {
        match self {
            Self::ImportMembers => None,
            Self::PromptRevision(rule) => Some(rule),
        }
    }
}

/// The paths of attachment bodies captured beside a prompt revision, and
/// where an export container keeps the prompt and its bodies.
pub struct PromptAttachments {
    /// The origin of the captured bodies.
    pub body_origin: &'static str,
    /// The prompt a spool path holds, independent of its revision.
    pub prompt_id: fn(&Path) -> Option<&str>,
    /// The path prefix of the bodies eligible for one prompt revision (its
    /// complete hash and size) and one attachment ID.
    pub body_prefix: fn(&Path, polylogue_model::BlobHash, u64, &str) -> Option<PathBuf>,
    /// A captured body's identity, from its path.
    pub body: fn(&Path) -> Option<AttachmentBody>,
    /// GLOB over container member paths that holds the prompt and its
    /// bodies in an export.
    pub container_members: &'static str,
}

/// A captured attachment body as its path records it.
pub struct AttachmentBody {
    pub hash: polylogue_model::BlobHash,
    pub size: u64,
    pub mime: String,
}

/// The attachment rule of the origin named `name`.
pub fn attachment_rule(name: &str) -> AttachmentRule {
    by_name(name).map_or(AttachmentRule::ImportMembers, |o| o.attachments)
}

/// The rule whose captured bodies have origin `body_origin`.
pub fn prompt_attachments_with_bodies(body_origin: &str) -> Option<&'static PromptAttachments> {
    ORIGINS
        .iter()
        .filter_map(|o| o.attachments.prompt_revision())
        .find(|rule| rule.body_origin == body_origin)
}

/// The origins whose attachments follow the prompt revision.
pub fn prompt_revision_origins() -> Vec<&'static str> {
    ORIGINS
        .iter()
        .filter(|o| o.attachments.prompt_revision().is_some())
        .map(|o| o.name)
        .collect()
}

/// The origins of every declared captured attachment body.
pub fn attachment_body_origins() -> Vec<&'static str> {
    let mut out: Vec<_> = ORIGINS
        .iter()
        .filter_map(|o| o.attachments.prompt_revision())
        .map(|rule| rule.body_origin)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The side file at a path, or `None` when the file there is not one.
pub(crate) type SideFileOf = fn(&Path) -> Option<crate::locations::SideFile>;

/// An export's asset files: the member files that hold attachment bytes,
/// named by the provider's asset ID, and the sidecars that describe them.
pub struct ExportAssets {
    /// The asset ID a member file holds, from its path in the export.
    pub member_id: fn(&str) -> Option<&str>,
    /// A packaged member whose whole body belongs to an attachment.
    pub keep_container: fn(&str) -> bool,
    /// The origin a sidecar must declare, when its path alone is insufficient.
    pub sidecar_origin: Option<&'static str>,
    /// The kind of sidecar a member is, from its path in the export.
    pub sidecar_kind: fn(&str) -> Option<&str>,
    /// Reads a sidecar, one asset's metadata at a time.
    pub metadata: ReadSidecar,
}

/// Reads one sidecar member, handing each asset's metadata to the callback.
pub(crate) type ReadSidecar = fn(
    &str,
    &mut dyn std::io::Read,
    &mut dyn FnMut(AssetMetadata) -> Result<(), String>,
) -> Result<(), crate::export::ScanError>;

/// What a sidecar says about one asset.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AssetMetadata {
    pub source_id: String,
    pub name: Option<String>,
    pub media_type: Option<String>,
    pub size: Option<u64>,
    pub target: Option<AssetTarget>,
}

/// An exact member body in a named source container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AssetTarget {
    pub container: polylogue_model::BlobHash,
    pub blob: polylogue_model::BlobHash,
}

/// A web chat: the page that shows one conversation is
/// `https://<host>/<path>/<conversation id>`, with an optional declared prefix.
pub struct WebChat {
    /// What people call the provider.
    pub label: &'static str,
    /// The names the browser extension gives this provider.
    pub extension_names: &'static [&'static str],
    /// The hosts that serve conversation pages, the current one first.
    pub hosts: &'static [&'static str],
    /// The page the extension opens to work in when no tab of the provider
    /// is open.
    pub home: &'static str,
    pub path: &'static str,
    /// Optional two-segment prefixes before the conversation path.
    pub prefixes: &'static [LinkPrefix],
    /// Whether the extension can draft and submit turns on its pages.
    pub actions: bool,
    /// Whether the extension can page through the provider's conversation
    /// list to capture older conversations.
    pub import_job: bool,
}

/// A provider's optional account or project prefix on a conversation link.
pub struct LinkPrefix {
    pub path: &'static str,
    pub numeric: bool,
}

impl OriginSpec {
    pub fn native_document(&self, path: &Path) -> Option<crate::document::native::NativeDocument> {
        if !self.native_documents {
            return None;
        }
        crate::document::native::NativeDocument::at(path, self.side_file?(path)?)
    }

    pub fn open_input(
        &self,
        path: &Path,
        input: &str,
        chain: i64,
        imported: bool,
    ) -> Option<Parse> {
        if imported && self.name == crate::claude_code::ORIGIN {
            return crate::claude_code::open_import(path);
        }
        if imported && self.name == crate::hook_spool::ORIGIN {
            return crate::hook_spool::open_spool(path, true);
        }
        self.native_document(path)
            .map(|file| file.open(input, chain))
            .or_else(|| (self.open)(path))
    }

    /// Whether an input found at `path` has a parse: an origin that keeps
    /// other side files reads only its documents and tool outputs.
    pub fn reads(&self, path: &Path) -> bool {
        !self.documents_only()
            || self.native_document(path).is_some()
            || (self.open)(path).is_some()
    }

    /// Some origins keep other side files without projecting them.
    pub fn documents_only(&self) -> bool {
        self.native_documents && self.support == Support::NoParser
    }

    /// The parser version of this origin's chains: its parts' names and
    /// numbers in declaration order (`record-readers=1,…,codex=4`).
    pub fn parse_version(&self) -> String {
        self.version_with(|part| part.version)
    }

    /// One installation can skip releases of several parser parts. Cover
    /// each combination only with the checks for all parts it skipped.
    pub fn narrow_predecessors(&self) -> impl Iterator<Item = (String, Vec<&NarrowChange>)> {
        let mut versions = vec![Vec::new()];
        // A chain has exactly one previous version per part. Different
        // predecessors of that part can require different checks.
        for alternatives in self.narrow_changes.chunk_by(|a, b| a.part == b.part) {
            let count = versions.len();
            for change in alternatives {
                for &previous in change.from {
                    for n in 0..count {
                        let mut earlier = versions[n].clone();
                        earlier.push((change, previous));
                        versions.push(earlier);
                    }
                }
            }
        }
        versions.into_iter().skip(1).map(move |changes| {
            let before = self.version_with(|part| {
                changes
                    .iter()
                    .find(|(change, _)| change.part == *part)
                    .map_or(part.version, |(_, version)| *version)
            });
            (
                before,
                changes.into_iter().map(|(change, _)| change).collect(),
            )
        })
    }

    fn version_with(&self, version: impl Fn(&ParserPart) -> u32) -> String {
        let parts: &[ParserPart] =
            if self.support == Support::NoParser && self.capture.is_row_dump() {
                parts!(@no_parser crate::row_dump::PART)
            } else {
                self.parts
            };
        parts
            .iter()
            .map(|part| format!("{}={}", part.name, version(part)))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Whether `polylogue import` can store this origin's files: it has a
    /// parser, or it keeps plain bytes until it has one. Row dumps are made
    /// from a live database, never imported.
    pub fn importable(&self) -> bool {
        self.arrival != Arrival::Receiver
            && (self.support == Support::Parsed
                || (self.support == Support::NoParser
                    && !self.capture.is_row_dump()
                    // A file an export holds beside its conversations comes
                    // in with the export.
                    && !(self.arrival == Arrival::Import
                        && matches!(self.import.alone, StandaloneRule::No)))
                || (self.support == Support::Kept
                    && matches!(self.import.alone, StandaloneRule::Structure(_))))
    }

    /// Whether this origin claims a file found at one of its locations: a
    /// row dump, or a file its provider names by the ID it records, by the
    /// location alone (capture names or refuses it); a file delivered with a
    /// description when the two agree; any other file when its content
    /// identifies the declared format. A read failure is returned to the
    /// caller. Discovery and capture both use it.
    pub fn claims(&self, path: &Path) -> std::io::Result<Claim> {
        if self.is_row_dump(path)
            || matches!(self.input_identity, InputIdentity::ProviderId(id) if (id.named)(path))
        {
            return Ok(Claim::Taken);
        }
        if let Some(files) = &self.described_files {
            return Ok((files.withheld)(path)?.map_or(Claim::Taken, Claim::Withheld));
        }
        Ok(if self.holds_its_format(path)? {
            Claim::Taken
        } else {
            Claim::OtherFormat
        })
    }

    fn holds_its_format(&self, path: &Path) -> std::io::Result<bool> {
        use crate::document::{Head, Kind, Shape, read_head};
        use std::io::Seek;

        let mut file = std::fs::File::open(path)?;
        let bytes = read_head(&mut file)?;
        let head = Head::new(&bytes);
        if self.recognizes_input(path, &head, &mut file)? {
            return Ok(true);
        }
        if self.recognize_shape && head.top() == Some(Kind::Object) {
            file.rewind()?;
            let shape = Shape::read(file);
            return Ok((self.recognize)(
                path,
                &Head {
                    bytes: &bytes,
                    shape: shape.as_ref(),
                },
            ));
        }
        Ok(false)
    }

    /// Test a document's prefix, shape or records. A record probe reads
    /// from the beginning and leaves the input ready for another reader.
    pub fn recognizes_input(
        &self,
        path: &Path,
        head: &crate::document::Head<'_>,
        file: &mut (impl std::io::Read + std::io::Seek),
    ) -> std::io::Result<bool> {
        use crate::document::rewind_past_byte_order_mark;

        if (self.recognize)(path, head) {
            return Ok(true);
        }
        if let Some(recognize) = self.recognize_lines {
            rewind_past_byte_order_mark(file)?;
            let accepted = recognize(path, &mut std::io::BufReader::new(&mut *file));
            rewind_past_byte_order_mark(file)?;
            accepted
        } else {
            Ok(false)
        }
    }

    /// Whether the file at `path` is one this origin's provider names by
    /// the ID its first record states, and that record states one. A file
    /// name alone never decides it.
    pub fn states_its_id(
        &self,
        path: &Path,
        reader: &mut dyn std::io::BufRead,
    ) -> std::io::Result<bool> {
        match self.input_identity {
            InputIdentity::ProviderId(id) if (id.named)(path) => {
                Ok(matches!((id.read)(reader)?, RecordedId::Named(_)))
            }
            _ => Ok(false),
        }
    }

    pub fn is_row_dump(&self, path: &Path) -> bool {
        match self.capture {
            Capture::RowDump { is_input, .. } => is_input(path),
            Capture::Bytes => false,
        }
    }

    /// Where Polylogue's own writer puts a spool origin's files, relative
    /// to its root: the directory every location lies under, up to the
    /// first wildcard (`polylogue/hooks`). `None` for other arrivals.
    pub fn spool_dir(&self) -> Option<PathBuf> {
        if self.arrival != Arrival::Spool {
            return None;
        }
        fn fixed(l: &'static str) -> Vec<&'static str> {
            let segs: Vec<&str> = l.split('/').collect();
            // The last segment names files, never the directory.
            segs[..segs.len() - 1]
                .iter()
                .take_while(|s| !s.contains('*'))
                .copied()
                .collect()
        }
        let mut shared = fixed(self.locations.first()?);
        for l in &self.locations[1..] {
            let mine = fixed(l);
            let n = shared.iter().zip(&mine).take_while(|(a, b)| a == b).count();
            shared.truncate(n);
        }
        Some(shared.iter().collect())
    }
}

fn recognizes_nothing(_: &Path, _: &crate::document::Head<'_>) -> bool {
    false
}

/// For an origin whose locations alone decide which files are its own.
fn recognizes_all(_: &Path, _: &crate::document::Head<'_>) -> bool {
    true
}

/// The side files of every tool that state facts of one session. Its
/// documents are read by [`OriginSpec::native_document`]; the other side
/// files stay stored bytes.
fn open_tool_context(path: &Path) -> Option<Parse> {
    let side = crate::locations::tool_side_file(path)?;
    match side.kind {
        SideKind::ToolOutput => crate::tool_output::open(path, side),
        SideKind::Workflow => side.session.map(crate::claude_code::workflow_run::open),
        _ => None,
    }
}

fn opens_nothing(_: &Path) -> Option<Parse> {
    None
}

/// The fields most live origins share; each declaration names what differs.
const LIVE: OriginSpec = OriginSpec {
    parts: &[],
    narrow_changes: &[],
    name: "",
    support: Support::Parsed,
    arrival: Arrival::Live,
    route: Route::Live,
    input_identity: InputIdentity::Location,
    root: Root::HOME,
    locations: &[],
    capture: Capture::Bytes,
    recognize: recognizes_nothing,
    recognize_lines: None,
    described_files: None,
    recognize_shape: false,
    open: opens_nothing,
    quota: None,
    web: None,
    assets: None,
    import: Import::LAYOUT,
    local_references: None,
    compressed_form_of: None,
    owned_append_only: false,
    side_file: None,
    native_documents: false,
    attachments: AttachmentRule::ImportMembers,
};

/// The fields most imported origins share: an export the operator brings
/// in, named by its bytes.
const IMPORTED: OriginSpec = OriginSpec {
    arrival: Arrival::Import,
    route: Route::Export,
    input_identity: InputIdentity::Content,
    import: Import::NOT_IMPORTED,
    ..LIVE
};

const CLAUDE_CODE: OriginSpec = OriginSpec {
    name: crate::claude_code::ORIGIN,
    parts: parts!(crate::claude_code::FILE_PART, crate::inline_bytes::PART),
    narrow_changes: &[
        NarrowChange {
            part: crate::claude_code::FILE_PART,
            ..crate::claude_code::COPIED_OUT_CHANGE
        },
        crate::claude_code::EXPORT_CHANGE,
    ],
    root: crate::claude_code::ROOT,
    locations: crate::claude_code::LOCATIONS,
    recognize: crate::claude_code::recognize,
    open: crate::claude_code::open,
    quota: Some(QuotaSource::Messages(crate::claude_code::QUOTA_LIMITS)),
    ..LIVE
};

pub static ORIGINS: &[OriginSpec] = &[
    CLAUDE_CODE,
    OriginSpec {
        name: crate::assistant::ORIGIN,
        parts: parts!(crate::assistant::PART),
        arrival: Arrival::Receiver,
        route: Route::Recorded,
        import: Import::NOT_IMPORTED,
        open: crate::assistant::open,
        ..LIVE
    },
    OriginSpec {
        name: "claude-code-side",
        native_documents: true,
        parts: parts!(
            crate::document::native::PART,
            crate::claude_code::PART,
            crate::claude_code::side::PART,
            crate::inline_bytes::PART
        ),
        narrow_changes: &[crate::claude_code::COPIED_OUT_CHANGE],
        root: crate::claude_code::ROOT,
        locations: crate::claude_code::side::SIDE_LOCATIONS,
        recognize: crate::claude_code::side::recognize_side,
        open: crate::claude_code::side::open_side,
        side_file: Some(crate::locations::claude_code_side_file),
        ..LIVE
    },
    OriginSpec {
        name: "claude-code-history",
        parts: parts!(
            crate::claude_code::PART,
            crate::claude_code::side::PART,
            crate::inline_bytes::PART
        ),
        narrow_changes: &[crate::claude_code::COPIED_OUT_CHANGE],
        root: crate::claude_code::ROOT,
        locations: crate::claude_code::side::HISTORY_LOCATIONS,
        recognize: crate::claude_code::side::recognize_history,
        open: crate::claude_code::side::open_history,
        side_file: Some(|_| {
            Some(SideFile::unlinked(
                crate::claude_code::ORIGIN,
                SideKind::PromptHistory,
            ))
        }),
        ..LIVE
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::LayoutOrRecordedId("Codex rollout"),
            member: None,
            holds_package: always,
        },
        local_references: Some(crate::codex::LOCAL_REFERENCES),
        name: "codex",
        parts: parts!(
            crate::codex::PART,
            crate::codex::ROLLOUT_PART,
            crate::hook_spool::PART,
            crate::inline_bytes::PART
        ),
        narrow_changes: &[crate::codex::ROLLOUT_CHANGE],
        input_identity: InputIdentity::ProviderId(crate::codex::ROLLOUT_ID),
        root: crate::codex::ROOT,
        locations: crate::codex::LOCATIONS,
        recognize: crate::codex::recognize,
        open: crate::codex::open,
        quota: Some(QuotaSource::Reports),
        ..LIVE
    },
    OriginSpec {
        name: "codex-database",
        parts: parts!(
            crate::codex::PART,
            crate::codex::database::PART,
            crate::hook_spool::PART,
            crate::row_dump::PART,
            crate::inline_bytes::PART
        ),
        root: crate::codex::database::ROOT,
        locations: crate::codex::database::LOCATIONS,
        capture: Capture::RowDump {
            rows: crate::codex::database::rows,
            is_input: crate::codex::database::is_row_dump,
        },
        recognize: crate::codex::database::recognize,
        open: crate::codex::database::open,
        ..LIVE
    },
    OriginSpec {
        name: "gemini-cli",
        parts: parts!(crate::gemini_cli::PART),
        locations: crate::gemini_cli::LOCATIONS,
        recognize: crate::gemini_cli::recognize,
        recognize_shape: true,
        open: crate::gemini_cli::open,
        ..LIVE
    },
    OriginSpec {
        name: "antigravity",
        parts: parts!(
            crate::antigravity::PART,
            crate::antigravity::cli::PART,
            crate::antigravity::history::PART
        ),
        locations: crate::antigravity::LOCATIONS,
        recognize: crate::antigravity::recognize,
        open: crate::antigravity::open,
        ..LIVE
    },
    OriginSpec {
        name: "antigravity-database",
        parts: parts!(crate::antigravity::database::PART, crate::row_dump::PART),
        locations: crate::antigravity::database::LOCATIONS,
        capture: Capture::RowDump {
            rows: |_| DatabaseRows::All,
            is_input: crate::antigravity::database::is_row_dump,
        },
        recognize: crate::antigravity::database::recognize,
        open: crate::antigravity::database::open,
        ..LIVE
    },
    OriginSpec {
        name: "antigravity-exports",
        parts: parts!(crate::antigravity::PART, crate::antigravity::cli::PART),
        arrival: Arrival::Spool,
        route: Route::Capture,
        root: Root::STATE,
        locations: &["polylogue/antigravity/*.json"],
        recognize: crate::antigravity::recognize,
        open: crate::antigravity::open,
        ..LIVE
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("Hermes session files"),
            member: None,
            holds_package: always,
        },
        name: "hermes",
        parts: parts!(crate::hermes::PART, crate::row_dump::PART),
        root: crate::locations::HERMES_ROOT,
        locations: crate::hermes::LOCATIONS,
        capture: Capture::RowDump {
            rows: |_| DatabaseRows::All,
            is_input: crate::hermes::is_database,
        },
        recognize: crate::hermes::recognize,
        open: crate::hermes::open,
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        name: crate::hermes::snapshot::ORIGIN,
        parts: parts!(
            crate::hermes::snapshot::PART,
            crate::hermes::PART,
            crate::row_dump::PART
        ),
        route: Route::Capture,
        root: crate::locations::HERMES_ROOT,
        locations: crate::hermes::snapshot::LOCATIONS,
        recognize: crate::hermes::snapshot::recognize,
        open: crate::hermes::snapshot::open,
        ..LIVE
    },
    OriginSpec {
        name: "grok-cli",
        parts: parts!(crate::grok_cli::PART),
        locations: crate::grok_cli::LOCATIONS,
        recognize: crate::grok_cli::recognize,
        recognize_lines: Some(crate::grok_cli::recognize_lines),
        open: crate::grok_cli::open,
        ..LIVE
    },
    OriginSpec {
        name: "polylogue-repo-lookup",
        parts: parts!(crate::repo_lookup::PART),
        arrival: Arrival::Spool,
        route: Route::Recorded,
        root: Root::STATE,
        locations: crate::repo_lookup::LOCATIONS,
        recognize: crate::repo_lookup::recognize,
        open: crate::repo_lookup::open,
        ..LIVE
    },
    OriginSpec {
        name: crate::hook_spool::ORIGIN,
        parts: parts!(crate::hook_spool::PART, crate::hook_spool::ENVELOPE_PART),
        narrow_changes: &[crate::hook_spool::ENVELOPE_CHANGE],
        arrival: Arrival::Spool,
        route: Route::Recorded,
        root: Root::STATE,
        locations: crate::hook_spool::LOCATIONS,
        recognize: crate::hook_spool::recognize,
        open: crate::hook_spool::open,
        owned_append_only: true,
        ..LIVE
    },
    OriginSpec {
        name: crate::browser_capture::ORIGIN,
        parts: parts!(
            crate::browser_capture::PART,
            crate::chatgpt::PART,
            crate::claude_ai::PART,
            crate::codex_cloud::PART,
            crate::gemini_app::PART,
            crate::grok::PART,
            crate::inline_bytes::PART
        ),
        arrival: Arrival::Spool,
        route: Route::Capture,
        root: Root::STATE,
        locations: crate::browser_capture::LOCATIONS,
        recognize: crate::browser_capture::recognize,
        open: crate::browser_capture::open,
        ..LIVE
    },
    OriginSpec {
        name: crate::browser_file::ORIGIN,
        parts: &[crate::browser_file::PART],
        arrival: Arrival::Spool,
        support: Support::Kept,
        route: Route::Capture,
        root: Root::STATE,
        // The host binds each stored outcome to a spool receipt. A loose
        // file at a similar path cannot supply that association.
        import: Import::NOT_IMPORTED,
        locations: crate::browser_file::LOCATIONS,
        recognize: crate::browser_file::recognize,
        side_file: Some(|_| {
            Some(SideFile::unlinked(
                crate::browser_capture::ORIGIN,
                SideKind::Attachment,
            ))
        }),
        ..LIVE
    },
    OriginSpec {
        name: crate::pi::ORIGIN,
        parts: parts!(crate::pi::PART, crate::inline_bytes::PART),
        root: Root {
            env: None,
            default: ".pi/agent",
        },
        locations: &["sessions/**/*.jsonl"],
        recognize_lines: Some(crate::pi::recognize_lines),
        open: crate::pi::open,
        import: Import {
            alone: StandaloneRule::Structure("Pi native session"),
            ..Import::LAYOUT
        },
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        name: crate::datasette_llm::ORIGIN,
        parts: parts!(crate::datasette_llm::PART, crate::row_dump::PART),
        root: Root {
            env: None,
            default: ".config/io.datasette.llm",
        },
        locations: &["logs.db"],
        capture: Capture::RowDump {
            rows: |_| DatabaseRows::All,
            is_input: crate::datasette_llm::is_database,
        },
        recognize: crate::datasette_llm::recognize,
        open: crate::datasette_llm::open,
        ..LIVE
    },
    OriginSpec {
        // A capture record's shape is shared by every capture lane, so a
        // file outside the client's directory is read only when named.
        import: Import {
            alone: StandaloneRule::Named,
            member: None,
            holds_package: always,
        },
        name: crate::direct_llm_api::ORIGIN,
        parts: parts!(
            crate::direct_llm_api::PART,
            crate::claude_code::PART,
            crate::inline_bytes::PART,
            crate::openai_chat::PART
        ),
        narrow_changes: &[crate::claude_code::COPIED_OUT_CHANGE],
        root: crate::direct_llm_api::ROOT,
        locations: crate::direct_llm_api::LOCATIONS,
        recognize: crate::direct_llm_api::recognize,
        open: crate::direct_llm_api::open,
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        name: TOOL_CONTEXT,
        native_documents: true,
        parts: parts!(
            crate::document::native::PART,
            crate::tool_output::PART,
            crate::claude_code::workflow_run::PART
        ),
        support: Support::NoParser,
        recognize: recognizes_all,
        open: open_tool_context,
        side_file: Some(crate::locations::tool_side_file),
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        name: TOOL_DATABASE,
        support: Support::NoParser,
        capture: Capture::RowDump {
            is_input: |_| true,
            rows: |_| DatabaseRows::All,
        },
        recognize: recognizes_all,
        side_file: Some(crate::locations::tool_side_file),
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        name: "codex-local-file",
        support: Support::Kept,
        recognize: recognizes_all,
        side_file: Some(|_| Some(SideFile::unlinked("codex", SideKind::LocalFile))),
        ..LIVE
    },
    OriginSpec {
        import: Import::NOT_IMPORTED,
        compressed_form_of: Some("codex"),
        name: "codex-compressed",
        support: Support::Kept,
        input_identity: InputIdentity::ProviderId(crate::codex::ROLLOUT_ID),
        recognize: recognizes_all,
        side_file: Some(crate::locations::tool_side_file),
        ..LIVE
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("Codex Cloud tasks"),
            member: Some(Member {
                package: Package::ChatGpt,
                is: |_, name, _| name == crate::codex_cloud::EXPORT,
            }),
            holds_package: always,
        },
        name: crate::codex_cloud::ORIGIN,
        parts: parts!(crate::codex_cloud::PART),
        recognize: crate::codex_cloud::recognize,
        open: crate::codex_cloud::open,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("Aider chat histories"),
            member: Some(Member {
                package: Package::AiderPair,
                is: |_, name, _| name == crate::aider::HISTORY || name == crate::aider::COMPANION,
            }),
            holds_package: always,
        },
        name: "aider",
        parts: parts!(crate::aider::PART),
        recognize: crate::aider::recognize,
        open: crate::aider::open,
        ..IMPORTED
    },
    OriginSpec {
        name: "export-file",
        support: Support::NoParser,
        native_documents: true,
        parts: parts!(crate::chatgpt::library::PART),
        open: crate::chatgpt::library::open,
        route: Route::Copy,
        side_file: Some(|_| Some(SideFile::unlinked("export-file", SideKind::ExportAsset))),
        ..IMPORTED
    },
    OriginSpec {
        name: crate::polylogue_bundle::ORIGIN,
        parts: parts!(
            crate::polylogue_bundle::PART,
            crate::polylogue_bundle::FORMAT
        ),
        route: Route::Copy,
        recognize: crate::polylogue_bundle::recognize,
        open: crate::polylogue_bundle::open,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("ChatGPT conversation"),
            member: Some(Member {
                package: Package::ChatGpt,
                is: |_, name, _| conversations_name(name),
            }),
            holds_package: always,
        },
        name: "chatgpt",
        parts: parts!(crate::chatgpt::PART, crate::chatgpt::EXPORT_PART),
        narrow_changes: &[crate::chatgpt::EXPORT_CHANGE],
        recognize: crate::chatgpt::recognize,
        open: crate::chatgpt::open,
        web: Some(WebChat {
            label: "ChatGPT",
            extension_names: &["chatgpt"],
            hosts: &["chatgpt.com", "chat.openai.com"],
            home: "https://chatgpt.com/",
            path: "c",
            prefixes: &[LinkPrefix {
                path: "g",
                numeric: false,
            }],
            actions: true,
            import_job: true,
        }),
        assets: Some(crate::chatgpt::assets::RULES),
        ..IMPORTED
    },
    OriginSpec {
        name: crate::chatgpt_space::ORIGIN,
        parts: parts!(crate::chatgpt_space::PART, crate::inline_bytes::PART),
        recognize: crate::chatgpt_space::recognize,
        open: crate::chatgpt_space::open,
        import: Import {
            alone: StandaloneRule::Structure("ChatGPT Space evidence capture"),
            member: None,
            holds_package: |_| false,
        },
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("claude.ai conversation"),
            member: Some(Member {
                package: Package::ClaudeAi,
                is: |path, name, _| {
                    matches!(
                        name,
                        "conversations.json" | "memories.json" | "projects.json"
                    ) || path.contains("/projects/")
                },
            }),
            holds_package: |path| !crate::claude_ai::project_path(path),
        },
        name: "claude-ai",
        parts: parts!(crate::claude_ai::PART, crate::inline_bytes::PART),
        recognize: crate::claude_ai::recognize,
        open: crate::claude_ai::open,
        web: Some(WebChat {
            label: "Claude",
            extension_names: &["claude-ai", "claude"],
            hosts: &["claude.ai"],
            home: "https://claude.ai/recents",
            path: "chat",
            prefixes: &[],
            actions: false,
            import_job: true,
        }),
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("Claude Design chat"),
            member: Some(Member {
                package: Package::ClaudeAi,
                is: |path, _, alone| alone && path.contains("/design_chats/"),
            }),
            holds_package: always,
        },
        name: crate::claude_ai::DESIGN_ORIGIN,
        parts: parts!(crate::claude_ai::DESIGN_PART, crate::inline_bytes::PART),
        recognize: crate::claude_ai::recognize_design,
        open: crate::claude_ai::open_design,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("AI Studio prompt"),
            member: Some(Member {
                package: Package::Takeout,
                is: |path, _, alone| alone && path.contains("Drive/Google AI Studio/"),
            }),
            holds_package: always,
        },
        name: crate::ai_studio::ORIGIN,
        parts: parts!(crate::ai_studio::PART, crate::inline_bytes::PART),
        arrival: Arrival::Spool,
        route: Route::Capture,
        root: Root::STATE,
        locations: crate::ai_studio::LOCATIONS,
        recognize: crate::ai_studio::recognize,
        open: crate::ai_studio::open,
        web: Some(WebChat {
            label: "AI Studio",
            extension_names: &[],
            hosts: &["aistudio.google.com"],
            home: "https://aistudio.google.com/",
            path: "prompts",
            prefixes: &[LinkPrefix {
                path: "u",
                numeric: true,
            }],
            actions: false,
            import_job: false,
        }),
        assets: Some(crate::ai_studio::assets::RULES),
        attachments: AttachmentRule::PromptRevision(&crate::ai_studio::drive_attachments::RULE),
        ..LIVE
    },
    OriginSpec {
        name: crate::ai_studio::drive_attachments::ORIGIN,
        arrival: Arrival::Spool,
        support: Support::Kept,
        route: Route::Capture,
        root: Root::STATE,
        locations: crate::ai_studio::drive_attachments::LOCATIONS,
        recognize: crate::ai_studio::drive_attachments::recognize,
        side_file: Some(crate::ai_studio::drive_attachments::side_file),
        ..LIVE
    },
    OriginSpec {
        name: crate::ai_studio::assets::ORIGIN,
        support: Support::Kept,
        route: Route::Copy,
        recognize: crate::ai_studio::assets::recognize,
        import: Import {
            alone: StandaloneRule::Structure("AI Studio Drive asset evidence"),
            member: None,
            holds_package: |_| false,
        },
        side_file: Some(|_| Some(SideFile::unlinked("ai-studio", SideKind::ExportAsset))),
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::No,
            member: Some(Member {
                package: Package::Takeout,
                is: |path, name, _| {
                    path.contains("My Activity/Gemini Apps/") && name == "MyActivity.html"
                },
            }),
            holds_package: always,
        },
        name: crate::gemini_app::ORIGIN,
        parts: parts!(crate::gemini_app::PART),
        recognize: crate::gemini_app::recognize,
        open: crate::gemini_app::open,
        web: Some(WebChat {
            label: "Gemini",
            extension_names: &["gemini"],
            hosts: &["gemini.google.com"],
            home: "https://gemini.google.com/app",
            path: "app",
            prefixes: &[LinkPrefix {
                path: "u",
                numeric: true,
            }],
            actions: false,
            import_job: true,
        }),
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("Grok account export"),
            member: None,
            holds_package: always,
        },
        name: "grok",
        parts: parts!(crate::grok::PART),
        recognize: crate::grok::recognize,
        open: crate::grok::open,
        web: Some(WebChat {
            label: "Grok",
            extension_names: &["grok"],
            hosts: &["grok.com"],
            home: "https://grok.com/",
            path: "c",
            prefixes: &[],
            actions: false,
            import_job: true,
        }),
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("OpenTelemetry GenAI"),
            member: None,
            holds_package: always,
        },
        name: crate::otel_genai::ORIGIN,
        parts: parts!(crate::otel_genai::PART),
        recognize: crate::otel_genai::recognize,
        open: crate::otel_genai::open,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("ATIF trajectory"),
            member: None,
            holds_package: always,
        },
        name: crate::atif::ORIGIN,
        parts: parts!(crate::atif::PART),
        recognize: crate::atif::recognize,
        open: crate::atif::open,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("TraceLab rounds"),
            member: None,
            holds_package: always,
        },
        name: crate::tracelab::ORIGIN,
        parts: parts!(crate::tracelab::PART),
        recognize_lines: Some(crate::tracelab::recognize_lines),
        open: crate::tracelab::open,
        ..IMPORTED
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("cloud session exchange"),
            member: None,
            holds_package: always,
        },
        name: crate::cloud_session::ORIGIN,
        parts: parts!(crate::cloud_session::PART),
        route: Route::Recorded,
        root: crate::cloud_session::ROOT,
        locations: crate::cloud_session::LOCATIONS,
        recognize_lines: Some(crate::cloud_session::recognize_lines),
        open: crate::cloud_session::open,
        ..LIVE
    },
    OriginSpec {
        // Its files say whose they are only with the description beside
        // them, which an import does not look for.
        import: Import::NOT_IMPORTED,
        name: crate::cloud_snapshot::ORIGIN,
        parts: parts!(crate::cloud_snapshot::PART),
        route: Route::Capture,
        root: crate::cloud_snapshot::ROOT,
        locations: crate::cloud_snapshot::LOCATIONS,
        described_files: Some(DescribedFiles {
            described: crate::cloud_snapshot::described,
            withheld: crate::cloud_snapshot::withheld,
        }),
        open: crate::cloud_snapshot::open,
        ..LIVE
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("harness event stream"),
            member: None,
            holds_package: always,
        },
        name: crate::harness_stream::ORIGIN,
        parts: parts!(
            crate::harness_stream::PART,
            crate::claude_code::PART,
            crate::codex::PART,
            crate::hook_spool::PART,
            crate::hook_spool::ENVELOPE_PART,
            crate::inline_bytes::PART
        ),
        narrow_changes: &[
            crate::claude_code::COPIED_OUT_CHANGE,
            crate::hook_spool::STREAM_CHANGE,
        ],
        recognize_lines: Some(crate::harness_stream::recognize_lines),
        open: crate::harness_stream::open,
        ..IMPORTED
    },
    OriginSpec {
        name: crate::harness_stream::HOSTED,
        parts: parts!(
            crate::harness_stream::PART,
            crate::claude_code::PART,
            crate::codex::PART,
            crate::hook_spool::PART,
            crate::hook_spool::ENVELOPE_PART,
            crate::inline_bytes::PART
        ),
        narrow_changes: &[
            crate::claude_code::COPIED_OUT_CHANGE,
            crate::hook_spool::STREAM_CHANGE,
        ],
        arrival: Arrival::Spool,
        route: Route::Recorded,
        root: Root::STATE,
        locations: crate::harness_stream::LOCATIONS,
        recognize: crate::hook_spool::recognize,
        open: crate::harness_stream::open,
        owned_append_only: true,
        ..LIVE
    },
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Structure("OpenRouter room"),
            member: None,
            holds_package: always,
        },
        name: crate::openrouter::ORIGIN,
        parts: parts!(crate::openrouter::PART),
        recognize: crate::openrouter::recognize,
        open: crate::openrouter::open,
        ..IMPORTED
    },
    // Last of the imports: its shapes are the most generic, so a specific
    // origin that recognizes the same file is tried first.
    OriginSpec {
        import: Import {
            alone: StandaloneRule::Named,
            member: None,
            holds_package: always,
        },
        name: crate::openai_chat::ORIGIN,
        parts: parts!(crate::openai_chat::PART),
        recognize: crate::openai_chat::recognize,
        open: crate::openai_chat::open,
        ..IMPORTED
    },
];

pub fn by_name(name: &str) -> Option<&'static OriginSpec> {
    ORIGINS.iter().find(|o| o.name == name)
}

/// Every origin's export asset rules.
pub fn export_assets() -> impl Iterator<Item = &'static ExportAssets> {
    ORIGINS.iter().filter_map(|o| o.assets.as_ref())
}

/// The origin whose web chat the browser extension calls `name`.
pub fn by_extension_name(name: &str) -> Option<&'static OriginSpec> {
    ORIGINS.iter().find(|o| {
        o.web
            .as_ref()
            .is_some_and(|w| w.extension_names.contains(&name))
    })
}

/// The extension's first name for the web chat it calls `name` (`claude`
/// is `claude-ai`).
pub fn web_chat_name(name: &str) -> Option<&'static str> {
    by_extension_name(name)?
        .web
        .as_ref()?
        .extension_names
        .first()
        .copied()
}

/// The browser extension's provider table (`extension/src/providers.js`),
/// written from this registry by `cargo xtask gen`. Each
/// provider the extension names gets its label, its current host, the page it
/// opens and the path segment before a conversation's ID; the extension's
/// permissions and content scripts cover the current hosts only.
pub fn extension_providers_module() -> String {
    let mut out = String::from(
        "// Written by `cargo xtask gen` from Polylogue's origin\n\
         // registry (crates/sources/src/origin.rs); edit the registry, not this file.\n\
         //\n\
         // Each provider the extension captures, by the name the extension gives it:\n\
         // what people call it, the hosts that serve its conversation pages, the\n\
         // page opened to work in when none is open, and the path segment before a\n\
         // conversation's ID. A classic script, so pages and the worker read one table.\n\
         globalThis.polylogueProviders = Object.freeze({\n",
    );
    for origin in ORIGINS {
        let Some(web) = &origin.web else { continue };
        let Some(name) = web.extension_names.first() else {
            continue;
        };
        let json = |value: &str| serde_json::to_string(value).expect("a string serializes");
        out.push_str(&format!(
            "  {}: {{ label: {}, hosts: [{}], home: {}, path: {} }},\n",
            json(name),
            json(web.label),
            json(web.hosts[0]),
            json(web.home),
            json(web.path),
        ));
    }
    out.push_str("});\n");
    out
}

/// Page evidence in captures and archived messages retains the browser's
/// URL normalization and excludes encoded path separators.
pub fn conversation_session(url: &str) -> Option<polylogue_model::SessionId> {
    let url = url::Url::parse(&plain_host_url(url.trim())?).ok()?;
    conversation_path(url.host_str()?, url.path())
}

/// Explicit references in prompts, reads and queries use the literal ID.
/// Match the authority and path as written, before a browser could discard
/// credentials, a default port or an extra path segment like `../`.
pub fn conversation_reference(url: &str) -> Option<polylogue_model::SessionId> {
    let address = url.strip_prefix("https://")?.split(['?', '#']).next()?;
    let (host, path) = address.split_at(address.find('/')?);
    if path.contains('\\')
        || address.chars().any(char::is_whitespace)
        || url::Url::parse(url).ok()?.path() != path
    {
        return None;
    }
    conversation_path(&host.to_ascii_lowercase(), path)
}

fn conversation_path(host: &str, path: &str) -> Option<polylogue_model::SessionId> {
    let host = host.strip_prefix("www.").unwrap_or(host);
    let path = path.strip_prefix('/')?;
    let segments: Vec<&str> = path.strip_suffix('/').unwrap_or(path).split('/').collect();
    let (origin, web) = ORIGINS.iter().find_map(|origin| {
        let web = origin.web.as_ref()?;
        web.hosts.contains(&host).then_some((origin, web))
    })?;
    let id = match segments[..] {
        [path, id] if path == web.path => id,
        [prefix, account, path, id] if path == web.path && !account.is_empty() => {
            let declared = web
                .prefixes
                .iter()
                .find(|declared| declared.path == prefix)?;
            if declared.numeric && !account.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            id
        }
        _ => return None,
    };
    if id.is_empty() {
        return None;
    }
    polylogue_model::SessionId::parse(&format!("{}:{id}", origin.name)).ok()
}

/// The provider page that shows a session's conversation, for an origin
/// that declares one: the inverse of [`conversation_session`], and only an
/// address that reads back as the same session.
pub fn conversation_url(session: &polylogue_model::SessionId) -> Option<String> {
    let text = session.to_string();
    let (origin, id) = text.split_once(':')?;
    let web = by_name(origin)?.web.as_ref()?;
    let url = format!("https://{}/{}/{id}", web.hosts.first()?, web.path);
    (conversation_session(&url).as_ref() == Some(session)).then_some(url)
}

/// `url` with its host in lower case, when its authority is a bare host
/// name: no user information before the host (`https://u@chatgpt.com/…`
/// shows one host and may go to another), no port, no trailing dot, and no
/// percent-encoded or backslash path separator. A link that is not plainly
/// a page of the declared host names no conversation.
fn plain_host_url(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    let path = tail.split(['?', '#']).next().unwrap_or("");
    let lowered = path.to_ascii_lowercase();
    if authority.is_empty()
        || authority.contains(['@', ':', '\\'])
        || authority.ends_with('.')
        || path.contains('\\')
        || lowered.contains("%2f")
        || lowered.contains("%5c")
    {
        return None;
    }
    Some(format!(
        "{scheme}://{}{tail}",
        authority.to_ascii_lowercase()
    ))
}

#[cfg(test)]
mod tests;
