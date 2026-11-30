//! `bench inventory ROOT`: the population every sample is drawn from.
//!
//! ROOT holds `home/`, a home whose tools keep their default directories,
//! and `exports/`, provider export files. The watched files are listed by
//! a lister program printing discovery's list, one JSON line per file, run
//! in the environment a benchmark daemon gets with `ROOT/home` as its home,
//! so the population is what a daemon would read. Each
//! file gets its origin, its group (a Claude Code session with its
//! subagents and tool results is one group), its format era (the first date
//! in its name or its first 4 KiB, else its modification time), and its
//! compression. Exports are listed from their zip directories with the
//! members they share with an earlier export of the same provider.
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::Command,
    time::UNIX_EPOCH,
};

pub const SCHEMA: &str = "polylogue-bench-inventory/1";
/// Bytes of a file read to find its first date.
const DATE_PROBE: usize = 4096;

/// One file of the population.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Path under the population root (`home/...` or `exports/...`).
    pub rel: String,
    /// The origin discovery gave, or `export`.
    pub origin: String,
    pub export: bool,
    pub bytes: u64,
    /// Half-year of the file's format era, as `2025H2`.
    pub era: String,
    /// The draw takes a group whole.
    pub group: String,
    pub database: bool,
    pub compression: &'static str,
    pub modified_unix: u64,
    /// An export's provider, recognised from its members.
    pub provider: Option<String>,
    /// Messages of the session (or sessions) this file holds, from an
    /// existing index's counts (`--message-counts`); `None` when unknown.
    pub messages: Option<u64>,
    /// The origin an import item is read as (`import --origin`), from an
    /// `ORIGIN=PATH` line of the import list.
    pub import_origin: Option<String>,
}

impl Row {
    pub fn to_json(&self) -> Value {
        json!({
            "rel": self.rel, "origin": self.origin, "export": self.export,
            "bytes": self.bytes, "era": self.era, "group": self.group,
            "database": self.database, "compression": self.compression,
            "modified_unix": self.modified_unix, "provider": self.provider,
            "messages": self.messages, "import_origin": self.import_origin,
        })
    }

    pub fn from_json(value: &Value) -> Option<Row> {
        let text = |key: &str| value[key].as_str().map(str::to_owned);
        Some(Row {
            rel: text("rel")?,
            origin: text("origin")?,
            export: value["export"].as_bool()?,
            bytes: value["bytes"].as_u64()?,
            era: text("era")?,
            group: text("group")?,
            database: value["database"].as_bool()?,
            compression: match value["compression"].as_str() {
                Some("directory") => "directory",
                _ => compression_of(&text("rel")?),
            },
            modified_unix: value["modified_unix"].as_u64()?,
            provider: text("provider"),
            messages: value["messages"].as_u64(),
            import_origin: text("import_origin"),
        })
    }
}

/// The compression a file's name says it has.
pub fn compression_of(name: &str) -> &'static str {
    match name.rsplit_once('.').map(|(_, ext)| ext) {
        Some("zst" | "zstd") => "zstd",
        Some("gz") => "gzip",
        Some("xz") => "xz",
        Some("zip") => "zip",
        _ => "none",
    }
}

/// The group a file is drawn with: a Claude Code session's file, its
/// subagents, workflows and tool results share the session's directory.
/// Every other file is its own group.
pub fn group_of(rel: &str) -> String {
    let parts: Vec<&str> = rel.split('/').collect();
    if let ["home", ".claude", "projects", project, session, rest @ ..] = parts.as_slice() {
        let session = match rest {
            [] => session.strip_suffix(".jsonl").unwrap_or(session),
            _ => session,
        };
        return format!("home/.claude/projects/{project}/{session}");
    }
    rel.to_owned()
}

/// The first `YYYY-MM-DD` in `bytes` with a plausible year, as (year, month).
pub fn first_date(bytes: &[u8]) -> Option<(u32, u32)> {
    let digit = |b: u8| b.is_ascii_digit();
    bytes.windows(10).find_map(|w| {
        let shaped = w[0] == b'2'
            && w[1] == b'0'
            && digit(w[2])
            && digit(w[3])
            && w[4] == b'-'
            && digit(w[5])
            && digit(w[6])
            && w[7] == b'-'
            && digit(w[8])
            && digit(w[9]);
        if !shaped {
            return None;
        }
        let number = |s: &[u8]| std::str::from_utf8(s).ok()?.parse::<u32>().ok();
        let (year, month, day) = (number(&w[0..4])?, number(&w[5..7])?, number(&w[8..10])?);
        ((2015..=2099).contains(&year) && (1..=12).contains(&month) && (1..=31).contains(&day))
            .then_some((year, month))
    })
}

/// The calendar year and month of a Unix time, in UTC.
pub fn year_month(unix: u64) -> (u32, u32) {
    // Howard Hinnant's days-to-civil.
    let z = (unix / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year as u32, month as u32)
}

pub fn era((year, month): (u32, u32)) -> String {
    format!("{year}H{}", if month <= 6 { 1 } else { 2 })
}

/// A file's format era: the first date in its name, else in its first
/// bytes when they are plain text (the first after a `timestamp` key when
/// there is one), else its modification time.
pub fn era_of(path: &Path, plain: bool, modified_unix: u64) -> String {
    let name = path
        .file_name()
        .map(|n| n.as_encoded_bytes())
        .unwrap_or_default();
    if let Some(date) = first_date(name) {
        return era(date);
    }
    if plain {
        let mut head = vec![0; DATE_PROBE];
        if let Ok(mut file) = fs::File::open(path) {
            let n = file.read(&mut head).unwrap_or(0);
            let head = &head[..n];
            // A record's own time comes after a `timestamp` key; a date in
            // the text before it may be anything the session talked about.
            let from = head.windows(9).position(|w| w == b"timestamp").unwrap_or(0);
            if let Some(date) = first_date(&head[from..]).or_else(|| first_date(head)) {
                return era(date);
            }
        }
    }
    era(year_month(modified_unix))
}

fn modified(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

/// One member of a zip archive, from its central directory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Member {
    pub name: String,
    pub crc32: u32,
    pub size: u64,
}

fn u16_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(u16::from_le_bytes(
        b.get(at..at + 2)?.try_into().ok()?,
    )))
}

fn u32_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(u32::from_le_bytes(
        b.get(at..at + 4)?.try_into().ok()?,
    )))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// The members a zip file's central directory lists (zip64 included),
/// read without decompressing anything.
pub fn zip_members(path: &Path) -> Result<Vec<Member>, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let mut file = fs::File::open(path).map_err(|e| bad(&e.to_string()))?;
    let length = file.metadata().map_err(|e| bad(&e.to_string()))?.len();
    let tail_length = length.min(65_557);
    let mut tail = vec![0; tail_length as usize];
    file.seek(SeekFrom::Start(length - tail_length))
        .and_then(|_| file.read_exact(&mut tail))
        .map_err(|e| bad(&e.to_string()))?;
    let end = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(|| bad("no zip end of central directory"))?;
    let mut entries = u16_at(&tail, end + 10).ok_or_else(|| bad("short end record"))?;
    let mut size = u32_at(&tail, end + 12).ok_or_else(|| bad("short end record"))?;
    let mut offset = u32_at(&tail, end + 16).ok_or_else(|| bad("short end record"))?;
    if entries == 0xFFFF || size == 0xFFFF_FFFF || offset == 0xFFFF_FFFF {
        let locator = end
            .checked_sub(20)
            .filter(|&at| tail[at..at + 4] == [0x50, 0x4b, 0x06, 0x07])
            .ok_or_else(|| bad("zip64 locator missing"))?;
        let record_at = u64_at(&tail, locator + 8).ok_or_else(|| bad("short zip64 locator"))?;
        let mut record = [0u8; 56];
        file.seek(SeekFrom::Start(record_at))
            .and_then(|_| file.read_exact(&mut record))
            .map_err(|e| bad(&e.to_string()))?;
        if record[..4] != [0x50, 0x4b, 0x06, 0x06] {
            return Err(bad("zip64 end record missing"));
        }
        entries = u64_at(&record, 32).ok_or_else(|| bad("short zip64 record"))?;
        size = u64_at(&record, 40).ok_or_else(|| bad("short zip64 record"))?;
        offset = u64_at(&record, 48).ok_or_else(|| bad("short zip64 record"))?;
    }
    let mut directory = vec![0; size as usize];
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(&mut directory))
        .map_err(|e| bad(&e.to_string()))?;
    let mut members = Vec::with_capacity(entries as usize);
    let mut at = 0usize;
    for _ in 0..entries {
        if directory.get(at..at + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(bad("broken central directory"));
        }
        let field = |o: usize| u32_at(&directory, at + o).ok_or_else(|| bad("short entry"));
        let short = |o: usize| u16_at(&directory, at + o).ok_or_else(|| bad("short entry"));
        let crc32 = field(16)? as u32;
        let mut uncompressed = field(24)?;
        let (name_length, extra_length, comment_length) = (
            short(28)? as usize,
            short(30)? as usize,
            short(32)? as usize,
        );
        let name_at = at + 46;
        let name = directory
            .get(name_at..name_at + name_length)
            .ok_or_else(|| bad("short entry name"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        if uncompressed == 0xFFFF_FFFF {
            // The zip64 extra field holds the sizes the entry left at all ones.
            let mut extra = name_at + name_length;
            let extra_end = extra + extra_length;
            while extra + 4 <= extra_end {
                let id = u16_at(&directory, extra).ok_or_else(|| bad("short extra"))?;
                let length = u16_at(&directory, extra + 2).ok_or_else(|| bad("short extra"))?;
                if id == 1 {
                    uncompressed =
                        u64_at(&directory, extra + 4).ok_or_else(|| bad("short zip64 extra"))?;
                    break;
                }
                extra += 4 + length as usize;
            }
        }
        members.push(Member {
            name,
            crc32,
            size: uncompressed,
        });
        at = name_at + name_length + extra_length + comment_length;
    }
    Ok(members)
}

/// The provider whose export layout `members` has, for grouping exports.
pub fn provider_of(members: &[Member]) -> &'static str {
    let has = |name: &str| {
        members
            .iter()
            .any(|m| m.name.rsplit('/').next() == Some(name))
    };
    if has("chat.html") {
        "chatgpt"
    } else if has("users.json") {
        "claude-ai"
    } else if members.iter().any(|m| m.name.starts_with("Takeout/")) {
        "google-takeout"
    } else {
        "unknown"
    }
}

/// The program that lists a home's inputs, run with only that home.
/// Where the watched files' list comes from: a program that prints
/// discovery's list for a home, or a list such a program printed earlier
/// (JSON lines with `path`, `origin`, `bytes` and `database`).
#[derive(Debug, Clone)]
pub enum Lister {
    Program(PathBuf),
    Listing(PathBuf),
    /// The shipped binary's own discovery: `polylogue dev discover HOME
    /// --json` (lines with `path`, `origin`, `bytes`, `kind`).
    Discover(PathBuf),
}

impl Lister {
    fn to_json(&self) -> Value {
        match self {
            Lister::Program(path) => json!({"program": path}),
            Lister::Listing(path) => json!({"listing": path}),
            Lister::Discover(path) => json!({"discover": path}),
        }
    }
}

fn listed(root: &Path, lister: &Lister) -> Result<Vec<Value>, String> {
    let (lister, discover) = match lister {
        Lister::Program(program) => (program, false),
        Lister::Discover(binary) => (binary, true),
        Lister::Listing(listing) => {
            let text =
                fs::read_to_string(listing).map_err(|e| format!("{}: {e}", listing.display()))?;
            return text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str(line).map_err(|e| format!("{line}: {e}")))
                .collect();
        }
    };
    let scratch = tempfile::tempdir().map_err(|e| e.to_string())?;
    let home = root.join("home");
    // The environment a benchmark daemon gets, so the lister finds what it
    // would find.
    let environment = super::daemon::environment(scratch.path(), &home)?;
    let mut command = Command::new(lister);
    command.env_clear().envs(environment);
    if discover {
        command.args(["dev", "discover"]).arg(&home).arg("--json");
    } else {
        command.arg("--list-inputs").arg("--home").arg(&home);
    }
    let output = command
        .output()
        .map_err(|e| format!("{}: {e}", lister.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{} --list-inputs failed: {}",
            lister.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut value: Value =
                serde_json::from_str(line).map_err(|e| format!("{line}: {e}"))?;
            // Discovery names a database by its kind.
            if value["kind"] == "tool_database" {
                value["database"] = json!(true);
            }
            Ok(value)
        })
        .collect()
}

/// The population under `root`, watched files first, then the files in
/// `root/exports`, then `imports` (files or directories anywhere, offered
/// to `polylogue import` as they are).
pub fn list(
    root: &Path,
    lister: &Lister,
    imports: &[(PathBuf, Option<String>)],
) -> Result<Vec<Row>, String> {
    let root = fs::canonicalize(root).map_err(|e| format!("{}: {e}", root.display()))?;
    if !root.join("home").is_dir() {
        return Err(format!("{} has no home/ directory", root.display()));
    }
    // Where `home` resolves to, for a home that is a link.
    let home = fs::canonicalize(root.join("home")).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for line in listed(&root, lister)? {
        let path = PathBuf::from(line["path"].as_str().ok_or("a listed input without path")?);
        // Paths under the root as listed, or under where `home` resolves
        // to (a home that links to the live home): the file path itself is
        // not resolved, so a tool folder that is a link keeps its name
        // (`.claude/projects/...`).
        let rel = if let Ok(rest) = path.strip_prefix(&root) {
            rest.to_string_lossy().into_owned()
        } else if let Ok(rest) = path.strip_prefix(&home) {
            format!("home/{}", rest.to_string_lossy())
        } else {
            let resolved = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            resolved
                .strip_prefix(&root)
                .map_err(|_| {
                    format!(
                        "the lister named {}, outside the population",
                        path.display()
                    )
                })?
                .to_string_lossy()
                .into_owned()
        };
        let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let database = line["database"] == true;
        let compression = compression_of(&rel);
        let modified_unix = modified(&meta);
        rows.push(Row {
            era: era_of(&path, !database && compression == "none", modified_unix),
            group: group_of(&rel),
            origin: line["origin"]
                .as_str()
                .ok_or("a listed input without origin")?
                .to_owned(),
            export: false,
            bytes: meta.len(),
            database,
            compression,
            modified_unix,
            provider: None,
            messages: None,
            import_origin: None,
            rel,
        });
    }
    rows.extend(exports(&root)?);
    for (import, origin) in imports {
        let mut row = import_row(import)?;
        row.import_origin = origin.clone();
        rows.push(row);
    }
    Ok(rows)
}

/// The paths an import list names: one per line, `#` starting a comment.
pub fn read_import_list(path: &Path) -> Result<Vec<(PathBuf, Option<String>)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .map(|line| line.split('#').next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            // `ORIGIN=PATH` reads the item as that origin.
            let (origin, path) = match line.split_once('=') {
                Some((origin, path)) if !origin.contains('/') && !origin.is_empty() => {
                    (Some(origin.to_owned()), path)
                }
                _ => (None, line),
            };
            let path = PathBuf::from(path);
            if path.is_absolute() {
                Ok((path, origin))
            } else {
                Err(format!("an import item must be an absolute path: {line}"))
            }
        })
        .collect()
}

/// An import item outside the population root: its path is its `rel`.
fn import_row(path: &Path) -> Result<Row, String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rel = path.to_string_lossy().into_owned();
    let (bytes, compression) = if meta.is_dir() {
        (super::cold::dir_size(path), "directory")
    } else {
        (meta.len(), compression_of(&rel))
    };
    let provider = if compression == "zip" {
        provider_of(&zip_members(path)?)
    } else {
        "unknown"
    };
    let modified_unix = modified(&meta);
    Ok(Row {
        era: era_of(path, false, modified_unix),
        group: rel.clone(),
        origin: "export".into(),
        export: true,
        bytes,
        database: false,
        compression,
        modified_unix,
        provider: Some(provider.into()),
        messages: None,
        import_origin: None,
        rel,
    })
}

fn exports(root: &Path) -> Result<Vec<Row>, String> {
    let directory = root.join("exports");
    let Ok(entries) = fs::read_dir(&directory) else {
        return Ok(Vec::new());
    };
    let mut rows = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .expect("an export lies under the root")
            .to_string_lossy()
            .into_owned();
        let compression = compression_of(&rel);
        let provider = if compression == "zip" {
            provider_of(&zip_members(&path)?)
        } else {
            "unknown"
        };
        let modified_unix = modified(&meta);
        rows.push(Row {
            era: era_of(&path, false, modified_unix),
            group: rel.clone(),
            origin: "export".into(),
            export: true,
            bytes: meta.len(),
            database: false,
            compression,
            modified_unix,
            provider: Some(provider.into()),
            messages: None,
            import_origin: None,
            rel,
        });
    }
    rows.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok(rows)
}

/// The four size bands of a file.
pub fn size_band(bytes: u64) -> &'static str {
    match bytes {
        0..65_536 => "under 64 KiB",
        65_536..1_048_576 => "64 KiB to 1 MiB",
        1_048_576..67_108_864 => "1 to 64 MiB",
        _ => "64 MiB and over",
    }
}

/// One group of watched files, as the draw sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub key: String,
    /// The origin and era of the group's own file, the one nearest the root.
    pub origin: String,
    pub era: String,
    pub bytes: u64,
    /// Messages of the group's sessions, when an index counted them.
    pub messages: Option<u64>,
    pub files: Vec<Row>,
}

/// The five session-length bands, by messages.
pub fn length_band(messages: u64) -> &'static str {
    match messages {
        0..=10 => "1-10",
        11..=100 => "11-100",
        101..=1_000 => "101-1000",
        1_001..=10_000 => "1001-10000",
        _ => "over-10000",
    }
}

impl Group {
    /// What the draw stratifies by: origin, session-length band and year
    /// where the group's messages are known, else origin and half-year.
    pub fn stratum(&self) -> String {
        match self.messages.filter(|m| *m > 0) {
            Some(messages) => format!(
                "{}@{}@{}",
                self.origin,
                length_band(messages),
                self.era.get(..4).unwrap_or(&self.era)
            ),
            None => format!("{}@{}", self.origin, self.era),
        }
    }
}

/// The session a file holds, as an index names it: a Claude Code file's
/// stem (`UUID` or `agent-ID`), a Codex rollout's thread ID (the last 36
/// characters of its stem).
pub fn native_session(rel: &str, origin: &str) -> Option<(String, String)> {
    let name = rel.rsplit('/').next()?;
    let stem = name
        .strip_suffix(".zst")
        .unwrap_or(name)
        .strip_suffix(".jsonl")?;
    match origin {
        "claude-code" => Some(("claude-code".into(), stem.to_owned())),
        "codex" | "codex-compressed" => {
            let id = stem.get(stem.len().checked_sub(36)?..)?;
            (id.len() == 36 && id.chars().filter(|c| *c == '-').count() == 4)
                .then(|| ("codex".into(), id.to_owned()))
        }
        _ => None,
    }
}

/// Messages per session from an index: TSV lines `origin<TAB>native
/// id<TAB>messages` (`SELECT origin, native_id, message_count FROM
/// session`). A side chain (`ID~side-...`) counts toward its session.
pub fn read_message_counts(path: &Path) -> Result<BTreeMap<(String, String), u64>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut counts = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<&str> = line.split('\t').collect();
        let [origin, native, messages] = fields[..] else {
            return Err(format!("not origin, native id, messages: {line}"));
        };
        let messages: u64 = messages
            .trim()
            .parse()
            .map_err(|_| format!("not a count: {line}"))?;
        let native = native.split('~').next().unwrap_or(native);
        *counts
            .entry((origin.to_owned(), native.to_owned()))
            .or_default() += messages;
    }
    Ok(counts)
}

/// Gives each file the message count of the session it holds.
pub fn apply_message_counts(rows: &mut [Row], counts: &BTreeMap<(String, String), u64>) {
    for row in rows.iter_mut() {
        row.messages =
            native_session(&row.rel, &row.origin).and_then(|key| counts.get(&key).copied());
    }
}

pub fn groups(rows: &[Row]) -> Vec<Group> {
    let mut by_key: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for row in rows.iter().filter(|r| !r.export) {
        by_key.entry(&row.group).or_default().push(row);
    }
    by_key
        .into_iter()
        .map(|(key, files)| {
            let main = files
                .iter()
                .min_by_key(|r| (r.rel.matches('/').count(), &r.rel))
                .expect("a group has a file");
            let counted: Vec<u64> = files.iter().filter_map(|r| r.messages).collect();
            Group {
                key: key.to_owned(),
                origin: main.origin.clone(),
                era: main.era.clone(),
                bytes: files.iter().map(|r| r.bytes).sum(),
                messages: (!counted.is_empty()).then(|| counted.iter().sum()),
                files: files.into_iter().cloned().collect(),
            }
        })
        .collect()
}

#[derive(Default)]
struct Totals {
    files: u64,
    bytes: u64,
    largest: u64,
}

impl Totals {
    fn add(&mut self, bytes: u64) {
        self.files += 1;
        self.bytes += bytes;
        self.largest = self.largest.max(bytes);
    }

    fn json(&self) -> Value {
        json!({"files": self.files, "bytes": self.bytes, "largest": self.largest})
    }
}

fn table<'a>(rows: impl Iterator<Item = (String, &'a Row)>) -> Value {
    let mut totals: BTreeMap<String, Totals> = BTreeMap::new();
    for (key, row) in rows {
        totals.entry(key).or_default().add(row.bytes);
    }
    totals
        .into_iter()
        .map(|(k, t)| (k, t.json()))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// What `bench inventory` prints: totals by origin, era, origin and era,
/// size band and compression; the largest groups per origin; the exports
/// with what they share with earlier exports of their provider.
pub fn summary(root: &Path, rows: &[Row]) -> Result<Value, String> {
    let watched: Vec<&Row> = rows.iter().filter(|r| !r.export).collect();
    let mut largest: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut all_groups = groups(rows);
    all_groups.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.key.cmp(&b.key)));
    for group in &all_groups {
        let list = largest.entry(group.origin.clone()).or_default();
        if list.len() < 5 {
            list.push(
                json!({"group": group.key, "files": group.files.len(), "bytes": group.bytes}),
            );
        }
    }
    let mut exports: Vec<&Row> = rows.iter().filter(|r| r.export).collect();
    exports.sort_by(|a, b| {
        (&a.provider, a.modified_unix, &a.rel).cmp(&(&b.provider, b.modified_unix, &b.rel))
    });
    let mut seen: BTreeMap<Option<String>, BTreeSet<Member>> = BTreeMap::new();
    let mut listed_exports = Vec::new();
    for export in exports {
        let members = if export.compression == "zip" {
            zip_members(&root.join(&export.rel))?
        } else {
            Vec::new()
        };
        let earlier = seen.entry(export.provider.clone()).or_default();
        let shared: u64 = members
            .iter()
            .filter(|m| earlier.contains(m))
            .map(|m| m.size)
            .sum();
        let uncompressed: u64 = members.iter().map(|m| m.size).sum();
        listed_exports.push(json!({
            "rel": export.rel, "provider": export.provider, "bytes": export.bytes,
            "era": export.era, "members": members.len(), "uncompressed_bytes": uncompressed,
            "largest_member_bytes": members.iter().map(|m| m.size).max(),
            "bytes_in_members_identical_to_an_earlier_export": shared,
        }));
        earlier.extend(members);
    }
    let mut bands_table: BTreeMap<String, BTreeMap<&str, [u64; 2]>> = BTreeMap::new();
    for group in &all_groups {
        if let Some(messages) = group.messages.filter(|m| *m > 0) {
            let cell = bands_table
                .entry(group.origin.clone())
                .or_default()
                .entry(length_band(messages))
                .or_default();
            cell[0] += 1;
            cell[1] += messages;
        }
    }
    let by_band: serde_json::Map<String, Value> = bands_table
        .into_iter()
        .map(|(origin, bands)| {
            let bands: serde_json::Map<String, Value> = bands
                .into_iter()
                .map(|(band, [groups, messages])| {
                    (
                        band.to_owned(),
                        json!({"groups": groups, "messages": messages}),
                    )
                })
                .collect();
            (origin, Value::Object(bands))
        })
        .collect();
    Ok(json!({
        "files": rows.len(),
        "bytes": rows.iter().map(|r| r.bytes).sum::<u64>(),
        "watched": {"files": watched.len(), "bytes": watched.iter().map(|r| r.bytes).sum::<u64>(),
                    "groups": all_groups.len()},
        "by_origin": table(watched.iter().map(|r| (r.origin.clone(), *r))),
        "by_era": table(watched.iter().map(|r| (r.era.clone(), *r))),
        "by_origin_and_era": table(watched.iter().map(|r| (format!("{}@{}", r.origin, r.era), *r))),
        "by_size_band": table(watched.iter().map(|r| (size_band(r.bytes).to_owned(), *r))),
        "by_compression": table(watched.iter().map(|r| (r.compression.to_owned(), *r))),
        "databases": table(watched.iter().filter(|r| r.database).map(|r| (r.origin.clone(), *r))),
        "largest_groups_by_origin": largest,
        "messages_by_origin_and_band": by_band,
        "exports": listed_exports,
    }))
}

/// Writes `inventory.jsonl`, `population.json` and `summary.json` to `out`.
pub fn write(out: &Path, root: &Path, lister: &Lister, rows: &[Row]) -> Result<Value, String> {
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut lines = String::new();
    for row in rows {
        lines.push_str(&row.to_json().to_string());
        lines.push('\n');
    }
    let path = out.join("inventory.jsonl");
    fs::write(&path, &lines).map_err(|e| format!("{}: {e}", path.display()))?;
    let root = fs::canonicalize(root).map_err(|e| e.to_string())?;
    let population = json!({
        "schema": SCHEMA, "root": root, "lister": lister.to_json(),
        "listed_unix": super::unix_now(), "inventory_blake3": blake3::hash(lines.as_bytes()).to_hex().to_string(),
    });
    let summary = summary(&root, rows)?;
    for (name, value) in [("population.json", &population), ("summary.json", &summary)] {
        let path = out.join(name);
        fs::write(
            &path,
            serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(summary)
}

/// A written inventory: the population root, its rows and their hash.
pub struct Inventory {
    pub root: PathBuf,
    pub rows: Vec<Row>,
    pub blake3: String,
}

pub fn read(dir: &Path) -> Result<Inventory, String> {
    let population: Value = serde_json::from_slice(
        &fs::read(dir.join("population.json")).map_err(|e| format!("{}: {e}", dir.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if population["schema"] != SCHEMA {
        return Err(format!("{} holds no {SCHEMA} inventory", dir.display()));
    }
    let lines = fs::read_to_string(dir.join("inventory.jsonl")).map_err(|e| e.to_string())?;
    let rows = lines
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(line)
                .ok()
                .as_ref()
                .and_then(Row::from_json)
                .ok_or_else(|| format!("an inventory row that does not read: {line}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Inventory {
        root: PathBuf::from(
            population["root"]
                .as_str()
                .ok_or("population.json has no root")?,
        ),
        rows,
        blake3: blake3::hash(lines.as_bytes()).to_hex().to_string(),
    })
}
