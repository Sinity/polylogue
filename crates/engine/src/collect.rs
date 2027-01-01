//! Finding inputs at the origins' fixed locations.
//! The layout each tool writes: each origin's location patterns are
//! walked under its root (the tool's own directory variable, or a default
//! under home), and a file found there is tracked only once its origin's
//! recognizer confirms its shape. An unreadable root is a state, never an
//! empty backlog.

use crate::Config;
use polylogue_model::Failure;
use polylogue_sources::locations::{Matched, OWN_STATE, TOOLS, Tool, unrecognized_pattern};
use polylogue_sources::{Arrival, Claim, ORIGINS, OriginSpec, Root};
use polylogue_store::activity;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::ErrorKind;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone)]
pub struct FoundFile {
    pub path: PathBuf,
    pub origin: &'static OriginSpec,
}

/// Keep each origin's input order, giving every origin one turn before any
/// origin takes its next input.
pub(super) fn interleave_origins<T>(inputs: Vec<T>, origin: impl Fn(&T) -> &'static str) -> Vec<T> {
    use std::collections::{HashMap, VecDeque};

    let mut ordered = Vec::with_capacity(inputs.len());
    let mut positions = HashMap::new();
    let mut turns = VecDeque::<VecDeque<T>>::new();
    for input in inputs {
        let position = positions.entry(origin(&input)).or_insert_with(|| {
            turns.push_back(VecDeque::new());
            turns.len() - 1
        });
        turns[*position].push_back(input);
    }
    while let Some(mut turn) = turns.pop_front() {
        ordered.extend(turn.pop_front());
        if !turn.is_empty() {
            turns.push_back(turn);
        }
    }
    ordered
}

/// Reading a watched file or directory is not new input. In particular, the
/// collector's own directory opens must not wake another look at the sources.
pub(crate) fn requires_scan(event: &notify::Event) -> bool {
    use notify::EventKind;
    use notify::event::{AccessKind, AccessMode};
    !matches!(
        event.kind,
        EventKind::Access(
            AccessKind::Read | AccessKind::Open(_) | AccessKind::Close(AccessMode::Read)
        )
    )
}

/// Collection is independent of parser availability.
fn collected() -> impl Iterator<Item = &'static OriginSpec> {
    ORIGINS
        .iter()
        .filter(|o| matches!(o.arrival, Arrival::Live | Arrival::Spool))
}

pub use polylogue_model::capture::Classification as Class;
use polylogue_model::capture::{Accessibility, PatternFileCount, RootFileCounts};

#[derive(Default)]
pub struct Scan {
    pub found: Vec<FoundFile>,
    pub unreadable: Vec<PathBuf>,
    /// Each root's coverage, its entries aggregated during the walk
    /// without reopening source trees.
    pub roots: Vec<RootFileCounts>,
    pub errors: Vec<Failure>,
}

impl Scan {
    /// `path`, under the source directory `root`, could not be looked at.
    fn unread(&mut self, root: &Path, path: &Path, error: impl Into<crate::EngineError>) {
        self.unreadable.push(path.to_path_buf());
        self.errors.push(
            Failure::new(format!("source root {}", root.display()), &error.into())
                .doing(&path.display().to_string()),
        );
    }

    /// What the file at `path` is could not be decided.
    fn unidentified(&mut self, path: &Path, error: std::io::Error, doing: &str) {
        self.unreadable.push(path.to_path_buf());
        self.errors
            .push(Failure::new(path.display(), &crate::EngineError::from(error)).doing(doing));
    }
}

/// What a discovered file is to the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    /// A file its origin's parser reads as it grows or is rewritten.
    Watched,
    /// A tool's database, read as one consistent snapshot.
    ToolDatabase,
    /// An export, parsed item by item.
    Export,
    /// A file under a collected location that no origin reads on its own.
    Side,
}

/// One file the product's discovery finds, as `polylogue dev discover`
/// prints it.
#[derive(Debug, Clone)]
pub struct DiscoveredFile {
    pub path: PathBuf,
    pub origin: &'static str,
    pub bytes: u64,
    /// Modification time in milliseconds since the Unix epoch.
    pub modified_ms: Option<u64>,
    pub kind: FileKind,
}

impl serde::Serialize for DiscoveredFile {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("path", &self.path.to_str())?;
        if self.path.to_str().is_none() {
            map.serialize_entry(
                "path_hex",
                &hex::encode(self.path.as_os_str().as_encoded_bytes()),
            )?;
        }
        map.serialize_entry("origin", &self.origin)?;
        map.serialize_entry("bytes", &self.bytes)?;
        map.serialize_entry("modified_ms", &self.modified_ms)?;
        map.serialize_entry("kind", &self.kind)?;
        map.end()
    }
}

/// Every file the loop's discovery walk finds under `config`'s locations,
/// newest first, without opening an archive.
pub fn discover(config: &Config) -> Vec<DiscoveredFile> {
    let mut files: Vec<_> = scan_with_file_counts(config)
        .found
        .into_iter()
        .filter_map(|found| {
            let meta = fs::metadata(&found.path).ok()?;
            let modified_ms = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .and_then(|duration| u64::try_from(duration.as_millis()).ok());
            let kind = if database_path(config, &found.path).is_some()
                || found.origin.is_row_dump(&found.path)
            {
                FileKind::ToolDatabase
            } else if matches!(
                (found.origin.open)(&found.path),
                Some(polylogue_sources::Parse::Export(_))
            ) {
                FileKind::Export
            } else if found.origin.support == polylogue_sources::Support::Parsed
                || found.origin.native_document(&found.path).is_some()
            {
                FileKind::Watched
            } else {
                FileKind::Side
            };
            Some(DiscoveredFile {
                origin: found.origin.name,
                bytes: meta.len(),
                modified_ms,
                kind,
                path: found.path,
            })
        })
        .collect();
    files.sort_by(|a, b| {
        b.modified_ms
            .cmp(&a.modified_ms)
            .then_with(|| a.path.cmp(&b.path))
    });
    files
}

/// A file alias can add a location to an already collected instruction.
/// It never grants read access to another file or directory.
pub(crate) fn instruction_target(config: &Config, path: &Path) -> std::io::Result<Option<PathBuf>> {
    use polylogue_sources::locations::SideKind;
    if !path.is_symlink() {
        return Ok(None);
    }
    for tool in TOOLS {
        let root = config.root(tool.root);
        let Ok(relative) = path.strip_prefix(&root) else {
            continue;
        };
        let instruction = |file: &Path| {
            tool.locations.iter().any(|location| {
                location.kind == SideKind::Instructions
                    && Matched::of(file).location(location.pattern)
            })
        };
        if !instruction(relative) {
            continue;
        }
        let target = match fs::canonicalize(path) {
            Ok(target) => target,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let home = fs::canonicalize(&root)?;
        let Ok(name) = target.strip_prefix(home) else {
            return Ok(None);
        };
        if instruction(name) && target.metadata()?.is_file() {
            return Ok(Some(root.join(name)));
        }
    }
    Ok(None)
}

/// Changed files and the contents of newly created or moved directories,
/// each classified as the full walk classifies it. A directory is listed
/// only where a location can name a file beneath it. A record and its
/// description wait for one another, so either arrival brings both.
pub fn scan_paths(config: &Config, paths: &BTreeSet<PathBuf>) -> (Vec<FoundFile>, Vec<PathBuf>) {
    let mut scan = Scan::default();
    if paths.is_empty() {
        return (scan.found, scan.unreadable);
    }
    let running = AtomicBool::new(false);
    let sources = Sources::of(config, &running);
    let described = paths.iter().filter_map(|path| sources.described(path));
    let paths: &BTreeSet<PathBuf> = &described.chain(paths.iter().cloned()).collect();
    for path in paths {
        if path.parent().is_some_and(|parent| under(paths, parent)) {
            continue;
        }
        let within = path
            .ancestors()
            .skip(1)
            .find_map(|root| sources.areas.get_key_value(root))
            .filter(|(root, _)| real_directories(root, path));
        let beneath = sources
            .areas
            .range::<Path, _>((Bound::Included(path.as_path()), Bound::Unbounded))
            .take_while(|(root, _)| root.starts_with(path));
        for (root, tool) in within.into_iter().chain(beneath) {
            let start = if root.starts_with(path) { root } else { path };
            let mut files = Vec::new();
            sources.files(root, start, &mut files, &mut scan, &|directory| {
                sources.may_hold(root, *tool, directory)
            });
            for (path, meta) in files {
                match sources.classify(root, *tool, &path, &meta) {
                    Ok(Place::Collected { origin, .. }) => {
                        scan.found.push(FoundFile { path, origin });
                    }
                    Ok(Place::Ignored { .. } | Place::Unrecognized) => {}
                    Err(error) => {
                        polylogue_store::log!(
                            warning,
                            "cannot resolve instruction alias {}: {error}",
                            path.display()
                        );
                        scan.unreadable.push(path);
                    }
                }
            }
        }
    }
    scan.found.sort_by(|a, b| a.path.cmp(&b.path));
    (scan.found, scan.unreadable)
}

/// Whether every directory between `root` and `path` is one, not a link to
/// one: discovery follows no link below a root.
fn real_directories(root: &Path, path: &Path) -> bool {
    path.ancestors()
        .skip(1)
        .take_while(|directory| *directory != root)
        .all(|directory| fs::symlink_metadata(directory).is_ok_and(|meta| meta.is_dir()))
}

/// Whether `path` or a directory above it is among `paths`.
pub(crate) fn under(paths: &BTreeSet<PathBuf>, path: &Path) -> bool {
    path.ancestors().any(|ancestor| paths.contains(ancestor))
}

/// A database sidecar wakes capture of its database, never a file's capture.
pub(crate) fn database_path(config: &Config, path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let name = name
        .strip_suffix("-wal")
        .or_else(|| name.strip_suffix("-shm"))
        .or_else(|| name.strip_suffix("-journal"))
        .unwrap_or(name);
    let db = path.with_file_name(name);
    collected()
        .filter(|o| o.capture.is_row_dump())
        .find_map(|origin| {
            let relative = db.strip_prefix(config.root(origin.root)).ok()?;
            // The origin's other files at its locations (Hermes' JSON
            // trajectories beside its database) are no database.
            (origin.is_row_dump(&db)
                && origin
                    .locations
                    .iter()
                    .any(|pattern| polylogue_sources::locations::ends_in(relative, "", pattern)))
            .then(|| db.clone())
        })
}

/// The directories a tool's locations are matched under: its root, for
/// Hermes each profile directory, and the other directories its own
/// configuration names (Codex's SQLite home). A symlinked profile is not
/// followed, as nowhere in discovery; a profiles directory that cannot be
/// read is reported by the walk of the root it lies in.
fn tool_roots(config: &Config, tool: &Tool) -> Vec<PathBuf> {
    let base = config.root(tool.root);
    let profiles = tool
        .profiles
        .and_then(|profiles| fs::read_dir(base.join(profiles)).ok())
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|profile| profile.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|profile| profile.path());
    let mut roots: Vec<_> = std::iter::once(base.clone()).chain(profiles).collect();
    for other in tool.other_roots {
        let other = config.root(*other);
        if !roots.contains(&other) {
            roots.push(other);
        }
    }
    roots
}

/// What a file under a source directory is, by its place alone.
enum Place {
    /// A location names it.
    Collected {
        origin: &'static OriginSpec,
        pattern: &'static str,
        /// A link that adds a location to an instruction file.
        alias: bool,
    },
    Ignored {
        pattern: &'static str,
        reason: &'static str,
    },
    Unrecognized,
}

/// The directories files are looked for in, and whose they are.
struct Sources<'c> {
    config: &'c Config,
    /// Set when the search is to end; what it found so far is no result.
    stop: &'c AtomicBool,
    /// Each directory and the tool whose locations and ignored list hold in
    /// it. One can lie in another; a file belongs to the innermost.
    areas: BTreeMap<PathBuf, Option<&'static Tool>>,
    /// The collected origins with their roots, in the order they are asked.
    origins: Vec<(PathBuf, &'static OriginSpec)>,
}

impl<'c> Sources<'c> {
    fn of(config: &'c Config, stop: &'c AtomicBool) -> Self {
        let mut areas = BTreeMap::new();
        for tool in TOOLS {
            for root in tool_roots(config, tool) {
                areas.insert(root, Some(tool));
            }
        }
        for origin in collected() {
            for pattern in origin.locations {
                let base = config.root(origin.root);
                let root = if origin.root == Root::HOME || origin.root == Root::STATE {
                    let first = pattern.split('/').next().unwrap_or("");
                    if first.contains('*') {
                        continue;
                    }
                    base.join(first)
                } else {
                    base
                };
                // A directory a setting names has coverage of its own, so
                // that it shows when it is not there.
                let covered = areas.keys().any(|area| root.starts_with(area));
                if !covered || config.roots.named.contains(&root) {
                    let own = (root == config.state_dir()).then_some(&OWN_STATE);
                    areas.entry(root).or_insert(own);
                }
            }
        }
        Self {
            config,
            stop,
            areas,
            origins: collected()
                .map(|origin| (config.root(origin.root), origin))
                .collect(),
        }
    }

    /// The other file to look at when a record or its description changes.
    fn described(&self, path: &Path) -> Option<PathBuf> {
        self.origins
            .iter()
            .filter(|(root, _)| path.starts_with(root))
            .find_map(|(_, origin)| (origin.described_files.as_ref()?.described)(path))
    }

    /// The one rule for whose a file is, used for a changed file and by the
    /// full walk alike. `meta` is the entry's own, not that of a file it
    /// links to. Fails when a link cannot be resolved.
    fn classify(
        &self,
        root: &Path,
        tool: Option<&'static Tool>,
        path: &Path,
        meta: &fs::Metadata,
    ) -> std::io::Result<Place> {
        let ignored = |pattern, reason| Ok(Place::Ignored { pattern, reason });
        let below_root = Matched::of(path.strip_prefix(root).unwrap_or(path));
        let alias = meta.is_symlink() && instruction_target(self.config, path)?.is_some();
        if meta.is_symlink() && !alias {
            return ignored("**", "symbolic link is not followed");
        }
        if !meta.is_file() && !alias {
            return ignored("**", "special filesystem entry is not read");
        }
        if git_metadata(&below_root, tool) {
            return ignored(".git/**", "git metadata");
        }
        if let Some((pattern, reason)) =
            tool.and_then(|tool| tool.ignores().find(|(p, _)| below_root.path(p)))
        {
            return ignored(pattern, reason);
        }
        // Origins share a few roots; the path is matched once below each.
        let mut below_origin_roots: Vec<(&Path, Option<Matched<'_>>)> = Vec::new();
        for (base, origin) in &self.origins {
            let at = below_origin_roots
                .iter()
                .position(|(root, _)| root == base)
                .unwrap_or_else(|| {
                    below_origin_roots.push((base, path.strip_prefix(base).ok().map(Matched::of)));
                    below_origin_roots.len() - 1
                });
            let Some(matched) = &below_origin_roots[at].1 else {
                continue;
            };
            if let Some(pattern) = origin.locations.iter().find(|p| matched.location(p)) {
                return Ok(Place::Collected {
                    origin,
                    pattern,
                    alias,
                });
            }
        }
        let Some(tool) = tool else {
            return Ok(Place::Unrecognized);
        };
        if let Some(location) = tool
            .locations
            .iter()
            .find(|location| below_root.location(location.pattern))
        {
            return Ok(Place::Collected {
                origin: context_origin(tool, path),
                pattern: location.pattern,
                alias,
            });
        }
        // A path a location names is the tool's data whatever git metadata
        // sits above it; only what no location names can be a user's
        // checkout.
        if tool.user_projects && user_project(root, path) {
            return ignored("**", "user project under tool home");
        }
        Ok(Place::Unrecognized)
    }

    /// Whether a location could name a file somewhere beneath `directory`.
    fn may_hold(&self, root: &Path, tool: Option<&Tool>, directory: &Path) -> bool {
        let reaches = |base: &Path, pattern: &str| match directory.strip_prefix(base) {
            Ok(relative) => reaches_into(pattern, relative),
            Err(_) => base.starts_with(directory),
        };
        self.origins
            .iter()
            .any(|(base, origin)| origin.locations.iter().any(|p| reaches(base, p)))
            || tool.is_some_and(|tool| tool.locations.iter().any(|l| reaches(root, l.pattern)))
    }

    /// The entries at and beneath `path`, a path in the area of `root`, that
    /// are not directories, listing the directories `enter` admits. What
    /// lies in an area of its own is left to it.
    fn files(
        &self,
        root: &Path,
        path: &Path,
        files: &mut Vec<(PathBuf, fs::Metadata)>,
        scan: &mut Scan,
        enter: &dyn Fn(&Path) -> bool,
    ) {
        if self.stop.load(Ordering::Relaxed) || path != root && self.areas.contains_key(path) {
            return;
        }
        let metadata = if path == root {
            fs::metadata(path)
        } else {
            fs::symlink_metadata(path)
        };
        activity::progressed();
        let listed = match metadata {
            Ok(meta) if !meta.is_dir() => {
                files.push((path.to_path_buf(), meta));
                return;
            }
            Ok(_) if !enter(path) => return,
            Ok(_) => fs::read_dir(path),
            Err(error) if error.kind() == ErrorKind::NotFound => return,
            Err(error) => Err(error),
        };
        match listed {
            Ok(entries) => {
                for entry in entries {
                    match entry {
                        Ok(entry) => self.files(root, &entry.path(), files, scan, enter),
                        Err(error) if error.kind() == ErrorKind::NotFound => {}
                        Err(error) => scan.unread(root, path, error),
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => scan.unread(root, path, error),
        }
    }
}

/// Whether `pattern` can match a path beneath the directory `relative`.
fn reaches_into(pattern: &str, relative: &Path) -> bool {
    let mut segments = pattern.split('/').peekable();
    for directory in relative.components() {
        match segments.next() {
            Some("**") => return true,
            Some(segment)
                if directory
                    .as_os_str()
                    .to_str()
                    .is_some_and(|name| query_language::glob::matches(name, segment)) => {}
            _ => return false,
        }
    }
    segments.peek().is_some()
}

pub fn scan_with_file_counts(config: &Config) -> Scan {
    scan_with_known(config, &KnownFiles::new(), &AtomicBool::new(false))
        .expect("a walk nobody stops")
        .scan
}

/// The origin's name and the facts of each file at its last observation.
pub(crate) type KnownFiles = HashMap<PathBuf, (&'static str, polylogue_store::FileFacts)>;

/// The full coverage report and the regular files which matched an
/// observation. Keep those out of the changed files' ordering and queue.
/// They still need a fresh look after listing, even without a watch event.
#[derive(Default)]
pub(crate) struct Listing {
    pub scan: Scan,
    pub matching: Vec<FoundFile>,
}

/// Every file under every source. `None` when `stop` ended the walk.
pub(crate) fn scan_with_known(
    config: &Config,
    known: &KnownFiles,
    stop: &AtomicBool,
) -> Option<Listing> {
    let stopped = || stop.load(Ordering::Relaxed);
    let sources = Sources::of(config, stop);
    let mut scan = Scan::default();
    let mut matching = Vec::new();
    for (root, tool) in &sources.areas {
        let _doing: activity::ActivityGuard =
            activity::doing_on("walking source files", root.display().to_string());
        let mut rows = BTreeMap::new();
        let mut files = Vec::new();
        let before = scan.unreadable.len();
        let mut unchecked = Vec::new();
        let status = match fs::metadata(root) {
            Ok(_) => Accessibility::Accessible,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if config.roots.named.contains(root) {
                    let missing = "a setting names this directory and it does not exist";
                    scan.unread(root, root, std::io::Error::new(error.kind(), missing));
                    Accessibility::Unavailable
                } else {
                    Accessibility::Absent
                }
            }
            Err(_) => Accessibility::Unavailable,
        };
        sources.files(root, root, &mut files, &mut scan, &|_| true);
        for (path, meta) in files {
            if stopped() {
                return None;
            }
            if let Err(error) =
                polylogue_store::fault::check("source.walk", &root.to_string_lossy())
            {
                scan.unread(root, &path, error);
                continue;
            }
            let place = match sources.classify(root, *tool, &path, &meta) {
                Ok(place) => place,
                Err(error) => {
                    if error.kind() != ErrorKind::NotFound {
                        scan.unidentified(&path, error, "resolving instruction alias");
                    }
                    continue;
                }
            };
            let mut collected = None;
            let (class, pattern, origin, reason) = match place {
                Place::Ignored { pattern, reason } => {
                    let reason = Some(reason.to_owned());
                    (Class::Ignored, pattern.to_owned(), None, reason)
                }
                Place::Unrecognized => (
                    Class::Unrecognized,
                    unrecognized_pattern(path.strip_prefix(root).unwrap_or(&path)),
                    None,
                    Some("no declared collection or ignore pattern matched".to_owned()),
                ),
                Place::Collected {
                    origin,
                    pattern,
                    alias,
                } => {
                    // One decision per file: what capture tracks is what the
                    // walk counts as collected. Reuse the classification when
                    // the file's identity and facts are unchanged since it
                    // was tracked.
                    let unchanged_known = known.get(&path).is_some_and(|known| {
                        *known == (origin.name, polylogue_store::FileFacts::of(&meta))
                    });
                    let claim = if alias || unchanged_known {
                        Ok(Claim::Taken)
                    } else {
                        origin.claims(&path)
                    };
                    let (class, reason) = match claim {
                        Ok(Claim::Taken) => {
                            let regular = unchanged_known
                                && !alias
                                && !origin.native_documents
                                && !origin.is_row_dump(&path);
                            collected = Some((origin, regular));
                            (Class::Collected, None)
                        }
                        Ok(Claim::OtherFormat) => (
                            Class::Declined,
                            Some(format!("content does not match the {} format", origin.name)),
                        ),
                        Ok(Claim::Withheld(reason)) => (Class::Declined, Some(reason.to_owned())),
                        Err(error) if error.kind() == ErrorKind::NotFound => continue,
                        Err(error) => {
                            // A candidate whose format we cannot establish is
                            // a gap in coverage, not a failed capture.
                            unchecked.push(path.clone());
                            (
                                Class::Declined,
                                Some(format!(
                                    "{}: could not check format: {error}",
                                    path.display()
                                )),
                            )
                        }
                    };
                    (class, pattern.to_owned(), Some(origin.name), reason)
                }
            };
            let row = rows
                .entry((class, pattern.clone(), origin, reason.clone()))
                .or_insert(PatternFileCount {
                    class,
                    pattern,
                    origin: origin.map(str::to_owned),
                    reason,
                    example: (class == Class::Unrecognized).then(|| {
                        path.strip_prefix(root)
                            .unwrap_or(&path)
                            .to_string_lossy()
                            .into_owned()
                    }),
                    files: 0,
                    bytes: 0,
                    newest_mtime_ms: None,
                });
            row.files += 1;
            row.bytes += meta.len();
            let mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .and_then(|duration| duration.as_millis().try_into().ok());
            row.newest_mtime_ms = row.newest_mtime_ms.max(mtime);
            if let Some((origin, regular)) = collected {
                let files = if regular {
                    &mut matching
                } else {
                    &mut scan.found
                };
                files.push(FoundFile { path, origin });
            }
            activity::progressed();
        }
        let unavailable = scan.unreadable[before..].iter().chain(&unchecked);
        let status = if status == Accessibility::Accessible
            && (before != scan.unreadable.len() || !unchecked.is_empty())
        {
            Accessibility::Incomplete
        } else {
            status
        };
        let origins = sources
            .origins
            .iter()
            .filter(|(base, spec)| {
                base == root
                    || root.strip_prefix(base).is_ok_and(|relative| {
                        spec.locations
                            .iter()
                            .any(|pattern| reaches_into(pattern, relative))
                    })
            })
            .map(|(_, spec)| spec.name.to_owned())
            .collect();
        scan.roots.push(RootFileCounts {
            origins,
            watch_errors: Vec::new(),
            unstored: 0,
            path_bytes: root.as_os_str().as_encoded_bytes().to_vec(),
            status,
            entries: rows.into_values().collect(),
            unavailable_paths: unavailable
                .map(|p| p.as_os_str().as_encoded_bytes().to_vec())
                .collect(),
        });
    }
    scan.found.sort_by(|a, b| a.path.cmp(&b.path));
    scan.unreadable.sort();
    scan.unreadable.dedup();
    (!stopped()).then_some(Listing { scan, matching })
}

/// A file below a git working tree inside the tool's home, the home itself
/// excepted: a user's checkout rather than the tool's data.
fn user_project(root: &Path, path: &Path) -> bool {
    path.ancestors()
        .skip(1)
        .take_while(|ancestor| ancestor.starts_with(root) && *ancestor != root)
        .any(|ancestor| std::fs::symlink_metadata(ancestor.join(".git")).is_ok())
}

fn git_metadata(matched: &Matched<'_>, tool: Option<&Tool>) -> bool {
    matched.relative().components().any(|p| p.as_os_str() == ".git")
        // A location that names git data makes that data the tool's.
        && !tool.is_some_and(|tool| {
            tool.locations.iter().any(|location| {
                location.pattern.contains(".git/") && matched.path(location.pattern)
            })
        })
}

fn context_origin(tool: &Tool, path: &Path) -> &'static OriginSpec {
    let database = path
        .extension()
        .is_some_and(|e| e == "db" || e == "sqlite" || e == "vscdb");
    let compressed = tool
        .compressed
        .filter(|_| path.extension().is_some_and(|e| e == "zst"));
    let name = if let Some(origin) = compressed {
        origin
    } else if database {
        polylogue_sources::origin::TOOL_DATABASE
    } else {
        polylogue_sources::origin::TOOL_CONTEXT
    };
    polylogue_sources::origin::by_name(name).expect("collection origin")
}

/// Whether `found.origin` claims the file, from its path and first bytes.
pub fn recognize(found: &FoundFile) -> bool {
    matches!(found.origin.claims(&found.path), Ok(Claim::Taken))
}

/// An existing input directory is watched recursively. Until it exists,
/// watch its nearest existing ancestor for the next directory creation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchRoot {
    pub path: PathBuf,
    pub recursive: bool,
}

pub fn roots(config: &Config) -> Vec<WatchRoot> {
    let mut watches = BTreeMap::new();
    for origin in collected() {
        for pattern in origin.locations {
            let fixed: Vec<&str> = pattern
                .split('/')
                .take_while(|s| !s.contains('*'))
                .collect();
            let target = config.root(origin.root).join(fixed.join("/"));
            let mut path = target.as_path();
            while !path.is_dir() {
                let Some(parent) = path.parent() else {
                    break;
                };
                path = parent;
            }
            if path.is_dir() {
                let recursive = path == target;
                let entry = watches.entry(path.to_path_buf()).or_insert(false);
                *entry |= recursive;
            }
        }
    }
    for tool in TOOLS {
        let target = config.root(tool.root);
        let mut path = target.as_path();
        while !path.is_dir() {
            let Some(parent) = path.parent() else {
                break;
            };
            path = parent;
        }
        if path.is_dir() {
            *watches.entry(path.to_path_buf()).or_insert(false) |= path == target;
        }
    }
    watches
        .into_iter()
        .map(|(path, recursive)| WatchRoot { path, recursive })
        .collect()
}

#[cfg(test)]
mod tests;
