//! Finding inputs at the origins' fixed locations.
//! The layout each tool writes: each origin's location patterns are
//! walked under its root (the tool's own directory variable, or a default
//! under home), and a file found there is tracked only once its origin's
//! recognizer confirms its shape. An unreadable root is a state, never an
//! empty backlog.

use crate::Config;
use polylogue_sources::locations::Matched;
use polylogue_sources::{Arrival, ORIGINS, OriginSpec};
use polylogue_store::activity;
use std::fs;
use std::path::{Path, PathBuf};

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

pub struct Scan {
    pub found: Vec<FoundFile>,
    pub unreadable: Vec<PathBuf>,
    /// Each root's coverage, its entries aggregated during the walk
    /// without reopening source trees.
    pub roots: Vec<RootFileCounts>,
    pub errors: Vec<polylogue_model::Failure>,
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
#[derive(Debug, Clone, serde::Serialize)]
pub struct DiscoveredFile {
    pub path: PathBuf,
    pub origin: &'static str,
    pub bytes: u64,
    /// Modification time in milliseconds since the Unix epoch.
    pub modified_ms: Option<u64>,
    pub kind: FileKind,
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
    for tool in polylogue_sources::locations::TOOLS {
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
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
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

/// Changed files and the contents of newly created or moved directories.
/// A directory is walked only where an origin's location can match it.
pub fn scan_paths(
    config: &Config,
    paths: &std::collections::BTreeSet<PathBuf>,
) -> (Vec<FoundFile>, Vec<PathBuf>) {
    if paths.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut found = std::collections::BTreeMap::new();
    let mut unreadable = Vec::new();
    for origin in collected() {
        let root = config.root(origin.root);
        for pattern in origin.locations {
            let segs: Vec<_> = pattern.split('/').filter(|s| !s.is_empty()).collect();
            let mut matched = Vec::new();
            walk_paths(&root, &segs, paths, &mut matched, &mut unreadable);
            for path in matched {
                if path
                    .strip_prefix(&root)
                    .is_ok_and(|relative| Matched::of(relative).location(pattern))
                {
                    found.entry(path).or_insert(origin);
                }
            }
        }
    }
    for tool in polylogue_sources::locations::TOOLS {
        for root in tool_roots(config, tool, &mut unreadable) {
            for pattern in tool.locations.iter().map(|location| location.pattern) {
                let mut matched = Vec::new();
                let segs: Vec<_> = pattern.split('/').collect();
                walk_paths(&root, &segs, paths, &mut matched, &mut unreadable);
                if !pattern.contains('*') {
                    let file = root.join(pattern);
                    if under(paths, &file) {
                        match instruction_target(config, &file) {
                            Ok(Some(_)) => matched.push(file),
                            Ok(None) => {}
                            Err(error) => {
                                polylogue_store::log!(
                                    warning,
                                    "cannot resolve instruction alias {}: {error}",
                                    file.display()
                                );
                                unreadable.push(file);
                            }
                        }
                    }
                }
                for path in matched {
                    let relative = path.strip_prefix(&root).expect("location under root");
                    let matched = Matched::of(relative);
                    if !matched.location(pattern) {
                        continue;
                    }
                    if git_metadata(&matched, Some(tool))
                        || tool
                            .ignored
                            .iter()
                            .any(|(pattern, _)| matched.path(pattern))
                    {
                        continue;
                    }
                    found
                        .entry(path)
                        .or_insert_with_key(|path| context_origin(tool, path));
                }
            }
        }
    }
    let found = found
        .into_iter()
        .map(|(path, origin)| FoundFile { path, origin })
        .collect();
    (found, unreadable)
}

/// Whether `path` or a directory above it is among `paths`.
pub(crate) fn under(paths: &std::collections::BTreeSet<PathBuf>, path: &Path) -> bool {
    path.ancestors().any(|ancestor| paths.contains(ancestor))
}

/// The members of `paths` at or below `dir`. Paths order by component, so
/// they are one run from `dir` on.
fn beneath<'p>(
    paths: &'p std::collections::BTreeSet<PathBuf>,
    dir: &'p Path,
) -> impl Iterator<Item = &'p PathBuf> {
    paths
        .range::<Path, _>((std::ops::Bound::Included(dir), std::ops::Bound::Unbounded))
        .take_while(move |path| path.starts_with(dir))
}

fn walk_paths(
    dir: &Path,
    segs: &[&str],
    paths: &std::collections::BTreeSet<PathBuf>,
    out: &mut Vec<PathBuf>,
    unreadable: &mut Vec<PathBuf>,
) {
    if under(paths, dir) {
        walk(dir, segs, out, unreadable);
        return;
    }
    if beneath(paths, dir).next().is_none() {
        return;
    }
    let Some((seg, rest)) = segs.split_first() else {
        return;
    };
    if *seg == "**" {
        walk_paths(dir, rest, paths, out, unreadable);
        // Descend only along changed paths, without listing sibling directories.
        let children: std::collections::BTreeSet<_> = beneath(paths, dir)
            .filter_map(|path| {
                path.strip_prefix(dir)
                    .ok()?
                    .components()
                    .next()
                    .map(|part| dir.join(part))
            })
            .collect();
        for child in children {
            let metadata = fs::symlink_metadata(&child);
            activity::progressed();
            if metadata.as_ref().is_ok_and(|m| m.is_dir()) {
                walk_paths(&child, segs, paths, out, unreadable);
            } else if rest.is_empty() && metadata.is_ok_and(|m| m.is_file()) {
                // A trailing `**` names every file beneath the directory.
                out.push(child);
            }
        }
    } else if seg.contains('*') {
        let children: std::collections::BTreeSet<_> = beneath(paths, dir)
            .filter_map(|path| {
                path.strip_prefix(dir)
                    .ok()?
                    .components()
                    .next()
                    .map(|part| dir.join(part))
            })
            .collect();
        for child in children {
            activity::progressed();
            if child
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| query_language::glob::matches(name, seg))
            {
                if rest.is_empty() && fs::symlink_metadata(&child).is_ok_and(|m| m.is_file()) {
                    out.push(child);
                } else if fs::symlink_metadata(&child).is_ok_and(|m| m.is_dir()) {
                    walk_paths(&child, rest, paths, out, unreadable);
                }
            }
        }
    } else {
        let child = dir.join(seg);
        if rest.is_empty() {
            if under(paths, &child) && fs::symlink_metadata(&child).is_ok_and(|m| m.is_file()) {
                out.push(child);
            }
        } else {
            walk_paths(&child, rest, paths, out, unreadable);
        }
    }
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
/// configuration names (Codex's SQLite home). A symlinked profile is not followed, as
/// nowhere in discovery.
fn tool_roots(
    config: &Config,
    tool: &polylogue_sources::locations::Tool,
    unreadable: &mut Vec<PathBuf>,
) -> Vec<PathBuf> {
    let base = config.root(tool.root);
    let mut roots = Vec::new();
    if let Some(profiles) = tool.profiles {
        roots.extend(
            entries(&base.join(profiles), unreadable)
                .into_iter()
                .filter(|profile| fs::symlink_metadata(profile).is_ok_and(|m| m.is_dir())),
        );
    }
    roots.insert(0, base);
    for other in tool.other_roots {
        let other = config.root(*other);
        if !roots.contains(&other) {
            roots.push(other);
        }
    }
    roots
}

pub fn scan_with_file_counts(config: &Config) -> Scan {
    scan_with_known(config, &std::collections::BTreeMap::new())
}

pub(crate) fn scan_with_known(
    config: &Config,
    known: &std::collections::BTreeMap<PathBuf, crate::capture::Location>,
) -> Scan {
    use std::collections::{BTreeMap, BTreeSet};
    let mut areas = BTreeMap::new();
    for tool in polylogue_sources::locations::TOOLS {
        for root in tool_roots(config, tool, &mut Vec::new()) {
            areas.insert(root, Some(tool));
        }
    }
    for origin in collected() {
        for pattern in origin.locations {
            let base = config.root(origin.root);
            let root = if origin.root == polylogue_sources::Root::HOME
                || origin.root == polylogue_sources::Root::STATE
            {
                let first = pattern.split('/').next().unwrap_or("");
                if first.contains('*') {
                    continue;
                }
                base.join(first)
            } else {
                base
            };
            if !areas.keys().any(|area| root.starts_with(area)) {
                let own = (root == config.state_dir())
                    .then_some(&polylogue_sources::locations::OWN_STATE);
                areas.entry(root).or_insert(own);
            }
        }
    }
    let roots: BTreeSet<_> = areas.keys().cloned().collect();
    let mut scan = Scan {
        found: Vec::new(),
        unreadable: Vec::new(),
        roots: Vec::new(),
        errors: Vec::new(),
    };
    let mut rows = BTreeMap::new();
    for (root, tool) in areas {
        let _doing: activity::ActivityGuard =
            activity::doing_on("walking source files", root.display().to_string());
        let mut files = Vec::new();
        let before = scan.unreadable.len();
        let mut status = Accessibility::Accessible;
        all_files(&root, &root, &roots, &mut files, &mut scan, &mut status);
        for (path, meta) in files {
            if let Err(error) =
                polylogue_store::fault::check("source.walk", &root.to_string_lossy())
            {
                scan.unreadable.push(path.clone());
                scan.errors.push(
                    polylogue_model::Failure::new(
                        format!("source root {}", root.display()),
                        &error,
                    )
                    .doing(&path.display().to_string()),
                );
                continue;
            }
            let relative = path.strip_prefix(&root).unwrap_or(&path);
            let below_root = Matched::of(relative);
            let alias = if meta.file_type().is_symlink() {
                match instruction_target(config, &path) {
                    Ok(target) => target.is_some(),
                    Err(error) => {
                        scan.unreadable.push(path.clone());
                        scan.errors.push(
                            polylogue_model::Failure::new(
                                path.display(),
                                &crate::EngineError::from(error),
                            )
                            .doing("resolving instruction alias"),
                        );
                        continue;
                    }
                }
            } else {
                false
            };
            let ignored = (meta.file_type().is_symlink() && !alias)
                .then_some(("**", "symbolic link is not followed"))
                .or_else(|| {
                    (!meta.is_file() && !alias)
                        .then_some(("**", "special filesystem entry is not read"))
                })
                .or_else(|| git_metadata(&below_root, tool).then_some((".git/**", "git metadata")))
                .or_else(|| {
                    tool.and_then(|tool| {
                        tool.ignored
                            .iter()
                            .find(|(p, _)| below_root.path(p))
                            .map(|(pattern, reason)| (*pattern, *reason))
                    })
                });
            let matched = if ignored.is_none() {
                // Origins share a few roots; the path is matched once below each.
                let mut below_origin_roots: Vec<(PathBuf, Option<Matched<'_>>)> = Vec::new();
                collected()
                    .find_map(|origin| {
                        let base = config.root(origin.root);
                        let at = match below_origin_roots.iter().position(|(r, _)| *r == base) {
                            Some(at) => at,
                            None => {
                                let matched = path.strip_prefix(&base).ok().map(Matched::of);
                                below_origin_roots.push((base, matched));
                                below_origin_roots.len() - 1
                            }
                        };
                        let matched = below_origin_roots[at].1.as_ref()?;
                        origin
                            .locations
                            .iter()
                            .find(|p| matched.location(p))
                            .map(|pattern| (origin, *pattern))
                    })
                    .or_else(|| {
                        tool.and_then(|tool| {
                            tool.locations
                                .iter()
                                .find(|l| below_root.location(l.pattern))
                                .map(|l| (context_origin(tool, &path), l.pattern))
                        })
                    })
            } else {
                None
            };
            // A path a location names is the tool's data whatever git
            // metadata sits above it; only what no location names can be a
            // user's checkout.
            let ignored = ignored.or_else(|| {
                (matched.is_none()
                    && tool.is_some_and(|tool| tool.user_projects)
                    && user_project(&root, &path))
                .then_some(("**", "user project under tool home"))
            });
            let (class, pattern, origin, reason) = if let Some((pattern, reason)) = ignored {
                (
                    Class::Ignored,
                    pattern.to_owned(),
                    None,
                    Some(reason.to_owned()),
                )
            } else if let Some((origin, pattern)) = matched {
                // One decision per file: what capture tracks is what the
                // walk counts as collected. Reuse the classification when the
                // file's identity and facts are unchanged since it was tracked.
                let unchanged_known = known.get(&path).is_some_and(|st| {
                    st.origin.name == origin.name
                        && st.facts == Some(polylogue_store::FileFacts::of(&meta))
                });
                let claim = if alias || unchanged_known {
                    Ok(true)
                } else {
                    origin.claims(&path)
                };
                match claim {
                    Ok(true) => {
                        scan.found.push(FoundFile {
                            path: path.clone(),
                            origin,
                        });
                        (
                            Class::Collected,
                            pattern.to_owned(),
                            Some(origin.name),
                            None,
                        )
                    }
                    Ok(false) => (
                        Class::Declined,
                        pattern.to_owned(),
                        Some(origin.name),
                        Some(format!("content does not match the {} format", origin.name)),
                    ),
                    Err(error) => {
                        scan.unreadable.push(path.clone());
                        scan.errors.push(
                            polylogue_model::Failure::new(
                                path.display(),
                                &crate::EngineError::from(error),
                            )
                            .doing("checking its format"),
                        );
                        (
                            Class::Declined,
                            pattern.to_owned(),
                            Some(origin.name),
                            Some("could not read the input to identify its format".to_owned()),
                        )
                    }
                }
            } else {
                (
                    Class::Unrecognized,
                    polylogue_sources::locations::unrecognized_pattern(relative),
                    None,
                    Some("no declared collection or ignore pattern matched".into()),
                )
            };
            {
                let row = rows
                    .entry((root.clone(), class, pattern.clone(), origin, reason.clone()))
                    .or_insert(PatternFileCount {
                        class,
                        pattern,
                        origin: origin.map(str::to_owned),
                        reason,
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
            }
            activity::progressed();
        }
        if status == Accessibility::Accessible && scan.unreadable.len() > before {
            status = Accessibility::Incomplete;
        }
        scan.roots.push(RootFileCounts {
            path_bytes: root.as_os_str().as_encoded_bytes().to_vec(),
            status,
            entries: Vec::new(),
            unavailable_paths: scan.unreadable[before..]
                .iter()
                .map(|p| p.as_os_str().as_encoded_bytes().to_vec())
                .collect(),
        });
    }
    scan.found.sort_by(|a, b| a.path.cmp(&b.path));
    scan.found.dedup_by(|a, b| a.path == b.path);
    scan.unreadable.sort();
    scan.unreadable.dedup();
    for ((root, ..), entry) in rows {
        if let Some(root) = scan
            .roots
            .iter_mut()
            .find(|covered| covered.path_bytes == root.as_os_str().as_encoded_bytes())
        {
            root.entries.push(entry);
        }
    }
    scan
}

/// A file below a git working tree inside the tool's home, the home itself
/// excepted: a user's checkout rather than the tool's data.
fn user_project(root: &Path, path: &Path) -> bool {
    path.ancestors()
        .skip(1)
        .take_while(|ancestor| ancestor.starts_with(root) && *ancestor != root)
        .any(|ancestor| std::fs::symlink_metadata(ancestor.join(".git")).is_ok())
}

fn git_metadata(matched: &Matched<'_>, tool: Option<&polylogue_sources::locations::Tool>) -> bool {
    matched.relative().components().any(|p| p.as_os_str() == ".git")
        // A location that names git data makes that data the tool's.
        && !tool.is_some_and(|tool| {
            tool.locations.iter().any(|location| {
                location.pattern.contains(".git/") && matched.path(location.pattern)
            })
        })
}

fn context_origin(tool: &polylogue_sources::locations::Tool, path: &Path) -> &'static OriginSpec {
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

fn all_files(
    root: &Path,
    path: &Path,
    roots: &std::collections::BTreeSet<PathBuf>,
    files: &mut Vec<(PathBuf, fs::Metadata)>,
    scan: &mut Scan,
    status: &mut Accessibility,
) {
    if path != root && roots.contains(path) {
        return;
    }
    let metadata = if path == root {
        fs::metadata(path)
    } else {
        fs::symlink_metadata(path)
    };
    activity::progressed();
    if path == root {
        *status = match &metadata {
            Ok(_) => Accessibility::Accessible,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Accessibility::Absent,
            Err(_) => Accessibility::Unavailable,
        };
    }
    match metadata {
        Ok(meta) if meta.is_dir() => match fs::read_dir(path) {
            Ok(entries) => {
                for entry in entries {
                    match entry {
                        Ok(entry) => all_files(root, &entry.path(), roots, files, scan, status),
                        Err(error) => {
                            scan.unreadable.push(path.to_path_buf());
                            scan.errors.push(
                                polylogue_model::Failure::new(
                                    format!("source root {}", root.display()),
                                    &crate::EngineError::from(error),
                                )
                                .doing(&path.display().to_string()),
                            );
                        }
                    }
                }
            }
            Err(error) => {
                scan.unreadable.push(path.to_path_buf());
                scan.errors.push(
                    polylogue_model::Failure::new(
                        format!("source root {}", root.display()),
                        &crate::EngineError::from(error),
                    )
                    .doing(&path.display().to_string()),
                );
            }
        },
        Ok(meta) => files.push((path.to_path_buf(), meta)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            scan.unreadable.push(path.to_path_buf());
            scan.errors.push(
                polylogue_model::Failure::new(
                    format!("source root {}", root.display()),
                    &crate::EngineError::from(error),
                )
                .doing(&path.display().to_string()),
            );
        }
    }
}

/// Whether `found.origin` claims the file, from its path and first bytes.
pub fn recognize(found: &FoundFile) -> bool {
    found.origin.claims(&found.path).unwrap_or(false)
}

/// An existing input directory is watched recursively. Until it exists,
/// watch its nearest existing ancestor for the next directory creation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchRoot {
    pub path: PathBuf,
    pub recursive: bool,
}

pub fn roots(config: &Config) -> Vec<WatchRoot> {
    let mut watches = std::collections::BTreeMap::new();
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
    for tool in polylogue_sources::locations::TOOLS {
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

fn walk(dir: &Path, segs: &[&str], out: &mut Vec<PathBuf>, unreadable: &mut Vec<PathBuf>) {
    let Some((seg, rest)) = segs.split_first() else {
        return;
    };
    if *seg == "**" {
        walk(dir, rest, out, unreadable);
        for sub in entries(dir, unreadable) {
            let metadata = fs::symlink_metadata(&sub);
            if metadata.as_ref().is_ok_and(|m| m.is_dir()) {
                walk(&sub, segs, out, unreadable);
            } else if rest.is_empty() && metadata.is_ok_and(|m| m.is_file()) {
                // A trailing `**` names every file beneath the directory.
                out.push(sub);
            }
        }
        return;
    }
    let last = rest.is_empty();
    if !seg.contains('*') {
        let p = dir.join(seg);
        if last {
            if fs::symlink_metadata(&p).is_ok_and(|m| m.is_file()) {
                out.push(p);
            }
        } else if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            walk(&p, rest, out, unreadable);
        }
        return;
    }
    for p in entries(dir, unreadable) {
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !query_language::glob::matches(name, seg) {
            continue;
        }
        if last {
            if fs::symlink_metadata(&p).is_ok_and(|m| m.is_file()) {
                out.push(p);
            }
        } else if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            walk(&p, rest, out, unreadable);
        }
    }
}

fn entries(dir: &Path, unreadable: &mut Vec<PathBuf>) -> Vec<PathBuf> {
    match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|entry| {
                activity::progressed();
                match entry {
                    Ok(entry) => Some(entry.path()),
                    Err(_) => {
                        unreadable.push(dir.to_path_buf());
                        None
                    }
                }
            })
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(_) => {
            unreadable.push(dir.to_path_buf());
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests;
