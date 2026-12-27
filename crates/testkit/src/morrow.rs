//! The Morrow example archive (`examples/morrow/`, described by its
//! `FACTS.md`): a week of synthetic work in Claude Code, Codex, ChatGPT and
//! claude.ai. "Morrow" is only the example's name. A [`Morrow`] lays its
//! files out in a temporary home exactly where each tool writes them, runs
//! the engine's loop over that home, and imports the exports.

use polylogue_engine::{Config, Engine, ImportReport, Report};
use polylogue_model::SessionId;
use polylogue_store::{Archive, ArchiveLock, ReadPool};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// `examples/morrow/` in this repository.
pub fn morrow_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/morrow")
}

/// Which of the example's sets an archive holds (`FACTS.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorrowSet {
    /// Sessions #1–#8: Claude Code, Codex with its state database, the
    /// hook spool, and the ChatGPT, claude.ai and Polylogue exports.
    Main,
    /// Claude Code sessions #1–#4 plus the parents set.
    Parents,
    /// The live set V1–V3 with its hook spool files.
    Live,
    /// The main set plus the annotation session.
    Annotation,
}

/// Where each part of the example goes, relative to the example directory
/// and to the home.
const MAIN: &[(&str, &str)] = &[
    ("claude-code", ".claude"),
    ("codex/sessions", ".codex/sessions"),
    ("codex/state_5.sqlite", ".codex/state_5.sqlite"),
    ("hooks", ".local/state/polylogue/hooks"),
];
const PARENTS: &[(&str, &str)] = &[
    ("claude-code", ".claude"),
    ("claude-code-only/claude-code", ".claude"),
];
const LIVE: &[(&str, &str)] = &[
    ("live/claude-code", ".claude"),
    ("live/codex", ".codex"),
    ("live/hooks", ".local/state/polylogue/hooks"),
];
const ANNOTATION: &[(&str, &str)] = &[("annotation/claude-code", ".claude")];
/// Exports reach the archive by `import`, never by collection.
const EXPORTS: &[&str] = &[
    "chatgpt/export/conversations.json",
    "claude-ai/export/conversations.json",
    "polylogue/delivery.jsonl",
];

/// A temporary home holding one of the example's sets and an archive
/// beside it.
pub struct Morrow {
    pub dir: tempfile::TempDir,
    pub home: PathBuf,
    pub root: PathBuf,
    pub set: MorrowSet,
}

impl Morrow {
    /// The set's files laid out in a fresh home; nothing run yet.
    pub fn lay_out(set: MorrowSet) -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        let home = dir.path().join("home");
        let root = dir.path().join("archive");
        Self::lay_out_in(set, &home);
        Self {
            dir,
            home,
            root,
            set,
        }
    }

    /// The set's files laid out in `home`, where each tool writes them.
    pub fn lay_out_in(set: MorrowSet, home: &Path) {
        let src = morrow_dir();
        let parts: Vec<&(&str, &str)> = match set {
            MorrowSet::Main => MAIN.iter().collect(),
            MorrowSet::Live => LIVE.iter().collect(),
            MorrowSet::Parents => PARENTS.iter().collect(),
            MorrowSet::Annotation => MAIN.iter().chain(ANNOTATION).collect(),
        };
        for (from, to) in parts {
            copy(&src.join(from), &home.join(to)).expect("lay out the example");
        }
    }

    /// Continue a real ingest with writes specific to one test.
    pub fn into_writer(self) -> polylogue_store::fixture::writer::WriterArchive {
        let archive =
            polylogue_store::fixture::writer::WriterArchive::in_directory(self.dir, &self.root);
        // Wait for the imported exports as well as the initial capture.
        archive
            .writer
            .summarize()
            .expect("settle summaries and search");
        archive
    }

    /// The set run, with its exports imported.
    pub fn build(set: MorrowSet) -> Self {
        let morrow = Self::lay_out(set);
        let (pass, _) = morrow.run_until_idle();
        assert!(
            pass.errors.is_empty(),
            "build Morrow archive: {:?}",
            pass.errors
        );
        morrow
    }

    /// Settings that read only this archive's home.
    pub fn config(&self) -> Config {
        Config {
            clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
            roots: polylogue_engine::Roots::new(self.home.clone()),
            workers: 3,
            reader_memory_bytes: 128 << 20,
            bytes_in_flight: 64 << 20,
            machine: "morrow-machine".into(),
            host: "morrow".into(),
            chunk: 64 << 20,
            live_every: std::time::Duration::from_secs(2),
            capture_stall_after: polylogue_engine::STALLED_AFTER,
            replace_above: 1 << 30,
            captures: true,
        }
    }

    pub fn engine(&self) -> (Engine, ArchiveLock) {
        self.engine_with(self.config())
    }

    pub fn engine_with(&self, config: Config) -> (Engine, ArchiveLock) {
        let (archive, lock) = Archive::open_or_create(&self.root).expect("open the archive");
        (
            Engine::new(config, archive).expect("start the engine"),
            lock,
        )
    }

    /// One pass of the loop, then the set's exports imported.
    pub fn run_until_idle(&self) -> (Report, Option<ImportReport>) {
        let (mut engine, _lock) = self.engine();
        let pass = engine.run_until_idle().expect("a pass");
        let report = self.import_exports(&mut engine);
        (pass, report)
    }

    /// Imports the set's exports.
    pub fn import_exports(&self, engine: &mut Engine) -> Option<ImportReport> {
        if !matches!(self.set, MorrowSet::Main | MorrowSet::Annotation) {
            return None;
        }
        let paths: Vec<PathBuf> = EXPORTS.iter().map(|p| morrow_dir().join(p)).collect();
        Some(engine.import(&paths).expect("import the exports"))
    }

    pub fn reads(&self) -> ReadPool {
        ReadPool::observe(&polylogue_store::paths::HomePaths::of(&self.root)).expect("open readers")
    }

    /// Every session as current bundle records, by ID: what tests
    /// compare when they say "the view is unchanged".
    pub fn view(&self) -> BTreeMap<String, serde_json::Value> {
        let pool = self.reads();
        let r = pool.reader().expect("a reader");
        r.query("SELECT id FROM session", &[])
            .expect("list sessions")
            .into_iter()
            .filter_map(|row| {
                let id = SessionId::parse(row["id"].as_str()?).ok()?;
                let doc = crate::session_bundle(&r, &id).expect("read session bundle");
                Some((
                    id.to_string(),
                    serde_json::to_value(doc).expect("serialize"),
                ))
            })
            .collect()
    }

    /// The bytes stored for the file at `path`'s current revision, read
    /// back through the blob store. A missing or corrupt blob is an error.
    pub fn stored_bytes(&self, path: &Path) -> Result<Vec<u8>, String> {
        let pool = self.reads();
        let r = pool.reader().map_err(|e| e.to_string())?;
        let input = r
            .known_watched_input_at(&self.config().machine, path.as_os_str().as_encoded_bytes())
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("{} was never observed", path.display()))?;
        let chain = input.chain.ok_or("no stored revision")?;
        let stored = r
            .stored_chain(&input.input_id, chain, input.stored)
            .map_err(|e| e.to_string())?;
        let store = polylogue_store::paths::HomePaths::of(&self.root).blobs();
        stored
            .read_range(&store, 0, input.stored)
            .map_err(|e| e.to_string())
    }

    /// A source file of this archive, by its path under the home.
    pub fn file(&self, rel: &str) -> PathBuf {
        self.home.join(rel)
    }

    /// Every source file collection reads in this archive, in path order.
    pub fn provider_files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        files_under(&self.home, &mut out).expect("list the home");
        out.sort();
        out
    }
}

/// The ID of session `#n` of `FACTS.md` (1–8).
pub fn session(n: u8) -> SessionId {
    let id = match n {
        1 => "claude-code:7f3a2c10-0001-4000-8000-000000000001",
        2 => "claude-code:7f3a2c10-0002-4000-8000-000000000002",
        3 => "claude-code:agent-a7f3a2c1000000003",
        4 => "claude-code:7f3a2c10-0004-4000-8000-000000000004",
        5 => "codex:01a20000-0005-7000-8000-000000000005",
        6 => "codex:01a20000-0006-7000-8000-000000000006",
        7 => "chatgpt:68f0a1b2-0007-8000-8000-000000000007",
        8 => "claude-ai:0b9d4e6c-0008-4000-8000-000000000008",
        _ => panic!("Morrow has sessions #1–#8, not #{n}"),
    };
    SessionId::parse(id).expect("a valid session ID")
}

/// `#n` for a Morrow session ID, or the ID itself for any other.
pub fn short(id: &str) -> String {
    (1..=8)
        .find(|n| session(*n).to_string() == id)
        .map_or_else(|| id.to_owned(), |n| format!("#{n}"))
}

fn copy(from: &Path, to: &Path) -> io::Result<()> {
    if from.is_dir() {
        fs::create_dir_all(to)?;
        let mut entries: Vec<_> = fs::read_dir(from)?.collect::<Result<_, _>>()?;
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            copy(&entry.path(), &to.join(entry.file_name()))?;
        }
        Ok(())
    } else {
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(from, to).map(drop)
    }
}

fn files_under(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            files_under(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
