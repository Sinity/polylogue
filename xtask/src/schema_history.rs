//! `schema-history --base REV`: the recorded schema history only moves
//! forward. Snapshots record each released stored layout
//! (docs/archive.md, "How the stored layout changes"); an old one may be
//! retired, but the newest recorded snapshot never goes back, and no archive
//! file's format number or index group's rule version goes down. A tree
//! committed onto a newer parent can undo both while every test passes,
//! since the evolution test only sees the snapshots that exist.
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

const SNAPSHOTS: &str = "crates/store/src/schema/snapshots";
// The author set by devkit's landing queue for each staged squash.
const QUEUE_AUTHOR: &str = "landing-queue@users.noreply.github.com";

/// The newest recorded snapshot of one tree: its number, the archive files'
/// format numbers and the index groups' rule versions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Newest {
    pub number: u64,
    pub formats: BTreeMap<String, u64>,
    pub rules: BTreeMap<String, u64>,
}

impl Newest {
    /// Reads `numbers.json` of snapshot `number`.
    pub(crate) fn parse(number: u64, numbers: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(numbers)
            .map_err(|error| format!("snapshot {number}'s numbers.json: {error}"))?;
        let invalid = || format!("snapshot {number}'s numbers.json has an unexpected shape");
        let formats = value["formats"]
            .as_object()
            .ok_or_else(invalid)?
            .iter()
            .map(|(name, n)| Ok((name.clone(), n.as_u64().ok_or_else(invalid)?)))
            .collect::<Result<_, String>>()?;
        let rules = value["rules"]
            .as_array()
            .ok_or_else(invalid)?
            .iter()
            .map(|pair| {
                let name = pair[0].as_str().ok_or_else(invalid)?;
                Ok((name.to_owned(), pair[1].as_u64().ok_or_else(invalid)?))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            number,
            formats,
            rules,
        })
    }
}

/// What in `head` goes back from `base`, one line each; empty when nothing
/// does. A file or group that only one side has is a design change, not a
/// step back.
pub(crate) fn steps_back(base: &Newest, head: &Newest) -> Vec<String> {
    let mut found = Vec::new();
    if head.number < base.number {
        found.push(format!(
            "the newest recorded schema snapshot went from {} to {}",
            base.number, head.number
        ));
    }
    for (kind, before, after) in [
        (
            "format number of archive file",
            &base.formats,
            &head.formats,
        ),
        ("rule version of index group", &base.rules, &head.rules),
    ] {
        for (name, &was) in before {
            if let Some(&now) = after.get(name)
                && now < was
            {
                found.push(format!("the {kind} `{name}` went from {was} to {now}"));
            }
        }
    }
    found
}

/// The newest recorded snapshot in the tree of `rev`.
fn newest_at(root: &Path, rev: &str) -> Result<Newest, String> {
    let listing = git(
        root,
        &["ls-tree", "--name-only", &format!("{rev}:{SNAPSHOTS}")],
    )?;
    let number = listing
        .lines()
        .filter_map(|name| name.parse::<u64>().ok())
        .max()
        .ok_or_else(|| format!("{rev} records no schema snapshot under {SNAPSHOTS}"))?;
    let numbers = git(
        root,
        &["show", &format!("{rev}:{SNAPSHOTS}/{number}/numbers.json")],
    )?;
    Newest::parse(number, &numbers)
}

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .map_err(|error| format!("git {}: {error}", args.join(" ")))?;
    if !output.status.success() {
        return Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|error| format!("git {}: {error}", args.join(" ")))
}

/// Compares the checkout's HEAD with `base`; prints each step back.
pub(crate) fn check(base: &str) -> Result<(), String> {
    check_transition(Path::new("."), base, "HEAD")
}

/// A queue batch may publish any prefix. An ordinary commit has one transition.
pub(crate) fn check_head(root: &Path) -> Result<(), String> {
    if git(root, &["show", "-s", "--format=%ae", "HEAD"])?.trim() == QUEUE_AUTHOR {
        check_staging(root)
    } else {
        check("HEAD^1")
    }
}

/// Each squash can become a published commit, so check each actual transition
/// through the fixed first parent of the first staged squash.
pub(crate) fn check_staging(root: &Path) -> Result<(), String> {
    let mut head = git(root, &["rev-parse", "HEAD"])?.trim().to_owned();
    let mut found = false;
    while git(root, &["show", "-s", "--format=%ae", &head])?.trim() == QUEUE_AUTHOR {
        let parent = git(root, &["rev-parse", "--verify", &format!("{head}^1")])?;
        let parent = parent.trim();
        check_transition(root, parent, &head)?;
        found = true;
        head = parent.to_owned();
    }
    if !found {
        return Err("HEAD is not a landing queue squash commit".into());
    }
    Ok(())
}

fn check_transition(root: &Path, base: &str, head: &str) -> Result<(), String> {
    let (before, after) = (newest_at(root, base)?, newest_at(root, head)?);
    let found = steps_back(&before, &after);
    if found.is_empty() {
        println!(
            "schema history: snapshot {} on {head}, {} on {base}; no number goes back",
            after.number, before.number
        );
        return Ok(());
    }
    for line in &found {
        eprintln!("schema history: {line}");
    }
    Err(format!(
        "recorded schema on {head} goes back from {base}: a snapshot or a number of an earlier release was restored"
    ))
}

#[cfg(test)]
mod tests;
