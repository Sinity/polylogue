use devkit::{Tree, select};
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

/// The revisions fixed for an affected check, even if its base ref advances.
pub(crate) struct Comparison {
    source: Tree,
    merge_base: String,
}

impl Comparison {
    pub(crate) fn capture(root: &Path, source: &Tree, reference: &str) -> Result<Self, String> {
        let head = source.head.as_deref().ok_or("missing source commit")?;
        let tree = source.git_tree.as_deref().ok_or("missing source tree")?;
        let base = git(
            root,
            &[
                "rev-parse",
                "--verify",
                "--end-of-options",
                &format!("{reference}^{{commit}}"),
            ],
        )?;
        let merge_base = git(root, &["merge-base", head, &base])?;
        eprintln!(
            "Affected comparison: source {head} tree {tree}, base {reference} = {base}, merge base {merge_base}"
        );
        if let Some(dirty) = &source.dirty {
            eprintln!(
                "Affected comparison includes local changes ({dirty}); results are provisional"
            );
        }
        Ok(Self {
            source: source.clone(),
            merge_base,
        })
    }

    pub(crate) fn verify_source(&self, root: &Path) -> Result<(), String> {
        if Tree::observe(root) != self.source {
            return Err("checkout changed while selecting affected checks".into());
        }
        Ok(())
    }

    pub(crate) fn files(&self, root: &Path) -> Result<Vec<String>, String> {
        let files = select::changed_files(root, &self.merge_base)?;
        self.verify_source(root)?;
        Ok(files)
    }
}

/// Both consumers use the same devkit selection. Neither reopens the ref.
pub(crate) struct AffectedTests {
    pub(crate) packages: Option<BTreeSet<String>>,
    pub(crate) filterset: Option<String>,
}

impl AffectedTests {
    pub(crate) fn capture(root: &Path, comparison: &Comparison) -> Result<Self, String> {
        let workspace = select::Workspace::read(root)?;
        let selection = workspace.changed(&comparison.merge_base)?;
        Ok(Self {
            packages: workspace.packages_to_build(&selection),
            filterset: selection.filterset(),
        })
    }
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
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}
