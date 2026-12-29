//! Only literal, single commands with independently checkable output.
//! No checkout, clock or abbreviated-ID joins.
use polylogue_model::{
    Reference,
    read::{GitObservation, TraceStep},
};

pub(super) fn inspection(command: &str) -> bool {
    [
        "git show -s --format=",
        "git commit-tree ",
        "git diff --cached --raw --no-abbrev ",
        "git diff-tree -r --raw --no-abbrev --no-commit-id ",
        "git ls-remote --refs ",
        "git ls-tree ",
        "git add -- ",
        "git add -p -- ",
        "git apply --cached -- ",
        "git apply --index -- ",
    ]
    .iter()
    .any(|prefix| command.starts_with(prefix))
        || command == "git write-tree"
}

fn oid(id: &str) -> bool {
    matches!(id.len(), 40 | 64)
        && id.bytes().all(|c| c.is_ascii_hexdigit())
        && id.bytes().any(|b| b != b'0')
}

/// A pipeline, substitution or redirect can change the lines returned.
pub(in crate::read::trace) fn file_revision<'a>(command: &'a str, path: &str) -> Option<&'a str> {
    let spec = command.strip_prefix("git show ")?;
    let (hash, _) = spec.trim_start_matches(['\'', '"']).split_once(':')?;
    if !oid(hash) {
        return None;
    }
    let object = format!("{hash}:{path}");
    let literal = (path
        .chars()
        .all(|c| c.is_alphanumeric() || "/_.-".contains(c))
        && spec == object)
        || (!path.contains('\'')
            && (spec == format!("'{object}'") || spec == format!("{hash}:'{path}'")))
        || (!path.contains(['"', '$', '`', '\\'])
            && (spec == format!("\"{object}\"") || spec == format!("{hash}:\"{path}\"")));
    literal.then_some(hash)
}

fn literal(word: &str) -> bool {
    !word.is_empty()
        && !word.starts_with('-')
        && word
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
}

pub(super) fn observation(
    command: &str,
    stdout: &str,
    call: Reference,
    result: Reference,
) -> Option<TraceStep> {
    let output = stdout.strip_suffix('\n').unwrap_or(stdout);
    let args: Vec<_> = command.strip_prefix("git ")?.split(' ').collect();
    let observation = match args.as_slice() {
        ["show", "-s", format, id] if oid(id) => {
            let mut fields = output.split_ascii_whitespace();
            if !fields.next()?.eq_ignore_ascii_case(id) || output.contains('\n') {
                return None;
            }
            let mut next = || {
                let value = fields.next()?;
                (oid(value) && value.len() == id.len()).then(|| value.to_ascii_lowercase())
            };
            let tree = match *format {
                "--format=%H%x20%P" => None,
                "--format=%H%x20%T%x20%P" => Some(next()?),
                _ => return None,
            };
            let parents = fields
                .map(|p| (oid(p) && p.len() == id.len()).then(|| p.to_ascii_lowercase()))
                .collect::<Option<_>>()?;
            return Some(TraceStep::CommitObject {
                call,
                result,
                commit: id.to_ascii_lowercase(),
                parents,
                tree,
            });
        }
        ["commit-tree", tree, options @ ..]
            if oid(tree) && oid(output) && tree.len() == output.len() =>
        {
            let mut parents = Vec::new();
            for pair in options.chunks(2) {
                match pair {
                    ["-p", id] if oid(id) && id.len() == tree.len() => {
                        parents.push(id.to_ascii_lowercase())
                    }
                    ["-m" | "-F", value] if literal(value) => {}
                    _ => return None,
                }
            }
            GitObservation::CommitTree {
                tree: tree.to_ascii_lowercase(),
                parents,
                commit: output.into(),
            }
        }
        ["write-tree"] if oid(output) => GitObservation::IndexTree {
            tree: output.into(),
        },
        ["ls-remote", "--refs", remote, branch]
            if literal(remote) && literal(branch) && branch.starts_with("refs/heads/") =>
        {
            let (id, observed) = output.split_once('\t')?;
            if !oid(id) || observed != *branch {
                return None;
            }
            GitObservation::RemoteHead {
                remote: remote.to_string(),
                branch: branch.to_string(),
                commit: id.into(),
            }
        }
        ["ls-tree", revision, "--", path] if oid(revision) && literal(path) => {
            let (entry, name) = output.split_once('\t')?;
            let (mode, blob) = entry.split_once(" blob ")?;
            if name != *path || !blob_mode(mode) || !oid(blob) || blob.len() != revision.len() {
                return None;
            }
            GitObservation::TreeEntry {
                revision: revision.to_string(),
                path: name.into(),
                mode: mode.into(),
                blob: blob.into(),
            }
        }
        ["diff", "--cached", "--raw", "--no-abbrev", base, "--", path] => {
            change(base, None, path, output)?
        }
        [
            "diff-tree",
            "-r",
            "--raw",
            "--no-abbrev",
            "--no-commit-id",
            base,
            target,
            "--",
            path,
        ] => change(base, Some(target), path, output)?,
        ["cherry-pick" | "revert", id] if oid(id) => GitObservation::Selection {
            operation: args[0].into(),
            operands: vec![id.to_string()],
        },
        ["add", "--", paths @ ..]
        | ["add", "-p", "--", paths @ ..]
        | ["apply", "--cached" | "--index", "--", paths @ ..]
            if !paths.is_empty() && paths.iter().all(|path| literal(path)) =>
        {
            GitObservation::Selection {
                operation: args[..args.len() - paths.len() - 1].join(" "),
                operands: paths.iter().map(|p| p.to_string()).collect(),
            }
        }
        _ => return None,
    };
    Some(TraceStep::GitObservation {
        call,
        result,
        observation,
    })
}

fn blob_mode(mode: &str) -> bool {
    matches!(mode, "100644" | "100755" | "120000")
}

fn change(base: &str, target: Option<&str>, path: &str, output: &str) -> Option<GitObservation> {
    if !oid(base) || target.is_some_and(|id| !oid(id) || id.len() != base.len()) || !literal(path) {
        return None;
    }
    let (meta, name) = output.strip_prefix(':')?.split_once('\t')?;
    if name != path {
        return None;
    }
    let fields = meta.split(' ').collect::<Vec<_>>();
    let [old, new, left, right, status] = fields.as_slice() else {
        return None;
    };
    let side = |mode: &str, id: &str| {
        if id.len() != base.len() {
            return None;
        }
        if mode == "000000" && id.bytes().all(|b| b == b'0') {
            Some(None)
        } else if blob_mode(mode) && oid(id) {
            Some(Some(id.to_owned()))
        } else {
            None
        }
    };
    let before = side(old, left)?;
    let after = side(new, right)?;
    if !matches!(
        (*status, before.is_some(), after.is_some()),
        ("A", false, true) | ("D", true, false) | ("M" | "T", true, true)
    ) {
        return None;
    }
    Some(GitObservation::BlobChange {
        base: base.into(),
        target: target.map(str::to_owned),
        path: path.into(),
        before,
        after,
        old_mode: old.to_string(),
        new_mode: new.to_string(),
    })
}
