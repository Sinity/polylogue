//! `polylogue status --verify`: the store's check of every stored byte, run at idle
//! priority. It reads only; a manifest, when asked for, is written to a new
//! file and appears complete or not at all (not when a revision is unreadable).
use super::service::{Daemon, store_error};
use command_surface::Answer;
use std::path::Path;
use std::sync::Arc;

pub(super) fn run(
    d: &Daemon,
    manifest: Option<&Path>,
) -> Answer<polylogue_store::verify::Verification> {
    let _turn = {
        let _waiting: polylogue_store::activity::ActivityGuard =
            polylogue_store::activity::doing("waiting to check the archive");
        match d.requests.background() {
            Ok(turn) => turn,
            Err(e) => return store_error(&e),
        }
    };
    let blobs = match d.archive.blobs() {
        Ok(blobs) => Arc::new(blobs),
        Err(e) => return store_error(&e),
    };
    let mut pace = |release: &dyn Fn()| d.requests.idle_releasing(release);
    let found = match manifest {
        None => polylogue_store::verify::verify(&d.reads, &blobs, None, &mut pace),
        Some(path) => d.archive.paths().check_output(path).and_then(|()| {
            crate::manifest::write(path, |out| {
                polylogue_store::verify::verify(&d.reads, &blobs, Some(out), &mut pace)
            })
        }),
    };
    answer(found)
}

/// `polylogue status --verify --index`: the check of the index and its
/// full-text files alone, at idle priority, reading no stored byte.
pub(super) fn run_index(d: &Daemon) -> Answer<polylogue_store::verify::Verification> {
    let _turn = {
        let _waiting: polylogue_store::activity::ActivityGuard =
            polylogue_store::activity::doing("waiting to check the index");
        match d.requests.background() {
            Ok(turn) => turn,
            Err(e) => return store_error(&e),
        }
    };
    let mut pace = |release: &dyn Fn()| d.requests.idle_releasing(release);
    answer(polylogue_store::verify::verify_index(&d.reads, &mut pace))
}

/// The check's answer: degraded by each problem it found.
fn answer(
    found: polylogue_store::Result<polylogue_store::verify::Verification>,
) -> Answer<polylogue_store::verify::Verification> {
    match found {
        Ok(found) if found.problems.is_empty() => Answer::ok(found),
        Ok(found) => {
            let note = format!(
                "{} problem{} found; recovery is a restore from backup",
                found.problems.len(),
                if found.problems.len() == 1 { "" } else { "s" }
            );
            Answer::degraded(found, vec![note])
        }
        Err(e) => store_error(&e),
    }
}

#[cfg(test)]
mod tests;
