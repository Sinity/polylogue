//! Hand off only the costly timing inputs across an orderly writer restart.
//! Like a cursor, the handoff belongs to one physical index on one boot.
//! It is consumed before catch-up. Older writers ignore it, and any change
//! in the index commit or ordered rules makes the whole file unusable.
use super::{Connection, EndStateVersion, EndStates, Key, ReplayData, Result, version};
use crate::index::file::with_suffix;
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const SUFFIX: &str = "-timing-1";
// Share only a fraction of the end-state allowance. Avoid long stop writes
// and per-session lookups across every session touched by a catch-up.
const BUDGET: usize = 32 << 20;
const MAX_JSON: u64 = 4 * BUDGET as u64;

type Cut = (String, String, String);
fn cut(db: &Connection) -> Option<Cut> {
    let get = |key| {
        crate::meta_get(db, key)
            .ok()
            .flatten()
            .filter(|v| !v.is_empty())
    };
    Some((get("index_instance")?, get("commit_number")?, version()))
}

fn current(db: &Connection, pk: i64, commit: i64) -> bool {
    db.query_row(
        "SELECT EXISTS(SELECT 1 FROM session WHERE pk=?1 AND summary_commit_number=?2
         AND NOT EXISTS(SELECT 1 FROM summary_pending WHERE session_pk=?1))",
        [pk, commit],
        |r| r.get(0),
    )
    .unwrap_or(false)
}

impl EndStates {
    pub(crate) fn save(&self, db: &Connection, path: &Path) {
        let mut left = BUDGET;
        let mut inputs = Vec::new();
        for &pk in self.order.iter().rev() {
            let Some(end) = self.states.get(&pk) else {
                continue;
            };
            let EndStateVersion::Published(commit) = end.version else {
                continue;
            };
            let bytes = end.timing.restart_bytes();
            if bytes == 0 || bytes > left {
                continue;
            }
            inputs.push((pk, commit, &end.timing));
            left -= bytes;
            if inputs.len() == 16 {
                break;
            }
        }
        if inputs.is_empty() {
            return;
        }
        let Ok(space) = rustix::fs::statvfs(path) else {
            return;
        };
        if space.f_bavail.saturating_mul(space.f_frsize) < MAX_JSON {
            return;
        }
        if let Some(position) = cut(db)
            && let Err(error) = write(path, position, inputs)
        {
            crate::log!(warning, "could not save timing inputs: {error}");
        }
    }

    pub(crate) fn restore(db: &Connection, path: &Path) -> Self {
        Self::load(db, &with_suffix(path, SUFFIX)).unwrap_or_default()
    }

    fn load(db: &Connection, path: &Path) -> Option<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(
                (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
            )
            .open(path)
            .ok()?;
        std::fs::remove_file(path).ok()?;
        let mut decoded = zstd::Decoder::new(file).ok()?.take(MAX_JSON);
        // Read to EOF, including the frame checksum. A size limit masquerades
        // as EOF, so reject a frame reaching that boundary too.
        let (position, inputs): (Cut, Vec<(i64, i64, ReplayData)>) =
            serde_json::from_reader(std::io::BufReader::new(&mut decoded)).ok()?;
        if decoded.limit() == 0 {
            return None;
        }
        if position != cut(db)? {
            return None;
        }
        let mut ends = Self::default();
        for (pk, commit, mut timing) in inputs {
            if current(db, pk, commit) {
                timing.restored();
                // Reuse the same input-only state as a rejected publication.
                // Neither a previous answer nor a process bound crosses restart.
                let id = ends.put(pk, Vec::new(), timing, None, None, Key::start());
                ends.retry(pk, id, commit, 0, false);
            }
        }
        Some(ends)
    }
}

fn write(path: &Path, position: Cut, inputs: Vec<(i64, i64, &ReplayData)>) -> Result<()> {
    // Only the writer touches this file. A stop interrupted before finish
    // leaves one incomplete frame for the next writer to discard.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(with_suffix(path, SUFFIX))?;
    let mut encoder = zstd::Encoder::new(file, 1)?;
    encoder.include_checksum(true)?;
    {
        let mut out = BufWriter::new(&mut encoder);
        serde_json::to_writer(&mut out, &(position, inputs))?;
        out.flush()?;
    }
    encoder.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests;
