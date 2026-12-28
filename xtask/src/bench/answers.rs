//! What a finished run's archive holds, as one line per session, so runs of
//! any workload can be asked for the same answers: read from nothing, in
//! appends, or built again from the stored originals.
//!
//! A session's line is a digest of its messages, blocks, calls, events and
//! links in an order that no arrival decides. Row numbers, clocks and store
//! positions are left out. It is written beside the results file.
use super::results::BenchResults;
use rusqlite::{Connection, OpenFlags, types::ValueRef};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

/// The facts of one session (`?1` its row, `?2` its ID).
const FACTS: &[&str] = &[
    "SELECT origin, kind, has_transcript, title, cwd FROM session WHERE pk = ?1 AND id = ?2",
    "SELECT m.id, m.role, m.written_by, m.model, m.at, m.parent_id, m.duplicate_of,
         m.input_tokens, m.output_tokens, b.position, b.kind, t.hash, b.blob_hash,
         b.call_id, b.data_length, b.size
     FROM message m LEFT JOIN block b ON b.message_pk = m.pk LEFT JOIN text t ON t.id = b.text_id
     WHERE m.session_pk = ?1 AND ?2 = ?2 ORDER BY m.id, b.position, b.source_position",
    "SELECT call_id, at, tool, action, command, path, outcome, exit_code FROM tool_call
     WHERE session_pk = ?1 AND ?2 = ?2 ORDER BY 1, 2, 3, 4, 5, 6, 7, 8",
    "SELECT id, kind, at, after_message_id FROM event
     WHERE session_pk = ?1 AND ?2 = ?2 ORDER BY id",
    "SELECT DISTINCT parent_id, kind, reason, copies_prefix, branch_point FROM session_link
     WHERE child_id = ?2 AND ?1 = ?1 ORDER BY 1, 2, 3, 4, 5",
];

/// Writes the sessions of the closed `index` to `file` and returns what the
/// results file says of them.
pub fn write(index: &Path, file: &Path) -> Result<Value, String> {
    let failed = |e: rusqlite::Error| format!("reading {}: {e}", index.display());
    let conn =
        Connection::open_with_flags(index, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(failed)?;
    let sessions: Vec<(i64, String)> = conn
        .prepare("SELECT pk, id FROM session ORDER BY id")
        .and_then(|mut rows| {
            rows.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect()
        })
        .map_err(failed)?;
    let mut facts = FACTS
        .iter()
        .map(|sql| conn.prepare(sql))
        .collect::<Result<Vec<_>, _>>()
        .map_err(failed)?;
    let mut text = Vec::new();
    for (pk, id) in &sessions {
        let mut digest = blake3::Hasher::new();
        for (part, facts) in facts.iter_mut().enumerate() {
            let columns = facts.column_count();
            let mut rows = facts.query((pk, id)).map_err(failed)?;
            while let Some(row) = rows.next().map_err(failed)? {
                digest.update(&[part as u8]);
                for column in 0..columns {
                    let (kind, bytes) = match row.get_ref(column).map_err(failed)? {
                        ValueRef::Null => (0, Vec::new()),
                        ValueRef::Integer(n) => (1, n.to_le_bytes().to_vec()),
                        ValueRef::Real(n) => (2, n.to_le_bytes().to_vec()),
                        ValueRef::Text(bytes) => (3, bytes.to_vec()),
                        ValueRef::Blob(bytes) => (4, bytes.to_vec()),
                    };
                    digest.update(&[kind]);
                    digest.update(&(bytes.len() as u64).to_le_bytes());
                    digest.update(&bytes);
                }
            }
        }
        writeln!(text, "{}\t{id}", digest.finalize().to_hex()).map_err(|e| e.to_string())?;
    }
    fs::write(file, &text).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(json!({
        "sessions": sessions.len(),
        "blake3": blake3::hash(&text).to_hex().as_str(),
        "file": file,
    }))
}

fn sessions(run: &BenchResults) -> Result<BTreeMap<String, String>, String> {
    let file = run.answers["file"]
        .as_str()
        .ok_or_else(|| format!("{} records no answers", run.path.display()))?;
    let text = fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    if run.answers["blake3"] != blake3::hash(&text).to_hex().as_str() {
        return Err(format!("{file} is not what its run wrote"));
    }
    let text = String::from_utf8(text).map_err(|e| format!("{file}: {e}"))?;
    let sessions: BTreeMap<_, _> = text
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(digest, id)| (id.to_owned(), digest.to_owned()))
        .collect();
    if sessions.is_empty() {
        return Err(format!("{} holds no session", run.path.display()));
    }
    Ok(sessions)
}

/// Fails unless every run is complete and holds the same sessions with the
/// same content, naming the first that differ.
pub fn same(runs: &[BenchResults]) -> Result<Value, String> {
    let [first, others @ ..] = runs else {
        return Err("no runs to compare".into());
    };
    if others.is_empty() {
        return Err("one run has nothing to agree with".into());
    }
    if let Some(run) = runs.iter().find(|run| run.outcome != "completed") {
        return Err(format!("{} ended with {}", run.path.display(), run.outcome));
    }
    let expected = sessions(first)?;
    for run in others {
        let found = sessions(run)?;
        let mut differ: Vec<String> = Vec::new();
        for id in expected.keys().chain(found.keys()) {
            let what = match (expected.get(id), found.get(id)) {
                (Some(a), Some(b)) if a == b => continue,
                (Some(_), Some(_)) => "differs",
                (Some(_), None) => "is missing",
                (None, _) => "is only here",
            };
            let line = format!("{id} {what}");
            if !differ.contains(&line) {
                differ.push(line);
            }
            if differ.len() == 5 {
                break;
            }
        }
        if !differ.is_empty() {
            return Err(format!(
                "{} does not hold what {} holds: {}",
                run.path.display(),
                first.path.display(),
                differ.join(", ")
            ));
        }
    }
    Ok(json!({
        "same_answers": true,
        "sessions": expected.len(),
        "runs": runs.iter().map(|run| json!({"workload": run.workload, "file": run.path}))
            .collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests;
