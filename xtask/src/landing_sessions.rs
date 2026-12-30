//! Read the queue's receipt where devkit wrote it, then ask Polylogue for
//! the calls that observed each source commit. Neither store owns the other.
use rusqlite::{Connection, OpenFlags};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::process::Command;

fn object(id: &str) -> bool {
    id.len() == 40 && id.bytes().all(|c| c.is_ascii_hexdigit())
}

fn receipt(db: &Connection, repo: &str, commit: &str) -> Result<Value, String> {
    if !object(commit) {
        return Err("give the full published commit ID".into());
    }
    let mut statement = db
        .prepare(
            "SELECT id, branch, number, intent, observation FROM landings
         WHERE repo=?1 AND sha=?2 AND outcome='merged'",
        )
        .map_err(|e| e.to_string())?;
    let mut rows = statement
        .query_map([repo, commit], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, u64>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
            ))
        })
        .map_err(|e| e.to_string())?;
    let (id, branch, number, intent, observed) = rows
        .next()
        .ok_or("no merged receipt for that repository and commit")?
        .map_err(|e| e.to_string())?;
    if rows.next().is_some() {
        return Err("multiple merged receipts for that repository and commit".into());
    }
    let intent: Value = serde_json::from_str(&intent).map_err(|e| e.to_string())?;
    let observed: Value = serde_json::from_str(&observed).map_err(|e| e.to_string())?;
    let scope = &intent["scope"];
    let position = scope["position"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("missing pull request position")?;
    let member = &scope["order"][position];
    let sources = intent["sources"]
        .as_array()
        .ok_or("missing source commits")?;
    let mut ids = BTreeSet::new();
    if member["number"] != number
        || member["head"] != scope["head"]
        || scope["repo"] != repo
        || scope["branch"] != branch
        || scope["number"] != number
        || observed["sha"] != commit
        || observed["parents"].as_array().map(Vec::len) != Some(1)
        || observed["parents"][0]["sha"] != scope["parent"]
        || observed["tree"] != scope["tree"]
        || !scope["parent"].as_str().is_some_and(object)
        || !scope["tree"].as_str().is_some_and(object)
        || sources.last().is_none_or(|s| s["sha"] != scope["head"])
        || !sources.iter().all(|s| {
            s["sha"]
                .as_str()
                .is_some_and(|id| object(id) && ids.insert(id))
        })
    {
        return Err("landing receipt has inconsistent scope, result or sources".into());
    }
    let mut result = json!({
        "receipt": id, "repo": repo, "branch": branch, "number": number, "commit": commit,
        "check_job": intent["job"],
        "sources": sources.iter().map(|s| json!({"sha":s["sha"]})).collect::<Vec<_>>(),
    });
    // Older receipts did not say. An explicit null means outside AgentCTL.
    if let Some(job) = intent.get("controller_job") {
        result["controller_job"] = job.clone();
    }
    Ok(result)
}

/// A prefix in a commit message or Git's printed output is insufficient.
/// Require a whole ID in the HEAD-log entries of the matching call.
fn calls(sha: &str, mut ask: impl FnMut(&Value) -> Result<Value, String>) -> Result<Value, String> {
    let mut req = json!({"request_id":format!("landing-{sha}"),"operation":"rows","arguments":{
        "selection":format!("tool_calls where head_commit:{sha}"),
        "fields":["id","session","head_commits","head_attribution"]
    }});
    let mut found = Vec::new();
    let mut pages = BTreeSet::new();
    loop {
        let reply = ask(&req)?;
        let rows = &reply["value"]["reply"];
        if !matches!(reply["outcome"].as_str(), Some("ok" | "empty"))
            || !rows["incomplete"].as_array().is_some_and(Vec::is_empty)
        {
            let reason = reply["error"]["code"]
                .as_str()
                .or_else(|| reply["missing"][0]["kind"].as_str())
                .or_else(|| rows["incomplete"][0].as_str())
                .or_else(|| rows["incomplete"][0]["kind"].as_str())
                .or_else(|| match reply["outcome"].as_str() {
                    Some("ok" | "empty") | None => None,
                    other => other,
                })
                .unwrap_or("invalid completeness evidence");
            return Err(format!("no complete tool-call answer for {sha}: {reason}"));
        }
        for row in rows["rows"].as_array().ok_or("missing tool-call rows")? {
            if !row["head_commits"]
                .as_str()
                .is_some_and(|ids| ids.split_ascii_whitespace().any(|id| id == sha))
                || !row["session"].is_string()
                || !row["id"].is_string()
                || !matches!(
                    row["head_attribution"].as_str(),
                    Some("reported" | "during" | "overlapped")
                )
            {
                return Err(format!("inconsistent HEAD evidence for {sha}"));
            }
            found.push(json!({"session":row["session"],"call":row["id"],"head_attribution":row["head_attribution"]}));
        }
        match rows.get("next").ok_or("missing tool-call continuation")? {
            Value::Null => break,
            Value::String(cursor) if !cursor.is_empty() && pages.insert(cursor.clone()) => {
                req["cursor"] = json!(cursor)
            }
            _ => return Err("invalid tool-call continuation".into()),
        }
    }
    Ok(json!(found))
}

pub fn run(repo: &str, commit: &str) -> Result<(), String> {
    let db = Connection::open_with_flags(
        devkit::history::Store::path(),
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .map_err(|e| format!("reading devkit history: {e}"))?;
    let mut landing = receipt(&db, repo, &commit.to_ascii_lowercase())?;
    drop(db);
    for source in landing["sources"].as_array_mut().unwrap() {
        let sha = source["sha"].as_str().unwrap();
        source["observations"] = calls(sha, |request| {
            let output = Command::new("polylogue")
                .args(["--read-only", "--json", "--request", &request.to_string()])
                .output()
                .map_err(|e| format!("running polylogue: {e}"))?;
            serde_json::from_slice(&output.stdout)
                .map_err(|e| format!("polylogue {}: {e}", output.status))
        })?;
    }
    println!("{landing:#}");
    Ok(())
}

#[cfg(test)]
mod tests;
