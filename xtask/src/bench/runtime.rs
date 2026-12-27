//! Keep raw status (which also contains personal data) out of benchmark files.
use super::{Path, Value, fs, json};
use std::io::Write;

fn trace(flight: &Value) -> Result<Value, String> {
    let samples = flight["samples"]
        .as_array()
        .ok_or("missing flight samples")?;
    let mut events = Vec::new();
    for s in samples {
        let id = s["id"].as_u64().ok_or("missing sample id")?;
        let wall = s["wall_us"].as_u64().ok_or("missing wall time")?;
        let cpu = s["cpu_us"].as_u64();
        // One lane per request: synchronous spans from different threads can overlap.
        let start = s["start_us"].as_u64().ok_or("missing start")?;
        events.push(json!({"ph":"X","pid":1,"tid":id,"ts":start,
            "dur":wall,"name":s["operation"].as_str().ok_or("missing operation")?,
            "cat":"request","args":{"id":id,"outcome":s["outcome"].as_str(),
                "cpu_us":cpu,"off_cpu_us":cpu.map(|n|wall.saturating_sub(n)),
                "sqlite_steps":s["sqlite_steps"].as_u64(),"busy_us":s["busy_us"].as_u64(),
                "stages_us":s["stages_us"].as_object().map(|m|m.iter().filter_map(|(k,v)|Some((k,v.as_u64()?))).collect::<std::collections::BTreeMap<_,_>>())}}));
        for phase in s["intervals_us"].as_array().into_iter().flatten() {
            let name = phase[0].as_str().ok_or("missing phase")?;
            let from = phase[1].as_u64().ok_or("missing phase start")?;
            let to = phase[2].as_u64().ok_or("missing phase end")?;
            if from > to || to > wall {
                return Err("phase outside request".into());
            }
            events.push(json!({"ph":"X","pid":1,"tid":id,"ts":start.checked_add(from).ok_or("invalid start")?,
                "dur":to-from,"name":name,"cat":"stage","args":{"id":id}}));
        }
    }
    Ok(json!({"traceEvents":events}))
}

fn write(out: &Path, name: &str, value: &Value) -> Result<(), String> {
    let file = fs::File::create_new(out.join(name)).map_err(|e| e.to_string())?;
    serde_json::to_writer(file, value).map_err(|e| e.to_string())
}

pub(super) fn flight(out: &Path) -> Result<(), String> {
    let status: Value =
        serde_json::from_reader(std::io::stdin().lock()).map_err(|e| e.to_string())?;
    capture(out, recording(&status)?)
}

fn recording(status: &Value) -> Result<&Value, String> {
    let value = status.get("value").filter(|v| v.is_object()).ok_or(
        "no status reply to export. Run `polylogue status --details --json` and check its outcome",
    )?;
    let flight = value.get("flight").filter(|v|v.is_object()).ok_or(
        "no flight recorder in this reply. Run `polylogue status --details --json`. If flight is absent there, the running daemon may predate recording")?;
    if flight["samples"].as_array().is_some_and(Vec::is_empty) {
        return Err("the recorder has no samples yet. After more requests, retry `polylogue status --details --json | cargo xtask bench flight --out DIR`".into());
    }
    Ok(flight)
}

pub(super) fn regression(report: &Value) -> bool {
    report["paired"] == true
        && report["figures"].as_array().is_some_and(|rows| {
            rows.iter().any(|row| {
                row["verdict"] == "B higher"
                    && row["coverage"].as_f64().is_some_and(|v| v >= 0.95)
                    && (row["kind"] == "time"
                        || matches!(
                            row["figure"].as_str(),
                            Some(
                                "read_bytes"
                                    | "written_bytes"
                                    | "memory_peak_bytes"
                                    | "cpu_seconds"
                                    | "instructions"
                            )
                        ))
            })
        })
}

pub(super) fn capture(out: &Path, f: &Value) -> Result<(), String> {
    let result = trace(f)?;
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    write(out, "perfetto.json", &result)?;
    write(out, "latency.json", &f["latency"])
}

const TAIL: &str = include_str!("../../../crates/store/src/read/notices/firings.sql");
const PATHS: &str = include_str!("../../../crates/store/src/writer/capture/paths.sql");
const HISTORY: &str = "SELECT notice FROM authored.delivery WHERE notice IS NOT NULL";

fn workloads(n: i64) -> rusqlite::Result<Vec<(&'static str, u64, String)>> {
    use rusqlite::{Connection, StatementStatus};
    let conn = Connection::open_in_memory()?;
    conn.execute_batch(
        "ATTACH ':memory:' AS authored;
        CREATE TABLE authored.delivery(commit_number INTEGER NOT NULL,notice BLOB,body BLOB);
        CREATE INDEX authored.delivery_commit_number ON delivery(commit_number);",
    )?;
    conn.execute("WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<?1)
        INSERT INTO authored.delivery SELECT i, CASE WHEN i=?1 THEN X'01' END, zeroblob(128) FROM seq",[n])?;
    let mut result = Vec::new();
    for (family, sql) in [("notice.history", HISTORY), ("notice.append", TAIL)] {
        let plan = conn.query_row(
            &format!("EXPLAIN QUERY PLAN {sql}"),
            rusqlite::params_from_iter((sql == TAIL).then_some(n - 1)),
            |r| r.get::<_, String>(3),
        )?;
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query(rusqlite::params_from_iter((sql == TAIL).then_some(n - 1)))?;
        assert_eq!(rows.next()?.unwrap().get::<_, Vec<u8>>(0)?, [1]);
        assert!(rows.next()?.is_none());
        drop(rows);
        result.push((
            family,
            stmt.get_status(StatementStatus::VmStep) as u64,
            plan,
        ));
    }
    conn.execute_batch(
        "ATTACH ':memory:' AS inputs;
         CREATE TABLE inputs.input(id TEXT PRIMARY KEY,origin TEXT);
         CREATE TABLE inputs.observation(id TEXT PRIMARY KEY,input TEXT,seen_at INTEGER,
            commit_number INTEGER,path_bytes BLOB) WITHOUT ROWID;
         CREATE INDEX inputs.observation_input ON observation(input,seen_at);
         CREATE INDEX inputs.observation_commit_number ON observation(commit_number);
         INSERT INTO inputs.input VALUES ('a','side'), ('b','other');",
    )?;
    conn.execute(
        "INSERT INTO inputs.observation
        SELECT printf('%016x-00',commit_number),'a',commit_number,commit_number,X'00'
        FROM authored.delivery",
        [],
    )?;
    conn.execute(
        "INSERT INTO inputs.observation VALUES
        (printf('%016x-01',?1),'a',-1,?1,X'01'),(printf('%016x-02',?1),'b',0,?1,X'02'),
        (printf('%016x-00',?1+1),'a',?1+1,?1+1,X'03')",
        [n],
    )?;
    let origins = r#"["side"]"#;
    let plan = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {PATHS}"))?
        .query_map(rusqlite::params![n - 1, n, n, origins], |r| {
            r.get::<_, String>(3)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?
        .join("\n");
    let mut stmt = conn.prepare(PATHS)?;
    let mut rows = stmt.query(rusqlite::params![n - 1, n, n, origins])?;
    assert_eq!(rows.next()?.unwrap().get::<_, Vec<u8>>(2)?, [1]);
    assert!(rows.next()?.is_none());
    drop(rows);
    result.push((
        "observation.latest",
        stmt.get_status(StatementStatus::VmStep) as u64,
        plan.clone(),
    ));
    let previous = stmt.get_status(StatementStatus::VmStep);
    // Replaying the same window under a later cut must not restore an old path.
    assert!(!stmt.exists(rusqlite::params![n - 1, n, n + 1, origins])?);
    result.push((
        "observation.superseded",
        (stmt.get_status(StatementStatus::VmStep) - previous) as u64,
        plan,
    ));
    // A later commit remains authoritative if the clock went backwards.
    conn.execute(
        "UPDATE inputs.observation SET seen_at=-5 WHERE commit_number=?1",
        [n + 1],
    )?;
    assert!(!stmt.exists(rusqlite::params![n - 1, n, n + 1, origins])?);
    Ok(result)
}

pub(super) fn scale(out: &Path) -> Result<(), String> {
    let head = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| e.to_string())?;
    if !head.status.success() {
        return Err("cannot identify benchmark revision".into());
    }
    let revision = String::from_utf8_lossy(&head.stdout);
    let timestamp = super::synth::timestamp(super::unix_now() as i64 * 1000);
    let run = super::run_id("scale");
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut data =
        fs::File::create_new(out.join("observations.jsonl")).map_err(|e| e.to_string())?;
    let mut plans = Vec::new();
    let mut base = std::collections::BTreeMap::new();
    let mut regressed = false;
    for n in [256, 1024, 4096, 16384] {
        for (family, value, plan) in workloads(n).map_err(|e| e.to_string())? {
            let observation = json!({"project":"polylogue","revision":revision.trim(),"timestamp":timestamp,"run_id":run,
                "family":family,"input":n.to_string(),"cache":"memory","metric":"vm_steps","unit":"steps","value":value});
            writeln!(data, "{observation}").map_err(|e| e.to_string())?;
            plans.push(json!({"family":family,"rows":n,"plan":plan,"steps":value}));
            if family != "notice.history" && value > 2 * *base.entry(family).or_insert(value) {
                regressed = true;
            }
        }
    }
    write(out, "plans.json", &json!(plans))?;
    if regressed {
        return Err("one-commit read grew over 2x with history; see plans.json".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
