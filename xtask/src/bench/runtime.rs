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
        // Stage totals are not a timeline. Do not invent phase start times.
        events.push(json!({"ph":"X","pid":1,"tid":id,"ts":s["start_us"].as_u64().ok_or("missing start")?,
            "dur":wall,"name":s["operation"].as_str().ok_or("missing operation")?,
            "cat":"request","args":{"id":id,"outcome":s["outcome"].as_str(),
                "cpu_us":cpu,"off_cpu_us":cpu.map(|n|wall.saturating_sub(n)),
                "sqlite_steps":s["sqlite_steps"].as_u64(),"busy_us":s["busy_us"].as_u64(),
                "stages_us":s["stages_us"].as_object().map(|m|m.iter().filter_map(|(k,v)|Some((k,v.as_u64()?))).collect::<std::collections::BTreeMap<_,_>>())}}));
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
    capture(out, &status["value"]["flight"])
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
    let mut base = None;
    let mut regressed = false;
    for n in [256, 1024, 4096, 16384] {
        for (family, value, plan) in workloads(n).map_err(|e| e.to_string())? {
            let observation = json!({"project":"polylogue","revision":revision.trim(),"timestamp":timestamp,"run_id":run,
                "family":family,"input":n.to_string(),"cache":"memory","metric":"vm_steps","unit":"steps","value":value});
            writeln!(data, "{observation}").map_err(|e| e.to_string())?;
            plans.push(json!({"family":family,"rows":n,"plan":plan,"steps":value}));
            if family == "notice.append" && value > 2 * *base.get_or_insert(value) {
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
