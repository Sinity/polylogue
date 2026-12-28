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
    write(out, "latency.json", &f["latency"])?;
    if f["captures"].as_array().is_some_and(|c| !c.is_empty()) {
        write(out, "captures.json", &captures(&f["captures"])?)?;
    }
    Ok(())
}

/// The captures by known field, so that a daemon that says more, such as a
/// later one, adds nothing unchecked. Their SQL is normalized once more:
/// text that still changes was not free of literals.
fn captures(captures: &Value) -> Result<Value, String> {
    let rows = captures.as_array().into_iter().flatten().map(|capture| {
        let statements = capture["statements"].as_array().into_iter().flatten();
        let statements = statements
            .map(|row| {
                let sql = row["sql"]
                    .as_str()
                    .ok_or("a captured statement without SQL")?;
                if polylogue_model::sql_text::normalized(sql) != sql {
                    return Err("a captured statement still holds a literal");
                }
                Ok(json!({"sql": sql, "runs": row["runs"].as_u64(),
                    "steps": row["steps"].as_u64(), "scan_steps": row["scan_steps"].as_u64(),
                    "sorts": row["sorts"].as_u64(), "elapsed_us": row["elapsed_us"].as_u64()}))
            })
            .collect::<Result<Vec<_>, &str>>()?;
        let sample = &capture["sample"];
        Ok(
            json!({"id": sample["id"].as_u64(), "trigger": capture["trigger"].as_u64(),
            "operation": sample["operation"].as_str(), "channel": sample["channel"].as_str(),
            "outcome": sample["outcome"].as_str(), "wall_us": sample["wall_us"].as_u64(),
            "cpu_us": sample["cpu_us"].as_u64(), "statements": statements,
            "statements_left_out": capture["statements_left_out"].as_u64()}),
        )
    });
    rows.collect::<Result<Vec<_>, String>>().map(Value::from)
}

const TAIL: &str = include_str!("../../../crates/store/src/read/notices/firings.sql");
const PATHS: &str = include_str!("../../../crates/store/src/writer/capture/paths.sql");
const HISTORY: &str = "SELECT notice FROM authored.delivery WHERE notice IS NOT NULL";

/// A new archive database with the tables this checkout's program makes: every
/// numbered step of its folder, in order.
fn archive_file(
    dir: &Path,
    name: &str,
) -> Result<rusqlite::Connection, Box<dyn std::error::Error>> {
    let conn = rusqlite::Connection::open(dir.join(format!("{name}.db")))?;
    conn.execute_batch("PRAGMA synchronous=OFF")?;
    if name == "authored" {
        // Its steps look up entries.
        let inputs = dir.join("inputs.db");
        conn.execute("ATTACH ?1 AS inputs", [inputs.to_string_lossy()])?;
    }
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/store/src/schema");
    let mut steps = fs::read_dir(folder.join(name))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    steps.retain(|path| path.extension().is_some_and(|kind| kind == "sql"));
    steps.sort();
    for step in steps {
        conn.execute_batch(&fs::read_to_string(step)?)?;
    }
    Ok(conn)
}

/// The path [`PATHS`] answers for the commits after `from` up to `to`, the
/// steps it took and its plan.
fn last_path(
    conn: &rusqlite::Connection,
    from: i64,
    to: i64,
) -> rusqlite::Result<(Vec<Vec<u8>>, u64, String)> {
    let origins = r#"["side"]"#;
    let plan = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {PATHS}"))?
        .query_map(rusqlite::params![from, to, origins], |r| {
            r.get::<_, String>(3)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?
        .join("\n");
    let mut stmt = conn.prepare(PATHS)?;
    let paths = stmt
        .query_map(rusqlite::params![from, to, origins], |r| r.get(2))?
        .collect::<rusqlite::Result<_>>()?;
    let steps = stmt.get_status(rusqlite::StatementStatus::VmStep);
    Ok((paths, steps as u64, plan))
}

type Workloads = Vec<(&'static str, u64, String)>;

fn workloads(n: i64) -> Result<Workloads, Box<dyn std::error::Error>> {
    use rusqlite::{Connection, StatementStatus};
    let dir = tempfile::tempdir()?;
    // Input `a` is rewritten once in each of n commits. In the last it is also
    // found at another path, and `b`, of another origin, is found once.
    let inputs = archive_file(dir.path(), "inputs")?;
    inputs.execute_batch(
        "INSERT INTO recorder(pk, id, sequence) VALUES (1, 'synthetic', 0);
         INSERT INTO input(id, origin) VALUES ('a','side'), ('b','other');",
    )?;
    inputs.execute(
        "WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<?1)
         INSERT INTO revision(input, number, kind, chain, length, seen_at, recorder, sequence,
             commit_number)
         SELECT 'a', i*1000, CASE i WHEN 1 THEN 'first' ELSE 'rewritten' END, i*1000, 1, i, 1, i, i
         FROM seq",
        [n],
    )?;
    let observe = "INSERT INTO observation(id, number, recorder, sequence, input, machine, kind,
        revision, length, seen_at, commit_number, path_bytes) ";
    inputs.execute(
        &format!(
            "{observe} SELECT printf('%016x-%s', number, input), number, recorder, sequence, input,
                'm', kind, number, length, seen_at, commit_number, X'00' FROM revision"
        ),
        [],
    )?;
    let found = |input: &str, number: i64, sequence: i64, seen: i64, commit: i64, path: u8| {
        inputs.execute(
            &format!(
                "{observe} VALUES (printf('%016x-%s', ?2, ?1), ?2, 1, ?3, ?1, 'm', 'back',
                    NULL, 1, ?4, ?5, ?6)"
            ),
            rusqlite::params![input, number, sequence, seen, commit, [path]],
        )
    };
    found("a", n * 1000 + 1, n + 1, n, n, 1)?;
    found("b", n * 1000, n + 2, n, n, 2)?;
    let authored = archive_file(dir.path(), "authored")?;
    authored.execute(
        "WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<?1)
         INSERT INTO delivery(id, recipient_kind, sender, event, at, content_hash, bytes, body,
             refs_json, notice, commit_number)
         SELECT printf('%016x', i), 'operator', 'notice', 'synthetic', i, X'00', 128,
             zeroblob(128), '[]', CASE WHEN i=?1 THEN X'01' END, i FROM seq",
        [n],
    )?;
    drop(authored);

    let conn = Connection::open_in_memory()?;
    for name in ["inputs", "authored"] {
        let path = dir.path().join(format!("{name}.db"));
        conn.execute(&format!("ATTACH ?1 AS {name}"), [path.to_string_lossy()])?;
    }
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
    let mut measure = |family, from, to, path: u8| -> rusqlite::Result<()> {
        let (paths, steps, plan) = last_path(&conn, from, to)?;
        assert_eq!(paths, [vec![path]], "{family}");
        result.push((family, steps, plan));
        Ok(())
    };
    measure("observation.latest", n - 1, n, 1)?;
    // Reading the same commits after a later one must not restore an old path,
    // also when the clock went backwards.
    found("a", (n + 1) * 1000, n + 3, -5, n + 1, 3)?;
    measure("observation.superseded", n - 1, n, 3)?;
    // An append found where the input was is a revision alone.
    inputs.execute(
        "INSERT INTO revision(input, number, kind, chain, length, seen_at, recorder, sequence,
             commit_number)
         VALUES ('a', ?1*1000, 'appended', (?1-2)*1000, 2, ?1, 1, ?1+2, ?1)",
        [n + 2],
    )?;
    measure("observation.append", n + 1, n + 2, 3)?;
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
