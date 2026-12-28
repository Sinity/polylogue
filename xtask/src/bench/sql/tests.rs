use super::*;
use rusqlite::StatementStatus;

const BY_STEPS: Order = Order {
    by: Cost::VmSteps,
    top: 20,
};

#[test]
fn statements_that_differ_only_in_values_are_one() {
    for (sql, expected) in [
        (
            "SELECT a.k, \"odd name\" FROM a\n  WHERE v = 'it''s' -- why\n AND n>=1.5e-3",
            "SELECT a.k, \"odd name\" FROM a WHERE v=? AND n>=?",
        ),
        (
            "select x'00ff', col1 /* 'one' */ from t2 where k in (?1,?2, 3) and h=0x1e-1",
            "select ?, col1 from t2 where k in(?) and h=?-?",
        ),
        (
            "INSERT INTO t(a,b) VALUES (:a,@b),(?,$c),(1,NULL)",
            "INSERT INTO t(a, b) VALUES(?),(?, NULL)",
        ),
        ("SELECT * FROM t LIMIT 10", "SELECT* FROM t LIMIT ?"),
        // Text SQLite would refuse ends with it.
        ("SELECT 'zażółć", "SELECT ?"),
    ] {
        assert_eq!(normalized(sql), expected, "{sql}");
        assert_eq!(normalized(&normalized(sql)), expected, "twice: {sql}");
    }
}

const LOOKUP: &str = "SELECT v FROM entry WHERE owner = ?1 AND v <> 'secret-in-sql'";
const SCAN: &str = "SELECT sum(length(v)) FROM entry";

/// A results file as a workload writes it, from statements SQLite really
/// ran on a table of 2,000 rows: a scan that costs the most of all, the
/// same in every run, and 40 lookups of an owner.
fn measured(dir: &Path, run: &str, indexed: bool) -> PathBuf {
    let index = dir.join(format!("{run}.db"));
    let conn = Connection::open(&index).unwrap();
    conn.execute_batch(
        "CREATE TABLE entry(k INTEGER PRIMARY KEY, owner INTEGER NOT NULL, v TEXT);
         WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<2000)
         INSERT INTO entry SELECT i, i%500, 'text' FROM n;",
    )
    .unwrap();
    if indexed {
        conn.execute_batch("CREATE INDEX entry_owner ON entry(owner)")
            .unwrap();
    }
    let cost = |sql: &str, times: i64, operation: &str| {
        let mut statement = conn.prepare(sql).unwrap();
        let mut returned = 0;
        for n in 0..times {
            let values: &[i64] = if sql == LOOKUP { &[n] } else { &[] };
            let mut rows = statement.query(rusqlite::params_from_iter(values)).unwrap();
            while rows.next().unwrap().is_some() {
                returned += 1;
            }
        }
        let plan: Vec<String> = conn
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .unwrap()
            .query_map(
                rusqlite::params_from_iter((sql == LOOKUP).then_some(1)),
                |row| row.get(3),
            )
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        json!({
            "sql": sql, "operation": operation, "call_site": "polylogue_store::writer::example",
            "executions": times, "rows_returned": returned, "rows_changed": 0,
            "vm_steps": statement.get_status(StatementStatus::VmStep),
            "full_scan_steps": statement.get_status(StatementStatus::FullscanStep),
            "sorts": 0, "automatic_index_rows": 0, "pages_read": 0, "elapsed_us": 5,
            "plan": plan, "plan_error": null,
        })
    };
    let statements = [
        cost(SCAN, 400, "writing / summarizing"),
        cost(LOOKUP, 40, "writing"),
        cost(LOOKUP, 1, "opening"),
    ];
    let steps: u64 = statements
        .iter()
        .map(|row| row["vm_steps"].as_u64().unwrap())
        .sum();
    let profile = json!({"vm_steps": steps, "statements": statements});
    let results = super::super::results::Results {
        workload: "cold",
        run: run.into(),
        binary: json!({"path": "/private/build/polylogue", "blake3": "b", "version": "1"}),
        sample: json!({"name": "private-sample", "manifest_hash": "h"}),
        conditions: json!({"index_root": "/private/index", "writer_profile": true}),
        outcome: "completed".into(),
        quiet: Some(false),
        figures: super::super::results::Figures::default(),
        detail: json!({
            "run_directory": "/private/run",
            "sql": costs(&profile, &index).unwrap(),
        }),
    };
    results.write(&dir.join("results")).unwrap()
}

/// The control: with an index gone, the statement that used it leads the
/// difference, though another costs more in both runs.
#[test]
fn a_dropped_index_leads_the_difference() {
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("history");
    let results = [
        measured(dir.path(), "cold-1", true),
        measured(dir.path(), "cold-2", false),
    ];
    keep(&history, &results).unwrap();
    let [with, without] =
        ["cold-1.json", "cold-2.json"].map(|name| read(&history.join(name)).unwrap());

    let report = diff(&with, &without, &BY_STEPS).unwrap();
    let more = report["more"]["statements"].as_array().unwrap();
    assert_eq!(more.len(), 2, "{report:#}");
    assert_eq!(more[0]["sql"], normalized(LOOKUP));
    assert_eq!(more[0]["operation"], "writing");
    assert_eq!(more[1]["operation"], "opening");
    let plan = |side: &str| more[0]["plans"][side][0][0].as_str().unwrap().to_owned();
    assert!(plan("before").contains("USING INDEX entry_owner"));
    assert!(plan("after").starts_with("SCAN"));
    // Each owner has four of the 2,000 rows, however they are found.
    for side in ["before", "after"] {
        assert_eq!(more[0][side]["rows_returned"], 160);
        assert_eq!(more[0][side]["executions"], 40);
    }
    assert_eq!(more[0]["after"]["full_scan_steps"], 40 * 1_999);
    assert_eq!(report["less"]["statements"], json!([]));
    let schema = report["schema"].as_object().unwrap();
    assert_eq!(schema.keys().collect::<Vec<_>>(), ["entry_owner"]);
    assert_eq!(report["rows"], json!({}));

    // The scan costs the most in both, so it leads the list of the history.
    let runs = vec![without.clone(), with.clone()];
    let listed = list(runs, None, &BY_STEPS).unwrap();
    let names: Vec<_> = listed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| &r["run"])
        .collect();
    assert_eq!(names, ["cold-1", "cold-2"]);
    assert_eq!(listed["statements"][0]["sql"], normalized(SCAN));
    let costs = listed["statements"][0]["costs"].as_array().unwrap();
    assert_eq!(costs[0], costs[1]);

    // And the other way round, the index is what costs less.
    let back = diff(&without, &with, &Order { top: 1, ..BY_STEPS }).unwrap();
    assert_eq!(back["more"]["statements"], json!([]));
    assert_eq!(back["less"]["statements"][0]["sql"], normalized(LOOKUP));
    assert_eq!(back["less"]["not_shown"], 1);
}

#[test]
fn a_history_keeps_no_value_or_path_and_no_run_twice() {
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("history");
    let results = measured(dir.path(), "cold-1", true);
    keep(&history, std::slice::from_ref(&results)).unwrap();
    let text = fs::read_to_string(history.join("cold-1.json")).unwrap();
    for private in ["/private", "private-sample", "secret-in-sql"] {
        assert!(fs::read_to_string(&results).unwrap().contains("/private"));
        assert!(!text.contains(private), "{private} was kept");
    }
    let run = read(&history.join("cold-1.json")).unwrap();
    assert_eq!(run["rows"], json!({"entry": 2_000}));
    assert!(keep(&history, &[results]).is_err());
}

#[test]
fn runs_that_did_other_work_are_not_compared() {
    let dir = tempfile::tempdir().unwrap();
    let results = measured(dir.path(), "cold-1", true);
    let run = json_file(&results).unwrap();
    let one = kept(&run).unwrap();
    let mut other = run.clone();
    other["sample"]["manifest_hash"] = json!("another");
    let other = kept(&other).unwrap();
    let refused = diff(&one, &other, &BY_STEPS).unwrap_err();
    assert!(refused.contains("sample"), "{refused}");
    assert_eq!(
        list(vec![other, one], None, &BY_STEPS).unwrap()["runs_of_other_work"],
        1
    );
    // A run stopped at a limit has no result, one without a profile no table.
    let mut stopped = run.clone();
    stopped["outcome"] = json!("timeout");
    assert!(kept(&stopped).unwrap_err().contains("timeout"));
    let mut plain = run;
    plain["detail"]["sql"] = Value::Null;
    assert!(kept(&plain).unwrap_err().contains("--writer-profile"));
}

/// Statements that do not add up to the connection's own count are refused:
/// one of them is missing.
#[test]
fn a_profile_accounts_for_every_step() {
    let row = |steps: u64, value: &str| {
        let mut row =
            json!({"sql": format!("SELECT '{value}'"), "operation": "", "plan": ["SCAN"]});
        for name in COSTS {
            row[name] = json!(1);
        }
        row["vm_steps"] = json!(steps);
        row
    };
    let rows = [row(3, "a"), row(4, "b")];
    let merged = statements(&json!({"vm_steps": 7, "statements": rows})).unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0]["costs"]["vm_steps"], 7);
    assert_eq!(merged[0]["costs"]["executions"], 2);
    assert!(statements(&json!({"vm_steps": 8, "statements": rows})).is_err());
}
