use super::*;

const REPO: &str = "example/project";
fn sha(c: char) -> String {
    c.to_string().repeat(40)
}

fn journal() -> Connection {
    let db = Connection::open_in_memory().unwrap();
    db.execute_batch("CREATE TABLE landings(id INTEGER PRIMARY KEY,repo TEXT,branch TEXT,number INTEGER,sha TEXT,outcome TEXT,intent TEXT,observation TEXT)").unwrap();
    let intent = json!({"scope":{"repo":REPO,"branch":"main","number":17,"position":0,"order":[{"number":17,"head":sha('a')}],"head":sha('a'),"parent":sha('b'),"tree":sha('c')},
        "sources":[{"sha":sha('f')},{"sha":sha('a')}],"controller_job":"queue","job":"20/gate"});
    let observed = json!({"sha":sha('d'),"parents":[{"sha":sha('b')}],"tree":sha('c')});
    db.execute(
        "INSERT INTO landings VALUES (7,?,'main',17,?,'merged',?,?)",
        rusqlite::params![REPO, sha('d'), intent.to_string(), observed.to_string()],
    )
    .unwrap();
    db
}

#[test]
fn landing_sessions_require_an_exact_merged_receipt_and_keep_source_order() {
    let db = journal();
    let landing = receipt(&db, REPO, &sha('d')).unwrap();
    assert_eq!(landing["controller_job"], "queue");
    assert_eq!(
        landing["sources"],
        json!([{"sha":sha('f')},{"sha":sha('a')}])
    );
    assert!(receipt(&db, "example/other", &sha('d')).is_err());
    assert!(receipt(&db, REPO, "ddddddd").is_err());
    for sql in [
        "UPDATE landings SET outcome='mismatch'",
        "UPDATE landings SET outcome=NULL",
        "UPDATE landings SET intent=json_remove(intent,'$.sources[1]')",
        "UPDATE landings SET observation=json_set(observation,'$.tree',null)",
        "UPDATE landings SET observation=json_set(observation,'$.parents[0].sha',null)",
        "INSERT INTO landings SELECT 8,repo,branch,18,sha,outcome,intent,observation FROM landings",
    ] {
        let db = journal();
        db.execute(sql, []).unwrap();
        assert!(receipt(&db, REPO, &sha('d')).is_err(), "{sql}");
    }
}

fn page(session: &str, attribution: &str) -> Value {
    json!({"outcome":"ok","value":{"kind":"listing","reply":{
        "rows":[{"session":session,"id":format!("tool:{session}#move"),"head_commits":format!("{} {}",sha('e'),sha('f')),"head_attribution":attribution}],
        "incomplete":[],"next":null
    }}})
}

#[test]
fn landing_sessions_keep_observations_distinct_and_never_fill_gaps() {
    let mut first = page("test:one", "reported");
    first["value"]["reply"]["next"] = json!("second");
    let result = calls(&sha('f'), |q| match q.get("cursor") {
        None => Ok(first.clone()),
        Some(v) if v == "second" => Ok(page("test:two", "overlapped")),
        _ => panic!("unexpected continuation"),
    })
    .unwrap();
    assert_eq!(
        result,
        json!([
            {"session":"test:one","call":"tool:test:one#move","head_attribution":"reported"},
            {"session":"test:two","call":"tool:test:two#move","head_attribution":"overlapped"}
        ])
    );
    let empty = json!({"outcome":"empty","value":{"kind":"listing","reply":{"rows":[],"incomplete":[],"next":null}}});
    assert_eq!(calls(&sha('b'), |_| Ok(empty.clone())).unwrap(), json!([]));
    let mut short = page("test:three", "during");
    short["value"]["reply"]["rows"][0]["head_commits"] = json!("fffffff");
    let mut incomplete = page("test:three", "during");
    incomplete["value"]["reply"]["incomplete"] = json!(["pending"]);
    for bad in [short, incomplete, first, json!({"outcome":"error"})] {
        assert!(calls(&sha('f'), |_| Ok(bad.clone())).is_err());
    }
}

#[test]
fn incomplete_answers_identify_the_gap_without_printing_observations() {
    let mut reply = page("test:private", "reported");
    reply["outcome"] = json!("degraded");
    reply["missing"] = json!([{"kind":"session_details","count":10000}]);
    let reason = calls(&sha('f'), |_| Ok(reply.clone())).unwrap_err();
    assert!(reason.ends_with(": session_details"));
    assert!(!reason.contains("private"));

    let mut reply = page("test:private", "reported");
    reply["value"]["reply"]["incomplete"] = json!(["pending"]);
    let reason = calls(&sha('f'), |_| Ok(reply.clone())).unwrap_err();
    assert!(reason.ends_with(": pending"));
}
