//! `dev recompute GROUP` and `dev reparse ORIGIN` through the real daemon
//! on a small synthetic archive: the work runs as a stage `status` shows,
//! the reply says how it ended, and the rows come back as they were.
use super::*;

const THREAD: &str = "019a0000-0000-7000-8000-000000000002";

/// Two Claude Code sessions and one Codex rollout, served and caught up.
fn archive() -> (tempfile::TempDir, crate::Fixture, Daemon) {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-again");
    std::fs::create_dir_all(&project).unwrap();
    for id in ["s1", "s2"] {
        std::fs::write(
            project.join(format!("{id}.jsonl")),
            line(id, id, "Synthetic question asked again"),
        )
        .unwrap();
    }
    let sessions = home.join(".codex/sessions/2026/10/24");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::write(
        sessions.join(format!("rollout-synthetic-{THREAD}.jsonl")),
        polylogue_testkit::codex::observations(THREAD),
    )
    .unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &home,
        &dir.path().join("config"),
    )
    .with_runtime(dir.path().join("runtime"));
    let daemon = start_daemon(&env);
    wait_status(&env, |status| status["store"]["sessions"] == 3);
    (dir, env, daemon)
}

fn sql(env: &crate::Fixture, statement: &str) -> serde_json::Value {
    let out = cli(env, &["--json", "dev", "sql", statement]);
    assert!(out.status.success(), "{out:?}");
    json(&out)
}

/// The sessions and messages programs read, in a fixed order.
fn rows(env: &crate::Fixture) -> (serde_json::Value, serde_json::Value) {
    wait_caught_up(env);
    (
        sql(env, "SELECT * FROM v1_sessions ORDER BY 1"),
        sql(env, "SELECT * FROM v1_messages ORDER BY 1"),
    )
}

/// Each chain's parse state of `origin`.
fn parse_states(env: &crate::Fixture, origin: &str) -> serde_json::Value {
    sql(
        env,
        &format!(
            "SELECT k.id AS input, s.chain, s.state, s.parser_version, s.parsed_length
             FROM parse_state s JOIN input_key k ON k.pk = s.input_pk
             WHERE k.origin = '{origin}' ORDER BY k.id, s.chain"
        ),
    )
}

/// `status` lists the stage `name`, running or ended in the last minute.
fn shows_stage(env: &crate::Fixture, name: &str) {
    let out = cli(env, &["--json", "status"]);
    let status = json(&out);
    let work = status["work"].as_array().cloned().unwrap_or_default();
    assert!(
        work.iter().any(|stage| stage["name"] == name),
        "no stage {name:?} in {work:?}"
    );
}

fn finished(out: &Output, stage: &str) -> serde_json::Value {
    assert!(out.status.success(), "{out:?}");
    let reply = json(out);
    assert_eq!(reply["stage"], stage, "{reply}");
    assert_eq!(reply["outcome"], "finished", "{reply}");
    assert!(
        reply["seconds"].as_f64().is_some_and(|s| s >= 0.0),
        "{reply}"
    );
    reply
}

#[test]
fn a_recomputed_group_finishes_as_a_stage_and_keeps_its_rows() {
    let (_dir, env, _daemon) = archive();
    let before = rows(&env);
    for group in ["summary", "live"] {
        let out = cli(&env, &["--json", "dev", "recompute", group]);
        let stage = format!("recomputing the {group} tables");
        finished(&out, &stage);
        shows_stage(&env, &stage);
        assert_eq!(rows(&env), before, "after recomputing {group}");
    }
}

#[test]
fn a_reparsed_origin_parses_each_of_its_chains_again_and_no_other() {
    let (_dir, env, _daemon) = archive();
    let before = rows(&env);
    let claude = parse_states(&env, "claude-code");
    let codex = parse_states(&env, "codex");
    assert_eq!(claude.as_array().unwrap().len(), 2, "{claude}");
    assert!(
        claude
            .as_array()
            .unwrap()
            .iter()
            .all(|chain| chain["parser_version"] != ""),
        "{claude}"
    );
    let out = cli(&env, &["--json", "dev", "reparse", "claude-code"]);
    let reply = finished(&out, "parsing claude-code again");
    assert_eq!(reply["done"], 2, "{reply}");
    shows_stage(&env, "parsing claude-code again");
    // Every chain parsed again carries its parser's version, as before.
    assert_eq!(parse_states(&env, "claude-code"), claude);
    assert_eq!(parse_states(&env, "codex"), codex);
    assert_eq!(rows(&env), before);
}

#[test]
fn an_unknown_group_or_origin_is_refused_with_the_valid_names() {
    let (_dir, env, _daemon) = archive();
    let out = cli(&env, &["--json", "dev", "recompute", "everything"]);
    assert!(!out.status.success(), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout);
    for group in ["summary", "active_path", "live", "capture_facts", "search"] {
        assert!(text.contains(group), "{group} missing from {text}");
    }
    let out = cli(&env, &["--json", "dev", "reparse", "nowhere"]);
    assert!(!out.status.success(), "{out:?}");
    let text = String::from_utf8_lossy(&out.stdout);
    for origin in ["claude-code", "codex"] {
        assert!(text.contains(origin), "{origin} missing from {text}");
    }
}
