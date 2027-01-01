//! Unknown never becomes a match or a zero.

use super::*;

/// A session with an unknown model, cost, repository and start, and tool
/// calls whose outcome and exit code are unknown: no `NOT` matches them,
/// and `F:unknown` selects them.
#[test]
fn a_negated_condition_never_matches_an_unknown_value() {
    let mut w = morrow();
    // A message whose source states neither a role's prompt kind nor any
    // author, and a response naming no model whose shell call has no
    // result: neither outcome nor exit code is known.
    let s = "claude-code:unknowns";
    let mut unattributed = msg(s, "claude-code:u0", Role::User, "a note", None);
    unattributed.prompt_kind = None;
    let mut call = msg(s, "claude-code:u1", Role::Assistant, "running", None);
    call.blocks
        .push(call_block("u1-c", "Bash", Some("cargo test"), None));
    w.write_session(session(s), vec![unattributed, call]);
    let has = |text: &str| ids(&q(&w, text)).contains(&"claude-code:unknowns".to_owned());
    for (negated, unknown) in [
        ("NOT model:claude-opus-5-5", "model:unknown"),
        ("NOT cost > 1", "cost:unknown"),
        ("NOT cost < 1", "cost:unknown"),
        ("NOT repo:morrow", "repo:unknown"),
        ("NOT started < 2026-10-05", "started:unknown"),
    ] {
        assert!(!has(negated), "{negated}");
        assert!(has(unknown), "{unknown}");
    }
    let calls = |text: &str| q(&w, text)["count"].as_u64().unwrap();
    let mine = "tool_calls where session:claude-code:unknowns";
    for (negated, unknown) in [
        ("NOT outcome:ok", "outcome:unknown"),
        ("NOT outcome:error", "outcome:unknown"),
        ("NOT exit_code = 0", "exit_code:unknown"),
        ("exit_code != 0", "exit_code:unknown"),
    ] {
        assert_eq!(calls(&format!("{mine} {negated}")), 0, "{negated}");
        assert_eq!(calls(&format!("{mine} {unknown}")), 1, "{unknown}");
    }
    assert_eq!(
        calls("messages where session:claude-code:unknowns NOT written_by:model"),
        0
    );
    assert_eq!(
        calls("messages where session:claude-code:unknowns written_by:unknown"),
        1
    );
    // `exists` is unknown when no child satisfies the condition and some
    // child is unknown for it, so its `NOT` leaves the session out.
    assert!(has("kind:* exists tool_calls(exit_code:unknown)"));
    assert!(!has("kind:* exists tool_calls(exit_code = 0)"));
    assert!(!has("kind:* NOT exists tool_calls(exit_code = 0)"));
}

/// A tree whose subagent call names a child session that is not in the
/// archive has a tree cost that is a lower bound, reported as partial,
/// never complete.
#[test]
fn a_missing_child_makes_the_tree_cost_partial() {
    let mut w = morrow();
    // #1's transcript later names a spawned child the archive lacks.
    let one = "claude-code:7f3a2c10-0001-4000-8000-000000000001";
    w.links
        .push(link(LinkKind::Spawn, one, "claude-code:not-stored"));
    w.write_session(
        session_with(
            one,
            SessionKind::Main,
            Some("/home/op/morrow"),
            None,
            at(1, 9),
        ),
        vec![],
    );
    let total = |text: &str| q(&w, text)["rows"][0].clone();
    let one = total(
        "sessions where id:claude-code:7f3a2c10-0001-4000-8000-000000000001 | agg sum(tree_cost)",
    );
    assert_eq!(one["partial_tree_cost"], 1, "{one}");
    assert!(
        (one["sum_tree_cost"].as_f64().unwrap() - 1.037).abs() < 1e-9,
        "{one}"
    );
    // #2's tree has its subagent #3, priced, so it is complete.
    let two = total(
        "sessions where id:claude-code:7f3a2c10-0002-4000-8000-000000000002 | agg sum(tree_cost)",
    );
    assert_eq!(two["partial_tree_cost"], 0, "{two}");
}

/// A provider that cannot embed the query leaves the rows unranked and the
/// answer incomplete; the query does not fail.
pub(super) fn similar_with_the_provider_down_answers_unranked_and_incomplete(w: &WriterArchive) {
    let near = |_: &str, _| {
        Err(polylogue_store::StoreError::from(
            polylogue_model::Reason::EmbeddingProvider {
                problem: "connection refused".into(),
            },
        ))
    };
    let mut request = ask("kind:* similar:\"ambiguous date formats\"");
    request.embeddings = true;
    request.near = Some(&near);
    let v = run_q(w, request).unwrap();
    assert_eq!(v["count"], 8, "{v}");
    assert!(
        v["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str()
                == Some(
                    "the embedding provider failed: connection refused; rows are ordered by time and unranked"
                )),
        "{v}"
    );
    // The query vector is missing, so every row's similarity is unknown.
    assert_eq!(v["unknown"]["similar"], 8, "{v}");
}

#[test]
fn distinct_near_counts_the_answer_rows_without_vectors() {
    let w = morrow();
    let similarity = vectors_for(&w, |_| false);
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
    let fields = ["origin".into()];
    let mut request = ask("kind:* similar:dates | distinct");
    request.fields = &fields;
    request.embeddings = true;
    request.near = Some(&near);
    let answer = run_q(&w, request).unwrap();
    // Displaying only origin keeps the eight session identities.
    assert_eq!(answer["count"], 8, "{answer}");
    assert_eq!(answer["unknown"]["similar"], answer["count"], "{answer}");
    let mut limited = ask("kind:* similar:dates | distinct | limit 2");
    limited.fields = &fields;
    limited.embeddings = true;
    limited.near = Some(&near);
    let limited = run_q(&w, limited).unwrap();
    assert_eq!(limited["count"], 2, "{limited}");
    assert_eq!(limited["unknown"]["similar"], 2, "{limited}");
    assert!(
        answer["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r.get("_near").is_none())
    );
}

#[test]
fn session_has_calls_and_errors_reads_only_its_own_messages() {
    // An abandoned response with a failed call, and the person's prompt
    // that the active leaf follows; nothing on the active path calls a tool.
    let s = "claude-code:branches";
    let mut w = WriterArchive::new();
    let failed_call = |id: &str, text: &str, parent: Option<&str>| {
        let mut call = msg(s, id, Role::Assistant, text, None);
        call.parent = parent.map(|p| polylogue_model::MessageId::parse(p).unwrap());
        call.blocks
            .push(call_block(&format!("{id}-c"), "Bash", Some("false"), None));
        let mut result = results(s, id, None, vec![(format!("{id}-c"), outcome(Some(1)), "")]);
        result.parent = Some(polylogue_model::MessageId::parse(id).unwrap());
        vec![call, result]
    };
    let mut first = failed_call("claude-code:abandoned", "discarded", None);
    first.push(msg(
        s,
        "claude-code:active",
        Role::User,
        "keep this path",
        None,
    ));
    w.events
        .push(event(s, "active_leaf", 1, Some("claude-code:active")));
    w.write_session(session(s), first);
    for condition in ["has:errors", "has:tool_calls"] {
        assert_eq!(q(&w, condition)["count"], 0, "{condition}");
        assert_eq!(
            q(&w, &format!("NOT {condition}"))["count"],
            1,
            "{condition}"
        );
    }
    // A failed call on the active path, which now ends at its result.
    w.events.push(event(
        s,
        "active_leaf",
        2,
        Some("claude-code:active-call-r"),
    ));
    w.write_session(
        session(s),
        failed_call(
            "claude-code:active-call",
            "continue",
            Some("claude-code:active"),
        ),
    );
    for condition in ["has:errors", "has:tool_calls"] {
        assert_eq!(q(&w, condition)["count"], 1, "{condition}");
    }
}

#[test]
fn combining_queries_counts_only_the_answers_own_semantic_similarities() {
    let w = morrow();
    let similarity = vectors_for(&w, |session| session.contains("0002-4000"));
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
    let mut request = ask("messages where chrono similar:dates | union (messages where chrono)");
    request.embeddings = true;
    request.near = Some(&near);
    let answer = run_q(&w, request).unwrap();
    assert_eq!(answer["count"], 9, "{answer}");
    assert_eq!(answer["unknown"]["similar"], 6, "{answer}");

    for complete in [false, true] {
        let similarity = vectors_for(&w, |session| complete || session.contains("0002-4000"));
        let near = |_: &str, _| Ok(std::sync::Arc::clone(&similarity));
        for text in [
            "messages where chrono | union (messages where chrono similar:dates)",
            "messages where chrono | union (messages where id:claude-code:c2000000-0000-4000-8000-000000000013 similar:dates)",
            "messages where chrono | fuse (messages where chrono similar:dates)",
            "similar:dates | limit 2 | messages where chrono",
        ] {
            let mut request = ask(text);
            request.embeddings = true;
            request.near = Some(&near);
            let answer = run_q(&w, request).unwrap();
            assert!(answer["unknown"]["similar"].is_null(), "{text}: {answer}");
        }
    }
}

#[test]
fn explicit_unknown_is_not_a_quoted_command_value() {
    let mut archive = morrow();
    // One response naming no model, with three shell calls: one with no
    // command, one whose command is the word `unknown`, one other.
    let s = "claude-code:unknown-keyword";
    let id = "claude-code:unknown-keyword-message";
    let mut message = msg(s, id, Role::Assistant, "running", None);
    let commands = [None, Some("unknown"), Some("echo synthetic")];
    for (n, command) in commands.into_iter().enumerate() {
        message.blocks.push(Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some(format!("{id}-{n}")),
            tool: Some("Bash".into()),
            action: ToolAction::Shell,
            input: Value::Null,
            command: command.map(Into::into),
            path: None,
        });
    }
    let done = results(
        s,
        id,
        None,
        (0..commands.len())
            .map(|n| (format!("{id}-{n}"), ToolOutcome::Ok, ""))
            .collect(),
    );
    archive.write_session(session(s), vec![message, done]);
    let count = |condition: &str| {
        q(
            &archive,
            &format!("tool_calls where session:claude-code:unknown-keyword {condition}"),
        )["count"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(count("command:unknown"), 1);
    assert_eq!(count("NOT command:unknown"), 2);
    assert_eq!(count("command:\"unknown\""), 1);
    assert_eq!(count("NOT command:\"unknown\""), 1);
    assert_eq!(
        q(
            &archive,
            "session:claude-code:unknown-keyword model:unknown"
        )["count"],
        1
    );
}

#[test]
fn known_on_a_special_field_is_the_complement_of_unknown() {
    const S: &str = "claude-code:known-special";
    const M: &str = "claude-code:known-model";
    let mut messages = call_turn(
        S,
        "claude-code:shell",
        at(1, 13),
        ("Bash", Some("echo hello"), None),
        Some(0),
        "hello",
    );
    messages.extend(call_turn(
        S,
        "claude-code:edit",
        at(1, 14),
        ("Edit", None, Some("src/lib.rs")),
        Some(0),
        "",
    ));
    let mut answer = msg(M, "claude-code:a1", Role::Assistant, "an answer", at(2, 13));
    answer.model = Some("alpha".into());
    let w = written(vec![
        (session(S), messages),
        (
            session(M),
            vec![
                msg(M, "claude-code:p1", Role::User, "a prompt", at(2, 12)),
                answer,
            ],
        ),
    ]);
    let commands = |text: &str| -> Vec<Value> {
        q(&w, text)["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["command"].clone())
            .collect()
    };
    assert_eq!(
        commands("tool_calls where command:known"),
        [json!("echo hello")]
    );
    assert_eq!(
        commands("tool_calls where NOT command:known"),
        [Value::Null]
    );
    assert_eq!(commands("tool_calls where command:unknown"), [Value::Null]);
    // A quoted "known" is text to find.
    assert_eq!(
        q(&w, "tool_calls where command:\"known\"")["outcome"],
        "empty"
    );
    let sessions = |text: &str| -> Vec<String> {
        q(&w, text)["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect()
    };
    // Every session records a model: S's calls are priced.
    assert_eq!(
        sessions("sessions where physical:true model:known | sort by id"),
        sessions("sessions where physical:true | sort by id")
    );
    assert!(sessions("sessions where physical:true model:unknown").is_empty());
    assert!(sessions("sessions where physical:true NOT model:known").is_empty());
}

#[test]
fn a_projected_or_grouped_field_keeps_its_unknown() {
    let mut w = morrow();
    let s = "claude-code:unknown-author";
    let mut unattributed = msg(s, "claude-code:u0", Role::User, "a note", None);
    unattributed.prompt_kind = None;
    w.write_session(session(s), vec![unattributed]);
    let mine = format!("messages where session:{s}");
    let count = |text: String| q(&w, &text)["count"].as_u64().unwrap_or(0);
    assert_eq!(count(format!("{mine} written_by:unknown")), 1);
    assert_eq!(
        count(format!(
            "{mine} | fields id, written_by | where written_by:unknown"
        )),
        1
    );
    assert_eq!(
        count(format!(
            "{mine} | fields id, written_by | where NOT written_by:human"
        )),
        0
    );
    let v = q(&w, &format!("{mine} | group by written_by | count"));
    assert_eq!(v["rows"][0]["written_by"], Value::Null, "{v}");
}
