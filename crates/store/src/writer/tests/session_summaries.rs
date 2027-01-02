use super::*;

/// Compare the published summary against a full count from the same rows.
fn apply(w: &TestArchive, c: &Connection, b: Batch) {
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    summarize(w, c);
}

fn summarize(w: &TestArchive, c: &Connection) {
    w.writer.summarize().unwrap();
    let pks = c
        .prepare("SELECT pk FROM session")
        .unwrap()
        .query_map([], |r| r.get::<_, i64>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    for pk in pks {
        assert_eq!(
            crate::summary::counts::stored(c, pk).unwrap(),
            crate::summary::counts::compute(c, pk).unwrap()
        );
    }
}

#[test]
fn counts_follow_script_calls_and_late_results() {
    use polylogue_model::{ErrorReason, ToolAction, ToolOutcome};
    let w = test_archive();
    let c = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    let mut code = text_message("code", "s", Role::Assistant, "", None);
    code.at = polylogue_model::Timestamp::from_unix_ms(1000);
    code.blocks = vec![Block::ToolCall {
        call_id: Some("code".into()),
        tool: Some("run".into()),
        action: ToolAction::Code,
        input: Json::Null,
        written_text: None,
        command: None,
        path: None,
        run_by_script: false,
    }];
    apply(
        &w,
        &c,
        batch("code-input", Route::Live, 0, vec![row(0, code)], &["s"]),
    );
    let calls = |c: &Connection| -> (i64, i64) {
        c.query_row("SELECT tool_call_count,error_count FROM session", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap()
    };
    assert_eq!(calls(&c), (1, 0));
    // A call run by a script after the cell: while the cell has no
    // result, what it ran is unknown, so it still counts itself.
    let mut script = text_message("command", "s", Role::Assistant, "", None);
    script.at = polylogue_model::Timestamp::from_unix_ms(2000);
    script.blocks = vec![Block::ToolCall {
        call_id: Some("command".into()),
        tool: Some("shell".into()),
        action: ToolAction::Shell,
        input: Json::Null,
        written_text: None,
        command: Some("false".into()),
        path: None,
        run_by_script: true,
    }];
    apply(
        &w,
        &c,
        batch("script-input", Route::Live, 0, vec![row(0, script)], &["s"]),
    );
    assert_eq!(calls(&c), (2, 0));
    let mut result = text_message("result", "s", Role::User, "", None);
    result.at = polylogue_model::Timestamp::from_unix_ms(3000);
    result.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("command".into()),
        outcome: ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(1)),
        },
        output: Some("failed".into()),
        data: None,
        attachments: vec![],
        output_file: None,
    }];
    apply(
        &w,
        &c,
        batch("late-input", Route::Live, 0, vec![row(0, result)], &["s"]),
    );
    assert_eq!(calls(&c), (2, 1));
    // The cell's result: the command came between the cell and it, so the
    // cell counts through its command.
    let mut done = text_message("done", "s", Role::User, "", None);
    done.at = polylogue_model::Timestamp::from_unix_ms(4000);
    done.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("code".into()),
        outcome: ToolOutcome::Ok,
        output: Some("done".into()),
        data: None,
        attachments: vec![],
        output_file: None,
    }];
    apply(
        &w,
        &c,
        batch("done-input", Route::Live, 0, vec![row(0, done)], &["s"]),
    );
    assert_eq!(calls(&c), (1, 1));
    // Without a script call the code call counts again.
    let pk: i64 = c
        .query_row("SELECT pk FROM session", [], |r| r.get(0))
        .unwrap();
    c.execute("UPDATE tool_call SET run_by_script=0", [])
        .unwrap();
    crate::summary::mark(
        &c,
        pk,
        &crate::summary::Impact::messages(crate::summary::Key::start()),
        None,
    )
    .unwrap();
    summarize(&w, &c);
    assert_eq!(calls(&c), (2, 1));
}

/// An event moved to another session, or removed, outside a re-parse:
/// what the change summary records of it before the change marks both
/// sessions pending from where it was.
#[test]
fn a_moved_or_removed_compaction_is_counted_where_it_is() {
    for remove in [false, true] {
        let w = test_archive();
        let mut c = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
        let mut b = batch("events", Route::Live, 0, vec![], &["s", "to"]);
        b.parse[0].output.push_event(Event {
            session: Some(sid("s")),
            kind: "compaction".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: None,
            range: None,
            data: serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap(),
        });
        apply(&w, &c, b);
        let count = |c: &Connection, id: &str| -> i64 {
            c.query_row(
                "SELECT compaction_count FROM session WHERE id=?1",
                [format!("claude-code:{id}")],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!((count(&c, "s"), count(&c, "to")), (1, 0));
        {
            let tx = c.transaction().unwrap();
            let changes = crate::change_summary::ChangeSummary::default();
            let event = tx
                .query_row("SELECT pk FROM event", [], |r| r.get::<_, i64>(0))
                .unwrap();
            changes.event(&tx, event).unwrap();
            if remove {
                tx.execute("DELETE FROM event WHERE pk=?1", [event])
                    .unwrap();
            } else {
                tx.execute(
                    "UPDATE event SET session_pk=(SELECT pk FROM session WHERE id='claude-code:to')
                     WHERE pk=?1",
                    [event],
                )
                .unwrap();
            }
            changes.mark_pending(&tx, 2).unwrap();
            tx.commit().unwrap();
        }
        summarize(&w, &c);
        assert_eq!(
            (count(&c, "s"), count(&c, "to")),
            (0, i64::from(!remove)),
            "after {}",
            if remove { "removal" } else { "move" }
        );
    }
}

#[test]
fn fresh_contributions_match_the_full_recompute() {
    let w = test_archive();
    let c = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    let mut messages = Vec::new();
    for (n, role, kind) in [
        (0, Role::User, Some(PromptKind::Prose)),
        (1, Role::User, Some(PromptKind::Command)),
        (2, Role::User, None),
        (3, Role::User, Some(PromptKind::InjectedContext)),
        (4, Role::User, Some(PromptKind::Model)),
        (5, Role::Assistant, None),
        (6, Role::Assistant, Some(PromptKind::Harness)),
        (7, Role::System, None),
    ] {
        let mut m = text_message(&format!("author-{n}"), "s", role, "one two three", None);
        m.prompt_kind = kind;
        messages.push(row(n, m));
    }
    apply(&w, &c, batch("authors", Route::Live, 0, messages, &["s"]));
    let got=c.query_row("SELECT human_prompt_count,human_command_count,human_word_count,model_word_count,word_count FROM session",[],|r|Ok((r.get::<_,i64>(0)?,r.get::<_,i64>(1)?,r.get::<_,i64>(2)?,r.get::<_,i64>(3)?,r.get::<_,i64>(4)?))).unwrap();
    assert_eq!(got, (1, 1, 6, 6, 12));
}

#[test]
fn background_outcome_positions_continue_after_replacing_the_latest_call() {
    let w = test_archive();
    let c = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    for (part, calls) in [
        vec![None, Some("a"), Some("b")],
        vec![Some("b"), None, Some("a")],
    ]
    .iter()
    .enumerate()
    {
        let mut b = batch("updates", Route::Live, 100 * part as u64, vec![], &["s"]);
        for id in calls {
            b.parse[0]
                .output
                .background
                .push(polylogue_model::batch::BackgroundUpdate {
                    turn_id: None,
                    result_at: None,
                    result_at_evidence: Default::default(),
                    reported_duration_ms: None,
                    session: sid("s"),
                    task_id: "job".into(),
                    call_id: id.map(str::to_owned),
                    outcome: polylogue_model::ToolOutcome::Ok,
                    output_file: None,
                    of_item: false,
                });
        }
        apply(&w, &c, b);
    }
    let mut rows = c
        .prepare("SELECT call_id,position FROM background_outcome ORDER BY position")
        .unwrap();
    let got = rows
        .query_map([], |row| <(String, i64)>::try_from(row))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    // Each outcome takes the next position, however many a step reports
    // and whether or not others in the step name a call.
    assert_eq!(got, [("b".to_owned(), 2), ("a".to_owned(), 3)]);
}

#[test]
fn background_outcomes_change_counts_only_for_the_named_call() {
    use polylogue_model::{ErrorReason, ToolAction, ToolOutcome};
    let w = test_archive();
    let c = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    let mut call = text_message("call", "s", Role::Assistant, "", None);
    call.blocks = vec![Block::ToolCall {
        call_id: Some("named".into()),
        tool: Some("run".into()),
        action: ToolAction::Shell,
        input: Json::Null,
        written_text: None,
        command: None,
        path: None,
        run_by_script: false,
    }];
    apply(
        &w,
        &c,
        batch("call", Route::Live, 0, vec![row(0, call)], &["s"]),
    );
    for (n, call_id, errors) in [(0, None, 0), (1, Some("missing"), 0), (2, Some("named"), 1)] {
        let mut b = batch(&format!("background-{n}"), Route::Live, 0, vec![], &["s"]);
        b.parse[0]
            .output
            .background
            .push(polylogue_model::batch::BackgroundUpdate {
                turn_id: None,
                result_at: None,
                result_at_evidence: Default::default(),
                reported_duration_ms: None,
                session: sid("s"),
                task_id: "synthetic-task".into(),
                call_id: call_id.map(str::to_owned),
                outcome: ToolOutcome::Error {
                    reason: Some(ErrorReason::ExitCode(1)),
                },
                output_file: None,
                of_item: false,
            });
        apply(&w, &c, b);
        assert_eq!(
            c.query_row("SELECT error_count FROM session", [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            errors
        );
    }
}
