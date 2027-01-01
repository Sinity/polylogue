use super::*;

fn messages(duration: u64) -> (Message, Message) {
    let mut call = text_message("c", "s", Role::Assistant, "", Some("tool_use"));
    call.blocks = vec![Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some("t1".into()),
        tool: Some("Bash".into()),
        action: polylogue_model::ToolAction::Shell,
        input: Json::Null,
        command: Some("printf x".into()),
        path: None,
    }];
    let mut result = text_message("r", "s", Role::User, "", None);
    result.blocks = vec![Block::ToolResult {
        reported_duration_ms: Some(duration),
        call_id: Some("t1".into()),
        outcome: ToolOutcome::Ok,
        output: Some("synthetic output".into()),
        data: None,
        attachments: vec![],
        output_file: None,
    }];
    (call, result)
}

#[test]
fn duration_outside_sql_integer_range_stays_exact() {
    for duration in [27, u64::MAX] {
        for result_first in [false, true] {
            let archive = test_archive();
            let (call, result) = messages(duration);
            let (first, second) = if result_first {
                (result, call)
            } else {
                (call, result)
            };
            archive
                .store_reading(
                    batch("duration", Route::Live, 0, vec![row(0, first)], &["s"]),
                    Some(&SOURCE_RECORD),
                )
                .unwrap();
            archive
                .store_reading(
                    batch("duration", Route::Live, 100, vec![row(100, second)], &["s"]),
                    Some(&SOURCE_RECORD),
                )
                .unwrap();
            archive.writer.summarize().unwrap();
            let pool = ReadPool::open(&archive.archive).unwrap();
            let reader = pool.reader().unwrap();
            let rows = reader.query("SELECT reported_duration_ms AS duration,result_message_id IS NOT NULL AS paired FROM tool_call WHERE call_id='t1'",&[]).unwrap();
            assert_eq!(
                rows[0]["duration"],
                i64::try_from(duration).ok().map_or(Json::Null, Json::from)
            );
            assert_eq!(rows[0]["paired"], 1);
            let stored = reader.messages(&sid("s"), false).unwrap();
            let actual = stored
                .iter()
                .flat_map(|message| &message.blocks)
                .find_map(|block| match block {
                    Block::ToolResult {
                        reported_duration_ms,
                        ..
                    } => Some(*reported_duration_ms),
                    _ => None,
                })
                .unwrap();
            assert_eq!(actual, Some(duration));
        }
    }
}

#[test]
fn oversized_background_duration_keeps_the_stored_result() {
    let archive = test_archive();
    let (call, result) = messages(27);
    archive
        .store_reading(
            batch(
                "duration",
                Route::Live,
                0,
                vec![row(0, call), row(1, result)],
                &["s"],
            ),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    let mut update = batch("duration", Route::Live, 100, vec![], &["s"]);
    update.parse[0].counts.records = 1;
    update.parse[0].counts.add("notice", &RecordOutcome::Used);
    update.parse[0]
        .output
        .background
        .push(polylogue_model::batch::BackgroundUpdate {
            turn_id: None,
            result_at: None,
            result_at_evidence: Default::default(),
            reported_duration_ms: Some(u64::MAX),
            session: sid("s"),
            task_id: "native-task".into(),
            call_id: Some("t1".into()),
            outcome: ToolOutcome::Ok,
            output_file: None,
            of_item: false,
        });
    archive.store_reading(update, Some(&SOURCE_RECORD)).unwrap();
    archive.writer.summarize().unwrap();
    let pool = ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        reader
            .query(
                "SELECT reported_duration_ms AS duration FROM tool_call WHERE call_id='t1'",
                &[]
            )
            .unwrap()[0]["duration"]
            .is_null()
    );
    let stored = reader.messages(&sid("s"), false).unwrap();
    let results: Vec<&Block> = stored
        .iter()
        .flat_map(|message| &message.blocks)
        .filter(|block| matches!(block, Block::ToolResult { .. }))
        .collect();
    assert_eq!(results, [&messages(27).1.blocks[0]]);
}

#[test]
fn a_batch_pairs_by_source_order_even_when_a_later_result_arrives_first() {
    let w = test_archive();
    let (call, first) = messages(27);
    let (_, mut later) = messages(91);
    later.id = MessageId::parse("claude-code:later").unwrap();
    w.store_reading(
        batch(
            "duration",
            Route::Live,
            0,
            vec![row(0, call), row(20, later), row(10, first)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .query(
                "SELECT result_message_id, reported_duration_ms FROM tool_call",
                &[]
            )
            .unwrap(),
        [serde_json::json!({"result_message_id":"claude-code:r","reported_duration_ms":27})]
    );
}

#[test]
fn withdrawing_a_background_outcome_restores_the_independent_result() {
    let w = test_archive();
    let (call, result) = messages(27);
    w.store_reading(
        batch(
            "run",
            Route::Live,
            0,
            vec![row(0, call), row(1, result)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let other = text_message("other", "other", Role::User, "unchanged", None);
    let notices = batch(
        "notices",
        Route::Live,
        0,
        vec![row(0, other)],
        &["s", "other"],
    );
    let stored = w
        .store_reading(notices.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let check = |outcome: &str, duration: u64| {
        w.writer.summarize().unwrap();
        let rows = pool
            .reader()
            .unwrap()
            .query(
                "SELECT call_id,result_message_id,outcome,reported_duration_ms FROM tool_call",
                &[],
            )
            .unwrap();
        assert_eq!(
            rows,
            [
                serde_json::json!({"call_id":"t1","result_message_id":"claude-code:r",
                "outcome":outcome,"reported_duration_ms":duration})
            ]
        );
        assert_eq!(texts(&w, "other"), ["unchanged"]);
    };
    check("ok", 27);
    for duration in [Some(51), Some(83), None] {
        let mut step = notices.parse[0].clone();
        if let Some(ms) = duration {
            step.counts.records += 1;
            step.counts.add("notice", &RecordOutcome::Used);
            step.output
                .background
                .push(polylogue_model::batch::BackgroundUpdate {
                    turn_id: None,
                    result_at: None,
                    result_at_evidence: Default::default(),
                    reported_duration_ms: Some(ms),
                    session: sid("s"),
                    task_id: "native-task".into(),
                    call_id: Some("t1".into()),
                    outcome: ToolOutcome::Error { reason: None },
                    output_file: None,
                    of_item: false,
                });
        }
        let mut parse = Replacement::new().unwrap();
        parse.push(step).unwrap();
        w.writer
            .replace_chain(notices.input.clone(), stored.chain, notices.length, parse)
            .unwrap();
        match duration {
            Some(ms) => check("error", ms),
            None => check("ok", 27),
        }
    }
}

#[test]
fn reused_call_ids_only_answer_their_own_turn_even_when_results_arrive_first() {
    let archive = test_archive();
    let mut rows = Vec::new();
    for (turn, duration) in [("first", 17), ("second", 42), ("third", 76)] {
        let (mut call, mut result) = messages(duration);
        for (prefix, message) in [("result", &mut result), ("call", &mut call)] {
            message.id = MessageId::parse(&format!("claude-code:{prefix}-{turn}")).unwrap();
            message.attrs.insert("turn_id".into(), Json::from(turn));
            rows.push(row(rows.len() as u64 * 100, message.clone()));
        }
    }
    for item in rows {
        archive
            .store_reading(
                batch("turns", Route::Live, item.offset, vec![item], &["s"]),
                Some(&SOURCE_RECORD),
            )
            .unwrap();
    }
    assert!(archive.writer.flush().unwrap().errors.is_empty());
    // All three turns share a call ID. Only the first two have new results.
    let index = crate::archive::open_write(&archive.archive.index_db(), 1).unwrap();
    index
        .execute_batch(
            "CREATE TRIGGER reject_repeated_pair BEFORE UPDATE OF result_message_id ON tool_call
         WHEN OLD.reported_duration_ms IS NEW.reported_duration_ms
         BEGIN SELECT RAISE(ABORT,'unchanged pairing rewritten'); END;",
        )
        .unwrap();
    let mut updates = batch("turns", Route::Live, 600, vec![], &["s"]);
    updates.parse[0].counts.records = 1;
    updates.parse[0].counts.add("notice", &RecordOutcome::Used);
    for (turn, elapsed) in [("second", 54), ("first", 29)] {
        updates.parse[0]
            .output
            .background
            .push(polylogue_model::batch::BackgroundUpdate {
                turn_id: Some(turn.into()),
                result_at: None,
                result_at_evidence: Default::default(),
                reported_duration_ms: Some(elapsed),
                session: sid("s"),
                task_id: format!("task-{turn}"),
                call_id: Some("t1".into()),
                outcome: ToolOutcome::Ok,
                output_file: None,
                of_item: false,
            });
    }
    archive
        .store_reading(updates, Some(&SOURCE_RECORD))
        .unwrap();
    archive.writer.summarize().unwrap();
    let pool = ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let rows=reader.query("SELECT m.id AS caller,t.result_message_id AS result,t.reported_duration_ms AS elapsed FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk WHERE t.call_id='t1' ORDER BY m.id",&[]).unwrap();
    assert_eq!(rows.len(), 3);
    for (row, turn, elapsed) in [
        (&rows[0], "first", 29),
        (&rows[1], "second", 54),
        (&rows[2], "third", 76),
    ] {
        assert_eq!(row["caller"], format!("claude-code:call-{turn}"));
        assert_eq!(row["result"], format!("claude-code:result-{turn}"));
        assert_eq!(row["elapsed"], elapsed);
    }
}
