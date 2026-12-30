use super::*;
/// Authored rows and their portable relations, excluding archive-local
/// commit ordering and identity.
fn authored_rows(conn: &Connection) -> Vec<(String, Vec<String>)> {
    let tables: Vec<String> = conn
        .prepare(
            "SELECT name FROM authored.sqlite_schema
             WHERE type='table' AND name NOT IN ('meta', 'commit_identity') ORDER BY name",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    tables
        .into_iter()
        .map(|table| {
            let mut statement = conn
                .prepare(&format!("SELECT * FROM authored.\"{table}\""))
                .unwrap();
            let names: Vec<String> = statement
                .column_names()
                .into_iter()
                .map(str::to_owned)
                .collect();
            let mut rows: Vec<String> = statement
                .query_map([], |row| {
                    let mut kept = Vec::new();
                    for (n, name) in names.iter().enumerate() {
                        if name != "commit_number" {
                            kept.push(format!(
                                "{name}={:?}",
                                row.get::<_, rusqlite::types::Value>(n)?
                            ));
                        }
                    }
                    Ok(kept.join(" "))
                })
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            rows.sort();
            (table, rows)
        })
        .collect()
}

/// Requests accepted on one host, each in its own transaction, with the
/// same request time, so only what they carry can order their events.
fn accepted() -> Vec<PreparedRequest> {
    use polylogue_model::user::{Delivery, ImportJobCounts, ImportJobReport, NewImportJob};
    let mut conn = test_db::archive();
    let report = |captured: u64, kind: &str| UserWrite::ImportJobReport {
        job: "job".into(),
        by: "extension".into(),
        report: ImportJobReport {
            kind: kind.into(),
            generation: "request-02".into(),
            scope: Some("workspace-a".into()),
            historical_position: None,
            counts: ImportJobCounts {
                listed: 10,
                captured,
                unchanged: 0,
                failed: 0,
            },
            detail: None,
        },
    };
    let writes = vec![
        UserWrite::ImportJobStart(NewImportJob {
            id: "job".into(),
            provider: "chatgpt".into(),
            since: None,
        }),
        UserWrite::ImportJobClaim {
            by: "extension".into(),
            deferred: Vec::new(),
        },
        report(3, "verified"),
        report(7, "progress"),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some("claude-code:recipient".into()),
            sender: polylogue_model::DeliverySender::Hook,
            event: polylogue_model::DeliveryEvent::SessionStart,
            cwd: None,
            text: "synthetic brief".into(),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        }),
    ];
    let mut ids = Vec::new();
    let mut accept = |conn: &mut Connection, write: UserWrite| {
        let n = ids.len() as i64 + 1;
        let id = format!("request-{n:02}");
        let tx = conn.transaction().unwrap();
        let outcome = crate::user_writes::tests::apply(
            &tx,
            &crate::fixture::authored::operator_request(id.clone(), write),
            n,
        )
        .unwrap();
        tx.commit().unwrap();
        ids.push(id);
        outcome.id
    };
    let mut delivery = String::new();
    for write in writes {
        let is_delivery = matches!(write, UserWrite::Deliver(_));
        let id = accept(&mut conn, write);
        if is_delivery {
            delivery = id;
        }
    }
    for use_ in 0..2 {
        accept(
            &mut conn,
            UserWrite::DeliveryEvent {
                delivery: delivery.clone(),
                outcome: polylogue_model::DeliveryOutcome::Used,
                channel: None,
                reason: None,
                detail: Some(format!("use {use_}")),
            },
        );
    }
    ids.iter()
        .map(|id| stored_request(&conn, id).unwrap().unwrap())
        .collect()
}

fn restored(order: &[&PreparedRequest]) -> Connection {
    let mut conn = test_db::archive();
    for (n, prepared) in order.iter().enumerate() {
        let tx = conn.transaction().unwrap();
        restore(&tx, prepared, n as i64 + 1).unwrap();
        tx.commit().unwrap();
    }
    conn
}

#[test]
fn authored_state_is_independent_of_arrival_order() {
    let records = accepted();
    assert_eq!(records.len(), 7);
    let in_order: Vec<&PreparedRequest> = records.iter().collect();
    let expected = authored_rows(&restored(&in_order));
    let count = |table: &str| {
        expected
            .iter()
            .find(|(name, _)| name == table)
            .map_or(0, |(_, rows)| rows.len())
    };
    // Two events with the same outcome at the same time are two events.
    assert_eq!(count("delivery_event"), 2);
    assert!(count("import_job_event") >= 2);
    let mut reversed = in_order.clone();
    reversed.reverse();
    let mut orders = vec![reversed];
    for shift in 1..in_order.len() {
        let mut rotated = in_order.clone();
        rotated.rotate_left(shift);
        orders.push(rotated);
    }
    let mut interleaved: Vec<&PreparedRequest> = in_order.iter().step_by(2).copied().collect();
    interleaved.extend(in_order.iter().skip(1).step_by(2).rev());
    orders.push(interleaved);
    for order in orders {
        let ids: Vec<&str> = order.iter().map(|p| p.request.id.as_str()).collect();
        assert_eq!(authored_rows(&restored(&order)), expected, "{ids:?}");
    }
}

/// A report stores what it added, so a long import costs one event a report.
/// Changes stored when each repeated the job's history restore the same rows.
#[test]
fn a_report_stores_its_own_event_and_a_repeated_history_still_restores() {
    let mut records = accepted();
    let mut history = Vec::new();
    for prepared in &mut records {
        for change in &mut prepared.effect.import_jobs {
            assert_eq!(change.job.events, []);
            assert_eq!(change.added_events.len(), 1, "{}", prepared.request.id);
            history.extend(change.added_events.iter().cloned());
        }
    }
    let expected = authored_rows(&restored(&records.iter().collect::<Vec<_>>()));
    let mut stored = 0;
    for prepared in &mut records {
        for change in &mut prepared.effect.import_jobs {
            stored += 1;
            change.job.events = history[..stored].to_vec();
        }
    }
    let rows = |conn: &Connection| {
        let mut rows = authored_rows(conn);
        rows.retain(|(table, _)| table != "request");
        rows
    };
    let conn = restored(&records.iter().rev().collect::<Vec<_>>());
    let expected: Vec<_> = expected
        .into_iter()
        .filter(|(table, _)| table != "request")
        .collect();
    assert_eq!(rows(&conn), expected);
}

#[test]
fn same_id_with_other_content_is_a_reported_conflict() {
    let records = accepted();
    let mut conn = test_db::archive();
    let tx = conn.transaction().unwrap();
    restore(&tx, &records[0], 1).unwrap();
    tx.commit().unwrap();
    let mut changed = records[0].clone();
    changed.request.machine = "another-machine".into();
    let tx = conn.transaction().unwrap();
    assert!(matches!(
        restore(&tx, &changed, 2),
        Err(StoreError::Conflict(id)) if id == records[0].request.id
    ));
    drop(tx);
    let tx = conn.transaction().unwrap();
    assert!(restore(&tx, &records[0], 3).unwrap().repeat);
}

/// A stored request stays readable when decoding its body with this build
/// no longer reproduces the identity hash committed with it (a later model
/// fills fields the original intent did not carry): reading the history
/// is no conflict, and a request with the same ID is judged against the
/// committed identity.
#[test]
fn a_request_committed_by_an_earlier_model_is_read_not_refused() {
    let records = accepted();
    let mut conn = test_db::archive();
    let tx = conn.transaction().unwrap();
    restore(&tx, &records[0], 1).unwrap();
    tx.commit().unwrap();
    let id = &records[0].request.id;
    conn.execute(
        "UPDATE authored.request SET content_hash=?2 WHERE id=?1",
        rusqlite::params![id, &[7u8; 32][..]],
    )
    .unwrap();
    assert_eq!(
        stored_request(&conn, id).unwrap().as_ref(),
        Some(&records[0])
    );
    let mut read = Vec::new();
    visit(&conn, &mut |prepared| {
        read.push(prepared.request.id.clone());
        Ok(())
    })
    .unwrap();
    assert_eq!(read, std::slice::from_ref(id));
    let mut changed = records[0].clone();
    changed.request.machine = "another-machine".into();
    assert!(matches!(
        known_request(&conn, &changed.request),
        Err(StoreError::Conflict(conflict)) if &conflict == id
    ));
}

#[test]
fn historical_import_receipt_preserves_the_original_request_and_cursor() {
    let mut records = accepted();
    let old = &mut records[3];
    let mut json = serde_json::to_value(&old.request).unwrap();
    let report = &mut json["write"]["report"];
    report.as_object_mut().unwrap().remove("generation");
    report.as_object_mut().unwrap().remove("scope");
    // An earlier host could accept a terminal report with three unaccounted
    // listings. Replay preserves that evidence without admitting it anew.
    report["kind"] = "finished".into();
    report["position"] = "0:28".into();
    old.request = serde_json::from_value(json.clone()).unwrap();
    let change = &mut old.effect.import_jobs[0];
    change.added_events[0].kind = "finished".into();
    change.added_events[0].position = Some("0:28".into());
    // As stored when each report repeated its job's history.
    change.job.events = change.added_events.clone();
    let conn = restored(&[old]);
    let receipt = stored_request(&conn, &old.request.id).unwrap().unwrap();
    let event = &receipt.effect.import_jobs[0].added_events[0];
    assert_eq!(event.kind, "finished");
    assert_eq!((event.counts.listed, event.counts.captured), (10, 7));
    assert_eq!(serde_json::to_value(receipt.request).unwrap(), json);
    assert_eq!(
        receipt.effect.import_jobs[0].added_events[0]
            .position
            .as_deref(),
        Some("0:28")
    );
}

#[test]
fn saved_rows_settings_seen_marks_alternates_and_delivery_replay_once() {
    use crate::fixture::{
        authored::operator_request,
        writer::{WriterArchive, message},
    };
    use polylogue_model::{
        AlternateKind, AlternateRelation, BlobHash, NewAlternate, NewAlternatePart, Role,
        annotation::AnnotationKind,
        user::{Save, SeenMark},
    };
    let mut w = WriterArchive::new();
    w.write(
        "reader",
        vec![message("first", "reader", Role::User, 1, vec![])],
    );
    let pool = w.reads().unwrap();
    let at = pool.reader().unwrap().read_position().unwrap();
    let writes = [
        (
            "setting",
            UserWrite::SetSetting {
                key: "browser.actions".into(),
                value: "on".into(),
                machine: None,
            },
        ),
        (
            "mark",
            UserWrite::MarkSeen {
                marks: vec![SeenMark {
                    target: "session:claude-code:reader".into(),
                    item: None,
                    at,
                }],
            },
        ),
        (
            "kept",
            UserWrite::Save(Box::new(Save {
                origin: None,
                name: Some("before".into()),
                query: "sessions".into(),
                rows_json: r#"{"unit":"sessions","columns":[],"rows":[]}"#.into(),
                read_position: r#"{"now":1}"#.into(),
                denominator: None,
                watch: None,
                outcomes: None,
            })),
        ),
        (
            "translation",
            UserWrite::Alternate {
                alternate: NewAlternate {
                    base: None,
                    source: "message:codex:source".into(),
                    source_hash: BlobHash([1; 32]),
                    kind: AlternateKind::Translation,
                    from_lang: Some("en".into()),
                    to_lang: Some("pl".into()),
                    method: None,
                    parts: vec![NewAlternatePart {
                        of: "block:codex:source#0".into(),
                        of_hash: BlobHash([2; 32]),
                        relation: AlternateRelation::Translates,
                        body: "test".into(),
                    }],
                },
            },
        ),
    ];
    for (id, write) in writes {
        let mut request = operator_request(id.into(), write);
        if id == "kept" {
            request.at = polylogue_model::Timestamp::from_unix_ns(1_234_567).unwrap();
        }
        let original = w
            .writer
            .archive()
            .user(crate::writer::CheckedRequest {
                request: request.clone(),
                scope: None,
                preparation: Some(crate::user_writes::PreparationContext::new(vec![
                    "codex".into(),
                ])),
                parent: None,
            })
            .unwrap();
        let retry = w.writer.archive().user(request).unwrap();
        assert!(!original.repeat && retry.repeat);
        assert_eq!(retry.id, original.id);
    }
    let mut records = accepted();
    pool.reader()
        .unwrap()
        .visit_authored(&mut |p| {
            records.push(p.clone());
            Ok(())
        })
        .unwrap();
    let effect = |id: &str| &records.iter().find(|p| p.request.id == id).unwrap().effect;
    assert_eq!(
        effect("setting").annotations[0].kind,
        AnnotationKind::Setting
    );
    assert_eq!(effect("mark").annotations[0].kind, AnnotationKind::Seen);
    assert_eq!(
        effect("kept").annotations[0].kind,
        AnnotationKind::SavedQuery
    );
    assert_eq!(effect("kept").saved_rows[0].query, "sessions");
    assert_eq!(
        effect("translation").alternates.alternate_parts[0].body,
        "test"
    );
    assert_eq!(
        effect("request-05").deliveries[0].delivery.prepared.text,
        "synthetic brief"
    );
    let mut conn = restored(&records.iter().collect::<Vec<_>>());
    let once = authored_rows(&conn);
    for (i, p) in records.iter().enumerate() {
        assert_eq!(
            stored_request(&conn, &p.request.id).unwrap().as_ref(),
            Some(p)
        );
        let tx = conn.transaction().unwrap();
        let retry = restore(&tx, p, 100 + i as i64).unwrap();
        assert!(retry.repeat);
        assert_eq!(retry.id, p.outcome.id);
        tx.commit().unwrap();
    }
    let saved = records.iter().find(|p| p.request.id == "kept").unwrap();
    assert_eq!(saved.request.at.unix_ns(), 1_234_567);
    for change_time in [true, false] {
        let mut changed = saved.clone();
        if change_time {
            changed.request.at = polylogue_model::Timestamp::from_unix_ns(1_234_568).unwrap();
        } else {
            changed.effect.saved_rows[0].query = "messages".into();
        }
        let tx = conn.transaction().unwrap();
        assert!(matches!(restore(&tx,&changed,200),Err(StoreError::Conflict(id)) if id=="kept"));
    }
    assert_eq!(authored_rows(&conn), once);
}
