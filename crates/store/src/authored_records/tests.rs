use super::*;
use crate::user_writes::{Preparation, apply_resolving};

fn setting(id: &str) -> UserRequest {
    crate::fixture::authored::operator_request(
        id.into(),
        UserWrite::SetSetting {
            key: "browser.actions".into(),
            value: "on".into(),
            machine: None,
        },
    )
}

/// Rows in every authored table, by table.
fn rows(conn: &Connection) -> Vec<(String, i64)> {
    let tables: Vec<String> = conn
        .prepare("SELECT name FROM authored.sqlite_schema WHERE type='table' ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    tables
        .into_iter()
        .map(|table| {
            let count = conn
                .query_row(
                    &format!("SELECT count(*) FROM authored.\"{table}\""),
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            (table, count)
        })
        .collect()
}

#[test]
fn a_trial_write_leaves_no_trace_and_the_real_write_then_commits() {
    let mut conn = test_db::archive();
    let before = rows(&conn);
    let outcome = trial(&conn, |authored| {
        let written = apply_resolving(
            authored,
            authored,
            &setting("trial"),
            1,
            Preparation::plain(None),
        )?;
        assert!(stored_request(authored, "trial")?.is_some());
        Ok(written.outcome)
    })
    .unwrap();
    assert!(!outcome.repeat);
    assert_eq!(rows(&conn), before);
    assert!(stored_request(&conn, "trial").unwrap().is_none());
    assert!(conn.is_autocommit(), "the trial's savepoint is released");

    // A refused trial is rolled back the same way and its error returned.
    let refused = trial(&conn, |authored| {
        apply_resolving(
            authored,
            authored,
            &setting("refused"),
            2,
            Preparation::plain(None),
        )?;
        Err::<(), _>(StoreError::internal("synthetic refusal"))
    });
    assert!(refused.is_err());
    assert_eq!(rows(&conn), before);
    assert!(conn.is_autocommit());

    // The same request then writes for real, inside the writer's own transaction.
    let tx = conn.transaction().unwrap();
    trial(&tx, |authored| {
        apply_resolving(
            authored,
            authored,
            &setting("trial"),
            3,
            Preparation::plain(None),
        )
        .map(drop)
    })
    .unwrap();
    let written =
        apply_resolving(&tx, &tx, &setting("trial"), 3, Preparation::plain(None)).unwrap();
    tx.commit().unwrap();
    assert!(!written.outcome.repeat, "the trial left no request behind");
    assert!(stored_request(&conn, "trial").unwrap().is_some());
}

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
    let report = |captured: u64, position: &str| UserWrite::ImportJobReport {
        job: "job".into(),
        by: "extension".into(),
        report: ImportJobReport {
            kind: "progress".into(),
            position: Some(position.into()),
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
        report(3, "page-1"),
        report(7, "page-2"),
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
