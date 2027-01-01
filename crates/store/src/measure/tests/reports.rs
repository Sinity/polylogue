use super::*;
use crate::fixture::writer::{WriterArchive, message, sid};
use polylogue_model::{
    Block, Event, MessageRow, Output, PromptKind, QuotaReport, Role, Session, SessionKind,
    Timestamp, UsageReport,
};

fn event(kind: &str, at: i64, data: impl serde::Serialize) -> Event {
    Event {
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        session: Some(sid("observed")),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        after: None,
        range: None,
        data: serde_json::to_value(data).unwrap(),
    }
}
fn measured(id: &str, input: u64) -> UsageReport {
    UsageReport {
        report_id: id.into(),
        usage: tokens(input, 0, Some(0), 2),
        model: Some("gpt-6.1-sol".into()),
        response: None,
        measured_completion: Some(true),
        measured_at: None,
        input_including_cache: Some(input),
        output_including_reasoning: Some(2),
    }
}

#[test]
fn independent_usage_is_measured_once_without_fabricating_response_or_missing_usage_counts() {
    let mut fixture = WriterArchive::new();
    let mut item = message(
        "item",
        "observed",
        Role::Assistant,
        T0,
        vec![Block::Text {
            text: "synthetic output item".into(),
        }],
    );
    item.model = Some("gpt-6.1-sol".into());
    item.production.response_boundary_unknown = Some(true);
    let mut child = message(
        "native-tool",
        "observed",
        Role::Assistant,
        T0 + 1,
        vec![Block::Text {
            text: "synthetic tool output".into(),
        }],
    );
    child.prompt_kind = Some(PromptKind::Harness);
    let mut unconfirmed = measured("uncertain", 90);
    unconfirmed.measured_completion = None;
    fixture.write_output(
        "input",
        "codex",
        "/synthetic/rollout.jsonl",
        Output {
            sessions: vec![Session::new(sid("observed"), SessionKind::Main)],
            messages: vec![
                MessageRow {
                    response: None,
                    page_text: false,
                    id_kind: polylogue_model::IdKind::Native,
                    offset: 0,
                    end: 1,
                    message: item,
                    attributes: Default::default(),
                },
                MessageRow {
                    response: None,
                    page_text: false,
                    id_kind: polylogue_model::IdKind::Native,
                    offset: 1,
                    end: 2,
                    message: child,
                    attributes: Default::default(),
                },
            ],
            events: vec![
                event("usage_report", T0 + 2, measured("original", 10)),
                event("usage_report", T0 + DAY + 3, measured("original", 10)),
                event("usage_report", T0 + 4, unconfirmed),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        5,
    );
    fixture.writer.summarize().unwrap();
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let report = usage(&reader, &Selection::default()).unwrap();
    assert_eq!(report.messages, None);
    assert_eq!(report.known_response_messages, 0);
    assert_eq!(report.unknown_boundary_items, 1);
    assert_eq!(report.api_cost.unpriced_messages, 0);
    assert_eq!(report.tokens.input.unknown_messages, 0);
    assert_eq!(report.recorded_usage.observations, 2);
    assert_eq!(report.recorded_usage.measured_completion_observations, 1);
    assert_eq!(report.recorded_usage.unconfirmed_observations, 1);
    assert_eq!(report.recorded_usage.known_usage.input, Some(10));
    assert_eq!(report.recorded_usage.untimed_observations, 2);
    let daily = crate::measure::daily::daily(
        &reader,
        &Selection::default(),
        "tokens",
        &query_language::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::midnight(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(daily.days.iter().map(|d| d.1).sum::<i64>(), 12);
    assert_eq!(daily.days.len(), 1);
    assert_eq!(daily.covers, "recorded_known_values");
    assert_eq!(daily.timed_by, "source_record_time");
    assert!(daily.incomplete && daily.unknown_spend_time && daily.response_completeness_unknown);
    assert!(daily.baseline_7d.iter().all(Option::is_none));
    assert!(daily.changes.is_empty());
    let costs = crate::measure::daily::daily(
        &reader,
        &Selection::default(),
        "api_cost",
        &query_language::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::midnight(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        costs.days.iter().map(|d| d.1).sum::<i64>(),
        report.recorded_usage.known_api_cost.unwrap().nusd()
    );
    assert!(costs.incomplete);
    assert!(costs.changes.is_empty());
    let sessions = super::super::sessions(&reader, &Selection::default()).unwrap();
    assert_eq!(sessions[0].own.messages, None);
    assert_eq!(sessions[0].with_parents.messages, None);
    assert!(sessions[0].with_parents.recorded_usage.is_none());
    assert_eq!(
        fixture.rows(
            "SELECT written_by,model FROM message WHERE id='claude-code:observed-native-tool'"
        )[0]["written_by"],
        "harness"
    );
}

#[test]
fn current_quota_skips_unrelated_recent_events_and_settled_sessions() {
    use crate::read::limit::ReadLimit;

    let mut fixture = WriterArchive::new();
    fixture.events = (1..=1024)
        .map(|i| event("other", T0 - i, json!({})))
        .collect();
    fixture.write(
        "observed",
        (1..=1024)
            .map(|i| message(&format!("m{i}"), "observed", Role::User, T0 - i, vec![]))
            .collect(),
    );
    let report = QuotaReport {
        report_id: "weekly".into(),
        sample: serde_json::from_value(sample(
            "seven_day",
            10_080,
            false,
            Some(42.0),
            T0 + DAY,
            None,
        ))
        .unwrap(),
        measured_at: None,
    };
    fixture.events.push(event("quota_report", T0, report));
    fixture.write(
        "observed",
        vec![message("end", "observed", Role::User, T0, vec![])],
    );
    fixture.write(
        "latest",
        vec![quota_message(
            "claude-code:latest",
            "claude-code:latest-reading",
            "claude-opus-4-1",
            T0 + 1,
            &tokens(1, 0, None, 1),
            sample("five_hour", 300, true, Some(17.0), T0 + DAY, None),
        )],
    );
    // Older sessions of the settled origin must not cost a step per
    // session, even while another tool has no report at all.
    crate::archive::open_write(&fixture.archive.paths().index_db(), 16)
        .unwrap()
        .execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<1024)
             INSERT INTO session(id,origin,native_id,kind,commit_number,has_transcript,
                                 last_active_at,last_active_precision)
             SELECT 'claude-code:old-'||i,'claude-code','old-'||i,'main',1,1,?1-i,'ms' FROM n",
            [T0],
        )
        .unwrap();
    // With statistics the time indexes can look cheaper for both reads.
    crate::archive::open_write(&fixture.archive.paths().index_db(), 16)
        .unwrap()
        .execute_batch("ANALYZE")
        .unwrap();
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::without_deadline(Default::default());
    let reader = pool
        .checkout(crate::ConnectionClass::Ordinary, &limit)
        .unwrap();
    reader.read_position().unwrap();
    let start = limit.sqlite_steps();
    let mut cache = quota::CurrentQuotaSamples::default();
    let windows = quota::current_cached(&reader, T0 + 1, KNOWN, &mut cache).unwrap();
    let steps = limit.sqlite_steps() - start;
    assert_eq!(windows.len(), 2);
    for (window, expected) in windows.iter().zip([17.0, 42.0]) {
        assert!(
            matches!(window.state, quota::CurrentUse::Measured { used_percent, .. } if used_percent == expected)
        );
    }
    assert!(steps <= 1000, "current quota took {steps} SQLite steps");
    assert_eq!(
        quota::current_cached(&reader, T0 + 1, KNOWN, &mut cache).unwrap(),
        windows
    );
    let later = T0 + 8 * DAY;
    let expired = quota::current_cached(&reader, later, KNOWN, &mut cache).unwrap();
    assert!(
        expired
            .iter()
            .all(|w| matches!(w.state, quota::CurrentUse::NotMeasured { .. }))
    );
    assert_eq!(
        quota::current_cached(&reader, T0 + 1, KNOWN, &mut cache).unwrap(),
        windows
    );
}

#[test]
fn delayed_rate_only_snapshots_preserve_state_without_provider_time_or_window_spend() {
    let mut fixture = WriterArchive::new();
    let hour = 3_600_000;
    let sample: QuotaSample =
        serde_json::from_value(sample("codex", 300, false, Some(12.0), T0 + hour, None)).unwrap();
    let q = QuotaReport {
        report_id: "quota-state".into(),
        sample,
        measured_at: None,
    };
    fixture.write_output(
        "input",
        "codex",
        "/synthetic/rollout.jsonl",
        Output {
            sessions: vec![Session::new(sid("observed"), SessionKind::Main)],
            events: vec![
                event("quota_report", T0, q.clone()),
                event("quota_report", T0 + hour / 2, q),
                event("usage_report", T0 + 2, measured("usage", 10)),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        3,
    );
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let report = quota::quota(&reader, T0 + hour / 2, &[]).unwrap();
    let tool = &report.tools[0];
    let w = &tool.windows[0];
    assert_eq!(w.used_percent, Some(12.0));
    assert_eq!(w.resets_at, T0 + hour);
    assert_eq!(w.measured_at, None);
    assert_eq!(w.burn_percent_per_hour, None);
    assert_eq!(w.exhausted_at, None);
    assert_eq!(w.tokens_per_hour, None);
    assert_eq!(w.api_cost_per_hour, None);
    assert_eq!(w.usage, None);
    assert_eq!(tool.recorded_usage.known_usage.input, Some(10));
}

#[test]
fn followups_do_not_mark_a_call_passed_without_result() {
    let mut fixture = WriterArchive::new();
    let mut call =
        crate::fixture::writer::bash("pending", 1, T0, "synthetic", true, "unused").remove(0);
    call.production.response_boundary_unknown = Some(true);
    let mut later = message(
        "later",
        "pending",
        Role::Assistant,
        T0 + 1,
        vec![Block::Text {
            text: "synthetic child event".into(),
        }],
    );
    later.prompt_kind = Some(PromptKind::Harness);
    fixture.write("pending", vec![call, later]);
    assert_eq!(
        fixture.rows(&crate::fixture::writer::calls_with_reasons("t.at"))[0]["outcome_reason"],
        "no_result"
    );
}

#[test]
fn boundary_scope_is_not_discarded_by_a_later_time_window_with_no_recorded_items() {
    let mut fixture = WriterArchive::new();
    let unknown_id = polylogue_model::SessionId::parse("codex:observed").unwrap();
    let mut fact = event("response_boundaries_unknown", T0, json!({}));
    fact.session = Some(unknown_id.clone());
    fixture.write_output(
        "unknown",
        "codex",
        "/synthetic/rollout.jsonl",
        Output {
            sessions: vec![Session::new(unknown_id, SessionKind::Main)],
            events: vec![fact].into_iter().map(Into::into).collect(),
            ..Output::default()
        },
        1,
    );
    let known = message(
        "known",
        "known",
        Role::Assistant,
        T0,
        vec![Block::Text {
            text: "known response".into(),
        }],
    );
    fixture.write("known", vec![known]);
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let pk = |id: &str| {
        reader
            .conn()
            .unwrap()
            .query_row("SELECT pk FROM session WHERE id=?1", [id], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap()
    };
    let selection = |id: &str| Selection {
        since: Some(T0 + 1),
        ..Selection::one(pk(id))
    };
    let unknown = usage(&reader, &selection("codex:observed")).unwrap();
    assert_eq!(unknown.messages, None);
    assert_eq!(unknown.recorded_model_items, 0);
    assert_eq!(unknown.unknown_boundary_items, 0);
    assert_eq!(unknown.recorded_usage.observations, 0);
    assert!(unknown.tokens.input.response_total_unknown);
    let known = usage(&reader, &selection("claude-code:known")).unwrap();
    assert_eq!(known.messages, Some(0));
    assert_eq!(known.recorded_model_items, 0);
    assert!(!known.tokens.input.response_total_unknown);
}

#[test]
fn an_unrelated_provider_scope_does_not_taint_known_boundary_counts() {
    let mut fixture = WriterArchive::new();
    let unknown_id = polylogue_model::SessionId::parse("codex:unrelated").unwrap();
    let mut fact = event("response_boundaries_unknown", T0, json!({}));
    fact.session = Some(unknown_id.clone());
    fixture.write_output(
        "unknown",
        "codex",
        "/synthetic/rollout.jsonl",
        Output {
            sessions: vec![Session::new(unknown_id, SessionKind::Main)],
            events: vec![fact].into_iter().map(Into::into).collect(),
            ..Output::default()
        },
        1,
    );
    fixture.write(
        "known",
        vec![message(
            "known",
            "known",
            Role::Assistant,
            T0 + 1,
            vec![Block::Text {
                text: "known response".into(),
            }],
        )],
    );
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let known = usage(
        &reader,
        &Selection {
            origins: Some(vec!["claude-code".into()]),
            since: Some(T0 + 1),
            ..Selection::default()
        },
    )
    .unwrap();
    assert_eq!(known.messages, Some(1));
    assert_eq!(known.recorded_model_items, 1);
    assert!(!known.api_cost.response_total_unknown);
}

#[test]
fn complete_request_usage_keeps_its_daily_values_and_baseline() {
    let mut w = WriterArchive::new();
    let usage = Usage {
        input: Some(10),
        cached_input: Some(0),
        cache_write: Some(0),
        output: Some(2),
        reasoning: Some(0),
        ..Usage::default()
    };
    let messages = (0..8)
        .map(|n| {
            model_message(
                "claude-code:daily",
                &format!("claude-code:m{n}"),
                "gpt-6.1-sol",
                T0 + n * DAY,
                &usage,
            )
        })
        .collect();
    w.write_session(session("claude-code:daily"), messages);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let daily = crate::measure::daily::daily(
        &reader,
        &Selection::default(),
        "tokens",
        &query_language::time::DaySetting::new(
            jiff::tz::TimeZone::UTC,
            jiff::civil::Time::midnight(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(daily.days.len(), 8);
    assert!(daily.days.iter().all(|d| d.1 == 12));
    assert!(!daily.incomplete);
    assert!(!daily.response_completeness_unknown);
    assert!(!daily.unknown_spend_time);
    assert_eq!(daily.baseline_7d[7], Some(12.0));
}

/// A recorded usage report naming a model the catalog does not know is
/// unpriced, and the measure names that model with its observation count.
#[test]
fn recorded_usage_names_the_models_it_could_not_price() {
    let mut fixture = WriterArchive::new();
    let mut unknown = measured("unknown-model", 7);
    unknown.model = Some("gpt-9-imaginary".into());
    fixture.write_output(
        "input",
        "codex",
        "/synthetic/rollout.jsonl",
        Output {
            sessions: vec![Session::new(sid("observed"), SessionKind::Main)],
            events: vec![
                event("usage_report", T0, measured("priced", 10)),
                event("usage_report", T0 + 1, unknown),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        2,
    );
    fixture.writer.summarize().unwrap();
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let recorded = usage(&reader, &Selection::default())
        .unwrap()
        .recorded_usage;
    assert_eq!(recorded.unpriced_observations, 1);
    assert_eq!(
        recorded.unpriced_models,
        vec![crate::measure::UnpricedModel {
            model: "gpt-9-imaginary".into(),
            reason: polylogue_model::price::Unpriced::UnknownModel,
            count: 1,
            newest_at: Some(T0 + 1),
        }]
    );
}

/// A later read takes in what was added, and gives what reading everything
/// gives, whether reports were added, came late, were removed or left the
/// span. Its cost does not follow the reports already read.
#[test]
fn quota_reports_are_read_from_where_the_last_read_ended() {
    let mut fixture = WriterArchive::new();
    let report = |id: &str, used: f64| QuotaReport {
        report_id: id.into(),
        sample: serde_json::from_value(sample(
            "seven_day",
            10_080,
            false,
            Some(used),
            T0 + 9 * DAY,
            None,
        ))
        .unwrap(),
        measured_at: None,
    };
    fixture.events = (1..=2_000)
        .map(|i| event("quota_report", T0 - i, report(&format!("old-{i}"), 10.0)))
        .collect();
    fixture.write(
        "observed",
        vec![message("start", "observed", Role::User, T0 - 1, vec![])],
    );
    let pool = fixture.reads().unwrap();
    let mut cache = quota::CurrentQuotaSamples::default();
    let used = |windows: &[quota::CurrentWindow]| {
        windows.iter().find_map(|window| match window.state {
            quota::CurrentUse::Measured { used_percent, .. } => Some(used_percent),
            _ => None,
        })
    };
    let mut read = |now: i64| {
        let reader = pool.reader().unwrap();
        let (windows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            quota::current_cached(&reader, now, KNOWN, &mut cache).unwrap()
        });
        let anew = quota::current_cached(&reader, now, KNOWN, &mut Default::default()).unwrap();
        assert_eq!(windows, anew);
        (used(&windows), steps)
    };
    let (first, whole) = read(T0);
    assert_eq!(first, Some(10.0));

    // One newer report, and one that came late.
    fixture.events = vec![
        event("quota_report", T0 + 5, report("newer", 20.0)),
        event("quota_report", T0 - 500, report("late", 90.0)),
    ];
    fixture.write(
        "observed",
        vec![message("more", "observed", Role::User, T0 + 5, vec![])],
    );
    let (added, steps) = read(T0 + 10);
    assert_eq!(added, Some(20.0));
    assert!(
        steps * 10 < whole,
        "two new reports cost {steps} steps, all of them {whole}"
    );

    // A report recorded last can describe an older provider reading.
    let mut delayed = report("delayed", 95.0);
    delayed.measured_at = Timestamp::from_unix_ms(T0 - 20);
    fixture.events = vec![event("quota_report", T0 + 8, delayed)];
    fixture.write(
        "observed",
        vec![message("delayed", "observed", Role::User, T0 + 8, vec![])],
    );
    assert_eq!(read(T0 + 10).0, Some(20.0));

    // The newest one is gone: the one before it counts again.
    crate::archive::open_write(&fixture.archive.paths().index_db(), 16)
        .unwrap()
        .execute(
            "DELETE FROM event WHERE kind='quota_report' AND at=?1",
            [T0 + 5],
        )
        .unwrap();
    assert_eq!(read(T0 + 10).0, Some(10.0));
    assert_eq!(read(T0 + 8 * DAY).0, None);
    assert_eq!(read(T0 + 10).0, Some(10.0));
}

#[test]
fn restarting_quota_opens_winners_new_events_and_changed_sessions() {
    let mut fixture = WriterArchive::new();
    let report = |i: i64, percent| QuotaReport {
        report_id: format!("reading-{i}"),
        sample: serde_json::from_value(sample(
            "seven_day",
            10_080,
            false,
            Some(percent),
            T0 + 9 * DAY,
            None,
        ))
        .unwrap(),
        measured_at: None,
    };
    fixture.events = (1..=1024)
        .map(|i| event("quota_report", T0 - i, report(i, 10.0)))
        .collect();
    // When the winning report leaves the time span, this later record
    // of an older measurement must be found again.
    let mut delayed = report(-1, 5.0);
    delayed.measured_at = Timestamp::from_unix_ms(T0 - 20);
    fixture.events.push(event("quota_report", T0, delayed));
    fixture.write(
        "observed",
        vec![message("start", "observed", Role::User, T0, vec![])],
    );
    fixture.write(
        "long",
        (0..1024)
            .map(|i| message(&format!("item-{i}"), "long", Role::User, T0 + i, vec![]))
            .collect(),
    );
    let read = |fixture: &WriterArchive, now| {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let (windows, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            quota::current_cached(&reader, now, KNOWN, &mut Default::default()).unwrap()
        });
        (windows, steps, reader.take_page_reads().unwrap())
    };
    let (first, whole, pages) = read(&fixture, T0);
    // Losing the next batch before commit must leave the previous cut intact.
    let db = crate::archive::open_write(&fixture.archive.paths().index_db(), 16).unwrap();
    let tx = db.unchecked_transaction().unwrap();
    quota::resume::save(&fixture.archive, &tx).unwrap();
    tx.rollback().unwrap();
    let (unsaved, retry, _) = read(&fixture, T0);
    assert_eq!(unsaved, first);
    assert!(retry >= whole);
    fixture.write(
        "other",
        vec![message("other", "other", Role::User, T0 - 9 * DAY, vec![])],
    );
    fixture.restart();
    let (again, restarted, reopened) = read(&fixture, T0);
    assert_eq!(again, first);
    eprintln!("quota restart full {whole}/{pages}, unchanged {restarted}/{reopened}");
    assert!(restarted * 10 < whole && reopened * 3 < pages);

    assert!(read(&fixture, T0 + 7 * DAY).0.iter().any(|w| matches!(
        w.state,
        quota::CurrentUse::Measured {
            used_percent: 5.0,
            ..
        }
    )));
    assert_eq!(read(&fixture, T0).0, first);
    fixture.events = vec![event("quota_report", T0 + 1, report(0, 25.0))];
    fixture.write(
        "observed",
        vec![message("another", "observed", Role::User, T0, vec![])],
    );
    let (delta, added, touched) = read(&fixture, T0 + 1);
    eprintln!("quota restart delta {added}/{touched}");
    assert!(delta.iter().any(|w| matches!(
        w.state,
        quota::CurrentUse::Measured {
            used_percent: 25.0,
            ..
        }
    )));
    assert!(added * 10 < whole && touched * 3 < pages);

    let mut changed = message("changed", "long", Role::Assistant, T0 + 2, vec![]);
    changed.production.quota = Some(report(0, 75.0).sample);
    fixture.write("long", vec![changed]);
    let (updated, changed_steps, changed_pages) = read(&fixture, T0 + 2);
    eprintln!("quota restart long session changed {changed_steps}/{changed_pages}");
    assert!(updated.iter().any(|w| matches!(
        w.state,
        quota::CurrentUse::Measured {
            used_percent: 75.0,
            ..
        }
    )));

    // A cached winner is invalid once removed, even though its event key
    // lies below the high-water mark. A malformed record also falls back.
    db.execute(
        "DELETE FROM event WHERE kind='quota_report' AND at=?1",
        [T0 + 1],
    )
    .unwrap();
    let (after_delete, checked, _) = read(&fixture, T0 + 2);
    assert!(checked > added * 10);
    db.execute(
        "UPDATE meta SET value=substr(value,1,80) WHERE key='quota_rows_v1'",
        [],
    )
    .unwrap();
    assert_eq!(read(&fixture, T0 + 2).0, after_delete);
}
