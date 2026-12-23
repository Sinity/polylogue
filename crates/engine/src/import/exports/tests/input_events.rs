use super::*;

fn events(w: &ClaudeHome) -> Vec<serde_json::Value> {
    w.reads()
        .reader()
        .unwrap()
        .query(
            "SELECT e.id,e.kind,p.source_start,p.source_start+p.source_length AS source_end,
                    pl_text_at(pl_group_body(g.body,g.at,g.length),p.content_start+p.content_length,p.data_length) AS data,
                    i.id AS input
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk
             JOIN input_key i ON i.pk=p.input_pk JOIN content_group g ON g.id=p.content_group
             ORDER BY p.source_start,e.kind,e.id",
            &[],
        )
        .unwrap()
}

#[test]
fn malformed_observer_suffix_reports_unreadable_and_keeps_the_valid_prefix() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("synthetic.atof.jsonl");
    fs::write(&path,b"{\"atof_version\":\"0.1\",\"kind\":\"mark\",\"uuid\":\"synthetic\",\"name\":\"neutral\"}\n{").unwrap();
    let (mut e, _lock) = engine(&w, 7);
    let report = e.import(&[path]).unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert!(
        matches!(&report.readable, crate::Readable::Incomplete { pending, failed }
            if pending.is_empty() && failed.is_empty()),
        "{report:?}"
    );
    let [outcome] = report.record_outcomes.as_slice() else {
        panic!("expected one input with an unreadable record: {report:?}");
    };
    assert_eq!(outcome.records.counts.used, 1);
    assert_eq!(outcome.records.counts.unreadable, 1);
    assert!(
        outcome
            .records
            .unreadable_reasons
            .iter()
            .any(|(reason, count)| {
                reason.contains("the file ends inside its JSON") && *count == 1
            }),
        "{outcome:?}"
    );
    let rows = events(&w);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["kind"], "hermes_observer_mark");
    let data: serde_json::Value = serde_json::from_str(rows[0]["data"].as_str().unwrap()).unwrap();
    assert_eq!(data["uuid"], "synthetic");
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM session"), 0);
}
