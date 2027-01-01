use crate::fixture::writer::{WriterArchive, call, prose};
use polylogue_model::{Block, Message};
use serde_json::{Value as Json, json};

/// A call message naming `model`, with its result.
fn modelled(session: &str, n: u32, tool: &str, model: &str) -> Vec<Message> {
    let mut messages = call(
        session,
        n,
        100 + i64::from(n) * 10,
        tool,
        None,
        Json::Null,
        Ok("done"),
    );
    messages[0].model = Some(model.into());
    messages
}

/// The stored values of every session and an independent recount.
fn stored_and_recounted(archive: &WriterArchive) -> (Vec<Json>, Vec<Json>) {
    let stored = archive.rows(
        "SELECT s.id, v.field, v.value, v.count FROM session_field_count v JOIN session s ON s.pk = v.session_pk
         ORDER BY 1, 2, 3",
    );
    let recounted = archive.rows(
        "SELECT s.id, 'model' AS field, m.model AS value, count(*) AS count FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE m.model IS NOT NULL AND m.model <> '' GROUP BY s.id, m.model
         UNION ALL SELECT s.id, 'tool', t.tool, count(*) FROM tool_call t JOIN session s ON s.pk = t.session_pk
         WHERE t.tool IS NOT NULL GROUP BY s.id, t.tool
         UNION ALL SELECT s.id, iif(m.at IS NULL,'own_undated','own'), json_array(m.role,m.model), count(*)
         FROM message m JOIN session s ON s.pk=m.session_pk
         WHERE m.duplicate_of IS NULL AND coalesce(m.on_active_path,1)=1
         GROUP BY s.id,m.role,m.model,m.at IS NULL
         UNION ALL SELECT s.id,
            iif(count(*)=count(*) FILTER(WHERE m.at IS NOT NULL AND m.at_precision='instant' AND m.at_until IS NULL),'own_span','own_window'),
            json_array(min(m.at),max(coalesce(m.at_until-1,m.at))),1
         FROM message m JOIN session s ON s.pk=m.session_pk
         WHERE m.duplicate_of IS NULL AND coalesce(m.on_active_path,1)=1
         GROUP BY s.id HAVING count(m.at)>0
         ORDER BY 1, 2, 3",
    );
    (stored, recounted)
}

#[test]
fn stored_values_equal_a_recount_at_each_checkpoint() {
    let mut archive = WriterArchive::new();
    let check = |archive: &WriterArchive, step: &str| {
        let (stored, recounted) = stored_and_recounted(archive);
        assert_eq!(stored, recounted, "after {step}");
    };
    archive.write("s", modelled("s", 1, "Read", "model-a"));
    check(&archive, "a first call");
    archive.write("s", modelled("s", 2, "Bash", "model-b"));
    archive.write("s", prose("s", 3, 500, "a typed prompt"));
    check(&archive, "appends");
    let index =
        crate::archive::open_write(&archive.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    assert_eq!(
        index
            .execute(
                "DELETE FROM session_field_count WHERE field='model' AND value='model-a'",
                []
            )
            .unwrap(),
        1
    );
    drop(index);
    archive.write("s", modelled("s", 4, "Read", "model-a"));
    check(&archive, "an append after a stored value went missing");
    archive.write("t", prose("t", 1, 100, "another session"));
    check(&archive, "a second session");
    let mut unnamed = call("t", 2, 200, "Read", None, Json::Null, Ok("done"));
    let Block::ToolCall { tool, .. } = &mut unnamed[0].blocks[0] else {
        panic!("expected a tool call");
    };
    *tool = None;
    archive.write("t", unnamed);
    check(&archive, "an unnamed call");
    // A rewrite of a stored message takes away what it contributed.
    let mut rewritten = modelled("s", 2, "Grep", "model-c");
    rewritten.extend(prose("s", 0, 50, "an earlier prompt"));
    archive.write_snapshot("s", rewritten);
    check(&archive, "a rewrite");
    let counts = archive.rows(
        "SELECT v.field, v.value, v.count FROM session_field_count v JOIN session s ON s.pk = v.session_pk
         WHERE s.id = 'claude-code:s' AND v.field IN ('tool','model') ORDER BY 1, 2",
    );
    assert_eq!(
        counts,
        [
            json!({"field": "model", "value": "model-a", "count": 2}),
            json!({"field": "model", "value": "model-c", "count": 1}),
            json!({"field": "tool", "value": "Grep", "count": 1}),
            json!({"field": "tool", "value": "Read", "count": 2}),
        ]
    );
    let gone = archive.rows(
        "SELECT v.value, v.count FROM session_field_count v WHERE v.value IN ('Bash', 'model-b') ORDER BY 1",
    );
    assert!(gone.is_empty(), "{gone:?}");
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(
        reader
            .completion_values("model", "model-b")
            .unwrap()
            .is_empty()
    );
    for (field, prefix) in [("tool", "Bash"), ("own", ""), ("own_span", "")] {
        assert!(reader.completion_values(field, prefix).unwrap().is_empty());
    }
    assert_eq!(
        reader.completion_values("tool", "Gre").unwrap(),
        [crate::completion::ValueCount {
            value: "Grep".into(),
            count: 1
        }]
    );
    let clock =
        crate::fixture::options::query_options("2026-01-01T00:00:00Z", "UTC", 4, &["claude-code"])
            .clock;
    let fields = reader
        .session_fields(
            &crate::fixture::writer::sid("s"),
            crate::selection::SESSION_RESPONSE_FIELDS,
            &clock,
        )
        .unwrap();
    assert_eq!(fields[0].value, "model-a");
}

#[test]
fn session_model_uses_a_proven_majority_and_recounts_when_uncertain() {
    use rusqlite::StatementStatus;

    let mut archive = WriterArchive::new();
    let messages = |start: u32, n: u32, model: &str| {
        (start..start + n)
            .map(|i| {
                let mut m = prose("s", i, i64::from(i), "message").pop().unwrap();
                m.model = Some(model.into());
                m
            })
            .collect()
    };
    let project = |archive: &WriterArchive, expected: &str| {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let sql = format!("SELECT {} FROM session s", crate::session_sql::model("s"));
        let mut statement = conn.prepare(&sql).unwrap();
        let model: String = statement.query_row([], |r| r.get(0)).unwrap();
        assert_eq!(model, expected);
        statement.get_status(StatementStatus::VmStep)
    };
    archive.write("s", messages(1, 128, "named"));
    let steps = project(&archive, "named");
    assert!(steps < 200, "{steps} steps for a session with a majority");

    // Completion omits the empty name. It still participates in the
    // projection, including while the old majority is awaiting refresh.
    archive.write_underived("s", messages(129, 129, ""));
    project(&archive, "");
    archive.writer.summarize().unwrap();
    project(&archive, "");
}
