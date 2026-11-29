use crate::fixture::writer::{WriterArchive, call, prose};
use polylogue_model::Message;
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

/// The stored values and first prompt of every session, and the same
/// computed from all the session's rows.
fn stored_and_recounted(archive: &WriterArchive) -> (Vec<Json>, Vec<Json>) {
    let stored = archive.rows(
        "SELECT s.id, v.field, v.value, v.count FROM session_field_count v JOIN session s ON s.pk = v.session_pk
         WHERE v.count > 0
         UNION ALL SELECT s.id, 'first prompt', f.message_pk, NULL FROM session_first_prompt f
         JOIN session s ON s.pk = f.session_pk
         ORDER BY 1, 2, 3",
    );
    let recounted = archive.rows(
        "SELECT s.id, 'model' AS field, m.model AS value, count(*) AS count FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE m.model IS NOT NULL AND m.model <> '' GROUP BY s.id, m.model
         UNION ALL SELECT s.id, 'tool', t.tool, count(*) FROM tool_call t JOIN session s ON s.pk = t.session_pk
         GROUP BY s.id, t.tool
         UNION ALL SELECT s.id, 'first prompt', (SELECT m.pk FROM message m WHERE m.session_pk = s.pk
           AND m.written_by = 'human' AND m.prompt_kind = 'prose'
           AND EXISTS (SELECT 1 FROM block b JOIN text t ON t.id = b.text_id WHERE b.message_pk = m.pk AND b.kind = 'text')
           ORDER BY m.session_order, m.id LIMIT 1), NULL FROM session s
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
    // A session that starts with calls has no typed prompt until one comes.
    archive.write("s", modelled("s", 1, "Read", "model-a"));
    check(&archive, "a first call");
    let stored = archive.rows("SELECT message_pk FROM session_first_prompt");
    assert_eq!(stored, [json!({"message_pk": null})]);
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
    // A rewrite of a stored message takes away what it contributed.
    let mut rewritten = modelled("s", 2, "Grep", "model-c");
    rewritten.extend(prose("s", 0, 50, "an earlier prompt"));
    archive.write_snapshot("s", rewritten);
    check(&archive, "a rewrite");
    let counts = archive.rows(
        "SELECT v.field, v.value, v.count FROM session_field_count v JOIN session s ON s.pk = v.session_pk
         WHERE s.id LIKE '%:s' AND v.count > 0 ORDER BY 1, 2",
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
    assert_eq!(
        gone,
        [
            json!({"value": "Bash", "count": 0}),
            json!({"value": "model-b", "count": 0})
        ],
        "a value the session no longer has keeps its row at 0"
    );
}
