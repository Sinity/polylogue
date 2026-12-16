use super::*;
use polylogue_testkit::{
    ClaudeHome, claude_assistant as assistant, claude_user as user, delete_index,
};
use std::collections::BTreeMap;

/// A Claude Code record without a `uuid`, so its message is named by its
/// content.
pub(super) fn unnamed(session: &str, text: &str) -> String {
    format!(
        "{}\n",
        serde_json::json!({
            "type": "user", "sessionId": session, "timestamp": "2026-03-01T10:00:05Z",
            "message": {"role": "user", "content": text}
        })
    )
}

/// A capture log holding one capture per entry, each with these turns.
pub(super) fn capture_log(captures: &[&[&str]]) -> Vec<u8> {
    let mut log = polylogue_model::capture_log::MAGIC.to_vec();
    for turns in captures {
        let payload = serde_json::to_vec(&serde_json::json!({
            "polylogue_capture_kind": "browser_llm_session", "schema_version": 1,
            "provenance": {"captured_at": "2026-10-01T00:00:00Z"},
            "session": {"provider": "gemini", "provider_session_id": "same",
                "turns": turns.iter().enumerate().map(|(n, text)| serde_json::json!({
                    "provider_turn_id": format!("t{n}"),
                    "role": if n % 2 == 0 { "user" } else { "assistant" },
                    "text": text,
                })).collect::<Vec<_>>()}
        }))
        .unwrap();
        log.extend(polylogue_model::capture_log::Header::of(&payload).encode());
        log.extend(payload);
    }
    log
}

/// The text a `text` row names: its group's decoded bytes at its start and
/// length.
fn grouped_text(
    row: &rusqlite::Row<'_>,
    names: &[String],
    group: usize,
) -> rusqlite::Result<rusqlite::types::Value> {
    let at = |column: &str| names.iter().position(|name| name == column).unwrap();
    let body: Vec<u8> = row.get(group)?;
    let start = usize::try_from(row.get::<_, i64>(at("start"))?).unwrap();
    let length = usize::try_from(row.get::<_, i64>(at("length"))?).unwrap();
    let decoded = zstd::stream::decode_all(body.as_slice()).unwrap();
    Ok(rusqlite::types::Value::Text(
        String::from_utf8(decoded[start..start + length].to_vec()).unwrap(),
    ))
}

/// The content a row names: its group's decoded bytes at its start, for its
/// length and its data's.
fn grouped_piece(
    row: &rusqlite::Row<'_>,
    names: &[String],
    group: usize,
) -> rusqlite::Result<rusqlite::types::Value> {
    let at = |column: &str| names.iter().position(|name| name == column);
    let body: Vec<u8> = row.get(group)?;
    let start = usize::try_from(row.get::<_, i64>(at("content_start").unwrap())?).unwrap();
    let mut length = usize::try_from(row.get::<_, i64>(at("content_length").unwrap())?).unwrap();
    if let Some(data) = at("data_length") {
        length += row.get::<_, Option<i64>>(data)?.unwrap_or(0) as usize;
    }
    let decoded = zstd::stream::decode_all(body.as_slice()).unwrap();
    Ok(rusqlite::types::Value::Blob(
        decoded[start..start + length].to_vec(),
    ))
}

/// Every row of every table, sorted, with local keys resolved to semantic
/// identities. The full payload and every reference remain compared.
/// Wire-shape records are compared by what it says and the chain it cites, not
/// by the byte ranges it was read in or the revisions it took them at
/// ([`READ_RANGES`]). A status count no chain has reads as absent.
pub(super) fn dump(w: &ClaudeHome) -> BTreeMap<String, Vec<String>> {
    // The store's read connection: content groups are read through its
    // functions.
    let conn = polylogue_store::archive::open_read(&w.index_db()).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap(),
        0
    );
    let tables: Vec<String> = conn
        // The field shapes are views over each parse's packed row.
        .prepare("SELECT name FROM sqlite_schema WHERE (type = 'table' OR (type = 'view' AND name LIKE 'field_shape%')) AND name NOT LIKE 'sqlite_%' ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let mut out = BTreeMap::new();
    for table in tables {
        let statement = conn.prepare(&format!("SELECT * FROM \"{table}\"")).unwrap();
        let names: Vec<String> = statement
            .column_names()
            .into_iter()
            .map(str::to_owned)
            .collect();
        let columns = names.iter().map(|name| {
            if matches!(table.as_str(), "field_shape" | "field_shape_type") && matches!(name.as_str(), "first_position" | "last_position") {
                // The chain the occurrence record cites, not the read range it took.
                format!("(SELECT json_extract(r.occurrence,'$.chain') FROM field_shape_occurrence r WHERE r.input_pk=t.input_pk AND r.chain=t.chain AND r.parser_version=t.parser_version AND r.position=t.\"{name}\") AS \"{name}\"")
            } else if let Some(natural) = natural_key(&table, name) {
                // Row keys are local to an index; what they name is compared
                // (docs/architecture.md, the record and the index).
                format!("{natural} AS \"{name}\"")
            } else if table == "wire_occurrence" && name == "position" {
                "NULL".to_owned()
            } else if table == "wire_occurrence" && name == "occurrence" {
                "json_extract(t.occurrence,'$.chain') AS occurrence".to_owned()
            } else if table == "text" && name == "group_id" {
                // Which group holds a text's bytes follows the steps that wrote
                // it (docs/archive.md, evolution); readers see only the text.
                "(SELECT pl_group_body(g.body,g.at,g.length) FROM content_group g WHERE g.id=t.group_id) AS group_id".to_owned()
            } else if name == "content_group" {
                // Likewise where a parse's content lies: its bytes are
                // compared.
                "(SELECT pl_group_body(g.body,g.at,g.length) FROM content_group g WHERE g.id=t.content_group) AS content_group"
                    .to_owned()
            } else if table == "wire_parse" && name == "state" {
                format!("json_remove(t.state,{}) AS state", READ_RANGES.iter().map(|key| format!("'$.{key}'")).collect::<Vec<_>>().join(","))
            } else { format!("t.\"{name}\"") }
        }).collect::<Vec<_>>().join(",");
        let mut statement = conn
            .prepare(&format!("SELECT {columns} FROM \"{table}\" t"))
            .unwrap();
        let mut rows: Vec<String> = statement
            .query_map([], |row| {
                let mut text = String::new();
                for (n, name) in names.iter().enumerate() {
                    let column = |(t, c): &(&str, &str)| {
                        (*t == "*" || *t == table.as_str()) && *c == name.as_str()
                    };
                    if WRITE_COUNTER_VALUES.iter().any(&column) || WRITE_ORDER.iter().any(&column) {
                        continue;
                    }
                    if table == "text" && matches!(name.as_str(), "start" | "length") {
                        continue;
                    }
                    if matches!(
                        name.as_str(),
                        "content_start" | "content_length" | "data_length"
                    ) {
                        continue;
                    }
                    let mut value: rusqlite::types::Value = row.get(n)?;
                    if table == "text" && name == "group_id" {
                        value = grouped_text(row, &names, n)?;
                    }
                    if name == "content_group" {
                        value = grouped_piece(row, &names, n)?;
                    }
                    if table == "parse_state" && name == "resume" {
                        value = resume_without_read_range(value);
                    }
                    text.push_str(&format!("{name}={value:?};"));
                }
                Ok(text)
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        if table == "content_group" {
            // Compared through the text rows above.
            continue;
        }
        if table == "meta" {
            rows.retain(|row| {
                !CREATED_WITH_THE_INDEX
                    .iter()
                    .any(|key| row.starts_with(key))
            });
        }
        rows.sort();
        if table == "wire_occurrence" {
            // One row per chain cited, however many ranges read it.
            rows.dedup();
        }
        if table == "parse_status_count" {
            // Readers count only statuses some chain has (read.rs).
            rows.retain(|row| !row.ends_with("n=Integer(0);"));
        }
        out.insert(table, rows);
    }
    out
}

/// Columns holding values of the commit number rather than content: which
/// write committed a row, last changed a session, or last derived or indexed
/// it. A copy and a parse are different writes.
const WRITE_COUNTER_VALUES: &[(&str, &str)] = &[
    ("*", "committed"),
    ("*", "commit_number"),
    ("session", "changed"),
    ("session", "summary_changed"),
];
/// Values that follow the order of writes: local row keys whose references
/// are resolved by [`natural_key`], and the state of a
/// session's transcript lines, whose rewrite counter moves each time its
/// lines are rewritten and which readers compare only with its own earlier
/// value (docs/transcripts.md); the lines themselves are compared. A line's
/// session order is its row's place in the session, which names the row's input
/// by its ID, as `message.session_order` does. A copy is written after the newer chain's parse, where a
/// parse of the older chain would have come before it. A parse incarnation
/// fences late writers in one index. The checkpoint itself is compared.
const WRITE_ORDER: &[(&str, &str)] = &[
    ("block", "pk"),
    ("session", "pk"),
    ("message", "pk"),
    ("message_parse", "pk"),
    ("tool_call", "pk"),
    ("event", "pk"),
    ("event_parse", "pk"),
    ("link", "pk"),
    ("document", "pk"),
    ("text", "id"),
    ("input_ref", "pk"),
    ("transcript_state", "state"),
    ("parse_state", "incarnation"),
    ("transcript_line", "session_order"),
];

/// The natural key a column holding a local row key names.
fn natural_key(table: &str, column: &str) -> Option<String> {
    Some(match column {
        "session_pk" if table != "session" => {
            "(SELECT x.id FROM session x WHERE x.pk=t.session_pk)".to_owned()
        }
        "message_pk" => "(SELECT x.id FROM message x WHERE x.pk=t.message_pk)".to_owned(),
        "statement_pk" if matches!(table, "message" | "message_route") =>
            "(SELECT json_array(i.id, p.chain, p.message_id, p.session_id)
              FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
              WHERE p.pk=t.statement_pk)".to_owned(),
        "statement_pk" if table == "event" =>
            "(SELECT json_array(i.id, p.chain, p.event_id)
              FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
              WHERE p.pk=t.statement_pk)".to_owned(),
        "text_id" => "(SELECT hex(x.hash) FROM text x WHERE x.id=t.text_id)".to_owned(),
        "text_keys" if matches!(table, "message_parse" | "document_parse") =>
            "(SELECT json_group_object(k.key, hex(x.hash) ORDER BY CAST(k.key AS INTEGER))
              FROM json_each(t.text_keys) k LEFT JOIN text x ON x.id=k.value)".to_owned(),
        "input_pk" => "(SELECT x.id FROM input_key x WHERE x.pk=t.input_pk)".to_owned(),
        "call_block_pk" => "(SELECT m.id||'/'||b.position FROM block b JOIN message m ON m.pk=b.message_pk WHERE b.pk=t.call_block_pk)".to_owned(),
        "event_pk" => "(SELECT x.id FROM event x WHERE x.pk=t.event_pk)".to_owned(),
        "document_pk" => "(SELECT x.id FROM document x WHERE x.pk=t.document_pk)".to_owned(),
        _ => return None,
    })
}
/// Fields of a parse's wire-shape record that note the ranges it was read
/// in: the occurrences of its first and latest read ranges (each a range and
/// the revision it was taken at) and the latest range's bounds and hash,
/// which let a range read again be recognized. A copied reading carries the
/// newer chain's read ranges over the shared bytes, retaken for its own
/// chain's revisions (docs/archive.md, versioned rows), where a parse of the
/// chain alone reads other ranges and so cites other revisions; what they
/// recorded is compared in full.
const READ_RANGES: &[&str] = &["first", "last", "last_start", "last_end", "last_hash"];

/// A parser checkpoint as JSON text, without the position its last read
/// range started at (the base of the parser context changes it carries),
/// which is where the chain's parse last stopped and went on, not what it
/// read.
fn resume_without_read_range(value: rusqlite::types::Value) -> rusqlite::types::Value {
    let rusqlite::types::Value::Blob(compressed) = &value else {
        return value;
    };
    let mut checkpoint: serde_json::Value =
        serde_json::from_slice(&zstd::decode_all(&compressed[..]).unwrap()).unwrap();
    if let Some(context) = checkpoint
        .pointer_mut("/_polylogue_context")
        .and_then(serde_json::Value::as_object_mut)
    {
        context.remove("base");
    }
    rusqlite::types::Value::Text(checkpoint.to_string())
}

/// Rows of `meta` that are the commit number itself or identities each index
/// is given when it is created.
const CREATED_WITH_THE_INDEX: &[&str] = &[
    "key=Text(\"write_counter\")",
    "key=Text(\"generation\")",
    "key=Text(\"cursor_key\")",
    "key=Text(\"search_files\")",
];

/// A rebuild reads identical line inputs once and retains the older
/// chain's independent reading and source evidence (docs/archive.md, parses).
#[test]
fn a_rebuild_reuses_identical_line_inputs_and_keeps_each_reading() {
    fault::clear();
    let w = ClaudeHome::new();
    // `a`, `b`, `a`, `b`: the repeats continue the chain of the same bytes,
    // so each input has two chains. `a` has a message named by its content
    // that `b`, the latest chain, no longer holds.
    let a = user("u1", "same", "first prompt")
        + &assistant("a1", "same", "first answer")
        + &unnamed("same", "only in a")
        + &user("u2", "other", "another session");
    let b = user("u1", "same", "first prompt")
        + &assistant("a1", "same", "edited answer")
        + &unnamed("same", "only in b");
    let path = w.file("same.jsonl");
    let metadata_path = w.file("metadata.jsonl");
    // The finished answer in the latest chain supplies the blocks. A
    // streaming copy with the same blocks supplies the model and usage.
    let mut metadata: serde_json::Value =
        serde_json::from_str(&assistant("a1", "same", "edited answer")).unwrap();
    metadata["message"]["stop_reason"] = serde_json::Value::Null;
    metadata["message"]["model"] = serde_json::json!("fixture-model");
    metadata["message"]["usage"] = serde_json::json!({"input_tokens": 7});
    let metadata = format!("{metadata}\n");
    // A browser capture log whose captures hold different turns.
    let log = w
        .config(64 << 20)
        .spool_dir("browser-capture")
        .join("gemini/same.json");
    fs::create_dir_all(log.parent().unwrap()).unwrap();
    let captured_a = capture_log(&[&["a question", "an answer"]]);
    let captured_b = capture_log(&[&["a question"], &["a question", "another answer"]]);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        for (bytes, captured) in [
            (&a, &captured_a),
            (&b, &captured_b),
            (&a, &captured_a),
            (&b, &captured_b),
        ] {
            fs::write(&path, bytes).unwrap();
            fs::write(&log, captured).unwrap();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        }
        fs::write(&metadata_path, &metadata).unwrap();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    assert_eq!(
        w.count("SELECT count(*) AS n FROM (SELECT DISTINCT input, chain FROM inputs.revision)"),
        5
    );
    let input_at = |path: &std::path::Path| {
        let rows =
            w.read(|reader| {
                reader.query(
                "SELECT DISTINCT input FROM inputs.observation WHERE path_bytes=CAST(?1 AS BLOB)",
                &[polylogue_store::SqlValue::Text(path.to_str().unwrap().to_owned())],
            )
            });
        assert_eq!(rows.len(), 1);
        rows[0]["input"].as_str().unwrap().to_owned()
    };
    let transcript = input_at(&path);
    let metadata_input = input_at(&metadata_path);
    let history = || {
        let routes = w.read(|reader| {
            reader.query(
                "SELECT 'selected' AS field_group,i.id AS input,p.chain,p.message_id,p.session_id
                 FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk WHERE m.id='claude-code:a1'
                 UNION ALL
                 SELECT r.field_group,i.id,p.chain,p.message_id,p.session_id
                 FROM message m JOIN message_route r ON r.message_pk=m.pk
                 JOIN message_parse p ON p.pk=r.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk WHERE m.id='claude-code:a1'
                 ORDER BY field_group",
                &[],
            )
        });
        let source = |field_group, input: &str, chain| {
            serde_json::json!({"field_group": field_group, "input": input, "chain": chain,
                "message_id": "claude-code:a1", "session_id": "claude-code:same"})
        };
        assert_eq!(
            routes,
            [
                source("model", &metadata_input, 1),
                source("selected", &transcript, 2),
                source("usage", &metadata_input, 1),
            ]
        );
        assert_eq!(
            w.count(
                "SELECT count(*) AS n FROM message m JOIN message_parse p ON p.message_pk=m.pk
                 JOIN json_each(p.text_keys) k JOIN text t ON t.id=k.value
                 WHERE m.id='claude-code:a1' AND k.key='0'"
            ),
            3,
            "the selected, older and donor statements each retain their text"
        );
        let mut all = dump(&w);
        [
            "event",
            "event_parse",
            "message",
            "message_parse",
            "message_route",
            "parse_state",
            "session_parse",
            "field_shape",
            "field_shape_type",
        ]
        .into_iter()
        .map(|table| (table, all.remove(table).unwrap()))
        .collect::<BTreeMap<_, _>>()
    };
    let incremental = history();
    let rebuild = || {
        let (archive, lock) = polylogue_store::Archive::open_or_create(&w.root).unwrap();
        let mut config = w.config(64 << 20);
        config.workers = 1;
        config.captures = false;
        (
            polylogue_engine::Engine::new(config, archive).unwrap(),
            lock,
        )
    };
    delete_index(&w.root);
    fault::clear();
    let (mut engine, lock) = rebuild();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    drop(engine);
    drop(lock);
    let saved = (a.len() + b.len()) as u64;
    let independent = (captured_a.len() + captured_b.len() + metadata.len()) as u64;
    assert_eq!(pass.bytes_read, saved + independent);
    // All the indexed appearances, including older-only messages and shape
    // records, still belong to their original chains.
    assert_eq!(history(), incremental);
    assert_eq!(
        w.count(
            "SELECT count(DISTINCT chain) AS n FROM message_parse WHERE message_id LIKE '%u1%'"
        ),
        2
    );

    // A rebuild whose second parse fails keeps what it committed; the next
    // start reads only what is left and ends with the same index.
    delete_index(&w.root);
    fault::arm("parse", "", Action::Fail, 1, 1);
    {
        let (mut engine, _lock) = rebuild();
        let failed = engine.run_until_idle().unwrap();
        assert_eq!(failed.errors.len(), 1, "{failed:?}");
        assert!(
            failed.errors[0]
                .to_string()
                .contains("injected fault at parse"),
            "{failed:?}"
        );
    }
    fault::clear();
    let (mut engine, _lock) = rebuild();
    let resumed = engine.run_until_idle().unwrap();
    assert!(resumed.errors.is_empty(), "{:?}", resumed.errors);
    assert!(resumed.bytes_read < pass.bytes_read, "{resumed:?}");
    assert_eq!(history(), incremental);
}

/// A file reverts from `abX` to a longer version of `abc`. The subsequent
/// append gives the same summaries whether the index was rebuilt or kept,
/// and leaves the diverging record in its own older chain.
#[test]
fn a_reverted_input_appends_identically_after_a_rebuild() {
    let base = user("a", "revert", "First prompt") + &user("b", "revert", "Second prompt");
    let first = base.clone() + &user("c", "revert", "Original branch");
    let diverged = base + &user("different", "revert", "Older branch kept");
    let restored = first.clone() + &user("d", "revert", "Restored branch continued");
    let next =
        user("e", "revert", "Appended prompt") + &assistant("f", "revert", "Appended answer");

    let read = |rebuild: bool| {
        let home = ClaudeHome::new();
        {
            let (mut engine, _lock) = home.engine(64 << 20);
            for version in [&first, &diverged, &restored] {
                fs::write(home.file("revert.jsonl"), version).unwrap();
                let pass = engine.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{pass:?}");
            }
        }
        if rebuild {
            delete_index(&home.root);
            let (mut engine, _lock) = home.engine(64 << 20);
            engine.config.captures = false;
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{pass:?}");
        }

        home.append("revert.jsonl", &next);
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(home.count("SELECT count(*) AS n FROM parse_state"), 3);
        assert_eq!(
            home.count(
                "SELECT chain AS n FROM message_parse WHERE message_id = 'claude-code:different'"
            ),
            2,
        );
        let mut texts = home.texts("revert");
        texts.sort();
        assert_eq!(
            texts,
            [
                "Appended answer",
                "Appended prompt",
                "First prompt",
                "Older branch kept",
                "Original branch",
                "Restored branch continued",
                "Second prompt",
            ]
        );
        let summary = home.read(|reader| {
            reader.query(
                "SELECT prompt_title, message_count, human_prompt_count, word_count,
                started_at, last_active_at
             FROM session WHERE id = 'claude-code:revert'",
                &[],
            )
        });
        assert_eq!(summary[0]["prompt_title"].as_str(), Some("First prompt"));
        assert_eq!(summary[0]["message_count"].as_i64(), Some(7));
        summary
    };
    assert_eq!(read(false), read(true));
}

/// A transcript line names its message or event by content, not by the row
/// key the order of writes gave it (docs/transcripts.md, transcript lines:
/// an entry is a function of its message or event alone), so two archives
/// that read the same inputs in opposite orders hold the same lines.
#[test]
fn transcript_lines_are_the_same_whatever_order_inputs_arrive_in() {
    fault::clear();
    let transcript = user("u1", "same", "first prompt") + &assistant("a1", "same", "an answer");
    let captured = capture_log(&[&["a question", "another answer"]]);
    let read = |transcript_first: bool| {
        let w = ClaudeHome::new();
        let path = w.file("same.jsonl");
        let log = w
            .config(64 << 20)
            .spool_dir("browser-capture")
            .join("gemini/same.json");
        fs::create_dir_all(log.parent().unwrap()).unwrap();
        let (mut engine, _lock) = w.engine(64 << 20);
        let mut writes = [(&path, transcript.as_bytes()), (&log, &captured[..])];
        if !transcript_first {
            writes.reverse();
        }
        for (at, bytes) in writes {
            fs::write(at, bytes).unwrap();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        }
        drop(engine);
        let conn = rusqlite::Connection::open(w.index_db()).unwrap();
        let messages: Vec<String> = conn
            .prepare("SELECT id FROM message ORDER BY pk")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        (messages, dump(&w).remove("transcript_line").unwrap())
    };
    let (transcript_keys, transcript_first) = read(true);
    let (log_keys, log_first) = read(false);
    // The input read first holds the lower row keys.
    let origins = |keys: &[String]| -> Vec<String> {
        keys.iter()
            .map(|key| key.split(':').next().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        origins(&transcript_keys),
        ["claude-code", "claude-code", "gemini-app", "gemini-app"]
    );
    assert_eq!(
        origins(&log_keys),
        ["gemini-app", "gemini-app", "claude-code", "claude-code"]
    );
    // One header entry per message.
    let headers = transcript_first
        .iter()
        .filter(|row| row.contains("message_pk=Text("))
        .count();
    assert_eq!(headers, 4);
    assert_eq!(transcript_first, log_first);
}
