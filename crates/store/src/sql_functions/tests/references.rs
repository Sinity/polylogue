use rusqlite::Connection;

fn one(conn: &Connection, sql: &str, parameters: &[&str]) -> Option<String> {
    conn.query_row(sql, rusqlite::params_from_iter(parameters), |row| {
        row.get(0)
    })
    .unwrap()
}

/// docs/references.md#escapes: SQL reads a reference's parts through the
/// parser, so an ID holding a separator names its own object and no other.
#[test]
fn stored_references_are_read_by_the_one_parser() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let message = "SELECT pl_reference_message(?1)";
    let session = "SELECT pl_reference_session(?1)";
    for (sql, reference, part) in [
        (message, "message:codex:a%2E.b", Some("codex:a..b")),
        (
            message,
            "block:openai-chat:conv#3#0",
            Some("openai-chat:conv#3"),
        ),
        (message, "attachment:codex:m#2.1", Some("codex:m")),
        (
            message,
            "span:block:openai-chat:conv#3#0#c=0-4",
            Some("openai-chat:conv#3"),
        ),
        (message, "session:codex:s", None),
        (message, "not a reference", None),
        (session, "session:ai-studio:a#b", Some("ai-studio:a#b")),
        (
            session,
            "tool:ai-studio:notes#5:notes#id:3:c1a:code1",
            Some("ai-studio:notes"),
        ),
        (session, "tool:ai-studio:a%23b#c", Some("ai-studio:a#b")),
        (
            session,
            "span:tool:ai-studio:a%23b#c#u16=0-1",
            Some("ai-studio:a#b"),
        ),
        (session, "message:codex:m", None),
    ] {
        assert_eq!(
            one(&conn, sql, &[reference]).as_deref(),
            part,
            "{reference}"
        );
    }
}

#[test]
fn references_built_in_sql_print_as_the_model_prints_them() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for (sql, parameters, printed) in [
        (
            "SELECT pl_reference('message', ?1)",
            &["codex:a..b"][..],
            "message:codex:a%2E.b",
        ),
        (
            "SELECT pl_reference('annotation', ?1)",
            &["request@1"][..],
            "annotation:request%401",
        ),
        (
            "SELECT pl_reference('annotation', ?1, ?2)",
            &["request@1", "request@1.2"][..],
            "annotation:request%401@request@1.2",
        ),
        (
            "SELECT pl_reference('alternate', ?1, ?2)",
            &["r#1", "v"][..],
            "alternate:r%231@v",
        ),
    ] {
        assert_eq!(one(&conn, sql, parameters).as_deref(), Some(printed));
    }
}

/// The copied-message view renames with the writer's rule, in both of its
/// session-named forms.
#[test]
fn copied_message_ids_are_renamed_by_the_writer_rule() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let renamed = "SELECT pl_renamed_message(?1, ?2, ?3)";
    for (id, renamed_to) in [
        ("claude-code:old~3", Some("claude-code:new2~3")),
        ("ai-studio:3:old#id:1:x", Some("ai-studio:4:new2#id:1:x")),
        ("claude-code:other~3", None),
    ] {
        let origin = id.split_once(':').unwrap().0;
        assert_eq!(
            one(
                &conn,
                renamed,
                &[id, &format!("{origin}:old"), &format!("{origin}:new2")]
            )
            .as_deref(),
            renamed_to,
            "{id}"
        );
    }
}
