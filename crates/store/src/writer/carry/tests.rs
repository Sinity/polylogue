use super::*;
use crate::fixture::writer::WriterArchive;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

#[test]
fn field_only_upgrades_do_not_read_messages() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    let mut reader = pool.reader().unwrap();
    let conn = reader.conn_mut().unwrap();
    conn.authorizer(Some(|context: AuthContext<'_>| match context.action {
        AuthAction::Read {
            table_name: "message" | "message_parse",
            ..
        } => Authorization::Deny,
        _ => Authorization::Allow,
    }))
    .unwrap();
    let chains = HashSet::from([(1, 0)]);
    for name in ["claude-code", "harness-stream", "hosted-stream"] {
        let origin = polylogue_sources::origin::by_name(name).unwrap();
        for (_, changes) in origin.narrow_predecessors() {
            assert!(
                chains_stating(conn, name, &chains, &changes)
                    .unwrap()
                    .is_empty()
            );
        }
    }
}

/// Only the held user record can change its counts. The same spelling
/// under another kind, a repeated-key diagnostic and a nested leaf stay.
#[test]
fn carrying_fields_visits_stored_diagnostics_instead_of_every_read_path() {
    use crate::fixture::{steps, unknown_before, writer::prose};
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 1, 1000, "question"));
    w.writer.stop();
    let index = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let chain: Chain = index
        .query_row("SELECT input_pk, chain FROM parse_state", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .unwrap();

    // Real declaration and held bits, as if the previous parser did
    // not yet read isMeta. Compare with the new parser's own answer.
    let parser = polylogue_sources::claude_code::open("s.jsonl".as_ref()).unwrap();
    let bytes = br#"{"type":"user","uuid":"u","sessionId":"s","isMeta":false,"message":{"role":"user","content":"question"}}
"#;
    let (steps_now, _) = parser.steps(None, bytes, 0, true).unwrap();
    let held = &steps_now[0].counts.held_fields;
    assert_eq!(held.len(), 1);
    crate::unexpected_fields::write_held(&index, chain.0, chain.1, &held[0]).unwrap();
    unknown_before(&w.archive, "claude-code", "user", &["/isMeta"]).unwrap();
    for item in [
        "field:user.isMeta",
        "field:user.isMeta.extra",
        "field:user.isMeta (repeated key; earlier value)",
        "field:assistant.isMeta",
        "fault:user.isMeta",
    ] {
        index.execute(
            "INSERT INTO parse_unused(input_pk,chain,origin,item,count) VALUES(?1,?2,'claude-code',?3,1)",
            params![chain.0, chain.1, item],
        ).unwrap();
    }
    // A long tail of unrelated kinds should cost neither a scan nor deletes.
    index
        .execute(
            "INSERT INTO parse_unused(input_pk,chain,origin,item,count)
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<500)
         SELECT ?1,?2,'claude-code','field:widget.' || i,1 FROM n",
            params![chain.0, chain.1],
        )
        .unwrap();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let (_, changes) = origin.narrow_predecessors().next().unwrap();
    let fields: Vec<_> = changes
        .iter()
        .flat_map(|change| change.fields)
        .map(|&(counted, fields)| FieldChange::new(counted, fields))
        .collect();
    let user = fields.iter().find(|f| f.kind == "user").unwrap();
    let totals = || {
        index
            .prepare("SELECT item,count FROM capture_total ORDER BY item")
            .unwrap()
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    };
    // Control: just the former deletes, even before charging for the
    // restatement and writes that both versions need.
    index.execute_batch("SAVEPOINT control").unwrap();
    let (_, deletes) = steps(&index, |conn| {
        for path in user.fields.read_paths() {
            conn.prepare_cached(
                "DELETE FROM parse_unused WHERE input_pk = ?1 AND chain = ?2 AND item = ?3",
            )
            .unwrap()
            .execute(params![chain.0, chain.1, format!("field:user.{path}")])
            .unwrap();
        }
    });
    let expected = totals();
    assert_eq!(expected.len(), 504);
    index
        .execute_batch("ROLLBACK TO control; RELEASE control")
        .unwrap();
    let (carried, all) = steps(&index, |conn| restate_fields(conn, chain, &fields).unwrap());
    assert!(carried);
    assert_eq!(
        &crate::unexpected_fields::held(&index, chain, "user").unwrap(),
        held
    );
    assert!(
        crate::unexpected_fields::unexpected(&index, chain, "user")
            .unwrap()
            .is_empty()
    );
    assert_eq!(totals(), expected);
    println!(
        "{} declared user reads: former deletes {deletes} steps, whole restatement {all}",
        user.read.len()
    );
    assert!(all < deletes, "{all} >= {deletes}");
}

#[test]
fn an_unchanged_start_does_not_visit_every_parse_for_each_predecessor() {
    let mut w = WriterArchive::new();
    w.write("s", crate::fixture::writer::prose("s", 1, 1000, "question"));
    w.writer.stop();
    let mut index = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let through = crate::index::file::index_position(&index).unwrap().inputs;
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let (old, _) = origin.narrow_predecessors().next().unwrap();
    index
        .execute("UPDATE parse_state SET parser_version=?1", [&old])
        .unwrap();
    let versions = crate::stored_chains::parser_versions_at(&index, through)
        .unwrap()
        .unwrap();
    assert!(versions.contains(&old));
    assert!(
        crate::stored_chains::parser_versions_at(&index, through + 1)
            .unwrap()
            .is_none()
    );
    index
        .execute(
            "UPDATE parse_state SET parser_version=?1",
            [origin.parse_version()],
        )
        .unwrap();
    index
        .authorizer(Some(|context: AuthContext<'_>| match context.action {
            AuthAction::Read {
                table_name: "parse_state",
                ..
            } => Authorization::Deny,
            _ => Authorization::Allow,
        }))
        .unwrap();
    carry_unchanged_parses(&mut index, through).unwrap();
    // An unfollowed input invalidates the shortcut and requires the ordinary
    // parse-state check, which this connection deliberately refuses.
    assert!(carry_unchanged_parses(&mut index, through + 1).is_err());
}
