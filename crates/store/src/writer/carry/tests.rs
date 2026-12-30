use super::*;
use crate::fixture::writer::WriterArchive;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

#[test]
fn field_only_upgrades_do_not_read_messages() {
    let archive = WriterArchive::new();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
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
