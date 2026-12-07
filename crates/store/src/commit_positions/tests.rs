use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, SessionId};

/// The session's commit as the view of every session's names gives it.
const THROUGH_THE_VIEW: &str = "WITH contributors(committed) AS (
    SELECT r.commit_number FROM session s JOIN session_name x ON x.session_pk=s.pk
    JOIN session_parse r ON r.session_id=x.stated_id WHERE s.id=?1
    UNION ALL SELECT commit_number FROM shared_prefix WHERE child_id=?1)
    SELECT CASE WHEN count(*)=count(committed) THEN max(committed) END FROM contributors";

const SESSIONS: [&str; 4] = ["trace", "copy", "shared", "other"];

#[test]
fn a_session_commit_seeks_its_own_names_whatever_else_the_archive_holds() {
    let mut archive = WriterArchive::new();
    for session in SESSIONS {
        archive.write(
            session,
            vec![message_in(
                &format!("claude-code:{session}"),
                &format!("claude-code:{session}~answer"),
                Role::Assistant,
                1,
                vec![Block::Text {
                    text: "answer".into(),
                }],
            )],
        );
    }
    // `trace` is shown as `copy` alone (another session records `trace`,
    // and `shared` has two recorders); `other` as itself and `trace`.
    let index = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
    index
        .execute_batch(
            "INSERT INTO session_alias(input_pk,chain,session_id,alias)
             SELECT pk,1,'claude-code:trace','claude-code:copy' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,2,'claude-code:trace','claude-code:copy' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,1,'claude-code:copy','claude-code:copy' FROM input_key WHERE id='input-copy'
             UNION ALL SELECT pk,1,'claude-code:trace','claude-code:shared' FROM input_key WHERE id='input-trace'
             UNION ALL SELECT pk,1,'claude-code:other','claude-code:shared' FROM input_key WHERE id='input-other'
             UNION ALL SELECT pk,1,'claude-code:other','claude-code:trace' FROM input_key WHERE id='input-other';
             UPDATE session_parse SET commit_number = 10 + input_pk;",
        )
        .unwrap();
    let pool = archive.reads().unwrap();
    let commits = || {
        let reader = pool.reader().unwrap();
        SESSIONS.map(|session| {
            let id = format!("claude-code:{session}");
            let through_view: Option<i64> = reader
                .conn()
                .unwrap()
                .query_row(THROUGH_THE_VIEW, [&id], |row| row.get(0))
                .unwrap();
            let commit = reader
                .session_commit(&SessionId::parse(&id).unwrap())
                .unwrap();
            assert_eq!(commit, through_view.map(|n| n as u64), "{id}");
            let steps = steps(&reader, || {
                reader
                    .session_commit(&SessionId::parse(&id).unwrap())
                    .unwrap()
            });
            (commit, steps)
        })
    };
    let before = commits();
    // `trace` reads `copy`'s parse, `other` its own and `trace`'s.
    assert_ne!(before[0].0, before[1].0);
    // Two thousand more sessions, each recording an alias.
    index
        .execute_batch(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
             INSERT INTO session(id,origin,native_id,kind,commit_number)
             SELECT 'claude-code:unrelated-'||x,'claude-code','unrelated-'||x,'main',1 FROM n;
             WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
             INSERT INTO session_alias(input_pk,chain,session_id,alias)
             SELECT pk,1,'claude-code:unrelated-'||x,'claude-code:alias-'||x
             FROM n CROSS JOIN input_key WHERE id='input-other';
             WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
             INSERT INTO session_parse(input_pk,chain,session_id,session_json,commit_number)
             SELECT pk,1,'claude-code:alias-'||x,'{}',5 FROM n CROSS JOIN input_key WHERE id='input-other';",
        )
        .unwrap();
    let after = commits();
    for ((session, (commit, small)), (later, large)) in SESSIONS.iter().zip(before).zip(after) {
        assert_eq!(commit, later, "{session}");
        assert!(
            large <= small + 100,
            "{session}: {small} SQLite steps, then {large} beside 2,000 more sessions"
        );
    }
}

/// SQLite steps `work` runs on `reader`'s connection, to the nearest ten.
fn steps<T>(reader: &crate::Reader<'_>, work: impl FnOnce() -> T) -> u64 {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    let conn = reader.conn().unwrap();
    let counted = Arc::new(AtomicU64::new(0));
    let count = Arc::clone(&counted);
    conn.progress_handler(
        10,
        Some(move || {
            count.fetch_add(10, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    drop(work());
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    counted.load(Ordering::Relaxed)
}
