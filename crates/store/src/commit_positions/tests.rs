use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, SessionId};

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
             UPDATE session_parse SET commit_number = 20 - input_pk;",
        )
        .unwrap();
    let pool = archive.reads().unwrap();
    let commits = || {
        let reader = pool.reader().unwrap();
        SESSIONS.map(|session| {
            let id = format!("claude-code:{session}");
            let session = SessionId::parse(&id).unwrap();
            let (commit, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
                reader.session_commit(&session).unwrap()
            });
            (commit, steps)
        })
    };
    let before = commits();
    // The parses were committed at 19, 18, 17 and 16. `trace` reads `copy`'s,
    // which leaves `copy` none; `other` reads its own and `trace`'s.
    assert_eq!(
        before.map(|(commit, _)| commit),
        [Some(18), None, Some(17), Some(19)]
    );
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
