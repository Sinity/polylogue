use super::*;
use crate::fixture::Fixture;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A chain due a whole parse; `parsed_to` names a parse it has under
/// version `v`, which a whole parse replaces.
fn expected(
    input: &str,
    chain: i64,
    length: u64,
    current: bool,
    source: (&str, Option<&str>),
    imported: bool,
    parsed_to: Option<u64>,
) -> BehindChain {
    BehindChain {
        input: input.into(),
        current,
        source: StoredSource {
            format: source.0.into(),
            path: source.1.map(str::to_owned),
            path_bytes: source.1.map(|path| path.as_bytes().to_vec()),
        },
        chain,
        imported,
        stored: length,
        state: parsed_to.map_or(ChainState::Unparsed, |parsed_to| ChainState::Parsed {
            version: "v".into(),
            parsed_to,
            seen_to: parsed_to,
            resume: None,
            counts: Default::default(),
        }),
        due: Due::Whole,
    }
}

/// Every origin these tests store, read under parser version `v`.
fn versions(origins: &[&str]) -> Vec<(String, String)> {
    origins
        .iter()
        .map(|origin| ((*origin).to_owned(), "v".to_owned()))
        .collect()
}

#[test]
fn behind_chains_preserve_revision_import_and_parser_choices() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive.execute_batch(
        "INSERT INTO input VALUES ('z','fallback'),('a','fallback'),('b','native'),('c','native');
         INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES
           ('a',1,'imported',1,20,1),('a',2,'rewritten',2,90,2),
           ('a',3,'rewritten',3,30,3),('a',4,'appended',2,40,4),
           ('a',5,'rewritten',5,50,5),('a',6,'rewritten',6,0,6),
           ('a',7,'appended',1,15,7),
           ('b',1,'first',1,10,1),('c',1,'imported',1,10,1),
           ('z',1,'imported',1,10,1);
         INSERT INTO observation(id,input,machine,path_bytes,class,details_json,polylogue_version,seen_at) VALUES
           ('01-first','z','m', CAST('/home/op/first' AS BLOB),'first','{}','test',99),
           ('02-later','z','m', CAST('/home/op/later' AS BLOB),'first','{}','test',1),
           ('03-invalid','z','m', CAST('/home/op/invalid' AS BLOB),'imported','invalid','test',2),
           ('04-nontext','z','m', CAST('/home/op/nontext' AS BLOB),'imported','{\"import_format\":7}','test',3),
           ('05-old-format','a','m', CAST('/home/op/old' AS BLOB),'imported','{\"import_format\":\"old\"}','test',99),
           ('06-format','a','m', CAST('/home/op/format' AS BLOB),'imported','{\"import_format\":\"codex-rollout\"}','test',1),
           ('07-export','a','m', CAST('/home/op/export' AS BLOB),'imported','{\"import_format\":\"export-file\"}','test',100),
           ('08-export-only','c','m', CAST('/home/op/export-only' AS BLOB),'imported','{\"import_format\":\"export-file\"}','test',1);"
    ).unwrap();
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    index
        .execute_batch(
            "INSERT INTO input_ref(id) VALUES ('a');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
         SELECT pk,2,'parsed','v',12,0 FROM input_ref WHERE id='a';
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
         SELECT pk,3,'parsed','v',2,28 FROM input_ref WHERE id='a';
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
         SELECT pk,5,'parsed','v',50,0 FROM input_ref WHERE id='a';",
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let census = reader
        .chain_census(&[
            ReadingContract::Expected {
                origin: "codex-rollout".into(),
                version: "v".into(),
            },
            ReadingContract::Kept {
                origin: "export-file".into(),
            },
        ])
        .unwrap();
    let total = |origin: &str| {
        census
            .chains
            .iter()
            .filter(|((format, _), _)| format == origin)
            .map(|(_, count)| *count)
            .sum::<u64>()
    };
    assert_eq!(total("codex-rollout"), 5);
    assert_eq!(total("export-file"), 1);
    assert_eq!(total("fallback"), 1);
    assert_eq!(total("native"), 1);
    assert_eq!(census.chains.values().sum::<u64>(), 8);
    assert_eq!(
        reader
            .chains_behind_index(
                &versions(&["codex-rollout", "native", "fallback", "export-file"]),
                crate::RevisionChains::All,
                None
            )
            .unwrap(),
        vec![
            // Live inputs first, then most recently observed inputs and newest chains.
            expected("b", 1, 10, true, ("native", None), false, None),
            expected(
                "a",
                2,
                90,
                false,
                ("codex-rollout", Some("/home/op/format")),
                true,
                Some(12)
            ),
            expected(
                "a",
                1,
                20,
                true,
                ("codex-rollout", Some("/home/op/format")),
                true,
                None
            ),
            expected(
                "z",
                1,
                10,
                true,
                ("fallback", Some("/home/op/first")),
                true,
                None
            ),
            expected(
                "c",
                1,
                10,
                true,
                ("export-file", Some("/home/op/export-only")),
                true,
                None
            ),
        ]
    );
}

fn history_work(revisions: usize) -> usize {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let mut archive = Connection::open(fixture.archive.archive_db()).unwrap();
    let tx = archive.transaction().unwrap();
    tx.execute("INSERT INTO input VALUES ('synthetic','codex-rollout')", [])
        .unwrap();
    let chains = revisions / 4;
    for number in 1..=revisions {
        tx.execute(
            "INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES ('synthetic',?1,'appended',?2,?1,?1)",
            params![number as i64, ((number - 1) % chains + 1) as i64],
        )
        .unwrap();
        tx.execute(
            "INSERT INTO observation(id,input,machine,path_bytes,class,polylogue_version,seen_at)
             VALUES (?1,'synthetic','m', CAST('/home/op/session.jsonl' AS BLOB),'appended','test',?2)",
            params![number.to_string(), (revisions - number) as i64],
        )
        .unwrap();
    }
    tx.commit().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            100,
            Some(move || {
                observed.fetch_add(100, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let found = reader
        .chains_behind_index(
            &versions(&["codex-rollout"]),
            crate::RevisionChains::All,
            None,
        )
        .unwrap();
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    let rows: Vec<_> = (1..=chains)
        .rev()
        .map(|chain| {
            expected(
                "synthetic",
                chain as i64,
                (revisions - chains + chain) as u64,
                chain == chains,
                ("codex-rollout", Some("/home/op/session.jsonl")),
                false,
                None,
            )
        })
        .collect();
    assert_eq!(found, rows);
    steps.load(Ordering::Relaxed)
}

#[test]
fn behind_chains_work_scales_with_revision_and_observation_history() {
    let small = history_work(128);
    let large = history_work(512);
    assert!(
        large <= small * 6,
        "128 revisions: {small} VM steps; 512 revisions: {large}"
    );
}

#[test]
fn a_chain_waiting_at_its_stored_length_is_due_once_the_length_changes() {
    use polylogue_model::chain::ChainStatus;
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive
        .execute_batch(
            "INSERT INTO input VALUES ('metadata','metadata-origin');
        INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES ('metadata',1,'first',1,100,1);",
        )
        .unwrap();
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    index
        .execute_batch(
            "INSERT INTO input_ref(id) VALUES ('metadata');
        INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
        SELECT pk,1,'parsed','v',40,60 FROM input_ref;",
        )
        .unwrap();
    let versions = versions(&["metadata-origin"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let shown = |reader: &crate::Reader<'_>| {
        let latest = reader.latest_chain("metadata").unwrap().unwrap();
        polylogue_model::chain::status(
            &latest.state,
            &polylogue_model::chain::ChainFacts {
                stored: latest.stored,
                repeated_by: None,
                own_from: 0,
                parser: Some("v".into()),
                finished: false,
            },
        )
    };
    assert!(
        reader
            .chains_behind_index(&versions, crate::RevisionChains::All, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(shown(&reader), ChainStatus::Waiting { length: 100 });
    archive
        .execute(
            "INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES ('metadata',2,'appended',1,140,2)",
            [],
        )
        .unwrap();
    // A read keeps its snapshot.
    assert!(
        reader
            .chains_behind_index(&versions, crate::RevisionChains::All, None)
            .unwrap()
            .is_empty()
    );
    let fresh = pool.reader().unwrap();
    let behind = fresh
        .chains_behind_index(&versions, crate::RevisionChains::All, None)
        .unwrap();
    assert_eq!(behind.len(), 1);
    assert_eq!(
        (behind[0].state.parsed_to(), behind[0].stored, behind[0].due),
        (40, 140, Due::Whole)
    );
    assert_eq!(shown(&fresh), ChainStatus::Parsing);
}

#[test]
fn failed_and_refused_chains_wait_for_new_bytes_or_a_new_parser_version() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive.execute_batch("INSERT INTO input VALUES('failed','claude-code'),('refused','claude-code'); INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES('failed',1,'first',1,10,1),('refused',1,'first',1,10,1);").unwrap();
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    index.execute_batch("INSERT INTO input_ref(pk,id,origin) VALUES(71,'failed','claude-code'),(72,'refused','claude-code'); INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting,failure_kind,failure_detail) VALUES(71,1,'failed','v',0,10,'malformed','original failure'),(72,1,'failed','v',10,0,'refused','original refusal');").unwrap();
    let reads = fixture.reads().unwrap();
    let behind = |version: &str| {
        reads
            .reader()
            .unwrap()
            .chains_behind_index(
                &[("claude-code".into(), version.into())],
                crate::RevisionChains::All,
                None,
            )
            .unwrap()
            .into_iter()
            .map(|chain| (chain.input, chain.due))
            .collect::<Vec<_>>()
    };
    assert_eq!(behind("v"), vec![]);
    assert_eq!(
        behind("v2"),
        vec![
            ("failed".into(), Due::Whole),
            ("refused".into(), Due::Whole)
        ]
    );
    archive.execute("INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES('failed',2,'appended',1,20,2)", []).unwrap();
    assert_eq!(behind("v"), vec![("failed".into(), Due::Whole)]);
}

#[test]
fn selected_chains_keep_order_parser_upgrades_and_empty_selection() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(dir.path()).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive.execute_batch(
        "INSERT INTO input VALUES ('a','native'),('b','native'),('c','native');
         INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES ('a',1,'first',1,10,1),('a',2,'rewritten',2,20,2),('b',1,'first',1,30,3),('c',1,'first',1,40,4);
         INSERT INTO observation(id,input,machine,path_bytes,class,polylogue_version,seen_at) VALUES
         ('a','a','m', CAST('/home/op/a' AS BLOB),'first','test',30),('b','b','m', CAST('/home/op/b' AS BLOB),'first','test',40),('c','c','m', CAST('/home/op/c' AS BLOB),'first','test',20);"
    ).unwrap();
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    index
        .execute_batch(
            "INSERT INTO input_ref(id) VALUES ('a');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
         SELECT pk,2,'parsed','old',20,0 FROM input_ref WHERE id='a';",
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let versions = [("native".into(), "new".into())];
    let all = reader
        .chains_behind_index(&versions, crate::RevisionChains::All, None)
        .unwrap();
    assert_eq!(
        all.iter()
            .map(|c| (&*c.input, c.chain, c.current, c.due == Due::Whole))
            .collect::<Vec<_>>(),
        vec![
            ("b", 1, true, true),
            ("a", 2, true, true),
            ("a", 1, false, true),
            ("c", 1, true, true)
        ]
    );
    let selected = vec!["c".into(), "a".into(), "a".into(), "missing".into()];
    assert_eq!(
        reader
            .chains_behind_index(&versions, crate::RevisionChains::All, Some(&selected))
            .unwrap(),
        all.into_iter()
            .filter(|c| c.input != "b")
            .collect::<Vec<_>>()
    );
    assert!(
        reader
            .chains_behind_index(&versions, crate::RevisionChains::All, Some(&[]))
            .unwrap()
            .is_empty()
    );
}

fn selected_history_work(unselected: usize) -> usize {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(dir.path()).unwrap();
    let mut archive = Connection::open(fixture.archive.archive_db()).unwrap();
    let tx = archive.transaction().unwrap();
    for n in 0..=unselected {
        let input = if n == 0 {
            "selected".to_owned()
        } else {
            format!("other-{n}")
        };
        tx.execute("INSERT INTO input VALUES (?1,'native')", [&input])
            .unwrap();
        for revision in 1..=4 {
            tx.execute(
                "INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES (?1,?2,'appended',1,?2,?2)",
                params![input, revision],
            )
            .unwrap();
            tx.execute(
                "INSERT INTO observation(id,input,machine,path_bytes,class,polylogue_version,seen_at)
                VALUES (?1,?2,'m', CAST('/home/op/input' AS BLOB),'first','test',?3)",
                params![format!("{input}-{revision}"), input, revision],
            )
            .unwrap();
        }
    }
    tx.commit().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            100,
            Some(move || {
                observed.fetch_add(100, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let found = reader
        .chains_behind_index(
            &versions(&["native"]),
            crate::RevisionChains::All,
            Some(&["selected".into()]),
        )
        .unwrap();
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    assert_eq!(
        found,
        vec![expected(
            "selected",
            1,
            4,
            true,
            ("native", Some("/home/op/input")),
            false,
            None
        )]
    );
    steps.load(Ordering::Relaxed)
}

#[test]
fn selected_chain_planning_does_not_scan_unselected_history() {
    let small = selected_history_work(32);
    let large = selected_history_work(512);
    assert!(
        large <= small * 2,
        "same selected input, 32 unrelated inputs: {small} VM steps; 512 unrelated inputs: {large}"
    );
}

mod selection;

#[test]
fn parser_paths_keep_raw_bytes_of_one_observation() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive.execute_batch(
        "INSERT INTO input VALUES ('native','claude-code'),('manual','export-file'),('fallback','export-file');
         INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES ('native',1,'first',1,10,1),('manual',1,'imported',1,10,2),('fallback',1,'imported',1,10,3);
         INSERT INTO observation(id,input,machine,path_bytes,class,details_json,polylogue_version,seen_at) VALUES
           ('native','native','m',X'2f6e61746976652fff2e6a736f6e6c','first','{}','test',1),
           ('first','manual','m',X'2f66697273742e6a736f6e','first','{}','test',1),
           ('selected','manual','m',X'2f73656c65637465642e6a736f6e','imported','{\"import_format\":\"claude-export\"}','test',2),
           ('first-fallback','fallback','m',X'2f66616c6c6261636b2e6a736f6e','first','{}','test',1),
           ('no-native','fallback','m',CAST('/selected-without-bytes.json' AS BLOB),'imported','{\"import_format\":\"claude-export\"}','test',2);"
    ).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for selected in [
        None,
        Some(vec!["native".into(), "manual".into(), "fallback".into()]),
    ] {
        let rows = reader
            .chains_behind_index(
                &versions(&["claude-code", "claude-export"]),
                RevisionChains::All,
                selected.as_deref(),
            )
            .unwrap();
        let source = |id| &rows.iter().find(|row| row.input == id).unwrap().source;
        // The path shown is the bytes read, as text.
        assert_eq!(
            source("native").path.as_deref(),
            Some("/native/\u{fffd}.jsonl")
        );
        assert_eq!(
            source("native").path_bytes.as_deref(),
            Some(b"/native/\xff.jsonl".as_slice())
        );
        assert_eq!(source("manual").path.as_deref(), Some("/selected.json"));
        assert_eq!(
            source("manual").path_bytes.as_deref(),
            Some(b"/selected.json".as_slice())
        );
        assert_eq!(
            source("fallback").path.as_deref(),
            Some("/selected-without-bytes.json")
        );
        assert_eq!(
            source("fallback").path_bytes.as_deref(),
            Some(b"/selected-without-bytes.json".as_slice())
        );
        assert_eq!(source("fallback").format, "claude-export");
    }
}

#[test]
fn a_cut_excludes_later_bytes_and_observations_on_every_input_page() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive.execute_batch(
        "INSERT INTO input VALUES ('a','native'),('b','native'),('c','native'),('unrelated','native');
         INSERT INTO revision(input,number,produced,chain,length,commit_seq) VALUES
           ('a',1,'first',1,10,1),('a',2,'appended',1,20,2),
           ('b',1,'first',1,30,1),('b',2,'rewritten',2,40,3),
           ('c',1,'first',1,50,4),('unrelated',1,'first',1,1,1);
         INSERT INTO observation(id,input,machine,path_bytes,class,details_json,
                                 polylogue_version,seen_at,commit_seq) VALUES
           ('0-original','b','m',CAST('/home/op/original' AS BLOB),'first',NULL,'test',1,1),
           ('1-import','b','m',CAST('/home/op/later' AS BLOB),'imported',
             '{\"import_format\":\"codex-rollout\"}','test',3,3);"
    ).unwrap();
    let versions = versions(&["native", "codex-rollout"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (input, length, path) in [("a", 10, None), ("b", 30, Some("/home/op/original"))] {
        assert_eq!(
            reader
                .chains_behind_index_at(
                    &versions,
                    RevisionChains::All,
                    Some(&[input.into()]),
                    Some(Position(1))
                )
                .unwrap(),
            [expected(
                input,
                1,
                length,
                true,
                ("native", path),
                false,
                None
            )],
        );
    }
    assert_eq!(
        reader
            .count_chains_behind_index_at(&versions, "c", Some(Position(1)))
            .unwrap(),
        (2, 40),
    );
    let after = reader
        .changed_input_ids(Position(1), Position(3), None, 1)
        .unwrap();
    assert_eq!(after, ["a"]);
    let rest = reader
        .changed_input_ids(Position(1), Position(3), Some(&after[0]), 10)
        .unwrap();
    assert_eq!(rest, ["b"]);
    assert_eq!(
        reader
            .chains_behind_index_at(
                &versions,
                RevisionChains::Newest,
                Some(&rest),
                Some(Position(3))
            )
            .unwrap(),
        [expected(
            "b",
            2,
            40,
            true,
            ("codex-rollout", Some("/home/op/later")),
            false,
            None
        )],
    );
    assert_eq!(
        reader
            .changed_input_ids(Position(3), Position(4), None, 5)
            .unwrap(),
        ["c"]
    );
}

#[test]
fn first_replay_round_represents_each_origin_and_skips_committed_readings() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let archive = Connection::open(fixture.archive.archive_db()).unwrap();
    archive
        .execute_batch(
            "INSERT INTO input VALUES
                ('aaa-old','claude-code'),('bbb-proxy','claude-code'),
                ('ccc-new','claude-code'),
                ('eee-unknown','codex'),('fff-observed','codex');
             INSERT INTO revision(input,number,produced,chain,length,seen_at,mtime_ns,commit_seq)
             VALUES
                ('aaa-old',1,'first',1,10,10,100000000,1),
                ('bbb-proxy',1,'first',1,10,NULL,20000000,2),
                ('ccc-new',1,'first',1,10,30,1000000,3),
                ('eee-unknown',1,'first',1,10,NULL,NULL,5),
                ('fff-observed',1,'first',1,10,NULL,NULL,6);
             INSERT INTO observation(id,input,machine,class,revision,path_bytes,polylogue_version,seen_at)
             VALUES ('obs','fff-observed','m','first',1,X'61','test',5);
             WITH RECURSIVE recent(number) AS (
                 VALUES (1) UNION ALL SELECT number + 1 FROM recent WHERE number < 257
             )
             INSERT INTO input(id,origin)
             SELECT printf('done-%04d',number),'claude-code' FROM recent;
             INSERT INTO revision(input,number,produced,chain,length,seen_at,commit_seq)
             SELECT id,1,'first',1,10,100,7 FROM input WHERE id LIKE 'done-%';",
        )
        .unwrap();
    let index = Connection::open(fixture.archive.index_db()).unwrap();
    index
        .execute_batch(
            "WITH RECURSIVE recent(number) AS (
                 VALUES (1) UNION ALL SELECT number + 1 FROM recent WHERE number < 257
             )
             INSERT INTO input_ref(id) SELECT printf('done-%04d',number) FROM recent;
             INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_to,waiting)
             SELECT pk,1,'parsed','v',10,0 FROM input_ref WHERE id LIKE 'done-%';",
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let access = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {}", recent_candidate_sql()))
        .unwrap()
        .query_map(params!["claude-code", "z", 2], |row| {
            row.get::<_, String>(3)
        })
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    assert!(
        access
            .iter()
            .any(|line| line.contains("replay_order_by_origin"))
            && !access.iter().any(|line| line.contains("TEMP B-TREE")),
        "{access:?}"
    );
    let recent = reader
        .recent_unread_chains(&versions(&["claude-code", "codex"]), "z", 2)
        .unwrap();
    assert_eq!(
        recent
            .iter()
            .map(|chain| chain.input.as_str())
            .collect::<Vec<_>>(),
        ["ccc-new", "fff-observed", "bbb-proxy", "eee-unknown"]
    );
    assert!(recent.iter().all(|chain| chain.current));
}
