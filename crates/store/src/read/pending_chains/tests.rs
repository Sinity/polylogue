use super::*;
use crate::fixture::Fixture;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// No inputs commit bound: every stored row counts.
const ALL: u64 = i64::MAX as u64;

/// A chain pending a whole parse; `parsed_to` names a parse it has under
/// version `v`, which a whole parse replaces.
/// `input` names the input and its activity time.
fn expected(
    (input, observed_at): (&str, Option<i64>),
    chain: i64,
    length: u64,
    current: bool,
    source: (&str, Option<&str>),
    imported: bool,
    parsed_to: Option<u64>,
) -> PendingChain {
    PendingChain {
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
        pending: ParseNeed::Whole,
        observed_at,
    }
}

/// Every origin these tests store, read under parser version `v`.
fn versions(origins: &[&str]) -> Vec<(String, String)> {
    origins
        .iter()
        .map(|origin| ((*origin).to_owned(), "v".to_owned()))
        .collect()
}

/// Runs `sql` on inputs.db and `index` on index/index.db, each on its own
/// connection, as the capture and index writers would have left them.
fn stored(fixture: &Fixture, inputs: &str, index: &str) {
    Connection::open(fixture.archive.paths.inputs_db())
        .unwrap()
        .execute_batch(inputs)
        .unwrap();
    Connection::open(fixture.archive.index_db())
        .unwrap()
        .execute_batch(index)
        .unwrap();
}

/// Every page of the catch-up order, `per_page` inputs at a time, joined.
fn sweep(
    reader: &Reader<'_>,
    versions: &[(String, String)],
    through: u64,
    per_page: usize,
) -> Vec<PendingChain> {
    let mut chains = Vec::new();
    let mut after = None;
    loop {
        let page = reader
            .pending_chains(versions, after.as_ref(), through, per_page)
            .unwrap();
        chains.extend(page.chains);
        match page.next {
            Some(next) => after = Some(next),
            None => return chains,
        }
    }
}

#[test]
fn pending_chains_preserve_revision_import_and_parser_choices() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    stored(
        &fixture,
        "INSERT INTO input VALUES ('z','fallback'),('a','fallback'),('b','native'),('c','native');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES
           ('a',1,'imported',1,20,1),('a',2,'rewritten',2,90,2),
           ('a',3,'rewritten',3,30,3),('a',4,'appended',2,40,4),
           ('a',5,'rewritten',5,50,5),('a',6,'rewritten',6,0,6),
           ('a',7,'appended',1,15,7),
           ('b',1,'first',1,10,1),('c',1,'imported',1,10,1),
           ('z',1,'imported',1,10,1);
         INSERT INTO observation(id,input,machine,path_bytes,kind,details_json,polylogue_version,seen_at,commit_number) VALUES
           ('01-first','z','m', CAST('/home/op/first' AS BLOB),'first','{}','test',99,1),
           ('02-later','z','m', CAST('/home/op/later' AS BLOB),'first','{}','test',1,1),
           ('03-invalid','z','m', CAST('/home/op/invalid' AS BLOB),'imported','invalid','test',2,1),
           ('04-nontext','z','m', CAST('/home/op/nontext' AS BLOB),'imported','{\"import_format\":7}','test',3,1),
           ('05-old-format','a','m', CAST('/home/op/old' AS BLOB),'imported','{\"import_format\":\"old\"}','test',99,1),
           ('06-format','a','m', CAST('/home/op/format' AS BLOB),'imported','{\"import_format\":\"codex-rollout\"}','test',1,1),
           ('07-export','a','m', CAST('/home/op/export' AS BLOB),'imported','{\"import_format\":\"export-file\"}','test',100,1),
           ('08-export-only','c','m', CAST('/home/op/export-only' AS BLOB),'imported','{\"import_format\":\"export-file\"}','test',1,1);",
        "INSERT INTO input_key(id) VALUES ('a');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,2,'parsed','v',12,0 FROM input_key WHERE id='a';
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,3,'parsed','v',2,28 FROM input_key WHERE id='a';
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,5,'parsed','v',50,0 FROM input_key WHERE id='a';
         INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES
           ('b','native',1,400),('a','codex-rollout',1,300),('z','fallback',1,200),('c','export-file',1,100);",
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let census = reader
        .chain_census(&[
            ParserContract::Expected {
                origin: "codex-rollout".into(),
                version: "v".into(),
            },
            ParserContract::Kept {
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
    let versions = versions(&["codex-rollout", "native", "fallback", "export-file"]);
    let format = ("codex-rollout", Some("/home/op/format"));
    let all = vec![
        // Newest activity first; each input's current chain before its older ones.
        // A chain is as long as its latest revision, though `a`'s chains
        // were inserted here with an earlier, longer one.
        expected(("b", Some(400)), 1, 10, true, ("native", None), false, None),
        expected(("a", Some(300)), 1, 15, true, format, true, None),
        expected(("a", Some(300)), 2, 40, false, format, true, Some(12)),
        expected(
            ("z", Some(200)),
            1,
            10,
            true,
            ("fallback", Some("/home/op/first")),
            true,
            None,
        ),
        expected(
            ("c", Some(100)),
            1,
            10,
            true,
            ("export-file", Some("/home/op/export-only")),
            true,
            None,
        ),
    ];
    for per_page in [1, 2, 10] {
        assert_eq!(sweep(&reader, &versions, ALL, per_page), all, "{per_page}");
    }
    assert_eq!(
        reader.pending_chain("a", 2, &versions).unwrap(),
        Some(all[2].clone())
    );
    // Waiting at its stored length, and parsed to its end: nothing pending.
    assert_eq!(reader.pending_chain("a", 3, &versions).unwrap(), None);
    assert_eq!(reader.pending_chain("a", 5, &versions).unwrap(), None);
}

fn history_work(revisions: usize) -> usize {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let mut inputs = Connection::open(fixture.archive.paths.inputs_db()).unwrap();
    let tx = inputs.transaction().unwrap();
    tx.execute("INSERT INTO input VALUES ('synthetic','codex-rollout')", [])
        .unwrap();
    let chains = revisions / 4;
    for number in 1..=revisions {
        tx.execute(
            "INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES ('synthetic',?1,'appended',?2,?1,?1)",
            params![number as i64, ((number - 1) % chains + 1) as i64],
        )
        .unwrap();
        tx.execute(
            "INSERT INTO observation(id,input,machine,path_bytes,kind,polylogue_version,seen_at,commit_number)
             VALUES (?1,'synthetic','m', CAST('/home/op/session.jsonl' AS BLOB),'appended','test',?2,?3)",
            params![number.to_string(), (revisions - number) as i64, number as i64],
        )
        .unwrap();
    }
    tx.commit().unwrap();
    stored(
        &fixture,
        "",
        "INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES ('synthetic','codex-rollout',1,1)",
    );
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
        .pending_chains(&versions(&["codex-rollout"]), None, ALL, 1)
        .unwrap()
        .chains;
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    let rows: Vec<_> = (1..=chains)
        .rev()
        .map(|chain| {
            expected(
                ("synthetic", Some(1)),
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
fn pending_chain_work_scales_with_revision_and_observation_history() {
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
    stored(
        &fixture,
        "INSERT INTO input VALUES ('metadata','metadata-origin');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES ('metadata',1,'first',1,100,1);",
        "INSERT INTO input_key(id) VALUES ('metadata');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,1,'parsed','v',40,60 FROM input_key;
         INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES ('metadata','metadata-origin',1,1);",
    );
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
    assert!(sweep(&reader, &versions, ALL, 10).is_empty());
    assert_eq!(shown(&reader), ChainStatus::Waiting { length: 100 });
    Connection::open(fixture.archive.paths.inputs_db())
        .unwrap()
        .execute(
            "INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES ('metadata',2,'appended',1,140,2)",
            [],
        )
        .unwrap();
    // A read keeps its snapshot.
    assert!(sweep(&reader, &versions, ALL, 10).is_empty());
    let fresh = pool.reader().unwrap();
    let pending = sweep(&fresh, &versions, ALL, 10);
    assert_eq!(pending.len(), 1);
    assert_eq!(
        (
            pending[0].state.parsed_to(),
            pending[0].stored,
            pending[0].pending
        ),
        (40, 140, ParseNeed::Whole)
    );
    assert_eq!(shown(&fresh), ChainStatus::Parsing);
}

#[test]
fn failed_and_refused_chains_wait_for_new_bytes_or_a_new_parser_version() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    stored(
        &fixture,
        "INSERT INTO input VALUES('failed','claude-code'),('refused','claude-code');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES('failed',1,'first',1,10,1),('refused',1,'first',1,10,1);",
        "INSERT INTO input_key(pk,id,origin) VALUES(71,'failed','claude-code'),(72,'refused','claude-code');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting,failure_kind,failure_detail) VALUES(71,1,'failed','v',0,10,'malformed','original failure'),(72,1,'failed','v',10,0,'refused','original refusal');
         INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES ('failed','claude-code',1,2),('refused','claude-code',1,1);",
    );
    let reads = fixture.reads().unwrap();
    let pending = |version: &str| {
        sweep(
            &reads.reader().unwrap(),
            &[("claude-code".into(), version.into())],
            ALL,
            10,
        )
        .into_iter()
        .map(|chain| (chain.input, chain.pending))
        .collect::<Vec<_>>()
    };
    assert_eq!(pending("v"), vec![]);
    assert_eq!(
        pending("v2"),
        vec![
            ("failed".into(), ParseNeed::Whole),
            ("refused".into(), ParseNeed::Whole)
        ]
    );
    Connection::open(fixture.archive.paths.inputs_db())
        .unwrap()
        .execute("INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES('failed',2,'appended',1,20,2)", [])
        .unwrap();
    assert_eq!(pending("v"), vec![("failed".into(), ParseNeed::Whole)]);
}

#[test]
fn pages_follow_activity_then_input_and_go_on_past_inputs_with_nothing_pending() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(dir.path()).unwrap();
    stored(
        &fixture,
        "INSERT INTO input VALUES ('a','native'),('b','native'),('c','native'),('d','native'),('e','native'),('done','native');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES
           ('a',1,'first',1,10,1),('a',2,'rewritten',2,20,2),('b',1,'first',1,30,3),
           ('c',1,'first',1,40,4),('d',1,'first',1,5,5),('e',1,'first',1,6,6),('done',1,'first',1,7,7);",
        "INSERT INTO input_key(id) VALUES ('a'),('done');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,2,'parsed','old',20,0 FROM input_key WHERE id='a';
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
         SELECT pk,1,'parsed','new',7,0 FROM input_key WHERE id='done';
         INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES
           ('a','native',2,30),('b','native',1,40),('c','native',1,30),
           ('done','native',1,35),('d','native',1,NULL),('e','native',1,NULL);",
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let versions = [("native".into(), "new".into())];
    let mut after = None;
    let mut pages = Vec::new();
    loop {
        let page = reader
            .pending_chains(&versions, after.as_ref(), ALL, 1)
            .unwrap();
        pages.push(
            page.chains
                .iter()
                .map(|c| {
                    (
                        c.input.clone(),
                        c.chain,
                        c.current,
                        c.pending == ParseNeed::Whole,
                    )
                })
                .collect::<Vec<_>>(),
        );
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let chain = |input: &str, chain, current| (input.to_owned(), chain, current, true);
    assert_eq!(
        pages,
        vec![
            vec![chain("b", 1, true)],
            // Parsed under the current parser: an empty page that still moves on.
            vec![],
            // The same activity time: input descending.
            vec![chain("c", 1, true)],
            // An older parser's parse is pending again.
            vec![chain("a", 2, true), chain("a", 1, false)],
            // Unknown activity after every known one.
            vec![chain("e", 1, true)],
            vec![chain("d", 1, true)],
            // The last page is short, or empty at the order's end.
            vec![],
        ]
    );
    assert_eq!(
        reader
            .pending_chains(
                &versions,
                Some(&OrderKey {
                    observed_at: None,
                    input: "d".into()
                }),
                ALL,
                5
            )
            .unwrap(),
        Page {
            chains: vec![],
            next: None
        }
    );
}

fn page_work(unrelated: usize) -> usize {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(dir.path()).unwrap();
    let mut inputs = Connection::open(fixture.archive.paths.inputs_db()).unwrap();
    let mut index = Connection::open(fixture.archive.index_db()).unwrap();
    let tx = inputs.transaction().unwrap();
    let order = index.transaction().unwrap();
    for n in 0..=unrelated {
        let input = if n == 0 {
            "newest".to_owned()
        } else {
            format!("other-{n}")
        };
        tx.execute("INSERT INTO input VALUES (?1,'native')", [&input])
            .unwrap();
        for revision in 1..=4 {
            tx.execute(
                "INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES (?1,?2,'appended',1,?2,?2)",
                params![input, revision],
            )
            .unwrap();
            tx.execute(
                "INSERT INTO observation(id,input,machine,path_bytes,kind,polylogue_version,seen_at,commit_number)
                VALUES (?1,?2,'m', CAST('/home/op/input' AS BLOB),'first','test',?3,?3)",
                params![format!("{input}-{revision}"), input, revision],
            )
            .unwrap();
        }
        order
            .execute(
                "INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES (?1,'native',1,?2)",
                params![input, if n == 0 { i64::MAX } else { n as i64 }],
            )
            .unwrap();
    }
    tx.commit().unwrap();
    order.commit().unwrap();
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
        .pending_chains(&versions(&["native"]), None, ALL, 1)
        .unwrap();
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    assert_eq!(
        found.chains,
        vec![expected(
            ("newest", Some(i64::MAX)),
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
fn a_page_does_not_scan_the_inputs_after_it() {
    let small = page_work(32);
    let large = page_work(512);
    assert!(
        large <= small * 2,
        "one page, 32 later inputs: {small} VM steps; 512 later inputs: {large}"
    );
}

#[test]
fn parser_paths_keep_raw_bytes_of_one_observation() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    stored(
        &fixture,
        "INSERT INTO input VALUES ('native','claude-code'),('manual','export-file'),('fallback','export-file');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES ('native',1,'first',1,10,1),('manual',1,'imported',1,10,2),('fallback',1,'imported',1,10,3);
         INSERT INTO observation(id,input,machine,path_bytes,kind,details_json,polylogue_version,seen_at,commit_number) VALUES
           ('native','native','m',X'2f6e61746976652fff2e6a736f6e6c','first','{}','test',1,1),
           ('first','manual','m',X'2f66697273742e6a736f6e','first','{}','test',1,2),
           ('selected','manual','m',X'2f73656c65637465642e6a736f6e','imported','{\"import_format\":\"claude-export\"}','test',2,2),
           ('first-fallback','fallback','m',X'2f66616c6c6261636b2e6a736f6e','first','{}','test',1,3),
           ('no-native','fallback','m',CAST('/selected-without-bytes.json' AS BLOB),'imported','{\"import_format\":\"claude-export\"}','test',2,3);",
        "INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES
           ('native','claude-code',1,3),('manual','claude-export',1,2),('fallback','claude-export',1,1);",
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let versions = versions(&["claude-code", "claude-export"]);
    let rows = sweep(&reader, &versions, ALL, 10);
    let one = |id: &str| reader.pending_chain(id, 1, &versions).unwrap().unwrap();
    for id in ["native", "manual", "fallback"] {
        assert_eq!(
            rows.iter().find(|row| row.input == id).unwrap().source,
            one(id).source
        );
    }
    let source = |id| {
        rows.iter()
            .find(|row| row.input == id)
            .unwrap()
            .source
            .clone()
    };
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

#[test]
fn a_sweep_bound_excludes_later_bytes_and_observations() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    stored(
        &fixture,
        "INSERT INTO input VALUES ('a','native'),('b','native'),('c','native');
         INSERT INTO revision(input,number,kind,chain,length,commit_number) VALUES
           ('a',1,'first',1,10,1),('a',2,'appended',1,20,2),
           ('b',1,'first',1,30,1),('b',2,'rewritten',2,40,3),
           ('c',1,'first',1,50,4);
         INSERT INTO observation(id,input,machine,path_bytes,kind,details_json,
                                 polylogue_version,seen_at,commit_number) VALUES
           ('0-original','b','m',CAST('/home/op/original' AS BLOB),'first',NULL,'test',1,1),
           ('1-import','b','m',CAST('/home/op/later' AS BLOB),'imported',
             '{\"import_format\":\"codex-rollout\"}','test',3,3);",
        "INSERT INTO catch_up_order(input,format,chain,observed_at) VALUES
           ('a','native',1,3),('b','native',1,2),('c','native',1,1);",
    );
    let versions = versions(&["native", "codex-rollout"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let original = ("native", Some("/home/op/original"));
    assert_eq!(
        sweep(&reader, &versions, 1, 1),
        [
            expected(("a", Some(3)), 1, 10, true, ("native", None), false, None),
            expected(("b", Some(2)), 1, 30, true, original, false, None),
        ],
    );
    assert_eq!(
        sweep(&reader, &versions, 3, 1),
        [
            expected(("a", Some(3)), 1, 20, true, ("native", None), false, None),
            expected(
                ("b", Some(2)),
                2,
                40,
                true,
                ("codex-rollout", Some("/home/op/later")),
                false,
                None
            ),
            expected(
                ("b", Some(2)),
                1,
                30,
                false,
                ("codex-rollout", Some("/home/op/later")),
                false,
                None
            ),
        ],
    );
}
