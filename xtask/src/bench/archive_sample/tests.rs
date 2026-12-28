use super::census::{Census, Edge, Input, Link, Session};
use super::distribution::{Weighted, ks_distance, ks_limit};
use super::{copy, draw};
use polylogue_testkit::{Morrow, MorrowSet};
use std::collections::{BTreeMap, BTreeSet};

fn session(id: &str, messages: u64) -> Session {
    Session {
        id: id.into(),
        origin: "claude-code".into(),
        kind: "main".into(),
        messages,
        ..Session::default()
    }
}

fn input(id: &str, bytes: u64) -> Input {
    Input {
        id: id.into(),
        origin: "claude-code".into(),
        logical_bytes: bytes,
        revisions: 1,
        chains: 1,
        ..Input::default()
    }
}

fn edge(input: &str, session: &str, messages: u64, events: u64) -> Edge {
    Edge {
        input: input.into(),
        session: session.into(),
        messages,
        events,
    }
}

fn spawn(parent: &str, child: &str) -> Link {
    Link {
        parent: parent.into(),
        child: child.into(),
        kind: "spawn".into(),
    }
}

/// The unit index of each named session.
fn unit_of(census: &Census, units: &draw::Units, id: &str) -> usize {
    let s = census.sessions.iter().position(|s| s.id == id).unwrap();
    units.of_session[s]
}

#[test]
fn ks_distance_is_the_largest_gap_between_cumulative_shares() {
    let a = Weighted::unclustered([(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)]);
    assert_eq!(ks_distance(&a, &a), 0.0);
    let b = Weighted::unclustered([(10.0, 1.0), (11.0, 1.0)]);
    assert_eq!(ks_distance(&a, &b), 1.0);
    // Half of c lies below every value of a: the gap is 1/2 at 0.5.
    let c = Weighted::unclustered([(0.5, 1.0), (4.0, 1.0)]);
    assert!((ks_distance(&a, &c) - 0.5).abs() < 1e-12);
    // A weight counts as that many equal values.
    let d = Weighted::unclustered([(1.0, 2.0), (3.0, 2.0)]);
    let e = Weighted::unclustered([(1.0, 1.0), (1.0, 1.0), (3.0, 1.0), (3.0, 1.0)]);
    assert_eq!(ks_distance(&d, &e), 0.0);
}

#[test]
fn effective_size_counts_clusters_not_items() {
    let items = Weighted((0..100).map(|i| (i as f64, 1.0, i)).collect());
    assert!((items.effective_size() - 100.0).abs() < 1e-9);
    // The same values drawn in two clusters of fifty stand for two draws.
    let clustered = Weighted((0..100).map(|i| (i as f64, 1.0, i / 50)).collect());
    assert!((clustered.effective_size() - 2.0).abs() < 1e-9);
    // The critical distance falls with the sizes and stays below 1.
    assert!(ks_limit(100.0, 1e6) < ks_limit(10.0, 1e6));
    assert!(ks_limit(1e6, 1e6) < 0.01);
}

#[test]
fn units_keep_sessions_with_their_inputs_and_lineage_and_split_orchestrators_and_hubs() {
    let mut census = Census::default();
    // A resume: input r states messages of both a and b.
    for id in ["a", "b"] {
        census.sessions.push(session(id, 10));
    }
    census.inputs.push(input("ia", 100));
    census.inputs.push(input("r", 100));
    census.edges.push(edge("ia", "a", 10, 0));
    census.edges.push(edge("r", "a", 5, 0));
    census.edges.push(edge("r", "b", 5, 0));
    // A small spawn tree: p with three subagents in files of their own.
    census.sessions.push(session("p", 10));
    census.inputs.push(input("ip", 100));
    census.edges.push(edge("ip", "p", 10, 0));
    for i in 0..3 {
        let (s, f) = (format!("c{i}"), format!("ic{i}"));
        census.sessions.push(session(&s, 1));
        census.inputs.push(input(&f, 10));
        census.edges.push(edge(&f, &s, 1, 0));
        // The subagent's file also states the spawn event in its parent.
        census.edges.push(edge(&f, "p", 0, 1));
        census.links.push(spawn("p", &s));
    }
    // An orchestrator with more subagents than a unit holds.
    census.sessions.push(session("o", 10));
    census.inputs.push(input("io", 100));
    census.edges.push(edge("io", "o", 10, 0));
    for i in 0..=draw::ORCHESTRATOR {
        let (s, f) = (format!("o{i}"), format!("io{i}"));
        census.sessions.push(session(&s, 1));
        census.inputs.push(input(&f, 10));
        census.edges.push(edge(&f, &s, 1, 0));
        census.links.push(spawn("o", &s));
    }
    // A hook spool stating events of seven sessions, most of them of a.
    census.inputs.push(input("spool", 50));
    for (s, n) in [
        ("a", 20),
        ("b", 1),
        ("p", 1),
        ("c0", 1),
        ("c1", 1),
        ("c2", 1),
        ("o", 1),
    ] {
        census.edges.push(edge("spool", s, 0, n));
    }
    // An input stating nothing.
    census.inputs.push(input("lone", 7));
    let units = draw::Units::of(&census, 5);
    let of = |id: &str| unit_of(&census, &units, id);
    let input_unit =
        |id: &str| units.of_input[census.inputs.iter().position(|x| x.id == id).unwrap()];
    assert_eq!(of("a"), of("b"), "a resume keeps both sessions together");
    assert_eq!(input_unit("r"), of("a"));
    for c in ["c0", "c1", "c2"] {
        assert_eq!(of(c), of("p"), "a small lineage tree is one unit");
    }
    assert_ne!(of("a"), of("p"), "events alone join no sessions");
    let children: BTreeSet<usize> = (0..=draw::ORCHESTRATOR)
        .map(|i| of(&format!("o{i}")))
        .collect();
    assert_eq!(
        children.len(),
        draw::ORCHESTRATOR + 1,
        "an orchestrator's subagents are drawn apart"
    );
    assert!(!children.contains(&of("o")));
    assert_eq!(
        input_unit("spool"),
        of("a"),
        "a hub joins the unit holding most of its statements"
    );
    let lone = input_unit("lone");
    assert!(units.list[lone].sessions.is_empty() && units.list[lone].inputs.len() == 1);
}

#[test]
fn a_draw_takes_the_tail_whole_and_each_other_unit_with_its_fraction() {
    let mut census = Census::default();
    census.sessions.push(session("big", 1_000_000));
    census.inputs.push(input("ibig", 1 << 30));
    census.edges.push(edge("ibig", "big", 1_000_000, 0));
    for i in 0..4000 {
        let (s, f) = (format!("s{i}"), format!("i{i}"));
        census.sessions.push(session(&s, 1 + i % 50));
        census.inputs.push(input(&f, 1000 + 37 * i));
        census.edges.push(edge(&f, &s, 1 + i % 50, 0));
    }
    let units = draw::Units::of(&census, 5);
    let big = unit_of(&census, &units, "big");
    let drawn = draw::draw(&units, 0.1, 1, 7);
    assert_eq!(
        drawn.units[0],
        (big, 1.0),
        "the largest unit is always taken, standing for itself"
    );
    let body: Vec<f64> = drawn.units.iter().skip(1).map(|(_, w)| *w).collect();
    assert!(body.iter().all(|w| (w - 10.0).abs() < 1e-9));
    // Systematic sampling takes one unit of every ten.
    let taken = body.len() as f64;
    assert!((taken - 400.0).abs() < 40.0, "{taken} of 4000 at 10%");
    // One seed draws the same units; another draws others.
    assert_eq!(draw::draw(&units, 0.1, 1, 7).units, drawn.units);
    assert_ne!(draw::draw(&units, 0.1, 1, 8).units, drawn.units);
    // The weighted draw estimates the population's distributions.
    let all = draw::Selection::everything(&census, &units);
    let check = draw::distributions(&census, &units, &all, &units.split)
        .compare(&draw::distributions(&census, &units, &drawn, &units.split));
    assert_eq!(check["failing"], serde_json::json!([]), "{check:#}");
}

/// A census of a built archive home: its index and its inputs.
fn census_of(root: &std::path::Path) -> Census {
    super::census::read(root, &root.join("archive/inputs.db")).expect("census")
}

#[test]
fn a_slice_rebuilds_its_sessions_as_the_whole_archive_shows_them() {
    let morrow = Morrow::build(MorrowSet::Main);
    let census = census_of(&morrow.root);
    assert!(!census.sessions.is_empty() && !census.edges.is_empty());
    let units = draw::Units::of(&census, 5);
    // Every unit with its weight, then about half of them.
    for fraction in [1.0, 0.5] {
        let selection = draw::draw(&units, fraction, 1, 3);
        let kept: BTreeSet<String> = selection
            .inputs
            .keys()
            .map(|&i| census.inputs[i].id.clone())
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let root = dir.path().join("slice");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        copy::archive(&morrow.root.join("archive"), &kept, &root.join("archive")).expect("copy");
        assert!(copy::verify(&root.join("archive")).expect("verify") > 0);
        let slice = Morrow {
            dir,
            home,
            root,
            set: MorrowSet::Main,
        };
        // The slice's own catch-up from its stored originals alone.
        let (mut engine, lock) = slice.engine();
        let pass = engine.run_until_idle().expect("rebuild the slice");
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        drop((engine, lock));
        let whole = morrow.view();
        let rebuilt = slice.view();
        let complete: BTreeSet<&str> = selection
            .sessions
            .keys()
            .map(|&s| census.sessions[s].id.as_str())
            .filter(|id| {
                census
                    .edges
                    .iter()
                    .filter(|e| e.session == *id)
                    .all(|e| kept.contains(&e.input))
            })
            .collect();
        assert!(!complete.is_empty());
        for id in &complete {
            assert_eq!(
                rebuilt.get(*id),
                whole.get(*id),
                "session {id} at fraction {fraction} reads as in the whole archive"
            );
        }
        if fraction == 1.0 {
            assert_eq!(
                rebuilt.keys().collect::<Vec<_>>(),
                whole.keys().collect::<Vec<_>>()
            );
        }
        // It records on, after the last number the whole archive gave.
        let last =
            |root: &std::path::Path| entries(root, "SELECT sequence FROM recorder WHERE pk = 1")[0];
        assert_eq!(last(&slice.root), last(&morrow.root));
        let project = slice.home.join(".claude/projects/-slice");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(
            project.join("later.jsonl"),
            polylogue_testkit::claude_user("later-1", "later", "a question asked of the slice"),
        )
        .unwrap();
        let (mut engine, _lock) = slice.engine();
        let pass = engine.run_until_idle().expect("capture into the slice");
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        assert_eq!(last(&slice.root), last(&morrow.root) + 1);
        assert_eq!(
            entries(&slice.root, "SELECT max(sequence) FROM revision"),
            [last(&slice.root)]
        );
    }
}

/// The whole numbers a query of an archive home's `inputs.db` answers.
fn entries(root: &std::path::Path, sql: &str) -> Vec<i64> {
    let conn = copy::read_only(&root.join("archive/inputs.db")).unwrap();
    let mut statement = conn.prepare(sql).unwrap();
    let rows = statement.query_map([], |r| r.get(0)).unwrap();
    rows.collect::<Result<_, _>>().unwrap()
}

/// What an entry says of its bytes goes with its input, together with the
/// blob it names. What came with packs belongs to no input: the copy leaves it
/// out and says how much.
#[test]
fn a_slice_takes_what_is_said_of_its_entries_and_counts_what_it_leaves_out() {
    let morrow = Morrow::build(MorrowSet::Main);
    let source = morrow.root.join("archive");
    let conn = rusqlite::Connection::open(source.join("inputs.db")).unwrap();
    let ids: Vec<String> = conn
        .prepare("SELECT DISTINCT input FROM revision ORDER BY input LIMIT 2")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let [kept, other] = ids.as_slice() else {
        panic!("{ids:?}")
    };
    // Both entries name a blob that only the input left out holds.
    conn.execute(
        "INSERT INTO assembled(recorder, sequence, arrangement, sources, commit_number)
         SELECT r.recorder, r.sequence, 'assigned', (SELECT blob FROM extent WHERE input = ?2
             AND blob NOT IN (SELECT blob FROM extent WHERE input = ?1) LIMIT 1), r.commit_number
         FROM (SELECT input, min(sequence) AS sequence FROM revision WHERE input IN (?1, ?2)
             GROUP BY input) f JOIN revision r ON r.input = f.input AND r.sequence = f.sequence",
        [kept, other],
    )
    .unwrap();
    conn.execute_batch(
        "INSERT INTO pack(id, complete, commit_number) SELECT hash, 1, 1 FROM blob LIMIT 1;
         INSERT INTO pack_record(kind, identity, hash, conflict, record, pack, commit_number)
         SELECT 'external', 'synthetic', X'00', 0, '{}', id, 1 FROM pack;",
    )
    .unwrap();
    drop(conn);
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let report = copy::archive(
        &source,
        &BTreeSet::from([kept.clone()]),
        &root.join("archive"),
    )
    .unwrap();
    assert_eq!(
        report["inputs"]["rows_left_out"],
        serde_json::json!({"pack": 1, "pack_record": 1})
    );
    assert_eq!(
        entries(
            root,
            "SELECT count(*) FROM assembled a JOIN revision r
                 ON r.recorder = a.recorder AND r.sequence = a.sequence
             JOIN blob b ON b.hash = a.sources"
        ),
        [1]
    );
    assert_eq!(entries(root, "SELECT count(*) FROM assembled"), [1]);
    assert_eq!(
        entries(
            root,
            "SELECT count(*) FROM blob WHERE hash NOT IN (SELECT blob FROM extent)"
        ),
        [1]
    );
    assert!(copy::verify(&root.join("archive")).unwrap() > 1);
}

#[test]
fn a_census_written_reads_back_equal() {
    let morrow = Morrow::build(MorrowSet::Main);
    let census = census_of(&morrow.root);
    let dir = tempfile::tempdir().unwrap();
    census.write(dir.path()).unwrap();
    let back = Census::load(dir.path()).unwrap();
    let key = |c: &Census| {
        (
            c.sessions
                .iter()
                .map(|s| (s.id.clone(), s.messages, s.events, s.text_bytes))
                .collect::<Vec<_>>(),
            c.inputs
                .iter()
                .map(|i| (i.id.clone(), (i.logical_bytes, i.compressed)))
                .collect::<BTreeMap<_, _>>(),
            c.edges.len(),
            c.links.len(),
        )
    };
    assert_eq!(key(&back), key(&census));
    assert!(
        census.write(dir.path()).is_err(),
        "a census is written once"
    );
}
