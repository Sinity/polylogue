use crate::Change;
use crate::fixture::writer::{SourceStep, WriterArchive, seen, step};

const SESSION: &str = "/home/op/session.jsonl";

/// An observation by `machine` at `path` at `seen_at`, of the file with
/// these facts (`None`: a file gone).
fn observed(
    machine: &str,
    path: &str,
    seen_at: i64,
    facts: Option<(u64, u64, u64, i128, i128)>,
) -> Option<crate::Observation> {
    let mut observation = seen(machine, path, seen_at);
    observation.facts = facts.map(
        |(device, inode, size, mtime_ns, ctime_ns)| crate::FileFacts {
            device,
            inode,
            size,
            mtime_ns,
            ctime_ns,
        },
    );
    Some(observation)
}

/// A step of `input` (a Codex rollout).
fn rollout<'a>(
    input: &'a str,
    change: Change,
    observation: Option<crate::Observation>,
    bytes: &'a [u8],
    length: u64,
) -> SourceStep<'a> {
    SourceStep {
        input,
        format: "codex-rollout",
        change,
        observation,
        bytes,
        length,
    }
}

fn compare_restart(fixture: &WriterArchive) {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let expected = reader.known_watched_inputs("m").unwrap();
    assert_eq!(reader.resume_watched_inputs("m").unwrap(), expected);
    assert_eq!(reader.resume_watched_inputs("m").unwrap(), expected);
}

#[test]
fn restart_needs_the_same_archive_prefix_and_complete_checkpoint() {
    let left = WriterArchive::new();
    let right = WriterArchive::new();
    for (fixture, input) in [(&left, "left"), (&right, "right")] {
        fixture.store_step(rollout(
            input,
            Change::First,
            observed("m", SESSION, 1, Some((1, 2, 1, 3, 4))),
            b"x",
            1,
        ));
    }
    compare_restart(&left);
    let path = right.archive.paths().watched_positions();
    std::fs::copy(left.archive.paths().watched_positions(), &path).unwrap();
    compare_restart(&right);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    std::fs::write(&path, bytes).unwrap();
    compare_restart(&right);
    let pool = right.reads().unwrap();
    assert!(
        pool.reader()
            .unwrap()
            .resume_watched_inputs("elsewhere")
            .unwrap()
            .is_empty()
    );
    compare_restart(&right);
}

#[test]
fn known_inputs_choose_the_latest_usable_observation() {
    let fixture = WriterArchive::new();
    // `watched`: 10 bytes, 10 more at the same file, the file gone, then
    // seen back holding them at another path.
    let first = fixture.store_step(rollout(
        "watched",
        Change::First,
        observed("m", SESSION, 100, Some((1, 2, 10, 3, 4))),
        &[b'r'; 10],
        10,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "watched",
        Change::Appended { from: 10 },
        None,
        &[b'r'; 10],
        20,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "watched",
        Change::Disappeared,
        observed("m", SESSION, 50, None),
        b"",
        20,
    ));
    compare_restart(&fixture);
    // An import of the same path, named by its bytes.
    let manual = polylogue_model::BlobHash::of(&[b'r'; 5]).to_string();
    let mut import = observed("m", SESSION, 300, Some((5, 6, 5, 7, 8)));
    if let Some(observation) = &mut import {
        observation.import = Some(crate::ImportMember {
            not_expanded: None,
            version: 1,
            import_id: "import-manual".into(),
            member: "session.jsonl".into(),
            format: None,
            authorship: None,
        });
    }
    fixture.store_step(rollout(&manual, Change::First, import, &[b'r'; 5], 5));
    compare_restart(&fixture);
    // A later observation of the imported bytes is 'back'. The input is
    // still an import and must not hide the watched disappearance.
    fixture.store_step(rollout(
        &manual,
        Change::Unchanged,
        observed("m", SESSION, 301, Some((5, 6, 5, 7, 8))),
        b"",
        5,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        &manual,
        Change::Unchanged,
        observed("m", "/synthetic/import-only", 302, Some((5, 6, 5, 7, 8))),
        b"",
        5,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "watched",
        Change::Unchanged,
        observed("m", "/home/op/renamed.jsonl", 40, Some((9, 10, 20, 11, 12))),
        b"",
        20,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "other",
        Change::First,
        observed("other-machine", SESSION, 500, Some((13, 14, 99, 15, 16))),
        &[b'r'; 99],
        99,
    ));
    compare_restart(&fixture);
    // `watched` parsed to 17 of its 20 bytes, reading to their end.
    let mut parse = step(
        "watched",
        "codex-rollout",
        SESSION,
        Default::default(),
        0,
        19,
    );
    parse.change = Change::Reparse { chain: first.chain };
    parse.observation = None;
    parse.parse = vec![crate::writer::ParsePart::new(
        Default::default(),
        Default::default(),
        0..17,
        true,
    )];
    parse.parse[0].parse_version = "v".into();
    fixture.writer.send(parse).unwrap();
    assert!(fixture.writer.flush().unwrap().errors.is_empty());
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let watched = reader.known_watched_inputs("m").unwrap();
    assert_eq!(watched.len(), 2);
    let gone = watched
        .iter()
        .find(|k| k.path == "/home/op/session.jsonl")
        .unwrap();
    assert_eq!(gone.input_id, "watched");
    assert!(gone.facts.is_none());
    assert_eq!(gone.chain, Some(first.chain));
    assert_eq!(gone.stored, 20);
    assert_eq!(
        reader
            .known_watched_input_at("m", SESSION.as_bytes())
            .unwrap()
            .as_ref(),
        Some(gone)
    );
    let state = reader
        .chain_state(&gone.input_id, gone.chain.unwrap())
        .unwrap();
    assert_eq!(state.parsed_to(), 17);
    assert_eq!(state.seen_to(), 20);
    let renamed = reader
        .known_watched_input_at("m", b"/home/op/renamed.jsonl")
        .unwrap()
        .unwrap();
    let facts = renamed.facts.unwrap();
    assert_eq!((facts.device, facts.inode, facts.size), (9, 10, 20));
    assert_eq!((facts.mtime_ns, facts.ctime_ns), (11, 12));
    assert_eq!(
        (renamed.input_id, renamed.chain, renamed.stored),
        ("watched".into(), Some(first.chain), 20)
    );
    let all = reader.known_inputs("m").unwrap();
    assert_eq!(all.len(), 3);
    let imported = all
        .iter()
        .find(|k| k.path == "/home/op/session.jsonl")
        .unwrap();
    assert_eq!(imported.input_id, manual);
    assert_eq!(imported.stored, 5);
    assert_eq!(
        reader
            .chain_state(&imported.input_id, imported.chain.unwrap())
            .unwrap(),
        polylogue_model::chain::ChainState::Unparsed
    );
    assert_eq!(
        reader.known_inputs("other-machine").unwrap()[0].input_id,
        "other"
    );
    assert!(
        reader
            .known_watched_input_at("m", b"/home/op/missing")
            .unwrap()
            .is_none()
    );
}

fn lookup_work(history: usize, point: bool, unrelated: usize) -> u64 {
    // Each append is seen as another file (inode) at the one path, so each
    // records an observation.
    let fixture = WriterArchive::new();
    let mut steps = vec![rollout(
        "watched",
        Change::First,
        observed("m", SESSION, 1, Some((1, 1, 1, 1, 1))),
        b"r",
        1,
    )];
    for number in 2..=history as u64 {
        steps.push(rollout(
            "watched",
            Change::Appended { from: number - 1 },
            observed(
                "m",
                SESSION,
                number as i64,
                Some((1, number, number, number.into(), number.into())),
            ),
            b"r",
            number,
        ));
    }
    // One commit per step of `watched`, as each was seen apart; the
    // unrelated history in one.
    for watched in steps.drain(..) {
        fixture.store_step(watched);
    }
    if unrelated > 0 {
        // Revisions of another input, never observed.
        steps.push(rollout("unrelated", Change::First, None, b"r", 1));
        for number in 2..=unrelated as u64 {
            steps.push(rollout(
                "unrelated",
                Change::Appended { from: number - 1 },
                None,
                b"r",
                number,
            ));
        }
        fixture.store_steps(steps);
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader.take_page_reads().unwrap();
    let (found, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        if point {
            let found = reader.known_watched_input_at("m", b"/home/op/session.jsonl");
            found.unwrap().into_iter().collect()
        } else {
            reader.known_watched_inputs("m").unwrap()
        }
    });
    eprintln!(
        "history={history}, point={point}, unrelated={unrelated}, pages={}",
        reader.take_page_reads().unwrap()
    );
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].stored, history as u64);
    steps
}

#[test]
fn known_inputs_work_scales_with_history_rows() {
    let small = lookup_work(64, false, 0);
    let large = lookup_work(256, false, 0);
    assert!(
        large <= small * 6,
        "64 rows: {small} VM steps; 256 rows: {large}"
    );
}

#[test]
fn startup_skips_past_appends_without_observations() {
    let small = lookup_work(8, false, 32);
    let large = lookup_work(8, false, 8192);
    eprintln!("startup with 32 and 8192 appends: {small} and {large} VM steps");
    assert!(large <= small + 100, "{small} vs {large}");
}

#[test]
fn active_path_lookup_skips_its_own_unobserved_appends() {
    fn lookup(count: u64) -> (u64, u64) {
        let fixture = WriterArchive::new();
        let mut steps = vec![rollout(
            "active",
            Change::First,
            observed("m", SESSION, 1, Some((1, 1, 1, 1, 1))),
            b"r",
            1,
        )];
        for from in 1..count {
            steps.push(rollout(
                "active",
                Change::Appended { from },
                None,
                b"r",
                from + 1,
            ));
        }
        fixture.store_steps(steps);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let (found, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader
                .known_watched_input_at("m", SESSION.as_bytes())
                .unwrap()
                .unwrap()
        });
        let pages = reader.take_page_reads().unwrap();
        assert_eq!(found.stored, count);
        assert_eq!(reader.known_watched_inputs("m").unwrap(), [found]);
        (steps, pages)
    }
    let small = lookup(32);
    let large = lookup(8192);
    eprintln!("active file at 32 and 8192 revisions (VM steps, pages): {small:?} and {large:?}");
    assert!(large.0 <= small.0 + 100 && large.1 <= small.1 + 8);
}

#[test]
fn known_point_lookup_only_visits_its_paths_revision_histories() {
    let small = lookup_work(64, true, 0);
    let large = lookup_work(256, true, 0);
    assert!(
        large <= small * 6,
        "64 rows: {small} VM steps; 256 rows: {large}"
    );
    let unrelated = lookup_work(64, true, 8192);
    assert!(
        unrelated <= small + 1000,
        "base: {small} VM steps; unrelated history: {unrelated}"
    );
}

#[test]
fn discovery_prefers_the_last_entry_over_a_later_commit_at_the_same_path() {
    let fixture = WriterArchive::new();
    for (input, clock, inode) in [("z-live", 30, 1), ("b-tie", 30, 2), ("late", 20, 3)] {
        fixture.store_step(rollout(
            input,
            Change::First,
            observed("m", SESSION, clock, Some((1, inode, 1, 1, 1))),
            b"r",
            1,
        ));
        compare_restart(&fixture);
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let positions = reader.known_watched_inputs("m").unwrap();
    assert_eq!(positions.len(), 1);
    assert_eq!(positions[0].input_id, "z-live");
    assert_eq!(positions[0].facts.unwrap().inode, 1);
    assert_eq!(
        reader
            .known_watched_input_at("m", SESSION.as_bytes())
            .unwrap()
            .as_ref(),
        Some(&positions[0])
    );
}

#[test]
fn startup_reads_fewer_pages_than_the_archive_even_with_scattered_paths() {
    // Every round visits the same files. Reversing the bits scatters
    // adjacent paths across the observation table in commit order.
    let fixture = WriterArchive::new();
    let inputs: Vec<_> = (0..1024).map(|i| format!("input-{i}")).collect();
    for n in 1..=4 {
        let steps = inputs
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let path = format!("/project/{:016x}/session.jsonl", i.reverse_bits());
                let change = if n == 1 {
                    Change::First
                } else {
                    Change::Unchanged
                };
                rollout(
                    input,
                    change,
                    observed("m", &path, 5 - n, Some((1, n as u64, 0, 1, 2))),
                    b"",
                    0,
                )
            })
            .collect();
        fixture.store_steps(steps);
    }
    // A 64 KiB cache per database cannot hide repeated random fetches.
    let pool = crate::ReadPool::with_budget(&fixture.archive, 1, 6 * 64 * 1024).unwrap();
    let reader = pool.reader().unwrap();
    let total: u64 = reader
        .conn()
        .unwrap()
        .pragma_query_value(Some("inputs"), "page_count", |row| row.get(0))
        .unwrap();
    reader.take_page_reads().unwrap();
    let known = reader.known_watched_inputs("m").unwrap();
    let pages = reader.take_page_reads().unwrap();
    eprintln!("watched inputs: {pages} pages of {total}");
    assert_eq!(reader.resume_watched_inputs("m").unwrap(), known);
    drop(reader);
    let reader = pool.reader().unwrap();
    reader.take_page_reads().unwrap();
    assert_eq!(reader.resume_watched_inputs("m").unwrap(), known);
    let resumed = reader.take_page_reads().unwrap();
    eprintln!("unchanged restart: {resumed} pages versus {pages}");
    assert!(resumed < pages / 4);
    assert_eq!(known.len(), inputs.len());
    assert!(known.iter().all(|input| input.facts.unwrap().inode == 4));
    assert!(
        pages <= total,
        "read {pages} pages from a {total}-page archive"
    );
    drop(reader);
    fixture.store_step(rollout(
        &inputs[0],
        Change::Appended { from: 0 },
        None,
        b"a",
        1,
    ));
    let reader = pool.reader().unwrap();
    reader.take_page_reads().unwrap();
    let updated = reader.resume_watched_inputs("m").unwrap();
    let delta = reader.take_page_reads().unwrap();
    assert_eq!(updated[0].stored, 1);
    assert_eq!(updated, reader.known_watched_inputs("m").unwrap());
    eprintln!("one unobserved append: {delta} pages versus {pages}");
    assert!(delta < pages / 2);
}

#[test]
fn watched_positions_keep_byte_paths_and_apply_appends_at_the_same_inode() {
    let fixture = WriterArchive::new();
    // The later owner sorts before the old location in the path index.
    let old = b"/source-\xff";
    let new = b"/source-\xfe";
    let at = |path: &[u8], size: u64| {
        let mut o = seen("m", &String::from_utf8_lossy(path), 100 - size as i64);
        o.path_bytes = path.to_vec();
        o.facts = Some(crate::FileFacts {
            device: 1,
            inode: 2,
            size,
            mtime_ns: 10 + i128::from(size),
            ctime_ns: 20 + i128::from(size),
        });
        Some(o)
    };
    let first = fixture.store_step(rollout("a", Change::First, at(old, 3), b"abc", 3));
    compare_restart(&fixture);
    fixture.store_step(rollout("a", Change::Disappeared, at(old, 3), b"", 3));
    compare_restart(&fixture);
    fixture.store_step(rollout("a", Change::Unchanged, at(new, 3), b"", 3));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "a",
        Change::Appended { from: 3 },
        at(new, 5),
        b"de",
        5,
    ));
    compare_restart(&fixture);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let known = reader.known_watched_inputs("m").unwrap();
    assert_eq!(
        known
            .iter()
            .map(|i| i.path_bytes.as_slice())
            .collect::<Vec<_>>(),
        [new.as_slice(), old.as_slice()]
    );
    let appended = crate::FileFacts {
        device: 1,
        inode: 2,
        size: 5,
        mtime_ns: 15,
        ctime_ns: 25,
    };
    for (path, facts) in [(old, None), (new, Some(appended))] {
        let input = known.iter().find(|i| i.path_bytes == path).unwrap();
        assert_eq!(input.facts, facts);
        assert_eq!((input.chain, input.stored), (Some(first.chain), 5));
        assert_eq!(
            reader.known_watched_input_at("m", path).unwrap().as_ref(),
            Some(input)
        );
    }
}

#[test]
fn watched_rollout_aliases_follow_rewrites_with_only_recorded_file_facts() {
    let fixture = WriterArchive::new();
    let alias = "/synthetic/archived/rollout.jsonl.zst";
    let live = "/synthetic/sessions/rollout.jsonl";
    fixture.store_step(rollout(
        "rollout",
        Change::First,
        observed("m", live, 6, Some((1, 2, 3, 10, 11))),
        b"one",
        3,
    ));
    compare_restart(&fixture);
    fixture.store_step(rollout(
        "rollout",
        Change::Unchanged,
        observed("m", alias, 5, Some((1, 3, 31, 12, 13))),
        b"",
        3,
    ));
    compare_restart(&fixture);
    let second = fixture.store_step(rollout(
        "rollout",
        Change::Rewritten,
        observed("m", live, 4, Some((1, 4, 6, 14, 15))),
        b"second",
        6,
    ));
    compare_restart(&fixture);
    {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let positions = reader.known_watched_inputs("m").unwrap();
        assert_eq!(positions.len(), 2);
        for position in &positions {
            assert_eq!((position.chain, position.stored), (Some(second.chain), 6));
            assert_eq!(
                reader
                    .known_watched_input_at("m", &position.path_bytes)
                    .unwrap()
                    .as_ref(),
                Some(position)
            );
        }
        assert_eq!(positions[0].path, alias);
        assert_eq!(positions[0].facts.unwrap().inode, 3);
        assert_eq!(positions[0].facts.unwrap().mtime_ns, 12);
        assert_eq!(positions[0].facts.unwrap().size, 31);
        assert_eq!(positions[1].path, live);
        assert_eq!(positions[1].facts.unwrap().inode, 4);
        assert_eq!(positions[1].facts.unwrap().size, 6);
    }
    // A revision may advance without recording either file time.
    fixture.store_step(rollout(
        "rollout",
        Change::Appended { from: 6 },
        observed("m", live, 7, None),
        b"!",
        7,
    ));
    compare_restart(&fixture);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let positions = reader.known_watched_inputs("m").unwrap();
    assert_eq!(positions.len(), 2);
    assert_eq!(positions[0].path, alias);
    assert_eq!(positions[0].facts.unwrap().size, 31);
    assert_eq!(positions[1].path, live);
    assert_eq!(positions[1].facts, None);
    for position in &positions {
        assert_eq!((position.chain, position.stored), (Some(second.chain), 7));
        assert_eq!(
            reader
                .known_watched_input_at("m", &position.path_bytes)
                .unwrap()
                .as_ref(),
            Some(position)
        );
    }
}

#[test]
fn startup_positions_after_imports_and_a_watched_append() {
    let fixture = WriterArchive::new();
    let imports = (0..256_u32)
        .map(|i| {
            let bytes = i.to_be_bytes();
            (polylogue_model::BlobHash::of(&bytes).to_string(), bytes)
        })
        .collect::<Vec<_>>();
    fixture.store_steps(
        imports
            .iter()
            .enumerate()
            .map(|(i, (input, bytes))| {
                let mut found = seen("m", &format!("/exports/{i}"), 1);
                found.import = Some(crate::ImportMember {
                    not_expanded: None,
                    version: 1,
                    import_id: "example".into(),
                    member: format!("{i}"),
                    format: None,
                    authorship: None,
                });
                rollout(input, Change::First, Some(found), bytes, 4)
            })
            .collect(),
    );
    let read = || {
        let pool = crate::ReadPool::with_budget(&fixture.archive, 1, 6 * 64 * 1024).unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let (positions, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.known_watched_inputs("m").unwrap()
        });
        let pages = reader.take_page_reads().unwrap();
        eprintln!(
            "startup {} paths, {steps} steps, {pages} pages",
            positions.len()
        );
        (positions, steps, pages)
    };
    let (none, steps, _) = read();
    assert!(none.is_empty());
    assert!(steps < 500, "read the import history in {steps} steps");
    let pool = fixture.reads().unwrap();
    let before = pool.reader().unwrap();
    let (recent, recent_steps) = crate::fixture::steps(before.conn().unwrap(), |_| {
        before.recent_watched_paths("m", 64).unwrap()
    });
    assert!(
        recent.is_empty() && recent_steps < 500,
        "{recent_steps} steps"
    );
    assert_eq!(before.known_inputs("m").unwrap().len(), imports.len());
    // Interleave watched keys with the imported hashes in storage order.
    let watches: Vec<_> = (0..1024_u128)
        .map(|i| format!("{:032x}", i.reverse_bits()))
        .collect();
    fixture.store_steps(
        watches
            .iter()
            .enumerate()
            .map(|(i, id)| {
                rollout(
                    id,
                    Change::First,
                    observed("m", &format!("/work/{i}"), 2, Some((1, i as u64, 0, 1, 1))),
                    b"",
                    0,
                )
            })
            .collect(),
    );
    let (watched, _, _) = read();
    assert_eq!(watched.len(), watches.len());
    assert!(before.known_watched_inputs("m").unwrap().is_empty());
    fixture.store_step(rollout(
        &watches[0],
        Change::Appended { from: 0 },
        None,
        b"a",
        1,
    ));
    let (after, _, _) = read();
    assert_eq!(after[0].stored, 1);
    assert_eq!(after[1..], watched[1..]);

    // Sixty-four recently active files suffice, including a file which
    // appeared in both recent commits. No older batch need be read.
    fixture.store_steps(
        watches[1..=64]
            .iter()
            .map(|id| rollout(id, Change::Appended { from: 0 }, None, b"a", 1))
            .collect(),
    );
    fixture.store_step(rollout(
        &watches[2],
        Change::Appended { from: 1 },
        None,
        b"b",
        2,
    ));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader.take_page_reads().unwrap();
    let (mut recent, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        reader.recent_watched_paths("m", 64).unwrap()
    });
    eprintln!(
        "recent files {steps} VM steps, {} pages",
        reader.take_page_reads().unwrap()
    );
    assert!(steps < 15_000, "read older revisions in {steps} steps");
    recent.sort();
    let mut expected = (1..=64)
        .map(|i| format!("/work/{i}").into_bytes())
        .collect::<Vec<_>>();
    expected.sort();
    assert_eq!(recent, expected);
}

#[test]
fn active_path_ignores_old_sightings_at_another_location() {
    fn lookup(count: u64) -> (u64, u64) {
        let fixture = WriterArchive::new();
        let other = "/synthetic/archive";
        let mut steps = vec![rollout(
            "active",
            Change::First,
            observed("m", SESSION, 1, Some((1, 1, 1, 1, 1))),
            b"r",
            1,
        )];
        for i in 1..=count {
            steps.push(rollout(
                "active",
                Change::Unchanged,
                observed("m", other, i as i64, Some((1, i, 1, 1, 1))),
                b"",
                1,
            ));
        }
        // A different machine before the append and a new path after it
        // cannot displace the local owner of that revision.
        steps.push(rollout(
            "active",
            Change::Unchanged,
            observed("remote", other, 2, Some((1, 3, 1, 1, 1))),
            b"",
            1,
        ));
        steps.push(rollout(
            "active",
            Change::Appended { from: 1 },
            None,
            b"r",
            2,
        ));
        steps.push(rollout(
            "active",
            Change::Unchanged,
            observed("m", "/synthetic/new", 3, Some((1, 4, 2, 1, 1))),
            b"",
            2,
        ));
        fixture.store_steps(steps);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let (found, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader
                .known_watched_input_at("m", SESSION.as_bytes())
                .unwrap()
                .unwrap()
        });
        let pages = reader.take_page_reads().unwrap();
        assert_eq!(found.stored, 2);
        assert_eq!(found.facts.unwrap().size, 1);
        let all = reader.known_watched_inputs("m").unwrap();
        assert!(all.contains(&found));
        assert_eq!(all.len(), 3);
        let owner = reader
            .known_watched_input_at("m", other.as_bytes())
            .unwrap()
            .unwrap();
        assert!(all.contains(&owner));
        // The append has no recorded file times, so older facts are stale.
        assert!(owner.facts.is_none());
        (steps, pages)
    }
    let small = lookup(32);
    let large = lookup(4096);
    eprintln!(
        "active file at 32 and 4096 sightings elsewhere (VM steps, pages): {small:?} and {large:?}"
    );
    assert!(large.0 <= small.0 + 100 && large.1 <= small.1 + 8);
}
