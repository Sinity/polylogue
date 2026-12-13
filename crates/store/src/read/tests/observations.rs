use crate::Change;
use crate::fixture::writer::{SourceStep, WriterArchive, seen};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A step of `input` (a Codex rollout) seen by `machine` at `path` at
/// `seen_at`, its file of size `length` (a different file per `inode`);
/// a disappearance records the file gone instead. The new bytes come
/// from `bytes`.
fn seen_step<'a>(
    bytes: &'a [u8],
    input: &'a str,
    length: u64,
    change: Change,
    at: Option<(&str, &str, i64, u64)>,
) -> SourceStep<'a> {
    let observation = at.map(|(machine, path, seen_at, inode)| {
        let mut observation = seen(machine, path, seen_at);
        observation.facts = (change != Change::Disappeared).then_some(crate::FileFacts {
            device: 1,
            inode,
            size: length,
            mtime_ns: length.into(),
            ctime_ns: length.into(),
        });
        observation
    });
    let new = match change {
        Change::Appended { from } => length - from,
        Change::Disappeared => 0,
        _ => length,
    };
    SourceStep {
        input,
        format: "codex",
        change,
        observation,
        bytes: &bytes[..usize::try_from(new).unwrap()],
        length,
    }
}

/// `source` grown `count` times, each step seen as another file at
/// `/source` and observed later steps at earlier times; an import of the
/// same path; `gone` seen gone; `other` seen on another machine.
/// The archive and the imported input's name.
fn history(count: u64) -> (WriterArchive, String) {
    let fixture = WriterArchive::new();
    let bytes = vec![b'r'; 9000];
    let mut steps = Vec::new();
    for number in 1..=count {
        let change = if number == 1 {
            Change::First
        } else {
            Change::Appended { from: number - 1 }
        };
        let seen_at = (count - number) as i64;
        steps.push(seen_step(
            &bytes,
            "source",
            number,
            change,
            Some(("synthetic", "/source", seen_at, number)),
        ));
    }
    // An import is named by its bytes.
    let import = polylogue_model::BlobHash::of(&bytes).to_string();
    let mut imported = seen_step(
        &bytes,
        &import,
        9000,
        Change::First,
        Some(("synthetic", "/source", 1, 0)),
    );
    if let Some(observation) = &mut imported.observation {
        observation.import = Some(crate::ImportMember {
            not_expanded: None,
            version: 1,
            import_id: "import-source".into(),
            member: "source".into(),
            format: None,
            authorship: None,
        });
    }
    steps.push(imported);
    steps.push(seen_step(&bytes, "gone", 10, Change::First, None));
    steps.push(seen_step(
        &bytes,
        "gone",
        10,
        Change::Disappeared,
        Some(("synthetic", "/gone", 3, 0)),
    ));
    steps.push(seen_step(
        &bytes,
        "other",
        7000,
        Change::First,
        Some(("elsewhere", "/source", 4, 0)),
    ));
    // One commit per step, as each was seen apart.
    for step in steps {
        fixture.store_step(step);
    }
    (fixture, import)
}

#[test]
fn current_source_positions_use_commit_order_and_exclude_imports() {
    let (fixture, import) = history(80);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let known = reader.known_watched_inputs("synthetic").unwrap();
    assert_eq!(known.len(), 2);
    let source = known.iter().find(|input| input.path == "/source").unwrap();
    assert_eq!(source.input_id, "source");
    assert_eq!(source.stored, 80);
    assert_eq!(source.facts.unwrap().size, 80);
    assert!(
        known
            .iter()
            .find(|input| input.path == "/gone")
            .unwrap()
            .facts
            .is_none()
    );
    let at = reader
        .known_watched_input_at("synthetic", b"/source")
        .unwrap()
        .unwrap();
    assert_eq!((at.input_id.as_str(), at.stored), ("source", 80));
    let imported = reader.known_inputs("synthetic").unwrap();
    assert_eq!(
        imported
            .iter()
            .find(|input| input.path == "/source")
            .unwrap()
            .input_id,
        import
    );
    assert_eq!(
        reader.known_watched_inputs("elsewhere").unwrap()[0].input_id,
        "other"
    );
}

fn read_work(count: u64) -> usize {
    let (fixture, _) = history(count);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let work = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&work);
    conn.progress_handler(
        100,
        Some(move || {
            observed.fetch_add(100, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    assert_eq!(reader.known_watched_inputs("synthetic").unwrap().len(), 2);
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();
    work.load(Ordering::Relaxed)
}

#[test]
fn doubling_observation_history_does_not_rescan_it_for_each_observation() {
    let smaller = read_work(80);
    let larger = read_work(160);
    assert!(
        larger < smaller * 4,
        "SQLite work grew from {smaller} to {larger} steps"
    );
}

#[test]
fn an_observation_keeps_the_host_name_it_was_made_under() {
    let fixture = WriterArchive::new();
    let bytes = b"synthetic bytes";
    let step = |input, path: &str, host: &str| {
        let mut observation = seen("machine-1", path, 1);
        observation.host = host.into();
        SourceStep {
            input,
            format: "codex",
            change: Change::First,
            observation: Some(observation),
            bytes,
            length: bytes.len() as u64,
        }
    };
    // The machine is renamed between the two observations; the new name
    // sorts first, so a lookup through the machine's names finds it first.
    fixture.store_step(step("before-rename", "/home/op/a", "zeta"));
    fixture.store_step(step("after-rename", "/home/op/b", "alpha"));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let host = |path: &str| {
        reader
            .last_source_observation(crate::source_read::SourceSelector {
                origin: "codex".into(),
                machine: "machine-1".into(),
                path_bytes: path.as_bytes().to_vec(),
            })
            .unwrap()
            .unwrap()
            .1
            .host
    };
    assert_eq!(host("/home/op/a").as_deref(), Some("zeta"));
    assert_eq!(host("/home/op/b").as_deref(), Some("alpha"));
}
