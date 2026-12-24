//! Every origin's golden inputs (`examples/sources/<origin>/<case>/`) stored
//! and read back: what each format's rows are is the parsers' own tests'
//! matter, that they come from the stored bytes alone is this one's.
use super::*;
use polylogue_sources::Support;
use polylogue_store::index_rows;
use polylogue_testkit::ClaudeHome;

/// The parts of the first build, small enough that most inputs are read in
/// several, and of the second, which reads each input whole.
const PARTS: [u64; 2] = [256, 1 << 20];

/// Ends the engine once its summaries and search entries are written, and
/// leaves its index at the returned path.
fn close(engine: Engine, w: &ClaudeHome) -> PathBuf {
    let report = engine.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    drop(engine);
    let index = w.index_db();
    assert_eq!(
        index_rows::pending(&index).unwrap(),
        index_rows::Queued::default()
    );
    index
}

/// The index built as each input was imported, and the one built from the
/// archive, with no source file ever at the recorded path, hold the same
/// rows, however the inputs were divided for reading.
#[test]
fn every_golden_input_rebuilds_the_same_rows_from_the_archive_alone() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sources");
    let mut inputs = 0;
    for origin in polylogue_sources::ORIGINS
        .iter()
        .filter(|origin| origin.support != Support::Kept)
    {
        let Ok(cases) = std::fs::read_dir(examples.join(origin.name)) else {
            continue;
        };
        let mut cases: Vec<_> = cases.map(|case| case.unwrap().path()).collect();
        cases.sort();
        let w = ClaudeHome::new();
        let imported = {
            let (mut engine, _lock) = engine(&w, PARTS[0]);
            for case in &cases {
                let recorded = std::fs::read_to_string(case.join("path")).unwrap();
                let input = std::fs::read_dir(case)
                    .unwrap()
                    .map(|entry| entry.unwrap().path())
                    .find(|path| path.file_stem().is_some_and(|stem| stem == "input"))
                    .unwrap();
                let captured =
                    StagedImport::stream(&engine.archive, std::fs::File::open(input).unwrap())
                        .unwrap();
                let mut report = ImportReport::default();
                engine
                    .import_captured(
                        &Path::new("/recorded").join(recorded.trim().trim_start_matches('/')),
                        origin,
                        captured,
                        None,
                        &mut report,
                    )
                    .unwrap();
                assert!(
                    report.work.errors.is_empty(),
                    "{}: {report:?}",
                    case.display()
                );
                inputs += report.imported.len();
            }
            assert_eq!(
                w.count(
                    "SELECT count(*) AS n FROM parse_state WHERE used>0 AND failure_kind IS NULL"
                ),
                w.count("SELECT count(*) AS n FROM inputs.input"),
                "every {} input is read",
                origin.name
            );
            close(engine, &w)
        };
        // The index, with its full-text files, makes way for the second.
        let first = w.dir.path().join("first");
        std::fs::rename(imported.parent().unwrap(), &first).unwrap();
        let (mut engine, _lock) = engine(&w, PARTS[1]);
        let rebuilt = engine.run_until_idle().unwrap();
        assert!(rebuilt.errors.is_empty(), "{}: {rebuilt:?}", origin.name);
        let second = close(engine, &w);
        let compared =
            index_rows::compare(&first.join(imported.file_name().unwrap()), &second, 5).unwrap();
        let differences: String = compared
            .differences
            .iter()
            .map(ToString::to_string)
            .collect();
        assert!(differences.is_empty(), "{}: {differences}", origin.name);
    }
    assert!(inputs > 90, "{inputs} golden inputs");
}
