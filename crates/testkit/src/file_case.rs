//! What tools' files show a reader, stated as cases: the files, and the
//! answer written by hand. [`check`] gives the files to the real engine in
//! several ways and compares the archives before it asks the reader: every
//! index table ([`polylogue_store::index_rows`]) where the archives hold the
//! same revisions, and what is shown and searched where a file was stored in
//! other pieces, which gives its chains other numbers and ranges.

use crate::authored::Authored;
use crate::schedule::{
    Schedule, WHOLE_FILES, begin_delivery, begin_step, deliver_all, path_of, store_pass,
};
use crate::{ClaudeHome, File, every_session, index_differences, search_index, set_index_aside};
use polylogue_engine::Engine;
use polylogue_store::index_rows;
use std::path::Path;

/// Files, how they reach the archive, and what a reader is shown of them.
pub struct FileCase<'a> {
    /// In the order they are first written. A path that occurs again is the
    /// same file saved with other contents.
    pub files: &'a [File],
    pub schedules: Schedules<'a>,
    /// Asserts the answer, written by hand.
    pub shows: &'a dyn Fn(&ClaudeHome),
}

/// The ways a case's files reach the archive.
#[derive(Clone, Copy)]
pub enum Schedules<'a> {
    /// Each file whole ([`Schedule::whole`]); each in two pieces, the last
    /// file first, with a restart after the first piece
    /// ([`Schedule::in_pieces`]); then the index of the last built again from
    /// the stored bytes, with the files gone.
    Standard,
    /// Those, and these.
    Also(&'a [Schedule]),
    /// Each file whole, and these in place of the pieces: for files whose
    /// case is the order they are saved in.
    Saved(&'a [Schedule]),
}

/// Delivers the files in each of the case's ways, each into its own archive
/// from the same paths, which name the inputs. All show the same and give
/// the case's answer, those that store the same revisions have the same
/// index rows, and a further pass over the same files reads and stores
/// nothing.
pub fn check(case: FileCase<'_>) {
    check_with(case, &[]);
}

/// [`check`], with records written into each archive itself.
pub(crate) fn check_with(case: FileCase<'_>, authored: &[Authored]) {
    let FileCase {
        files,
        schedules,
        shows,
    } = case;
    let mut home = ClaudeHome::new();
    let settled = |home: &ClaudeHome, engine: &mut Engine, how: &str| {
        let again = store_pass(engine);
        assert_eq!(
            (again.inputs_changed, again.bytes_read, again.bytes_stored),
            (0, 0, 0),
            "{how}: a pass over unchanged files"
        );
        let report = engine.writer().flush().expect("settle the index");
        assert!(report.errors.is_empty(), "{how}: {:?}", report.errors);
        assert_eq!(
            index_rows::pending(&home.index_db()).expect("read the queues"),
            index_rows::Queued::default(),
            "{how}: composition, summaries and search are done"
        );
        begin_step("read what is shown".into());
        shows(home);
    };
    let mut ways = vec![Schedule::whole(files)];
    if let Schedules::Also(more) | Schedules::Saved(more) = schedules {
        ways.extend_from_slice(more);
    }
    if !matches!(schedules, Schedules::Saved(_)) {
        ways.push(Schedule::in_pieces(files));
    }
    let mut whole = None;
    for (n, schedule) in ways.iter().enumerate() {
        std::fs::remove_dir_all(&home.home).expect("clear the home");
        std::fs::create_dir_all(home.file("")).expect("the project directory");
        home.root = home.dir.path().join(format!("archive-{n}"));
        let how = format!("{schedule:?}");
        begin_delivery(&how);
        let (mut engine, _lock) = deliver_all(&home, files, authored, schedule, None);
        settled(&home, &mut engine, &how);
        let (index, shown, searched) = whole
            .get_or_insert_with(|| (home.index_db(), every_session(&home), search_index(&home)));
        if schedule.stores_whole_contents(files) {
            assert_same_rows(index, &home.index_db(), &how);
        } else {
            assert_eq!(&every_session(&home), shown, "{how}");
            assert_eq!(&search_index(&home), searched, "{how}");
        }
    }
    let kept = set_index_aside(&home);
    for file in files {
        // A path that occurs twice is gone the second time.
        std::fs::remove_file(path_of(&home, file)).ok();
    }
    let how = REBUILT;
    begin_delivery(how);
    let (mut engine, _lock) = home.engine(WHOLE_FILES);
    store_pass(&mut engine);
    settled(&home, &mut engine, how);
    assert_same_rows(&kept, &home.index_db(), how);
}

/// The last way of every case.
pub(crate) const REBUILT: &str = "the index built again without the files";

fn assert_same_rows(first: &Path, second: &Path, how: &str) {
    let found = index_differences(first, second);
    assert!(found.is_empty(), "{how}\n{found}");
}
