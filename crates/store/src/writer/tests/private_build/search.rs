//! Native full-text recovery across a committed batch and a killed writer.
use super::{Paths, crash_test_at};
use crate::archive::{cache, open_write};
use crate::cancellation::Cancellation;
use crate::fault::{self, Action};
use crate::search::{SnippetIndex, files, ranked_texts};
use crate::text_rows::{SearchFill, intern};
use rusqlite::{Connection, params};
use std::path::Path;

const INITIAL: [(&str, i64); 5] = [
    ("retained cedar cedar", 3),
    ("vanished juniper", 2),
    ("transferred amber", 1),
    ("replacement maple", 0),
    ("unfinished birch", 0),
];

fn create(root: &Path) -> Connection {
    let paths = Paths::of(root);
    std::fs::create_dir_all(&paths.dir).unwrap();
    let index = open_write(&paths.build, cache::SETUP).unwrap();
    crate::schema::ensure_build_index(&index).unwrap();
    for (n, (text, bits)) in INITIAL.into_iter().enumerate() {
        let id = text_entry(&index, text, bits);
        assert_eq!(id, n as i64 + 1);
    }
    index
}

fn text_entry(index: &Connection, text: &str, bits: i64) -> i64 {
    let id = intern(index, text).unwrap();
    membership(index, id, bits);
    id
}

fn membership(index: &Connection, id: i64, bits: i64) {
    index
        .execute(
            "UPDATE text SET indexed = ?2 WHERE id = ?1",
            params![id, bits],
        )
        .unwrap();
}

fn finish(index: &Connection, mut fill: SearchFill) {
    let sorted = std::path::Path::new(index.path().unwrap()).with_file_name("sorted");
    fill.settle(index, sorted).unwrap();
    fill.wait().unwrap();
}

fn fill(index: &Connection) {
    finish(
        index,
        SearchFill::start(
            index,
            32 << 20,
            &Cancellation::default(),
            Default::default(),
        )
        .unwrap(),
    );
}

fn rank(index: &Connection, kind: SnippetIndex, words: &str) -> Vec<(i64, f64)> {
    index
        .prepare(&format!(
            "SELECT text_id, rank FROM ({}) ORDER BY rank, text_id",
            ranked_texts(kind, "?1", None, None)
        ))
        .unwrap()
        .query_map([words], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn search_fill_crash_child() {
    let Some(root) = std::env::var_os("POLYLOGUE_PRIVATE_BUILD_ROOT") else {
        return;
    };
    let root = Path::new(&root);
    let paths = Paths::of(root);
    drop(create(root));
    std::fs::copy(&paths.build, root.join("older-build")).unwrap();
    let index = open_write(&paths.build, cache::SETUP).unwrap();
    assert_eq!(text_entry(&index, "old suffix willow", 3), 6);
    fill(&index);
    // Texts 1 and 5 are in the same file. Its earlier commit holds both
    // entries for 1. Both entries for 5 are being written when it dies.
    membership(&index, 5, 3);
    fault::arm(
        "search.build.before_commit",
        "1.db",
        Action::StopProcess,
        0,
        1,
    );
    fill(&index);
    panic!("the search transaction was not interrupted");
}

#[test]
fn a_kill_keeps_committed_search_and_an_older_snapshot_can_reuse_a_text_key() {
    let directory = crash_test_at(
        "writer::tests::private_build::search::search_fill_crash_child",
        "search.build.before_commit",
    );
    let root = directory.path();
    let paths = Paths::of(root);
    let before = open_write(&paths.build, cache::SETUP).unwrap();
    let files = files::paths(&before).unwrap().unwrap();
    // Opening read-write allows SQLite to roll back the killed transaction.
    let shard = Connection::open(&files[1]).unwrap();
    for table in ["text_fts", "output_fts"] {
        let ids: Vec<i64> = shard
            .prepare(&format!(
                "SELECT id FROM {table}_docsize WHERE id>0 ORDER BY id"
            ))
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(ids, [1], "{table}");
    }
    drop(shard);
    drop(before);
    std::fs::copy(root.join("older-build"), &paths.build).unwrap();
    let mut index = open_write(&paths.build, cache::SETUP).unwrap();
    let control = create(&root.join("control"));
    for database in [&index, &control] {
        membership(database, 2, 0);
        membership(database, 3, 2);
        membership(database, 4, 2);
        membership(database, 5, 3);
        assert_eq!(text_entry(database, "new suffix ash", 1), 6);
    }
    fill(&control);

    fault::arm("search.build.fold_text", "1", Action::Fail, 0, 1);
    let resumed = SearchFill::resume(
        &mut index,
        32 << 20,
        &Cancellation::default(),
        5,
        Default::default(),
    )
    .unwrap();
    finish(&index, resumed);
    fault::clear();
    assert_eq!(crate::search::files::paths(&index).unwrap().unwrap(), files);
    for database in [&control, &index] {
        crate::search::files::attach(database).unwrap();
    }
    for kind in [SnippetIndex::Prose, SnippetIndex::Output] {
        for words in [
            "cedar OR ash OR maple OR amber OR birch",
            "cedar cedar",
            "willow",
            "juniper",
        ] {
            assert_eq!(
                rank(&index, kind, words),
                rank(&control, kind, words),
                "{words}"
            );
        }
    }
    let matched = |kind, words| {
        rank(&index, kind, words)
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>()
    };
    assert_eq!(matched(SnippetIndex::Prose, "ash"), [6]);
    assert_eq!(matched(SnippetIndex::Output, "amber OR maple"), [3, 4]);
    assert_eq!(matched(SnippetIndex::Output, "birch"), [5]);
    assert!(matched(SnippetIndex::Output, "ash OR willow OR juniper").is_empty());
}

#[test]
fn private_search_replaces_unusable_files_without_losing_the_main_database() {
    for damage in ["old", "slot", "set", "broken", "missing", "installed"] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let mut index = create(root);
        fill(&index);
        let old = files::paths(&index).unwrap().unwrap();
        match damage {
            "old" => Connection::open(&old[1])
                .unwrap()
                .pragma_update(None, "user_version", 0)
                .unwrap(),
            "slot" => {
                let hold = root.join("swapped");
                std::fs::rename(&old[0], &hold).unwrap();
                std::fs::rename(&old[1], &old[0]).unwrap();
                std::fs::rename(&hold, &old[1]).unwrap();
            }
            "set" => {
                let foreign = create(&root.join("foreign"));
                fill(&foreign);
                let foreign = files::paths(&foreign).unwrap().unwrap();
                std::fs::copy(&foreign[1], &old[1]).unwrap();
            }
            "broken" => std::fs::write(&old[1], b"not a database").unwrap(),
            "missing" => std::fs::remove_file(&old[1]).unwrap(),
            "installed" => {
                let paths = Paths::of(root);
                index
                    .execute("VACUUM INTO ?1", [paths.index.to_str().unwrap()])
                    .unwrap();
            }
            _ => unreachable!(),
        }
        let resumed = SearchFill::resume(
            &mut index,
            32 << 20,
            &Cancellation::default(),
            5,
            Default::default(),
        )
        .unwrap();
        finish(&index, resumed);
        files::attach(&index).unwrap();
        assert_ne!(files::paths(&index).unwrap().unwrap(), old, "{damage}");
        for kind in [SnippetIndex::Prose, SnippetIndex::Output] {
            let found = rank(&index, kind, "cedar");
            assert_eq!(found.len(), 1, "{damage}");
            assert_eq!(found[0].0, 1, "{damage}");
        }
        if damage == "installed" {
            let incumbent = crate::archive::open_read(&Paths::of(root).index).unwrap();
            assert_eq!(files::paths(&incumbent).unwrap().unwrap(), old);
            assert_eq!(rank(&incumbent, SnippetIndex::Prose, "cedar")[0].0, 1);
        }
    }
}
