use super::*;
use crate::fixture::writer::{WriterArchive, message};
use polylogue_model::{Block, Message, Role};

fn said(session: &str, name: &str, at: i64) -> Message {
    let text = vec![Block::Text { text: name.into() }];
    message(name, session, Role::User, at, text)
}

fn count(w: &WriterArchive, sql: &str) -> i64 {
    crate::archive::open_read(&w.archive.index_db())
        .unwrap()
        .scalar(sql, [])
        .unwrap()
}

const LINES: &str = "SELECT count(*) FROM transcript_line";

/// A fill stopped halfway goes on after the restart, and its end gives the
/// rows of an index that was served throughout.
#[test]
fn a_fill_stopped_halfway_ends_with_the_rows_of_a_served_index() {
    let write = |w: &mut WriterArchive, names: &[&str]| {
        for session in ["s", "t"] {
            let messages = names
                .iter()
                .enumerate()
                .map(|(n, name)| said(session, name, 1_000 * n as i64))
                .collect();
            w.write(session, messages);
        }
        w.writer.flush().unwrap();
    };
    let mut filled = WriterArchive::preparing();
    write(&mut filled, &["one", "two"]);
    filled.restart_preparing();
    write(&mut filled, &["three"]);
    assert_eq!(filled.writer.summarize().unwrap(), 0);
    assert_eq!(count(&filled, LINES), 0);
    let index = crate::archive::open_read(&filled.archive.index_db()).unwrap();
    assert!(!finished(&index).unwrap());

    filled.writer.index_filled();
    filled.writer.summarize().unwrap();
    assert!(finished(&index).unwrap());
    let mut served = WriterArchive::new();
    write(&mut served, &["one", "two"]);
    write(&mut served, &["three"]);
    served.writer.summarize().unwrap();
    let compared =
        crate::index_rows::compare(&served.archive.index_db(), &filled.archive.index_db(), 5)
            .unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

/// An index that starts serving before its fill ended has every index
/// reads name, and still gets its transcripts when the fill ends.
#[test]
fn a_served_index_has_the_indexes_reads_name() {
    let mut w = WriterArchive::preparing();
    w.write("s", vec![said("s", "one", 1_000)]);
    w.writer.flush().unwrap();
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    assert_eq!(missing_indexes(&index).unwrap(), READ_INDEXES);
    w.restart();
    assert_eq!(missing_indexes(&index).unwrap(), [""; 0]);
    w.writer.index_filled();
    w.writer.summarize().unwrap();
    assert!(count(&w, LINES) > 0);
}
