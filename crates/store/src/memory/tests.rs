use super::*;
use crate::fixture::writer::WriterArchive;

fn index_writer(archive: &crate::Archive) -> Component {
    archive
        .memory()
        .into_iter()
        .find(|component| component.name == "index writer page cache")
        .expect("the index writer is reported")
}

/// An index filling from empty is written with the fill's page cache; once
/// filled, its writer keeps the serving size (docs/operations.md#memory).
#[test]
fn the_index_writer_fills_with_the_fill_cache_and_then_serves_with_the_smaller_one() {
    let dir = tempfile::tempdir().unwrap();
    let w = WriterArchive::at(&dir.path().join("archive"));
    w.writer.flush().unwrap();
    let filling = index_writer(&w.archive);
    assert_eq!(filling.limit_bytes, Some(INDEX_FILL_CACHE));
    // Sampled by the writer itself between its turns.
    assert!(
        filling.used_bytes.is_some_and(|used| used > 0),
        "{filling:?}"
    );

    w.writer.index_filled();
    w.writer.flush().unwrap();
    assert_eq!(
        index_writer(&w.archive).limit_bytes,
        Some(INDEX_WRITER_CACHE)
    );
}

#[test]
fn a_component_leaves_the_report_with_its_owner() {
    let dir = tempfile::tempdir().unwrap();
    let w = WriterArchive::at(&dir.path().join("archive"));
    let probe = w.archive.track_memory("probe", 1 << 20, || None);
    let named = |name: &str| {
        w.archive
            .memory()
            .into_iter()
            .filter(|component| component.name == name)
            .count()
    };
    assert_eq!(named("probe"), 1);
    drop(probe);
    assert_eq!(named("probe"), 0);
}
