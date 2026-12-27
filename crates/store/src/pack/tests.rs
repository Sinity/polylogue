//! The handwritten vectors (`vectors/write.py`), read by this build.

mod files;

use super::*;
use crate::StoreError;
use crate::fixture::writer::WriterArchive;
use rusqlite::Connection;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(serde::Deserialize)]
struct Case {
    after: Vec<String>,
    outcome: String,
    counts: BTreeMap<String, u64>,
}

fn cases() -> BTreeMap<String, Case> {
    serde_json::from_str(include_str!("vectors/cases.json")).unwrap()
}

fn vector(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("src/pack/vectors/{name}.pack"))
}

fn import(w: &WriterArchive, name: &str) -> crate::Result<Imported> {
    w.archive.import_pack(w.writer.archive(), &vector(name))
}

fn named(counts: &BTreeMap<Outcome, u64>) -> BTreeMap<String, u64> {
    counts
        .iter()
        .map(|(outcome, count)| (outcome.as_str().to_owned(), *count))
        .collect()
}

/// What a report says of the pack as a whole: the worst of its records.
fn whole(counts: &BTreeMap<Outcome, u64>) -> &'static str {
    if counts.contains_key(&Outcome::Conflicting) {
        "conflicting"
    } else if counts.contains_key(&Outcome::Accepted) {
        "accepted"
    } else {
        "repeated"
    }
}

/// Every capture row, without what says when it arrived here.
fn held(w: &WriterArchive) -> Vec<String> {
    let db = crate::archive::open_read(&w.archive.paths().inputs_db()).unwrap();
    [
        "SELECT n.id || ' ' || v.sequence || ' ' || v.input || ' ' || v.number || ' ' || v.kind
             || ' ' || v.chain || ' ' || v.length FROM revision v JOIN recorder n ON n.pk = v.recorder
         ORDER BY 1",
        "SELECT o.id || ' ' || o.kind || ' ' || hex(o.path_bytes) || ' ' || ifnull(o.revision, '-')
             || ' ' || ifnull(o.length, '-') FROM observation o ORDER BY 1",
        "SELECT input || ' ' || chain || ' ' || chain_offset || ' ' || length || ' ' || hex(blob)
             || ' ' || blob_offset FROM extent ORDER BY 1",
        "SELECT arrangement || ' ' || sequence || ' ' || hex(sources) FROM assembled ORDER BY 1",
        "SELECT kind || ' ' || identity || ' ' || conflict || ' ' || record FROM pack_record ORDER BY 1",
        "SELECT hex(hash) || ' ' || length FROM blob ORDER BY 1",
        "SELECT hex(id) || ' ' || complete FROM pack ORDER BY 1",
    ]
    .iter()
    .flat_map(|sql| {
        db.prepare(sql)
            .unwrap()
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
    })
    .collect()
}

#[test]
fn every_vector_has_the_outcome_written_for_it() {
    for (name, case) in cases() {
        let w = WriterArchive::new();
        for before in &case.after {
            import(&w, before).unwrap();
        }
        let before = held(&w);
        match import(&w, &name) {
            Ok(report) => {
                assert_eq!(whole(&report.counts), case.outcome, "{name}");
                assert_eq!(named(&report.counts), case.counts, "{name}");
            }
            Err(StoreError::Pack(refusal)) => {
                assert_eq!(refusal.outcome.as_str(), case.outcome, "{name}: {refusal}");
                // Copied blobs can stay; nothing names them.
                let named = |rows: &[String]| {
                    let mut rows = rows.to_vec();
                    rows.retain(|row| row.split(' ').count() != 2);
                    rows
                };
                assert_eq!(named(&held(&w)), named(&before), "{name}");
            }
            Err(error) => panic!("{name}: {error}"),
        }
    }
}

/// The two packs of one chain, and one that repeats the first in another
/// order, leave the same rows in every order that can be imported.
#[test]
fn the_order_and_repetition_of_packs_change_nothing() {
    let after = |names: &[&str]| {
        let w = WriterArchive::new();
        for name in names {
            import(&w, name).unwrap();
        }
        held(&w)
    };
    let once = after(&["stream", "repartitioned", "continued"]);
    for other in [
        &["stream", "continued", "repartitioned"][..],
        &["repartitioned", "stream", "continued"],
        &[
            "stream",
            "continued",
            "repartitioned",
            "continued",
            "stream",
        ],
    ] {
        assert_eq!(after(other), once, "{other:?}");
    }
}

fn exporter() -> Exporter {
    Exporter {
        archive: "test".into(),
        build: "test".into(),
        at: 1,
    }
}

fn export(w: &WriterArchive, name: &str, since: &[&PathBuf]) -> PathBuf {
    let path = w.archive.paths().home().join(name);
    let selection = Selection {
        since: since.iter().map(|path| (*path).clone()).collect(),
    };
    w.archive
        .export_pack(&path, &selection, exporter())
        .unwrap();
    path
}

/// What [`held`] shows beside which packs it came by.
fn evidence(w: &WriterArchive) -> Vec<String> {
    let packs: Vec<_> = held(w)
        .into_iter()
        .filter(|row| row.split(' ').count() == 2 && row.ends_with(" 1"))
        .map(|row| row.split(' ').next().unwrap().to_owned())
        .collect();
    let mut rows = held(w);
    rows.retain(|row| !packs.iter().any(|pack| row.starts_with(pack.as_str())));
    rows
}

/// What another archive exported of packs it had imported is the evidence
/// those packs hold, whole or in two parts.
#[test]
fn an_export_of_imported_packs_restores_the_same_evidence() {
    let w = WriterArchive::new();
    import(&w, "stream").unwrap();
    let base = export(&w, "base.pack", &[]);
    import(&w, "continued").unwrap();
    let rest = export(&w, "rest.pack", &[&base]);
    let whole = export(&w, "whole.pack", &[]);
    let again = WriterArchive::new();
    for part in [&base, &rest] {
        again
            .archive
            .import_pack(again.writer.archive(), part)
            .unwrap();
    }
    assert_eq!(evidence(&again), evidence(&w));
    let once = WriterArchive::new();
    once.archive
        .import_pack(once.writer.archive(), &whole)
        .unwrap();
    assert_eq!(evidence(&once), evidence(&w));
    let repeated = once
        .archive
        .import_pack(once.writer.archive(), &base)
        .unwrap();
    assert_eq!(
        repeated.counts.keys().collect::<Vec<_>>(),
        [&Outcome::Repeated]
    );
    let early = WriterArchive::new();
    let refused = early
        .archive
        .import_pack(early.writer.archive(), &rest)
        .unwrap_err();
    assert!(
        matches!(&refused, StoreError::Pack(refusal) if refusal.outcome == Outcome::Missing),
        "{refused}"
    );
}

/// A stored blob no input names is an original too. Leaving its record out
/// would lose it without a trace.
#[test]
fn an_export_states_the_bodies_nothing_names() {
    let w = WriterArchive::new();
    let body = w.archive.prepare_bytes(&b"kept by its hash"[..]).unwrap();
    let hash = body.hash();
    w.writer.archive().store_blobs(vec![body]).unwrap();
    let pack = export(&w, "body.pack", &[]);
    let restored = WriterArchive::new();
    let report = restored
        .archive
        .import_pack(restored.writer.archive(), &pack)
        .unwrap();
    assert_eq!(report.counts, BTreeMap::from([(Outcome::Accepted, 1)]));
    let blobs = restored.archive.blobs().unwrap();
    assert_eq!(
        blobs
            .read_range(&hashed_blobs::Hash(hash.0), 0, 16)
            .unwrap(),
        b"kept by its hash"
    );
}

/// An import stopped at any point leaves a part that importing again
/// completes, and no record names a blob that is not stored.
#[test]
fn an_import_stopped_anywhere_is_completed_by_the_next() {
    let whole = WriterArchive::new();
    import(&whole, "stream").unwrap();
    for point in ["pack.blobs", "pack.blobs_stored", "pack.records"] {
        let w = WriterArchive::new();
        crate::fault::arm(point, "", crate::fault::Action::Fail, 0, 1);
        let stopped = import(&w, "stream");
        crate::fault::clear();
        if point != "pack.blobs" {
            stopped.unwrap_err();
        }
        import(&w, "stream").unwrap();
        assert_eq!(held(&w), held(&whole), "{point}");
    }
}
