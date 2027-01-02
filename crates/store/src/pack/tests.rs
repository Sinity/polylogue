//! The handwritten vectors (`vectors/write.py`), read by this build.

mod files;
mod forks;
mod growth;
mod histories;
mod numbers;

use super::*;
use crate::StoreError;
use crate::fixture::writer::WriterArchive;
use rusqlite::Connection;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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

fn import_at(w: &WriterArchive, pack: &Path) -> crate::Result<Imported> {
    let (_, report) = w
        .archive
        .import_pack(w.writer.archive(), pack, &|| Ok(()))?;
    Ok(report)
}

fn import(w: &WriterArchive, name: &str) -> crate::Result<Imported> {
    import_at(w, &vector(name))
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

/// The commits each file of the archive has made.
fn commits(w: &WriterArchive) -> Vec<(i64, i64)> {
    let paths = w.archive.paths();
    [paths.inputs_db(), paths.authored_db()]
        .iter()
        .map(|file| {
            crate::archive::open_read(file)
                .unwrap()
                .query_row(
                    "SELECT (SELECT CAST(value AS INTEGER) FROM meta WHERE key = 'commit_number'),
                         count(*) FROM commit_identity",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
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
                assert_eq!(whole(&report.outcomes), case.outcome, "{name}");
                assert_eq!(named(&report.outcomes), case.counts, "{name}");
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
        ..Selection::default()
    };
    w.archive
        .export_pack(&path, &selection, "test", 1, &|| Ok(()))
        .unwrap();
    path
}

/// Compare the physical observations, revisions, extents and blobs, and
/// every exportable entry including its original witness. Native entries
/// and imported entries store that witness in different places.
fn evidence(w: &WriterArchive) -> (Vec<String>, Vec<Entry>) {
    let mut rows = held(w);
    let packs: Vec<_> = rows
        .iter()
        .filter(|row| row.split(' ').count() == 2 && row.ends_with(" 1"))
        .map(|row| row.split(' ').next().unwrap().to_owned())
        .collect();
    rows.retain(|row| {
        !row.starts_with("body ")
            && !row.starts_with("entry ")
            && !packs.iter().any(|pack| row.starts_with(pack.as_str()))
    });
    let path = export(w, "evidence.pack", &[]);
    let statements = entries(&path);
    std::fs::remove_file(path).unwrap();
    (rows, statements)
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
        import_at(&again, part).unwrap();
    }
    assert_eq!(evidence(&again), evidence(&w));
    let restored = || crate::verify::restored(again.archive.paths().home(), None).unwrap();
    let check = restored();
    assert!(check.recovery.as_ref().unwrap().complete, "{check:?}");
    // All entries and bytes are still present. Deleting the base's
    // admission alone breaks the delta's stated dependency.
    let parent = Pack::open(&base).unwrap().id;
    let damage = crate::archive::open_write(&again.archive.paths().inputs_db(), 1).unwrap();
    // The records of its entries name the pack; damage asks no foreign key.
    damage.execute_batch("PRAGMA foreign_keys=OFF").unwrap();
    let deleted = damage
        .execute("DELETE FROM pack WHERE id=?1", [&parent.0[..]])
        .unwrap();
    assert_eq!(deleted, 1);
    drop(damage);
    let broken = restored();
    assert!(!broken.recovery.as_ref().unwrap().complete);
    assert!(
        broken
            .problems
            .iter()
            .any(|problem| problem.detail.contains(&parent.to_string())),
        "{broken:?}"
    );
    let once = WriterArchive::new();
    import_at(&once, &whole).unwrap();
    assert_eq!(evidence(&once), evidence(&w));
    let repeated = import_at(&once, &base).unwrap();
    assert_eq!(
        repeated.outcomes.keys().collect::<Vec<_>>(),
        [&Outcome::Repeated]
    );
    let early = WriterArchive::new();
    let refused = import_at(&early, &rest).unwrap_err();
    assert!(
        matches!(&refused, StoreError::Pack(refusal) if refusal.outcome == Outcome::Missing),
        "{refused}"
    );
}

/// A change planted in one step of a pack.
type Change<'a> = &'a dyn Fn(&mut StepBytes);

/// Stores one look at `input`, found at `path` at a time in milliseconds.
fn see(
    w: &WriterArchive,
    input: &str,
    at: (&str, i64),
    change: crate::Change,
    bytes: &[u8],
) -> crate::staging::StoredInput {
    let from = match change {
        crate::Change::Appended { from } => from,
        _ => 0,
    };
    crate::archive::writer::tests::commits::step_at(
        &w.archive,
        &w.writer,
        input,
        at,
        change,
        bytes,
        from + bytes.len() as u64,
    )
}

/// The entries of a pack that holds nothing else but blobs and the bodies
/// that no entry names.
fn entries(pack: &Path) -> Vec<Entry> {
    let read = Pack::open(pack).unwrap();
    let mut entries = Vec::new();
    for group in &read.manifest.groups {
        if group.kind == GroupKind::Inputs {
            for line in read.group(group, "test").unwrap().split(|b| *b == b'\n') {
                if !line.is_empty() {
                    match serde_json::from_slice::<Record>(line).unwrap() {
                        Record::Entry(entry) => entries.push(*entry),
                        Record::Body(_) => {}
                        other => panic!("{other:?}"),
                    }
                }
            }
        }
    }
    entries
}

/// `pack` written by hand with `blobs`, after `change` to its one step that is
/// `first` on another entry's chain.
fn planted(
    w: &WriterArchive,
    pack: &Path,
    name: &str,
    blobs: &[&[u8]],
    change: Change<'_>,
) -> PathBuf {
    let path = w.archive.paths().home().join(name);
    let mut writer = PackWriter::create(&path, &w.archive.paths().scratch_dir()).unwrap();
    let mut changed = 0;
    for mut entry in entries(pack) {
        let id = entry.id();
        if let Step::First(bytes) = &mut entry.step
            && bytes.chain != id
        {
            change(bytes);
            changed += 1;
        }
        writer.record(&Record::Entry(Box::new(entry))).unwrap();
    }
    assert_eq!(changed, 1);
    for blob in blobs {
        writer.blob(*blob).unwrap();
    }
    let requires = Pack::open(pack).unwrap().manifest.requires;
    writer.finish(exporter(), requires, Vec::new()).unwrap();
    path
}

/// Asserts that the pack is refused as malformed for a reason holding `why`,
/// and leaves `into` as it was.
fn refused(into: &WriterArchive, pack: &Path, why: &str) {
    let before = evidence(into);
    let error = import_at(into, pack).unwrap_err();
    assert!(
        matches!(&error, StoreError::Pack(refusal) if refusal.outcome == Outcome::Malformed),
        "{}: {error}",
        pack.display()
    );
    assert!(
        error.to_string().contains(why),
        "{}: {error}",
        pack.display()
    );
    assert_eq!(evidence(into), before, "{}", pack.display());
}

/// A file at a new place can hold exactly what an earlier chain of its input
/// held. It is `first` there, continues that chain and brings no bytes. A pack
/// states that, and nothing that only resembles it.
#[test]
fn a_first_look_at_an_earlier_chains_bytes_goes_through_a_pack() {
    use crate::Change::{First, Rewritten};

    let w = WriterArchive::new();
    let start = see(&w, "file", ("/a", 1), First, b"one\n");
    see(&w, "file", ("/a", 2), Rewritten, b"other\n");
    see(&w, "another", ("/c", 1), First, b"one\n");
    let found = see(&w, "file", ("/b", 3), First, b"one\n");
    assert_eq!(found.chain, start.chain);
    let pack = export(&w, "all.pack", &[]);
    let restored = WriterArchive::new();
    let report = import_at(&restored, &pack).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Accepted, 4)]));
    assert_eq!(evidence(&restored), evidence(&w));

    let blobs = [&b"one\n"[..], b"other\n"];
    let same = planted(&w, &pack, "same.pack", &blobs, &|_| {});
    let report = import_at(&WriterArchive::new(), &same).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Accepted, 4)]));

    // An archive cut down to some of its inputs has gaps in what it recorded.
    let gap = w.archive.paths().home().join("gap.pack");
    let mut writer = PackWriter::create(&gap, &w.archive.paths().scratch_dir()).unwrap();
    for entry in entries(&pack) {
        if entry.input.id != "another" {
            writer.record(&Record::Entry(Box::new(entry))).unwrap();
        }
    }
    for blob in blobs {
        writer.blob(blob).unwrap();
    }
    writer.finish(exporter(), Vec::new(), Vec::new()).unwrap();
    refused(&WriterArchive::new(), &gap, "1 of the 4 entries");

    let foreign = entries(&pack)
        .iter()
        .find(|entry| entry.input.id == "another")
        .unwrap()
        .id();
    let other = polylogue_model::BlobHash(*blake3::hash(b"other\n").as_bytes());
    let changes: [(&str, Change<'_>, &str); 4] = [
        (
            "shorter.pack",
            &|bytes| (bytes.offset, bytes.length) = (3, 3),
            "ends at byte 3",
        ),
        (
            "longer.pack",
            &|bytes| (bytes.offset, bytes.length) = (5, 5),
            "its chain ends at 4",
        ),
        (
            "foreign.pack",
            &|bytes| bytes.chain = foreign.clone(),
            "is of another",
        ),
        (
            "other-bytes.pack",
            &|bytes| {
                (bytes.offset, bytes.length) = (0, 6);
                bytes.extents = vec![Extent(other, 0, 6)];
            },
            "its chain does not fit its kind",
        ),
    ];
    for (name, change, why) in changes {
        let pack = planted(&w, &pack, name, &blobs, change);
        refused(&WriterArchive::new(), &pack, why);
    }
}

/// The same when only the archive holds the chain: a later pack can name a
/// length the chain had there, and none inside it.
#[test]
fn a_later_pack_names_a_length_the_chain_had_in_the_archive() {
    use crate::Change::{Appended, First, Rewritten};

    let w = WriterArchive::new();
    see(&w, "file", ("/a", 1), First, b"one\n");
    see(&w, "file", ("/a", 2), Appended { from: 4 }, b"two\n");
    see(&w, "file", ("/a", 3), Rewritten, b"other\n");
    let base = export(&w, "base.pack", &[]);
    see(&w, "file", ("/b", 4), First, b"one\ntwo\n");
    let later = export(&w, "later.pack", &[&base]);
    assert_eq!(entries(&later).len(), 1);

    let restored = WriterArchive::new();
    import_at(&restored, &base).unwrap();
    let inside = planted(&w, &later, "inside.pack", &[], &|bytes| {
        (bytes.offset, bytes.length) = (6, 6);
    });
    refused(&restored, &inside, "ends at byte 6");
    // The entry, and the bytes of the second look: they were stored before
    // the chain that holds them was known.
    let report = import_at(&restored, &later).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Accepted, 2)]));
    assert_eq!(evidence(&restored), evidence(&w));
}

/// Two archives read on in one file. Where the longer reading came first, the
/// shorter is kept as a record, and a later look at its length names it.
#[test]
fn a_later_pack_names_a_length_kept_beside_a_longer_reading() {
    use crate::Change::{Appended, First, Rewritten};

    let longer = WriterArchive::new();
    see(&longer, "file", ("/a", 1), First, b"one\n");
    let base = export(&longer, "base.pack", &[]);
    let shorter = WriterArchive::new();
    import_at(&shorter, &base).unwrap();
    see(&longer, "file", ("/a", 2), Appended { from: 4 }, b"two\n");
    let on = export(&longer, "on.pack", &[&base]);
    see(&shorter, "file", ("/a", 3), Appended { from: 4 }, b"tw");
    see(&shorter, "file", ("/a", 4), Rewritten, b"other\n");
    let beside = export(&shorter, "beside.pack", &[&base]);
    see(&shorter, "file", ("/b", 5), First, b"one\ntw");
    let last = export(&shorter, "last.pack", &[&base, &beside]);
    assert_eq!(entries(&last).len(), 1);

    let both = WriterArchive::new();
    for pack in [&base, &on, &beside, &last] {
        let report = import_at(&both, pack).unwrap();
        assert!(report.conflicts.is_empty(), "{:?}", report.conflicts);
    }
    let before = commits(&both);
    let again = import_at(&both, &last).unwrap();
    assert_eq!(
        again.outcomes.keys().collect::<Vec<_>>(),
        [&Outcome::Repeated]
    );
    assert_eq!(commits(&both), before);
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
    let report = import_at(&restored, &pack).unwrap();
    assert_eq!(report.outcomes, BTreeMap::from([(Outcome::Accepted, 1)]));
    let blobs = restored.archive.blobs().unwrap();
    assert_eq!(
        blobs
            .read_range(&hashed_blobs::Hash(hash.0), 0, 16)
            .unwrap(),
        b"kept by its hash"
    );
}

/// What an export left out stays known in every archive its pack reaches.
#[test]
fn what_was_left_out_is_stated_by_every_later_pack() {
    let left_out = Omission {
        what: "loose event files".into(),
        count: 3,
        reason: "the day files hold the same lines".into(),
    };
    let w = WriterArchive::new();
    let path = w.archive.paths().home().join("first.pack");
    let selection = Selection {
        omissions: vec![left_out.clone()],
        ..Selection::default()
    };
    let first = w
        .archive
        .export_pack(&path, &selection, "test", 1, &|| Ok(()))
        .unwrap();
    assert_eq!(first.omissions, std::slice::from_ref(&left_out));
    let next = WriterArchive::new();
    import_at(&next, &path).unwrap();
    let second = Pack::open(&export(&next, "second.pack", &[])).unwrap();
    assert_eq!(second.manifest.omissions, [left_out]);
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

#[test]
fn an_external_revision_supplies_only_verified_blobs_and_keeps_history() {
    use crate::Change::{Appended, First, Rewritten};
    let w = WriterArchive::new();
    see(&w, "shared", ("/a", 1), First, b"old");
    see(&w, "shared", ("/a", 2), Rewritten, b"one");
    see(&w, "shared", ("/a", 3), Appended { from: 3 }, b"two");
    see(&w, "changed", ("/b", 4), First, b"left");
    see(&w, "changed", ("/b", 5), Appended { from: 4 }, b"end");
    see(&w, "unique", ("/c", 6), First, b"only here");
    let ordinary = WriterArchive::new();
    see(&ordinary, "shared", ("/a", 6), First, b"one");
    see(&ordinary, "shared", ("/a", 7), Appended { from: 3 }, b"two");
    // Even the shared prefix must stay when this whole revision differs.
    see(&ordinary, "changed", ("/b", 8), First, b"left");
    see(
        &ordinary,
        "changed",
        ("/b", 9),
        Appended { from: 4 },
        b"off",
    );
    let path = w.archive.paths().home().join("unique.pack");
    let write = |other: &WriterArchive| {
        w.archive.export_pack(
            &path,
            &Selection {
                external_from: Some(other.archive.paths().home().into()),
                ..Selection::default()
            },
            "test",
            9,
            &|| Ok(()),
        )
    };
    assert!(write(&w).is_err());
    assert!(!path.exists());
    let report = write(&ordinary).unwrap();
    assert_eq!(report.counts["entry"], 6);
    assert_eq!(report.counts["external"], 1);
    assert_eq!(report.counts["blob"], 4);
    let pack = Pack::open(&path).unwrap();
    assert!(
        pack.manifest
            .features
            .iter()
            .any(|f| f == "external-revision")
    );
    let wrong = WriterArchive::new();
    see(&wrong, "shared", ("/a", 10), First, b"twoone");
    // All omitted blobs happen to be present under other names.
    see(&wrong, "other", ("/d", 11), First, b"one");
    see(&wrong, "another", ("/e", 12), First, b"two");
    let before = held(&wrong);
    let missing = import_at(&wrong, &path).unwrap_err();
    assert!(
        matches!(&missing, StoreError::Pack(error) if error.outcome==Outcome::Missing),
        "{missing}"
    );
    assert!(missing.to_string().contains("shared"));
    assert_eq!(held(&wrong), before);

    let restored = WriterArchive::new();
    see(&restored, "shared", ("/a", 13), First, b"one");
    see(
        &restored,
        "shared",
        ("/a", 14),
        Appended { from: 3 },
        b"two",
    );
    import_at(&restored, &path).unwrap();
    import_at(&restored, &path).unwrap();
    let result = crate::verify::restored(restored.archive.paths().home(), None).unwrap();
    assert!(result.problems.is_empty(), "{:?}", result.problems);
    assert_eq!(result.recovery.unwrap().originals, 1);
    let all = export(&restored, "all.pack", &[]);
    let empty = WriterArchive::new();
    import_at(&empty, &all).unwrap();
    assert_eq!(Pack::open(&all).unwrap().manifest.counts["blob"], 6);
}

#[test]
fn an_external_revision_cannot_rely_on_a_damaged_backup() {
    let source = WriterArchive::new();
    let ordinary = WriterArchive::new();
    for home in [&source, &ordinary] {
        see(home, "a", ("/a", 1), crate::Change::First, b"concrete");
    }
    ordinary.writer.flush().unwrap();
    let blobs = ordinary.archive.blobs().unwrap();
    let hash = hashed_blobs::Hash(*blake3::hash(b"concrete").as_bytes());
    let extent = blobs.extent(&hash).unwrap();
    let segment = blobs.root().join(extent.segment);
    let mut bytes = std::fs::read(&segment).unwrap();
    bytes[usize::try_from(extent.offset + extent.len / 2).unwrap()] ^= 0xff;
    std::fs::write(&segment, &bytes).unwrap();
    let path = source.archive.paths().home().join("bad.pack");
    let selection = Selection {
        external_from: Some(ordinary.archive.paths().home().into()),
        ..Selection::default()
    };
    assert!(
        source
            .archive
            .export_pack(&path, &selection, "test", 2, &|| Ok(()))
            .is_err()
    );
    assert!(!path.exists());
    assert_eq!(std::fs::read(&segment).unwrap(), bytes);
}

#[test]
fn later_packs_can_require_a_different_revision_of_an_ordinary_input() {
    use crate::Change::{First, Rewritten};
    let source = WriterArchive::new();
    let ordinary = WriterArchive::new();
    let receiver = WriterArchive::new();
    let mut selection = Selection {
        external_from: Some(ordinary.archive.paths().home().into()),
        ..Selection::default()
    };
    for (at, change, bytes) in [(1, First, b"abc"), (2, Rewritten, b"def")] {
        for home in [&source, &ordinary] {
            see(home, "a", ("/a", at), change.clone(), bytes);
        }
        let path = source.archive.paths().home().join(format!("{at}.pack"));
        let report = source
            .archive
            .export_pack(&path, &selection, "test", at, &|| Ok(()))
            .unwrap();
        assert_eq!(report.counts["external"], 1);
        assert!(!report.counts.contains_key("blob"));
        assert!(import_at(&receiver, &path).is_err());
        see(&receiver, "a", ("/a", at), change, bytes);
        import_at(&receiver, &path).unwrap();
        selection.since.push(path);
    }
    let verified = crate::verify::restored(receiver.archive.paths().home(), None).unwrap();
    assert!(verified.problems.is_empty(), "{:?}", verified.problems);
    assert_eq!(verified.recovery.unwrap().originals, 2);
}

#[test]
fn an_upgraded_annotation_bundle_keeps_its_original_across_a_pack() {
    use crate::fixture::changes::PreparedBatch;
    use serde_json::json;
    let identity = "ab".repeat(32);
    let header = json!({"record":"manifest","data":{
        "format":"polylogue-bundle","version":2,
        "query":format!("query:{identity}"),"query_text":"annotations where kind:note",
        "ran_at":"2026-01-02T03:04:05.678Z",
        "read_position":{"index_instance":"archive","index":1,"inputs":2,"authored":3,"queries":4},
        "counts":{"sessions":0,"messages":0,"documents":0,"events":0,"links":0,
            "authored":0,"runs":0,"annotations":1,"alternates":0,"alternate_parts":0,
            "text_fragments":0,"blobs":0},
        "flags":{"format":"jsonl","with_blobs":false,"read":{}},
        "enabled_alternates":[],"author":"operator"
    }});
    let note = json!({"record":"annotation","data":{"ref":"annotation:n@n","annotation":{
        "id":"n","root":"n","kind":"note","key":null,"value":"Original note",
        "author":"operator","via":"import","machine":"archive",
        "created_at":"2025-01-02T03:04:05.678Z","valid_until":null,
        "links":[{"role":"about","reference":"session:codex:example","seen_hash":null}]
    }}});
    let bytes = format!("{header}\n{note}\n");
    let w = WriterArchive::new();
    let file = w.archive.prepare_bytes(bytes.as_bytes()).unwrap();
    let input = file.hash().to_string();
    let batch = PreparedBatch::new(
        crate::Batch {
            input: crate::InputKey {
                id: input.clone(),
                format: "polylogue-bundle".into(),
                route: polylogue_model::Route::Export,
            },
            change: crate::Change::First,
            observation: Some(crate::fixture::writer::seen("test", "/bundle.jsonl", 1)),
            length: bytes.len() as u64,
            parse: Vec::new(),
            release: Default::default(),
        },
        vec![file],
    );
    w.writer
        .store_group(vec![batch])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    let path = w.archive.paths().inputs_db();
    let chain: i64 = Connection::open(&path)
        .unwrap()
        .query_row("SELECT number FROM chain", [], |r| r.get(0))
        .unwrap();
    let w = w.reopen_after(|_| {
        Connection::open(&path)
            .unwrap()
            .execute_batch("ALTER TABLE chain DROP COLUMN bundle_manifest; PRAGMA user_version=2;")
            .unwrap();
        let id = crate::index::file::ArchiveId(
            crate::meta_get(&Connection::open(&path).unwrap(), "archive_id")
                .unwrap()
                .unwrap(),
        );
        let before =
            crate::schema::archive_file::inspect(&path, &crate::schema::INPUTS, true, &id).unwrap();
        crate::fault::arm("archive.step", "inputs", crate::fault::Action::Fail, 1, 1);
        assert!(before.finish(&id).is_err());
        crate::fault::clear();
        let db = Connection::open(&path).unwrap();
        assert_eq!(
            db.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))
                .unwrap(),
            2
        );
    });
    let check = |archive: &WriterArchive| {
        let blobs = archive.archive.blobs().unwrap();
        let original = archive
            .archive
            .stored_chain(&input, chain, bytes.len() as u64)
            .unwrap();
        assert_eq!(
            original.read_range(&blobs, 0, original.length).unwrap(),
            bytes.as_bytes()
        );
        let converted = blobs.bundle_manifest(&input, chain).unwrap().unwrap();
        let manifest = polylogue_sources::polylogue_bundle::manifest(converted.as_slice())
            .unwrap()
            .unwrap();
        assert_eq!(manifest.selector, "annotations where kind:note");
        assert_eq!(manifest.counts.annotations, 1);
        use polylogue_sources::export::{ExportParser as _, ItemOrder};
        let mut scanned = Vec::new();
        let mut source = std::io::Cursor::new(bytes.as_bytes());
        polylogue_sources::polylogue_bundle::with_manifest(converted.clone())
            .scan(
                &input,
                &mut source,
                &mut |range, _: ItemOrder<'_>, raw: &[u8]| {
                    scanned.push((range, raw.to_vec()));
                    Ok(())
                },
            )
            .unwrap();
        let start = header.to_string().len() as u64;
        assert_eq!(
            scanned,
            [
                (0..start, converted),
                (
                    start + 1..bytes.len() as u64 - 1,
                    note.to_string().into_bytes()
                )
            ]
        );
    };
    check(&w);
    let path = export(&w, "annotations.pack", &[]);
    let target = WriterArchive::new();
    import_at(&target, &path).unwrap();
    check(&target);
    assert_eq!(evidence(&target), evidence(&w));
    import_at(&target, &path).unwrap();
    check(&target);
}
