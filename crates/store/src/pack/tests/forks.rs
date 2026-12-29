//! A list of acquisitions independent of recorder names, storage numbers,
//! blob division, and which of the participants receives the pack first.
use super::*;
use crate::staging::{Op, Store};
use base64::Engine as _;
use polylogue_model::BlobHash;
use std::io::Read as _;
use std::sync::Arc;

pub(super) const ID: &str = "11112222333344445555666677778888";

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Fact {
    Write(String),
    Look(String),
    Gone,
}
type History = Vec<(i64, String, String, Fact)>;

pub(super) fn look(w: &WriterArchive, at: i64, path: &str, fact: &Fact) {
    let over = w.head("log").unwrap();
    let op = match fact {
        Fact::Gone => Op::Gone { over },
        Fact::Look(bytes) if (bytes.len() as u64) < over.length => Op::Prefix {
            over,
            length: bytes.len() as u64,
        },
        Fact::Look(_) => Op::Seen {
            over,
            point: over,
            compared: false,
        },
        Fact::Write(_) => unreachable!(),
    };
    let step = Store::new(
        crate::InputKey {
            id: "log".into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        op,
        Some(crate::Observation {
            machine: "test-machine".into(),
            host: "test-host".into(),
            path: path.into(),
            path_bytes: path.as_bytes().to_vec(),
            facts: None,
            seen_at_ms: at,
            import: None,
            container: None,
            database: None,
        }),
    );
    w.writer
        .archive()
        .commit_group(vec![step])
        .unwrap()
        .one()
        .unwrap();
}

fn admit(w: &WriterArchive, path: &Path) {
    let report = import_at(w, path).unwrap();
    assert!(report.conflicts.is_empty(), "{report:?}");
    let again = import_at(w, path).unwrap();
    assert!(
        again.outcomes.keys().all(|o| *o == Outcome::Repeated),
        "{again:?}"
    );
}

/// Read back the bytes from the *physical* revision or sighting. Checking
/// just the exported records would miss a sighting put on the wrong fork.
fn check(w: &WriterArchive, pack: &Path, expected: &History) {
    let paths = w.archive.paths();
    let conn = crate::index::file::archive_sources(paths).unwrap();
    let blobs = Arc::new(paths.blobs());
    let read = |input: &str, chain: i64, len: u64| {
        let range =
            crate::blobs::StoredChain::load_on(&conn, &paths.inputs_db(), input, chain, 0..len)
                .unwrap();
        let mut text = String::new();
        range
            .reader(Arc::clone(&blobs))
            .read_to_string(&mut text)
            .unwrap();
        text
    };
    let mut places = BTreeMap::new();
    for entry in entries(pack) {
        let place = entry.place.unwrap();
        let path = base64::engine::general_purpose::STANDARD
            .decode(place.path_b64)
            .unwrap();
        assert!(
            places
                .insert(place.seen_at, String::from_utf8(path).unwrap())
                .is_none()
        );
    }
    let mut got = Vec::new();
    let mut query = conn
        .prepare(
            "SELECT seen_at,input,chain,length,'write',number FROM inputs.revision
         UNION ALL SELECT o.seen_at,o.input,coalesce(o.chain,r.chain),o.length,o.kind,o.number
         FROM inputs.observation o LEFT JOIN inputs.revision r
           ON r.input=o.input AND r.number=o.revision WHERE o.kind IN ('back','deleted')
         ORDER BY 2,6",
        )
        .unwrap();
    let mut rows = query.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        let at: i64 = row.get(0).unwrap();
        let input: String = row.get(1).unwrap();
        let bytes = || read(&input, row.get(2).unwrap(), row.get(3).unwrap());
        let fact = match row.get::<_, String>(4).unwrap().as_str() {
            "write" => Fact::Write(bytes()),
            "back" => Fact::Look(bytes()),
            "deleted" => Fact::Gone,
            other => panic!("{other}"),
        };
        got.push((at, input, places.remove(&at).unwrap(), fact));
    }
    assert!(places.is_empty(), "{places:?}");
    let mut want = expected.clone();
    want.sort_by(|a, b| (&a.1, a.0).cmp(&(&b.1, b.0)));
    assert_eq!(got, want);
    let last = expected
        .iter()
        .rev()
        .find_map(|(_, input, _, fact)| match fact {
            Fact::Write(text) if input == "log" => Some(text),
            _ => None,
        })
        .unwrap();
    let head = w.head("log").unwrap();
    assert_eq!(&read("log", head.chain, head.length), last);
    let verified = crate::verify::restored(paths.home(), None).unwrap();
    assert!(verified.recovery.as_ref().unwrap().complete, "{verified:?}");
}

fn onward(w: &WriterArchive, expected: &History) {
    let pack = export(w, "merged.pack", &[]);
    check(w, &pack, expected);
    let empty = WriterArchive::new();
    admit(&empty, &pack);
    check(&empty, &export(&empty, "again.pack", &[]), expected);
}

#[test]
fn the_shorter_copy_keeps_its_location_and_the_prefix_it_actually_saw() {
    use crate::Change::{Appended, First};
    let a = numbers::recording_as(ID);
    let b = numbers::recording_as(ID);
    for w in [&a, &b] {
        see(w, "log", ("/a", 1), First, b"base");
    }
    for (at, from, bytes) in [(2, 4, "AA"), (5, 6, "xy"), (6, 8, "z"), (7, 9, "!")] {
        see(&a, "log", ("/a", at), Appended { from }, bytes.as_bytes());
    }
    see(&b, "log", ("/b", 4), Appended { from: 4 }, b"BB");
    look(&b, 8, "/b", &Fact::Look("baseB".into()));
    let mut expected = [
        (1, "/a", "base"),
        (2, "/a", "baseAA"),
        (4, "/b", "baseBB"),
        (5, "/a", "baseAAxy"),
        (6, "/a", "baseAAxyz"),
        (7, "/a", "baseAAxyz!"),
    ]
    .into_iter()
    .map(|(at, path, bytes)| (at, "log".into(), path.into(), Fact::Write(bytes.into())))
    .collect::<History>();
    expected.push((8, "log".into(), "/b".into(), Fact::Look("baseB".into())));
    let ap = export(&a, "a.pack", &[]);
    let bp = export(&b, "b.pack", &[]);
    for (w, other, own) in [(&a, &bp, 5), (&b, &ap, 3)] {
        admit(w, other);
        let db = crate::archive::open_read(&w.archive.paths().inputs_db()).unwrap();
        let recorded: i64 = db
            .query_row("SELECT sequence FROM recorder WHERE pk=1", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(recorded, own);
        onward(w, &expected);
    }
}

/// Copies that split at different points: what one kept only because a
/// longer reading covers it is still what the next entry follows.
fn split_twice() -> WriterArchive {
    use crate::Change::{Appended, First};
    let copy = |path: &str, parts: &[&str]| {
        let w = numbers::recording_as(ID);
        see(&w, "log", ("/a", 1), First, b"base");
        let mut from = 4;
        for (i, part) in parts.iter().enumerate() {
            let at = (path, 2 + i as i64);
            see(&w, "log", at, Appended { from }, part.as_bytes());
            from += part.len() as u64;
        }
        w
    };
    let receiver = copy("/a", &["AAAAAAAA"]);
    let longer = copy("/b", &["BBBB", "CCCCCC"]);
    let shorter = copy("/b", &["BBBB", "CC", "CCCCDD"]);
    look(&shorter, 9, "/b", &Fact::Look("baseBBBBCC".into()));
    for (i, other) in [&longer, &shorter].into_iter().enumerate() {
        admit(&receiver, &export(other, &format!("{i}.pack"), &[]));
    }
    receiver
}

fn texts(w: &WriterArchive) -> Vec<String> {
    let mut texts: Vec<_> = super::histories::physical(w)
        .into_iter()
        .filter_map(|row| match row.fact {
            Fact::Write(text) => Some(text),
            _ => None,
        })
        .collect();
    texts.sort();
    texts
}

#[test]
fn a_continuation_follows_an_entry_that_a_longer_reading_covers() {
    let w = split_twice();
    assert_eq!(
        texts(&w),
        [
            "base",
            "baseAAAAAAAA",
            "baseBBBB",
            "baseBBBBCCCCCC",
            "baseBBBBCCCCCCDD",
        ]
    );
    let verified = crate::verify::restored(w.archive.paths().home(), None).unwrap();
    assert!(
        verified.recovery.unwrap().complete,
        "{:?}",
        verified.problems
    );
}

/// Every damage leaves the statement of the entry whole and its rows wrong,
/// as an import that joined it to other bytes would.
#[test]
fn verify_finds_an_entry_stored_after_other_bytes_than_it_followed() {
    let blob = BlobHash::of(b"CCCCDD");
    let entry = "input='log' AND recorder=(SELECT pk FROM recorder WHERE id LIKE 'fork:4:%')";
    let look = "input='log' AND recorder=(SELECT pk FROM recorder WHERE id LIKE 'fork:5:%')";
    let own = "(SELECT chain FROM revision WHERE recorder=1 AND sequence=2)";
    let branch = format!(
        "INSERT INTO extent SELECT x.input, r.number, x.chain_offset,
             min(x.length, 10-x.chain_offset), x.blob, x.blob_offset, x.commit_number
             FROM extent x, revision r WHERE x.input='log' AND x.chain={own}
             AND x.chain_offset<10 AND r.{entry};
         INSERT INTO extent SELECT 'log', number, 10, 6, x'{blob}', 0, commit_number
             FROM revision WHERE {entry};
         UPDATE revision SET chain=number WHERE {entry};"
    );
    let spliced = format!(
        "UPDATE extent SET chain={own}, chain_offset=12, length=4
             WHERE input='log' AND blob=x'{blob}';
         UPDATE revision SET chain={own} WHERE {entry};"
    );
    let elsewhere = format!("UPDATE observation SET revision=NULL, chain={own} WHERE {look};");
    let shorter = format!("UPDATE observation SET length=length-1 WHERE {look};");
    let gone = format!("DELETE FROM observation WHERE {look};");
    for damage in [branch, spliced, elsewhere, shorter, gone] {
        let w = split_twice();
        let db = crate::archive::open_write(&w.archive.paths().inputs_db(), 1).unwrap();
        let before = db.total_changes();
        db.execute_batch(&format!("PRAGMA foreign_keys=OFF; {damage}"))
            .unwrap();
        assert!(db.total_changes() > before, "{damage}");
        drop(db);
        let verified = crate::verify::restored(w.archive.paths().home(), None).unwrap();
        assert!(!verified.recovery.unwrap().complete, "{damage}");
    }
}

/// Entry 2 of the other copy is a dispute, and entry 3 of it fits after our
/// own by its length alone.
#[test]
fn an_entry_without_a_witness_is_not_joined_by_its_length() {
    use crate::Change::{Appended, First};
    for id in [ID, "99990000999900009999000099990000"] {
        let [ours, theirs] = ["OURS", "them"].map(|own| {
            let w = numbers::recording_as(ID);
            see(&w, "log", ("/a", 1), First, b"base");
            see(&w, "log", ("/a", 2), Appended { from: 4 }, own.as_bytes());
            w
        });
        see(&theirs, "log", ("/a", 3), Appended { from: 8 }, b"!");
        let receiver = if id == ID {
            ours
        } else {
            let receiver = numbers::recording_as(id);
            let pack = super::histories::without_witnesses(&ours);
            assert!(import_at(&receiver, &pack).unwrap().conflicts.is_empty());
            admit(&receiver, &export(&ours, "ours.pack", &[]));
            receiver
        };
        let old = super::histories::without_witnesses(&theirs);
        let report = import_at(&receiver, &old).unwrap();
        assert_eq!(report.conflicts.len(), 2, "{report:?}");
        assert!(report.conflicts[1].contains("Pack again"));
        assert_eq!(texts(&receiver), ["base", "baseOURS"]);
        admit(&receiver, &export(&theirs, "again.pack", &[]));
        assert_eq!(
            texts(&receiver),
            ["base", "baseOURS", "basethem", "basethem!"]
        );
        let home = receiver.archive.paths().home();
        let verified = crate::verify::restored(home, None).unwrap();
        assert!(
            verified.recovery.unwrap().complete,
            "{:?}",
            verified.problems
        );
    }
}

/// A release before this one let entries of another copy in among our own.
/// One that only left disputes behind did no harm.
#[test]
fn an_archive_that_mixed_another_copys_entries_with_its_own_takes_no_pack() {
    use crate::Change::First;
    let copy = |path: &str, inputs: &[&str]| {
        let w = numbers::recording_as(ID);
        see(&w, "log", ("/a", 1), First, b"base");
        for (i, input) in inputs.iter().enumerate() {
            see(&w, input, (path, 2 + i as i64), First, input.as_bytes());
        }
        w
    };
    let w = copy("/a", &["ours"]);
    let other = copy("/b", &["theirs", "last"]);
    let pack = export(&other, "other.pack", &[]);
    admit(&w, &pack);
    see(&w, "since", ("/a", 9), First, b"since");
    let inputs = w.archive.paths().inputs_db();
    let earlier = |mixed: &str| {
        let db = crate::archive::open_write(&inputs, 1).unwrap();
        db.execute_batch(&format!(
            "PRAGMA foreign_keys=OFF; DELETE FROM meta WHERE key='own_entries_apart'; {mixed}"
        ))
        .unwrap();
    };
    // Our own entry since then has the number after our last.
    earlier(
        "UPDATE revision SET sequence=4 WHERE input='since';
         UPDATE observation SET sequence=4 WHERE input='since'",
    );
    let again = import_at(&w, &pack).unwrap();
    assert!(again.conflicts.is_empty(), "{again:?}");
    earlier("UPDATE revision SET recorder=1, sequence=3 WHERE input='last'");
    let refused = import_at(&w, &pack).unwrap_err().to_string();
    assert!(refused.contains("before that import"), "{refused}");
}
