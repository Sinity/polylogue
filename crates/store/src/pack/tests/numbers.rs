//! Two archives that share a pack and whose clocks stand still.

use super::*;
use crate::input_rows::digits_of;
use polylogue_model::BlobHash;

const STILL: i64 = 1_790_000_000_000;

/// An archive that records under `id`.
pub(super) fn recording_as(id: &str) -> WriterArchive {
    let w = WriterArchive::new();
    let db = Connection::open(w.archive.paths().inputs_db()).unwrap();
    db.execute("UPDATE recorder SET id = ?1 WHERE pk = 1", [id])
        .unwrap();
    w
}

/// An ID above `id` whose archive ends its numbers with the same three
/// digits, or with others.
fn another(id: &str, alike: bool) -> String {
    (0x1000..)
        .map(|n| format!("{n:032x}"))
        .find(|other| (digits_of(other) == digits_of(id)) == alike)
        .unwrap()
}

/// What each revision of `input` holds, by the entry that made it, in the
/// order of their numbers. The last is what the input shows.
fn contents(w: &WriterArchive, input: &str) -> Vec<(String, Vec<String>)> {
    let db = crate::archive::open_read(&w.archive.paths().inputs_db()).unwrap();
    let mut blobs = db
        .prepare(
            "SELECT hex(blob) FROM extent WHERE input = ?1 AND chain = ?2 AND chain_offset < ?3
             ORDER BY chain_offset",
        )
        .unwrap();
    db.prepare(
        "SELECT n.id || ' ' || v.sequence, v.chain, v.length FROM revision v
         JOIN recorder n ON n.pk = v.recorder WHERE v.input = ?1 ORDER BY v.number",
    )
    .unwrap()
    .query_map([input], |row| {
        let entry: String = row.get(0)?;
        let (chain, length): (i64, i64) = (row.get(1)?, row.get(2)?);
        let held = blobs
            .query_map(rusqlite::params![input, chain, length], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok((entry, held))
    })
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

fn named(text: &str) -> Vec<String> {
    let hash = BlobHash::of(text.as_bytes()).0;
    vec![hash.iter().map(|byte| format!("{byte:02X}")).collect()]
}

/// Both archives rewrite `apart` to a text of their own and read the same
/// new bytes of `alike`, all in the millisecond the shared pack was made.
/// Whoever joins them, and in whichever order, both texts are revisions, one
/// of them is shown everywhere, and `alike` has grown once.
fn joined(digits_alike: bool) {
    let left_id = format!("{:032x}", 1);
    let right_id = another(&left_id, digits_alike);
    let left = recording_as(&left_id);
    for input in ["apart", "alike"] {
        see(&left, input, ("/f", STILL), crate::Change::First, b"start ");
    }
    let base = export(&left, "base.pack", &[]);
    // A pack made since `base` goes where `base` was imported, here too.
    import_at(&left, &base).unwrap();
    let right = recording_as(&right_id);
    import_at(&right, &base).unwrap();
    let went_on = |w: &WriterArchive, own: &str| {
        let own = own.as_bytes();
        see(w, "apart", ("/f", STILL), crate::Change::Rewritten, own);
        let grown = crate::Change::Appended { from: 6 };
        see(w, "alike", ("/f", STILL), grown, b"and on");
        export(w, "own.pack", &[&base])
    };
    let left_pack = went_on(&left, "left's own");
    let right_pack = went_on(&right, "right's own");

    let (one, other) = (WriterArchive::new(), WriterArchive::new());
    let mut shown = Vec::new();
    for (archive, packs) in [
        (&left, vec![&right_pack]),
        (&right, vec![&left_pack]),
        (&one, vec![&base, &left_pack, &right_pack, &left_pack]),
        (&other, vec![&base, &right_pack, &left_pack, &right_pack]),
    ] {
        for pack in packs {
            let report = import_at(archive, pack).unwrap();
            assert_eq!(report.conflicts, Vec::<String>::new(), "{digits_alike}");
        }
        let apart = contents(archive, "apart");
        let mut held: Vec<_> = apart.iter().map(|(_, held)| held.clone()).collect();
        shown.push(held.last().unwrap().clone());
        held.sort();
        let mut texts = ["start ", "left's own", "right's own"].map(named);
        texts.sort();
        assert_eq!(held, texts, "{digits_alike}");
        let alike = contents(archive, "alike");
        assert_eq!(
            alike.last().unwrap().1,
            [named("start "), named("and on")].concat()
        );
        assert_eq!(alike.len(), 2, "{digits_alike}: {alike:?}");
        // What it exports again states every entry as its recorder did.
        let whole = export(archive, "whole.pack", &[]);
        let again = WriterArchive::new();
        assert_eq!(
            import_at(&again, &whole).unwrap().conflicts,
            Vec::<String>::new()
        );
        assert_eq!(contents(&again, "apart").last(), apart.last());
        for pack in [&base, &left_pack, &right_pack] {
            let known = import_at(&again, pack).unwrap();
            assert_eq!(
                known.outcomes.keys().collect::<Vec<_>>(),
                [&Outcome::Repeated]
            );
        }
    }
    shown.dedup();
    assert_eq!(shown.len(), 1, "{digits_alike}: {shown:?}");
    if digits_alike {
        assert_eq!(shown[0], named("right's own"));
    }
}

#[test]
fn entries_made_while_two_clocks_stand_still_are_all_revisions() {
    joined(false);
}

#[test]
fn archives_that_number_alike_still_show_every_entry() {
    joined(true);
}

/// A number is its time and the archive's digits, and rises by whole
/// milliseconds when the clock does not.
#[test]
fn a_number_ends_with_the_digits_of_its_archive() {
    use crate::input_rows::EntryNumber;
    let number = |newest, at| EntryNumber::number(newest, at, Some(42));
    assert_eq!(number(0, Some(7)), 7_042);
    assert_eq!(number(7_042, Some(7)), 8_042);
    assert_eq!(number(7_041, Some(7)), 7_042);
    assert_eq!(number(9_500, Some(7)), 10_042);
    assert_eq!(number(0, None), 42);
}

/// B separated after the first revision. A and C share another append.
/// The prefix is deliberately recorded anew in each archive, as when an
/// old file is independently converted twice.
#[test]
fn three_copies_exchange_the_same_revisions_through_each_other() {
    use crate::Change::{Appended, First};
    let copies = ["a", "b", "c"].map(|side| {
        let w = recording_as("11223344556677889900aabbccddeeff");
        see(&w, "log", ("/f", STILL), First, b"base");
        let middle = if side == "b" { "bb" } else { "ac" };
        see(
            &w,
            "log",
            ("/f", STILL),
            Appended { from: 4 },
            middle.as_bytes(),
        );
        let base = export(&w, "middle.pack", &[]);
        see(
            &w,
            "log",
            ("/f", STILL),
            Appended { from: 6 },
            side.as_bytes(),
        );
        let delta = export(&w, "delta.pack", &[&base]);
        let all = export(&w, "all.pack", &[]);
        (w, base, delta, all)
    });
    let assert_union = |w: &WriterArchive| {
        let mut got = contents(w, "log")
            .into_iter()
            .map(|(_, bytes)| bytes)
            .collect::<Vec<_>>();
        let mut expected = [
            vec!["base"],
            vec!["base", "ac"],
            vec!["base", "bb"],
            vec!["base", "ac", "a"],
            vec!["base", "ac", "c"],
            vec!["base", "bb", "b"],
        ]
        .map(|parts| parts.into_iter().flat_map(named).collect::<Vec<_>>());
        got.sort();
        expected.sort();
        assert_eq!(got, expected);
        let checked = crate::verify::restored(w.archive.paths().home(), None).unwrap();
        assert!(checked.recovery.as_ref().unwrap().complete, "{checked:?}");
    };
    let admit = |w: &WriterArchive, path: &Path| {
        let report = import_at(w, path).unwrap();
        assert!(report.conflicts.is_empty(), "{report:?}");
        let repeat = import_at(w, path).unwrap();
        assert_eq!(
            repeat.outcomes.keys().collect::<Vec<_>>(),
            [&Outcome::Repeated]
        );
    };
    for [i, j, k] in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let pair = WriterArchive::new();
        admit(&pair, &copies[i].3);
        admit(&pair, &copies[j].1);
        admit(&pair, &copies[j].2);
        let onward = export(&pair, "pair.pack", &[]);
        let third = WriterArchive::new();
        admit(&third, &copies[k].3);
        admit(&third, &onward);
        for (_, _, _, pack) in &copies {
            admit(&third, pack);
        }
        assert_union(&third);
        let combined = export(&third, "combined.pack", &[]);
        admit(&pair, &combined);
        assert_union(&pair);
    }
    let source = &copies[0].0.archive;
    let refused = source
        .export_pack(
            &source.paths().home().join("wrong.pack"),
            &Selection {
                since: vec![copies[1].1.clone()],
                ..Selection::default()
            },
            "test",
            1,
            &|| Ok(()),
        )
        .unwrap_err();
    assert!(refused.to_string().contains("without --since"), "{refused}");
}

#[test]
fn repacking_from_the_original_makes_an_old_dispute_readable() {
    let w = WriterArchive::new();
    import(&w, "witnessed").unwrap();
    let old = import(&w, "conflicting").unwrap();
    assert!(old.conflicts[0].contains("Pack again"));
    let verify = || crate::verify::restored(w.archive.paths().home(), None).unwrap();
    assert!(!verify().recovery.unwrap().complete);
    let admitted = import(&w, "fork").unwrap();
    assert!(admitted.conflicts.is_empty(), "{admitted:?}");
    assert_eq!(admitted.outcomes[&Outcome::Accepted], 1);
    let check = verify();
    assert!(check.recovery.as_ref().unwrap().complete, "{check:?}");
    let exported = export(&w, "again.pack", &[]);
    let onward = WriterArchive::new();
    assert!(import_at(&onward, &exported).unwrap().conflicts.is_empty());
    assert_eq!(entries(&exported).len(), 3);
    assert_eq!(
        contents(&onward, "0123456789abcdef0123456789abcdef").len(),
        3
    );
}

#[test]
fn the_pack_statement_cannot_replace_the_only_readable_continuation() {
    let w = WriterArchive::new();
    import(&w, "witnessed").unwrap();
    let check = || crate::verify::restored(w.archive.paths().home(), None).unwrap();
    assert!(check().recovery.unwrap().complete);
    let db = crate::archive::open_write(&w.archive.paths().inputs_db(), 1).unwrap();
    db.execute_batch(
        "DELETE FROM observation WHERE sequence=2;
                      DELETE FROM revision WHERE sequence=2",
    )
    .unwrap();
    let broken = check();
    assert!(!broken.recovery.as_ref().unwrap().complete);
    assert!(
        broken
            .problems
            .iter()
            .any(|p| p.detail.contains("only as a pack record")),
        "{broken:?}"
    );
}

#[test]
fn an_equal_repack_supplies_a_missing_commit_and_a_dispute_does_not_block_every_delta() {
    for order in [["stream", "witnessed"], ["witnessed", "stream"]] {
        let w = WriterArchive::new();
        for name in order {
            assert!(import(&w, name).unwrap().conflicts.is_empty());
        }
        let fork = import(&w, "fork").unwrap();
        assert!(fork.conflicts.is_empty(), "{fork:?}");
        let report = import(&w, "contradiction").unwrap();
        assert_eq!(report.conflicts.len(), 1);
        let base = export(&w, "base.pack", &[]);
        let delta = export(&w, "delta.pack", &[&base]);
        assert!(entries(&delta).is_empty());
        let next = WriterArchive::new();
        import_at(&next, &base).unwrap();
        let more = import_at(&next, &delta).unwrap();
        assert!(more.conflicts.is_empty());
    }
}
