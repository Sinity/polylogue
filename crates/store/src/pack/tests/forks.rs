//! A list of acquisitions independent of recorder names, storage numbers,
//! blob division, and which of the participants receives the pack first.
use super::*;
use crate::staging::{Op, Store};
use base64::Engine as _;
use proptest::prelude::*;
use std::io::Read as _;
use std::sync::Arc;

const ID: &str = "11112222333344445555666677778888";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Fact {
    Write(String),
    Look(String),
    Gone,
}
type History = Vec<(i64, String, String, Fact)>;

fn look(w: &WriterArchive, at: i64, path: &str, fact: &Fact) {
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

fn perform(w: &WriterArchive, history: &mut History, at: i64, path: &str, action: u8) {
    use crate::Change::{Appended, First, Rewritten};
    let prior = history
        .iter()
        .rev()
        .find_map(|(_, input, _, fact)| match fact {
            Fact::Write(text) if input == "log" => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or("");
    let mut input = "log".to_owned();
    let own = format!("[{at}]");
    let fact = match action {
        0 => {
            see(
                w,
                &input,
                (path, at),
                Appended {
                    from: prior.len() as u64,
                },
                own.as_bytes(),
            );
            Fact::Write(format!("{prior}{own}"))
        }
        1 | 5 => {
            if action == 5 {
                input = format!("new-{at}");
            }
            see(
                w,
                &input,
                (path, at),
                if action == 5 || prior.is_empty() {
                    First
                } else {
                    Rewritten
                },
                own.as_bytes(),
            );
            Fact::Write(own)
        }
        _ => {
            let fact = match action {
                2 => Fact::Look(prior[..prior.len() - 1].into()),
                3 => Fact::Look(prior.into()),
                _ => Fact::Gone,
            };
            look(w, at, path, &fact);
            fact
        }
    };
    history.push((at, input, path.into(), fact));
}

fn replay(common: &[u8], branches: Vec<(u8, bool, Vec<u8>)>) {
    let mut copies = Vec::new();
    let mut expected = Vec::new();
    for (i, (order, delta, ops)) in branches.into_iter().enumerate() {
        let w = numbers::recording_as(ID);
        let mut list = Vec::new();
        perform(&w, &mut list, 1, "/a", 1);
        for (j, &op) in common.iter().enumerate() {
            perform(&w, &mut list, 2 + j as i64, "/a", op);
        }
        let start = list.len();
        if i == 0 {
            expected = list.clone();
        }
        let base = export(&w, "base.pack", &[]);
        for (j, op) in ops.into_iter().enumerate() {
            perform(
                &w,
                &mut list,
                10 + i as i64 + 3 * j as i64,
                ["/a", "/b", "/c"][i],
                op,
            );
        }
        expected.extend_from_slice(&list[start..]);
        let pack = if delta {
            export(&w, "later.pack", &[&base])
        } else {
            export(&w, "all.pack", &[])
        };
        copies.push((order, w, base, pack));
    }
    expected.sort_by_key(|event| event.0);
    copies.sort_by_key(|copy| copy.0);
    let receiver = &copies[0].1;
    for (_, _, base, pack) in &copies[1..] {
        admit(receiver, base);
        admit(receiver, pack);
    }
    onward(receiver, &expected);
}

#[test]
fn the_earlier_copy_was_longer_than_the_recent_one() {
    replay(
        &[0],
        vec![(2, true, vec![0, 0, 0, 0]), (1, false, vec![0, 2])],
    );
}

/// Copies that part after `common` and record on their own, each at times
/// of its own, and what all of them together acquired.
fn parted(common: &[u8], branches: &[Vec<u8>]) -> (Vec<WriterArchive>, History) {
    let mut copies = Vec::new();
    let mut expected = Vec::new();
    for (i, ops) in branches.iter().enumerate() {
        let w = numbers::recording_as(ID);
        let mut list = Vec::new();
        perform(&w, &mut list, 1, "/a", 1);
        for (j, &op) in common.iter().enumerate() {
            perform(&w, &mut list, 2 + j as i64, "/a", op);
        }
        let start = if i == 0 { 0 } else { list.len() };
        for (j, &op) in ops.iter().enumerate() {
            perform(
                &w,
                &mut list,
                10 + i as i64 + 3 * j as i64,
                ["/a", "/b", "/c"][i],
                op,
            );
        }
        expected.extend_from_slice(&list[start..]);
        copies.push(w);
    }
    expected.sort_by_key(|event| event.0);
    (copies, expected)
}

/// Three copies pass on what they have, their own and what they were given,
/// first in any order and then until each has heard from each other. All of
/// them then hold every acquisition once, whatever names it came under.
fn exchange(common: &[u8], branches: &[Vec<u8>], first: &[(usize, usize)]) {
    let (copies, expected) = parted(common, branches);
    let n = copies.len();
    let all = (0..n).flat_map(|from| (0..n).map(move |to| (from, to)));
    let steps = first.iter().map(|(from, to)| (from % n, to % n));
    for (step, (from, to)) in steps.chain(all.clone()).chain(all).enumerate() {
        if from != to {
            let pack = export(&copies[from], &format!("step-{step}.pack"), &[]);
            admit(&copies[to], &pack);
        }
    }
    for copy in &copies {
        check(copy, &export(copy, "after.pack", &[]), &expected);
    }
}

#[test]
fn what_a_third_copy_passes_on_is_the_acquisition_already_held() {
    // The first two part, tell each other, and the third hears of the
    // second's entries from the first before it meets the second itself.
    exchange(
        &[0, 0],
        &[vec![0, 0, 1], vec![0, 2], vec![0, 4, 5]],
        &[(1, 0), (0, 2), (2, 1)],
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 8, max_shrink_iters: 8, ..ProptestConfig::default() })]
    #[test]
    fn three_copies_agree_in_whatever_order_they_exchange(
        common in prop::collection::vec(0u8..6, 0..4),
        branches in prop::collection::vec(prop::collection::vec(0u8..6, 1..5), 3),
        first in prop::collection::vec((0usize..3, 0usize..3), 0..5),
    ) {
        exchange(&common, &branches, &first);
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 12, max_shrink_iters: 8, ..ProptestConfig::default() })]
    #[test]
    fn arbitrary_histories_survive_a_third_party_and_deltas(
        common in prop::collection::vec(0u8..6,0..4),
        branches in prop::collection::vec((any::<u8>(),any::<bool>(),prop::collection::vec(0u8..6,1..7)),2..4),
    ) {
        replay(&common, branches);
    }
}
