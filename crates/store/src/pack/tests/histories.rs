//! Copies of one archive that part, record on their own and exchange packs,
//! compared with plain lists of what each of them acquired.
//!
//! The lists are kept here, without asking the archive: texts, times, places,
//! stamps, and which entry each one follows. Two copies that acquired the same
//! thing in the same state have one event in common.
use super::forks::{Fact, ID, look};
use super::*;
use base64::Engine as _;
use polylogue_model::BlobHash;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::io::Read as _;
use std::sync::Arc;

#[derive(Clone, Debug)]
struct Event {
    sequence: i64,
    input: String,
    at: i64,
    /// Milliseconds: the time, raised above the last entry of the input.
    stamp: i64,
    path: String,
    fact: Fact,
}

#[derive(Default)]
struct Known {
    chains: Vec<Chain>,
    newest: usize,
    stamp: i64,
}

struct Chain {
    text: String,
    /// The length each revision reached, with its key.
    reached: Vec<(usize, String)>,
}

struct Copy {
    w: WriterArchive,
    sequence: i64,
    inputs: BTreeMap<String, Known>,
    /// By a key that states the event and all it follows from.
    events: BTreeMap<String, Event>,
}

/// A file every copy can read. It only grows.
fn shared(at: i64) -> String {
    (0..=at / 5).map(|n| format!("{{{n}}}")).collect()
}

impl Copy {
    fn new(id: Option<&str>) -> Self {
        Self {
            w: id.map_or_else(WriterArchive::new, numbers::recording_as),
            sequence: 0,
            inputs: BTreeMap::new(),
            events: BTreeMap::new(),
        }
    }

    fn event(&mut self, input: &str, at: i64, path: &str, fact: Fact, stated: &str) -> String {
        let known = self.inputs.get_mut(input).unwrap();
        known.stamp = at.max(known.stamp + 1);
        self.sequence += 1;
        let key = format!(
            "{} {input} {at} {} {path} {stated}",
            self.sequence, known.stamp
        );
        let event = Event {
            sequence: self.sequence,
            input: input.into(),
            at,
            stamp: known.stamp,
            path: path.into(),
            fact,
        };
        assert!(self.events.insert(key.clone(), event).is_none());
        key
    }

    fn write(&mut self, input: &str, at: i64, path: &str, text: String) {
        use crate::Change::{Appended, First, Rewritten};
        let known = self.inputs.entry(input.into()).or_default();
        let newest = known.newest;
        let prior = known.chains.get(newest).map(|chain| chain.text.clone());
        if let Some(prior) = &prior {
            if text.len() <= prior.len() && prior.starts_with(&text) {
                return self.look(at, path, Fact::Look(text));
            }
            if text.starts_with(prior.as_str()) {
                let from = prior.len();
                let before = &known.chains[newest].reached.last().unwrap().1;
                let stated = format!("+{from} {} <{before}>", &text[from..]);
                let change = Appended { from: from as u64 };
                see(&self.w, input, (path, at), change, &text.as_bytes()[from..]);
                let fact = Fact::Write(text.clone());
                let key = self.event(input, at, path, fact, &stated);
                let chain = &mut self.inputs.get_mut(input).unwrap().chains[newest];
                chain.reached.push((text.len(), key));
                chain.text = text;
                return;
            }
        }
        // A return to the bytes of an earlier chain goes on with that one.
        let earlier = known.chains.iter().rposition(|chain| chain.text == text);
        let start = earlier.map_or("", |at| &known.chains[at].reached[0].1);
        let (change, name) = match prior {
            None => (First, "first"),
            Some(_) => (Rewritten, "rewritten"),
        };
        let stated = format!("{name} {text} <{start}>");
        see(&self.w, input, (path, at), change, text.as_bytes());
        let key = self.event(input, at, path, Fact::Write(text.clone()), &stated);
        let known = self.inputs.get_mut(input).unwrap();
        known.newest = earlier.unwrap_or(known.chains.len());
        if earlier.is_none() {
            known.chains.push(Chain {
                text: text.clone(),
                reached: Vec::new(),
            });
        }
        known.chains[known.newest].reached.push((text.len(), key));
    }

    fn look(&mut self, at: i64, path: &str, fact: Fact) {
        let known = &self.inputs["log"];
        let chain = &known.chains[known.newest];
        let head = self.w.head("log").unwrap();
        assert_eq!(head.length as usize, chain.text.len());
        let of = match &fact {
            Fact::Look(text) if text.len() < chain.text.len() => chain
                .reached
                .iter()
                .find(|(length, _)| *length >= text.len()),
            _ => chain.reached.last(),
        };
        let stated = format!("{fact:?} <{}>", of.unwrap().1);
        look(&self.w, at, path, &fact);
        self.event("log", at, path, fact, &stated);
    }

    fn act(&mut self, at: i64, path: &str, action: u8) {
        let prior = self
            .inputs
            .get("log")
            .map(|known| known.chains[known.newest].text.clone());
        let own = format!("[{at}]");
        match (action, prior) {
            (0, Some(prior)) => self.write("log", at, path, prior + &own),
            (2, Some(prior)) => {
                let seen = prior[..prior.len() - 1].to_owned();
                self.look(at, path, Fact::Look(seen));
            }
            (3, Some(prior)) => self.look(at, path, Fact::Look(prior)),
            (4, Some(_)) => self.look(at, path, Fact::Gone),
            (5, _) => {
                let input = format!("new-{at}-{}", self.sequence);
                self.write(&input, at, path, own);
            }
            (6, _) => self.write("log", at, "/shared", shared(at)),
            _ => self.write("log", at, path, own),
        }
    }
}

/// One revision or look as the rows of the archive have it.
#[derive(Debug, Clone)]
pub(super) struct Physical {
    sequence: i64,
    input: String,
    at: i64,
    pub fact: Fact,
}

pub(super) fn physical(w: &WriterArchive) -> Vec<Physical> {
    let paths = w.archive.paths();
    let conn = crate::index::file::archive_sources(paths).unwrap();
    let blobs = Arc::new(paths.blobs());
    let text = |input: &str, chain: i64, length: u64| {
        let stored =
            crate::blobs::StoredChain::load_on(&conn, &paths.inputs_db(), input, chain, 0..length)
                .unwrap();
        let mut text = String::new();
        stored
            .reader(Arc::clone(&blobs))
            .read_to_string(&mut text)
            .unwrap();
        text
    };
    let mut query = conn
        .prepare(
            "SELECT n.id,v.sequence,v.input,v.seen_at,v.chain,v.length,'write'
             FROM inputs.revision v JOIN inputs.recorder n ON n.pk=v.recorder
             UNION ALL SELECT n.id,o.sequence,o.input,o.seen_at,coalesce(o.chain,r.chain),
               o.length,o.kind
             FROM inputs.observation o JOIN inputs.recorder n ON n.pk=o.recorder
             LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
             WHERE o.kind IN ('back','deleted')",
        )
        .unwrap();
    query
        .query_map([], |row| {
            let id = EntryId(row.get(0)?, row.get(1)?);
            let (input, chain): (String, i64) = (row.get(2)?, row.get(4)?);
            let fact = match row.get::<_, String>(6)?.as_str() {
                "write" => Fact::Write(text(&input, chain, row.get(5)?)),
                "back" => Fact::Look(text(&input, chain, row.get(5)?)),
                _ => Fact::Gone,
            };
            Ok(Physical {
                sequence: id.unqualified().1,
                input,
                at: row.get(3)?,
                fact,
            })
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

/// Takes from `expected` the event each row shows. A row that shows none, or
/// one that another row shows already, was never acquired.
fn shown(w: &WriterArchive, expected: &BTreeMap<String, Event>) -> BTreeMap<String, Event> {
    let mut left = expected.clone();
    for row in physical(w) {
        let key = left
            .iter()
            .find(|(_, event)| {
                (event.sequence, &event.input, event.at, &event.fact)
                    == (row.sequence, &row.input, row.at, &row.fact)
            })
            .map(|(key, _)| key.clone())
            .unwrap_or_else(|| panic!("nobody acquired {row:?}\n{expected:#?}"));
        left.remove(&key);
    }
    left
}

type Names = BTreeSet<(String, String)>;

/// The archive holds every event once, readable and at its place. Answers
/// what names each entry in every copy: its first number and its statement.
fn whole(w: &WriterArchive, expected: &BTreeMap<String, Event>) -> Names {
    let covered = shown(w, expected);
    let rows = physical(w);
    for event in covered.values() {
        let Fact::Write(text) = &event.fact else {
            panic!("no row shows {event:?}");
        };
        assert!(
            rows.iter().any(|row| row.input == event.input
                && matches!(&row.fact, Fact::Write(longer) if longer.starts_with(text.as_str()))),
            "no reading covers {event:?}"
        );
    }
    let pack = export(w, "whole.pack", &[]);
    let held = entries(&pack);
    std::fs::remove_file(pack).unwrap();
    let mut stated = Vec::new();
    let mut names = Names::new();
    for entry in held {
        let place = entry.place.clone().unwrap();
        let path = base64::engine::general_purpose::STANDARD
            .decode(place.path_b64)
            .unwrap();
        stated.push((
            entry.id().unqualified().1,
            entry.input.id.clone(),
            place.seen_at,
            entry.stamp / 1_000,
            String::from_utf8(path).unwrap(),
        ));
        names.insert((
            entry.id().unqualified().to_string(),
            entry.fingerprint().unwrap().to_string(),
        ));
    }
    let mut wanted: Vec<_> = expected
        .values()
        .map(|event| {
            (
                event.sequence,
                event.input.clone(),
                event.at,
                event.stamp,
                event.path.clone(),
            )
        })
        .collect();
    stated.sort();
    wanted.sort();
    assert_eq!(stated, wanted);
    // The input shows the newest text that has a row.
    let newest: Vec<_> = expected
        .iter()
        .filter(|(key, event)| event.input == "log" && !covered.contains_key(*key))
        .filter_map(|(_, event)| match &event.fact {
            Fact::Write(text) => Some((event.stamp, text)),
            _ => None,
        })
        .collect();
    let last = newest.iter().map(|(stamp, _)| *stamp).max().unwrap();
    let head = w.head("log").unwrap();
    assert!(
        newest
            .iter()
            .any(|(stamp, text)| *stamp == last && text.len() as u64 == head.length),
        "{head:?} {newest:?}"
    );
    let verified = crate::verify::restored(w.archive.paths().home(), None).unwrap();
    assert!(
        verified.recovery.unwrap().complete,
        "{:?}",
        verified.problems
    );
    names
}

/// All an archive holds, stated as releases did before entries named their
/// commit and what they follow: a look at a part names the chain's start.
pub(super) fn without_witnesses(w: &WriterArchive) -> PathBuf {
    let whole = entries(&export(w, "witnessed.pack", &[]));
    let paths = w.archive.paths();
    let conn = crate::index::file::archive_sources(paths).unwrap();
    let blobs = paths.blobs();
    let path = paths.home().join("old.pack");
    let mut writer = PackWriter::create(&path, &paths.scratch_dir()).unwrap();
    let mut named = BTreeSet::new();
    for mut entry in whole.clone() {
        (entry.commit, entry.basis) = (None, None);
        if let Step::Seen { revision, length } = &mut entry.step {
            let of = whole.iter().find(|entry| entry.id() == *revision).unwrap();
            let bytes = of.step.bytes().unwrap();
            if *length < bytes.length {
                *revision = bytes.chain.clone();
            }
        }
        if let Some(bytes) = entry.step.bytes() {
            named.extend(bytes.extents.iter().map(|extent| extent.0.0));
        }
        writer.record(&Record::Entry(Box::new(entry))).unwrap();
    }
    for hash in named {
        let bytes = crate::blobs::read(&conn, &blobs, &BlobHash(hash)).unwrap();
        writer.blob(&bytes[..]).unwrap();
    }
    writer.finish(exporter(), Vec::new(), Vec::new()).unwrap();
    path
}

/// How a pack goes from one copy to another.
#[derive(Clone, Copy, Debug)]
enum Way {
    Whole,
    /// What it had when the copies parted, then the rest.
    InParts,
    /// Without witnesses, made before it took in any pack.
    Old,
    /// The import stops after so many commits, and is asked for again.
    Stopped(u32),
}

/// A copy that recorded on its own from `start` after the first `split`
/// events that all copies have.
#[derive(Clone, Debug)]
struct Branch {
    split: usize,
    start: i64,
    path: usize,
    acts: Vec<(u8, i64)>,
}

/// Commits of the copies' common past have the same identity in each, unless
/// each copy was converted on its own.
fn same_commits(w: &WriterArchive, on: bool) {
    let db = Connection::open(w.archive.paths().inputs_db()).unwrap();
    db.execute_batch(if on {
        "CREATE TRIGGER same_commits AFTER INSERT ON commit_identity BEGIN
           UPDATE commit_identity SET identity=CAST(printf('%016d',NEW.commit_number) AS BLOB)
           WHERE commit_number=NEW.commit_number; END"
    } else {
        "DROP TRIGGER same_commits"
    })
    .unwrap();
}

/// Copies part, exchange by `steps`, then each hears from each other until
/// nothing is new. All of them hold every event, under the same names, also
/// after one of them recorded something more.
fn exchange(
    converted: bool,
    common: &[(u8, i64)],
    branches: &[Branch],
    steps: &[(usize, usize, Way)],
) {
    let mut expected = BTreeMap::new();
    let mut copies = Vec::new();
    for branch in branches {
        let mut copy = Copy::new(Some(ID));
        if !converted {
            same_commits(&copy.w, true);
        }
        let mut at = 40;
        copy.act(at, "/a", 1);
        for &(act, pause) in &common[..branch.split.min(common.len())] {
            at += pause.max(0);
            copy.act(at, "/a", act);
        }
        if !converted {
            same_commits(&copy.w, false);
        }
        let base = export(&copy.w, "base.pack", &[]);
        at = 40 + branch.start;
        for &(act, pause) in &branch.acts {
            at += pause;
            copy.act(at, ["/a", "/b", "/c"][branch.path % 3], act);
        }
        expected.append(&mut copy.events.clone());
        let old = without_witnesses(&copy.w);
        copies.push((copy, base, old));
    }
    // An archive of its own takes part too.
    let empty = Copy::new(None);
    let nothing = export(&empty.w, "base.pack", &[]);
    copies.push((empty, nothing.clone(), nothing));

    let n = copies.len();
    let mut disputes = false;
    for (step, &(from, to, way)) in steps.iter().enumerate() {
        let (from, to) = (from % n, to % n);
        if from == to {
            continue;
        }
        let (sender, base, old) = &copies[from];
        let receiver = &copies[to].0.w;
        let all = || export(&sender.w, &format!("step-{step}.pack"), &[]);
        let packs = match way {
            Way::Old => {
                disputes = true;
                vec![old.clone()]
            }
            Way::InParts if !disputes => {
                let name = format!("step-{step}.pack");
                vec![base.clone(), export(&sender.w, &name, &[base])]
            }
            _ => vec![all()],
        };
        for pack in packs {
            if let Way::Stopped(commits) = way {
                let fail = crate::fault::Action::Fail;
                crate::fault::arm("pack.records", "", fail, commits, 1);
                let stopped = import_at(receiver, &pack);
                crate::fault::clear();
                assert!(stopped.is_ok() || commits < 2, "{stopped:?}");
                shown(receiver, &expected);
            }
            match import_at(receiver, &pack) {
                Ok(report) => assert!(disputes || report.conflicts.is_empty(), "{report:?}"),
                Err(StoreError::Pack(_)) if disputes => {}
                Err(error) => panic!("{error}"),
            }
            shown(receiver, &expected);
        }
    }
    let rounds = |label: &str| {
        for round in 0..3 {
            for from in 0..n {
                let name = format!("{label}-{round}.pack");
                let pack = export(&copies[from].0.w, &name, &[]);
                for (to, copy) in copies.iter().enumerate() {
                    if from == to {
                        continue;
                    }
                    let report = import_at(&copy.0.w, &pack).unwrap();
                    assert!(
                        round < 2 || report.outcomes.keys().all(|o| *o == Outcome::Repeated),
                        "{from} to {to}: {report:?}"
                    );
                }
            }
        }
    };
    let names = |expected: &BTreeMap<String, Event>| {
        let mut names: Vec<_> = copies
            .iter()
            .map(|copy| whole(&copy.0.w, expected))
            .collect();
        names.dedup();
        assert_eq!(names.len(), 1);
        names.remove(0)
    };
    rounds("all");
    let before = names(&expected);
    // What others recorded does not count as its own: it goes on where it was.
    let own = &copies[0].0;
    let newest = expected.values().filter(|event| event.input == "log");
    let at = 1_000;
    assert!(newest.map(|event| event.stamp).max().unwrap() < at);
    let last = Fact::Write("[last]".into());
    let rewritten = crate::Change::Rewritten;
    see(&own.w, "log", ("/last", at), rewritten, b"[last]");
    expected.insert(
        "last".into(),
        Event {
            sequence: own.sequence + 1,
            input: "log".into(),
            at,
            stamp: at,
            path: "/last".into(),
            fact: last,
        },
    );
    rounds("last");
    let after = names(&expected);
    assert!(after.is_superset(&before) && after.len() == before.len() + 1);
}

fn branch(split: usize, start: i64, path: usize, acts: &[u8]) -> Branch {
    Branch {
        split,
        start,
        path,
        acts: acts.iter().map(|&act| (act, 1)).collect(),
    }
}

/// The older copy had read on before the other was restored from an earlier
/// state: its last entries are older than the other's own first one.
#[test]
fn a_copy_restored_from_an_earlier_state_and_the_one_it_replaced() {
    for converted in [false, true] {
        exchange(
            converted,
            &[(0, 1), (0, 1), (2, 1), (0, 1)],
            &[branch(1, 20, 0, &[0, 0, 2]), branch(4, 5, 0, &[0])],
            &[(1, 0, Way::Whole), (0, 1, Way::InParts)],
        );
    }
}

/// Both read one file on from the same state, one further than the other.
#[test]
fn copies_that_read_the_same_file_and_split_at_different_points() {
    exchange(
        false,
        &[(6, 1), (6, 5)],
        &[
            branch(2, 12, 1, &[6, 0]),
            branch(1, 6, 2, &[6, 2, 0]),
            branch(0, 6, 2, &[0, 6]),
        ],
        &[
            (1, 0, Way::Old),
            (2, 0, Way::Stopped(0)),
            (0, 1, Way::Whole),
        ],
    );
}

fn way() -> impl Strategy<Value = Way> {
    prop_oneof![
        3 => Just(Way::Whole),
        2 => Just(Way::InParts),
        2 => Just(Way::Old),
        1 => (0u32..2).prop_map(Way::Stopped),
    ]
}

fn a_branch() -> impl Strategy<Value = Branch> {
    let acts = prop::collection::vec((0u8..7, -2i64..6), 1..6);
    (0usize..6, 0i64..16, 0usize..3, acts).prop_map(|(split, start, path, acts)| Branch {
        split,
        start,
        path,
        acts,
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 12, max_shrink_iters: 300, ..ProptestConfig::default() })]
    #[test]
    fn copies_that_exchange_hold_what_any_of_them_acquired(
        converted in any::<bool>(),
        common in prop::collection::vec((0u8..7, 0i64..5), 0..6),
        branches in prop::collection::vec(a_branch(), 2..4),
        steps in prop::collection::vec((0usize..4, 0usize..4, way()), 0..5),
    ) {
        exchange(converted, &common, &branches, &steps);
    }
}
