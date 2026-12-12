use super::*;
use proptest::prelude::*;

/// The true common prefix of two byte strings.
fn common(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).take_while(|(x, y)| x == y).count() as u64
}

fn lengths(versions: &[Vec<u8>]) -> BTreeMap<i64, u64> {
    versions
        .iter()
        .enumerate()
        .map(|(n, bytes)| (n as i64 + 1, bytes.len() as u64))
        .collect()
}

fn compare(new: &[u8], earlier: &[u8], from: u64) -> Result<u64> {
    first_difference(&new[from as usize..], &earlier[from as usize..], from)
}

/// Stores `versions` as the chains of one input in order, each recorded as
/// the writer records it, and returns the recorded chains.
fn record(versions: &[Vec<u8>]) -> Chains {
    let mut chains = Chains::default();
    let lengths = lengths(versions);
    for (n, bytes) in versions.iter().enumerate() {
        let number = n as i64 + 1;
        let latest = chains.0.keys().next_back().copied();
        let agreement = chains
            .agreement(latest, bytes.len() as u64, &lengths, |other, from| {
                compare(bytes, &versions[other as usize - 1], from)
            })
            .unwrap();
        chains.0.insert(number, agreement);
    }
    chains
}

/// Short byte strings over a small alphabet, or versions that diverge after
/// a shared prefix ending inside the second or third comparison block.
fn versions() -> impl Strategy<Value = Vec<Vec<u8>>> {
    prop_oneof![
        3 => prop::collection::vec(prop::collection::vec(0u8..3, 0..24), 1..7),
        1 => (1..65_536usize, 1..=2usize, any::<u8>(), 2..7u8).prop_map(
            |(offset, full_blocks, byte, count)| {
                let prefix = vec![byte; full_blocks * 65_536 + offset];
                (0..count)
                    .map(|different| {
                        let mut version = prefix.clone();
                        version.push(different);
                        version
                    })
                    .collect()
            }
        ),
    ]
}

/// Whether some chain's bytes are a prefix of an earlier chain's.
fn stored_as_a_prefix(versions: &[Vec<u8>]) -> bool {
    versions.iter().enumerate().any(|(n, later)| {
        versions[..n]
            .iter()
            .any(|earlier| earlier.starts_with(later))
    })
}

proptest! {
    /// How far two chains are known to agree, by the smallest agreement on
    /// the path between them, never exceeds their true common prefix, and
    /// equals it whenever no chain was first stored as a prefix of an
    /// earlier one. What a chain records against the chain it begins like is
    /// exact.
    #[test]
    fn recorded_agreement_never_exceeds_the_true_prefix(versions in versions()) {
        let chains = record(&versions);
        let exact = !stored_as_a_prefix(&versions);
        for a in 1..=versions.len() as i64 {
            let bounds = chains.known_from([a]);
            for b in 1..=versions.len() as i64 {
                if a == b {
                    continue;
                }
                let truth = common(&versions[a as usize - 1], &versions[b as usize - 1]);
                let known = bounds.get(&b).copied().unwrap_or(0);
                prop_assert!(known <= truth, "{a} {b}: {known} > {truth}");
                if exact {
                    prop_assert_eq!(known, truth, "{} {}", a, b);
                }
            }
            let (agrees_to, parent) = (1..a)
                .map(|b| (common(&versions[a as usize - 1], &versions[b as usize - 1]), b))
                .max().unwrap_or_default();
            prop_assert_eq!(chains.0[&a], Agreement {
                begins_like: (agrees_to > 0).then_some(parent), agrees_to,
            });
        }
    }
}

#[test]
fn a_new_chain_begins_like_the_earlier_chain_it_shares_most_with() {
    let versions = [
        b"header|alpha|one".to_vec(),
        b"header|beta".to_vec(),
        b"header|alpha|two".to_vec(),
    ];
    let chains = record(&versions);
    assert_eq!(chains.0[&1], Agreement::NONE);
    assert_eq!(
        chains.0[&2],
        Agreement {
            begins_like: Some(1),
            agrees_to: 7
        }
    );
    // Equal to the latest through `header|` and so compared with the first
    // from there: it agrees with the first further.
    assert_eq!(
        chains.0[&3],
        Agreement {
            begins_like: Some(1),
            agrees_to: 13
        }
    );
    assert_eq!(chains.known_from([2]).get(&3), Some(&7));
}

#[test]
fn an_earlier_chain_that_grew_after_its_comparison_still_wins_when_it_shares_more() {
    // Chain 2 was stored as `header|`, agreeing with chain 1 through its own
    // length, then grew by appends: its recorded agreement stays 7 while the
    // true one is 13.
    let first = b"header|alpha|xyz".to_vec();
    let second = b"header|alpha|abc".to_vec();
    let third = b"header|alpha|xy-new".to_vec();
    let mut chains = Chains::default();
    chains.0.insert(1, Agreement::NONE);
    chains.0.insert(
        2,
        Agreement {
            begins_like: Some(1),
            agrees_to: 7,
        },
    );
    let earlier = [first, second];
    let agreement = chains
        .agreement(
            Some(2),
            third.len() as u64,
            &lengths(&earlier),
            |other, from| compare(&third, &earlier[other as usize - 1], from),
        )
        .unwrap();
    assert_eq!(
        agreement,
        Agreement {
            begins_like: Some(1),
            agrees_to: 15
        }
    );
}

#[test]
fn the_latest_chain_wins_an_equal_agreement() {
    let earlier = [b"header|one".to_vec(), b"header|two".to_vec()];
    let mut chains = Chains::default();
    chains.0.insert(1, Agreement::NONE);
    chains.0.insert(
        2,
        Agreement {
            begins_like: Some(1),
            agrees_to: 7,
        },
    );
    let agreement = chains
        .agreement(Some(2), 10, &lengths(&earlier), |other, from| {
            compare(b"header|six", &earlier[other as usize - 1], from)
        })
        .unwrap();
    assert_eq!(
        agreement,
        Agreement {
            begins_like: Some(2),
            agrees_to: 7
        }
    );
}

#[test]
fn length_bounds_can_decide_a_tie_without_reading_the_other_chains() {
    let chains = record(&[
        b"header|one".to_vec(),
        b"head".to_vec(),
        b"header|".to_vec(),
    ]);
    let agreement = chains
        .agreement(
            Some(1),
            10,
            &BTreeMap::from([(1, 10), (2, 4), (3, 7)]),
            |chain, from| {
                assert_eq!(chain, 1);
                compare(b"header|six", b"header|one", from)
            },
        )
        .unwrap();
    assert_eq!(
        agreement,
        Agreement {
            begins_like: Some(3),
            agrees_to: 7
        }
    );
}

#[test]
fn a_trace_uses_the_strongest_path_from_any_read_chain() {
    let link = |parent, length| Agreement {
        begins_like: Some(parent),
        agrees_to: length,
    };
    let chains = Chains(BTreeMap::from([
        (1, Agreement::NONE),
        (2, link(1, 9)),
        (3, link(1, 6)),
        (4, link(2, 8)),
        (5, link(2, 12)),
        (6, link(3, 10)),
        (7, link(3, 13)),
        (8, Agreement::NONE),
    ]));
    assert_eq!(
        chains.known_from([4, 6]),
        BTreeMap::from([
            (1, 8),
            (2, 8),
            (3, 10),
            (4, u64::MAX),
            (5, 8),
            (6, u64::MAX),
            (7, 10),
        ])
    );
}

#[test]
fn structurally_invalid_recorded_bounds_are_not_used_to_skip_bytes() {
    let earlier = [b"header|one".to_vec(), b"other".to_vec()];
    let new = b"header|two";
    let back_edge = Agreement {
        begins_like: Some(2),
        agrees_to: 1,
    };
    // One edge exceeds a chain's length, or the two edges form a cycle.
    for (first_edge, second_prefix) in [(Agreement::NONE, 6), (back_edge, 1)] {
        let chains = Chains(BTreeMap::from([
            (1, first_edge),
            (
                2,
                Agreement {
                    begins_like: Some(1),
                    agrees_to: second_prefix,
                },
            ),
        ]));
        let agreement = chains
            .agreement(
                Some(2),
                new.len() as u64,
                &lengths(&earlier),
                |chain, from| {
                    assert_eq!(from, 0);
                    compare(new, &earlier[chain as usize - 1], from)
                },
            )
            .unwrap();
        assert_eq!(
            agreement,
            Agreement {
                begins_like: Some(1),
                agrees_to: 7
            }
        );
    }
}
