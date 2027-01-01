//! What comparing and reading a stored chain takes as it grows
//! (docs/testing.md). The bytes the fixture keeps beside the chain are the
//! answer. Decoded bytes are what the segment readers delivered.
use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

const DECODED: &str = "decoded_bytes";
/// Bytes of one piece, which one extent holds.
const PIECE: usize = 600;

fn piece(n: u64) -> Vec<u8> {
    let mut bytes = blake3::Hasher::new();
    bytes.update(&n.to_le_bytes());
    let mut piece = vec![0; PIECE];
    bytes.finalize_xof().fill(&mut piece);
    piece
}

/// Stores `pieces` as one chain and returns its bytes. Every second piece
/// is a slice of the blob that holds the piece before it.
fn store(w: &Fixture, chain: i64, pieces: &[Vec<u8>]) -> Vec<u8> {
    let mut plain = Vec::new();
    let pairs: Vec<Vec<u8>> = pieces.chunks(2).map(<[_]>::concat).collect();
    let mut rows = Vec::new();
    for (at, pair) in pairs.iter().enumerate() {
        let start = (at * 2 * PIECE) as u64;
        for offset in (0..pair.len()).step_by(PIECE) {
            rows.push((at, start + offset as u64, offset as u64));
        }
        plain.extend(pair);
    }
    if chain != 1 {
        w.conn
            .execute(
                "INSERT INTO inputs.revision(input,number,kind,chain,length,recorder,sequence,commit_number)
                 VALUES ('input',?1,'rewritten',?1,?2,1,?1,1)",
                params![chain, plain.len() as i64],
            )
            .unwrap();
    }
    let blobs = w.add_group_to(
        chain,
        pairs
            .iter()
            .enumerate()
            .map(|(at, pair)| ((at * 2 * PIECE) as u64, PIECE as u64, 0, pair.as_slice())),
    );
    // One commit: each is synced, and the sizes go to many thousand rows.
    let tx = w.conn.unchecked_transaction().unwrap();
    for (at, start, offset) in rows.into_iter().filter(|(_, _, offset)| *offset > 0) {
        tx.execute(
                "INSERT INTO inputs.extent(input,chain,chain_offset,length,blob,blob_offset,commit_number)
                 VALUES ('input',?1,?2,?3,?4,?5,1)",
                params![chain, start as i64, PIECE as i64, blobs[at].0.as_slice(), offset as i64],
            )
            .unwrap();
    }
    tx.commit().unwrap();
    plain
}

struct Pair {
    w: Fixture,
    old: StoredChain,
    new: StoredChain,
    old_bytes: Vec<u8>,
    new_bytes: Vec<u8>,
}

/// A chain of `size` pieces, and another that repeats it, with one piece
/// more. The piece `differs` is another one there.
fn pair(size: u64, differs: Option<u64>) -> Pair {
    let w = Fixture::new(size * PIECE as u64);
    let pieces: Vec<_> = (0..size).map(piece).collect();
    let old_bytes = store(&w, 1, &pieces);
    let mut again = pieces;
    if let Some(at) = differs {
        again[at as usize][17] ^= 1;
    }
    again.push(piece(size));
    let new_bytes = store(&w, 2, &again);
    let old = w.load(old_bytes.len() as u64);
    let new = w.load_chain(2, new_bytes.len() as u64);
    Pair {
        w,
        old,
        new,
        old_bytes,
        new_bytes,
    }
}

/// Where the two first differ, a byte at a time.
fn first_difference(a: &[u8], b: &[u8]) -> u64 {
    let mut at = 0;
    while at < a.len() && at < b.len() && a[at] == b[at] {
        at += 1;
    }
    at as u64
}

/// Runs `operation` and counts what the chain's store decoded for it.
fn measure<T>(work: &mut Work, w: &Fixture, operation: impl FnOnce() -> T) -> T {
    let before = w.store.bytes_read();
    let value = work.measure(operation);
    work.count(DECODED, w.store.bytes_read() - before);
    value
}

#[test]
fn comparing_two_whole_chains() {
    let family = Family {
        name: "chain.compare",
        size: "extents alike before the first difference, times 4/3",
        costs: &[(INSTRUCTIONS, Growth::Linear), (DECODED, Growth::Linear)],
    };
    family.check(
        |size, work| {
            let p = pair(size, Some(size * 3 / 4));
            let shared = measure(work, &p.w, || p.new.shared_prefix(&p.old, &p.w.store, 0));
            let expected = first_difference(&p.old_bytes, &p.new_bytes);
            work.answer(&shared.unwrap(), &expected);
        },
        &[
            Control {
                name: "starts again from the first byte for each tenth of the chain",
                fails: Fails::CostsMore(DECODED),
                run: &|size, work| {
                    let p = pair(size, Some(size * 3 / 4));
                    let shared = measure(work, &p.w, || {
                        for tenth in 1..10 {
                            let part = p.w.load(p.old.length * tenth / 10);
                            p.new.shared_prefix(&part, &p.w.store, 0).unwrap();
                        }
                        p.new.shared_prefix(&p.old, &p.w.store, 0)
                    });
                    let expected = first_difference(&p.old_bytes, &p.new_bytes);
                    work.answer(&shared.unwrap(), &expected);
                },
            },
            Control {
                name: "takes equal lengths for equal bytes",
                fails: Fails::Answers,
                run: &|size, work| {
                    let p = pair(size, Some(size * 3 / 4));
                    let shared = measure(work, &p.w, || {
                        p.new.shared_prefix(&p.old, &p.w.store, 0).unwrap();
                        p.old.length.min(p.new.length)
                    });
                    work.answer(&shared, &first_difference(&p.old_bytes, &p.new_bytes));
                },
            },
        ],
    );
}

#[test]
fn reading_one_append_to_a_long_chain() {
    // The extents are checked against those seen at load, all of them; the
    // bytes before the append are not read again.
    let family = Family {
        name: "chain.append",
        size: "extents before the append",
        costs: &[(INSTRUCTIONS, Growth::Linear), (DECODED, Growth::Constant)],
    };
    let expected = |p: &Pair| p.new_bytes[p.old_bytes.len()..].to_vec();
    family.check(
        |size, work| {
            let p = pair(size, None);
            let end = p.new.length;
            let read = measure(work, &p.w, || {
                p.new.read_range(&p.w.store, p.old.length, end)
            });
            work.answer(&read.unwrap(), &expected(&p));
        },
        &[Control {
            name: "reads the chain whole and keeps its end",
            fails: Fails::Grows(DECODED),
            run: &|size, work| {
                let p = pair(size, None);
                let read = measure(work, &p.w, || {
                    let whole = p.new.read_range(&p.w.store, 0, p.new.length).unwrap();
                    whole[p.old.length as usize..].to_vec()
                });
                work.answer(&read, &expected(&p));
            },
        }],
    );
}

#[test]
fn comparing_the_last_piece_of_a_long_chain() {
    // An input that grew is compared from near its old end: the bytes
    // before that are not read.
    let family = Family {
        name: "chain.compare-end",
        size: "extents before the piece compared",
        costs: &[(INSTRUCTIONS, Growth::Linear), (DECODED, Growth::Constant)],
    };
    let last = |size: u64| (size - 1) * PIECE as u64;
    let check = |size: u64, work: &mut Work, compare: &dyn Fn(&Pair) -> u64| {
        let p = pair(size, Some(size - 1));
        let shared = measure(work, &p.w, || compare(&p));
        work.answer(&shared, &first_difference(&p.old_bytes, &p.new_bytes));
    };
    let from = |p: &Pair, start| p.new.shared_prefix(&p.old, &p.w.store, start).unwrap();
    family.check(
        |size, work| check(size, work, &|p| from(p, last(size))),
        &[
            Control {
                name: "compares the chains from their start",
                fails: Fails::Grows(DECODED),
                run: &|size, work| check(size, work, &|p| from(p, 0)),
            },
            Control {
                name: "takes where it began for the difference",
                fails: Fails::Answers,
                run: &|size, work| {
                    check(size, work, &|p| {
                        from(p, last(size));
                        last(size)
                    });
                },
            },
        ],
    );
}

#[test]
fn reading_one_piece_in_the_middle_of_a_long_chain() {
    let family = Family {
        name: "chain.read-middle",
        size: "extents",
        costs: &[(INSTRUCTIONS, Growth::Linear), (DECODED, Growth::Constant)],
    };
    let check = |size: u64, work: &mut Work, read: &dyn Fn(&Pair, u64, u64) -> Vec<u8>| {
        let p = pair(size, None);
        let start = size / 2 * PIECE as u64;
        let end = start + PIECE as u64;
        let found = measure(work, &p.w, || read(&p, start, end));
        let expected = p.new_bytes[start as usize..end as usize].to_vec();
        work.answer(&found, &expected);
    };
    let range = |p: &Pair, start, end| p.new.read_range(&p.w.store, start, end).unwrap();
    family.check(
        |size, work| check(size, work, &range),
        &[
            Control {
                name: "reads what is before the piece too",
                fails: Fails::Grows(DECODED),
                run: &|size, work| {
                    check(size, work, &|p, start, end| {
                        range(p, 0, end)[start as usize..].to_vec()
                    });
                },
            },
            Control {
                name: "reads the piece after it",
                fails: Fails::Answers,
                run: &|size, work| {
                    let next = PIECE as u64;
                    check(size, work, &|p, start, end| {
                        range(p, start + next, end + next)
                    });
                },
            },
        ],
    );
}

/// Families that only the instructions can judge (docs/testing.md).
mod by_instructions {
    use super::*;

    #[test]
    fn reading_a_fragmented_chain_whole() {
        let family = Family {
            name: "chain.read",
            size: "extents",
            costs: &[(INSTRUCTIONS, Growth::Linear), (DECODED, Growth::Linear)],
        };
        family.check(
            |size, work| {
                let p = pair(size, None);
                let read = measure(work, &p.w, || {
                    let mut bytes = Vec::new();
                    let mut reader = p.new.reader(Arc::clone(&p.w.store));
                    reader.read_to_end(&mut bytes).map(|_| bytes)
                });
                work.answer(&(read.unwrap() == p.new_bytes), &true);
            },
            &[
                Control {
                    name: "looks each extent up in a new snapshot",
                    fails: Fails::Grows(INSTRUCTIONS),
                    run: &|size, work| {
                        let p = pair(size, None);
                        let read = measure(work, &p.w, || {
                            let mut bytes = Vec::new();
                            for start in (0..p.new.length).step_by(PIECE) {
                                let end = start + PIECE as u64;
                                bytes.extend(p.new.read_range(&p.w.store, start, end).unwrap());
                            }
                            bytes
                        });
                        work.answer(&(read == p.new_bytes), &true);
                    },
                },
                Control {
                    name: "reads each extent from the start of its blob",
                    fails: Fails::Answers,
                    run: &|size, work| {
                        let p = pair(size, None);
                        p.w.conn
                            .execute("UPDATE inputs.extent SET blob_offset=0", [])
                            .unwrap();
                        let chain = p.w.load_chain(2, p.new.length);
                        let read = measure(work, &p.w, || {
                            chain.read_range(&p.w.store, 0, chain.length).unwrap()
                        });
                        work.answer(&(read == p.new_bytes), &true);
                    },
                },
            ],
        );
    }
}

#[test]
fn reading_disjoint_slices_of_a_shared_blob() {
    let run = |size: u64, work: &mut Work, passes, shifted: bool| {
        let blob = piece(42);
        let width = 17;
        let w = Fixture::new(size * width);
        let offset = |n: u64| match n % 4 {
            0 => 0,
            1 => PIECE as u64 - width,
            _ => (n * 97) % (PIECE as u64 - width),
        };
        w.add_group((0..size).map(|n| (n * width, width, offset(n), blob.as_slice())));
        let chain = w.load(size * width);
        let plain: Vec<_> = (0..size)
            .flat_map(|n| {
                let at = offset(n) as usize;
                blob[at..at + width as usize].iter().copied()
            })
            .collect();
        for _ in 0..passes {
            let mut read = measure(work, &w, || {
                chain.read_range(&w.store, 0, chain.length).unwrap()
            });
            if shifted {
                read.rotate_left(1);
            }
            work.count("requested_bytes", chain.length);
            work.answer(&blake3::hash(&read), &blake3::hash(&plain));
            work.answer(&read, &plain);
            // Cross from the final bytes of the blob back to an interior slice.
            let start = 2 * width - 1;
            let part = measure(work, &w, || {
                chain.read_range(&w.store, start, start + 3).unwrap()
            });
            work.count("requested_bytes", 3);
            work.answer(
                &part.as_slice(),
                &&plain[start as usize..start as usize + 3],
            );
        }
    };
    Family {
        name: "chain.shared",
        size: "noncontiguous extents of one blob",
        costs: &[(DECODED, Growth::Linear), (INSTRUCTIONS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "reconstructs twice",
                fails: Fails::CostsMore(DECODED),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "starts one byte late",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}

#[test]
fn checking_a_tail_skips_blob_lookups_for_old_extents() {
    let count = 16384;
    let length = count * PIECE as u64;
    let w = Fixture::new(length);
    // Each small append owns a blob. Keep the catalog larger than the
    // normal 2 MiB page cache so an old lookup can displace a newer one.
    let bytes: Vec<_> = (0..count).flat_map(piece).collect();
    w.add_group(
        bytes
            .as_chunks::<PIECE>()
            .0
            .iter()
            .enumerate()
            .map(|(i, part)| ((i * PIECE) as u64, PIECE as u64, 0, part.as_slice())),
    );
    let measure = |start| {
        let conn = extents::open(&w.catalog()).unwrap();
        conn.execute_batch("BEGIN").unwrap();
        let chain = StoredChain::open_on(conn, &w.catalog(), "input", 1, start..length).unwrap();
        let pages = crate::memory::take_page_reads(
            &chain
                .extents
                .as_ref()
                .unwrap()
                .connection()
                .as_ref()
                .unwrap()
                .conn,
        )
        .unwrap();
        assert_eq!(
            chain.read_range(&w.store, length - 4096, length).unwrap(),
            &bytes[bytes.len() - 4096..]
        );
        (chain, pages)
    };
    let (_, whole) = measure(0);
    let (tail, suffix) = measure(length - 4096);
    eprintln!("checked catalog pages: {whole} whole, {suffix} tail");
    assert!(suffix * 4 < whole, "{whole} whole, {suffix} tail");
    assert!(tail.read_range(&w.store, 0, 1).is_err());
    let wider = tail.covering_from(0).unwrap();
    assert_eq!(wider.read_range(&w.store, 0, 1).unwrap(), bytes[..1]);
}
