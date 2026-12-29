use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, Work};

#[test]
fn exporting_a_binary_body_and_reading_it_back() {
    const BYTES: &str = "pack_bytes";
    let run = |size: u64, work: &mut Work, passes, corrupt: bool| {
        let source = WriterArchive::new();
        let mut plain = vec![0; usize::try_from(size).unwrap() * 128];
        blake3::Hasher::new().finalize_xof().fill(&mut plain);
        let mut sent = plain.clone();
        if corrupt {
            sent[0] ^= 1;
        }
        let body = source.archive.prepare_bytes(sent.as_slice()).unwrap();
        let hash = body.hash();
        source.writer.archive().store_blobs(vec![body]).unwrap();
        for n in 0..passes {
            let path = work.measure(|| export(&source, &format!("body-{n}.pack"), &[]));
            work.count(BYTES, std::fs::metadata(&path).unwrap().len());
            let target = WriterArchive::new();
            let report = import_at(&target, &path).unwrap();
            work.answer(&report.outcomes, &BTreeMap::from([(Outcome::Accepted, 1)]));
            let read = target
                .archive
                .blobs()
                .unwrap()
                .read_range(&hashed_blobs::Hash(hash.0), 0, plain.len() as u64)
                .unwrap();
            work.answer(&read, &plain);
        }
    };
    Family {
        name: "encode.pack",
        size: "128-byte blocks",
        costs: &[(BYTES, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "ships the body twice",
                fails: Fails::CostsMore(BYTES),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "sends a different body",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
