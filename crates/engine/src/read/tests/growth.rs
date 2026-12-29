use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

#[test]
fn decoding_concatenated_rollout_frames() {
    const BYTES: &str = "decoded_bytes";
    let run = |size: u64, work: &mut Work, passes: u64, drop_last: bool| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rollout-s.jsonl.zst");
        let mut wire = Vec::new();
        let mut plain = Vec::new();
        for n in 0..size {
            let line = format!("{{\"type\":\"event_msg\",\"payload\":{{\"n\":{n}}}}}\n");
            plain.extend_from_slice(line.as_bytes());
            if !drop_last || n + 1 < size {
                wire.extend(zstd::stream::encode_all(line.as_bytes(), 1).unwrap());
            }
        }
        std::fs::write(&path, &wire).unwrap();
        let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
        let source = Source::open(&path, facts, true, None).unwrap();
        let mut decoded = Vec::new();
        for _ in 0..passes {
            decoded.clear();
            let bytes =
                work.measure(|| source.stream().unwrap().read_to_end(&mut decoded).unwrap());
            work.count(BYTES, bytes as u64);
        }
        source.check().unwrap();
        work.answer(&decoded, &plain);
    };
    Family {
        name: "parse.zstd",
        size: "compressed frames",
        costs: &[(BYTES, Growth::Linear), (INSTRUCTIONS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "decodes twice",
                fails: Fails::CostsMore(BYTES),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "loses the last frame",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}

#[test]
fn comparing_appends_and_changes_at_both_ends_and_the_middle() {
    const COMPARED: &str = "prefix_bytes";
    let run = |size: u64, work: &mut Work, passes, trust_length: bool| {
        let home = polylogue_testkit::ClaudeHome::new();
        let line = polylogue_testkit::claude_user("first", "cut", &"a".repeat(size as usize));
        home.append("cut.jsonl", &line);
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let input = engine.capture.location_id(&home.file("cut.jsonl"));
        let number = home.count(&format!(
            "SELECT min(number) AS n FROM inputs.chain WHERE input='{input}'"
        ));
        let chain = engine
            .archive
            .stored_chain(&input, number, line.len() as u64)
            .unwrap();
        let mut counters = CaptureTimes::default();
        // A growing old prefix with a one-byte tail and a long tail
        // must leave exactly the same boundary. Include no append at all.
        for (suffix, change) in [
            (0, None),
            (1, Some(0)),
            (1, Some(line.len() / 2)),
            (1, Some(line.len() - 1)),
            (1, Some(line.len())),
            (size as usize, Some(line.len() + size as usize - 1)),
        ] {
            let mut copy = line.as_bytes().to_vec();
            copy.resize(line.len() + suffix, b'x');
            if let Some(at) = change {
                copy[at] ^= 1;
            }
            for _ in 0..passes {
                let mut stream = copy.as_slice();
                let result = work
                    .measure(|| {
                        compare_stream(
                            &mut stream,
                            &chain,
                            &engine.blobs,
                            &mut counters,
                            check_present(&engine.blobs),
                        )
                    })
                    .unwrap();
                let same = match result {
                    Prefix::Matches { .. } => true,
                    Prefix::Different => false,
                    _ => panic!("a complete source and archive must be comparable"),
                };
                work.answer(&(trust_length || same), &copy.starts_with(line.as_bytes()));
                if same {
                    work.answer(&stream, &&copy[line.len()..]);
                }
            }
        }
        work.count(COMPARED, counters.prefix_bytes);
        work.count("stored_bytes", counters.prefix_stored_bytes);
    };
    Family {
        name: "capture.prefix",
        size: "old payload bytes, with empty, one-byte and equal-sized suffixes",
        costs: &[(COMPARED, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "rechecks each observation",
                fails: Fails::CostsMore(COMPARED),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "trusts length alone",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
