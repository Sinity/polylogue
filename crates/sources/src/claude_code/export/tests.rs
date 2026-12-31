use super::*;
use crate::export::{MemoryState, parse_item};
use std::io::{BufReader, Cursor};

#[test]
fn export_growth_keeps_only_the_open_turn_between_deliveries() {
    let mut bytes = Vec::new();
    for n in 0..4096 {
        let line = serde_json::json!({"type":"user","uuid":format!("u{n:04}"),"sessionId":"a","message":{"role":"user","content":"start"}});
        serde_json::to_writer(&mut bytes, &line).unwrap();
        bytes.push(b'\n');
    }
    let mut expected = None;
    for capacity in [31, 4096, bytes.len()] {
        let mut reader = BufReader::with_capacity(capacity, Cursor::new(&bytes));
        let mut parser = Transcript::default();
        // This sink supports records only. One owner never stages a UUID index.
        let stats = parser
            .scan(
                "fixture",
                &mut reader,
                &mut |_, _: ItemOrder<'_>, _: &[u8]| Ok(()),
            )
            .unwrap();
        assert_eq!(stats.elements, 4096);
        let mut scratch = MemoryState::default();
        let mut digest = blake3::Hasher::new();
        let mut sizes = Vec::new();
        for (i, record) in lines::lines(&bytes, 0, true).0.into_iter().enumerate() {
            let (start, end) = record.range();
            let step = parse_item(&mut parser, record.bytes, start..end, &mut scratch).unwrap();
            assert_eq!(step.output.messages.len(), 1);
            digest.update(&serde_json::to_vec(&step.output).unwrap());
            if [15, 255, 1023, 4095].contains(&i) {
                sizes.push(serde_json::to_vec(&parser.state).unwrap().len());
            }
        }
        assert!(sizes.iter().all(|n| *n == sizes[0]), "{sizes:?}");
        let result = (digest.finalize(), sizes);
        assert_eq!(expected.get_or_insert_with(|| result.clone()), &result);
    }
}
