//! Bounded mutation replay: every golden case's input, changed by a fixed
//! seeded set of byte edits, parses to an outcome or a typed refusal. No
//! parser panics or claims more bytes than it was given.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// Edits per golden case. The seeds are fixed, so a failure names a case
/// and an edit that reproduces it.
const EDITS: u64 = 24;

/// A small deterministic generator: the same edits on every run.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

/// Bytes that change the structure of the formats read: quotes, brackets,
/// separators, line ends, a NUL and bytes that are never UTF-8.
const STRUCTURAL: &[u8] = b"\"{}[],:\n\\\x00\xff\xc3";

fn mutate(input: &[u8], seed: u64) -> Vec<u8> {
    let mut random = Seeded(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut bytes = input.to_vec();
    for _ in 0..=random.below(3) {
        let len = bytes.len();
        let at = random.below(len + 1);
        match random.below(5) {
            0 if len > 0 => {
                let at = at.min(len - 1);
                bytes[at] = STRUCTURAL[random.below(STRUCTURAL.len())];
            }
            1 => bytes.truncate(at),
            2 => {
                let end = (at + 1 + random.below(64)).min(len);
                bytes.drain(at..end.max(at));
            }
            3 => {
                let end = (at + 1 + random.below(256)).min(len);
                let copy = bytes[at..end.max(at)].to_vec();
                bytes.splice(at..at, copy);
            }
            _ => {
                let byte = STRUCTURAL[random.below(STRUCTURAL.len())];
                bytes.insert(at, byte);
            }
        }
    }
    bytes
}

#[test]
fn mutated_golden_inputs_parse_to_an_outcome_without_panicking() {
    let mut failures = Vec::new();
    let mut parsed = 0;
    for (origin, dir) in super::golden::cases() {
        let spec = polylogue_sources::origin::by_name(&origin).unwrap();
        let path = std::fs::read_to_string(dir.join("path")).unwrap();
        let path = Path::new(path.trim());
        let input = super::golden::source_bytes(&dir).unwrap();
        for seed in 0..EDITS {
            let bytes = mutate(&input, seed);
            let Some(mut parser) = (spec.open)(path) else {
                failures.push(format!(
                    "{}: does not open {}",
                    dir.display(),
                    path.display()
                ));
                break;
            };
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                super::support::array_fixture::parse(&mut parser, &bytes)
            }));
            parsed += 1;
            match outcome {
                Err(_) => failures.push(format!("{} edit {seed}: panicked", dir.display())),
                Ok(Ok(step)) if step.consumed > bytes.len() as u64 => failures.push(format!(
                    "{} edit {seed}: consumed {} of {} bytes",
                    dir.display(),
                    step.consumed,
                    bytes.len()
                )),
                Ok(_) => {}
            }
        }
    }
    assert!(parsed > 0, "no golden cases");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
