//! What encoding a document takes as it grows (docs/testing.md). A decoded
//! encoding is the document again; the lines a person reads are written
//! here by hand.
use super::*;
use polylogue_growth::{
    ALLOCATED, Allocations, Control, Fails, Family, Growth, INSTRUCTIONS, Work,
};

#[global_allocator]
static ALLOCATIONS: Allocations = Allocations;

const OUT_BYTES: &str = "encoded_bytes";

/// Text with everything JSON escapes: quotes, a backslash, a line end and a
/// control character, beside letters of more than one byte.
fn items(size: u64) -> ReadDocument {
    let item = |n| text(&format!("{n} \"no\" C:\\temp\n\u{1b}[0m żółć 😀"));
    document((0..size).map(item).collect())
}

fn check(size: u64, work: &mut Work, encode: impl Fn(&ReadDocument) -> String) {
    let document = items(size);
    let encoded = work.measure(|| encode(&document));
    work.count(OUT_BYTES, encoded.len() as u64);
    let decoded: ReadDocument = serde_json::from_str(&encoded).unwrap();
    work.answer(&(decoded == document), &true);
}

fn json(document: &ReadDocument) -> String {
    encode(document, Format::Json)
}

#[test]
fn encoding_a_long_document() {
    let family = Family {
        name: "encode.json",
        size: "items",
        costs: &[
            (INSTRUCTIONS, Growth::Linear),
            (ALLOCATED, Growth::Linear),
            (OUT_BYTES, Growth::Linear),
        ],
    };
    family.check(
        |size, work| check(size, work, json),
        &[
            Control {
                name: "copies what is written so far for each item",
                fails: Fails::Grows(ALLOCATED),
                run: &|size, work| {
                    check(size, work, |document| {
                        let whole = json(document);
                        let each = whole.len() / document.items.len();
                        for n in 0..document.items.len() {
                            std::hint::black_box(whole.as_bytes()[..n * each].to_vec());
                        }
                        whole
                    });
                },
            },
            Control {
                name: "encodes the document twice",
                fails: Fails::CostsMore(ALLOCATED),
                run: &|size, work| {
                    check(size, work, |document| {
                        std::hint::black_box(json(document));
                        json(document)
                    });
                },
            },
            Control {
                name: "drops control characters",
                fails: Fails::Answers,
                run: &|size, work| {
                    check(size, work, |document| json(document).replace("\\u001b", ""));
                },
            },
        ],
    );
}
