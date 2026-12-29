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

/// Markdown is not read back: the lines stand here as they must be written.
fn check_markdown(size: u64, work: &mut Work, encode: impl Fn(&ReadDocument) -> String) {
    let item = |n| text(&format!("{n} <b>żółć</b> & 😀"));
    let document = document((0..size).map(item).collect());
    let encoded = work.measure(|| encode(&document));
    work.count(OUT_BYTES, encoded.len() as u64);
    let found: Vec<&str> = encoded
        .lines()
        .skip(3)
        .filter(|line| !line.is_empty())
        .collect();
    let expected: Vec<String> = (0..size)
        .map(|n| format!("{n} &lt;b&gt;żółć&lt;/b&gt; &amp; 😀"))
        .collect();
    work.answer(&found, &expected);
}

fn markdown(document: &ReadDocument) -> String {
    encode(document, Format::Markdown)
}

#[test]
fn encoding_a_long_document_as_markdown() {
    let family = Family {
        name: "encode.markdown",
        size: "items",
        costs: &[
            (INSTRUCTIONS, Growth::Linear),
            (ALLOCATED, Growth::Linear),
            (OUT_BYTES, Growth::Linear),
        ],
    };
    family.check(
        |size, work| check_markdown(size, work, markdown),
        &[
            Control {
                name: "encodes the document again for every ten items",
                fails: Fails::Grows(ALLOCATED),
                run: &|size, work| {
                    check_markdown(size, work, |document| {
                        for _ in 0..size / 10 {
                            std::hint::black_box(markdown(document));
                        }
                        markdown(document)
                    });
                },
            },
            Control {
                name: "leaves markup unescaped",
                fails: Fails::Answers,
                run: &|size, work| {
                    check_markdown(size, work, |document| {
                        markdown(document).replace("&lt;", "<")
                    });
                },
            },
        ],
    );
}

#[test]
fn encoding_a_document_one_line_per_part() {
    let run = |size, work: &mut Work, passes, drop_footer| {
        let doc = items(size);
        let mut lines = String::new();
        for _ in 0..passes {
            lines = work.measure(|| encode(&doc, Format::Jsonl));
            work.count(OUT_BYTES, lines.len() as u64);
        }
        let mut parts: Vec<ReadPart> = lines
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        if drop_footer {
            parts.pop();
        }
        let mut expected = vec![ReadPart::Header(doc.header)];
        expected.extend(doc.items.into_iter().map(ReadPart::Item));
        expected.push(ReadPart::Footer(Box::new(doc.footer)));
        work.answer(&parts, &expected);
    };
    Family {
        name: "encode.jsonl",
        size: "document items",
        costs: &[
            (ALLOCATED, Growth::Linear),
            (OUT_BYTES, Growth::Linear),
            (INSTRUCTIONS, Growth::Linear),
        ],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "serializes twice",
                fails: Fails::CostsMore(OUT_BYTES),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "omits the footer",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
