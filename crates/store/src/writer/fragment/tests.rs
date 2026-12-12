use super::*;
use polylogue_model::BlobHash;
use polylogue_model::batch::FragmentRow;
use polylogue_model::bundle::fragments::TextSourceVersion;

use polylogue_model::bundle::fragments::{
    TextFragment, TextFragmentRange, TextFragmentRecord, TextFragmentSource, TextSpanOrigin,
};
use polylogue_model::{Reference, SpanUnit};

pub(crate) fn record(
    start: u64,
    text: &str,
    total: Option<u64>,
    version: BlobHash,
) -> TextFragmentRecord {
    let container = Reference::parse("message:claude-code:s-m").unwrap();
    let end = start + text.len() as u64;
    let fragment = TextFragment {
        source_version: TextSourceVersion::ContentHash {
            record: container.clone(),
            hash: version,
        },
        container: container.clone(),
        coverage: TextFragmentRange {
            start,
            end,
            total_bytes: total,
        },
        text: text.into(),
        text_hash: BlobHash::of(text.as_bytes()),
        provenance: TextFragmentSource {
            spans: vec![TextSpanOrigin {
                reference: Reference::Span {
                    container: Box::new(container),
                    unit: SpanUnit::Bytes,
                    start,
                    end,
                },
                start,
                end,
            }],
            sources: vec![],
            imports: vec![],
        },
    };
    TextFragmentRecord {
        reference: fragment.reference().to_string(),
        commit: 900,
        fragment,
    }
}

fn output(record: TextFragmentRecord) -> Output {
    Output {
        fragments: vec![FragmentRow {
            offset: 2,
            end: 9,
            record,
        }],
        ..Output::default()
    }
}
#[test]
fn malformed_fragments_fail_before_writer_apply() {
    let original = output(record(0, "valid", None, BlobHash::of(b"source")));
    for case in 0..4 {
        let mut bad = original.clone();
        match case {
            0 => bad.fragments[0].record.fragment.text_hash = BlobHash::of(b"forged"),
            1 => bad.fragments[0].offset = 10,
            2 => bad.fragments[0].end = u64::MAX,
            3 => bad.fragments[0].record.reference = "span:message:claude-code:s-m#b=1-5".into(),
            _ => unreachable!(),
        }
        let error = validate(&bad).err();
        let expected = match case {
            1 => Some("receiving fragment byte range ends before it starts"),
            2 => Some("receiving fragment byte range exceeds SQLite's integer range"),
            _ => None,
        };
        match (error, expected) {
            (Some(StoreError::Internal(message)), Some(expected)) => {
                assert_eq!(message, expected, "case {case}");
            }
            (Some(StoreError::Internal(_)), None) => {}
            (error, _) => panic!("case {case}: expected an invalid fragment, got {error:?}"),
        }
    }
    // The sender's UTF-8 coordinates keep their full u64 domain, independently
    // of local byte positions, which use SQLite's checked integer domain.
    let high = output(record(
        u64::MAX - 5,
        "valid",
        Some(u64::MAX),
        BlobHash::of(b"source"),
    ));
    validate(&high).unwrap();
}

#[test]
fn streamed_chain_scratch_keeps_stated_fragments() {
    let output = output(record(
        0,
        "selected",
        None,
        BlobHash::of(b"complete source"),
    ));
    let expected = output.clone();
    let mut step = crate::ParsePart::new(output, Default::default(), 0..9, true);
    let mut replacement = crate::writer::Replacement::new().unwrap();
    replacement.push(&mut step).unwrap();
    let mut visits = 0;
    replacement
        .visit_source(|step| {
            assert_eq!(step.complete_output()?, expected);
            visits += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(visits, 1);
}

/// A chain whose parse states only fragments leaves no rows beyond the
/// record every parse keeps (its parse state and the field shapes it read):
/// its first parse and its replacement are both taken in, and no session or
/// message comes of either.
#[test]
fn a_chain_of_fragments_alone_keeps_only_its_parse_record_when_replaced() {
    let mut archive = crate::fixture::writer::WriterArchive::new();
    let fragments = output(record(
        0,
        "selected",
        None,
        BlobHash::of(b"complete source"),
    ));
    archive.write_output(
        "fragments",
        "polylogue-bundle",
        "/synthetic/bundle.jsonl",
        fragments.clone(),
        1,
    );
    archive.reparse_output("fragments", fragments, true);
    let reads = archive.reads().unwrap();
    let reader = reads.reader().unwrap();
    let conn = reader.conn().unwrap();
    let (input_pk, chain): (i64, i64) = conn
        .query_row(
            "SELECT p.input_pk, p.chain FROM parse_state p JOIN input_key i ON i.pk = p.input_pk
             WHERE i.id = 'fragments'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    let mut stated = Vec::new();
    for declared in crate::writer::statements::TABLES {
        let rows: i64 = conn
            .query_row(
                &format!(
                    "SELECT count(*) FROM {} t WHERE {}",
                    declared.table,
                    declared.in_scope(crate::writer::statements::Scope::ReplacedChain(
                        input_pk, chain
                    ))
                ),
                rusqlite::params![input_pk, Some(chain)],
                |r| r.get(0),
            )
            .unwrap();
        if rows > 0 {
            stated.push(declared.table);
        }
    }
    stated.sort_unstable();
    assert_eq!(stated, ["field_shape_parse", "parse_state"]);
    let sessions: i64 = conn
        .query_row("SELECT count(*) FROM session", [], |r| r.get(0))
        .unwrap();
    assert_eq!(sessions, 0);
}
