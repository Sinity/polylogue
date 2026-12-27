use crate::fixture::writer::message;
use crate::writer::ParsePart;
use polylogue_model::{Block, MessageRow, Output, ParsedHookField, RecordCounts, Role};

fn step() -> ParsePart {
    step_with_second_block(Block::Text {
        text: "actual context".into(),
    })
}

fn step_with_second_block(second: Block) -> ParsePart {
    let message = message(
        "hook",
        "session",
        Role::System,
        0,
        vec![
            Block::Text {
                text: "hook diagnostic".into(),
            },
            second,
        ],
    );
    let mut output = Output {
        messages: vec![MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset: 10,
            end: 80,
            message,
            attributes: Default::default(),
        }],
        ..Output::default()
    };
    output.messages[0].attributes.hook_fields = vec![ParsedHookField {
        block: 1,
        start: 10,
        end: 80,
        pointer: "/hookAdditionalContext/3".into(),
    }];
    ParsePart::new(output, RecordCounts::default(), 0..100, true)
}

/// How a broken invariant with this cause reads.
fn internal(cause: &str) -> String {
    crate::StoreError::Internal(cause.into()).to_string()
}

#[test]
fn stated_hook_fields_bind_record_and_text_block() {
    let step = step();
    let prepared = step.clone().prepare(|_| Ok(None)).unwrap();
    let (facts, packed) = &prepared.rows.messages[0];
    assert_eq!(
        packed.hash,
        step.output.messages[0].message.content_hash().unwrap().0
    );
    assert_eq!(
        facts.attributes.hook_fields,
        step.output.messages[0].attributes.hook_fields
    );
    for case in 0..5 {
        let mut invalid = step.clone();
        let claim = &mut invalid.output.messages[0].attributes.hook_fields[0];
        match case {
            0 => claim.start = 11,
            1 => claim.end = 79,
            2 => claim.block = 2,
            3 => claim.pointer = "/hookAdditionalContext/03".into(),
            _ => claim.pointer = "/content/0/text".into(),
        }
        let error = invalid
            .prepare(|_| Ok(None))
            .expect_err("an invalid stated field is refused")
            .to_string();
        let cause = [
            "stated hook field span differs from its source record",
            "stated hook field span differs from its source record",
            "stated hook field names a block its message did not select",
            "stated hook field pointer is not a hook context index",
            "stated hook field pointer is not a hook context index",
        ][case];
        assert_eq!(error, internal(cause), "case {case}");
    }
}

#[test]
fn a_stated_hook_field_must_name_a_text_block() {
    let step = step_with_second_block(Block::Thinking {
        summary: None,
        text: Some("reasoning".into()),
        signature: None,
        redacted: false,
    });
    let error = step
        .prepare(|_| Ok(None))
        .expect_err("a claim on a non-text block is refused")
        .to_string();
    assert_eq!(
        error,
        internal("stated hook field names a block that is not text")
    );
}

#[test]
fn sparse_hook_fields_keep_original_ordinals() {
    let mut original = message(
        "sparse-hook",
        "session",
        Role::System,
        0,
        (0..4)
            .map(|index| Block::Text {
                text: format!("source block {index}"),
            })
            .collect(),
    );
    let source_version = original.content_hash().unwrap();
    original.blocks = vec![original.blocks[3].clone()];
    let mut output = Output {
        messages: vec![MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset: 10,
            end: 80,
            message: original,
            attributes: Default::default(),
        }],
        ..Output::default()
    };
    output.messages[0].attributes.block_selection = Some(polylogue_model::bundle::ShownBlocks {
        source_version,
        block_count: 4,
        block_ordinals: vec![3],
    });
    output.messages[0].attributes.hook_fields = vec![ParsedHookField {
        block: 3,
        start: 10,
        end: 80,
        pointer: "/hookAdditionalContext/2".into(),
    }];
    let mut part = ParsePart::new(output, RecordCounts::default(), 0..100, true);
    let prepared = part.clone().prepare(|_| Ok(None)).unwrap();
    assert_eq!(prepared.rows.messages[0].1.hash, source_version.0);
    part.output.messages[0].attributes.hook_fields[0].block = 0;
    assert_eq!(
        part.prepare(|_| Ok(None)).unwrap_err().to_string(),
        internal("stated hook field names a block its message did not select")
    );
}
