use super::*;

#[test]
fn original_span_bounds_are_independent_of_chunk_boundaries() {
    let text = "a💡ż\n尾";
    for (unit, start, end) in [
        (SpanUnit::Bytes, 1, 7),
        (SpanUnit::CodePoints, 1, 3),
        (SpanUnit::Utf16, 1, 4),
    ] {
        for split in (0..=text.len()).filter(|split| text.is_char_boundary(*split)) {
            let mut span = SpanBounds::new(unit, start, end).unwrap();
            span.push(&text[..split]).unwrap();
            span.push(&text[split..]).unwrap();
            assert_eq!(span.finish().unwrap(), 1..7);
        }
    }
}
#[test]
fn span_boundaries_reject_incomplete_characters_and_absent_positions() {
    assert!(matches!(
        SpanBounds::new(SpanUnit::Bytes, 2, 1),
        Err(SpanError::Reversed)
    ));
    for (unit, start, end) in [(SpanUnit::Bytes, 2, 5), (SpanUnit::Utf16, 2, 3)] {
        let mut span = SpanBounds::new(unit, start, end).unwrap();
        assert_eq!(span.push("a💡ż"), Err(SpanError::SplitCharacter));
    }
    let mut span = SpanBounds::new(SpanUnit::CodePoints, 0, 4).unwrap();
    span.push("a💡ż").unwrap();
    assert_eq!(span.finish(), Err(SpanError::OutOfRange));
    assert_eq!(
        SpanBounds::new(SpanUnit::Utf16, 0, 0).unwrap().finish(),
        Ok(0..0)
    );
}
#[test]
fn original_body_offsets_preserve_empty_bodies_and_separator_positions() {
    let mut offsets = TextBodyOffsets::default();
    assert_eq!(offsets.push(0).unwrap(), 0..0);
    assert_eq!(offsets.push(5).unwrap(), 2..7);
    assert_eq!(offsets.push(0).unwrap(), 9..9);
    let mut span = SpanBounds::new(SpanUnit::Utf16, 0, 5).unwrap();
    for chunk in ["", TEXT_BODY_SEPARATOR, "a💡", TEXT_BODY_SEPARATOR, ""] {
        span.push(chunk).unwrap();
    }
    assert_eq!(span.finish().unwrap(), 0..7);
}
