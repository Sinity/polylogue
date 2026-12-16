use super::*;
use std::io::Cursor;

#[test]
fn the_head_starts_after_a_byte_order_mark_and_keeps_its_length() {
    let mut marked = BYTE_ORDER_MARK.to_vec();
    marked.extend(br#"[{"uuid":"x"}]"#);
    marked.extend(std::iter::repeat_n(b' ', 100));
    let head = read_head(&mut Cursor::new(marked)).unwrap();
    assert_eq!(head.len(), HEAD_LEN);
    assert_eq!(first_byte(&head), Some(b'['));
    assert_eq!(first_key(&head), Some("uuid"));
}

#[test]
fn the_head_of_an_unmarked_input_is_unchanged() {
    let head = read_head(&mut Cursor::new(b"\xEF\xBBx".to_vec())).unwrap();
    assert_eq!(head, b"\xEF\xBBx");
    let head = read_head(&mut Cursor::new(br#"{"a":1}"#.to_vec())).unwrap();
    assert_eq!(head, br#"{"a":1}"#);
}

#[test]
fn rewinding_skips_only_a_whole_mark() {
    let mut marked = Cursor::new(b"\xEF\xBB\xBF{}".to_vec());
    rewind_past_byte_order_mark(&mut marked).unwrap();
    assert_eq!(marked.position(), 3);
    let mut plain = Cursor::new(b"\xEF\xBBx".to_vec());
    plain.set_position(2);
    rewind_past_byte_order_mark(&mut plain).unwrap();
    assert_eq!(plain.position(), 0);
}

fn shape(json: &str) -> Option<Shape> {
    Shape::read(json.as_bytes())
}

#[test]
fn an_object_shape_keeps_member_kinds_and_first_element_keys() {
    let s = shape(
        r#"{"x":{"deep":[1]},"conversations":[{"conversation":{},"responses":[[1]],"y":2},{"z":1}],"id":"a","id":3}"#,
    )
    .unwrap();
    assert_eq!(s.top, Some(Kind::Object));
    assert_eq!(s.keys.get(&ShapeKey::Conversations), Some(&Kind::Array));
    // A duplicate key keeps its last value.
    assert_eq!(s.keys.get(&ShapeKey::Id), Some(&Kind::Other));
    assert!(!s.keys.contains_key(&ShapeKey::Unknown));
    let first = &s.first_elements[&ShapeKey::Conversations];
    assert_eq!(first.get(&ShapeKey::Conversation), Some(&Kind::Object));
    assert_eq!(first.get(&ShapeKey::Responses), Some(&Kind::Array));
}

#[test]
fn nested_arrays_are_read_through_at_every_level() {
    // A top-level array whose first element is itself an array.
    let s = shape(r#"[[{"id":1}],[2]]"#).unwrap();
    assert_eq!(s.top, Some(Kind::Array));
    assert!(s.keys.is_empty());
    let s = shape(r#"{"messages":[[1,[2]],3]}"#).unwrap();
    assert_eq!(s.first_elements[&ShapeKey::Messages], BTreeMap::new());
    let s = shape(r#"[{"messages":[[1]],"id":"a"}]"#).unwrap();
    assert_eq!(s.keys.get(&ShapeKey::Messages), Some(&Kind::Array));
    assert!(s.first_elements.is_empty());
    let s = shape(r#"{"conversations":[]}"#).unwrap();
    assert_eq!(s.first_elements[&ShapeKey::Conversations], BTreeMap::new());
}

#[test]
fn a_shape_needs_one_complete_value() {
    assert_eq!(shape(""), None);
    assert_eq!(shape(r#"{"id":1} {}"#), None);
    assert_eq!(shape(r#"[1,"#), None);
    assert_eq!(shape("\u{feff}\"text\"").unwrap().top, Some(Kind::String));
}
