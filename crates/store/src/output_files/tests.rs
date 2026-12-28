use super::text;

#[test]
fn content_parts_are_read_as_their_texts() {
    let parts = br#"[{"type":"text","text":"one\nnext"},{"type":"image","data":"AAAA"},{"type":"text","text":"two"}]"#;
    assert_eq!(text(parts), "one\nnext\ntwo");
    // JSON of another shape is the output itself.
    assert_eq!(text(br#"[{"name":"a"}]"#), r#"[{"name":"a"}]"#);
    assert_eq!(text(b"[1] plain"), "[1] plain");
}
