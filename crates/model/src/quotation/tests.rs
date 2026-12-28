use super::*;

#[test]
fn a_written_quotation_is_matched_to_the_span_stored_for_it() {
    let parse = |text: &str| Reference::parse(text).unwrap();
    let message = parse("message:codex:m1");
    let span = parse("span:message:codex:m1#b=10-40");
    for (written, exact, same) in [
        ("uses >=", "uses >=", true),
        ("it’s “late”", "it's  \"late\"", true),
        (
            "the first … the last",
            "the first of them and the last",
            true,
        ),
        ("the first ... last", "the first of them and the last", true),
        ("the first", "the first of them", false),
        ("of them", "the first of them", false),
        ("last … first", "first then last", false),
        ("…", "anything", false),
    ] {
        assert_eq!(
            is_cited(&span, Some(exact), &message, Some(written)),
            same,
            "{written} / {exact}"
        );
    }
    assert!(is_cited(&message, None, &message, None));
    assert!(is_cited(&span, None, &span, Some("anything")));
    assert!(!is_cited(&span, Some("uses >="), &message, None));
    let other = parse("message:codex:m2");
    assert!(!is_cited(&span, Some("uses >="), &other, Some("uses >=")));
}
