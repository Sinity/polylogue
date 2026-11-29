use super::*;

#[test]
fn full_query_context_preserves_suffix_and_cursor_inside_a_word() {
    let args = [
        "polylogue",
        "messages",
        "where",
        "model:alpha",
        "|",
        "limit",
        "5",
    ]
    .map(OsString::from);
    let (text, position, start, end) =
        context(&args, 3, 2, "model:alpha", Some("model:al")).unwrap();
    assert_eq!(text, "messages where model:alpha | limit 5");
    assert_eq!(&text[..position], "messages where model:al");
    assert_eq!(&text[start..end], "model:alpha");
    assert_eq!(&text[end..], " | limit 5");
}

#[test]
fn quoted_whole_query_uses_its_original_utf8_offsets() {
    let args = ["polylogue", "messages where body:żółw"].map(OsString::from);
    let (text, position, start, end) = context(
        &args,
        1,
        0,
        "messages where body:żółw",
        Some("messages where body:żó"),
    )
    .unwrap();
    assert_eq!(position, "messages where body:żó".len());
    assert!(text.is_char_boundary(position));
    assert_eq!(&text[start..end], "messages where body:żółw");
}

#[test]
fn verb_positions_complete_verbs_and_their_closed_words() {
    let words = |words: &[&str]| {
        words
            .iter()
            .map(|word| (*word).to_owned())
            .collect::<Vec<_>>()
    };
    let values = |found: Vec<(String, String)>| {
        found
            .into_iter()
            .map(|(value, _)| value)
            .collect::<Vec<_>>()
    };
    // After the selection: every verb, each with a description.
    let verbs = step_words(&words(&["repo:sinex since:7d"]), "");
    assert!(
        verbs
            .iter()
            .any(|(verb, help)| verb == "read" && !help.is_empty())
    );
    assert!(verbs.iter().any(|(verb, _)| verb == "pick"));
    assert_eq!(
        values(step_words(&words(&["repo:sinex since:7d"]), "ta")),
        ["tag"]
    );
    // After a completed step, the next verb.
    assert!(
        values(step_words(&words(&["sessions", "tag", "later"]), "")).contains(&"read".to_owned())
    );
    // A verb's closed words; a verb owed free text is offered nothing.
    assert_eq!(
        values(step_words(&words(&["annotation:x", "judge"]), "")),
        ["accept", "reject", "defer"]
    );
    assert_eq!(
        values(step_words(&words(&["session:codex:x", "answer"]), "a")),
        ["allow"]
    );
    assert!(step_words(&words(&["sessions", "note"]), "").is_empty());
}
