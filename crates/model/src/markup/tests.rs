use super::*;

fn message(text: &str) -> Message {
    serde_json::from_value(serde_json::json!({
        "id":"codex:msg_01a20000u2","session":"codex:01a20000-0005","role":"assistant",
        "blocks":[{"type":"text","text":text}]
    }))
    .unwrap()
}

#[test]
fn marker_footnote_continuation_lines_become_definitions() {
    let markers = extract(&message(
        "::finding(page=notes, section=\"A, B\"): A finding.[^s]\n  [^s]: [source](message:codex:msg_01a20000u2)",
    ));
    let MarkerBody::Page(append) = markers[0].body.as_ref().map_err(String::as_str).unwrap() else {
        panic!("expected placement")
    };
    assert_eq!(append.section.as_deref(), Some("A, B"));
    let Items::Note(note) = &append.items else {
        panic!("expected note")
    };
    let links = crate::markdown::links(note.text().unwrap()).unwrap();
    assert_eq!(links[0].role, LinkRole::Cites);
}

#[test]
fn marker_identity_depends_on_the_message_and_identical_head_occurrence() {
    let a = extract(&message("::note: same\n::note: same"));
    let b = extract(&message(
        "Preface.\n\n::title: Subject\n::note: same\n::note: same",
    ));
    assert_ne!(a[0].id, a[1].id);
    assert_eq!(a[0].id, b[1].id);
    assert_eq!(a[1].id, b[2].id);
    assert_eq!(a[0].author, Author::Agent(Some(message("").session)));
    let mut harness = message("::note: ignored");
    harness.prompt_kind = Some(PromptKind::InjectedContext);
    assert!(extract(&harness).is_empty());
}

#[test]
fn invalid_markers_do_not_consume_the_next_finding() {
    let markers = extract(&message(
        "::setting: bad\n::note(author=operator): bad\n::finding(replies_to=annotation:q@r): Good",
    ));
    assert!(markers[0].body.is_err() && markers[1].body.is_err());
    let Ok(MarkerBody::Annotation(note)) = &markers[2].body else {
        panic!("expected finding")
    };
    assert_eq!(note.kind, AnnotationKind::Finding);
    assert!(
        note.links
            .iter()
            .any(|link| link.role == LinkRole::RepliesTo
                && link.reference.to_string() == "annotation:q@r")
    );
}
