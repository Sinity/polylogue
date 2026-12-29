use super::*;
use crate::fixture::writer::{message, sid};
use polylogue_model::{Alias, Block, IdKind, Role};
use polylogue_sources::content_ids;

fn row(at: u64) -> MessageRow {
    let m = message(
        &at.to_string(),
        "s",
        Role::Assistant,
        0,
        vec![Block::Text {
            text: at.to_string(),
        }],
    );
    MessageRow::new((at, at + 1), IdKind::Native, m)
}

#[test]
fn a_late_response_part_keeps_its_first_name_without_reopening_the_message() {
    let dir = tempfile::tempdir().unwrap();
    let mut names = StagedNames::new(dir.path()).unwrap();
    let mut first = row(0);
    first.response = Some("split".into());
    let id = first.message.id.clone();
    let mut output = Output::default();
    output.messages.push(first);
    names.settle_from(&mut output, 0).unwrap();
    drop(output);
    for at in 1..=4096 {
        let mut output = Output::default();
        output.messages.push(row(at));
        names.settle_from(&mut output, at).unwrap();
    }
    let mut last = row(4097);
    last.response = Some("split".into());
    let alias = last.message.id.clone();
    let mut output = Output::default();
    output.messages.push(last);
    names.settle_from(&mut output, 4097).unwrap();
    assert_eq!(output.messages[0].message.id, id);
    assert_eq!(output.messages[0].message.blocks.len(), 2);
    assert_eq!(names.session_of(&id).unwrap(), Some(sid("s")));
    assert_eq!(
        names.latest_opened(&sid("s")).unwrap(),
        Some(row(4096).message.id)
    );
    let mut child = row(4098);
    child.message.parent = Some(alias);
    let mut output = Output::default();
    output.messages.push(child);
    names.settle_from(&mut output, 4098).unwrap();
    assert_eq!(output.messages[0].message.parent, Some(id));
    drop(names);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[test]
fn explicit_positions_precede_counts_and_an_empty_alias_is_not_a_missing_alias() {
    let dir = tempfile::tempdir().unwrap();
    let mut names = StagedNames::new(dir.path()).unwrap();
    let empty = row(0).message.id;
    let mut output = Output::default();
    output.aliases.push(Alias {
        offset: 0,
        end: 1,
        name: empty.clone(),
        target: None,
    });
    names.settle_from(&mut output, 0).unwrap();
    let name = content_ids::unnumbered_message_id(&sid("s"), Role::Assistant, &"equal").unwrap();
    for (start, at, written, number) in [(1, 1, 100, 0), (2, 2, 200, 1), (3, 1, 100, 0)] {
        let mut m = row(at);
        m.message.parent = Some(empty.clone());
        m.id_kind = IdKind::Content;
        m.message.id = content_ids::named(&sid("s"), Role::Assistant, &"equal", written).unwrap();
        let mut output = Output::default();
        output.messages.push(m);
        names.settle_from(&mut output, start).unwrap();
        assert_eq!(output.messages[0].message.parent, None);
        assert_eq!(
            output.messages[0].message.id.to_string(),
            format!("claude-code:{name}-{number}")
        );
    }
    assert_eq!(names.content_count(&name).unwrap(), 2);
    assert_eq!(names.content_before(&name, 2).unwrap(), 1);
}
