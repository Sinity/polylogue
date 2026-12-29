use super::*;
use crate::ReadRequest;
use crate::session::{Neighbours, Scope, compose};
use polylogue_model::{LinkKind, MessageId, read::ReadOptions};
use polylogue_store::fixture::writer::{WriterArchive, link, prose, sid};

#[test]
fn a_fork_cut_reads_only_the_inherited_prefix_and_the_nearest_child_window() {
    let mut archive = WriterArchive::new();
    let mut parent = prose("parent", 0, 1, "before the fork");
    parent.extend(prose("parent", 1, 2, "outside the inherited prefix"));
    archive.write("parent", parent);
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    archive.links.push(fork);
    archive.write(
        "child",
        (0..100)
            .flat_map(|i| prose("child", i, i64::from(i) + 3, "after the fork"))
            .collect(),
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let request = ReadRequest::new(
        "session:claude-code:child",
        ReadOptions {
            show: vec!["inherited".into()],
            ..Default::default()
        },
    );
    let scope = Scope {
        session: sid("child"),
        logical: false,
        range: None,
        selected: Vec::new(),
    };
    let options = &request.options;
    let composed = compose::compose(&reader, &scope, options, Neighbours::default(), None).unwrap();
    let runs = compose::runs(&reader, &composed, options, &request, None).unwrap();
    let shown = ShownEntries::new(&reader, &composed, &runs, ShowProfile::of(options)).unwrap();

    // Compare the payload returned by the store, including unused lookahead,
    // with the original page walk. It asks for 16 entries, then 32,
    // even if the first span ended before filling that first window.
    let mut expected = Vec::new();
    for (id, end, limit) in [("parent", 2, 16), ("child", 200, 32)] {
        let pk = reader.item_state(&sid(id)).unwrap().unwrap().session_pk;
        expected.extend(
            reader
                .item_window(pk, 0..end, true, limit, |_| true)
                .unwrap()
                .into_iter()
                .map(|row| row.entry),
        );
    }
    let bytes: usize = expected
        .iter()
        .map(|e| serde_json::to_vec(e).unwrap().len())
        .sum();
    let mut seen = Vec::new();
    shown
        .walk(shown.start(), ReadDirection::After, |entry| {
            seen.push(entry.entry.clone());
            Ok(seen.len() < 4)
        })
        .unwrap();
    assert_eq!(seen, expected[..4]);
    assert_eq!(shown.windows.get(), (2, bytes));
    shown.windows.set((0, 0));
    let before = shown.last_before((1, 0)).unwrap().unwrap();
    assert_eq!(before.entry, expected[1]);
    let parent_bytes: usize = expected[..2]
        .iter()
        .map(|entry| serde_json::to_vec(entry).unwrap().len())
        .sum();
    assert_eq!(shown.windows.get(), (1, parent_bytes));
    let PagePosition::Entry {
        owner,
        occurrence,
        key,
        ..
    } = shown.cursor(&before)
    else {
        panic!("expected an entry")
    };
    assert_eq!(owner, sid("parent"));
    assert_eq!(shown.locate(&owner, occurrence, &key).unwrap(), (0, 1));
}
