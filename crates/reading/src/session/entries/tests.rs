use super::*;
use crate::ReadRequest;
use crate::session::{Neighbours, Scope, compose};
use polylogue_model::{LinkKind, MessageId, read::ReadOptions};
use polylogue_store::fixture::writer::{WriterArchive, link, prose, sid};
use polylogue_store::read::limit::ReadLimit;

#[test]
fn a_short_read_across_a_fork_leaves_the_child_tail_unread() {
    const CHILD_MESSAGES: u32 = 512;
    let mut archive = WriterArchive::new();
    let mut parent = prose("parent", 0, 1, "before the fork");
    parent.extend(prose("parent", 1, 2, "outside the inherited prefix"));
    archive.write("parent", parent);
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    archive.links.push(fork);
    archive.write(
        "child",
        (0..CHILD_MESSAGES)
            .flat_map(|i| prose("child", i, i64::from(i) + 3, "after the fork"))
            .collect(),
    );
    let pool = archive.reads().unwrap();
    let limit = ReadLimit::without_deadline(archive.archive.stop().child()).with_statement_costs();
    let reader = limit.scope(|| pool.reader()).unwrap();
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

    // Measure both directions before reading the expected rows. A short
    // cut crosses two parts and looks back into one. Allow a second seek
    // per part for a message header, plus two boundary lookups.
    let calls = || limit.statement_costs().iter().map(|s| s.runs).sum::<u64>();
    let start = calls();
    reader.take_page_reads().unwrap();
    let mut seen = Vec::new();
    let before = limit.scope(|| {
        shown
            .walk(shown.start(), ReadDirection::After, |entry| {
                seen.push(entry.entry.clone());
                Ok(seen.len() < 4)
            })
            .unwrap();
        shown.last_before((1, 0)).unwrap().unwrap()
    });
    let cut_calls = calls() - start;
    let cut_pages = reader.take_page_reads().unwrap();
    assert!(
        (1..=8).contains(&cut_calls),
        "fork cut ran {cut_calls} statements"
    );

    // On the same connection the rest of the reading should still cost
    // more page misses than the cut, even with its first pages cached.
    let mut total = 0u32;
    shown
        .walk(shown.start(), ReadDirection::After, |_| {
            total += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(total, 2 * (1 + CHILD_MESSAGES));
    let remaining = reader.take_page_reads().unwrap();
    assert!(
        remaining > cut_pages,
        "fork cut read {cut_pages} pages, full walk needed {remaining} more"
    );

    // The inherited prompt and the first child prompt each have one
    // header and one text block. Compare all entry fields in both directions.
    let mut expected = Vec::new();
    for id in ["parent", "child"] {
        let pk = reader.item_state(&sid(id)).unwrap().unwrap().session_pk;
        reader
            .visit_items::<()>(pk, 0..2, |row| {
                expected.push(row.entry);
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
    }
    assert_eq!(seen, expected);
    assert_eq!(before.entry, expected[1]);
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

    // Both spans contain only prose. A Changes cut retains the physical
    // positions for cursors but can skip all rows in both directions.
    let mut profile = ShowProfile::of(options);
    profile.view = polylogue_model::read::View::Changes;
    let hidden = ShownEntries::new(&reader, &composed, &runs, profile).unwrap();
    let before = calls();
    limit.scope(|| {
        assert_eq!(hidden.len(), 0);
        assert_eq!(hidden.position((1, 200)).unwrap(), 0);
        assert_eq!(hidden.past((0, 1)), (1, 0));
        assert!(hidden.first_at((0, 1)).unwrap().is_none());
        assert!(hidden.last_before((1, 200)).unwrap().is_none());
    });
    assert_eq!(calls(), before);
}
