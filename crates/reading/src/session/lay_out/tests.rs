use super::*;

#[test]
fn missing_tool_definitions_differ_from_an_empty_list() {
    use polylogue_model::bundle::{ImportedEventIdentity, InputEventRecord};
    use serde_json::json;
    let shown = |shape| {
        let record = InputEventRecord {
            reference: "event:test:shape".into(),
            commit: 1,
            identity: ImportedEventIdentity {
                id: "test:shape".into(),
                sources: vec![],
            },
            event: polylogue_model::Event::new(None, "api_request", None, json!({"shape":shape})),
        };
        let [_, tools] = shape_items(&record);
        let ItemKind::Text { text } = tools.kind else {
            panic!("expected tool text")
        };
        text
    };
    assert!(shown(json!({"tools":[]})).contains("none"));
    assert!(shown(json!({})).contains("not recorded"));
    assert!(shown(json!({"tools":1})).contains("unreadable"));
}

#[test]
fn paired_results_check_the_other_messages_blocks_in_one_pass() {
    use polylogue_store::fixture::writer::{WriterArchive, call, sid};
    use polylogue_store::read::limit::ReadLimit;
    let pair = |i| {
        call(
            "pairs",
            i,
            1,
            "tool",
            None,
            serde_json::json!({}),
            Ok("done"),
        )
    };
    let mut messages = pair(0);
    for i in 1..32 {
        for (row, next) in messages.iter_mut().zip(pair(i)) {
            row.blocks.extend(next.blocks);
        }
    }
    let result = messages[1].id.clone();
    let calls = messages[0].id.clone();
    let mut world = WriterArchive::new();
    world.write("pairs", messages);
    let pool = world.reads().unwrap();
    let limit = ReadLimit::without_deadline(world.archive.stop().child()).with_statement_costs();
    let reader = limit.scope(|| pool.reader()).unwrap();
    let pk = reader
        .item_state(&sid("pairs"))
        .unwrap()
        .unwrap()
        .session_pk;
    let sources: Vec<_> = (0..32)
        .map(|i| {
            let pair = reader.select_tool_pair(&result, i).unwrap().unwrap();
            let source = pair.call().0;
            assert_eq!(source.message.as_ref(), Some(&calls));
            assert_eq!(source.block, Some(i));
            source
        })
        .collect();
    // Only the middle of the calls message is in this cut.
    let membership = Membership(vec![(pk, 5, 15), (pk, 33, 66)]);
    let selected = membership.selection(&reader, Some((&result, pk)));
    let statements = || limit.statement_costs().iter().map(|s| s.runs).sum::<u64>();
    limit.scope(|| {
        assert!(!selected(&sources[0]).unwrap());
        let after_first = statements();
        for source in &sources[1..] {
            assert_eq!(
                selected(source).unwrap(),
                (4..14).contains(&source.block.unwrap())
            );
        }
        assert_eq!(statements(), after_first);
    });
}

#[test]
fn sparse_clearings_leave_the_same_entries_and_token_sum_as_the_model() {
    use crate::session::{Neighbours, Scope, compose};
    use polylogue_store::fixture::writer::{WriterArchive, bash, event, prose, sid};

    let mut world = WriterArchive::new();
    let mut rows = bash("clear", 1, 1, "ls", true, "removed output");
    rows.extend(bash("clear", 2, 4, "pwd", true, "kept output"));
    rows.extend(prose("clear", 3, 10, "after"));
    for at in [7, 8] {
        let mut clear = event("claude-code:clear", "microcompaction", at, None);
        clear.data = serde_json::to_value(polylogue_model::MicrocompactionBoundary {
            removed_calls: vec!["t1".into()],
            ..Default::default()
        })
        .unwrap();
        world.events.push(clear);
    }
    for i in 4..16 {
        rows.extend(bash("clear", i, i64::from(i) * 4, "date", true, "today"));
    }
    world.write("clear", rows);
    let pool = world.reads().unwrap();
    use polylogue_store::read::limit::ReadLimit;
    let limit = ReadLimit::without_deadline(world.archive.stop().child()).with_statement_costs();
    let reader = limit.scope(|| pool.reader()).unwrap();
    let scope = Scope {
        session: sid("clear"),
        logical: false,
        range: None,
        selected: vec![],
    };
    let request = ReadRequest::new(
        "session:claude-code:clear",
        ReadOptions {
            view: View::Context,
            ..Default::default()
        },
    );
    let composed = compose::compose(
        &reader,
        &scope,
        &request.options,
        Neighbours::default(),
        None,
    )
    .unwrap();
    let runs = compose::runs(&reader, &composed, &request.options, &request, None).unwrap();
    let entries = reader.item_index(&scope.session).unwrap().unwrap().entries;
    let last = entries.len() - 1;
    let expected = context_at(
        &composed.parts,
        |_| &entries,
        CompositionPlace {
            part: 0,
            entry: last,
        },
    );
    assert_eq!(expected.members.len(), entries.len() - 1);
    let actual: Vec<_> = runs
        .spans
        .iter()
        .flat_map(|&(part, start, end)| {
            (start..end).map(move |entry| CompositionPlace { part, entry })
        })
        .collect();
    assert_eq!(actual, expected.members);
    let total = expected
        .members
        .iter()
        .map(|pos| entries[pos.entry].tokens_full)
        .sum();
    assert_eq!(
        context_meter(
            &reader,
            &composed,
            0,
            last,
            &entries[last],
            &Default::default()
        )
        .unwrap(),
        ContextMeter::Estimated(total)
    );

    let headers: Vec<_> = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            entry.written_by == polylogue_model::WrittenBy::Model && entry.kind == EntryKind::Header
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(headers.len(), 14);
    let statements = || limit.statement_costs().iter().map(|s| s.runs).sum::<u64>();
    limit.scope(|| {
        let measure = |reuse: bool| {
            let previous = std::cell::Cell::new(None);
            let start = statements();
            for &at in headers.iter().chain(headers.iter().rev()) {
                if !reuse {
                    previous.set(None);
                }
                let expected = context_at(
                    &composed.parts,
                    |_| &entries,
                    CompositionPlace { part: 0, entry: at },
                );
                let tokens: u64 = expected
                    .members
                    .iter()
                    .map(|p| entries[p.entry].tokens_full)
                    .sum();
                let meter =
                    context_meter(&reader, &composed, 0, at, &entries[at], &previous).unwrap();
                assert_eq!(
                    meter,
                    if tokens == 0 {
                        ContextMeter::Unknown
                    } else {
                        ContextMeter::Estimated(tokens)
                    }
                );
            }
            statements() - start
        };
        let independent = measure(false);
        let shared = measure(true);
        assert!(shared < independent / 2, "{shared} vs {independent}");
        eprintln!(
            "meter statements across both directions: {independent} independent, {shared} shared"
        );
        let mut reported = entries[last].clone();
        reported.context_tokens = Some(42);
        let before = statements();
        assert_eq!(
            context_meter(&reader, &composed, 0, last, &reported, &Default::default()).unwrap(),
            ContextMeter::Reported(42)
        );
        assert_eq!(statements(), before);
    });
}
