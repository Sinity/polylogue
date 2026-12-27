//! A large item on a person's pages: cut along its own text, under its line.
use super::*;

const PERSON: [Format; 3] = [Format::Terminal, Format::Markdown, Format::Html];

fn call(input: serde_json::Value, output: &str) -> ReadItem {
    ReadItem {
        source: Source::record("block:test:session:message#1"),
        kind: ItemKind::Call {
            call: Box::new(CallItem {
                orphan: false,
                call_id: Some("c1".into()),
                tool: ValueState::known("Bash".into()),
                target: ValueState::known(input["command"].as_str().unwrap().into()),
                action: Default::default(),
                outcome: ValueState::known("error".into()),
                exit: Some(2),
                duration_ms: ValueState::default(),
                error_line: Some("timed out".into()),
                input: Some(input),
                output: Some(output.into()),
                output_excerpt: None,
                output_file: None,
                result_source: None,
                child: None,
                edit: None,
            }),
        },
    }
}

/// One page of a transcript entry holding `items`.
fn page(
    format: Format,
    items: &[ReadItem],
    direction: ReadDirection,
    start: Option<ItemPlace>,
) -> (ReadPage, pager::Interval) {
    let limits = PageBudget::default().with_tokens(ReadBudget::Default);
    let frame = pager::Frame { format, ..frame() };
    let mut builder = pager::PageBuilder::new(frame, limits, direction, start, framing()).unwrap();
    if matches!(items[0].kind, ItemKind::Slot { .. }) {
        // An authored page's slots are packed one by one.
        let mut order: Vec<usize> = (0..items.len()).collect();
        if direction == ReadDirection::Before {
            order.truncate(start.unwrap().item as usize + 1);
            order.reverse();
        }
        for at in order {
            let item = items[at].clone();
            if builder.push_at(selection(), at as u64, item).unwrap() == pager::PagerPush::Full {
                break;
            }
        }
    } else {
        builder
            .push_entry(selection(), Some(100), items.to_vec())
            .unwrap();
    }
    let (page, interval) = finish(builder);
    assert!(crate::json_bytes(&page).unwrap().len() <= limits.bytes.get());
    (page, interval)
}

/// Every page from the first, and every page back from the last.
fn both_ways(format: Format, items: &[ReadItem]) -> [Vec<ReadPage>; 2] {
    let (first, mut interval) = page(format, items, ReadDirection::After, None);
    let mut forward = vec![first];
    while let Some(more) = interval.more {
        assert!(forward.len() < 100, "the reading ends");
        let next = page(format, items, ReadDirection::After, Some(more));
        interval = next.1;
        forward.push(next.0);
    }
    let mut backward = vec![forward.last().unwrap().clone()];
    let mut from = interval.first.unwrap();
    while from.item != 0 || from.character != 0 {
        assert!(backward.len() < 100, "the reading ends");
        let previous = page(format, items, ReadDirection::Before, Some(from));
        from = previous.1.first.unwrap();
        backward.push(previous.0);
    }
    backward.reverse();
    [forward, backward]
}

/// The pieces of the one cut item on `pages`, joined without a gap.
fn joined(pages: &[ReadPage]) -> String {
    let mut text = String::new();
    let mut at = 0;
    for item in pages.iter().flat_map(|page| &page.document.items) {
        if let ItemKind::TextPiece {
            text: piece,
            position,
            until,
            ..
        } = &item.kind
        {
            assert_eq!(position.character, at, "a gap or a repetition");
            at = *until;
            text.push_str(piece);
        }
    }
    text
}

#[test]
fn a_long_tool_result_reads_the_same_forwards_and_backwards_under_its_call_line() {
    // Quotes, backslashes and a fence marker: what an encoding would escape
    // and what Markdown would act on.
    let output: String = (0..2_000)
        .map(|n| format!("row {n:05}: \"λ\\n\" ```\n"))
        .collect();
    let items = [
        text("before"),
        call(json!({"command": "make check"}), &output),
        text("after"),
    ];
    let whole = format!("{{\n  \"command\": \"make check\"\n}}\n{output}");
    for format in PERSON {
        for pages in both_ways(format, &items) {
            assert!(pages.len() > 3, "{format:?}: {} pages", pages.len());
            assert_eq!(joined(&pages), whole, "{format:?}");
            let shown: Vec<String> = pages
                .iter()
                .map(|page| encode(&page.document, format))
                .collect();
            for n in 0..2_000 {
                let row = format!("row {n:05}: ");
                let count: usize = shown.iter().map(|page| page.matches(&row).count()).sum();
                assert_eq!(count, 1, "{format:?}: {row}");
            }
            for page in &shown {
                assert_eq!(page.matches("▸ Bash").count(), 1, "{format:?}: {page}");
                assert!(!page.contains("\\\\n"), "{format:?}: an encoding is shown");
            }
            // What the call shows besides its text stands above its start only.
            let errors: Vec<usize> = shown
                .iter()
                .map(|page| page.matches("timed out").count())
                .collect();
            assert_eq!(errors[0], 1, "{format:?}");
            assert!(
                errors[1..].iter().all(|n| *n == 0),
                "{format:?}: {errors:?}"
            );
        }
    }
    // A JSON reader joins the exact item back.
    let [pages, _] = both_ways(Format::Json, &items);
    let encoding: String = pages
        .iter()
        .flat_map(|page| &page.document.items)
        .filter_map(|item| match &item.kind {
            ItemKind::Fragment { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        serde_json::from_str::<ReadItem>(&encoding).unwrap(),
        items[1]
    );
}

#[test]
fn a_page_in_the_middle_of_a_tool_result_shows_the_call_and_the_output() {
    let mut item = call(json!({"command": "make check"}), "");
    let ItemKind::Call { call } = &mut item.kind else {
        unreachable!()
    };
    (call.input, call.output, call.error_line) = (None, None, None);
    let piece = ReadItem {
        source: item.source,
        kind: ItemKind::TextPiece {
            text: "second <line>\n".into(),
            position: ItemPlace {
                selection: selection(),
                item: 1,
                character: 11,
                item_hash: polylogue_model::BlobHash::of(b"whole"),
            },
            until: 25,
            total: 35,
            opens_inside: None,
            heading: Some(Box::new(item.kind)),
        },
    };
    let before = "… 11 characters of this text came before";
    let after = "… 10 more characters of this text follow";
    assert_prose(
        &document(vec![piece]),
        &format!(
            "▸ Bash  make check  error  exit 2\n{before}\nsecond <line>\n\n{after} (characters 11..25 of 35 shown)\n"
        ),
        &format!(
            "▸ Bash  make check  error  exit 2\n{before}\n```\nsecond <line>\n```\n\n{after} (characters 11..25 of 35 shown)\n"
        ),
        &format!(
            concat!(
                "<section class=\"read-item\" data-row=\"\" tabindex=\"-1\" data-reference=\"block:test:session:message#1\">",
                "<p class=\"tool-call\">▸ Bash  <code>make check</code>  <span class=\"value-state\" data-state=\"known\">error</span>  exit 2</p>",
                "<p class=\"fragment-position\">{}</p><pre class=\"archived-text\">second &lt;line&gt;\n</pre>",
                "<p class=\"fragment-position\">{}</p></section>"
            ),
            before, after
        ),
    );
}

#[test]
fn thinking_and_stored_records_are_cut_along_their_text_too() {
    let long: String = (0..3_000).map(|n| format!("step {n}\n")).collect();
    let item = |kind| ReadItem {
        source: Source::record("block:test:session:message#1"),
        kind,
    };
    let thinking = |content| ItemKind::Thinking {
        words: ValueState::known(6_000),
        content,
    };
    let data = json!({"kept": "λ\"".repeat(9_000)});
    for (kind, whole, line) in [
        (
            thinking(ThinkingContent::Text { text: long.clone() }),
            long.clone(),
            "thinking (",
        ),
        (
            thinking(ThinkingContent::Summary { text: long.clone() }),
            long.clone(),
            "thinking summary (",
        ),
        (
            ItemKind::Other {
                type_name: "native record".into(),
                data: data.clone(),
            },
            serde_json::to_string_pretty(&data).unwrap(),
            "native record",
        ),
    ] {
        let items = [item(kind)];
        for format in PERSON {
            for pages in both_ways(format, &items) {
                assert!(pages.len() > 1, "{line}");
                assert_eq!(joined(&pages), whole, "{line} as {format:?}");
                for page in &pages {
                    let shown = encode(&page.document, format);
                    assert_eq!(shown.matches(line).count(), 1, "{format:?}: {shown}");
                }
            }
        }
    }
}

/// A call whose input holds the script its target repeats fits a page by its
/// text, so nothing of it is left for another.
#[test]
fn a_call_that_repeats_its_script_is_not_cut_when_the_text_fits() {
    let script = "echo synthetic\n".repeat(700);
    let items = [call(json!({"command": script}), "done")];
    let (page, interval) = page(Format::Terminal, &items, ReadDirection::After, None);
    assert!(interval.more.is_none());
    let shown = encode(&page.document, Format::Terminal);
    assert!(shown.contains("▸ Bash  echo synthetic"), "{shown}");
    assert!(shown.ends_with("done\n"), "{shown}");
    assert!(!shown.contains("of this text"), "{shown}");
}

/// Without a text to cut along, an item goes whole to the next page when it
/// fits there, and else its place is taken by the line that names the JSON
/// format.
#[test]
fn an_item_without_a_text_waits_for_a_page_of_its_own() {
    let comparison = |characters| ReadItem {
        source: Source::record("block:test:session:message#1"),
        kind: ItemKind::Comparison {
            prompt: None,
            columns: vec![ComparedAnswer {
                label: "one".into(),
                answer: Some("a".repeat(characters)),
            }],
        },
    };
    let items = [text(&"b".repeat(9_000)), comparison(15_000)];
    let (first, interval) = page(Format::Terminal, &items, ReadDirection::After, None);
    assert_eq!(first.document.items, items[..1]);
    let (second, interval) = page(
        Format::Terminal,
        &items,
        ReadDirection::After,
        interval.more,
    );
    assert_eq!(second.document.items, items[1..]);
    assert!(interval.more.is_none());

    let (large, interval) = page(
        Format::Terminal,
        &[comparison(60_000)],
        ReadDirection::After,
        None,
    );
    let until = interval.more.unwrap().character;
    let ItemKind::Fragment { total, .. } = large.document.items[0].kind else {
        panic!("{:?}", large.document.items)
    };
    let line = format!(
        "Part of an item too large for one page: characters 0..{until} of its {total}; the json format gives it exactly"
    );
    assert_prose(
        &document(large.document.items),
        &format!("{line}\n"),
        &format!("{line}\n"),
        &format!(
            "<section class=\"read-item\" data-row=\"\" tabindex=\"-1\" data-reference=\"{}\"><p class=\"fragment-position\">{line}</p></section>",
            framing().source().reference
        ),
    );
}

fn slot(root: &str, shows: SlotContent) -> ReadItem {
    ReadItem {
        source: Source::record(format!("annotation:{root}")),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: format!("annotation:slot-{root}"),
                revision: Some(format!("slot-{root}@one")),
                parent: None,
                position: "V".into(),
                mode: polylogue_model::annotation::values::SlotMode::Current,
                form: None,
                caption: None,
                x: None,
                y: None,
                w: None,
                h: None,
                author: polylogue_model::Author::Operator,
                shows,
            }),
        },
    }
}

fn note(root: &str, text: &str) -> ReadItem {
    slot(
        root,
        SlotContent::Text {
            annotation: format!("annotation:{root}@one"),
            annotation_kind: "note".into(),
            author: polylogue_model::Author::Operator,
            text: text.into(),
            review: None,
            accepted: None,
            citations: vec![],
            facts: None,
        },
    )
}

/// A long note, a proposal that replaces it, and a long excerpt.
fn long_slots() -> (String, Vec<(ReadItem, String)>) {
    let long: String = (0..1_000)
        .map(|n| format!("row {n:05} of a synthetic note.\n"))
        .collect();
    let mut proposal = note("proposal", &long);
    let ItemKind::Slot { slot: changed } = &mut proposal.kind else {
        unreachable!()
    };
    let SlotContent::Text {
        review, accepted, ..
    } = &mut changed.shows
    else {
        unreachable!()
    };
    *review = Some(PageReview::Proposed);
    *accepted = Some(Box::new(AcceptedText {
        annotation: "annotation:proposal@zero".into(),
        author: polylogue_model::Author::Operator,
        text: "earlier".into(),
        citations: vec![],
    }));
    let excerpt = slot(
        "excerpt",
        SlotContent::Excerpt {
            text: long.clone(),
            author: ValueState::known("model".into()),
            session: None,
            time: TimeValue::unknown(),
            state: polylogue_model::annotation::TargetState::Current,
        },
    );
    let slots = vec![
        (note("long", &long), long.clone()),
        (proposal, format!("[-earlier-]{{+{}+}}\n", long.trim_end())),
        (excerpt, long.clone()),
    ];
    (long, slots)
}

#[test]
fn a_long_slot_shows_every_line_once_forwards_and_backwards() {
    let (long, slots) = long_slots();
    for (item, whole) in slots {
        let name = item.source.reference.clone();
        let items = [note("before", "Opening."), item, note("after", "Closing.")];
        for format in [Format::Terminal, Format::Html] {
            for pages in both_ways(format, &items) {
                assert!(pages.len() > 2, "{name} as {format:?}");
                assert_eq!(joined(&pages), whole, "{name} as {format:?}");
                let shown: Vec<String> = pages
                    .iter()
                    .map(|page| encode(&page.document, format))
                    .collect();
                for line in long.lines().chain(["Opening.", "Closing."]) {
                    let count: usize = shown.iter().map(|page| page.matches(line).count()).sum();
                    assert_eq!(count, 1, "{name} as {format:?}: {line}");
                }
                // Each piece stands under the slot it is a part of.
                for page in &pages {
                    let cut = page
                        .document
                        .items
                        .iter()
                        .any(|item| matches!(item.kind, ItemKind::TextPiece { .. }));
                    let shown = encode(&page.document, format);
                    assert!(
                        !cut || shown.contains(&name.replace(':', ":slot-")),
                        "{shown}"
                    );
                }
            }
        }
    }
}

/// A page read as Markdown is the file that check-in reads: a slot is in it
/// whole, or as a generated region that check-in ignores.
#[test]
fn a_working_copy_never_holds_a_part_of_a_slot() {
    use polylogue_model::markdown::{BlockBody, parse_working_copy};
    let (_, slots) = long_slots();
    for (item, _) in slots {
        let items = [note("before", "Opening."), item, note("after", "Closing.")];
        for pages in both_ways(Format::Markdown, &items) {
            let mut blocks = Vec::new();
            for mut page in pages {
                page.document.header.kind = HeaderKind::Record {
                    record_type: "page".into(),
                };
                let copy = encode(&page.document, Format::Markdown);
                blocks.extend(parse_working_copy(&copy).unwrap().blocks);
            }
            let [before, long, after] = blocks.as_slice() else {
                panic!("{blocks:?}")
            };
            for (block, expected) in [(before, "Opening."), (after, "Closing.")] {
                assert!(
                    matches!(&block.body, BlockBody::Text { text, .. } if text.trim() == expected),
                    "{block:?}"
                );
            }
            assert!(long.slot.is_some(), "the slot keeps its place");
            assert!(
                matches!(&long.body, BlockBody::Generated { text, .. }
                    if text.contains("the json format gives it exactly") && !text.contains("row ")),
                "{long:?}"
            );
        }
    }
    // Over the token budget but not the page, a slot is there whole.
    let items = [note("whole", &"kept line\n".repeat(1_700))];
    let (page, interval) = page(Format::Markdown, &items, ReadDirection::After, None);
    assert_eq!(page.document.items, items);
    assert!(interval.more.is_none());
}
