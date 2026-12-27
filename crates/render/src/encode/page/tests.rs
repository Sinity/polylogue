use super::*;
use crate::encode_document;
use polylogue_model::Author;
use polylogue_model::annotation::values::SlotForm;
use serde_json::json;

fn slot(root: &str, source: &str, author: Author, shows: SlotContent) -> ReadItem {
    ReadItem {
        source: Source::record(source),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: format!("annotation:{root}"),
                revision: Some(format!("{root}@{root}")),
                parent: None,
                position: "V".into(),
                mode: SlotMode::Current,
                form: None,
                caption: None,
                x: None,
                y: None,
                w: None,
                h: None,
                author,
                shows,
            }),
        },
    }
}

fn with(mut item: ReadItem, change: impl FnOnce(&mut SlotItem)) -> ReadItem {
    let ItemKind::Slot { slot } = &mut item.kind else {
        unreachable!()
    };
    change(slot);
    item
}

fn table(unit: &str, rows: Vec<Vec<serde_json::Value>>, more: bool) -> ValueState<SlotTable> {
    ValueState::known(SlotTable {
        unit: unit.into(),
        columns: vec!["id".into(), "title".into()],
        rows: rows
            .into_iter()
            .map(|cells| SlotRow {
                reference: None,
                cells,
            })
            .collect(),
        more,
        notes: vec![],
        incomplete: vec![],
    })
}

fn page() -> ReadDocument {
    let operator = || Author::Operator;
    let items = vec![
        slot(
            "h1",
            "annotation:h1",
            operator(),
            SlotContent::Heading {
                text: "Evidence".into(),
                level: 3,
            },
        ),
        // Page text is the author's Markdown, printed as written.
        slot(
            "s1",
            "annotation:n1",
            operator(),
            SlotContent::Text {
                annotation: "annotation:n1@n2".into(),
                annotation_kind: "finding".into(),
                author: Author::Agent(None),
                review: None,
                accepted: None,
                facts: None,
                text: "It used `>=`.\n\n# A heading the author wrote".into(),
                // A cited source shows how it stands; its words are archived
                // text, escaped like any other.
                citations: vec![
                    Citation {
                        reference: "span:message:codex:m1#c=0-4".into(),
                        state: polylogue_model::annotation::TargetState::Changed,
                        quote: Some("old <b>".into()),
                        now: Some("new\u{1b}".into()),
                        cited_under: Some("codex=3".into()),
                        read_under: Some("codex=4".into()),
                        reason: None,
                        place: None,
                    },
                    Citation {
                        reference: "url:https://example.org/".into(),
                        state: polylogue_model::annotation::TargetState::Outside,
                        quote: None,
                        now: None,
                        cited_under: None,
                        read_under: None,
                        reason: None,
                        place: None,
                    },
                ],
            },
        ),
        // Captured text is quoted escaped, like every archived text.
        with(
            slot(
                "s2",
                "message:codex:m1",
                Author::Agent(None),
                SlotContent::Excerpt {
                    text: "# not a heading\n<b>bold</b> \u{1b}[31m".into(),
                    author: ValueState::known("model".into()),
                    session: Some("session:codex:s".into()),
                    time: TimeValue {
                        at: Some(
                            polylogue_model::Timestamp::parse_rfc3339("2026-10-05T14:04:40Z")
                                .unwrap(),
                        ),
                        evidence: polylogue_model::TimeAccuracy::UNKNOWN,
                    },
                    state: polylogue_model::annotation::TargetState::Changed,
                },
            ),
            |slot| slot.mode = SlotMode::Fixed,
        ),
        with(
            slot(
                "s3",
                "page:plan",
                operator(),
                SlotContent::Card {
                    card: Box::new(Card::Fields {
                        title: "The plan".into(),
                        figures: vec![Figure {
                            name: "slots".into(),
                            value: ValueState::known(json!(2)),
                            unit: None,
                        }],
                    }),
                },
            ),
            |slot| {
                slot.caption = Some("See also".into());
                slot.form = Some(SlotForm::Card);
                slot.x = Some(1.into());
                slot.y = Some(2.into());
                slot.w = Some(3.into());
                slot.h = Some(4.into());
            },
        ),
        slot(
            "s4",
            "annotation:s4",
            operator(),
            SlotContent::Query {
                query: "sessions where origin:codex".into(),
                evaluation: SlotQueryEvaluation::Live {
                    here: ValueState::NotApplicable,
                    query_id: None,
                },
                open: Box::new(ReadyCall {
                    request: command_surface::RunnableRequest::new(
                        "rows",
                        json!({"selection": "sessions where origin:codex"}),
                        "preview",
                    ),
                }),
                table: table(
                    "sessions",
                    vec![
                        vec![json!("codex:s"), json!("a|b\nc")],
                        vec![json!(null), json!(3)],
                    ],
                    true,
                ),
            },
        ),
        slot(
            "s5",
            "annotation:s5",
            operator(),
            SlotContent::Query {
                query: "sessions where nope:1".into(),
                evaluation: SlotQueryEvaluation::Live {
                    here: ValueState::NotApplicable,
                    query_id: None,
                },
                open: Box::new(ReadyCall {
                    request: command_surface::RunnableRequest::new(
                        "rows",
                        json!({"selection": "sessions where nope:1"}),
                        "preview",
                    ),
                }),
                table: ValueState::Error {
                    reason: "unknown field nope".into(),
                },
            },
        ),
        slot(
            "s6",
            "annotation:s6",
            operator(),
            SlotContent::Query {
                query: "messages where role:system".into(),
                evaluation: SlotQueryEvaluation::Live {
                    here: ValueState::NotApplicable,
                    query_id: None,
                },
                open: Box::new(ReadyCall {
                    request: command_surface::RunnableRequest::new(
                        "rows",
                        json!({"selection": "messages where role:system"}),
                        "preview",
                    ),
                }),
                table: table("messages", vec![], false),
            },
        ),
        slot(
            "s7",
            "page:not-yet",
            operator(),
            SlotContent::Absent {
                state: polylogue_model::annotation::TargetState::Waiting,
                reason: None,
            },
        ),
        slot(
            "s8",
            "span:message:codex:m1#c=900-950",
            operator(),
            SlotContent::Absent {
                state: polylogue_model::annotation::TargetState::Missing,
                reason: Some("the span ends after its text".into()),
            },
        ),
    ];
    ReadDocument {
        header: ReadHeader {
            target: "page:flaky-ci".into(),
            view: View::Transcript,
            title: ValueState::known("Flaky CI".into()),
            kind: HeaderKind::Record {
                record_type: "page".into(),
            },
            figures: vec![],
            zone: None,
            snapshot: None,
            options: None,
        },
        footer: ReadFooter::default(),
        items,
    }
}

fn encoded(format: Format) -> String {
    let mut out = Vec::new();
    encode_document(&page(), format, EncodeOptions::default(), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

/// What follows the excerpt is the same in both formats.
const REST: &str = "\
— model, session:codex:s, 2026-10-05 14:04 +00:00 · message:codex:m1 · ≠ source changed
slot annotation:s2 · placed by agent · fixed

See also
The plan
slots: 2
shows page:plan
slot annotation:s3 · placed by operator · as card · board x=1 y=2 w=3 h=4

Live query: sessions where origin:codex
| id | title |
| --- | --- |
| codex:s | a\\|b c |
|  | 3 |
The preview leaves out more rows.
slot annotation:s4 · placed by operator

Live query: sessions where nope:1
Preview unavailable: unknown field nope
slot annotation:s5 · placed by operator

Live query: messages where role:system
No rows.
slot annotation:s6 · placed by operator

page:not-yet · ? waiting: not stored yet
slot annotation:s7 · placed by operator

span:message:codex:m1#c=900-950 · ✗ not shown: the span ends after its text
slot annotation:s8 · placed by operator

";

#[test]
fn a_page_in_markdown_is_its_working_copy() {
    use polylogue_model::markdown::{BlockBody, parse_working_copy};
    let printed = encoded(Format::Markdown);
    let copy = parse_working_copy(&printed).unwrap();
    assert_eq!(copy.title, "Flaky CI");
    let bodies: Vec<_> = copy.blocks.iter().map(|block| &block.body).collect();
    assert_eq!(bodies.len(), 9, "{printed}");
    assert_eq!(copy.blocks[0].slot.as_deref(), Some("h1@h1"));
    assert_eq!(
        bodies[0],
        &BlockBody::Heading {
            level: 3,
            text: "Evidence".into()
        }
    );
    // Authored text as written, with the exact revision check-in expects.
    let BlockBody::Text {
        annotation, text, ..
    } = bodies[1]
    else {
        panic!("{printed}")
    };
    assert_eq!(annotation, "annotation:n1@n2");
    assert_eq!(text, "It used `>=`.\n\n# A heading the author wrote");
    // Captured text is a generated region, escaped like every archived text.
    let BlockBody::Generated { label, text } = bodies[2] else {
        panic!("{printed}")
    };
    assert_eq!(label, "excerpt");
    assert!(text.starts_with("> \\# not a heading"), "{text}");
    assert!(
        bodies[3..]
            .iter()
            .all(|body| matches!(body, BlockBody::Generated { .. }))
    );
}

#[test]
fn a_page_reads_on_a_terminal_with_controls_shown_as_text() {
    assert_eq!(
        encoded(Format::Terminal),
        format!(
            "\
Flaky CI
page:flaky-ci · transcript

### Evidence
slot annotation:h1 · placed by operator

It used `>=`.

# A heading the author wrote
— finding by agent · annotation:n1@n2
[1] span:message:codex:m1#c=0-4 · ≠ source changed
  cited: old <b>
  now: new\\x1b
  re-parsed: cited under codex=3, read under codex=4
[2] url:https://example.org/ · ○ outside, not checked
slot annotation:s1 · placed by operator

> # not a heading
> <b>bold</b> \\x1b[31m
{REST}"
        )
    );
}

#[test]
fn a_page_in_html_keeps_archived_markup_inert() {
    let html = encoded(Format::Html);
    let slots: Vec<&str> = html.split("<div class=\"page-slot\"").skip(1).collect();
    assert_eq!(slots.len(), 9);
    assert_eq!(
        slots[0].split("</div>").next().unwrap(),
        " data-slot=\"annotation:h1\" data-position=\"V\"><h3>Evidence</h3><p class=\"slot-reference\"><code>annotation:h1</code></p>"
    );
    assert_eq!(
        slots[2].split("</div>").next().unwrap(),
        " data-slot=\"annotation:s2\" data-position=\"V\"><blockquote><pre class=\"archived-text\"># not a heading\n&lt;b&gt;bold&lt;/b&gt; \\x1b[31m</pre></blockquote><p class=\"source\">— model, session:codex:s, 2026-10-05 14:04 +00:00 · message:codex:m1 · ≠ source changed</p><p class=\"slot-reference\"><code>annotation:s2</code></p>"
    );
    assert_eq!(
        slots[4].split("</div>").next().unwrap(),
        " data-slot=\"annotation:s4\" data-position=\"V\"><p class=\"query\">Live query <code>sessions where origin:codex</code></p><table><thead><tr><th>id</th><th>title</th></tr></thead><tbody><tr><td>codex:s</td><td>a|b c</td></tr><tr><td></td><td>3</td></tr></tbody></table><p class=\"omission\">The preview leaves out more rows.</p><p class=\"slot-reference\"><code>annotation:s4</code></p>"
    );
}
