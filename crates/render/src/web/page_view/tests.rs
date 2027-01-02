use super::*;
use polylogue_model::annotation::values::SlotMode;
use polylogue_model::read::{
    HeaderKind, ReadFooter, ReadHeader, Source, StatementRelation, TimeValue, View as ReadView,
};

fn slot(root: &str, shows: SlotContent) -> ReadItem {
    ReadItem {
        source: Source::record(format!("annotation:{root}")),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: format!("annotation:{root}"),
                revision: None,
                parent: None,
                position: "V".into(),
                mode: SlotMode::Current,
                form: None,
                caption: None,
                x: None,
                y: None,
                w: None,
                h: None,
                author: Author::Operator,
                shows,
            }),
        },
    }
}

fn cited(message: &str, state: TargetState, at: Option<i64>) -> Citation {
    Citation {
        reference: format!("message:codex:{message}"),
        state,
        quote: Some(format!("<b>{message}</b> said so")),
        now: (state == TargetState::Changed).then(|| "it reads otherwise".into()),
        cited_under: None,
        read_under: None,
        reason: None,
        place: Some(Box::new(CapturedPlace {
            author: ValueState::known("model".into()),
            session: "session:codex:synthetic".into(),
            time: TimeValue {
                at: at.map(|hours| Timestamp::from_unix_seconds(hours * 3600).unwrap()),
                ..TimeValue::unknown()
            },
        })),
    }
}

fn text(root: &str, words: &str, review: Option<PageReview>, citations: Vec<Citation>) -> ReadItem {
    slot(
        root,
        SlotContent::Text {
            annotation: format!("annotation:{root}@{root}"),
            annotation_kind: "finding".into(),
            author: Author::Agent(None),
            text: words.into(),
            review,
            accepted: None,
            citations,
            facts: None,
        },
    )
}

fn document(items: Vec<ReadItem>) -> ReadDocument {
    ReadDocument {
        header: ReadHeader {
            target: "page:synthetic".into(),
            view: ReadView::Transcript,
            title: ValueState::known("A <synthetic> page".into()),
            kind: HeaderKind::Record {
                record_type: "page".into(),
            },
            figures: vec![],
            zone: Some("UTC".into()),
            snapshot: None,
            options: None,
        },
        items,
        footer: ReadFooter::default(),
    }
}

fn drawn(items: Vec<ReadItem>, look: &str) -> String {
    let commands = OperationDeclarations::builder("polylogue", Default::default()).finish();
    let address = Address {
        page: "synthetic",
        kept: &[],
        look: Look::parse(look).unwrap(),
        usual: Look::default(),
        chosen: false,
        selected: None,
    };
    body(&document(items), &address, &commands)
        .unwrap()
        .into_string()
}

#[test]
fn a_source_that_no_longer_reads_as_cited_is_shown_with_both_readings() {
    for arrange in ["themes", "timeline", "split"] {
        let html = drawn(
            vec![text(
                "one",
                "It said so.",
                None,
                vec![cited("m1", TargetState::Changed, Some(1))],
            )],
            &format!("arrange={arrange}"),
        );
        assert!(html.contains("&lt;b&gt;m1&lt;/b&gt; said so"), "{html}");
        assert!(html.contains("it reads otherwise"), "{html}");
        assert!(html.contains("≠ source changed"), "{html}");
        assert!(html.contains("1 source no longer reads as cited"), "{html}");
        assert!(html.contains("data-moved"), "{html}");
    }
}

#[test]
fn evidence_without_a_time_stands_with_its_statement_or_apart() {
    let html = drawn(
        vec![
            text(
                "dated",
                "One dated source.",
                None,
                vec![
                    cited("m1", TargetState::Current, Some(1)),
                    cited("m2", TargetState::Current, None),
                ],
            ),
            text(
                "undated",
                "None.",
                None,
                vec![cited("m3", TargetState::Current, None)],
            ),
        ],
        "arrange=timeline",
    );
    let apart = html.find("Without a time").unwrap();
    assert!(html.find("m2&lt;/b&gt;").unwrap() < apart, "{html}");
    assert!(html.find("m3&lt;/b&gt;").unwrap() > apart, "{html}");
}

#[test]
fn days_between_cited_words_are_counted_in_either_order() {
    let items = || {
        vec![
            text(
                "a",
                "First.",
                None,
                vec![cited("m1", TargetState::Current, Some(1))],
            ),
            text(
                "b",
                "Second.",
                None,
                vec![cited("m2", TargetState::Current, Some(24 * 5))],
            ),
            text(
                "c",
                "Third.",
                None,
                vec![cited("m3", TargetState::Current, Some(24 * 6))],
            ),
        ]
    };
    for order in ["oldest", "newest"] {
        let html = drawn(items(), &format!("arrange=timeline order={order}"));
        assert_eq!(html.matches("without cited words").count(), 1, "{html}");
        assert!(html.contains("4 days without cited words"), "{html}");
    }
}

#[test]
fn a_rejected_statement_is_kept_behind_its_judgment() {
    let html = drawn(
        vec![text(
            "no",
            "Refuted words.",
            Some(PageReview::Rejected),
            vec![],
        )],
        "",
    );
    assert!(html.contains("rejected by operator"), "{html}");
    assert!(
        html.contains("<summary>Show the rejected text</summary>"),
        "{html}"
    );
}

#[test]
fn words_first_puts_the_evidence_before_the_statement() {
    for arrange in ["themes", "timeline", "split"] {
        let place = |lead: &str| {
            let html = drawn(
                vec![text(
                    "one",
                    "The conclusion.",
                    None,
                    vec![cited("m1", TargetState::Current, Some(1))],
                )],
                &format!("arrange={arrange} lead={lead} strip=hidden"),
            );
            let conclusion = html.rfind("The conclusion.").unwrap();
            html.find("<blockquote>").unwrap() < conclusion
        };
        assert!(place("evidence"), "{arrange}");
        assert!(!place("statement"), "{arrange}");
    }
}

#[test]
fn relations_link_to_the_notes_they_name() {
    let mut item = text("one", "Not so.", None, vec![]);
    let ItemKind::Slot { slot } = &mut item.kind else {
        unreachable!()
    };
    let SlotContent::Text { facts, .. } = &mut slot.shows else {
        unreachable!()
    };
    *facts = Some(Box::new(StatementFacts {
        relations: vec![StatementRelation {
            role: polylogue_model::annotation::LinkRole::Challenges,
            reference: "annotation:other".into(),
        }],
        ..StatementFacts::default()
    }));
    let html = drawn(vec![item], "");
    assert!(
        html.contains("challenges <a href=\"/a/annotation%3Aother\">"),
        "{html}"
    );
}

#[test]
fn an_empty_page_says_how_to_write_on_it() {
    let html = drawn(vec![], "");
    assert!(
        html.contains("polylogue --corpus CHOOSE page:synthetic note 'TEXT'"),
        "{html}"
    );
    assert!(!html.contains("class=\"strip\""), "{html}");
}

#[test]
fn sessions_with_a_common_beginning_get_names_of_their_own() {
    let from = |message: &str, session: &str| {
        let mut one = cited(message, TargetState::Current, Some(1));
        one.place.as_mut().unwrap().session = format!("session:codex:{session}");
        one
    };
    let near = "01a20000-0004-7000-8000-000000000001";
    let next = "01a20000-0005-7000-8000-000000000002";
    let html = drawn(
        vec![text(
            "one",
            "Two sessions.",
            None,
            vec![from("m1", near), from("m2", next)],
        )],
        "",
    );
    assert!(html.contains(">codex:01a20000-0004…<"), "{html}");
    assert!(html.contains(">codex:01a20000-0005…<"), "{html}");
    let html = drawn(
        vec![text("one", "One session.", None, vec![from("m1", near)])],
        "",
    );
    assert!(html.contains(">codex:01a20000…<"), "{html}");
}
