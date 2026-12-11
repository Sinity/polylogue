use super::*;
use crate::annotation::AnnotationFact;
use crate::annotation::values::{Heading, SlotMode};
use crate::{Author, authorship::Channel};

fn slot(root: &str, position: &str, parent: Option<&str>, heading: Option<&str>) -> PlacedSlot {
    let heading = heading.map(|text| Heading {
        text: text.into(),
        level: 2,
    });
    let value = Slot {
        parent: parent.map(slot_reference),
        position: OrderKey::parse(position).unwrap(),
        mode: SlotMode::Current,
        form: None,
        heading: None,
        query: None,
        caption: None,
        x: None,
        y: None,
        w: None,
        h: None,
    };
    let body = heading.as_ref().map_or(SlotBody::Empty, SlotBody::Heading);
    let statement = slot_statement("page-root", value, body);
    PlacedSlot::new(Annotation {
        fact: AnnotationFact {
            id: root.into(),
            root: root.into(),
            kind: statement.kind,
            key: None,
            value: statement.value,
            author: Author::Operator,
            via: Channel::Cli,
            machine: "host".into(),
            created_at: None,
            valid_until: None,
            links: Vec::new(),
        },
        commit_number: 1,
    })
    .unwrap()
}

fn roots(slots: &[PlacedSlot]) -> Vec<&str> {
    slots.iter().map(PlacedSlot::root).collect()
}

#[test]
fn slots_read_by_position_with_each_heading_followed_by_what_sits_under_it() {
    let order = reading_order(vec![
        slot("under-b-2", "V", Some("b"), None),
        slot("b", "k", None, Some("Second")),
        slot("top", "2", None, None),
        slot("nested", "9", Some("a"), Some("Nested")),
        slot("under-nested", "V", Some("nested"), None),
        slot("a", "V", None, Some("First")),
        slot("under-a", "5", Some("a"), None),
        slot("under-b-1", "V", Some("b"), None),
    ]);
    assert_eq!(
        roots(&order),
        [
            "top",
            "a",
            "under-a",
            "nested",
            "under-nested",
            "b",
            "under-b-1",
            "under-b-2"
        ]
    );
}

#[test]
fn a_slot_under_a_withdrawn_heading_or_in_a_parent_cycle_still_reads() {
    let order = reading_order(vec![
        slot("orphan", "5", Some("withdrawn-heading"), None),
        slot("first", "2", None, None),
        slot("loop-a", "8", Some("loop-b"), Some("A")),
        slot("loop-b", "9", Some("loop-a"), Some("B")),
        slot("self", "A", Some("self"), None),
    ]);
    assert_eq!(
        roots(&order),
        ["first", "orphan", "self", "loop-a", "loop-b"]
    );
}

#[test]
fn a_new_slot_goes_after_the_last_under_its_heading_and_writers_differ() {
    let slots = [
        slot("heading", "V", None, Some("Findings")),
        slot("one", "V", Some("heading"), None),
        slot("two", "k", Some("heading"), None),
    ];
    let first = position_at_end(&slots, Some("heading"), None, order_suffix("request-a"));
    let second = position_at_end(&slots, Some("heading"), None, order_suffix("request-b"));
    let last = OrderKey::parse("k").unwrap();
    assert!(first > last && second > last);
    assert_ne!(first, second);
    assert!(position_at_end(&slots, Some("heading"), Some(&first), 7) > first);
    // The top of the page is its own list.
    assert!(position_at_end(&slots, None, None, 7) > OrderKey::parse("V").unwrap());
    assert_eq!(
        roots(
            &headings_titled(&slots, "FINDINGS")
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
        ),
        ["heading"]
    );
}

#[test]
fn page_names_are_lowercase_words_joined_by_hyphens_and_grouped_by_slashes() {
    use crate::annotation::values::valid_page_name;
    for name in [
        "flaky-ci",
        "morrow/architecture",
        "template/investigation",
        "a1",
    ] {
        assert!(valid_page_name(name), "{name}");
    }
    for name in [
        "", "Flaky", "a--b", "-a", "a/", "/a", "a b", "a_b", "page:x",
    ] {
        assert!(!valid_page_name(name), "{name}");
    }
}
