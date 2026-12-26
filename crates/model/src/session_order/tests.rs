use super::*;
use proptest::prelude::*;

type Placed = (Option<i64>, String, i64, i64);

fn placed() -> impl Strategy<Value = Placed> {
    (
        proptest::option::of(prop_oneof![0i64..4, proptest::num::i64::ANY]),
        "[a-c]{0,2}",
        -2i64..3,
        -2i64..3,
    )
}

fn order((time, input, sequence, position): &Placed) -> Vec<u8> {
    message_order(*time, input, *sequence, *position)
}

proptest! {
    /// Two messages' orders compare as (order time, the input's digest,
    /// sequence, record position), with an unknown time first.
    #[test]
    fn message_orders_sort_as_their_fields(a in placed(), b in placed()) {
        let fields = |(time, input, sequence, position): &Placed| {
            let digest = blake3::hash(input.as_bytes()).as_bytes()[..16].to_vec();
            (*time, digest, *sequence, *position)
        };
        prop_assert_eq!(order(&a).cmp(&order(&b)), fields(&a).cmp(&fields(&b)));
        prop_assert_eq!(order_time(&order(&a)), a.0);
    }

    /// An event that names a shown message goes after it and before the
    /// next one, whatever its own time.
    #[test]
    fn an_event_goes_right_after_the_message_it_names(
        message in placed(),
        other in placed(),
        at in proptest::option::of(proptest::num::i64::ANY),
        position in -2i64..3,
    ) {
        let (message, other) = (order(&message), order(&other));
        let event = Key::event(&event_order(Some(&message), at, position, 0), "event");
        prop_assert!(Key::message(&message, "message") < event);
        if other > message {
            prop_assert!(event < Key::message(&other, ""));
        }
    }

    /// An event placed by its time goes after each message whose order time
    /// is not later, and before each whose order time is.
    #[test]
    fn a_timed_event_goes_before_the_first_later_message(message in placed(), at in -1i64..5) {
        let event = Key::event(&event_order(None, Some(at), 0, 0), "event");
        let key = Key::message(&order(&message), "message");
        prop_assert_eq!(event < key, message.0.is_some_and(|time| time > at));
        let unplaced = Key::event(&event_order(None, None, 0, 0), "event");
        prop_assert!(key < unplaced && event < unplaced && unplaced < Key::past_every_row());
    }
}

/// A key gives back the order and the ID it was made of.
#[test]
fn a_key_names_its_row() {
    let message = message_order(Some(7), "input", 1, 2);
    let key = Key::message(&message, "m");
    assert_eq!((key.order(), key.message_id()), (&message[..], Some("m")));
    for (anchor, at) in [(Some(&message[..]), Some(9)), (None, Some(9)), (None, None)] {
        let event = event_order(anchor, at, -1, 3);
        let key = Key::event(&event, "e");
        assert_eq!((key.order(), key.id()), (&event[..], "e"));
        assert_eq!(key.message_id(), None);
        assert_eq!(key.is_unplaced(), anchor.is_none() && at.is_none());
    }
    for none in [Key::start(), Key::past_every_row()] {
        assert_eq!((none.message_id(), none.id()), (None, ""));
    }
}
