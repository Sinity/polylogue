use super::*;
use DeliveryOutcome::*;

#[test]
fn delivery_states_are_prepared_then_the_deciding_outcomes_by_precedence() {
    let mut deciding: Vec<_> = DeliveryOutcome::ALL
        .iter()
        .filter_map(|outcome| Some((outcome.precedence()?, outcome.as_str())))
        .collect();
    deciding.sort();
    let names: Vec<&str> = std::iter::once("prepared")
        .chain(deciding.into_iter().map(|(_, name)| name))
        .collect();
    assert_eq!(names, DELIVERY_STATES);
}

fn state(outcomes: impl IntoIterator<Item = DeliveryOutcome>) -> Option<DeliveryOutcome> {
    let events = outcomes
        .into_iter()
        .enumerate()
        .map(|(at, outcome)| crate::authored::DeliveryEvent {
            request: format!("request-{at}"),
            at: crate::Timestamp::from_unix_ms(0).unwrap(),
            facts: crate::authored::DeliveryFacts::new(outcome, None, "receipt"),
        })
        .collect::<Vec<_>>();
    deciding_event(&events).map(|event| event.facts.outcome)
}

#[test]
fn the_state_is_the_furthest_stage_of_the_hand_over_in_any_order() {
    assert_eq!(state([]), None);
    assert_eq!(state([Used]), None);
    // A claim's `unknown`, then the hook's receipt, in either order.
    assert_eq!(state([Unknown, Delivered]), Some(Delivered));
    assert_eq!(state([Delivered, Unknown]), Some(Delivered));
    // A claimed message the hook could not write.
    assert_eq!(state([Unknown, NotSent]), Some(NotSent));
    // A hook's receipt, then the reference seen in the recipient's own
    // transcript.
    assert_eq!(state([InConversation, Delivered]), Some(InConversation));
    assert_eq!(state([Unknown, InConversation]), Some(InConversation));
    // A delivered headless run that then exited unsuccessfully.
    assert_eq!(state([Failed, Delivered]), Some(Failed));
    // A use record does not change whether the hand-over succeeded.
    assert_eq!(state([Unknown, Used]), Some(Unknown));
    assert_eq!(state([Used, NotSent]), Some(NotSent));
}
