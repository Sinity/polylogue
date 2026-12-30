use super::*;

/// A message sent at a minute.
fn sent(minute: i64, text: &str) -> Sent {
    Sent {
        pk: 0,
        at: Some(minute * 60_000),
        launched: false,
        text: text.into(),
        turn: None,
    }
}

fn launched(minute: i64, text: &str) -> Sent {
    Sent {
        launched: true,
        ..sent(minute, text)
    }
}

fn got(minute: i64, text: &str) -> Prompt {
    Prompt {
        pk: 0,
        at: Some(minute * 60_000),
        text: text.into(),
    }
}

/// The place of the prompt each message is, and whether it is all of it.
fn found(sent: &[Sent], prompts: &[Prompt]) -> Vec<Option<(usize, bool)>> {
    held(sent, prompts)
        .into_iter()
        .map(|held| held.map(|(prompt, why)| (prompt, why == HELD)))
        .collect()
}

#[test]
fn messages_sent_alike_are_the_equal_prompts_in_their_order() {
    let two = [sent(0, "Continue."), sent(1, "Continue.")];
    let late = [got(30, "Continue."), got(31, "Continue.")];
    assert_eq!(found(&two, &late), [Some((0, true)), Some((1, true))]);
}

#[test]
fn of_messages_sent_alike_the_one_without_a_prompt_after_it_is_left() {
    let two = [sent(0, "Continue."), sent(60, "Continue.")];
    let first = [got(0, "Continue.")];
    assert_eq!(found(&two, &first), [Some((0, true)), None]);
    let second = [got(60, "Continue.")];
    assert_eq!(found(&two, &second), [None, Some((0, true))]);
}

#[test]
fn a_prompt_the_session_got_in_another_way_is_no_message_sent_before_it() {
    let prompts = [got(0, "Continue."), got(90, "Continue.")];
    assert_eq!(found(&[sent(0, "Continue.")], &prompts), [Some((0, true))]);
}

#[test]
fn a_message_is_no_prompt_from_before_it_was_sent() {
    let prompts = [got(10, "Continue."), got(11, "Continue, please.")];
    // Two clocks can differ a little.
    assert_eq!(
        found(&[sent(12, "Continue.")], &prompts[..1]),
        [Some((0, true))]
    );
    assert_eq!(found(&[sent(14, "Continue.")], &prompts), [None]);
    assert_eq!(found(&[sent(14, "Continue")], &prompts), [None]);
}

#[test]
fn what_launched_the_session_is_its_first_prompt_whenever_the_receipt_was_found() {
    let prompts = [got(0, "Start."), got(20, "Start.")];
    let messages = [sent(20, "Start."), launched(50, "Start.")];
    assert_eq!(
        found(&messages, &prompts),
        [Some((1, true)), Some((0, true))]
    );
    // A copy can lack the beginning.
    assert_eq!(
        found(&messages, &[got(5, "Go on."), got(20, "Start.")]),
        [Some((1, true)), None]
    );
    assert_eq!(
        found(&messages[1..], &[got(0, "A notice."), got(1, "Start.")]),
        [Some((1, true))]
    );
}

#[test]
fn a_message_within_exactly_one_longer_prompt_is_that_prompt() {
    let longer = || got(1, "A notice.\n\nRun the tests.\n\nThanks.");
    let message = [sent(0, "Run the tests.")];
    assert_eq!(found(&message, &[longer()]), [Some((0, false))]);
    assert_eq!(found(&message, &[longer(), longer()]), [None]);
    // An equal prompt goes first, and a prompt is one message's.
    assert_eq!(
        found(&message, &[longer(), got(2, "Run the tests.")]),
        [Some((1, true))]
    );
    let both = [sent(0, "Run the tests."), sent(1, "Thanks.")];
    assert_eq!(found(&both, &[longer()]), [Some((0, false)), None]);
}

#[test]
fn a_message_that_another_word_only_begins_with_is_not_within_it() {
    assert!(holds("Find out why.", "Find out"));
    assert!(!holds("Find outliers.", "Find out"));
    assert!(!holds("Żółty", "ółty"));
    assert!(holds("(go on)", "go on"));
    assert!(holds("Find outliers, then find out", "find out"));
}

/// Without the link the later message is the one that has the prompt: it
/// was sent within the two minutes the clocks can differ by.
#[test]
fn a_message_whose_turn_is_known_is_a_prompt_of_that_turn_or_none() {
    let prompts = [got(1, "Continue."), got(9, "Please: Continue. Thanks.")];
    let of_turn = |sent: Sent, turn: &[usize]| Sent {
        turn: Some(turn.to_vec()),
        ..sent
    };
    let first = || of_turn(sent(0, "Continue."), &[0]);
    let nowhere = of_turn(sent(2, "Continue."), &[]);
    assert_eq!(held(&[first(), nowhere], &prompts), [Some((0, HELD)), None]);
    let within = of_turn(sent(2, "Continue."), &[1]);
    assert_eq!(
        held(&[first(), within], &prompts),
        [Some((0, HELD)), Some((1, HELD_WITHIN))]
    );
    // What a linked message is, no other message can be.
    let unlinked = sent(2, "Continue.");
    assert_eq!(
        held(&[first(), unlinked], &prompts),
        [Some((0, HELD)), Some((1, HELD_WITHIN))]
    );
    // The receipt can name a turn whose prompt says something else.
    let other = of_turn(sent(0, "Stop."), &[0, 1]);
    assert_eq!(held(&[other], &prompts), [None]);
}

#[test]
fn a_turn_named_by_its_answer_began_with_the_prompt_before_it() {
    let prompt = |pk| Prompt { pk, ..got(0, "") };
    let prompts = [prompt(1), prompt(4), prompt(7)];
    let place = |pk: i64| pk;
    let of = |named: &[i64]| prompts_of(&named.iter().copied().collect(), &prompts, &place);
    assert_eq!(of(&[5, 6]), [1]);
    assert_eq!(of(&[3, 4, 5]), [1]);
    assert_eq!(of(&[0]), [0usize; 0]);
    assert_eq!(of(&[]), [0usize; 0]);
}
