use super::*;
use crate::fixture::writer::message as source_message;
use polylogue_model::{Block, Role, Timestamp};

#[test]
fn explicit_content_preference_reads_only_possible_winners_and_keeps_other_groups() {
    let mut capture = source_message(
        "shared",
        "session",
        Role::Assistant,
        0,
        vec![Block::Text {
            text: "capture".into(),
        }],
    );
    capture.at = None;
    capture.model = Some("captured-model".into());
    let live = source_message(
        "shared",
        "session",
        Role::Assistant,
        30,
        vec![Block::Text {
            text: "live".into(),
        }],
    );
    let empty = source_message("shared", "session", Role::Assistant, 20, vec![]);
    let parses = [
        ComposeMessageParse {
            input: "capture",
            route: Route::Capture,
            main: true,
            completion: FinishState::Finished,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &capture,
        },
        ComposeMessageParse {
            input: "live",
            route: Route::Live,
            main: true,
            completion: FinishState::Finished,
            hash: &[1; 32],
            blocks: Some(&[11; 32]),
            has_content: true,
            message: &live,
        },
        ComposeMessageParse {
            input: "sparse",
            route: Route::Live,
            main: false,
            completion: FinishState::InProgress,
            hash: &[2; 32],
            blocks: None,
            has_content: false,
            message: &empty,
        },
    ];
    let fields = [&capture, &live, &empty].map(|message| {
        let mut header = message.clone();
        header.blocks.clear();
        header
    });
    let headers: [_; 3] = std::array::from_fn(|n| ComposeMessageParse {
        message: &fields[n],
        ..parses[n]
    });
    // Explicit content outranks even an empty content group. Without any
    // explicit source, populated/main/live wins. The other groups come only
    // from a parse of the same blocks or of none: the capture's model is
    // shown only with the capture's text, and the blockless parse's time
    // goes with any content that has none of its own.
    let winners = [1, 0, 1, 1, 2, 0, 1, 1];
    for (mask, expected) in winners.into_iter().enumerate() {
        let mut inspected = Vec::new();
        let result = message(&parses, |n| {
            inspected.push(n);
            Ok(mask & (1 << n) != 0)
        })
        .unwrap()
        .unwrap();
        assert_eq!(result.main, expected);
        assert_eq!(result.message.blocks, parses[expected].message.blocks);
        assert_eq!(
            result.message.model.as_deref(),
            (expected == 0).then_some("captured-model")
        );
        assert_eq!(
            result.message.at,
            Timestamp::from_unix_ms(if expected == 1 { 30 } else { 20 })
        );
        let from_headers = message(&headers, |n| Ok(mask & (1 << n) != 0))
            .unwrap()
            .unwrap();
        assert_eq!(from_headers.main, result.main);
        assert_eq!(from_headers.groups, result.groups);
        let expected_reads = if mask & 2 != 0 {
            vec![1]
        } else if mask & 1 != 0 {
            vec![1, 0]
        } else {
            vec![1, 0, 2]
        };
        assert_eq!(inspected, expected_reads);
    }
}

#[test]
fn a_needed_source_fact_refuses_and_a_losing_source_is_not_read() {
    let body = crate::fixture::writer::message(
        "same",
        "session",
        Role::Assistant,
        1,
        vec![Block::Text {
            text: "same".into(),
        }],
    );
    let parses = [
        ComposeMessageParse {
            input: "first",
            route: Route::Live,
            main: true,
            completion: FinishState::Finished,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &body,
        },
        ComposeMessageParse {
            input: "second",
            route: Route::Live,
            main: true,
            completion: FinishState::Finished,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &body,
        },
    ];
    let result = message(&parses, |n| {
        if n == 0 {
            Ok(true)
        } else {
            Err(crate::StoreError::Invalid("unneeded fact".into()))
        }
    })
    .unwrap()
    .unwrap();
    assert_eq!(result.main, 0);
    assert!(matches!(
        message(&parses, |_| Err(crate::StoreError::Invalid(
            "needed fact".into()
        ))),
        Err(crate::StoreError::Invalid(reason)) if reason == "needed fact"
    ));
    assert!(message(&[], |_| unreachable!()).unwrap().is_none());
    assert_eq!(
        message(std::slice::from_ref(&parses[0]), |_| unreachable!())
            .unwrap()
            .unwrap()
            .main,
        0
    );
}
