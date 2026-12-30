use super::*;
use crate::{Block, PromptKind, Role, SessionId, Usage};

fn source_message(id: &str, session: &str, role: Role, at: i64, blocks: Vec<Block>) -> Message {
    message_in(
        &format!("claude-code:{session}"),
        &format!("claude-code:{session}-{id}"),
        role,
        at,
        blocks,
    )
}

/// A message of the session `session` (a full session ID, `codex:s`) under
/// the full message ID `id`.
fn message_in(session: &str, id: &str, role: Role, at: i64, blocks: Vec<Block>) -> Message {
    let at = Timestamp::from_unix_ms(at);
    let accuracy = at.map_or(crate::TimeAccuracy::UNKNOWN, |_| {
        crate::TimeAccuracy::intrinsic(crate::Precision::Instant)
    });
    Message {
        at_quality: accuracy.quality,
        at_precision: accuracy.precision,
        at_until: accuracy.until,
        id: MessageId::parse(id).unwrap(),
        session: SessionId::parse(session).unwrap(),
        parent: None,
        role,
        at,
        model: None,
        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
        blocks,
        usage: Usage::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    }
}

#[test]
fn explicit_content_preference_keeps_other_groups() {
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
    let mut parses = [
        StatedMessage {
            input: "capture",
            route: Route::Capture,
            kind: None,
            session: "claude-code:session",
            observed: None,
            completion: FinishState::Finished,
            fullness: None,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &capture,
        },
        StatedMessage {
            input: "live",
            route: Route::Live,
            kind: None,
            session: "claude-code:session",
            observed: None,
            completion: FinishState::Finished,
            fullness: None,
            hash: &[1; 32],
            blocks: Some(&[11; 32]),
            has_content: true,
            message: &live,
        },
        StatedMessage {
            input: "sparse",
            route: Route::Live,
            kind: Some(SessionKind::Compaction),
            session: "claude-code:session",
            observed: None,
            completion: FinishState::InProgress,
            fullness: None,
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
    // Explicit content outranks even an empty content group. Without any
    // explicit source, populated/main/live wins. The other groups come only
    // from a parse of the same blocks or of none: the capture's model is
    // shown only with the capture's text, and the blockless parse's time
    // goes with any content that has none of its own.
    let winners = [1, 0, 1, 1, 2, 0, 1, 1];
    for (mask, expected) in winners.into_iter().enumerate() {
        for (n, claim) in parses.iter_mut().enumerate() {
            claim.kind = match (n, mask & (1 << n) != 0) {
                (2, true) => Some(SessionKind::Sidechain),
                (2, false) => Some(SessionKind::Compaction),
                (_, true) => Some(SessionKind::Main),
                (_, false) => None,
            };
        }
        let headers: [_; 3] = std::array::from_fn(|n| StatedMessage {
            message: &fields[n],
            ..parses[n]
        });
        let result = message::<&str>(
            &parses,
            None,
            |_, _| Ok(false),
            |_| unreachable!("every parse states the shown session"),
            |_, _| Ok(false),
            |_, _| unreachable!(),
        )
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
        let from_headers = message::<&str>(
            &headers,
            None,
            |_, _| Ok(false),
            |_| unreachable!(),
            |_, _| Ok(false),
            |_, _| unreachable!(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(from_headers.main, result.main);
        assert_eq!(from_headers.groups, result.groups);
    }
}

#[test]
fn empty_single_and_tied_claims_keep_source_order() {
    let body = source_message(
        "same",
        "session",
        Role::Assistant,
        1,
        vec![Block::Text {
            text: "same".into(),
        }],
    );
    let parses = [
        StatedMessage {
            input: "first",
            route: Route::Live,
            kind: None,
            session: "claude-code:session",
            observed: None,
            completion: FinishState::Finished,
            fullness: None,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &body,
        },
        StatedMessage {
            input: "second",
            route: Route::Live,
            kind: None,
            session: "claude-code:session",
            observed: None,
            completion: FinishState::Finished,
            fullness: None,
            hash: &[0; 32],
            blocks: Some(&[10; 32]),
            has_content: true,
            message: &body,
        },
    ];
    let result = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(result.main, 0);
    assert!(
        message::<&str>(
            &[],
            None,
            |_, _| Ok(false),
            |_| unreachable!(),
            |_, _| Ok(false),
            |_, _| unreachable!()
        )
        .unwrap()
        .is_none()
    );
    assert_eq!(
        message::<&str>(
            std::slice::from_ref(&parses[0]),
            None,
            |_, _| Ok(false),
            |_| unreachable!(),
            |_, _| Ok(false),
            |_, _| unreachable!()
        )
        .unwrap()
        .unwrap()
        .main,
        0
    );
}

fn parse<'a>(
    input: &'a str,
    route: Route,
    session: &'a str,
    observed: Option<i64>,
    completion: FinishState,
    blocks: Option<&'a [u8]>,
    message: &'a crate::Message,
) -> StatedMessage<'a> {
    StatedMessage {
        input,
        route,
        kind: None,
        session,
        observed,
        completion,
        fullness: None,
        hash: input.as_bytes(),
        blocks,
        has_content: blocks.is_some(),
        message,
    }
}

/// A parent is a fact of the conversation, not of one statement's blocks:
/// another export of the same session lends it whatever its blocks (an
/// export format that added keys changes the blocks, not the turn).
/// Another session's statement lends it only with the same blocks and only
/// when the parent resolves in a session that states the message.
#[test]
fn a_parent_comes_from_the_shown_session_or_from_another_that_shares_it() {
    let mut shown = source_message("m", "s", Role::User, 0, vec![]);
    shown.parent = None;
    let mut sibling = shown.clone();
    sibling.parent = Some(crate::MessageId::parse("claude-code:p").unwrap());
    let a: &[u8] = &[1; 32];
    let b: &[u8] = &[2; 32];
    // The same session, other blocks: the parent is taken.
    let same_session = [
        parse(
            "old",
            Route::Export,
            "claude-ai:s",
            Some(2),
            FinishState::Unknown,
            Some(a),
            &shown,
        ),
        parse(
            "new",
            Route::Export,
            "claude-ai:s",
            Some(1),
            FinishState::Unknown,
            Some(b),
            &sibling,
        ),
    ];
    let composed = message::<&str>(
        &same_session,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        composed.main, 0,
        "the later observed export supplies the content"
    );
    assert_eq!(composed.message.parent, sibling.parent);
    // Another session: other blocks lend nothing; the same blocks lend the
    // parent only when the shown session states it.
    for (blocks, stated, lent) in [(b, true, false), (a, false, false), (a, true, true)] {
        let parses = [
            parse(
                "shown",
                Route::Export,
                "chatgpt:s",
                Some(2),
                FinishState::Unknown,
                Some(a),
                &shown,
            ),
            parse(
                "other",
                Route::Copy,
                "chatgpt:t",
                Some(1),
                FinishState::Unknown,
                Some(blocks),
                &sibling,
            ),
        ];
        let composed = message::<&str>(
            &parses,
            None,
            |_, _| Ok(false),
            |n| {
                assert_eq!(n, 1);
                Ok(stated)
            },
            |_, _| Ok(false),
            |_, _| unreachable!(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(composed.main, 0);
        assert_eq!(
            composed.message.parent.is_some(),
            lent,
            "{blocks:?} {stated}"
        );
    }
}

/// A route that records no stop reason says nothing of the finish: an
/// export's unknown ranks with a capture's finished, by route, and between
/// two of equal rank the later observed one wins before the hash.
#[test]
fn unknown_ranks_with_finished_and_the_later_observed_parse_breaks_a_tie() {
    let text = source_message("m", "s", Role::Assistant, 0, vec![]);
    let a: &[u8] = &[1; 32];
    let b: &[u8] = &[2; 32];
    let parses = [
        parse(
            "export",
            Route::Export,
            "claude-ai:s",
            None,
            FinishState::Unknown,
            Some(a),
            &text,
        ),
        parse(
            "capture",
            Route::Capture,
            "claude-ai:s",
            None,
            FinishState::Finished,
            Some(b),
            &text,
        ),
    ];
    let by_route = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        by_route.main, 1,
        "capture ranks ahead of export by route alone"
    );
    let exports = [
        parse(
            "zz-older",
            Route::Export,
            "claude-ai:s",
            Some(1),
            FinishState::Unknown,
            Some(a),
            &text,
        ),
        parse(
            "aa-newer",
            Route::Export,
            "claude-ai:s",
            Some(2),
            FinishState::Unknown,
            Some(b),
            &text,
        ),
    ];
    let newer = message::<&str>(
        &exports,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(newer.main, 1);
}

/// A call and its result, stated by two exports of one newest time that place
/// them in different sessions: the hashes alone would split the pair.
#[test]
fn tied_exports_keep_the_messages_of_a_conversation_together() {
    let text = source_message("m", "s", Role::Assistant, 0, vec![]);
    let blocks: &[u8] = &[1; 32];
    let shown = |hashes: [&[u8]; 2], reversed: bool| {
        let mut parses = ["aa", "bb"].map(|input| {
            let session = if input == "aa" { "s:trace" } else { "s:chat" };
            parse(
                input,
                Route::Export,
                session,
                Some(1),
                FinishState::Unknown,
                Some(blocks),
                &text,
            )
        });
        parses[0].hash = hashes[0];
        parses[1].hash = hashes[1];
        if reversed {
            parses.reverse();
        }
        let main = message::<&str>(
            &parses,
            None,
            |_, _| Ok(false),
            |_| Ok(true),
            |_, _| Ok(false),
            |_, _| Ok(vec![]),
        )
        .unwrap()
        .unwrap()
        .main;
        parses[main].session.to_owned()
    };
    for reversed in [false, true] {
        let call = shown([&[9; 32], &[2; 32]], reversed);
        let result = shown([&[5; 32], &[5; 32]], reversed);
        assert_eq!([call.as_str(), result.as_str()], ["s:trace", "s:trace"]);
    }
}

/// A route that never records a model or a stop reason (a claude.ai export)
/// takes them from a finished statement of the same message in the same
/// session, whatever its blocks (the browser capture of the conversation).
#[test]
fn an_export_shows_the_model_and_stop_reason_its_capture_recorded() {
    let exported = source_message("m", "s", Role::Assistant, 0, vec![]);
    let mut captured = exported.clone();
    captured.model = Some("a-model".into());
    captured.stop_reason = Some("end_turn".into());
    let a: &[u8] = &[1; 32];
    let b: &[u8] = &[2; 32];
    let parses = [
        parse(
            "export",
            Route::Export,
            "claude-ai:s",
            Some(1),
            FinishState::Unknown,
            Some(a),
            &exported,
        ),
        parse(
            "capture",
            Route::Copy,
            "claude-ai:s",
            None,
            FinishState::Finished,
            Some(b),
            &captured,
        ),
    ];
    let composed = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(true),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(composed.main, 0, "the export outranks the copy by route");
    assert_eq!(composed.message.model.as_deref(), Some("a-model"));
    assert_eq!(composed.message.stop_reason.as_deref(), Some("end_turn"));
}

/// The case the same-content rule was written for: content from a route
/// that records stop reasons, written while the response streamed (partial
/// text, no stop reason), beside a finished statement of other blocks. The
/// streaming content takes no stop reason from it, so the partial text never
/// reads finished through a lent reason.
#[test]
fn streaming_content_takes_no_stop_reason_from_a_finished_statement_of_other_blocks() {
    let streaming = source_message("m", "s", Role::Assistant, 0, vec![]);
    let mut finished = streaming.clone();
    finished.stop_reason = Some("end_turn".into());
    finished.model = Some("a-model".into());
    let a: &[u8] = &[1; 32];
    let b: &[u8] = &[2; 32];
    let mut parses = [
        parse(
            "live",
            Route::Live,
            "claude-code:s",
            None,
            FinishState::InProgress,
            Some(a),
            &streaming,
        ),
        parse(
            "copy",
            Route::Copy,
            "claude-code:s",
            None,
            FinishState::Finished,
            Some(b),
            &finished,
        ),
    ];
    // The streaming record is the main session's, the finished one a
    // sidechain's copy: the main session's content is shown.
    parses[1].kind = Some(SessionKind::Compaction);
    let composed = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(composed.main, 0);
    assert_eq!(composed.message.stop_reason, None);
    assert_eq!(composed.message.model, None);
}

/// Two statements of the same blocks give different parents (a forked or
/// resumed copy in another session restates the message under its own
/// parent): the shown session's statement gives the parent, though the
/// copy's route ranks higher.
#[test]
fn the_shown_sessions_statement_gives_the_parent_before_a_copys() {
    let content = source_message("m", "s", Role::User, 0, vec![]);
    let mut own = content.clone();
    own.parent = Some(crate::MessageId::parse("claude-code:own-parent").unwrap());
    let mut copy = content.clone();
    copy.parent = Some(crate::MessageId::parse("claude-code:copy-parent").unwrap());
    let a: &[u8] = &[1; 32];
    let mut parses = vec![
        parse(
            "capture",
            Route::Capture,
            "claude-code:s",
            None,
            FinishState::Finished,
            Some(a),
            &content,
        ),
        parse(
            "export",
            Route::Export,
            "claude-code:s",
            None,
            FinishState::Finished,
            Some(a),
            &own,
        ),
        parse(
            "recorded",
            Route::Recorded,
            "claude-code:fork",
            None,
            FinishState::Finished,
            Some(a),
            &copy,
        ),
    ];
    let composed = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| panic!("a copy cannot overrule the local parent"),
        |_, _| Ok(false),
        |_, _| unreachable!(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(composed.main, 0);
    assert_eq!(composed.message.parent, own.parent);

    // Even when two local claims compete, only local ancestry matters.
    let mut earlier = content.clone();
    earlier.parent = Some(crate::MessageId::parse("claude-code:earlier").unwrap());
    parses.push(parse(
        "other",
        Route::Export,
        "claude-code:s",
        None,
        FinishState::Finished,
        Some(a),
        &earlier,
    ));
    let mut walked = false;
    let composed = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| panic!("a copy cannot decide a local dispute"),
        |_, _| Ok(false),
        |session, id| {
            assert_eq!(session, "claude-code:s");
            walked = true;
            graph(&[("claude-code:own-parent", "claude-code:earlier")])(id)
        },
    )
    .unwrap()
    .unwrap();
    assert!(walked);
    assert_eq!(composed.message.parent, own.parent);
    assert!(composed.groups.contains(&(FieldGroup::Parent, 1)));
}

/// The parents each message states, as `parents_of` gives them.
fn graph<'a>(
    edges: &'a [(&'a str, &'a str)],
) -> impl FnMut(&str) -> Result<Vec<String>, &'static str> + 'a {
    move |id| {
        Ok(edges
            .iter()
            .filter(|(child, _)| *child == id)
            .map(|(_, parent)| (*parent).to_owned())
            .collect())
    }
}

/// The nearer of two stated parents is the one the other is an ancestor
/// of; the walk ends on cycles, and unrelated parents report how many
/// ancestors each has.
#[test]
fn the_nearer_parent_is_the_one_the_other_is_an_ancestor_of() {
    // A fuller export's chain, and a cut-down one's link across it.
    let chain = [
        ("result", "call"),
        ("call", "question"),
        ("question", "root"),
        ("answer", "question"),
    ];
    assert_eq!(
        nearer("result", "question", graph(&chain)).unwrap(),
        Nearer::First
    );
    assert_eq!(
        nearer("question", "result", graph(&chain)).unwrap(),
        Nearer::Second
    );
    // Two branches below one root: neither is an ancestor of the other.
    let branches = [("a", "x"), ("x", "root"), ("b", "root")];
    assert_eq!(
        nearer("a", "b", graph(&branches)).unwrap(),
        Nearer::Neither {
            first_ancestors: 2,
            second_ancestors: 1
        }
    );
    // A cycle above one parent, and a parent nothing states, end the walk.
    let looped = [("a", "c1"), ("c1", "c2"), ("c2", "c1"), ("c2", "c2")];
    assert_eq!(
        nearer("a", "missing", graph(&looped)).unwrap(),
        Nearer::Neither {
            first_ancestors: 2,
            second_ancestors: 0
        }
    );
    // Two parents stated as each other's: the first walk to arrive decides.
    let mutual = [("a", "b"), ("b", "a")];
    assert_eq!(nearer("a", "b", graph(&mutual)).unwrap(), Nearer::First);
    // Several parents stated for one message are all walked.
    let several = [("p", "q"), ("p", "r"), ("r", "s")];
    assert_eq!(nearer("p", "s", graph(&several)).unwrap(), Nearer::First);
}

/// A cut-down export names an ancestor of the parent a fuller export names:
/// the fuller statement's parent is shown whichever export is newer and in
/// whichever order the parses come, while the content stays the newer
/// export's. Two parents neither of which is an ancestor of the other give
/// the one with more ancestors, whatever the route and hash order.
#[test]
fn the_nearest_stated_parent_is_shown_whichever_export_is_newer() {
    let id = |name: &str| Some(crate::MessageId::parse(name).unwrap());
    let mut fuller = source_message("answer", "s", Role::Assistant, 0, vec![]);
    fuller.parent = id("chatgpt:result");
    let mut cut = fuller.clone();
    cut.parent = id("chatgpt:question");
    let chain = [
        ("chatgpt:result", "chatgpt:call"),
        ("chatgpt:call", "chatgpt:question"),
    ];
    let a: &[u8] = &[1; 32];
    let b: &[u8] = &[2; 32];
    for (fuller_observed, cut_observed) in [(1, 2), (2, 1)] {
        for reversed in [false, true] {
            let mut parses = vec![
                parse(
                    "fuller",
                    Route::Export,
                    "chatgpt:s",
                    Some(fuller_observed),
                    FinishState::Unknown,
                    Some(a),
                    &fuller,
                ),
                parse(
                    "cut",
                    Route::Export,
                    "chatgpt:s",
                    Some(cut_observed),
                    FinishState::Unknown,
                    Some(b),
                    &cut,
                ),
            ];
            if reversed {
                parses.reverse();
            }
            let mut walked = 0;
            let composed = message::<&str>(
                &parses,
                None,
                |_, _| Ok(false),
                |_| unreachable!(),
                |_, _| Ok(false),
                |session, of| {
                    assert_eq!(session, "chatgpt:s");
                    walked += 1;
                    graph(&chain)(of)
                },
            )
            .unwrap()
            .unwrap();
            let case = format!("fuller {fuller_observed}, cut {cut_observed}, {reversed}");
            assert_eq!(composed.message.parent, fuller.parent, "{case}");
            assert!(walked > 0, "{case}");
            let newer = if cut_observed > fuller_observed {
                "cut"
            } else {
                "fuller"
            };
            assert_eq!(parses[composed.main].input, newer, "{case}");
        }
    }
    // Unrelated parents: the deeper one, though the other ranks first by
    // route.
    let mut deep = fuller.clone();
    deep.parent = id("chatgpt:deep");
    let mut shallow = fuller.clone();
    shallow.parent = id("chatgpt:shallow");
    let branches = [
        ("chatgpt:deep", "chatgpt:middle"),
        ("chatgpt:middle", "chatgpt:root"),
        ("chatgpt:shallow", "chatgpt:root"),
    ];
    let parses = [
        parse(
            "capture",
            Route::Capture,
            "chatgpt:s",
            None,
            FinishState::Unknown,
            Some(a),
            &shallow,
        ),
        parse(
            "export",
            Route::Export,
            "chatgpt:s",
            Some(1),
            FinishState::Unknown,
            Some(a),
            &deep,
        ),
    ];
    let composed = message::<&str>(
        &parses,
        None,
        |_, _| Ok(false),
        |_| unreachable!(),
        |_, _| Ok(false),
        |_, of| graph(&branches)(of),
    )
    .unwrap()
    .unwrap();
    assert_eq!(composed.main, 0);
    assert_eq!(composed.message.parent, deep.parent);
    assert_eq!(composed.groups, [(FieldGroup::Parent, 1)]);
}

#[test]
fn equally_deep_parents_keep_the_same_order_when_export_dates_trade_places() {
    let mut left = source_message("answer", "s", Role::Assistant, 0, vec![]);
    left.parent = Some(MessageId::parse("chatgpt:left").unwrap());
    let mut right = left.clone();
    right.parent = Some(MessageId::parse("chatgpt:right").unwrap());
    let branches = [
        ("chatgpt:left", "chatgpt:root"),
        ("chatgpt:right", "chatgpt:root"),
    ];
    for (older_hash_date, newer_hash_date, credited) in [(1, 3, 2), (3, 1, 0)] {
        let mut claims = [
            ("a", older_hash_date, &left),
            ("b", 2, &right),
            ("c", newer_hash_date, &left),
        ]
        .map(|(input, observed, message)| {
            parse(
                input,
                Route::Export,
                "chatgpt:s",
                Some(observed),
                FinishState::Unknown,
                None,
                message,
            )
        });
        claims[1].kind = Some(SessionKind::Main);
        let composed = message::<&str>(
            &claims,
            None,
            |_, _| Ok(false),
            |_| unreachable!("all claims are in the shown session"),
            |_, _| Ok(false),
            |_, of| graph(&branches)(of),
        )
        .unwrap()
        .unwrap();
        assert_eq!(composed.main, 1);
        assert_eq!(composed.message.parent, left.parent);
        assert!(composed.groups.contains(&(FieldGroup::Parent, credited)));
    }
}
