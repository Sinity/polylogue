use super::*;
use serde_json::{Value, json};

#[test]
fn failures_follow_the_shared_table() {
    use polylogue_model::Code::*;
    // Expected transport behavior is written from the Exit codes table.
    let rows = [
        (
            FailureKind::InvalidQuery,
            2,
            Some(400),
            false,
            &[Query, Sql, InvalidQuery][..],
        ),
        (
            FailureKind::UnknownField,
            2,
            Some(400),
            false,
            &[UnknownField][..],
        ),
        (FailureKind::BadValue, 2, Some(400), false, &[BadValue][..]),
        (
            FailureKind::NotAQuery,
            2,
            Some(400),
            false,
            &[NotAQuery][..],
        ),
        (
            FailureKind::BadRequest,
            2,
            Some(400),
            false,
            &[
                BadRequest,
                Invalid,
                IncompleteParents,
                UnsupportedProvider,
                EmptyText,
                ModelRequired,
                AttachmentNameNotABasename,
                InvalidAction,
                SubmissionReceiptRequired,
                SubmissionConversationMismatch,
                SinceIsADateOrTime,
                UnknownOutcome,
                UnknownReport,
                NotAVerb,
                NeedsAll,
                RowNumbersOffTerminal,
            ][..],
        ),
        (
            FailureKind::Ambiguous,
            2,
            Some(400),
            false,
            &[Ambiguous][..],
        ),
        (
            FailureKind::StaleCursor,
            2,
            Some(400),
            false,
            &[StaleCursor][..],
        ),
        (FailureKind::NotBuilt, 2, Some(501), false, &[NotBuilt][..]),
        (
            FailureKind::NotYetAvailable,
            2,
            Some(501),
            true,
            &[NotYetAvailable, IndexBuilding][..],
        ),
        (
            FailureKind::Refused,
            3,
            Some(403),
            false,
            &[
                ModelCallsOff,
                Refused,
                OperatorRequired,
                EmbeddingsOff,
                Confirm,
                Rejected,
            ][..],
        ),
        (
            FailureKind::NotFound,
            4,
            Some(404),
            false,
            &[
                NotFound,
                UnknownChatAction,
                UnknownChatActionAttachment,
                AttachmentMissing,
                AttachmentUnavailable,
                UnknownImportJob,
            ][..],
        ),
        (
            FailureKind::Conflict,
            4,
            Some(409),
            false,
            &[
                Conflict,
                Stale,
                ScopeChanged,
                ResyncRequired,
                ActionFinished,
                NotTheClaimant,
                StageOnlyActionCannotSubmit,
                NotAwaitingApproval,
                JobEnded,
                BrowserActionsOff,
            ][..],
        ),
        (
            FailureKind::StoppedEarly,
            5,
            Some(500),
            false,
            &[StoppedEarly][..],
        ),
        (
            FailureKind::NotRunning,
            6,
            Some(503),
            true,
            &[
                NotRunning,
                DaemonRequired,
                ShuttingDown,
                DaemonProtocolMismatch,
            ][..],
        ),
        (
            FailureKind::Timeout,
            7,
            Some(504),
            true,
            &[DeadlineExceeded, Busy][..],
        ),
        (FailureKind::Internal, 4, Some(500), false, &[Internal][..]),
        (FailureKind::Cancelled, 7, None, true, &[Cancelled][..]),
        (
            FailureKind::Io,
            4,
            Some(500),
            false,
            &[
                Demo,
                AttachmentOutput,
                ReaderUnavailable,
                Schema,
                ReadOutput,
                Io,
                BlobCorrupt,
                Store,
                Import,
                Embed,
            ][..],
        ),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for &(kind, exit, http, retryable, codes) in &rows {
        for &code in codes {
            assert!(seen.insert(code), "duplicate {code:?}");
            let answer = Answer::<Value>::error(failure(code, "failed"));
            let error = answer.failure().unwrap();
            assert_eq!(
                (
                    error.kind,
                    answer.exit_code(),
                    answer.http_status(),
                    error.retryable
                ),
                (kind, exit, http, retryable),
                "{code:?}"
            );
        }
    }
    assert_eq!(seen, polylogue_model::Code::ALL.iter().copied().collect());
    for (answer, exit) in [
        (Answer::empty(Value::Null), 1),
        (
            Answer::degraded(Value::Null, vec!["missing source".into()]),
            5,
        ),
    ] {
        assert_eq!(
            (answer.exit_code(), answer.http_status(), answer.failure()),
            (exit, Some(200), None)
        );
    }
}

#[test]
fn a_degraded_answer_keeps_its_outcome_and_notes_on_the_socket_wire() {
    let answer = Answer::degraded(
        json!({"id":"record:synthetic"}),
        vec!["session figures are still being computed".into()],
    );
    let bytes = serde_json::to_vec(&answer).unwrap();
    let read: Answer<Value> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(read, answer);
    assert_eq!(
        crate::protocol::notes(&read).collect::<Vec<_>>(),
        ["session figures are still being computed"]
    );
    assert_eq!(read.exit_code(), 5);
}

#[test]
fn bundle_failures_distinguish_conflicts_from_invalid_input() {
    use polylogue_model::bundle::BundleError;
    for (issue, kind) in [
        (BundleError::BlockSelectionConflict, FailureKind::Conflict),
        (BundleError::SourceVersionMismatch, FailureKind::Conflict),
        (BundleError::InvalidBlockSelection, FailureKind::BadRequest),
    ] {
        let answer =
            crate::daemon::service::store_error::<()>(&polylogue_store::StoreError::Bundle(issue));
        let command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } = answer
        else {
            panic!("block selection failure is not success")
        };
        assert_eq!(error.kind, kind);
    }
}

#[test]
fn an_ambiguous_reference_names_every_candidate() {
    let error = polylogue_store::StoreError::Ambiguous {
        reference: "7f3a".into(),
        candidates: vec!["session:test:7f3a-1".into(), "session:test:7f3a-2".into()],
    };
    let failure = store_failure(&error);
    assert_eq!(failure.kind, FailureKind::Ambiguous);
    assert_eq!(
        failure.candidates(),
        ["session:test:7f3a-1", "session:test:7f3a-2"]
    );
    let selection = polylogue_store::StoreError::Selection {
        code: polylogue_model::Code::StaleCursor,
        message: "the selected row position is unavailable".into(),
    };
    assert_eq!(store_failure(&selection).kind, FailureKind::StaleCursor);
    assert_eq!(
        store_failure(&selection).code.as_deref(),
        Some("stale_cursor")
    );
}

#[test]
fn missing_work_degrades_a_read_and_keeps_its_value() {
    use polylogue_model::missing::{Missing, MissingKind};
    let search = Missing::counted(MissingKind::SearchText, 12, false);
    let answer = read("delivered text", std::slice::from_ref(&search), &[], false);
    assert_eq!(answer.value(), Some(&"delivered text"));
    assert_eq!(answer.exit_code(), 5);
    assert_eq!(answer.http_status(), Some(200));
    let notes: Vec<&str> = crate::protocol::notes(&answer)
        .map(String::as_str)
        .collect();
    assert_eq!(notes, [search.sentence()]);

    let incomplete = ["a ranking is missing".to_owned()];
    let both = read("partial", std::slice::from_ref(&search), &incomplete, true);
    assert_eq!(both.exit_code(), 5);
    assert_eq!(
        crate::protocol::notes(&both).cloned().collect::<Vec<_>>(),
        [search.sentence(), incomplete[0].clone()]
    );
    assert_eq!(read("partial", &[], &incomplete, true).exit_code(), 5);
    assert!(matches!(
        read("", &[], &[], true).outcome,
        command_surface::Outcome::Empty(_)
    ));

    assert!(matches!(
        read(json!({}), &[], &[], false),
        command_surface::Answer {
            outcome: command_surface::Outcome::Ok(_),
            ..
        }
    ));
}

#[test]
fn typed_failure_codes_keep_their_wire_names_and_classes() {
    use polylogue_model::Code;
    for (code, wire, expected) in [
        (Code::Io, "io", FailureKind::Io),
        (Code::ModelCallsOff, "model_calls_off", FailureKind::Refused),
        (Code::Store, "store", FailureKind::Io),
        (Code::Internal, "internal", FailureKind::Internal),
        (
            Code::InvalidQuery,
            "invalid_query",
            FailureKind::InvalidQuery,
        ),
        (Code::StaleCursor, "stale_cursor", FailureKind::StaleCursor),
        (
            Code::NotYetAvailable,
            "not_yet_available",
            FailureKind::NotYetAvailable,
        ),
    ] {
        let result = failure(code, "synthetic failure");
        assert_eq!(result.kind, expected);
        assert_eq!(result.code.as_deref(), Some(wire));
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(json["code"], wire);
        let decoded: command_surface::Failure = serde_json::from_value(json).unwrap();
        assert_eq!(decoded.kind, expected);
        assert_eq!(decoded.code.as_deref(), Some(wire));
    }
}

#[test]
fn user_impossible_invariants_are_internal() {
    let error = polylogue_store::StoreError::internal("a selected row has no session");
    let failure = store_failure(&error);
    assert_eq!(failure.kind, FailureKind::Internal);
    assert_eq!(failure.code.as_deref(), Some("internal"));
    assert_eq!(
        failure.message,
        "a selected row has no session; this is a Polylogue bug; report it with the request ID"
    );
    let daemon = crate::daemon::Failure::internal("an accepted line has no request");
    assert_eq!(daemon.kind, FailureKind::Internal);
    assert_eq!(
        daemon.message,
        "an accepted line has no request; this is a Polylogue bug; report it with the request ID"
    );
}

/// The operation table registers every code with its kind once; a code
/// a failure carries is always one of them, so a reason's code is too.
#[test]
fn every_failure_code_is_registered() {
    let _ = crate::commands::declarations();
    for code in polylogue_model::Code::ALL {
        let failure = failure(*code, "failed");
        assert_eq!(failure.kind, kind(*code), "{code:?}");
        assert_eq!(
            failure
                .code
                .as_deref()
                .and_then(polylogue_model::Code::from_name),
            Some(*code)
        );
    }
}

#[test]
fn writer_faults_reach_clients_with_distinct_codes() {
    use polylogue_store::StoreError;
    for (error, code) in [
        (
            StoreError::invalid("prepared index belongs to another archive"),
            "bad_request",
        ),
        (
            StoreError::stored_data("corrupt replacement content group"),
            "store",
        ),
        (
            StoreError::internal("a session without parses still shows rows"),
            "internal",
        ),
    ] {
        let reply = crate::daemon::Failure::from(error).answer::<Value>();
        assert_eq!(serde_json::to_value(reply).unwrap()["error"]["code"], code);
    }
}
