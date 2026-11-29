use super::*;
use serde_json::{Value, json};

#[test]
fn a_pending_write_is_degraded_with_its_note_and_http_success() {
    let write_result = json!({"id":"record:one", "pending":true});
    let answer = written(write_result.clone(), true);
    assert_eq!(answer.exit_code(), 5);
    assert_eq!(answer.http_status(), Some(200));
    assert_eq!(answer.value(), Some(&write_result));
    assert_eq!(
        crate::protocol::notes(&answer).collect::<Vec<_>>(),
        [AWAITING_CONFIRMATION]
    );
    assert!(matches!(
        written(write_result, false),
        command_surface::Answer {
            outcome: command_surface::Outcome::Ok(_),
            ..
        }
    ));
}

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
                UnknownAttachment,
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
            &[
                NotYetAvailable,
                IndexBuilding,
                PrimaryContextMissing,
                PrimaryContextPending,
                PrimaryContextStale,
            ][..],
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
                PrimaryContextRefused,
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
                IdempotencyKeyReused,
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
            None,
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
                SinexUnavailable,
                PrimaryContextUnavailable,
                PrimaryContextInvalid,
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
    let answer = written(json!({"id":"record:pending", "pending":true}), true);
    let bytes = serde_json::to_vec(&answer).unwrap();
    let read: Answer<Value> = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(read, answer);
    assert_eq!(
        crate::protocol::notes(&read).collect::<Vec<_>>(),
        [AWAITING_CONFIRMATION]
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
fn pending_parsing_count_is_a_note_on_a_completed_read() {
    use polylogue_model::freshness::{
        CompletenessDimension, CompletenessReason, CountedReason, IndexFreshness, ReadCompleteness,
        ReadFreshness,
    };

    let pending = "parsing coverage is still being counted";
    let mut freshness = ReadFreshness {
        local: ReadCompleteness::empty(),
        sinex: IndexFreshness::Standalone,
    };
    freshness.local.parsing = CompletenessDimension::Unknown(vec![CountedReason::new(
        CompletenessReason::ParsingCoveragePending,
    )]);
    let answer = read("delivered text", &freshness);
    assert_eq!(answer.value(), Some(&"delivered text"));
    assert_eq!(answer.exit_code(), 0);
    assert_eq!(answer.envelope.notes, [pending]);

    freshness.local.search = CompletenessDimension::Incomplete(vec![CountedReason::new(
        CompletenessReason::SearchPending,
    )]);
    let answer = read("delivered text", &freshness);
    assert_eq!(answer.value(), Some(&"delivered text"));
    assert_eq!(answer.exit_code(), 5);
    assert!(crate::protocol::notes(&answer).any(|note| note == pending));
}

#[test]
fn noncurrent_primary_reads_keep_their_data_and_say_why() {
    use polylogue_model::freshness::IndexFreshness;
    for (freshness, reason) in [
        (
            IndexFreshness::primary(Some(5), Some(8), Some(0.5), Some(true), None),
            "the index is behind the observed Sinex position",
        ),
        (
            IndexFreshness::primary(Some(5), Some(8), Some(9.0), Some(true), None),
            "the Sinex position is unknown",
        ),
        (
            IndexFreshness::primary(Some(5), None, None, Some(false), Some("unreachable".into())),
            "Sinex is unavailable",
        ),
    ] {
        let value = json!({"rows":[{"ref":"session:synthetic"}]});
        let freshness = polylogue_model::freshness::ReadFreshness {
            local: polylogue_model::freshness::ReadCompleteness::empty(),
            sinex: freshness.clone(),
        };
        let result = read(value.clone(), &freshness);
        assert_eq!(result.exit_code(), 5);
        assert_eq!(result.http_status(), Some(200));
        assert_eq!(result.value(), Some(&value));
        assert_eq!(
            crate::protocol::notes(&result).collect::<Vec<_>>(),
            [reason],
            "{freshness:?}"
        );
    }
    let current = IndexFreshness::primary(Some(8), Some(8), Some(0.5), Some(true), None);
    assert!(matches!(
        read(
            json!({}),
            &polylogue_model::freshness::ReadFreshness {
                local: polylogue_model::freshness::ReadCompleteness::empty(),
                sinex: current
            }
        ),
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
