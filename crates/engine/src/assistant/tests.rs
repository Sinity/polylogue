use super::*;
use polylogue_store::fault::{self, Action};

#[test]
fn an_interrupted_multi_extent_event_can_be_retried_by_its_exact_bytes() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64);
    let send = |sequence, event| {
        engine.store_assistant(
            Frame {
                version: 1,
                session: "session".into(),
                turn: "turn".into(),
                attempt: "attempt".into(),
                sequence,
                at: None,
                event,
            },
            Authorship {
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
            },
        )
    };
    let first = send(
        0,
        EventKind::Request {
            prompt: "question".into(),
            cwd: None,
            provider: "test".into(),
            model: None,
            raw_base64: "YWJj".into(),
            evidence: vec![],
            retry_of: None,
        },
    )
    .unwrap();
    let chunk = || EventKind::Chunk {
        raw_base64: "YWJj".repeat(100_000),
    };
    fault::arm("capture.between_put_and_commit", "", Action::Fail, 0, 1);
    let interrupted = send(1, chunk());
    fault::clear();
    assert!(interrupted.is_err());
    assert_eq!(
        engine
            .archive
            .latest_revision(&first.input)
            .unwrap()
            .unwrap()
            .length,
        first.end
    );
    let second = send(1, chunk()).unwrap();
    assert_eq!(first.end, second.start);
    assert!(!second.duplicate);
    let third = send(
        2,
        EventKind::Chunk {
            raw_base64: "YWJj".into(),
        },
    )
    .unwrap();
    assert_eq!(third.start, second.end);
    let retry = send(1, chunk()).unwrap();
    assert!(retry.duplicate);
    assert_eq!(
        (retry.start, retry.end, retry.hash),
        (second.start, second.end, second.hash)
    );
    assert!(matches!(
        send(
            1,
            EventKind::Chunk {
                raw_base64: "YWJk".repeat(100_000)
            }
        ),
        Err(polylogue_store::StoreError::Conflict(_))
    ));
    let chain = engine
        .archive
        .stored_chain(&first.input, first.chain, third.end)
        .unwrap();
    assert!(chain.extents().unwrap().len() > 3);
    for event in [first, second, third] {
        let bytes = chain
            .read_range(&engine.blobs, event.start, event.end)
            .unwrap();
        assert_eq!(polylogue_model::BlobHash::of(&bytes), event.hash);
        let source: Original = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(source.frame.sequence, event.request.sequence);
    }
}
