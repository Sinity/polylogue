//! A transcript bundle preserves the kind and identity of its selected records.
use super::*;

#[test]
fn transcript_bundles_include_the_selected_originals() {
    let (_archive, runtime) = morrow();
    for (target, kind) in [
        ("sessions", "session"),
        ("tool_calls", "message"),
        ("messages | limit 60", "message"),
        ("events | limit 9", "event"),
    ] {
        let (bytes, answer) = read_call(request(
            target,
            View::Transcript,
            ReadDelivery::Bundle,
            ReadBudget::Default,
        ))
        .answer_with_events(&runtime.daemon);
        assert!(!answer.is_error(), "{target}: {answer:?}");
        let frames = command_surface::SseDecoder::new().push(&bytes).unwrap();
        let records = frames
            .iter()
            .filter(|frame| frame.event == "record")
            .map(|frame| serde_json::from_str::<serde_json::Value>(&frame.data).unwrap());
        let originals: Vec<_> = records
            .filter(|row| row["kind"] == "original" && row["record"]["record"] == kind)
            .collect();
        assert!(!originals.is_empty(), "{target}");
        for row in originals {
            assert!(row["record"]["data"]["ref"].is_string(), "{target}: {row}");
        }
    }
}
