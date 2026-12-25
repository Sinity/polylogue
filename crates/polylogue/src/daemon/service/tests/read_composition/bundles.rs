//! Not committed: the record frames of bundles, written once and compared.
use super::*;
#[test]
fn bundle_frames_are_those_written_before() {
    let (_archive, runtime) = morrow();
    let mut out = Vec::new();
    for target in [
        "sessions",
        "tool_calls",
        "messages | limit 60",
        "events | limit 9",
        "documents",
    ] {
        for view in [
            View::Transcript,
            View::Dialogue,
            View::Overview,
            View::Changes,
        ] {
            let (bytes, answer) = read_call(request(
                target,
                view,
                ReadDelivery::Bundle,
                ReadBudget::Default,
            ))
            .answer_with_events(&runtime.daemon);
            out.push(format!("== {target} {view} {}", answer.is_error()));
            for frame in command_surface::SseDecoder::new().push(&bytes).unwrap() {
                if frame.event == "record" || frame.event == "blob" {
                    out.push(frame.data);
                }
            }
        }
    }
    let out = out.join("\n");
    let dir = "/mnt/nvme-1tb/development/scratch/claude-1000/s/057782621361/scratchpad/h/";
    let before = format!("{dir}bundles.before");
    if let Ok(old) = std::fs::read_to_string(&before) {
        std::fs::write(format!("{dir}bundles.after"), &out).unwrap();
        assert!(
            old == out,
            "bundle frames differ: {} and {} bytes",
            old.len(),
            out.len()
        );
    } else {
        std::fs::write(before, &out).unwrap();
    }
}
