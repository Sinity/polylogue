use super::*;
use crate::ParseStep;
use serde_json::json;

fn parse(document: &Json) -> ParseStep {
    let bytes = serde_json::to_vec(document).unwrap();
    crate::export::fixture::parse(&mut open(Path::new("trajectory.json")).unwrap(), &bytes).unwrap()
}

fn trajectory(version: &str, steps: Json) -> Json {
    json!({"schema_version": version, "session_id": "run",
        "agent": {"name": "synthetic", "version": "1"}, "steps": steps})
}

#[test]
fn every_minor_version_is_read_and_an_unknown_one_is_refused() {
    let step = json!([{"step_id": 1, "source": "user", "message": "hello"}]);
    for minor in 0..=8 {
        let parsed = parse(&trajectory(&format!("ATIF-v1.{minor}"), step.clone()));
        assert_eq!(parsed.output.messages.len(), 1, "v1.{minor}");
    }
    for version in ["ATIF-v1.9", "ATIF-v2.0", "other"] {
        let parsed = parse(&trajectory(version, step.clone()));
        assert!(parsed.output.sessions.is_empty(), "{version}");
        assert_eq!(parsed.counts.unreadable.values().sum::<u64>(), 2);
    }
}

#[test]
fn a_document_is_recognized_by_its_structure_wherever_its_version_stands() {
    let document =
        json!({"agent": {}, "session_id": "run", "steps": [], "schema_version": "ATIF-v1.4"});
    let bytes = serde_json::to_vec(&document).unwrap();
    let shape = crate::document::Shape::read(bytes.as_slice()).unwrap();
    let head = Head {
        bytes: &bytes,
        shape: Some(&shape),
    };
    assert!(recognize(Path::new("any.json"), &head));
}

#[test]
fn media_paths_stay_text() {
    let parsed = parse(&trajectory(
        "ATIF-v1.8",
        json!([{"step_id": 1, "source": "user", "message": [
            {"type": "image", "source": {"media_type": "image/png", "path": "/etc/hostname"}},
            {"type": "audio", "source": {"media_type": "audio/wav", "path": "../../a.wav"}}]}]),
    ));
    let blocks = &parsed.output.messages[0].message.blocks;
    assert!(matches!(&blocks[0], Block::Image(image)
        if image.name.as_deref() == Some("/etc/hostname") && image.blob.is_none()));
    assert!(matches!(&blocks[1], Block::Other { .. }));
    assert!(parsed.output.blobs.is_empty());
}

#[test]
fn a_copied_step_does_not_count_its_tokens_again() {
    let metrics = json!({"prompt_tokens": 10, "completion_tokens": 2});
    let parsed = parse(&trajectory(
        "ATIF-v1.5",
        json!([
            {"step_id": 1, "source": "agent", "message": "old", "metrics": metrics, "is_copied_context": true},
            {"step_id": 2, "source": "agent", "message": "new", "metrics": metrics}]),
    ));
    let usage = |at: usize| &parsed.output.messages[at].message.usage;
    assert!(usage(0).is_empty());
    assert_eq!(usage(1).output, Some(2));
    // The source gives no cached count, so what was not cached is unknown.
    assert_eq!((usage(1).input, usage(1).total_input()), (None, Some(10)));
}

#[test]
fn a_trajectory_without_an_id_is_named_by_its_steps() {
    let named = |text: &str| {
        let mut document = trajectory(
            "ATIF-v1.7",
            json!([{"step_id": 1, "source": "user", "message": text}]),
        );
        document.as_object_mut().unwrap().remove("session_id");
        parse(&document).output.sessions[0].id.clone()
    };
    assert_eq!(named("one"), named("one"));
    assert_ne!(named("one"), named("two"));
}
