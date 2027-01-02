use super::*;
use crate::protocol::ProductCode as _;
use serde_json::json;

#[test]
fn old_or_damaged_steps_never_turn_into_a_default_archive_command() {
    let target = Target::Archive("/demo");
    let reply = json!({"kind":"steps","reply":{"steps":[{"verb":"resume","outcome":{
        "status":"done","reply":{"kind":"acted","reply":[]}, "undo":["polylogue withdraw"]
    }}]}});
    let failure = target.json(Answer::ok(reply.clone())).unwrap_err();
    assert!(failure.is(polylogue_model::Code::DaemonProtocolMismatch));
    let mut valid = reply;
    valid["reply"]["steps"][0]["outcome"]["undo"] = json!([]);
    assert!(target.json(Answer::ok(valid)).is_ok());
    assert!(target.json(Answer::ok(json!({"kind":"steps"}))).is_err());
}
