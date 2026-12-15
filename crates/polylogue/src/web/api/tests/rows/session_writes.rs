//! The calling session a body names binds `self`, so it is part of what a
//! write request is: the same body in two sessions makes two writes.

use super::*;

/// A daemon whose archive also holds `claude-code:s9`.
fn daemon_with_two_sessions() -> crate::test_daemon::TestDaemon {
    let d = crate::test_daemon::start("HTTP session-bound writes");
    std::fs::write(
        d.home.join(".claude/projects/-p/s9.jsonl"),
        format!(
            "{}\n",
            json!({
                "type": "user", "uuid": "u9", "sessionId": "s9",
                "timestamp": "2026-03-01T10:00:00Z", "cwd": "/home/op/proj",
                "message": {"role": "user", "content": "a second synthetic session"}
            })
        ),
    )
    .unwrap();
    d.wait_for(|status| status["store"]["messages"] == 2);
    d
}

fn note_reply(answer: &command_surface::Answer<Value>) -> Value {
    answer.value().unwrap()["reply"]["steps"][0]["outcome"]["reply"]["reply"].clone()
}

#[test]
fn the_same_self_note_in_another_session_is_another_write() {
    let daemon = daemon_with_two_sessions();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let note = |session: &str| {
            json!({"session": session, "selection": "self",
                "steps": [{"verb": "note", "text": "synthetic session-bound note"}]})
        };
        let (status, first) = response(
            &daemon,
            axum::http::Method::POST,
            "/api/v1/rows",
            note("claude-code:s1"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{first:?}");
        let (status, second) = response(
            &daemon,
            axum::http::Method::POST,
            "/api/v1/rows",
            note("claude-code:s9"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{second:?}");
        assert_eq!(note_reply(&second)["repeat"], false, "{second:?}");
        assert_ne!(note_reply(&first)["id"], note_reply(&second)["id"]);
        let (status, again) = response(
            &daemon,
            axum::http::Method::POST,
            "/api/v1/rows",
            note("claude-code:s9"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{again:?}");
        assert_eq!(
            note_reply(&again)["repeat"],
            true,
            "a retry in the same session repeats"
        );
        let (status, listed) = response(
            &daemon,
            axum::http::Method::GET,
            "/api/v1/rows?selection=annotations%20where%20kind%3Anote",
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{listed:?}");
        assert_eq!(
            listed.value().unwrap()["reply"]["rows"]
                .as_array()
                .unwrap()
                .len(),
            2,
            "one note per session: {listed:?}"
        );
    });
}

#[test]
fn an_explicit_request_id_reused_in_another_session_conflicts() {
    let daemon = daemon_with_two_sessions();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let note = |session: &str| {
            json!({"session": session, "request_id": "synthetic-shared-id", "selection": "self",
                "steps": [{"verb": "note", "text": "synthetic explicit note"}]})
        };
        let (status, first) = response(
            &daemon,
            axum::http::Method::POST,
            "/api/v1/rows",
            note("claude-code:s1"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{first:?}");
        let (status, second) = response(
            &daemon,
            axum::http::Method::POST,
            "/api/v1/rows",
            note("claude-code:s9"),
        )
        .await;
        assert_ne!(status, StatusCode::OK, "{second:?}");
    });
}
