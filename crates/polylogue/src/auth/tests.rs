use super::*;

#[test]
fn pkce_uses_the_rfc7636_s256_vector() {
    assert_eq!(
        pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
        "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    );
}

#[test]
fn callback_refuses_denial_mismatched_state_and_duplicate_values() {
    for query in [
        "state=other&code=x",
        "code=x",
        "state=expected&state=expected&code=x",
    ] {
        assert!(callback_code(query, "expected").is_none(), "{query}");
    }
    for (query, kind) in [
        (
            "state=expected&error=access_denied",
            io::ErrorKind::PermissionDenied,
        ),
        (
            "state=expected&code=first&code=second",
            io::ErrorKind::InvalidData,
        ),
        ("state=expected", io::ErrorKind::InvalidData),
    ] {
        assert_eq!(
            callback_code(query, "expected")
                .unwrap()
                .unwrap_err()
                .kind(),
            kind,
            "{query}"
        );
    }
    assert_eq!(
        callback_code("state=expected&code=a%2Bb%2Fc", "expected")
            .unwrap()
            .unwrap(),
        "a+b/c"
    );
}

/// A request without this authorization's state is ignored: the real
/// callback after it still delivers its code.
#[test]
fn callback_ignores_a_request_with_another_state() {
    use std::io::{Read as _, Write as _};
    let callback = Callback::start("expected".into()).unwrap();
    let get = |query: &str| {
        let mut stream = std::net::TcpStream::connect(callback.address).unwrap();
        write!(
            stream,
            "GET /?{query} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer
    };
    assert!(get("state=forged&code=evil").starts_with("HTTP/1.1 400"));
    assert!(get("state=expected&code=real").starts_with("HTTP/1.1 200"));
    assert_eq!(
        callback.code(Some(Duration::from_secs(10))).unwrap(),
        "real"
    );
}

#[test]
fn callback_failure_names_the_providers_reason() {
    let error = callback_code("state=expected&error=invalid_scope", "expected")
        .unwrap()
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Drive authorization failed: invalid_scope"
    );
}

#[test]
fn provider_reason_joins_error_and_description() {
    let body = serde_json::json!({"error": "invalid_grant", "error_description": "Bad Request"});
    assert_eq!(provider_reason(&body), ": invalid_grant (Bad Request)");
    assert_eq!(provider_reason(&serde_json::Value::Null), "");
}
