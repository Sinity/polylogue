use super::*;

#[test]
fn handoff_finishes_an_admitted_attachment_but_refuses_a_new_request() {
    let daemon = test_daemon::start("synthetic stopped reads");
    let message = test_daemon::assets::seed_bytes(&daemon, b"abc");
    let _permit = daemon.daemon.requests.enter().unwrap();
    daemon.daemon.requests.refuse();
    let response = crate::daemon::attachment::read(
        crate::daemon::attachment::Range {
            message: polylogue_model::MessageId::parse(message).unwrap(),
            block: 0,
            attachment: 0,
            input: None,
            length: 1,
            cursor: None,
        },
        &daemon.daemon,
    );
    assert_eq!(crate::test_answers::ok(response).content_base64, "YQ==");
    let response = test_daemon::Call::new(
        "rows",
        serde_json::json!({
            "selection":format!("attachment:{message}#0"), "steps":[{"verb":"read"}]
        }),
    )
    .answer(&daemon.daemon);
    assert_eq!(
        response.failure().unwrap().code.as_deref(),
        Some("shutting_down")
    );
}

#[test]
fn attachment_pages_bound_each_transfer_and_keep_every_requested_byte_reachable() {
    use base64::Engine as _;
    let daemon = test_daemon::start("synthetic bounded attachment");
    let bytes = vec![b'Q'; crate::daemon::attachment::PAGE_BYTES + 17];
    let message = test_daemon::assets::seed_bytes(&daemon, &bytes);
    let mut cursor = None;
    let mut actual = Vec::new();
    loop {
        let response = crate::daemon::attachment::read(
            crate::daemon::attachment::Range {
                message: polylogue_model::MessageId::parse(message).unwrap(),
                block: 0,
                attachment: 0,
                input: None,
                length: usize::MAX,
                cursor: cursor.clone(),
            },
            &daemon.daemon,
        );
        let page = crate::test_answers::ok(response);
        assert_eq!(page.offset, actual.len() as u64);
        let part = base64::engine::general_purpose::STANDARD
            .decode(page.content_base64)
            .unwrap();
        assert!(part.len() <= crate::daemon::attachment::PAGE_BYTES);
        actual.extend(part);
        cursor = page.next;
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(actual, bytes);
}

/// One handler answers every transport: a line's attachment read pages the
/// original bytes (credential-shaped text, NUL and 0xff included) under its
/// token budget, keeps the descriptor's stored name, and its cursor continues
/// at the next byte until the whole file is read.
#[test]
fn attachment_line_pages_reconstruct_credential_shaped_bytes_and_keep_the_label() {
    use base64::Engine as _;
    let daemon = test_daemon::start("synthetic transport fixture");
    let message = test_daemon::assets::seed(&daemon);
    let mut bytes = Vec::new();
    let mut cursor = None::<String>;
    loop {
        let mut step = serde_json::json!({"verb": "read", "budget": 3});
        if let Some(cursor) = &cursor {
            step["cursor"] = serde_json::json!(cursor);
        }
        let answer = test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": format!("attachment:{message}#0"), "steps": [step]}),
        )
        .answer(&daemon.daemon);
        let page = crate::protocol::line::attachment_page(answer.value().expect("a page"));
        assert_eq!(page.offset, bytes.len() as u64);
        if bytes.is_empty() {
            let descriptor = serde_json::to_value(&page.descriptor).unwrap();
            assert_eq!(descriptor["state"], "available");
            assert_eq!(
                descriptor["matches"][0]["names"],
                serde_json::json!([
                    "-----BEGIN PRIVATE KEY-----synthetic-private-label-----END PRIVATE KEY-----"
                ])
            );
        }
        let part = base64::engine::general_purpose::STANDARD
            .decode(&page.content_base64)
            .unwrap();
        assert!(part.len() <= 9, "a budget of 3 tokens holds 9 bytes");
        bytes.extend(part);
        cursor = page.next;
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(bytes, test_daemon::assets::PAYLOAD);
}
