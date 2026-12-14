use super::*;

#[test]
fn a_start_names_a_provider_with_a_conversation_list_and_an_optional_date() {
    let job = new_job("r1", "chatgpt", Some("2026-01-02")).unwrap();
    assert_eq!(job.provider, "chatgpt");
    assert_eq!(
        job.since,
        Some(
            "2026-01-02T00:00:00Z"
                .parse::<jiff::Timestamp>()
                .unwrap()
                .as_millisecond()
        )
    );
    assert_eq!(
        new_job("r1", "claude-ai", Some("2026-01-02T10:00:00Z"))
            .unwrap()
            .since,
        Some(
            "2026-01-02T10:00:00Z"
                .parse::<jiff::Timestamp>()
                .unwrap()
                .as_millisecond()
        )
    );
    assert_eq!(new_job("r1", "grok", None).unwrap().since, None);
    assert_eq!(new_job("r1", "gemini", None).unwrap().provider, "gemini");
    assert_eq!(
        new_job("r1", "ai-studio", None).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::UnsupportedProvider)
    );
    assert_eq!(
        new_job("r1", "chatgpt", Some("last week")).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::SinceIsADateOrTime)
    );
}

#[test]
fn live_reports_require_a_generation_and_refuse_provider_cursors() {
    use crate::protocol::browser::ImportJobReport;
    let mut request = serde_json::json!({
        "id": "job", "by": "extension",
        "report": {"kind": "progress", "counts": {"listed": 1, "captured": 0, "unchanged": 0, "failed": 0}}
    });
    assert!(serde_json::from_value::<ImportJobReport>(request.clone()).is_err());
    request["report"]["generation"] = "claim".into();
    serde_json::from_value::<ImportJobReport>(request.clone()).unwrap();
    request["report"]["position"] = "page-2".into();
    assert!(serde_json::from_value::<ImportJobReport>(request).is_err());
}
