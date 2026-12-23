use super::*;

fn cell(id: &str, body: &str) -> String {
    format!(
        r#"<div class="outer-cell mdl-cell"><div class="mdl-typography--body-1">{body}</div><a href="https://gemini.google.com/app/{id}">conversation</a></div>"#
    )
}

/// A page capture of the conversation: the extension's turns, its text
/// collapsed to one line, no times.
fn page_capture(turns: &[(&str, &str)]) -> Vec<u8> {
    let turns: Vec<serde_json::Value> = turns
        .iter()
        .enumerate()
        .map(|(i, (role, text))| {
            serde_json::json!({"provider_turn_id": format!("chat1:turn:{i}"), "role": role,
                               "text": text, "ordinal": i, "timestamp": null})
        })
        .collect();
    serde_json::to_vec(&serde_json::json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "source": "browser-extension",
        "provenance": {"captured_at": "2026-01-02T00:00:00Z"},
        "provider_meta": {},
        "raw_provider_payload": {},
        "session": {"provider": "gemini", "provider_session_id": "chat1", "turns": turns}
    }))
    .unwrap()
}

/// The texts the session shows, sorted, and how many messages it holds.
fn shown(w: &ClaudeHome) -> (Vec<String>, i64) {
    let mut texts: Vec<String> = messages_of(&w.root, "gemini-app:chat1")
        .iter()
        .map(Message::text)
        .collect();
    texts.sort();
    (texts, w.count("SELECT count(*) AS n FROM message"))
}

#[test]
fn a_turn_in_a_takeout_and_a_page_capture_is_shown_once() {
    let takeout = format!(
        "<html><body>{}{}{}</body></html>",
        cell(
            "chat1",
            "Prompted&nbsp;continue<br>Jan 1, 2026, 10:02:00 AM UTC<br><p>more</p>",
        ),
        cell(
            "chat1",
            "Prompted&nbsp;second<br>Jan 1, 2026, 10:01:00 AM UTC<br><p>reply two</p>",
        ),
        cell(
            "chat1",
            "Prompted&nbsp;first\n  question<br>Jan 1, 2026, 10:00:00 AM UTC<br><p>reply</p><p>one</p>",
        ),
    );
    let capture = page_capture(&[
        ("user", "first question"),
        ("assistant", "reply one"),
        ("user", "second"),
        ("assistant", "reply two"),
        ("user", "continue"),
        ("assistant", "more"),
        ("user", "continue"),
        ("assistant", "even more"),
        ("user", "third"),
        ("assistant", "reply three"),
    ]);
    let mut results = Vec::new();
    for capture_first in [false, true] {
        let w = ClaudeHome::new();
        let export = w
            .dir
            .path()
            .join("Takeout/My Activity/Gemini Apps/MyActivity.html");
        fs::create_dir_all(export.parent().unwrap()).unwrap();
        fs::write(&export, &takeout).unwrap();
        let spool = w.home.join(".local/state/polylogue/browser-capture/gemini");
        fs::create_dir_all(&spool).unwrap();
        let (mut e, _lock) = w.engine(64 << 20);
        if capture_first {
            fs::write(spool.join("chat1.json"), &capture).unwrap();
            assert!(e.run_until_idle().unwrap().errors.is_empty());
            let report = e.import(std::slice::from_ref(&export)).unwrap();
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        } else {
            let report = e.import(std::slice::from_ref(&export)).unwrap();
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
            fs::write(spool.join("chat1.json"), &capture).unwrap();
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        let (texts, stored) = shown(&w);
        // Both arrivals stay stored: six Takeout messages, ten captured.
        assert_eq!(stored, 16);
        // The two paired turns show from the Takeout; "continue" occurs
        // twice in the capture, so neither of its turns is matched.
        assert_eq!(
            texts,
            [
                "continue",
                "continue",
                "continue",
                "even more",
                "first\n  question",
                "more",
                "more",
                "reply\none",
                "reply three",
                "reply two",
                "second",
                "third",
            ]
        );
        assert_eq!(
            w.count(
                "SELECT count(*) AS n FROM message WHERE duplicate_of LIKE 'gemini-app:chat1~%'
                 AND duplicate_reason IS NOT NULL"
            ),
            4
        );
        results.push(texts);
    }
    assert_eq!(results[0], results[1]);
}
