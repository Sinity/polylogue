//! The frame every view shares: the navigation marks the view's section,
//! and the status strip carries the words `status --line` prints.
use super::*;

/// The labels of the navigation entries marked as the current section.
fn current_sections(html: &str) -> Vec<&str> {
    html_elements(html, "<a href=", "</a>")
        .into_iter()
        .filter(|link| link.contains("data-go=") && link.contains("aria-current=\"page\""))
        .map(|link| {
            link.strip_suffix("</a>")
                .and_then(|link| link.rsplit_once('>'))
                .unwrap()
                .1
        })
        .collect()
}

/// What the status strip says before its key hints.
fn strip(html: &str) -> &str {
    let (_, rest) = html
        .split_once("<div class=\"status-strip\" role=\"status\">")
        .unwrap();
    rest.split_once("<span class=\"keys\">").unwrap().0
}

#[test]
fn every_view_marks_its_section_and_shows_the_status_line() {
    let r = reader();
    r.w.wait_for(|status| status["store"]["messages"] == 1);
    // The status reply's one-line form, which `polylogue status --line` prints.
    let status = crate::test_daemon::Call::new("status", serde_json::json!({})).answer(&r.w.daemon);
    let headline = &status.value().unwrap()["headline"];
    let (line, state) = (
        headline["line"].as_str().unwrap(),
        headline["state"].as_str().unwrap(),
    );
    assert!(!line.is_empty());
    rt().block_on(async {
        let session = "/s/claude-code%3As1";
        for (path, section) in [
            ("/", vec!["Home"]),
            ("/search?q=sessions", vec!["Search"]),
            ("/cost", vec!["Cost"]),
            (session, vec![]),
            ("/nosuch", vec![]),
        ] {
            let (_, _, body) = send_html(&r, path).await;
            assert_eq!(current_sections(&body), section, "{path}");
            assert_eq!(
                strip(&body),
                format!(
                    "<span class=\"daemon-state\" data-headline=\"{state}\">{}</span>",
                    polylogue_render::html::escape(line)
                ),
                "{path}"
            );
        }
    });
}
