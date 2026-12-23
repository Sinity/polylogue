use super::*;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn cell(body: &str, app: Option<&str>) -> String {
    let caption = match app {
        Some(id) => format!(
            "Products:<br>&emsp;Gemini Apps<br>Details:<br>&emsp;{APP}{id}: <a href=\"{APP}{id}\">{APP}{id}</a><br>"
        ),
        None => "Products:<br>&emsp;Gemini Apps<br>".into(),
    };
    format!(
        "<div class=\"outer-cell mdl-cell\"><div class=\"mdl-grid\"><div class=\"header-cell\"><p>Gemini Apps<br></p></div>\
         <div class=\"content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1\">{body}</div>\
         <div class=\"content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1 mdl-typography--text-right\"></div>\
         <div class=\"content-cell mdl-cell mdl-cell--12-col mdl-typography--caption\">{caption}</div></div></div>"
    )
}

#[test]
fn prompts_group_into_their_conversation_oldest_first() {
    let html = format!(
        "<html><body>{}{}{}</body></html>",
        cell(
            "Prompted\u{a0}and then?<br>Jul 27, 2026, 11:00:00\u{202f}PM CEST<br><p>Then <strong>this</strong> &amp; that.</p>",
            Some("abc123")
        ),
        cell(
            "Prompted\u{a0}first question<br>Attached 1 file.<br>-&nbsp;<a href=\"notes.txt\">notes.txt</a><br>Jul 27, 2026, 10:59:30\u{202f}PM CEST<br><ul><li>one</li><li>two</li></ul>",
            Some("abc123")
        ),
        cell(
            "Used\u{a0}a Gem<br>Jul 26, 2026, 9:00:00\u{202f}AM CEST<br>",
            None
        ),
    );
    let step = crate::export::fixture::parse(
        &mut open(Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap();
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].text(), "first question");
    assert!(matches!(&msgs[0].blocks[1], Block::File(a) if a.name.as_deref() == Some("notes.txt")));
    assert_eq!(msgs[1].text(), "- one\n- two");
    assert_eq!(msgs[2].text(), "and then?");
    assert_eq!(msgs[2].parent, Some(msgs[1].id.clone()));
    assert_eq!(msgs[3].text(), "Then this & that.");
    // A reply follows its prompt, and a prompt follows the conversation's
    // previous reply.
    assert_eq!(msgs[0].parent, None);
    assert_eq!(msgs[1].parent, Some(msgs[0].id.clone()));
    assert_eq!(msgs[3].parent, Some(msgs[2].id.clone()));
    for msg in &msgs {
        assert_eq!(msg.session.native().as_str(), "abc123");
    }
    // 2026-07-27 20:59:30 UTC.
    assert_eq!(msgs[0].at.unwrap().unix_ms(), 1_785_185_970_000);
    let activity = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "activity")
        .unwrap();
    assert_eq!(activity.event.data["verb"], "Used");
    assert_eq!(step.counts.records, 3);
}

/// Entries of two conversations alternate in one page: each keeps its own
/// parents, an activity follows its conversation's latest message, and every
/// row cites its whole entry.
#[test]
fn interleaved_conversations_keep_their_own_order_and_entries() {
    let cells = [
        cell(
            "Prompted&nbsp;a later<br>Jan 1, 2026, 10:03:00 AM UTC<br>a reply2",
            Some("a"),
        ),
        cell(
            "Used&nbsp;a Gem<br>Jan 1, 2026, 10:01:30 AM UTC<br>",
            Some("a"),
        ),
        cell(
            "Prompted&nbsp;b first<br>Jan 1, 2026, 10:01:00 AM UTC<br>b reply1",
            Some("b"),
        ),
        cell(
            "Prompted&nbsp;a first<br>Jan 1, 2026, 10:00:00 AM UTC<br>a reply1",
            Some("a"),
        ),
    ];
    let html = cells.concat();
    let output = crate::export::fixture::parse(
        &mut open(Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap()
    .output;
    let rows: Vec<_> = output
        .messages
        .iter()
        .filter(|row| row.message.session.native().as_str() == "a")
        .collect();
    let texts: Vec<_> = rows.iter().map(|row| row.message.text()).collect();
    assert_eq!(texts, ["a first", "a reply1", "a later", "a reply2"]);
    assert_eq!(rows[2].message.parent, Some(rows[1].message.id.clone()));
    for (row, entry) in rows.iter().zip([3, 3, 0, 0]) {
        assert_eq!(html[row.offset as usize..row.end as usize], cells[entry]);
    }
    let activity = &output
        .events
        .iter()
        .find(|row| row.event.kind == "activity")
        .unwrap()
        .event;
    assert_eq!(activity.after, Some(rows[1].message.id.clone()));
    let (start, end) = activity.range.unwrap();
    assert_eq!(html[start as usize..end as usize], cells[1]);
}

#[test]
fn a_nested_reply_and_links_outside_the_caption_keep_an_unlinked_turn_separate() {
    let html = cell(
        "Prompted a question<br>Jul 27, 2026, 10:59:30 PM CEST<br>\
         <div title=\"literal </div>\">First paragraph</div><!-- </div> -->\
         <p>Quoted https://gemini.google.com/app/reply</p>",
        None,
    )
    .replace(
        "mdl-typography--text-right\"></div>",
        "mdl-typography--text-right\">https://gemini.google.com/app/unrelated</div>",
    );
    let step = crate::export::fixture::parse(
        &mut open(Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap();
    let [prompt, reply] = step.output.messages.as_slice() else {
        panic!("expected one prompt and one reply");
    };
    assert!(
        prompt
            .message
            .session
            .native()
            .as_str()
            .starts_with("entry-")
    );
    assert_eq!(reply.message.session, prompt.message.session);
    assert_eq!(
        reply.message.text(),
        "First paragraph\nQuoted https://gemini.google.com/app/reply"
    );
}

#[test]
fn conflicting_adjacent_links_or_caption_ids_leave_the_turn_unlinked() {
    let content = r#"<div class="outer-cell mdl-cell"><div class="mdl-typography--body-1">Prompted a question<br>Jul 27, 2026, 10:59:30 PM CEST<br><div>Reply.</div><a href="https://gemini.google.com/app/quoted">Quoted reply link.</a></div>"#;
    for (links, expected) in [
        (
            r#"<a title="href=&quot;wrong&quot;" href="https://gemini.google.com/app/real">Link</a><a href="https://gemini.google.com/app/real">Copy</a>"#,
            Some("real"),
        ),
        (
            r#"<a href="https://gemini.google.com/app/real">Link</a><a href="https://gemini.google.com/app/other">Other</a>"#,
            None,
        ),
        (
            r#"<a href="https://gemini.google.com/app/real">Link</a><div class="mdl-typography--caption">https://gemini.google.com/app/other</div>"#,
            None,
        ),
    ] {
        let html = format!("{content}{links}</div>");
        let step = crate::export::fixture::parse(
            &mut open(Path::new("MyActivity.html")).unwrap(),
            html.as_bytes(),
        )
        .unwrap();
        let id = step.output.sessions[0].id.native().as_str();
        if let Some(expected) = expected {
            assert_eq!(id, expected);
        } else {
            assert!(id.starts_with("entry-"), "{id}");
        }
        assert_eq!(step.output.messages.len(), 2);
    }
}

#[test]
fn times_parse_and_unknown_zones_stay_unknown() {
    assert_eq!(
        parse_time("Jan 1, 2026, 12:00:00\u{202f}AM UTC")
            .unwrap()
            .unix_ms(),
        1_767_225_600_000
    );
    assert!(parse_time("Jan 1, 2026, 12:00:00 AM XYZ").is_none());
    assert!(recognize(
        Path::new("/t.zip!/Takeout/My Activity/Gemini Apps/MyActivity.html"),
        b"<html>"
    ));
}

#[test]
fn malformed_civil_dates_stay_unknown_without_panics() {
    for text in [
        "Feb 31, 2026, 12:00:00 AM UTC",
        "Jan 0, 2026, 12:00:00 AM UTC",
        "Jan 1, 9223372036854775807, 12:00:00 AM UTC",
        "Jan 1, -9223372036854775808, 12:00:00 AM UTC",
        "Jan 1, 2026, 9223372036854775807:00:00 PM UTC",
        "Jan 1, 2026, 0:00:00 AM UTC",
        "Jan 1, 2026, 12:60:00 AM UTC",
    ] {
        assert!(
            matches!(std::panic::catch_unwind(|| parse_time(text)), Ok(None)),
            "{text}"
        );
    }
}

#[test]
fn unknown_and_equal_times_keep_stable_order_and_conversation_links() {
    let html = format!(
        "<html>{}{}{}{}</html>",
        cell(
            "Prompted&nbsp;known first<br>Jan 1, 2026, 12:00:00 AM UTC<br>reply",
            Some("a")
        ),
        cell(
            "Prompted&nbsp;unknown<br>uncertain zone<br>reply",
            Some("unknown")
        ),
        cell(
            "Prompted&nbsp;known second<br>Jan 1, 2026, 12:00:00 AM UTC<br>reply",
            Some("b")
        ),
        format_args!("{CELL}\">no body</div>")
    );
    let step = crate::export::fixture::parse(
        &mut open(Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap();
    let prompts = step
        .output
        .messages
        .iter()
        .filter(|r| r.message.role == Role::User)
        .collect::<Vec<_>>();
    assert_eq!(
        prompts.iter().map(|r| r.message.text()).collect::<Vec<_>>(),
        ["unknown", "known first", "known second"]
    );
    assert!(prompts[0].message.at.is_none());
    // The entry without a readable date keeps its response as the others do.
    let replies = step
        .output
        .messages
        .iter()
        .filter(|r| r.message.role == Role::Assistant)
        .collect::<Vec<_>>();
    assert_eq!(
        replies.iter().map(|r| r.message.text()).collect::<Vec<_>>(),
        ["reply", "reply", "reply"]
    );
    // Each prompt and its reply sit in the conversation the caption names.
    for (i, conversation) in ["unknown", "a", "b"].into_iter().enumerate() {
        assert_eq!(prompts[i].message.session.native().as_str(), conversation);
        assert_eq!(replies[i].message.session.native().as_str(), conversation);
        assert_eq!(
            replies[i].message.parent,
            Some(prompts[i].message.id.clone())
        );
    }
    assert_eq!(step.counts.records, 4);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
}

#[test]
fn source_local_zone_is_kept_and_ambiguous_zone_unknown() {
    use polylogue_model::{Precision, TimeQuality};
    let html = format!(
        "<html><body>{}{}</body></html>",
        cell(
            "Prompted q<br>Jul 27, 2026, 10:59:30 PM CEST<br><p>a</p>",
            Some("zone")
        ),
        cell(
            "Prompted unknown<br>Jul 27, 2026, 10:59:30 PM CST<br><p>b</p>",
            Some("ambiguous")
        )
    );
    let step = crate::export::fixture::parse(
        &mut open(Path::new("MyActivity.html")).unwrap(),
        html.as_bytes(),
    )
    .unwrap();
    let known = step
        .output
        .messages
        .iter()
        .find(|r| r.message.session.native().as_str() == "zone")
        .unwrap();
    assert_eq!(known.message.at.unwrap().unix_ms(), 1785185970000);
    assert_eq!(known.message.at_quality, TimeQuality::Intrinsic);
    assert_eq!(known.message.at_precision, Some(Precision::Second));
    assert_eq!(
        known.message.attrs["activity_time"],
        "Jul 27, 2026, 10:59:30 PM CEST"
    );
    let unknown = step
        .output
        .messages
        .iter()
        .find(|r| r.message.session.native().as_str() == "ambiguous")
        .unwrap();
    assert_eq!(unknown.message.at, None);
    assert_eq!(unknown.message.at_quality, TimeQuality::Unknown);
    assert_eq!(
        unknown.message.attrs["activity_time"],
        "Jul 27, 2026, 10:59:30 PM CST"
    );
}

#[test]
fn takeouts_with_different_zone_text_give_one_copy() {
    // One turn, exported once where the zone name resolves (CEST) and once
    // where it is ambiguous (CST, which stays unknown): the turn's text,
    // not its time's text, names it.
    let export = |time: &str, app: Option<&str>| {
        let html = format!(
            "<html><body>{}</body></html>",
            cell(
                &format!("Prompted\u{a0}a question<br>{time}<br><p>an answer</p>"),
                app
            )
        );
        crate::export::fixture::parse(
            &mut open(Path::new("MyActivity.html")).unwrap(),
            html.as_bytes(),
        )
        .unwrap()
    };
    let ids = |step: &crate::parse::ParseStep| -> Vec<String> {
        step.output
            .messages
            .iter()
            .map(|row| {
                assert_eq!(row.id_kind, polylogue_model::IdKind::Content);
                row.message.id.to_string()
            })
            .collect()
    };
    for app in [Some("abc123"), None] {
        let resolved = export("Jul 27, 2026, 10:59:30\u{202f}PM CEST", app);
        let unresolved = export("Jul 27, 2026, 9:59:30\u{202f}PM CST", app);
        assert!(resolved.output.messages[0].message.at.is_some());
        assert!(unresolved.output.messages[0].message.at.is_none());
        assert_eq!(ids(&resolved).len(), 2);
        assert_eq!(ids(&resolved), ids(&unresolved), "{app:?}");
        assert_eq!(
            resolved.output.sessions[0].id,
            unresolved.output.sessions[0].id
        );
    }
}

#[test]
fn a_link_quoted_in_the_prompt_does_not_name_the_conversation() {
    let html = cell(
        &format!("Prompted\u{a0}see {APP}quoted<br>Jul 27, 2026, 10:59:30\u{202f}PM CEST<br>ok"),
        Some("real1"),
    );
    assert_eq!(entry(&html).unwrap().conversation.as_deref(), Some("real1"));
    let html = cell(
        &format!("Prompted\u{a0}see {APP}quoted<br>Jul 27, 2026, 10:59:30\u{202f}PM CEST<br>ok"),
        None,
    );
    assert_eq!(entry(&html).unwrap().conversation, None);
}

#[test]
fn tags_are_named_up_to_any_whitespace() {
    for tag in ["<br\n>", "<br\t>", "<br\r\n>", "<br >", "<br/>"] {
        assert_eq!(html_text(&format!("one{tag}two")), "one\ntwo", "{tag:?}");
    }
}

#[test]
fn every_break_spelling_separates_prompt_date_and_reply() {
    for br in ["<br>", "<br/>", "<br />", "<BR>", "<Br >"] {
        let html = cell(
            &format!("Prompted question{br}Jan 1, 2026, 12:00:00 AM UTC{br}<p>the reply</p>"),
            None,
        );
        let activity = entry(&html).unwrap();
        assert_eq!(activity.prompt, "question", "{br}");
        assert_eq!(activity.response, "the reply", "{br}");
        assert_eq!(activity.at.unwrap().unix_ms(), 1_767_225_600_000, "{br}");
    }
}

#[test]
fn an_explicit_numeric_offset_resolves_the_instant() {
    // 2025-12-31T18:30:00Z
    for text in [
        "Jan 1, 2026, 12:00:00 AM GMT+05:30",
        "Jan 1, 2026, 12:00:00 AM GMT+5:30",
        "Jan 1, 2026, 12:00:00 AM UTC+0530",
    ] {
        assert_eq!(
            parse_time(text).unwrap().unix_ms(),
            1_767_205_800_000,
            "{text}"
        );
    }
    assert_eq!(
        parse_time("Jan 1, 2026, 12:00:00 AM GMT-8")
            .unwrap()
            .unix_ms(),
        1_767_254_400_000
    );
    for text in [
        "Jan 1, 2026, 12:00:00 AM GMT+15",
        "Jan 1, 2026, 12:00:00 AM GMT+05:60",
        "Jan 1, 2026, 12:00:00 AM GMT+",
        "Jan 1, 2026, 12:00:00 AM GMT05:30",
    ] {
        assert!(parse_time(text).is_none(), "{text}");
    }
}
