//! What the web reader's page shows for stored content, and which controls
//! it offers. Expected markup is written by hand.
use super::*;
use crate::tests::read_commands;
use polylogue_model::{Author, MessageId, SessionId};
use serde_json::json;

const MESSAGE: &str = "test:session:message";

fn message_source(block: Option<u64>) -> Source {
    let message = MessageId::parse(MESSAGE).unwrap();
    match block {
        Some(ordinal) => Source::block(
            &message,
            &SessionId::parse("test:session").unwrap(),
            ordinal,
            false,
        ),
        None => Source::record(format!("message:{MESSAGE}")),
    }
}

fn page(items: Vec<ReadItem>) -> ReadDocument {
    ReadDocument {
        header: ReadHeader {
            target: "session:test:session".into(),
            view: View::Transcript,
            title: ValueState::NotRecorded,
            kind: HeaderKind::Record {
                record_type: "test".into(),
            },
            figures: vec![],
            zone: None,
            snapshot: None,
            options: None,
        },
        items,
        footer: ReadFooter::default(),
    }
}

/// The sections of a reader page, without the wrapper every item has.
fn reader(items: Vec<ReadItem>) -> Vec<String> {
    reader_items(&page(items), Some(read_commands()))
        .unwrap()
        .into_iter()
        .map(|section| {
            let section = section.into_string();
            let inner = section.split_once('>').unwrap().1;
            inner.strip_suffix("</section>").unwrap().to_owned()
        })
        .collect()
}

/// The same item in an export.
fn export(item: &ReadItem) -> String {
    let section = Export::default()
        .item(item, &jiff::tz::TimeZone::UTC, Some(read_commands()))
        .unwrap()
        .into_string();
    let inner = section.split_once('>').unwrap().1;
    inner.strip_suffix("</section>").unwrap().to_owned()
}

fn call(input: Option<serde_json::Value>, output: Option<&str>) -> ReadItem {
    ReadItem {
        source: message_source(Some(1)),
        kind: ItemKind::Call {
            call: Box::new(CallItem {
                orphan: false,
                call_id: Some("c1".into()),
                tool: ValueState::known("Bash".into()),
                target: ValueState::known("ls".into()),
                action: Default::default(),
                outcome: ValueState::known("ok".into()),
                exit: None,
                duration_ms: ValueState::default(),
                error_line: None,
                input,
                output: output.map(str::to_owned),
                output_excerpt: None,
                output_file: None,
                result_source: None,
                child: None,
                edit: None,
            }),
        },
    }
}

fn message_header(annotations: Vec<AnnotationMark>) -> ReadItem {
    ReadItem {
        source: message_source(None),
        kind: ItemKind::MessageHeader {
            header: Box::new(MessageHeader {
                role: polylogue_model::Role::Assistant,
                time: TimeValue::unknown(),
                author: ValueState::known("model".into()),
                model: ValueState::NotRecorded,
                annotations,
                alternate: None,
                inherited: false,
                branch: BranchState::Active,
                context: None,
            }),
        },
    }
}

fn text(text: &str) -> ReadItem {
    ReadItem {
        source: message_source(Some(0)),
        kind: ItemKind::Text { text: text.into() },
    }
}

#[test]
fn a_link_the_browser_cannot_follow_shows_its_text_and_destination() {
    let shown = export(&text(
        "[report](sandbox:/mnt/data/report.md) ![chart](attachment:file-1) [empty]() [ok](https://example.test/a)",
    ));
    assert_eq!(
        shown,
        concat!(
            "<div class=\"archived-text\"><p>",
            "<span class=\"unlinked\">report</span> <code class=\"unlinked-target\">sandbox:/mnt/data/report.md</code> ",
            "<span class=\"unlinked\">chart</span> <code class=\"unlinked-target\">attachment:file-1</code> ",
            "<span class=\"unlinked\">empty</span> ",
            "<a href=\"https://example.test/a\">ok</a></p>\n</div>"
        )
    );
    assert!(!shown.contains("href=\"#\""));
}

#[test]
fn a_tool_call_with_nothing_under_it_is_a_line_that_links_to_its_input_and_output() {
    let collapsed = call(None, None);
    let line =
        "▸ Bash  <code>ls</code>  <span class=\"value-state\" data-state=\"known\">ok</span>";
    assert_eq!(
        reader(vec![collapsed.clone()]),
        [format!(
            "<p class=\"tool-call\">{line}  <a href=\"/m/test%3Asession%3Amessage?show=tools%3Afull\">input and output</a></p>"
        )]
    );
    // An export has no reader to link to.
    assert_eq!(
        export(&collapsed),
        format!("<p class=\"tool-call\">{line}</p>")
    );
    // A call shown with its input and output keeps its disclosure, open.
    assert_eq!(
        reader(vec![call(Some(json!({"command": "ls"})), Some("a.txt"))]),
        [format!(
            "<details class=\"tool-call\" open><summary>{line}</summary><pre class=\"input\">{{\n  &quot;command&quot;: &quot;ls&quot;\n}}</pre><pre class=\"output\">a.txt</pre></details>"
        )]
    );
}

#[test]
fn collapsed_thinking_links_to_the_message_with_its_thinking_shown() {
    let thinking = ReadItem {
        source: message_source(Some(0)),
        kind: ItemKind::Thinking {
            words: ValueState::known(10),
            content: ThinkingContent::Collapsed,
        },
    };
    let words = "thinking (<span class=\"value-state\" data-state=\"known\">10</span> words)";
    assert_eq!(
        reader(vec![thinking.clone()]),
        [format!(
            "<p class=\"thinking\">{words} <a href=\"/m/test%3Asession%3Amessage?show=thinking\">show</a></p>"
        )]
    );
    assert_eq!(
        export(&thinking),
        format!("<p class=\"thinking\">{words}</p>")
    );
}

#[test]
fn a_note_beside_a_message_reads_as_its_text_and_links_to_its_page() {
    let mark = AnnotationMark {
        concurrent_root: None,
        reference: "annotation:n1@n1".into(),
        key: None,
        author: Author::Operator,
        kind: "decision".into(),
        value: json!("First line\n\nsecond \"quoted\" line"),
        open: None,
    };
    let sections = reader(vec![message_header(vec![mark])]);
    assert!(
        sections[0].ends_with(concat!(
            "<aside class=\"note\"><p class=\"meta\">◆ decision · operator · ",
            "<a href=\"/a/annotation%3An1%40n1\">open note</a></p>",
            "<div class=\"archived-text\"><p>First line</p>\n",
            "<p>second \"quoted\" line</p>\n</div></aside>"
        )),
        "{}",
        sections[0]
    );
}

#[test]
fn a_message_header_offers_its_page_its_neighbours_and_copies() {
    let sections = reader(vec![
        message_header(vec![]),
        text("first"),
        text("second"),
        message_header(vec![]),
    ]);
    assert_eq!(
        sections[0],
        concat!(
            "<h2><time>--:--</time> <span class=\"value-state\" data-state=\"known\">model</span></h2>",
            "<nav class=\"message-controls\" aria-label=\"Message\">",
            "<a href=\"/m/test%3Asession%3Amessage\" title=\"message:test:session:message\">Permalink</a> ",
            "<a href=\"/m/test%3Asession%3Amessage?around=3\">In conversation</a> ",
            "<shell-copy data-copy=\"{&quot;label&quot;:&quot;Message&quot;,&quot;forms&quot;:[",
            "{&quot;label&quot;:&quot;text&quot;,&quot;text&quot;:&quot;first\\n\\nsecond&quot;},",
            "{&quot;label&quot;:&quot;reference&quot;,&quot;text&quot;:&quot;message:test:session:message&quot;},",
            "{&quot;label&quot;:&quot;CLI template&quot;,&quot;text&quot;:&quot;polylogue --corpus CHOOSE message:test:session:message read&quot;}]}\">",
            "<button type=\"button\" data-copy-menu=\"\">Copy</button>",
            "<span data-copy-feedback=\"\" role=\"status\" aria-live=\"polite\"></span></shell-copy>",
            "<details><summary>Add note</summary><p>Replace <code>--corpus CHOOSE</code> with this archive's corpus or <code>--archive PATH</code>.</p>",
            "<code class=\"ready-call\">polylogue --corpus CHOOSE message:test:session:message note -</code>",
            "<p>Type your note in the terminal, then press Ctrl-D on a new line. Find it under Notes.</p></details></nav>"
        )
    );
    // A header with no text on the page offers no text to copy.
    assert!(!sections[3].contains("&quot;label&quot;:&quot;text&quot;"));
    // An export has no script for the controls.
    assert_eq!(
        export(&message_header(vec![])),
        concat!(
            "<h2><time>--:--</time> <span class=\"value-state\" data-state=\"known\">model</span></h2>",
            "<code>message:test:session:message</code>"
        )
    );
}

#[test]
fn an_authored_record_reads_as_its_note_with_its_target_and_revisions_linked() {
    let record = ReadItem {
        source: Source::record("request:n1"),
        kind: ItemKind::Other {
            type_name: "authored".into(),
            data: json!({
                "record": {"ref": "request:n1", "prepared": {"effect": {"annotations": [{
                    "id": "n1", "root": "n1", "kind": "decision", "key": null,
                    "value": "Keep the *old* parser.\nIt reads every export.",
                    "author": "operator", "via": "cli",
                    "created_at": "2026-10-07T10:00:00Z",
                    "links": [{"role": "about", "reference": "session:test:session"}],
                }]}}},
                "selection": {"selected": "annotation:n1@n1"},
            }),
        },
    };
    let section = &reader(vec![record.clone()])[0];
    assert!(
        section.starts_with(concat!(
            "<article class=\"note\" aria-current=\"true\">",
            "<p class=\"meta\">◆ decision · operator via cli · <time>2026-10-07 10:00 +00:00</time></p>",
            "<div class=\"archived-text\"><p>Keep the <em>old</em> parser.\nIt reads every export.</p>\n</div>",
            "<ul class=\"note-links\"><li>about <a href=\"/s/test%3Asession\">session:test:session</a></li></ul>",
            "<p class=\"meta\"><a href=\"/search?q=annotations%20where%20root%3An1\">Revisions of this note</a></p>",
            "<details><summary>Withdraw this revision</summary>"
        )),
        "{section}"
    );
    assert!(section.contains("polylogue --corpus CHOOSE annotation:n1@n1 withdraw"));
    let mut stale = record.clone();
    if let ItemKind::Other { data, .. } = &mut stale.kind {
        data["selection"]["selected"] = json!("annotation:n1@n2");
    }
    assert!(!reader(vec![stale])[0].contains(" withdraw"));
    assert!(!export(&record).contains(" withdraw"));
    // A record that holds no annotation stays the record.
    let other = ReadItem {
        source: Source::record("request:d1"),
        kind: ItemKind::Other {
            type_name: "authored".into(),
            data: json!({"record": {"prepared": {"effect": {"annotations": []}}}}),
        },
    };
    assert!(reader(vec![other])[0].starts_with("<details><summary>authored</summary><pre>{"));
}

#[test]
fn a_saved_query_links_its_references_and_shows_a_resave_as_its_command() {
    let item = |item: SavedQueryItem| ReadItem {
        source: Source::record("query:mine"),
        kind: ItemKind::Card {
            card: Box::new(Card::SavedQuery {
                item: Box::new(item),
            }),
        },
    };
    let hash = "a".repeat(64);
    let sections = reader(vec![
        item(SavedQueryItem::Revision(
            polylogue_model::saved_queries::SavedRevision {
                standing: polylogue_model::annotation::RevisionStanding::Current,
                revision: 1,
                reference: "annotation:q1@q1".into(),
                text: "sessions where origin:codex".into(),
                hash: format!("query:{hash}"),
                saved_at: None,
                author: "operator".into(),
            },
        )),
        item(SavedQueryItem::SavedResult(
            polylogue_model::saved_queries::SavedResultSummary {
                registration: None,
                result: "result:r1".into(),
                rows: 3,
                at: serde_json::from_value(json!("2026-10-07T10:00:00Z")).unwrap(),
            },
        )),
        item(SavedQueryItem::Dependent {
            reference: "query:other".into(),
            resave: vec![ReadyCall {
                request: command_surface::RunnableRequest::new(
                    "read",
                    json!({"selection": "query:other", "steps": [{"verb": "save"}]}),
                    "resave",
                ),
            }],
        }),
    ]);
    assert_eq!(
        sections[0],
        format!(
            concat!(
                "<section class=\"read-card\"><p>Revision 1: current · ",
                "<a href=\"/a/annotation%3Aq1%40q1\">annotation:q1@q1</a> · ",
                "<a href=\"/rows?selection=query%3A{hash}&amp;steps=read\">query:{hash}</a>",
                " · operator · time unknown</p>",
                "<p><a href=\"/search?q=sessions%20where%20origin%3Acodex\"><code>sessions where origin:codex</code></a></p></section>"
            ),
            hash = hash
        )
    );
    assert_eq!(
        sections[1],
        concat!(
            "<section class=\"read-card\"><p>Saved result: ",
            "<a href=\"/search?q=result%3A%22r1%22\">result:r1</a> · 3 rows · 2026-10-07 10:00 +00:00</p></section>"
        )
    );
    // A step that writes is a command to run, never a link a GET would refuse.
    assert!(
        sections[2].contains("<code class=\"ready-call\">polylogue --corpus CHOOSE read"),
        "{}",
        sections[2]
    );
    assert!(!sections[2].contains("class=\"ready-call\" href"));
}

#[test]
fn a_piece_that_starts_inside_a_fence_or_a_table_reads_as_it_did_whole() {
    let piece = |text: &str, opens_inside: Option<&str>| ReadItem {
        source: message_source(Some(0)),
        kind: ItemKind::TextPiece {
            text: text.into(),
            position: ItemPlace {
                selection: SelectionLocator {
                    row: 0,
                    record: ReadRecordLocator {
                        kind: ReadRecordKind::Message,
                        ordinal: 0,
                    },
                },
                item: 0,
                character: 40,
                item_hash: polylogue_model::BlobHash::of(b"whole"),
            },
            until: 60,
            total: 60,
            opens_inside: opens_inside.map(str::to_owned),
            heading: None,
        },
    };
    let before = "<p class=\"fragment-position\">… 40 characters of this text came before</p>";
    assert_eq!(
        export(&piece("let b = 2;\n```\nafter\n", Some("```rust\n"))),
        format!(
            "{before}<div class=\"archived-text\"><pre><code class=\"language-rust\">let b = 2;\n</code></pre>\n<p>after</p>\n</div>"
        )
    );
    assert_eq!(
        export(&piece("| 3 | 4 |\n", Some("| a | b |\n|---|---|\n"))),
        format!(
            "{before}<div class=\"archived-text\"><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody>\n<tr><td>3</td><td>4</td></tr>\n</tbody></table>\n</div>"
        )
    );
}
