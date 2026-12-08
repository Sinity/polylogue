use super::*;
use command_surface::{FailureKind, JsonSchema, OperationDeclarations, OperationSpec, ToolFamily};
use polylogue_model::missing::MissingKind;
use polylogue_model::{ReadPosition, Timestamp, read::*};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
#[derive(Serialize, Deserialize, JsonSchema)]
struct Arguments {
    selection: String,
    view: Option<View>,
}
fn read_table() -> Arc<OperationDeclarations> {
    let mut declarations = OperationDeclarations::builder("polylogue", Default::default());
    declarations
        .declare_tool(ToolFamily {
            name: "read".into(),
            description: "Read a synthetic record".into(),
            open_world: false,
            idempotent: true,
        })
        .unwrap();
    let mut spec = OperationSpec::request(
        "read",
        &["read"],
        "read",
        "Read a synthetic record",
        "Test shared frame integration",
    );
    spec.http_route = Some("/api/v1/read".into());
    spec.failures = vec![FailureKind::BadRequest];
    declarations
        .declare::<Arguments, Value>(spec, |answer, _| answer.to_string())
        .unwrap();
    declarations.finish()
}
fn page() -> ReadPage {
    ReadPage {
        format: Format::Html,
        snapshot: ReadPageSnapshot {
            incomplete: Vec::new(),
            query: format!("query:{}", "a".repeat(64)),
            ran_at: Timestamp::from_unix_ms(0).unwrap(),
            read_position: ReadPosition {
                index_instance: "synthetic".into(),
                index: 4,
                inputs: 7,
                authored: 2,
                queries: 1,
            },
            missing: vec![Missing::counted(MissingKind::SearchText, 3, false)],
        },
        document: ReadDocument {
            header: ReadHeader {
                target: "session:test:session".into(),
                view: View::Transcript,
                title: ValueState::known("Synthetic <title>".into()),
                kind: HeaderKind::Record {
                    record_type: "test".into(),
                },
                figures: vec![],
                zone: None,
                snapshot: None,
                options: None,
            },
            items: vec![ReadItem {
                source: Source::record("block:test:session:message#0"),
                kind: ItemKind::Text {
                    text: "<script>archived()</script>".into(),
                },
            }],
            footer: ReadFooter::default(),
        },
    }
}
#[test]
fn typed_page_shares_the_frame_and_says_what_is_missing() {
    let table = read_table();
    let request = RunnableRequest::new(
        "read",
        json!({"selection":"session:test:session","view":"transcript","cursor":"old"}),
        "synthetic",
    );
    let output = read(&page(), &table, &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! { "strip words" });
    assert!(output.contains("/assets/shell.js"));
    assert!(output.contains("/assets/tokens.css"));
    assert!(output.contains("&lt;script&gt;"));
    assert!(!output.contains("<script>archived"));
    // The strip carries the daemon's status words, as its caller read them.
    assert!(output.contains("role=\"status\">strip words<"), "{output}");
    assert!(output.contains("data-state=\"behind\""));
    assert!(output.contains("3 texts are not in the search index yet"));
    assert!(output.contains("polylogue read --request"));
    assert!(output.contains("Read view"));
}
#[test]
fn a_page_over_current_data_shows_no_notice() {
    let request = RunnableRequest::new(
        "read",
        json!({"selection":"session:test:session","view":"transcript"}),
        "synthetic",
    );
    let mut current = page();
    current.snapshot.missing.clear();
    let output = read(&current, &read_table(), &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! { "strip words" });
    assert!(!output.contains("data-state=\"behind\""));
}
#[test]
fn continuation_encodes_the_complete_ready_call_without_decoding_its_cursor() {
    let call = RunnableRequest {
        cursor: Some("sealed +λ&?".into()),
        ..RunnableRequest::new(
            "read",
            json!({"selection":"session:test:session","alternate":["en","de"],"flag":false}),
            "synthetic",
        )
    };
    let url = crate::ready::http_url(&read_table(), &call).unwrap();
    let fields = url_parameters(&url);
    assert_eq!(fields["cursor"], "sealed +λ&?");
    let args: Value = serde_json::from_str(&fields["arguments"]).unwrap();
    assert_eq!(args, call.arguments);
}
#[test]
fn continuation_links_use_service_calls_instead_of_template_cursor_state() {
    let mut page = page();
    page.document.footer.next = Some(ReadyCall {
        request: RunnableRequest {
            cursor: Some("sealed".into()),
            ..RunnableRequest::new(
                "read",
                json!({"selection":"session:test:session"}),
                "synthetic",
            )
        },
    });
    let output = paging(&page, &read_table()).unwrap().into_string();
    assert_eq!(
        output,
        "<nav class=\"paging\" aria-label=\"Content pages\"><a href=\"/api/v1/read?operation=read&amp;arguments=%7B%22selection%22%3A%22session%3Atest%3Asession%22%7D&amp;request_id=synthetic&amp;cursor=sealed\" rel=\"next\">Next</a></nav>"
    );
}

#[test]
fn typed_lineage_issues_keep_unknowns_and_evidence_in_html_and_terminal() {
    let mut page = page();
    page.document.items =
        vec![
        ReadItem {
            source: Source::record("session:codex:c"),
            kind: ItemKind::Indicator {
                indicator: IndicatorKind::LinkIssue,
                text:
                    "missing_branch_point · parent codex:p · child codex:c · native.<field> · <unknown>"
                        .into(),
                expand: None,
            },
        },
        ReadItem {
            source: Source::record("session:codex:p"),
            kind: ItemKind::Card {
                card: Box::new(Card::LinkNode {
                    reference: "session:codex:p".into(),
                    lineage: Some(Box::new(polylogue_model::read::SessionLineage {
                        root:None,depth:None,root_pending:true,
                        issue:Some(polylogue_model::read::LineageIssue::MissingParent {
                            child:polylogue_model::SessionId::parse("codex:p").unwrap(),
                            parent:polylogue_model::SessionId::parse("codex:<missing>").unwrap(),
                        }),
                    })),
                    title: ValueState::Unknown {
                        reason: Some("not stored".into()),
                    },
                    parents: vec![],
                    own_messages: ValueState::known(0),
                    inherited_messages: ValueState::Unknown {
                        reason: Some("missing branch point".into()),
                    },
                    own_cost: ValueState::NotRecorded,
                    tree_cost: ValueState::default(),
                    asked: false,
                    open: None,
                }),
            },
        },
    ];
    let mut output = vec![];
    crate::encode_document(
        &page.document,
        crate::Format::Html,
        crate::EncodeOptions::default(),
        &mut output,
    )
    .unwrap();
    let mut text = Vec::new();
    crate::encode_document(
        &page.document,
        crate::Format::Terminal,
        crate::EncodeOptions::default(),
        &mut text,
    )
    .unwrap();
    let text = String::from_utf8(text).unwrap();
    for line in [
        "· missing_branch_point · parent codex:p · child codex:c · native.<field> · <unknown>",
        "↳ session:codex:p · unknown (not stored) · parents  · 0 own + unknown (missing branch point) inherited · cost not recorded own / unknown tree",
        "root pending · parent codex:<missing> of codex:p is not available",
    ] {
        assert!(text.lines().any(|actual| actual == line), "{line}: {text}");
    }
    let html = String::from_utf8(output).unwrap();
    for fragment in [
        "<aside class=\"indicator\" data-kind=\"link_issue\">· missing_branch_point · parent codex:p · child codex:c · native.&lt;field&gt; · &lt;unknown&gt;</aside>",
        "<h3>session:codex:p · <span class=\"value-state\" data-state=\"unknown\">unknown (not stored)</span></h3>",
        "<p>root pending · parent codex:&lt;missing&gt; of codex:p is not available</p>",
        "<p><span class=\"value-state\" data-state=\"known\">0</span> own + <span class=\"value-state\" data-state=\"unknown\">unknown (missing branch point)</span> inherited · cost <span class=\"value-state\" data-state=\"not-recorded\">not recorded</span> own / <span class=\"value-state\" data-state=\"unknown\">unknown</span> tree</p>",
    ] {
        assert!(html.contains(fragment), "{fragment}: {html}");
    }
}

fn url_parameters(url: &str) -> std::collections::BTreeMap<String, String> {
    fn decode(text: &str) -> String {
        let mut bytes = vec![];
        let mut input = text.as_bytes().iter().copied();
        while let Some(byte) = input.next() {
            if byte == b'%' {
                let digits = [input.next().unwrap(), input.next().unwrap()];
                bytes.push(u8::from_str_radix(std::str::from_utf8(&digits).unwrap(), 16).unwrap());
            } else {
                bytes.push(byte);
            }
        }
        String::from_utf8(bytes).unwrap()
    }
    url.split_once('?')
        .unwrap()
        .1
        .split('&')
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap();
            (decode(key), decode(value))
        })
        .collect()
}
#[test]
fn copied_current_invocation_preserves_controls_as_valid_json_escapes() {
    let table = read_table();
    let request = RunnableRequest::new(
        "read",
        json!({"selection":"messages where text:'\u{9b}\u{202e}'","view":"transcript"}),
        "synthetic",
    );
    let output = read(&page(), &table, &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! { "strip words" });
    assert!(!output.contains('\u{9b}'));
    assert!(!output.contains('\u{202e}'));
    assert!(output.contains("\\u009b"));
    assert!(output.contains("\\u202e"));
    assert!(!output.contains("\\x9b"));
    let copied: Value = output
        .split("data-copy=\"")
        .skip(1)
        .find_map(|attribute| {
            let encoded = attribute.split_once('"')?.0;
            let decoded = encoded
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            let target: Value = serde_json::from_str(&decoded).ok()?;
            (target["label"] == "page").then_some(target)
        })
        .expect("page command copy target");
    let command = copied["forms"][0]["text"].as_str().unwrap();
    let shell = std::process::Command::new("sh")
        .args(["-c", &format!("printf '%s\\0' {command}")])
        .output()
        .unwrap();
    assert!(shell.status.success());
    let words = shell
        .stdout
        .strip_suffix(&[0])
        .unwrap()
        .split(|byte| *byte == 0)
        .map(|word| String::from_utf8(word.to_vec()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(words[0], "polylogue");
    let parsed = table.parse_cli(&words[1..], "unused").unwrap();
    assert_eq!(parsed.request, request);
    // The MCP call beside it is the tool's name and arguments that parse
    // back to the same request.
    let call = output
        .split("data-copy=\"")
        .skip(1)
        .find_map(|attribute| {
            let decoded = attribute
                .split_once('"')?
                .0
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            let target: Value = serde_json::from_str(&decoded).ok()?;
            (target["forms"][0]["label"] == "MCP call")
                .then(|| target["forms"][0]["text"].as_str().unwrap().to_owned())
        })
        .expect("page MCP call copy target");
    let (tool, arguments) = call.split_once(' ').unwrap();
    let arguments: Value = serde_json::from_str(arguments).unwrap();
    assert_eq!(
        table.parse_mcp_call(tool, arguments).unwrap().arguments,
        request.arguments
    );
}

/// The view links of a page whose header is `target` of `kind`, read in `view`.
fn offered_views(target: &str, kind: HeaderKind, view: View) -> Vec<String> {
    let mut page = page();
    page.document.header.target = target.into();
    page.document.header.kind = kind;
    page.document.header.view = view;
    let request = RunnableRequest::new(
        "read",
        json!({"selection": target, "view": view.name()}),
        "synthetic",
    );
    let output = read(&page, &read_table(), &request, |view| {
        Ok(format!("/view/{view}"))
    })
    .unwrap()
    .render(&maud::html! {});
    output
        .split("href=\"/view/")
        .skip(1)
        .map(|rest| rest.split_once('"').unwrap().0.to_owned())
        .collect()
}

#[test]
fn the_view_switcher_offers_only_views_the_target_can_be_read_in() {
    let record = || HeaderKind::Record {
        record_type: "test".into(),
    };
    assert_eq!(
        offered_views("session:test:session", record(), View::Transcript),
        [
            "transcript",
            "dialogue",
            "overview",
            "context",
            "tree",
            "changes",
            "live",
            "raw"
        ]
    );
    assert_eq!(
        offered_views("message:test:session:message", record(), View::Transcript),
        ["transcript", "dialogue", "context", "raw", "trace"]
    );
    assert_eq!(
        offered_views(
            "document:test:doc",
            HeaderKind::Document {
                purpose: ValueState::NotRecorded,
                author: ValueState::NotRecorded,
            },
            View::Transcript
        ),
        ["transcript", "raw"]
    );
    assert_eq!(
        offered_views(
            &format!("query:{}", "a".repeat(64)),
            HeaderKind::Query {
                query: "sessions".into()
            },
            View::Dialogue
        ),
        ["transcript", "dialogue"]
    );
    // One view is no choice: the switcher is left out.
    assert_eq!(
        offered_views("annotation:n1@n1", record(), View::Transcript),
        Vec::<String>::new()
    );
    // The view a page was read in stays offered, so the switcher marks it.
    assert_eq!(
        offered_views("annotation:n1@n1", record(), View::Overview),
        ["transcript", "overview"]
    );
}

#[test]
fn the_query_field_shows_the_selection_as_sent_and_only_a_session_has_places() {
    let request = RunnableRequest::new(
        "read",
        json!({"selection": "messages where \"rate limit\"", "view": "transcript"}),
        "synthetic",
    );
    let output = read(&page(), &read_table(), &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! { "strip words" });
    assert!(
        output.contains("value=\"messages where &quot;rate limit&quot;\""),
        "{output}"
    );
    // The synthetic page is a session reading.
    assert!(output.contains("<nav class=\"read-jumps\""), "{output}");
    assert!(
        output.contains("<a href=\"/s/test%3Asession?view=transcript&amp;last=20\">Latest</a>"),
        "{output}"
    );
    let mut message = page();
    message.document.header.target = "message:test:session:message".into();
    let output = read(&message, &read_table(), &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! { "strip words" });
    assert!(!output.contains("read-jumps"), "{output}");
}

/// A reading of a query's rows is headed by the question as it was asked;
/// the query's reference is the page's handle beside the footer line, and
/// the view belongs to Search.
#[test]
fn a_reading_of_a_query_is_headed_by_the_question_as_asked() {
    let reference = format!("query:{}", "a".repeat(64));
    let mut page = page();
    page.document.header.target = reference.clone();
    page.document.header.title = ValueState::NotApplicable;
    let request = RunnableRequest::new(
        "read",
        json!({"selection": "messages where \"rate limit\"", "view": "transcript"}),
        "synthetic",
    );
    let output = read(&page, &read_table(), &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! {});
    assert!(
        output.contains("<h1><code>messages where &quot;rate limit&quot;</code></h1>"),
        "{output}"
    );
    assert!(
        output.contains("<title>messages where &quot;rate limit&quot; · Polylogue</title>"),
        "{output}"
    );
    assert!(!output.contains(&format!("<h1>{reference}")), "{output}");
    assert!(
        output.contains(&format!("<p>Result: <code>{reference}</code></p>")),
        "{output}"
    );
    assert!(
        output.contains("<a href=\"/search\" data-go=\"s\" aria-current=\"page\">Search</a>"),
        "{output}"
    );
    // Asked by its reference, the reading has no other words for it.
    let request = RunnableRequest::new(
        "read",
        json!({"selection": reference, "view": "transcript"}),
        "synthetic",
    );
    let output = read(&page, &read_table(), &request, |_| Ok("/rows".into()))
        .unwrap()
        .render(&maud::html! {});
    assert!(
        output.contains(&format!("<h1>{reference}</h1>")),
        "{output}"
    );
}
