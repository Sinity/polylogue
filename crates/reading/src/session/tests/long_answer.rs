//! A browser-captured ChatGPT turn whose final answer is longer than one
//! page can carry, read in the dialogue view with no token budget through the
//! reading's page path, following each page's next cursor.
use crate::operation::{Context, Invocation};
use crate::{CompileInput, Error, ReadRequest, ReadServices};
use polylogue_model::read::*;
use polylogue_store::Reader;
use serde_json::{Value, json};
use std::sync::Arc;

const CONVERSATION: &str = "synthetic-long-answer";
const ANSWER_CHARACTERS: usize = 25_000;

/// The final answer: numbered synthetic paragraphs, `ANSWER_CHARACTERS`
/// long, with a non-ASCII character so cuts fall on character boundaries.
fn answer() -> String {
    let mut text = String::new();
    let mut n = 0;
    while text.chars().count() < ANSWER_CHARACTERS {
        n += 1;
        text.push_str(&format!(
            "Paragraph {n}: synthetic answer text about nothing in particular — kept plain.\n\n"
        ));
    }
    text.chars().take(ANSWER_CHARACTERS).collect()
}

fn node(id: &str, parent: &str, child: Option<&str>, message: Value) -> Value {
    json!({"id": id, "parent": parent, "children": child.into_iter().collect::<Vec<_>>(), "message": message})
}

fn assistant(id: &str, at: f64, content: Value, recipient: &str, channel: &str) -> Value {
    json!({
        "id": id, "author": {"role": "assistant", "name": null, "metadata": {}},
        "create_time": at, "update_time": null, "content": content,
        "status": "finished_successfully", "end_turn": channel == "final", "weight": 1.0,
        "metadata": {"model_slug": "gpt-synthetic"}, "recipient": recipient, "channel": channel,
    })
}

fn text(parts: &str) -> Value {
    json!({"content_type": "text", "parts": [parts]})
}

/// A capture with the structure of a real turn: the prompt, three short
/// commentary messages, a tool call and its output, another commentary
/// message, then the final answer.
fn capture(conversation: &str, answer: &str) -> Value {
    let id = |name: &str| format!("{conversation}-{name}");
    let user = json!({
        "id": id("user"), "author": {"role": "user", "name": null, "metadata": {}},
        "create_time": 1784164500.0, "update_time": null, "content": text("Synthetic question."),
        "status": "finished_successfully", "end_turn": null, "weight": 1.0, "metadata": {},
        "recipient": "all",
    });
    let tool = json!({
        "id": id("tool-result"), "author": {"role": "tool", "name": "python", "metadata": {}},
        "create_time": 1784164505.0, "update_time": null,
        "content": {"content_type": "execution_output", "text": "synthetic tool output"},
        "status": "finished_successfully", "end_turn": false, "weight": 1.0, "metadata": {},
        "recipient": "all",
    });
    let mapping = json!({
        "root": {"id": "root", "message": null, "parent": null, "children": ["user"]},
        "user": node("user", "root", Some("c1"), user),
        "c1": node("c1", "user", Some("c2"), assistant(&id("commentary-1"), 1784164501.0, text("First short commentary."), "all", "commentary")),
        "c2": node("c2", "c1", Some("c3"), assistant(&id("commentary-2"), 1784164502.0, text("Second short commentary."), "all", "commentary")),
        "c3": node("c3", "c2", Some("call"), assistant(&id("commentary-3"), 1784164503.0, text("Third short commentary."), "all", "commentary")),
        "call": node("call", "c3", Some("result"), assistant(&id("tool-call"), 1784164504.0, json!({"content_type": "code", "language": "python", "text": "print('synthetic')"}), "python", "commentary")),
        "result": node("result", "call", Some("c4"), tool),
        "c4": node("c4", "result", Some("final"), assistant(&id("commentary-4"), 1784164506.0, text("Fourth short commentary."), "all", "commentary")),
        "final": node("final", "c4", None, assistant(&id("final"), 1784164507.0, text(answer), "all", "final")),
    });
    json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "source": "browser-extension",
        "capture_id": format!("chatgpt:{conversation}"),
        "provenance": {
            "source_url": format!("https://chatgpt.com/c/{conversation}"),
            "page_title": "Synthetic long answer",
            "captured_at": "2026-07-16T16:00:00+00:00",
            "extension_id": "synthetic-extension",
            "extension_instance_id": "synthetic-instance",
            "browser_profile": "synthetic-profile",
            "adapter_name": "chatgpt-native-v1",
            "adapter_version": "1",
            "capture_mode": "full",
        },
        "session": {
            "provider": "chatgpt",
            "provider_session_id": conversation,
            "session_kind": "standard",
            "title": "Synthetic long answer",
            "created_at": "2026-07-16T14:00:00+00:00",
            "updated_at": "2026-07-16T16:00:00+00:00",
            "model": "gpt-synthetic",
            "turns": [],
            "attachments": [],
        },
        "raw_provider_payload": {
            "id": conversation, "conversation_id": conversation,
            "title": "Synthetic long answer", "create_time": 1784164500.0,
            "update_time": 1784164507.0, "current_node": "final",
            "default_model_slug": "gpt-synthetic", "mapping": mapping,
        },
    })
}

/// Read services that return each page's cursor as its ready call.
pub(super) struct Services {
    pub(super) requests: polylogue_model::user::RequestMetadata,
}

impl ReadServices for Services {
    fn requests(&self) -> &polylogue_model::user::RequestMetadata {
        &self.requests
    }
    fn missing(
        &self,
        _: &Reader<'_>,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        Ok(Vec::new())
    }
    fn compiled<T>(
        &self,
        _: &Reader<'_>,
        operation: &Arc<Context>,
        _: &str,
        run: impl FnOnce(CompileInput<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let near = |_: &str| -> polylogue_store::Result<_> {
            Err(polylogue_model::Reason::EmbeddingsOff {}.into())
        };
        run(CompileInput {
            options: polylogue_store::query::Options::fixture(
                operation.clock.clone(),
                vec!["chatgpt".into()],
            ),
            ranking_identity: None,
            near: &near,
        })
    }
    fn continuation(
        &self,
        _: &ReadRequest,
        cursor: Option<String>,
        _: command_surface::Deadline,
    ) -> Result<ReadyCall, Error> {
        let mut request = command_surface::RunnableRequest::new("rows", json!({}), "next");
        request.cursor = cursor;
        Ok(ReadyCall { request })
    }
    fn attachment_call(
        &self,
        _: &polylogue_store::Reader<'_>,
        _: &crate::AttachmentPlace,
    ) -> Result<ReadyCall, Error> {
        Err(Error::Internal("no attachments here".into()))
    }
    fn writer(&self) -> Option<polylogue_store::WriterSender> {
        None
    }
}

#[test]
fn pending_transcript_stream_has_its_parent_and_the_final_snapshot() {
    use polylogue_model::{LinkKind, MessageId, bundle::Record};
    use polylogue_store::fixture::writer::{WriterArchive, link, prose};
    use polylogue_store::read::limit::ReadLimit;
    use std::time::Duration;

    let mut archive = WriterArchive::new();
    let background = archive.writer.sender().pause_summary_for_test();
    archive.write_underived("background", prose("background", 0, 1, "unrelated"));
    background.wait().unwrap();
    archive.mid_parse = true;
    archive.write_underived("parent", prose("parent", 0, 2, "before the fork"));
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(MessageId::parse("claude-code:parent-p0").unwrap());
    archive.links.push(fork);
    archive.write_underived("child", prose("child", 0, 3, "after the fork"));

    let clock = polylogue_model::WallClock::fixed("2026-03-01T11:00:00Z".parse().unwrap());
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new("test-machine".into(), clock),
    };
    let invocation = Invocation::capture(&services.requests, &Context::worker_authorship("test"));
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(4, 0, 0, 0),
    )
    .unwrap();
    let operation = Arc::new(Context::standalone(invocation, day));
    let mut request = ReadRequest::new(
        "session:claude-code:child",
        ReadOptions {
            show: vec!["inherited".into()],
            ..ReadOptions::default()
        },
    );
    request.delivery = ReadDelivery::Stream;

    let pool = archive.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_secs(5), archive.archive.stop().child());
    let mut output = Vec::new();
    let (before, after) = limit.scope(|| {
        let reader = pool.reader().unwrap();
        let before = reader.read_position().unwrap();
        crate::stream(&reader, &services, &request, &operation, &mut output).unwrap();
        (before, reader.read_position().unwrap())
    });
    assert!(after.index > before.index);
    let output = std::str::from_utf8(&output).unwrap();
    let header: ReadHeader = serde_json::from_str(
        output
            .split("\n\n")
            .next()
            .unwrap()
            .strip_prefix("event: begin\ndata: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(header.snapshot.unwrap().read_position, after);
    let originals: Vec<_> = output
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("event: record\ndata: "))
        .map(|record| serde_json::from_str::<ReadRecord>(record).unwrap())
        .filter_map(|record| match record.record()? {
            Record::Message(message) => Some(message.message.id.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(originals, ["claude-code:parent-p0", "claude-code:child-p0"]);
    background.release();
}

pub(super) fn read(
    reader: &Reader<'_>,
    services: &Services,
    conversation: &str,
    budget: ReadBudget,
    cursor: Option<String>,
) -> ReadPage {
    let clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap());
    let metadata = polylogue_model::user::RequestMetadata::new("test-machine".into(), clock);
    let invocation = Invocation::capture(&metadata, &Context::worker_authorship("test"));
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(4, 0, 0, 0),
    )
    .unwrap();
    let operation = Arc::new(Context::standalone(invocation, day));
    let mut request = ReadRequest::new(
        format!("session:chatgpt:{conversation}"),
        ReadOptions {
            view: View::Dialogue,
            ..ReadOptions::default()
        },
    );
    request.budget = budget;
    request.cursor = cursor;
    crate::resolve_start(reader, &operation, &mut request).unwrap();
    let request = crate::with_alternates(reader, services, request).unwrap();
    crate::page(reader, services, &request, &operation, None)
        .unwrap()
        .0
}

#[test]
fn a_long_final_answer_is_read_whole_across_pages_cut_at_the_transfer_bound() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home
        .home
        .join(".local/state/polylogue/browser-capture/chatgpt/capture.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let answer = answer();
    std::fs::write(
        &path,
        serde_json::to_vec(&capture(CONVERSATION, &answer)).unwrap(),
    )
    .unwrap();
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine.run_until_idle().unwrap();
    }
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new(
            "test-machine".into(),
            polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        ),
    };
    let bound = PageBudget::default().bytes.get() as u64;

    let mut pages = vec![read(
        &reader,
        &services,
        CONVERSATION,
        ReadBudget::Unlimited,
        None,
    )];
    while let Some(next) = pages.last().unwrap().document.footer.next.clone() {
        assert!(pages.len() < 10, "the reading ends");
        pages.push(read(
            &reader,
            &services,
            CONVERSATION,
            ReadBudget::Unlimited,
            next.request.cursor,
        ));
    }

    // The first page carries the short messages and as much of the answer
    // as the transfer bound allows, and says that bound ended it.
    let first = &pages[0].document;
    // The footer's ready calls travel beside the bound, in the room the
    // service reserves for answer metadata.
    let first_bytes = (serde_json::to_vec(&first.header).unwrap().len()
        + first
            .items
            .iter()
            .map(|item| serde_json::to_vec(item).unwrap().len())
            .sum::<usize>()) as u64;
    assert!(
        first_bytes > bound * 9 / 10 && first_bytes <= bound,
        "first page {first_bytes} bytes of {bound}"
    );
    assert_eq!(
        first.footer.ended_by,
        Some(PageEnd::Bytes { limit: bound }),
        "{:?}",
        first.footer
    );
    for short in [
        "Synthetic question.",
        "First short commentary.",
        "Fourth short commentary.",
    ] {
        assert!(
            first
                .items
                .iter()
                .any(|item| matches!(&item.kind, ItemKind::Text { text } if text == short)),
            "{short} on the first page"
        );
    }

    // The answer is cut in its text: pieces that say where they sit in it,
    // never encoding fragments, joined in order to the whole answer.
    let pieces: Vec<(u64, u64, u64, &str)> = pages
        .iter()
        .flat_map(|page| &page.document.items)
        .filter(|item| {
            item.source.message.as_ref().is_some_and(|message| {
                message.to_string() == format!("chatgpt:{CONVERSATION}-final")
            })
        })
        .filter_map(|item| match &item.kind {
            ItemKind::TextPiece {
                text,
                position,
                until,
                total,
                ..
            } => Some((position.character, *until, *total, text.as_str())),
            ItemKind::Text { .. } => panic!("the answer is never whole on one page"),
            _ => None,
        })
        .collect();
    assert!(pieces.len() >= 2, "{}", pieces.len());
    let mut joined = String::new();
    for (from, until, total, text) in &pieces {
        assert_eq!(*from, joined.chars().count() as u64, "pieces are in order");
        assert_eq!(*total, ANSWER_CHARACTERS as u64);
        joined.push_str(text);
        assert_eq!(*until, joined.chars().count() as u64);
    }
    assert_eq!(joined, answer);
    // The first page's piece starts the answer and leaves the rest.
    assert!(first.items.last().is_some_and(|item| matches!(
        &item.kind,
        ItemKind::TextPiece { position, until, total, .. } if position.character == 0 && until < total
    )));
    // The page after the first, read backward, gives the first page again.
    let back = pages[1]
        .document
        .footer
        .previous
        .clone()
        .expect("a previous page");
    assert_eq!(
        read(
            &reader,
            &services,
            CONVERSATION,
            ReadBudget::Unlimited,
            back.request.cursor
        )
        .document
        .items,
        first.items
    );
    assert!(pages.len() >= 2);
    assert!(pages.last().unwrap().document.footer.ended_by.is_none());
}

/// A long answer in Markdown: prose, a code fence longer than a page, prose,
/// a table longer than a page, prose.
fn markdown_answer() -> String {
    let mut text = String::from("Opening paragraph.\n\n```rust\n");
    for n in 0..2_000 {
        text.push_str(&format!("let value_{n} = {n};\n"));
    }
    text.push_str("```\n\nBetween the two.\n\n| n | square |\n|---|---|\n");
    for n in 0..2_000 {
        text.push_str(&format!("| {n} | {} |\n", n * n));
    }
    text.push_str("\nClosing paragraph.\n");
    text
}

/// A page cuts a Markdown text before a line, and a piece that starts
/// inside the fence or the table carries the lines that opened it, so each
/// page's piece reads as code or as table rows by itself.
#[test]
fn a_long_markdown_answer_is_cut_before_lines_and_each_piece_names_what_it_is_inside() {
    const MARKDOWN: &str = "synthetic-markdown-answer";
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home
        .home
        .join(".local/state/polylogue/browser-capture/chatgpt/capture.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let answer = markdown_answer();
    std::fs::write(
        &path,
        serde_json::to_vec(&capture(MARKDOWN, &answer)).unwrap(),
    )
    .unwrap();
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine.run_until_idle().unwrap();
    }
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new(
            "test-machine".into(),
            polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        ),
    };
    let mut pages = vec![read(
        &reader,
        &services,
        MARKDOWN,
        ReadBudget::Unlimited,
        None,
    )];
    while let Some(next) = pages.last().unwrap().document.footer.next.clone() {
        assert!(pages.len() < 20, "the reading ends");
        pages.push(read(
            &reader,
            &services,
            MARKDOWN,
            ReadBudget::Unlimited,
            next.request.cursor,
        ));
    }
    let pieces: Vec<(usize, &str, Option<&str>)> = pages
        .iter()
        .flat_map(|page| &page.document.items)
        .filter_map(|item| match &item.kind {
            ItemKind::TextPiece {
                text,
                position,
                opens_inside,
                ..
            } => Some((
                position.character as usize,
                text.as_str(),
                opens_inside.as_deref(),
            )),
            _ => None,
        })
        .collect();
    assert!(pieces.len() >= 4, "{} pieces", pieces.len());
    let joined: String = pieces.iter().map(|(_, text, _)| *text).collect();
    assert_eq!(joined, answer);
    let fence = answer.find("```rust\n").unwrap()..answer.find("```\n\nBetween").unwrap() + 4;
    let rows = answer.find("| 0 | 0 |").unwrap()..answer.find("\nClosing").unwrap();
    let (mut in_fence, mut in_table) = (0, 0);
    for (start, text, opens_inside) in &pieces {
        // The text is ASCII, so characters are bytes.
        if *start > 0 {
            assert_eq!(&answer[start - 1..*start], "\n", "a piece starts a line");
        }
        let expected = if *start > fence.start && *start < fence.end {
            in_fence += 1;
            Some("```rust\n")
        } else if rows.contains(start) {
            in_table += 1;
            Some("| n | square |\n|---|---|\n")
        } else {
            None
        };
        assert_eq!(*opens_inside, expected, "the piece at {start}: {text:.40}");
    }
    assert!(in_fence >= 1 && in_table >= 1, "{in_fence} {in_table}");
    // Read backward from the last page, pieces start lines too and say the same.
    let mut cursor = pages.last().unwrap().document.footer.previous.clone();
    let mut seen = 0;
    while let Some(previous) = cursor {
        assert!(seen < 20, "the backward reading ends");
        seen += 1;
        let page = read(
            &reader,
            &services,
            MARKDOWN,
            ReadBudget::Unlimited,
            previous.request.cursor,
        );
        for item in &page.document.items {
            if let ItemKind::TextPiece {
                position,
                opens_inside,
                ..
            } = &item.kind
            {
                let start = position.character as usize;
                if start > 0 {
                    assert_eq!(&answer[start - 1..start], "\n", "a piece starts a line");
                }
                let expected = if start > fence.start && start < fence.end {
                    Some("```rust\n")
                } else if rows.contains(&start) {
                    Some("| n | square |\n|---|---|\n")
                } else {
                    None
                };
                assert_eq!(opens_inside.as_deref(), expected, "the piece at {start}");
            }
        }
        cursor = page.document.footer.previous.clone();
    }
    assert!(seen >= 3);
}

/// A text of `characters` characters mixing one-, two- and four-byte
/// characters, so cuts fall beside multi-byte characters.
fn mixed(characters: usize) -> String {
    ["a", "é", "🙂", " ", "b", "\n"]
        .iter()
        .cycle()
        .take(characters)
        .copied()
        .collect()
}

/// The items of a page with text pieces of one text joined: the whole text
/// item of each finished text, and the pieces and items checked on the way.
#[derive(Default)]
struct Joined {
    items: Vec<ReadItem>,
    open: Option<(ItemPlace, Source, String)>,
}
impl Joined {
    fn push(&mut self, item: &ReadItem) {
        match &item.kind {
            ItemKind::TextPiece {
                text,
                position,
                until,
                total,
                ..
            } => {
                let (place, source, joined) = self
                    .open
                    .get_or_insert_with(|| (*position, item.source.clone(), String::new()));
                assert_eq!(
                    (place.item, place.item_hash),
                    (position.item, position.item_hash),
                    "a piece of another item interrupted a text"
                );
                assert_eq!(*source, item.source);
                assert_eq!(
                    position.character,
                    joined.chars().count() as u64,
                    "a piece repeats or skips characters"
                );
                joined.push_str(text);
                assert_eq!(*until, joined.chars().count() as u64);
                if until == total {
                    let (_, source, text) = self.open.take().unwrap();
                    self.items.push(ReadItem {
                        source,
                        kind: ItemKind::Text { text },
                    });
                }
            }
            _ => {
                assert!(self.open.is_none(), "an item interrupted a cut text");
                assert!(
                    !self.items.contains(item),
                    "an item delivered twice: {item:?}"
                );
                self.items.push(item.clone());
            }
        }
    }
}

/// Over text lengths (one character to a text cut several times at the
/// transfer bound) and page limits (no token budget, budgets from one token
/// to more than a page), following next cursors gives every item once and
/// every character of a cut text exactly once; following previous cursors
/// from the last page tiles the reading the same way (every item and
/// character once), and the next page of the last page's previous page is
/// the last page. Previous pages are packed backward, so their boundaries
/// are not always the forward pages' own.
#[test]
fn next_and_previous_pages_tile_a_text_of_any_length_under_any_limits() {
    let lengths = [1, 700, 20_990, 21_000, 47_000];
    let home = polylogue_testkit::ClaudeHome::new();
    let dir = home
        .home
        .join(".local/state/polylogue/browser-capture/chatgpt");
    std::fs::create_dir_all(&dir).unwrap();
    for length in lengths {
        std::fs::write(
            dir.join(format!("tile-{length}.json")),
            serde_json::to_vec(&capture(&format!("tile-{length}"), &mixed(length))).unwrap(),
        )
        .unwrap();
    }
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine.run_until_idle().unwrap();
    }
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new(
            "test-machine".into(),
            polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        ),
    };
    for length in lengths {
        let conversation = format!("tile-{length}");
        let whole = read(
            &reader,
            &services,
            &conversation,
            ReadBudget::Unlimited,
            None,
        );
        // A one-token page holds one word; it pages the short texts only.
        let budgets: &[ReadBudget] = if length <= 700 {
            &[
                ReadBudget::Unlimited,
                ReadBudget::Tokens(1),
                ReadBudget::Tokens(37),
                ReadBudget::Tokens(4_000),
            ]
        } else {
            &[
                ReadBudget::Unlimited,
                ReadBudget::Tokens(600),
                ReadBudget::Tokens(4_000),
                ReadBudget::Tokens(9_000),
            ]
        };
        for &budget in budgets {
            let case = format!("{length} characters, {budget:?}");
            let mut pages = vec![read(&reader, &services, &conversation, budget, None)];
            while let Some(next) = pages.last().unwrap().document.footer.next.clone() {
                assert!(pages.len() < 3_000, "{case}: the reading ends");
                pages.push(read(
                    &reader,
                    &services,
                    &conversation,
                    budget,
                    next.request.cursor,
                ));
            }
            let mut joined = Joined::default();
            for page in &pages {
                assert!(!page.document.items.is_empty(), "{case}: an empty page");
                for item in &page.document.items {
                    joined.push(item);
                }
            }
            assert!(
                joined.open.is_none(),
                "{case}: the reading ended inside a text"
            );
            let answer = joined
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    ItemKind::Text { text }
                        if item.source.message.as_ref().is_some_and(|message| {
                            message.to_string() == format!("chatgpt:{conversation}-final")
                        }) =>
                    {
                        Some(text.clone())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{case}: the answer is read"));
            assert_eq!(answer, mixed(length), "{case}");
            if budget == ReadBudget::Unlimited {
                assert_eq!(pages[0].document.items, whole.document.items);
            }
            // Back from the last page to the first: previous pages tile the
            // reading too, every item and every character once, and the
            // next page of each previous page is the page it came from.
            let mut back = vec![pages.last().unwrap().clone()];
            while let Some(previous) = back.last().unwrap().document.footer.previous.clone() {
                assert!(back.len() <= 2 * pages.len(), "{case}: previous pages end");
                let earlier = read(
                    &reader,
                    &services,
                    &conversation,
                    budget,
                    previous.request.cursor,
                );
                let next = earlier
                    .document
                    .footer
                    .next
                    .clone()
                    .unwrap_or_else(|| panic!("{case}: a previous page has a next page"));
                // A page packed forward is the next page of its previous one.
                if back.len() == 1 {
                    assert_eq!(
                        read(
                            &reader,
                            &services,
                            &conversation,
                            budget,
                            next.request.cursor
                        )
                        .document
                        .items,
                        back[0].document.items,
                        "{case}: next of previous is the same page"
                    );
                }
                back.push(earlier);
            }
            let mut joined_back = Joined::default();
            for page in back.iter().rev() {
                for item in &page.document.items {
                    joined_back.push(item);
                }
            }
            assert!(joined_back.open.is_none(), "{case}");
            assert_eq!(joined_back.items, joined.items, "{case}: read backward");
        }
    }
}

#[test]
fn raw_pages_with_large_session_instructions_match_the_stream() {
    use polylogue_model::bundle::Record;

    let thread = "019a0000-0000-7000-8000-000000000001";
    let home = polylogue_testkit::ClaudeHome::new();
    let rollouts = home.home.join(".codex/sessions/2026/03/01");
    std::fs::create_dir_all(&rollouts).unwrap();
    let instructions = "Synthetic instructions for the archived harness. ".repeat(620);
    let result = "Synthetic tool output with a multibyte character — and a newline.\n".repeat(290);
    let line =
        |at, ty, payload: Value| json!({"timestamp":at,"type":ty,"payload":payload}).to_string();
    let raw_answer = line(
        "2026-03-01T10:00:02Z",
        "response_item",
        json!({"type":"function_call_output", "id":"synthetic-output", "call_id":"synthetic-call", "output":result}),
    );
    let lines = [
        line(
            "2026-03-01T10:00:00Z",
            "session_meta",
            json!({"id":thread,"cwd":"/synthetic", "instructions":instructions}),
        ),
        line(
            "2026-03-01T10:00:01Z",
            "response_item",
            json!({"type":"function_call","name":"synthetic-tool","arguments":"{}","call_id":"synthetic-call"}),
        ),
        raw_answer.clone(),
        String::new(),
    ];
    std::fs::write(
        rollouts.join(format!("rollout-2026-03-01T10-00-00-{thread}.jsonl")),
        lines.join("\n"),
    )
    .unwrap();
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine.run_until_idle().unwrap();
    }
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let clock = polylogue_model::WallClock::fixed("2026-03-01T11:00:00Z".parse().unwrap());
    let services = Services {
        requests: polylogue_model::user::RequestMetadata::new("test-machine".into(), clock),
    };
    let invocation = Invocation::capture(&services.requests, &Context::worker_authorship("test"));
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(4, 0, 0, 0),
    )
    .unwrap();
    let operation = Arc::new(Context::standalone(invocation, day));
    let mut request = ReadRequest::new(
        "message:codex:synthetic-output",
        ReadOptions {
            view: View::Raw,
            ..ReadOptions::default()
        },
    );
    request.budget = ReadBudget::Unlimited;
    let mut stream_request = request.clone();
    stream_request.delivery = ReadDelivery::Stream;
    let mut stream = Vec::new();
    crate::stream(&reader, &services, &stream_request, &operation, &mut stream).unwrap();
    let records: Vec<ReadRecord> = std::str::from_utf8(&stream)
        .unwrap()
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("event: record\ndata: "))
        .map(|record| serde_json::from_str(record).unwrap())
        .collect();
    assert!(records.iter().any(|record| matches!(
        record.record(),
        Some(Record::Session(record))
            if record.session.instructions.as_deref() == Some(instructions.as_str())
    )));
    let streamed: Vec<_> = records
        .iter()
        .flat_map(|record| record.parts())
        .filter_map(|part| match part {
            ReadPart::Item(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert!(streamed.iter().any(|item| matches!(
        &item.kind,
        ItemKind::Raw { record } if record.bytes == raw_answer.as_bytes()
    )));

    let mut joined = Vec::new();
    let mut fragment = String::new();
    for _ in 0..20 {
        let (page, _) = crate::page(&reader, &services, &request, &operation, None).unwrap();
        let size = serde_json::to_vec(&page).unwrap().len();
        assert!(
            size <= PageBudget::default().bytes.get(),
            "raw page is {size} bytes"
        );
        assert!(
            matches!(&page.document.header.kind, HeaderKind::Session { session }
            if session.id.to_string() == format!("codex:{thread}") && session.cwd == ["/synthetic"] && session.instructions.is_none())
        );
        for item in page.document.items {
            if let ItemKind::Fragment {
                text,
                position,
                until,
                total,
            } = &item.kind
            {
                assert_eq!(fragment.chars().count() as u64, position.character);
                assert!(*until > position.character);
                if until < total {
                    assert!(
                        until - position.character > 1_000,
                        "each full page advances the raw record"
                    );
                }
                fragment.push_str(text);
                if until == total {
                    joined.push(serde_json::from_str(&fragment).unwrap());
                    fragment.clear();
                }
            } else {
                assert!(fragment.is_empty());
                joined.push(item);
            }
        }
        let Some(next) = page.document.footer.next else {
            assert!(fragment.is_empty());
            assert_eq!(joined, streamed);
            return;
        };
        request.cursor = next.request.cursor;
    }
    panic!("a raw record should finish in a bounded number of pages");
}
