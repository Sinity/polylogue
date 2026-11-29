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
fn capture(answer: &str) -> Value {
    let user = json!({
        "id": "user-message", "author": {"role": "user", "name": null, "metadata": {}},
        "create_time": 1784164500.0, "update_time": null, "content": text("Synthetic question."),
        "status": "finished_successfully", "end_turn": null, "weight": 1.0, "metadata": {},
        "recipient": "all",
    });
    let tool = json!({
        "id": "tool-result-message", "author": {"role": "tool", "name": "python", "metadata": {}},
        "create_time": 1784164505.0, "update_time": null,
        "content": {"content_type": "execution_output", "text": "synthetic tool output"},
        "status": "finished_successfully", "end_turn": false, "weight": 1.0, "metadata": {},
        "recipient": "all",
    });
    let mapping = json!({
        "root": {"id": "root", "message": null, "parent": null, "children": ["user"]},
        "user": node("user", "root", Some("c1"), user),
        "c1": node("c1", "user", Some("c2"), assistant("commentary-1", 1784164501.0, text("First short commentary."), "all", "commentary")),
        "c2": node("c2", "c1", Some("c3"), assistant("commentary-2", 1784164502.0, text("Second short commentary."), "all", "commentary")),
        "c3": node("c3", "c2", Some("call"), assistant("commentary-3", 1784164503.0, text("Third short commentary."), "all", "commentary")),
        "call": node("call", "c3", Some("result"), assistant("tool-call-message", 1784164504.0, json!({"content_type": "code", "language": "python", "text": "print('synthetic')"}), "python", "commentary")),
        "result": node("result", "call", Some("c4"), tool),
        "c4": node("c4", "result", Some("final"), assistant("commentary-4", 1784164506.0, text("Fourth short commentary."), "all", "commentary")),
        "final": node("final", "c4", None, assistant("final-answer", 1784164507.0, text(answer), "all", "final")),
    });
    json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "source": "browser-extension",
        "capture_id": format!("chatgpt:{CONVERSATION}"),
        "provenance": {
            "source_url": format!("https://chatgpt.com/c/{CONVERSATION}"),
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
            "provider_session_id": CONVERSATION,
            "session_kind": "standard",
            "title": "Synthetic long answer",
            "created_at": "2026-07-16T14:00:00+00:00",
            "updated_at": "2026-07-16T16:00:00+00:00",
            "model": "gpt-synthetic",
            "turns": [],
            "attachments": [],
        },
        "raw_provider_payload": {
            "id": CONVERSATION, "conversation_id": CONVERSATION,
            "title": "Synthetic long answer", "create_time": 1784164500.0,
            "update_time": 1784164507.0, "current_node": "final",
            "default_model_slug": "gpt-synthetic", "mapping": mapping,
        },
    })
}

/// Read services that return each page's cursor as its ready call.
struct Services {
    requests: polylogue_model::user::RequestMetadata,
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
    fn attachment_call(&self, _: &crate::AttachmentPlace) -> Result<ReadyCall, Error> {
        Err(Error::Internal("no attachments here".into()))
    }
    fn writer(&self) -> Option<&polylogue_store::WriterSender> {
        None
    }
}

fn read(reader: &Reader<'_>, services: &Services, cursor: Option<String>) -> ReadPage {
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
        format!("session:chatgpt:{CONVERSATION}"),
        ReadOptions {
            view: View::Dialogue,
            ..ReadOptions::default()
        },
    );
    request.budget = ReadBudget::Unlimited;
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
    std::fs::write(&path, serde_json::to_vec(&capture(&answer)).unwrap()).unwrap();
    {
        let (mut engine, _lock) = home.engine(64 << 20);
        engine.run_pass().unwrap();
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

    let mut pages = vec![read(&reader, &services, None)];
    while let Some(next) = pages.last().unwrap().document.footer.next.clone() {
        assert!(pages.len() < 10, "the reading ends");
        pages.push(read(&reader, &services, next.request.cursor));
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
            item.source
                .message
                .as_ref()
                .is_some_and(|message| message.to_string() == "chatgpt:final-answer")
        })
        .filter_map(|item| match &item.kind {
            ItemKind::TextPiece {
                text,
                position,
                until,
                total,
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
        read(&reader, &services, back.request.cursor).document.items,
        first.items
    );
    assert!(pages.len() >= 2);
    assert!(pages.last().unwrap().document.footer.ended_by.is_none());
}
