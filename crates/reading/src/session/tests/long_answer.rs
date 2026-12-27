//! Reading a transcript while the index still owes derived work.
use crate::operation::{Context, Invocation};
use crate::{CompileInput, Error, ReadRequest, ReadServices};
use polylogue_model::missing::{Missing, MissingKind};
use polylogue_model::read::*;
use polylogue_store::Reader;
use serde_json::json;
use std::sync::Arc;

/// Read services that return each page's cursor as its ready call.
pub(super) struct Services {
    pub(super) requests: polylogue_model::user::RequestMetadata,
}

impl ReadServices for Services {
    fn requests(&self) -> &polylogue_model::user::RequestMetadata {
        &self.requests
    }
    fn missing(&self, reader: &Reader<'_>) -> polylogue_store::Result<Vec<Missing>> {
        reader.missing(&[], None)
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
        _: &Context,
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
fn snapshot_read_page_and_stream_keep_parent_and_child_while_summaries_are_held() {
    use polylogue_model::{LinkKind, MessageId, bundle::Record};
    use polylogue_store::fixture::writer::{WriterArchive, link, prose, sid};
    use polylogue_store::read::limit::ReadLimit;
    use std::time::Duration;

    let mut archive = WriterArchive::new();
    let background = archive.writer.sender().pause_summary_for_test();
    let mut parent = prose("parent", 0, 1, "before the fork");
    parent.extend(prose("parent", 1, 2, "outside the inherited prefix"));
    archive.write_underived("parent", parent);
    background.wait().unwrap();
    archive.mid_parse = true;
    let parent_id = MessageId::parse("claude-code:parent-p0").unwrap();
    let child_id = MessageId::parse("claude-code:child-p0").unwrap();
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(parent_id.clone());
    archive.links.push(fork);
    archive.write_underived("child", prose("child", 0, 3, "after the fork"));
    archive.end_summary_quiet_intervals();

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
    let pool = archive.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_secs(5), archive.archive.stop().child());
    let mut output = Vec::new();
    let page =
        limit.scope(|| {
            let reader = pool.reader().unwrap();
            let before = reader.read_position().unwrap();
            crate::resolve_start(&reader, &operation, &mut request).unwrap();
            let mut request = crate::with_alternates(&reader, &services, request).unwrap();
            let (page, _) = crate::page(&reader, &services, &request, &operation, None).unwrap();
            assert_eq!(page.snapshot.read_position, before);
            assert!(page.snapshot.missing.contains(&Missing::counted(
                MissingKind::SessionDetails,
                2,
                false
            )));

            // A fresh transaction can see the append. Streaming the accepted read
            // must still return both the original prefix and the original tail.
            archive.write_underived("child", prose("child", 1, 4, "new tail"));
            let fresh = pool.reader().unwrap();
            let advanced = fresh.read_position().unwrap();
            assert!(advanced.index > before.index);
            let (latest, _) = crate::page(&fresh, &services, &request, &operation, None).unwrap();
            assert_eq!(latest.snapshot.read_position, advanced);
            assert!(
                latest.document.items.iter().any(
                    |item| matches!(&item.kind, ItemKind::Text { text } if text == "new tail")
                )
            );
            request.delivery = ReadDelivery::Stream;
            crate::stream(&reader, &services, &request, &operation, &mut output).unwrap();
            assert_eq!(reader.read_position().unwrap(), before);
            // Both accepted reads stay pinned. A third transaction can
            // already see a later background publication.
            assert_eq!(fresh.read_position().unwrap(), advanced);
            page
        });
    let text: Vec<_> = page
        .document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some((text.as_str(), item.source.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        text,
        [
            (
                "before the fork",
                Source {
                    text_start: Some(0),
                    ..Source::block(&parent_id, &sid("parent"), 0, true)
                }
            ),
            (
                "after the fork",
                Source {
                    text_start: Some(0),
                    ..Source::block(&child_id, &sid("child"), 0, false)
                }
            ),
        ]
    );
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
    assert_eq!(
        ReadPageSnapshot::from(header.snapshot.as_deref().unwrap()),
        page.snapshot
    );
    let records: Vec<_> = output
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("event: record\ndata: "))
        .map(|record| serde_json::from_str::<ReadRecord>(record).unwrap())
        .collect();
    let originals: Vec<_> = records
        .iter()
        .filter_map(|record| match record.record()? {
            Record::Message(message) => {
                message.validate().unwrap();
                Some((message.owner.clone(), message.message.id.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        originals,
        [(sid("parent"), parent_id), (sid("child"), child_id)]
    );
    let items: Vec<_> = records
        .iter()
        .flat_map(ReadRecord::parts)
        .filter_map(|part| match part {
            ReadPart::Item(item) => Some(item.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(items, page.document.items);
    background.release();
}

pub(super) fn read(
    reader: &Reader<'_>,
    services: &Services,
    conversation: &str,
    budget: ReadBudget,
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
    crate::resolve_start(reader, &operation, &mut request).unwrap();
    let request = crate::with_alternates(reader, services, request).unwrap();
    crate::page(reader, services, &request, &operation, None)
        .unwrap()
        .0
}
