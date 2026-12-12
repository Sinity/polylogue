//! Reading a transcript while the index still owes derived work.
use crate::operation::{Context, Invocation};
use crate::{CompileInput, Error, ReadRequest, ReadServices};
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
