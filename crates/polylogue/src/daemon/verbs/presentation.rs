//! Budgeted readings whose records have stable presentation ordinals.
use super::StepDone;
use crate::protocol::ProductCode as _;
use crate::{daemon::Failure, protocol::line::StepAnswer};
use polylogue_model::{BlobHash, Timestamp, read::*};
use polylogue_reading::operation::Context;
use polylogue_render::pager::{Frame, PageBuilder, PageError, PagerPush};
use polylogue_store::Reader;
use query_language::time::Clock;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(super) struct Listing {
    pub header: ReadHeader,
    pub selection: SelectionKey,
    pub count: usize,
    pub notes: Vec<String>,
    pub address: String,
    /// What the listed records are, when that is known apart from the
    /// archive: a cursor then outlives writes that change none of them.
    pub version: Option<BlobHash>,
}

/// A stale cursor of `result` offers the same read from its beginning.
pub(super) fn restarting(
    result: Result<StepDone, Failure>,
    request: &polylogue_reading::ReadRequest,
    context: &Context,
    deadline: command_surface::Deadline,
) -> Result<StepDone, Failure> {
    result.or_else(|mut failure| {
        if failure.is(polylogue_model::Code::StaleCursor) {
            let restart = crate::daemon::verbs::read::ready_read(request, None, context, deadline)?;
            failure.error = failure
                .error
                .with_suggestion(command_surface::Suggestion::Request(restart.request));
        }
        Err(failure)
    })
}

pub(super) fn render(
    request: &polylogue_reading::ReadRequest,
    reader: &Reader<'_>,
    context: &Context,
    deadline: command_surface::Deadline,
    listing: Listing,
    mut item: impl FnMut(usize, &Arc<Context>) -> Result<ReadItem, Failure>,
) -> Result<StepDone, Failure> {
    let Listing {
        header,
        selection,
        count,
        notes,
        address,
        version,
    } = listing;
    let position = reader.read_position()?;
    let seal = CursorSeal {
        key: reader.cursor_key()?,
        index_instance: position.index_instance.clone(),
    };
    let input = options_digest(&(
        &address,
        &selection,
        &request.options,
        request.format,
        &context.invocation().authorship,
        context
            .invocation()
            .working_directory()
            .map(|path| path.as_os_str().as_encoded_bytes()),
        context.invocation().calling_session(),
        context.cursor_versions(),
    ));
    let cut = match version {
        Some(version) => version,
        None => BlobHash::of(
            &serde_json::to_vec(&(&position, reader.search_position()?))
                .map_err(Failure::internal)?,
        ),
    };
    let cursor = request
        .cursor
        .as_deref()
        .map(|cursor| PagePlace::open(cursor, &seal, &input, cut))
        .transpose()?;
    let at = cursor
        .as_ref()
        .map_or(context.invocation().at, |cursor| cursor.at);
    let clock = Clock::new(at.into(), context.clock.day.clone());
    let evaluation = Arc::new(context.rerun_clock(clock).map_err(Failure::from)?);
    let snapshot = ReadPageSnapshot {
        selection,
        execution: None,
        ran_at: at,
        read_position: position,
        missing: Vec::new(),
        incomplete: Vec::new(),
    };
    let start = cursor.as_ref().map(|cursor| cursor.place);
    let backwards = cursor
        .as_ref()
        .is_some_and(|cursor| cursor.direction == ReadDirection::Before);
    let budget = PageBudget::default().with_tokens(request.budget);
    let frame = Frame {
        format: request.format,
        snapshot,
        header,
    };
    let direction = cursor
        .as_ref()
        .map_or(ReadDirection::After, |c| c.direction);
    let framing = ReadFraming::Address { reference: address };
    let mut pager =
        PageBuilder::new(frame, budget, direction, start, framing).map_err(page_failure)?;

    let first = start.map_or(0, |place| place.selection.record.ordinal as usize);
    if start.is_some() && first >= count {
        return Err(Failure::stale_cursor(
            "the item no longer exists; read the selection again",
        ));
    }
    let remaining = if backwards { first + 1 } else { count - first };
    for offset in 0..remaining {
        reader.check()?;
        let index = if backwards {
            first - offset
        } else {
            first + offset
        };
        let shown = item(index, &evaluation)?;
        let at = SelectionLocator {
            row: 0,
            record: ReadRecordLocator {
                kind: ReadRecordKind::Presentation,
                ordinal: index as u64,
            },
        };
        if pager.push_at(at, 0, shown).map_err(page_failure)? == PagerPush::Full {
            break;
        }
    }
    let continue_at = |place: &ItemPlace, direction| {
        let cursor = PagePlace {
            input: input.clone(),
            cut,
            place: *place,
            direction,
            at,
        };
        crate::daemon::verbs::read::ready_read(
            request,
            Some(seal.seal(CURSOR_DOMAIN, &cursor)),
            context,
            deadline,
        )
        .map_err(|error| PageError::Serialization(error.to_string()))
    };
    let page = pager
        .finish_records(
            ReadFooter {
                count: ValueState::known(count as u64),
                ..ReadFooter::default()
            },
            start,
            continue_at,
        )
        .map_err(page_failure)?;
    reader.check()?;
    let mut answer = command_surface::Answer::ok(StepAnswer::Read(Box::new(page)));
    answer.envelope.notes = notes;
    Ok(answer.into())
}

const CURSOR_DOMAIN: &[u8] = b"polylogue.presentation\0";

#[derive(Serialize, Deserialize)]
struct PagePlace {
    input: String,
    cut: BlobHash,
    place: ItemPlace,
    direction: ReadDirection,
    at: Timestamp,
}

impl PagePlace {
    fn open(text: &str, seal: &CursorSeal, input: &str, cut: BlobHash) -> Result<Self, Failure> {
        let cursor: Self = seal
            .open(CURSOR_DOMAIN, text)
            .map_err(|error| match error {
                CursorError::Stale | CursorError::EarlierBuild => {
                    Failure::stale_cursor("the reading changed; read the selection again")
                }
                _ => Failure::bad_request(error.to_string()),
            })?;
        if cursor.cut != cut {
            return Err(Failure::stale_cursor(
                "the archive changed; read the selection again",
            ));
        }
        if cursor.input != input {
            return Err(Failure::bad_request(
                "the cursor belongs to different read options or viewer bindings",
            ));
        }
        Ok(cursor)
    }
}

fn page_failure(error: PageError) -> Failure {
    match error {
        PageError::ItemChanged => {
            Failure::stale_cursor("the item changed; read the selection again")
        }
        error => polylogue_reading::Error::from(error).into(),
    }
}
