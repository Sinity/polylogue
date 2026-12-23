//! Where a web-chat turn or an import job stands at the query's instant, from
//! its events in order, by the model's one rule ([`ChatState`],
//! [`import_job_status`]):
//!
//! - `pl_chat_turn(now, turn, step, detail, at ORDER BY n)`: the turn as a
//!   JSON object with its `state` and the last step's `detail`; `step` is NULL
//!   for a turn nothing happened to
//! - `pl_import_job(part, now, kind, by, at ORDER BY n)`
//!
//! `part` is `state` (the status name) or `claimed_by` (the extension
//! instance holding an unexpired claim, NULL when none).
use super::{Connection, Context, FLAGS};
use polylogue_model::chat::{ChatState, ChatStep, ChatTurn};
use polylogue_model::user::{ImportJobCounts, ImportJobEvent, import_job_status};
use rusqlite::functions::Aggregate;
use serde_json::json;

fn function_error(message: String) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(message.into())
}

/// What a fold answers: the part asked and the instant it is asked at.
#[derive(Default)]
struct OrderedSummaryQuery {
    part: String,
    now: i64,
}

impl OrderedSummaryQuery {
    fn read(&mut self, ctx: &Context<'_>) -> rusqlite::Result<()> {
        self.part = ctx.get(0)?;
        self.now = ctx.get(1)?;
        Ok(())
    }

    fn answer(
        &self,
        state: &'static str,
        claimed_by: Option<&str>,
    ) -> rusqlite::Result<Option<String>> {
        match self.part.as_str() {
            "state" => Ok(Some(state.to_owned())),
            "claimed_by" => Ok(claimed_by.map(str::to_owned)),
            other => Err(function_error(format!(
                "no part {other:?} of an extension state"
            ))),
        }
    }
}

/// The turn as its delivery stores it, its steps folded so far, and the
/// detail of the last one.
struct TurnFold {
    now: i64,
    turn: ChatTurn,
    state: ChatState<String>,
    detail: Option<String>,
}

struct Turn;
impl Aggregate<Option<TurnFold>, Option<String>> for Turn {
    fn init(&self, _: &mut Context<'_>) -> rusqlite::Result<Option<TurnFold>> {
        Ok(None)
    }

    fn step(&self, ctx: &mut Context<'_>, fold: &mut Option<TurnFold>) -> rusqlite::Result<()> {
        if fold.is_none() {
            let turn: ChatTurn = json(&ctx.get::<String>(1)?)?;
            *fold = Some(TurnFold {
                now: ctx.get(0)?,
                state: ChatState::new(turn.needs_approval),
                turn,
                detail: None,
            });
        }
        let (Some(fold), Some(step)) = (fold.as_mut(), ctx.get::<Option<String>>(2)?) else {
            return Ok(());
        };
        let step: ChatStep = json(&step)?;
        fold.state
            .observe(step.step, step.failure, step.by, ctx.get(4)?);
        fold.detail = ctx.get(3)?;
        Ok(())
    }

    fn finalize(
        &self,
        _: &mut Context<'_>,
        fold: Option<Option<TurnFold>>,
    ) -> rusqlite::Result<Option<String>> {
        let Some(fold) = fold.flatten() else {
            return Ok(None);
        };
        let (status, holder) = fold.state.status(fold.now);
        let turn = &fold.turn;
        let files: Vec<_> = turn
            .attachments
            .iter()
            .map(
                |file| json!({"name": file.name, "media_type": file.media_type, "size": file.size}),
            )
            .collect();
        Ok(Some(
            json!({
                "provider": turn.provider,
                "conversation": turn.conversation,
                "model": turn.model,
                "submit": turn.submit,
                "state": status.as_str(),
                "claimed_by": holder,
                "detail": fold.detail,
                "attachments": files,
            })
            .to_string(),
        ))
    }
}

fn json<T: serde::de::DeserializeOwned>(text: &str) -> rusqlite::Result<T> {
    serde_json::from_str(text).map_err(|error| function_error(error.to_string()))
}

struct ImportJob;
impl Aggregate<(OrderedSummaryQuery, Vec<ImportJobEvent>), Option<String>> for ImportJob {
    fn init(
        &self,
        _: &mut Context<'_>,
    ) -> rusqlite::Result<(OrderedSummaryQuery, Vec<ImportJobEvent>)> {
        Ok((OrderedSummaryQuery::default(), Vec::new()))
    }

    fn step(
        &self,
        ctx: &mut Context<'_>,
        (asked, events): &mut (OrderedSummaryQuery, Vec<ImportJobEvent>),
    ) -> rusqlite::Result<()> {
        asked.read(ctx)?;
        events.push(ImportJobEvent {
            request: String::new(),
            kind: ctx.get(2)?,
            by: ctx.get(3)?,
            at: ctx.get(4)?,
            position: None,
            counts: ImportJobCounts::default(),
            detail: None,
        });
        Ok(())
    }

    fn finalize(
        &self,
        _: &mut Context<'_>,
        folded: Option<(OrderedSummaryQuery, Vec<ImportJobEvent>)>,
    ) -> rusqlite::Result<Option<String>> {
        let Some((asked, events)) = folded else {
            return Ok(None);
        };
        let (status, holder) = import_job_status(&events, asked.now);
        asked.answer(status.as_str(), holder)
    }
}

pub(super) fn register(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_aggregate_function("pl_chat_turn", 5, FLAGS, Turn)?;
    conn.create_aggregate_function("pl_import_job", 5, FLAGS, ImportJob)
}
