use super::*;
use polylogue_model::authorship::Authorship;
use polylogue_sources::assistant::{EventKind, Frame, MAX_FRAME, ORIGIN, Original};
use polylogue_store::archive::writer::Position;
use polylogue_store::staging::PreparedBatch;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct AssistantReceipt {
    pub request: AssistantCoordinate,
    pub session: polylogue_model::Reference,
    pub input: String,
    pub chain: i64,
    pub event_id: String,
    pub start: u64,
    pub end: u64,
    pub bytes: u64,
    pub hash: polylogue_model::BlobHash,
    pub position: Position,
    pub duplicate: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct AssistantCoordinate {
    pub session: String,
    pub turn: String,
    pub attempt: String,
    pub sequence: u64,
}

impl Engine {
    /// Runs on the existing owning loop. Only this entry point admits the
    /// native origin, so predecessor validation and admission are serialized.
    pub(crate) fn admit_assistant(
        &self,
        frame: Frame,
        author: Authorship,
    ) -> polylogue_store::Result<AssistantReceipt> {
        use polylogue_store::StoreError;
        frame
            .validate()
            .map_err(|reason| StoreError::Invalid(reason.into()))?;
        let namespace = serde_json::to_vec(&(&self.config.machine, &author.author))?;
        let scope = polylogue_model::BlobHash::of(&namespace).to_string();
        let original = Original {
            scope,
            author,
            frame,
        };
        let frame = &original.frame;
        let input = original.input();
        let event_id = original.event_id(&frame.attempt, frame.sequence);
        let mut bytes = serde_json::to_vec(&original)?;
        bytes.push(b'\n');
        if bytes.len() > MAX_FRAME {
            return Err(StoreError::Invalid(
                "assistant frame exceeds 512 KiB".into(),
            ));
        }
        let hash = polylogue_model::BlobHash::of(&bytes);
        let receipt = |chain, start, end, position, duplicate| AssistantReceipt {
            request: AssistantCoordinate {
                session: frame.session.clone(),
                turn: frame.turn.clone(),
                attempt: frame.attempt.clone(),
                sequence: frame.sequence,
            },
            session: polylogue_model::Reference::Session(original.session()),
            input: input.clone(),
            chain,
            event_id: event_id.clone(),
            start,
            end,
            bytes: end - start,
            hash,
            position: Position {
                inputs: position,
                ..Position::default()
            },
            duplicate,
        };
        if let Some(stored) =
            self.archive
                .assistant_event(&self.config.machine, &input, &event_id)?
        {
            if stored.hash != hash {
                return Err(StoreError::Conflict(
                    "assistant attempt sequence already has different bytes".into(),
                ));
            }
            return Ok(receipt(
                stored.chain,
                stored.start,
                stored.end,
                stored.commit,
                true,
            ));
        }

        if let Some(sequence) = frame.sequence.checked_sub(1) {
            let previous =
                self.assistant_predecessor(&input, &original.event_id(&frame.attempt, sequence))?;
            if !frame.event.follows(&previous) {
                return Err(StoreError::Conflict(
                    "assistant event cannot follow its predecessor".into(),
                ));
            }
        } else if let EventKind::Request {
            retry_of: Some(prior),
            ..
        } = &frame.event
        {
            let previous = self.assistant_predecessor(
                &input,
                &original.event_id(&prior.attempt, prior.sequence),
            )?;
            if !previous.terminal() {
                return Err(StoreError::Conflict(
                    "assistant retry needs a terminal predecessor attempt".into(),
                ));
            }
        }

        let head = self.archive.assistant_head(&input)?;
        let start = head.map_or(0, |point| point.length);
        let end = start
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| StoreError::Invalid("assistant stream offset overflow".into()))?;
        let change = head.map_or(polylogue_store::Change::First, |point| {
            polylogue_store::Change::Appended { from: point.length }
        });
        let prepared = self.archive.prepare_bytes(bytes.as_slice())?;
        let mut batch = crate::capture::batch(
            polylogue_store::InputKey {
                id: input.clone(),
                format: ORIGIN.into(),
                route: polylogue_model::Route::Recorded,
            },
            change,
            end,
        );
        batch.observation = Some(
            self.config
                .observation(std::path::Path::new(&event_id), None),
        );
        let item = PreparedBatch::new(batch, vec![prepared]);
        let item = match head {
            Some(point) => item.with_expected_head(point.number, point.chain, point.length),
            None => item.expect_missing(),
        };
        let admitted = self.writer.archive().admit_group(vec![item])?;
        let stored = admitted
            .outcome
            .into_iter()
            .next()
            .ok_or_else(|| StoreError::internal("assistant admission returned no receipt"))??;
        Ok(receipt(
            stored.chain,
            start,
            end,
            admitted.position.inputs,
            false,
        ))
    }

    fn assistant_predecessor(
        &self,
        input: &str,
        event: &str,
    ) -> polylogue_store::Result<EventKind> {
        let previous = self
            .archive
            .assistant_event(&self.config.machine, input, event)?
            .ok_or_else(|| {
                polylogue_store::StoreError::Conflict(
                    "assistant predecessor was not admitted".into(),
                )
            })?;
        let bytes = self.archive.assistant_frame_bytes(&previous, &self.blobs)?;
        Ok(serde_json::from_slice::<Original>(&bytes)?.frame.event)
    }
}
