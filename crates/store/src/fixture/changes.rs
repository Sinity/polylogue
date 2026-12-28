//! How a test states one step of an input: what changed, and the rows a
//! parse of it gave. The archive gets the [`Store`] it amounts to, found
//! from what is stored, and the index the [`Parsed`] rows.
use crate::input_rows::EntryNumber;
use crate::read::RevisionPoint;
use crate::staging::{Op, PreparedBody, PreparedBytes, Store};
use crate::writer::{ParseCheckpoint, ParsePart, Parsed};
use crate::{InFlight, InputKey, Observation, Result, StoreError};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Change {
    /// Everything the input holds, seen for the first time.
    First,
    /// Everything it holds, in place of what it held.
    Rewritten,
    /// The bytes from `from` on.
    Appended { from: u64 },
    /// A later range of the read that stored the newest revision.
    Continued,
    /// It still holds the newest revision.
    Unchanged,
    /// It holds this stored revision.
    Observed { revision: i64, chain: i64 },
    /// It is gone.
    Disappeared,
    /// Stored bytes of this chain are parsed.
    Reparse { chain: i64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    pub input: InputKey,
    pub change: Change,
    pub observation: Option<Observation>,
    /// How much of the chain is stored after the step.
    pub length: u64,
    pub parse: Vec<ParsePart>,
    pub release: InFlight,
}

impl Batch {
    /// The parse this states of stored bytes, going on from `checkpoint`.
    pub fn parsed(self, checkpoint: ParseCheckpoint) -> Parsed {
        Parsed {
            parts: self.parse,
            checkpoint,
            release: self.release,
        }
    }

    /// The parse of the bytes this step stored.
    pub(crate) fn into_parsed(self, stored: &crate::staging::StoredInput) -> Self {
        Self {
            input: InputKey {
                id: stored.input.clone(),
                ..self.input
            },
            change: Change::Reparse {
                chain: stored.chain,
            },
            observation: None,
            length: stored.length,
            ..self
        }
    }
}

/// A step and its bytes. Without bytes, those its length asks for are made
/// up, unlike any made up before.
#[derive(Clone)]
pub struct PreparedBatch {
    batch: Batch,
    body: PreparedBody,
    /// The newest revision a test says the step was compared with; `None`
    /// is the one stored now.
    expected: Option<Option<RevisionPoint>>,
}

impl PreparedBatch {
    pub fn new(batch: Batch, files: Vec<PreparedBytes>) -> Self {
        let mut body = PreparedBody::default();
        files.into_iter().for_each(|file| body.push(file));
        Self::of(batch, body)
    }

    pub fn of(batch: Batch, body: PreparedBody) -> Self {
        Self {
            batch,
            body,
            expected: None,
        }
    }

    pub fn with_expected_head(mut self, number: i64, chain: i64, length: u64) -> Self {
        self.expected = Some(Some(RevisionPoint {
            number,
            chain,
            length,
        }));
        self
    }

    pub fn expect_missing(mut self) -> Self {
        self.expected = Some(None);
        self
    }

    pub(crate) fn batch(&self) -> &Batch {
        &self.batch
    }

    pub(crate) fn batch_mut(&mut self) -> &mut Batch {
        &mut self.batch
    }

    pub(crate) fn files(&self) -> &[PreparedBytes] {
        self.body.parts()
    }

    #[cfg(test)]
    pub(crate) fn into_batch(self) -> Batch {
        self.batch
    }
}

impl crate::archive::writer::ArchiveSender {
    /// Stores one unit of steps.
    pub fn commit_batches(
        &self,
        unit: Vec<PreparedBatch>,
    ) -> Result<crate::archive::writer::StoredGroup> {
        self.commit_group(self.steps(unit)?)
    }

    /// What each step amounts to, given what is stored and the steps before
    /// it.
    pub fn steps(&self, unit: Vec<PreparedBatch>) -> Result<Vec<Store>> {
        let archive = self.location();
        let conn = crate::index::file::archive_sources(&archive.paths)?;
        let mut heads = HashMap::<String, Option<RevisionPoint>>::new();
        let mut newest = HashMap::<String, i64>::new();
        let mut steps = Vec::new();
        for PreparedBatch {
            batch,
            body: given,
            expected,
        } in unit
        {
            let stored = match heads.get(&batch.input.id) {
                Some(head) => *head,
                None => RevisionPoint::latest(&conn, &batch.input.id)?,
            };
            let head = expected.unwrap_or(stored);
            let made = given.parts().is_empty();
            let body = |from: u64| -> Result<PreparedBody> {
                if !made {
                    return Ok(given.clone());
                }
                let bytes = made_up(batch.length.saturating_sub(from));
                Ok(archive.prepare_bytes(&bytes[..])?.into())
            };
            let (op, seen) = match batch.change {
                Change::Appended { from } if head.is_some() => {
                    let to = RevisionPoint {
                        length: from,
                        ..head.expect("matched")
                    };
                    (
                        Op::Append {
                            to,
                            body: body(from)?,
                            end_only: None,
                        },
                        batch.observation,
                    )
                }
                Change::Continued => {
                    let to =
                        head.ok_or_else(|| StoreError::invalid("a continuation needs a revision"))?;
                    let body = body(to.length)?;
                    (
                        Op::Append {
                            to,
                            body,
                            end_only: None,
                        },
                        None,
                    )
                }
                Change::Unchanged if head.is_some() => {
                    let point = head.expect("matched");
                    (
                        Op::Seen {
                            over: point,
                            point,
                            compared: false,
                        },
                        batch.observation,
                    )
                }
                Change::Observed { revision, chain } => {
                    let point = RevisionPoint {
                        number: revision,
                        chain,
                        length: batch.length,
                    };
                    let over = head.unwrap_or(point);
                    (
                        Op::Seen {
                            over,
                            point,
                            compared: false,
                        },
                        batch.observation,
                    )
                }
                Change::Disappeared => {
                    let over = head
                        .ok_or_else(|| StoreError::invalid("an input never stored is not gone"))?;
                    (Op::Gone { over }, batch.observation)
                }
                Change::Reparse { .. } => {
                    return Err(StoreError::invalid("a parse stores no bytes"));
                }
                Change::First | Change::Rewritten | Change::Appended { .. } | Change::Unchanged => {
                    let body = body(0)?;
                    let first = head.is_none() || batch.change == Change::First;
                    let over = head;
                    (Op::Replace { over, first, body }, batch.observation)
                }
            };
            // Later steps of the unit name what this one makes.
            let newest = match newest.entry(batch.input.id.clone()) {
                std::collections::hash_map::Entry::Occupied(known) => known.into_mut(),
                std::collections::hash_map::Entry::Vacant(new) => {
                    new.insert(EntryNumber::newest(&conn, &batch.input.id)?)
                }
            };
            *newest = EntryNumber::number(
                *newest,
                seen.as_ref().map(|seen| seen.seen_at_ms),
                EntryNumber::digits(&conn)?,
            );
            let number = *newest;
            if let Op::Append { to, body, .. } = &op {
                heads.insert(
                    batch.input.id.clone(),
                    Some(RevisionPoint {
                        number,
                        chain: to.chain,
                        length: to.length + body.len(),
                    }),
                );
            } else if let Op::Replace { body, .. } = &op {
                heads.insert(
                    batch.input.id.clone(),
                    Some(RevisionPoint {
                        number,
                        chain: number,
                        length: body.len(),
                    }),
                );
            }
            let mut input = batch.input;
            if made && matches!(op, Op::Replace { .. }) {
                // Made-up bytes cannot have the hash an import is named by.
                input.route = polylogue_model::Route::Live;
            }
            steps.push(Store {
                input,
                op,
                seen,
                release: batch.release,
            });
        }
        Ok(steps)
    }
}

/// `length` bytes unlike those of the calls before.
fn made_up(length: u64) -> Vec<u8> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let next = NEXT.fetch_add(1, Ordering::Relaxed).to_le_bytes();
    next.into_iter().cycle().take(length as usize).collect()
}
