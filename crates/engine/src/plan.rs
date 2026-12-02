//! What the loop knows about each input between passes, and one input's
//! work in a pass.

use crate::pool::{self, Job, JobResult, Priority};
use polylogue_model::Json;
use polylogue_sources::OriginSpec;
use polylogue_store::{Batch, Change, FileFacts, InputKey, LatestChain, Observation};
use std::path::{Path, PathBuf};

/// What the loop knows of a watched path between passes: its input, the
/// file facts and the stored chain and length the capture writer
/// acknowledged, and the facts a read failed at. How far the chain is
/// parsed is its stored parse state, read from the index when a plan needs
/// it.
pub(crate) struct InputState {
    pub(crate) input_id: String,
    pub(crate) origin: &'static OriginSpec,
    pub(crate) facts: Option<FileFacts>,
    pub(crate) stored: u64,
    /// The revision chain whose bytes are stored, from confirmed metadata
    /// or a writer acknowledgment. Unknown until one supplies it.
    pub(crate) chain: Option<i64>,
    /// The file facts a read failed at when no parse state could record the
    /// failure (nothing of the file was stored, or the record itself failed):
    /// the file is tried again only when its bytes change or the daemon
    /// restarts. A failure the parse state records is that table's fact.
    pub(crate) unread: Option<FileFacts>,
}

impl InputState {
    pub(crate) fn new(input_id: String, origin: &'static OriginSpec) -> Self {
        Self {
            input_id,
            origin,
            facts: None,
            stored: 0,
            chain: None,
            unread: None,
        }
    }

    /// Planned but never read: no facts observed, no failed read, nothing
    /// stored.
    pub(crate) fn never_read(&self) -> bool {
        self.facts.is_none() && self.unread.is_none() && self.stored == 0 && self.chain.is_none()
    }

    /// Take a chain's stored length.
    pub(crate) fn take_progress(&mut self, progress: &LatestChain) {
        self.chain = Some(progress.chain);
        self.stored = progress.stored;
    }

    /// Adopt what the archive confirms of the input.
    pub(crate) fn adopt_confirmed(
        &mut self,
        input_id: &str,
        origin: &'static OriginSpec,
        facts: Option<FileFacts>,
        progress: Option<&LatestChain>,
    ) {
        let chain = progress.map(|p| p.chain);
        let stored = progress.map_or(0, |p| p.stored);
        let same = self.input_id == input_id
            && self.origin.name == origin.name
            && self.chain == chain
            && self.stored == stored;
        if self.facts != facts || !same {
            self.unread = None;
        }
        self.input_id = input_id.into();
        self.origin = origin;
        self.facts = facts;
        self.chain = chain;
        self.stored = stored;
    }

    /// A new scope reads progress again from the index.
    pub(crate) fn discard_confirmed(&mut self) {
        *self = Self::new(std::mem::take(&mut self.input_id), self.origin);
    }
}

/// What a watched input's stored chain needs, judged from its committed
/// parse state ([`polylogue_model::chain::due`]).
pub(crate) fn chain_parse_need(
    origin: &OriginSpec,
    stored: u64,
    latest: &LatestChain,
) -> polylogue_model::chain::ParseNeed {
    polylogue_model::chain::parse_need(
        &latest.state,
        &polylogue_model::chain::ChainFacts {
            stored,
            repeated_by: None,
            own_from: 0,
            parser: Some(origin.parse_version()),
            finished: latest.imported || origin.route.is_imported(),
        },
    )
}

/// One input's work in this pass, advanced job by job.
pub(crate) struct Plan {
    pub(crate) path: PathBuf,
    pub(crate) origin: &'static OriginSpec,
    pub(crate) input: InputKey,
    pub(crate) change: Change,
    pub(crate) observation: Option<Observation>,
    pub(crate) facts: Option<FileFacts>,
    pub(crate) size: u64,
    pub(crate) stored_upto: u64,
    pub(crate) parse_pos: u64,
    pub(crate) storing_started: bool,
    /// Capture continues and parsing waits: a byte read, a source not yet
    /// confirmed, or a parse that failed after its bytes were stored.
    pub(crate) storing_only: bool,
    pub(crate) parser_state: Option<Json>,
    /// The names of the ranges read so far in this pass, with the parser
    /// state they belong to.
    pub(crate) names: Option<crate::chain_names::CarriedNames>,
    /// The chain the parse continues, kept across jobs.
    pub(crate) parser_chain: Option<i64>,
    pub(crate) span: u64,
    pub(crate) chunk: u64,
    pub(crate) priority: Priority,
    /// A location the loop keeps watching (not a one-off import).
    pub(crate) tracked: bool,
    /// Parsing follows a rollout's capture in this pass.
    pub(crate) capture_followup: bool,
    /// Its place in the order a turn reads new files in (newest first, the
    /// origins taking turns); bulk work is handed to the pool in this order
    /// across plain files, captured rollouts and exports. None for work
    /// outside that order (live input, stored chains).
    pub(crate) turn: Option<usize>,
    pub(crate) failed: bool,
    /// The chain's parse state records this plan's failure or refusal.
    pub(crate) failure_recorded: bool,
    /// The parser's failure the plan recorded, and the stored length it was
    /// recorded at.
    pub(crate) failed_at: Option<(polylogue_model::ChainFailure, u64)>,
    pub(crate) replace: bool,
    /// The bytes after `parse_pos` are an incomplete last record.
    pub(crate) waiting: bool,
    /// The input will not grow (an import, an export member): the end of its
    /// bytes ends its last record.
    pub(crate) input_finished: bool,
    /// Where the input's bytes come from.
    pub(crate) source: pool::Bytes,
    /// A private view of the sampled bytes, acquired after concurrent growth.
    pub(crate) frozen_file: Option<crate::read::FrozenFile>,
    /// The end of the last range parsed: once it reaches a copy's stop, the
    /// parse has read every complete record the shared bytes hold.
    pub(crate) read_to: u64,
    /// How the file's new bytes are recorded as read, for a task that
    /// stores them on a worker (an export's file).
    pub(crate) source_read: Option<crate::source_read::SourceReadContext>,
}

impl Plan {
    /// A plan that parses bytes the archive stored, from `parse_pos`, and
    /// stores nothing: an index pending against its archive (a rebuild, a file that
    /// moved or went, an import).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stored(
        path: PathBuf,
        origin: &'static OriginSpec,
        input: InputKey,
        change: Change,
        facts: Option<FileFacts>,
        size: u64,
        parse_pos: u64,
        source: pool::Bytes,
        chunk: u64,
        tracked: bool,
    ) -> Plan {
        let parser_chain = match (&change, &source) {
            (Change::First | Change::Rewritten, _) => None,
            (Change::Reparse { chain }, _) | (_, pool::Bytes::Unloaded { chain, .. }) => {
                Some(*chain)
            }
            _ => None,
        };
        Plan {
            span: span(origin, &path, chunk),
            path,
            origin,
            input,
            change,
            observation: None,
            facts,
            size,
            stored_upto: size,
            parse_pos,
            storing_started: false,
            storing_only: false,
            parser_state: None,
            names: None,
            parser_chain,
            chunk,
            priority: Priority::Bulk,
            tracked,
            capture_followup: false,
            turn: None,
            failed: false,
            failure_recorded: false,
            failed_at: None,
            replace: false,
            waiting: false,
            input_finished: false,
            source,
            frozen_file: None,
            read_to: parse_pos,
            source_read: None,
        }
    }

    pub(crate) fn finished(&self) -> bool {
        self.failed
            || (self.storing_only && self.observation.is_none() && self.stored_upto >= self.size)
            || (self.observation.is_none()
                && self.stored_upto >= self.size
                && (self.waiting || self.parse_pos >= self.size))
    }

    /// The byte range the next job reads.
    pub(crate) fn next_range(&self) -> (u64, u64) {
        let start = if self.storing_only {
            self.stored_upto
        } else {
            self.parse_pos
        };
        let end = self.size.min(start.saturating_add(self.span));
        (start, end)
    }

    pub(crate) fn next_job(&mut self) -> Job {
        let (start, end) = self.next_range();
        let store_from = (end > self.stored_upto
            || self.size == 0 && self.observation.is_some() && !self.storing_started)
            .then_some(self.stored_upto);
        let (change, observation, continues, length) = match store_from {
            None if self.size == 0 && self.observation.is_some() => {
                // An empty file still commits its revision and file facts.
                (self.change.clone(), self.observation.take(), false, end)
            }
            Some(_) if !self.storing_started => {
                (self.change.clone(), self.observation.take(), false, end)
            }
            Some(_) => (self.change.clone(), None, true, end),
            None => (
                match self.change {
                    Change::Reparse { chain } => Change::Reparse { chain },
                    _ => Change::Unchanged,
                },
                None,
                false,
                self.stored_upto,
            ),
        };
        Job {
            source_read: None,
            capture_followup: self.capture_followup,
            frozen_file: self.frozen_file.clone(),
            path: self.path.clone(),
            origin: self.origin,
            input: self.input.clone(),
            change,
            observation,
            continues,
            start,
            store_from,
            end,
            at_end: end == self.size,
            finished: self.input_finished && end == self.size,
            length,
            parser_state: self.parser_state.take(),
            names: self.names.take(),
            parser_chain: self.parser_chain,
            store_only: self.storing_only,
            priority: self.priority,
            source: self.source.clone(),
        }
    }

    pub(crate) fn apply(&mut self, d: JobResult, parsed: bool) {
        if let Some(file) = d.frozen_file {
            self.frozen_file = Some(file);
        }
        if let Some(chain) = d.chain {
            self.parser_chain = Some(chain);
        }
        // Parsing can fail after new source bytes were sent to the writer.
        // Its rejected writes reload their checkpoints through the existing
        // write report; a parse failure must still remember the stored prefix.
        if (d.outcome.is_ok() || d.stored > 0) && d.end > self.stored_upto {
            self.stored_upto = d.end;
            self.storing_started = true;
        }
        match d.outcome {
            pool::JobOutcome::Restart => {
                // Without the parse it continues, the chain is read again
                // from its first byte, which gives the same parse.
                self.parse_pos = 0;
                self.read_to = 0;
                self.parser_state = None;
                self.names = None;
                self.replace = true;
                return;
            }
            pool::JobOutcome::Failed { error, recorded } => {
                if recorded && let crate::EngineError::Chain(failure) = &error {
                    self.failed_at = Some((failure.clone(), d.end));
                }
                self.failure_recorded |= recorded;
                if d.stored > 0 {
                    // The parser failed after its bytes were stored. Keep its last
                    // valid cursor while continuing byte cursor through EOF.
                    self.storing_only = true;
                    self.parser_state = d.parser_state;
                    return;
                }
                self.failed = true;
                self.parser_state = d.parser_state;
                return;
            }
            pool::JobOutcome::Cancelled(_)
            | pool::JobOutcome::Refused(_)
            | pool::JobOutcome::WriteFailed(_) => {
                self.failed = true;
                self.parser_state = d.parser_state;
                return;
            }
            pool::JobOutcome::Ok => {}
        }
        self.parser_state = d.parser_state;
        self.names = d.names;
        if parsed {
            self.read_to = d.end;
        }
        if !parsed {
            self.parse_pos = d.end;
        } else if d.parsed_upto > d.start {
            self.parse_pos = d.parsed_upto;
            self.span = self.chunk;
        } else if d.end < self.size {
            // One record is longer than the range read: read more of it.
            self.span = (d.end - d.start).saturating_mul(2);
        } else {
            // Only an incomplete last record remains; it is parsed when the
            // file grows, from `parse_pos`, which stays before it.
            self.waiting = self.parse_pos < self.size;
        }
    }
}

/// Whether `origin` reads the input at `path` whole, as one document.
pub(crate) fn whole(origin: &OriginSpec, path: &Path) -> bool {
    (origin.open)(path).is_some_and(|p| p.is_document())
}

/// The range a plan's first job reads: a document whole, lines by chunk.
pub(crate) fn span(origin: &OriginSpec, path: &Path, chunk: u64) -> u64 {
    if whole(origin, path) { u64::MAX } else { chunk }
}

/// The key of input `id` read by `origin`; an imported input takes the
/// origin's imported route.
pub(crate) fn input_key(id: impl Into<String>, origin: &OriginSpec, imported: bool) -> InputKey {
    InputKey {
        id: id.into(),
        format: origin.name.into(),
        route: if imported {
            origin.route.imported()
        } else {
            origin.route
        },
    }
}

/// A batch for `input` that carries no observation, bytes or rows: callers
/// set the fields they carry.
pub(crate) fn batch(input: InputKey, change: Change, length: u64) -> Batch {
    Batch {
        input,
        change,
        observation: None,
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    }
}

impl crate::Engine {
    /// The parser state a plan continuing `chain` at `cursor` resumes from:
    /// the state the chain's committed parse recorded there, when that parse
    /// is under `version` and stands exactly at `cursor`.
    pub(crate) fn restored_parser_state(
        &self,
        reader: &polylogue_store::Reader<'_>,
        input: &str,
        chain: i64,
        cursor: u64,
        version: &str,
    ) -> Result<Option<Json>, crate::EngineError> {
        let state = reader.chain_state(input, chain)?;
        if state.version() != Some(version) || state.parsed_to() != cursor {
            return Ok(None);
        }
        let Some(resume) = state.resume() else {
            return Ok(None);
        };
        // Metadata validates the existing byte prefix without rereading it.
        reader.stored_chain(input, chain, cursor)?;
        Ok(Some(resume.0.clone().unwrap_or(Json::Null)))
    }
}

#[cfg(test)]
mod tests;
