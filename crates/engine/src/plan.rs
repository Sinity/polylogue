//! What the loop knows about each input between passes, and one input's
//! work in a pass.

use crate::pool::{self, Job, JobResult, Priority};
use polylogue_model::Json;
use polylogue_sources::{OriginSpec, Parse};
use polylogue_store::{Batch, Change, FileFacts, InputKey, LatestChain};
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
        chain: Option<i64>,
        stored: u64,
    ) {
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
    latest: &LatestChain,
) -> polylogue_model::chain::ParseNeed {
    polylogue_model::chain::parse_need(
        &latest.state,
        &polylogue_model::chain::ChainFacts {
            stored: latest.stored,
            repeated_by: None,
            own_from: 0,
            parser: Some(origin.parse_version()),
            finished: latest.imported || origin.route.is_imported(),
        },
    )
}

/// How a plan is executed. Only range work returns another byte-range job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    Range,
    Export,
    Replace,
}

impl Work {
    pub(crate) fn parse(parser: Option<&Parse>) -> Self {
        if matches!(parser, Some(Parse::Export(_))) {
            Self::Export
        } else {
            Self::Range
        }
    }
}

/// One input's work in this pass, advanced job by job.
pub(crate) struct ParseWork {
    pub(crate) path: PathBuf,
    pub(crate) origin: &'static OriginSpec,
    pub(crate) input: InputKey,
    pub(crate) chain: i64,
    pub(crate) size: u64,
    pub(crate) parse_pos: u64,
    pub(crate) work: Work,
    pub(crate) parser_state: Option<Json>,
    pub(crate) names: Option<crate::chain_names::CarriedNames>,
    pub(crate) span: u64,
    pub(crate) chunk: u64,
    pub(crate) priority: Priority,
    pub(crate) turn: Option<usize>,
    pub(crate) failed: bool,
    pub(crate) failure_recorded: bool,
    pub(crate) waiting: bool,
    pub(crate) input_finished: bool,
    pub(crate) source: pool::Bytes,
}

impl ParseWork {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stored(
        path: PathBuf,
        origin: &'static OriginSpec,
        input: InputKey,
        chain: i64,
        size: u64,
        parse_pos: u64,
        source: pool::Bytes,
        chunk: u64,
    ) -> Self {
        let work = Work::parse((origin.open)(&path).as_ref());
        Self {
            span: span(origin, &path, chunk),
            path,
            origin,
            input,
            chain,
            size,
            parse_pos,
            work,
            parser_state: None,
            names: None,
            chunk,
            priority: Priority::Bulk,
            turn: None,
            failed: false,
            failure_recorded: false,
            waiting: false,
            input_finished: false,
            source,
        }
    }

    pub(crate) fn finished(&self) -> bool {
        self.failed || self.waiting || self.parse_pos >= self.size
    }

    pub(crate) fn next_range(&self) -> (u64, u64) {
        (
            self.parse_pos,
            self.size.min(self.parse_pos.saturating_add(self.span)),
        )
    }

    pub(crate) fn next_job(&mut self) -> Job {
        let (start, end) = self.next_range();
        Job {
            path: self.path.clone(),
            origin: self.origin,
            input: self.input.clone(),
            chain: self.chain,
            start,
            end,
            at_end: end == self.size,
            finished: self.input_finished && end == self.size,
            length: self.size,
            parser_state: self.parser_state.take(),
            names: self.names.take(),
            priority: self.priority,
            source: self.source.clone(),
        }
    }

    pub(crate) fn apply(&mut self, d: JobResult) {
        match d.outcome {
            pool::JobOutcome::Restart => {
                self.parse_pos = 0;
                self.parser_state = None;
                self.names = None;
                self.work = Work::Replace;
                return;
            }
            pool::JobOutcome::Failed { recorded, .. } => {
                self.failure_recorded |= recorded;
                self.failed = true;
                return;
            }
            pool::JobOutcome::Cancelled(_)
            | pool::JobOutcome::Refused(_)
            | pool::JobOutcome::WriteFailed(_) => {
                self.failed = true;
                return;
            }
            pool::JobOutcome::Ok => {}
        }
        self.parser_state = d.parser_state;
        self.names = d.names;
        if d.parsed_upto > d.start {
            self.parse_pos = d.parsed_upto;
            self.span = self.chunk;
        } else if d.end < self.size {
            // The current record extends past this range.
            self.span = (d.end - d.start).saturating_mul(2);
        } else {
            self.waiting = true;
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

#[cfg(test)]
mod tests;
