//! The receipts of capture reads: what every capture read of one source is
//! recorded with ([`polylogue_store::capture_read::SourceRead`]), and the
//! source state a plan decides from. Only the receiving I/O path creates
//! receipts; parser payloads do not.
use crate::*;
use polylogue_store::source_read::{RawRange, ReadRoute, SourceRead, SourceSelector};

/// What every capture-read receipt of one source is built from: the source,
/// how it was acquired and when.
#[derive(Debug, Clone)]
pub(crate) struct SourceReadContext {
    pub source: SourceSelector,
    pub route: ReadRoute,
    pub clock: polylogue_model::WallClock,
    /// The facts of the file version the plan chose. Growth during capture
    /// needs a fresh proof of the archive prefix.
    pub facts: Option<FileFacts>,
}
impl SourceReadContext {
    pub(crate) fn finish(&self, range: RawRange, hash: polylogue_model::BlobHash) -> SourceRead {
        SourceRead {
            version: SourceRead::VERSION,
            route: self.route,
            source: self.source.clone(),
            range,
            hash,
            observed_at: self.clock.now().into(),
            file_state: None,
            raw_total: None,
            chunks: Vec::new(),
        }
    }
    pub(crate) fn finish_file(
        &self,
        range: RawRange,
        hash: polylogue_model::BlobHash,
        input: InputKey,
        observed: polylogue_store::source_read::FileSnapshot,
        role: polylogue_store::source_read::RawStreamRole,
        window: RawRange,
    ) -> SourceRead {
        self.finish_observed(
            range,
            hash,
            self.observed_file(input, observed, role, window),
        )
    }
    pub(crate) fn observed_file(
        &self,
        input: InputKey,
        observed: polylogue_store::source_read::FileSnapshot,
        role: polylogue_store::source_read::RawStreamRole,
        window: RawRange,
    ) -> polylogue_store::source_read::SourceFileState {
        polylogue_store::source_read::SourceFileState::File {
            stream: polylogue_store::source_read::RawStream {
                source: self.source.clone(),
                input,
                role,
            },
            observed,
            window,
        }
    }
    pub(crate) fn finish_observed(
        &self,
        range: RawRange,
        hash: polylogue_model::BlobHash,
        file_state: polylogue_store::source_read::SourceFileState,
    ) -> SourceRead {
        use polylogue_store::source_read::{RawStream, RawStreamRole, SourceFileState};
        let window = file_state.window();
        let complete = range.end == window.end
            && !matches!(
                &file_state,
                SourceFileState::File {
                    stream: RawStream { role: RawStreamRole::ProviderBytes, .. },
                    observed,
                    ..
                } if range.end < observed.size
            );
        let mut record = self.finish(range, hash);
        record.file_state = Some(file_state);
        record.raw_total = complete.then_some(window.end);
        record
    }
}

impl Engine {
    /// The source state a plan decides from, read from committed state, so
    /// the thread that hands out parse work never waits behind the writer's
    /// queue for it; a path has one job at a time and its own writes commit
    /// before its next job is planned, so that read already holds them.
    pub(crate) fn source_snapshot(
        &self,
        source: SourceSelector,
    ) -> Result<polylogue_store::source_read::SourceSnapshot, EngineError> {
        Ok(self.reads.reader()?.source_snapshot(source)?)
    }

    pub(crate) fn source_read_context(
        &self,
        path: &Path,
        origin: &str,
        route: ReadRoute,
    ) -> SourceReadContext {
        SourceReadContext {
            source: SourceSelector {
                origin: origin.into(),
                machine: self.config.machine.clone(),
                path_bytes: path.as_os_str().as_encoded_bytes().to_vec(),
            },
            route,
            clock: self.config.clock.clone(),
            facts: None,
        }
    }
}
