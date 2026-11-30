//! Importing exports and other files by hand: a file, a
//! directory of them, or a nested container. A declared package structure
//! fixes the origins of its members before any bytes are committed.

use super::*;
use polylogue_model::HasCause;
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatus, ParseNeed};
use polylogue_sources::origin::Arrival;
use polylogue_store::staging::StoredInput;
use std::collections::BTreeSet;

mod assets;
mod authored;
mod bundle;
pub(crate) mod census;
pub(crate) mod exports;
mod package;
pub(crate) mod python_polylogue;
mod recognition;

struct StoredImport {
    path: PathBuf,
    origin: &'static OriginSpec,
    stored: StoredInput,
    executed: bool,
}

struct ImportItem {
    path: PathBuf,
    origin: &'static OriginSpec,
    facts: Option<FileFacts>,
    staged: StagedImport,
}

/// How an origin's parser reads a file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParserKind {
    Lines,
    Export,
    Other,
}

impl ParserKind {
    fn of(origin: &OriginSpec, path: &Path) -> Self {
        match (origin.open)(path) {
            Some(polylogue_sources::Parse::Lines(_)) => Self::Lines,
            Some(polylogue_sources::Parse::Export(_)) => Self::Export,
            _ => Self::Other,
        }
    }
}

/// One path of an import while its members arrive.
struct ImportRun {
    package: ImportPackage,
    path: PathBuf,
    import_id: String,
    authored_records: Vec<(PathBuf, String, polylogue_store::staging::PreparedBytes)>,
    original: Option<polylogue_model::BlobHash>,
    original_stored: bool,
    stored: Vec<StoredImport>,
    executed: BTreeSet<String>,
    /// Members handed on, refused ones included.
    members: usize,
    /// Members kept as their bytes because they could not be read as the
    /// archive they look like, with the reader's reason.
    not_expanded: BTreeMap<String, String>,
}

/// Most members of one import committed in one group.
const IMPORT_GROUP_MEMBERS: usize = 4096;
/// Most input bytes of one import's group, past which the group closes.
const IMPORT_GROUP_BYTES: u64 = 64 << 20;

impl Engine {
    /// Imports immutable content identified by the BLAKE3 of its original
    /// bytes. The writer confirms a matching stored extent or commits the
    /// newly prepared bytes before they are parsed.
    /// Origins read as whole documents still parse one document in one job.
    pub fn import(&mut self, paths: &[PathBuf]) -> Result<ImportReport, EngineError> {
        self.import_with_options(paths, &ImportOptions::default())
    }

    /// The import answers once its bytes are committed and it has waited up
    /// to `live_every` for their parse; what is not parsed by then stays
    /// pending for the catch-up sweep, and the report's position is the one
    /// a client waits on to read it.
    pub fn import_with_options(
        &mut self,
        paths: &[PathBuf],
        options: &ImportOptions,
    ) -> Result<ImportReport, EngineError> {
        let report = self.import_paths(paths, options);
        self.import_deadline = None;
        // What the import stored and did not parse is the sweep's.
        if report
            .as_ref()
            .is_ok_and(|report| !report.imported.is_empty() || !report.already_stored.is_empty())
        {
            self.catch_up.sweep_again();
        }
        report
    }

    fn import_paths(
        &mut self,
        paths: &[PathBuf],
        options: &ImportOptions,
    ) -> Result<ImportReport, EngineError> {
        let started = Instant::now();
        let mut report = ImportReport::default();
        if options.origin.as_deref() == Some(python_polylogue::VECTORS) {
            let [path] = paths else {
                return Err(polylogue_model::Reason::ImportOptions {
                    problem: format!(
                        "--origin {} names one Python Polylogue vector store",
                        python_polylogue::VECTORS
                    ),
                }
                .into());
            };
            if options.dry_run {
                return Err(polylogue_model::Reason::ImportOptions {
                    problem: format!("--dry-run does not apply to {}", python_polylogue::VECTORS),
                }
                .into());
            }
            report.python_import = Some(self.import_python_vectors(path)?);
            report.pass.seconds = started.elapsed().as_secs_f64();
            return Ok(report);
        }
        // One write group may contain members of several paths. Each path
        // still has its own import identity and receipt.
        let mut runs = Vec::<ImportRun>::new();
        let mut queued = Vec::new();
        let mut queued_bytes = 0;
        for path in paths {
            let archive = self.archive.clone();
            let mut current = None;
            let mut failed = None;
            let walked =
                package::walk(
                    path,
                    &archive,
                    options.origin.as_deref(),
                    &mut |walked| match walked {
                        package::Walked::Top(top) => {
                            current = Some(runs.len());
                            runs.push(self.begin_import(path, &top, options));
                            Ok(())
                        }
                        package::Walked::Member(member) => {
                            let at = current.expect("the top is walked before its members");
                            if let Some(item) =
                                Self::import_member(&mut runs[at], *member, options, &mut report)
                            {
                                queued_bytes += item.staged.prepared.len();
                                queued.push((at, item));
                                if queued.len() >= IMPORT_GROUP_MEMBERS
                                    || queued_bytes >= IMPORT_GROUP_BYTES
                                {
                                    queued_bytes = 0;
                                    self.store_queued_imports(
                                        &mut runs,
                                        std::mem::take(&mut queued),
                                        &mut report,
                                    )
                                    .map_err(|error| {
                                        failed = Some(error);
                                        std::io::Error::other("the import stopped")
                                    })?;
                                }
                            }
                            Ok(())
                        }
                    },
                );
            if let Some(error) = failed {
                return Err(error);
            }
            match walked {
                Ok(refused) => {
                    for (file, error) in refused {
                        recognition::file_refused(&mut report, &file, error);
                    }
                }
                Err(error) => recognition::file_refused(&mut report, path, error),
            }
            if let Some(at) = current {
                if runs[at].members == 0 {
                    runs.pop();
                } else if !runs[at].authored_records.is_empty() {
                    // Restore authored requests in the order their paths
                    // were submitted, releasing the bundle's staged bytes.
                    queued_bytes = 0;
                    self.store_queued_imports(&mut runs, std::mem::take(&mut queued), &mut report)?;
                    self.restore_import_authored(&mut runs[at], &mut report)?;
                }
            }
        }
        self.store_queued_imports(&mut runs, queued, &mut report)?;
        let mut stored_packages = Vec::with_capacity(runs.len());
        for mut run in runs {
            if run.original_stored {
                run.package.original = run.original;
            }
            report.packages.push(run.package);
            stored_packages.push(run.stored);
        }
        if options.dry_run {
            report.pass.seconds = started.elapsed().as_secs_f64();
            return Ok(report);
        }
        report.pass.record_writes(self.flush_writes()?);
        report.user_state.applied += report.pass.authored.applied;
        report.user_state.present += report.pass.authored.present;
        self.refresh_import_assets(&mut report.pass)?;
        report.position = self.writer.archive().committed_position();
        if stored_packages.iter().any(|package| !package.is_empty()) {
            self.read_import_receipt(&stored_packages, &mut report)?;
            // The writer's summary worker computes the imported sessions'
            // summaries beside their parses, newest first.
            report.pass.derivation_pending = self.writer.summaries_pending()? > 0;
        }
        report.pass.seconds = started.elapsed().as_secs_f64();
        Ok(report)
    }

    fn read_import_receipt(
        &self,
        packages: &[Vec<StoredImport>],
        report: &mut ImportReport,
    ) -> polylogue_store::Result<()> {
        let reader = self.import_reads.reader()?;
        let inputs = packages
            .iter()
            .flatten()
            .filter(|member| member.origin.support == Support::Parsed)
            .map(|member| member.stored.input.clone())
            .collect::<Vec<_>>();
        report.pass.sessions_derived = reader.derive_import_summaries(&inputs)?;

        // Summary writes end the earlier read. All evidence for the receipt
        // comes from one subsequent snapshot of the installed index.
        let inputs_position = reader.read_position()?.inputs;
        let includes_import =
            u64::try_from(inputs_position).is_ok_and(|position| position >= report.position.inputs);
        let summaries_pending = reader.import_inputs_with_pending_summaries(&inputs)?;
        let mut pending = Vec::new();
        let mut failed = Vec::new();
        for (package, members) in report.packages.iter_mut().zip(packages) {
            let inputs = members
                .iter()
                .map(|member| member.stored.input.clone())
                .collect::<Vec<_>>();
            let counts = reader.import_counts(&inputs)?;
            package.sessions = counts.sessions;
            package.documents = counts.documents;
            for member in members
                .iter()
                .filter(|member| member.origin.support == Support::Parsed)
            {
                let input = &member.stored.input;
                let state = reader.chain_state(input, member.stored.chain)?;
                let facts = import_chain_facts(member.origin, &member.stored);
                let outcomes = state.counts();
                if includes_import
                    && state.version() == facts.parser.as_deref()
                    && (outcomes.skipped != 0 || outcomes.unreadable != 0)
                {
                    report.record_outcomes.push(ImportRecordOutcome {
                        path: member.path.clone(),
                        records: reader.import_record_outcomes(
                            input,
                            member.stored.chain,
                            outcomes,
                        )?,
                    });
                }
                match polylogue_model::chain::status(&state, &facts) {
                    ChainStatus::Done if includes_import && !summaries_pending.contains(input) => {}
                    ChainStatus::Refused { .. } | ChainStatus::Failed { .. } if includes_import => {
                        if let ChainState::Failed { failure, .. } = state {
                            failed.push(polylogue_model::Failure::new(
                                member.path.display(),
                                &failure,
                            ));
                        }
                    }
                    _ => pending.push(member.path.clone()),
                }
            }
        }
        if !pending.is_empty()
            || !failed.is_empty()
            || report
                .record_outcomes
                .iter()
                .any(|outcome| outcome.records.counts.unreadable > 0)
        {
            report.readable = Readable::Incomplete { pending, failed };
        }
        Ok(())
    }

    /// An import of `path` begins once the walk has read what was given:
    /// its identity follows the path, the receiver and those bytes (a
    /// container by its own bytes, so a changed container holding the same
    /// members is another import).
    fn begin_import(
        &self,
        path: &Path,
        top: &[(PathBuf, polylogue_model::BlobHash)],
        options: &ImportOptions,
    ) -> ImportRun {
        ImportRun {
            package: ImportPackage {
                path: path.to_path_buf(),
                ..Default::default()
            },
            path: path.to_path_buf(),
            import_id: import_identity(
                &self.config.machine,
                path,
                options.authorship.as_ref(),
                top.iter().map(|(at, hash)| (at.as_path(), *hash)),
            ),
            authored_records: Vec::new(),
            original: None,
            stored: Vec::new(),
            executed: BTreeSet::new(),
            original_stored: false,
            members: 0,
            not_expanded: BTreeMap::new(),
        }
    }

    /// Classifies one member and returns the original to store.
    fn import_member(
        run: &mut ImportRun,
        member: package::Member,
        options: &ImportOptions,
        report: &mut ImportReport,
    ) -> Option<ImportItem> {
        run.members += 1;
        report.scratch_peak = report
            .scratch_peak
            .max(polylogue_store::staging::held_bytes());
        let container_member = member
            .in_container
            .as_ref()
            .map(|place| ImportContainerMember {
                container: place.container,
                position: place.position,
            });
        let Some(origin) = member.origin else {
            let reason = member
                .refusal
                .unwrap_or_else(|| "no declared structure matched".into());
            recognition::refuse(report, &member.path, reason.clone());
            report.members.push(ImportClassification {
                path: member.path,
                container_member,
                origin: None,
                class: "refused".into(),
                reason: Some(reason),
            });
            return None;
        };
        classify_accepted(
            report,
            &mut run.package,
            &member.path,
            container_member,
            origin,
        );
        // A damaged archive kept as its bytes is said so, with the reader's
        // reason: a person learns their download is broken.
        if let Some(reason) = &member.not_expanded {
            run.not_expanded
                .insert(member.bytes.hash().to_string(), reason.clone());
            if let Some(classification) = report.members.last_mut() {
                classification.class = "kept as a file, not expanded".into();
                classification.reason = Some(reason.clone());
            }
            // Status shows recent warnings: it says so too.
            polylogue_store::log!(
                warning,
                "{}: kept as a file, not expanded: {reason}",
                member.path.display()
            );
            report.pass.errors.push(polylogue_model::Failure::stated(
                member.path.display(),
                polylogue_model::Cause::Content,
                polylogue_model::Code::Import,
                format!("kept as a file, not expanded: {reason}"),
            ));
        }
        if options.dry_run {
            return None;
        }
        if member.in_container.is_none() && member.path == run.path {
            run.original = Some(member.bytes.hash());
        }
        let name = member.container_name();
        let authored_bytes = (origin.name == polylogue_sources::polylogue_bundle::ORIGIN)
            .then(|| member.bytes.clone());
        let mut captured = StagedImport {
            prepared: member.bytes,
            member: None,
            container: None,
        };
        captured.member = Some(import_member(
            &run.path,
            &member.path,
            name,
            run.import_id.clone(),
            options,
        ));
        captured.container = member.in_container;
        if origin.name == polylogue_sources::polylogue_bundle::ORIGIN {
            run.authored_records.push((
                member.path.clone(),
                captured.prepared.hash().to_string(),
                authored_bytes.expect("bundle reader"),
            ));
        }
        Some(ImportItem {
            path: member.path,
            origin,
            facts: None,
            staged: captured,
        })
    }

    /// Stores a bounded group and returns its results to each path's receipt.
    fn store_queued_imports(
        &mut self,
        runs: &mut [ImportRun],
        queued: Vec<(usize, ImportItem)>,
        report: &mut ImportReport,
    ) -> Result<(), EngineError> {
        if queued.is_empty() {
            return Ok(());
        }
        report.scratch_peak = report
            .scratch_peak
            .max(polylogue_store::staging::held_bytes());
        let path_counts: Vec<_> = queued
            .chunk_by(|left, right| left.0 == right.0)
            .map(|members| members.len())
            .collect();
        let (paths, items): (Vec<_>, Vec<_>) = queued.into_iter().unzip();
        let stored = self.store_import_group(items, &path_counts, report)?;
        for (at, member) in paths.into_iter().zip(stored) {
            let Some(member) = member else { continue };
            let run = &mut runs[at];
            run.original_stored |= member.path == run.path;
            if member.executed && member.origin.name == polylogue_sources::polylogue_bundle::ORIGIN
            {
                run.executed.insert(member.stored.input.clone());
            }
            // The chain keeps why a damaged archive was stored as a file.
            if let Some(reason) = run.not_expanded.remove(&member.stored.input) {
                self.record_not_expanded(&member, reason)?;
            }
            run.stored.push(member);
        }
        Ok(())
    }

    /// Records a kept archive's refusal on the chain its bytes are in.
    fn record_not_expanded(
        &mut self,
        member: &StoredImport,
        reason: String,
    ) -> Result<(), EngineError> {
        let mut step = polylogue_store::ParsePart::failed(
            0..0,
            polylogue_model::ChainFailure::refused(reason),
        );
        step.reset = false;
        step.parse_version = member.origin.parse_version();
        step.prepare();
        let mut batch = crate::plan::batch(
            crate::plan::input_key(member.stored.input.clone(), member.origin, true),
            Change::Reparse {
                chain: member.stored.chain,
            },
            member.stored.length,
        );
        batch.parse = vec![step];
        self.writer.send(batch)?;
        Ok(())
    }

    /// Restores authored records for stored bundle files whose parse did not run.
    fn restore_import_authored(
        &mut self,
        run: &mut ImportRun,
        report: &mut ImportReport,
    ) -> Result<(), EngineError> {
        for (at, id, bytes) in std::mem::take(&mut run.authored_records) {
            if !run.executed.contains(&id) && self.reads.reader()?.latest_chain(&id)?.is_some() {
                self.restore_bundle_authored(&at, &mut bytes.reader()?, report)?;
            }
        }
        Ok(())
    }

    fn store_import_group(
        &mut self,
        items: Vec<ImportItem>,
        path_counts: &[usize],
        report: &mut ImportReport,
    ) -> Result<Vec<Option<StoredImport>>, EngineError> {
        // Every explicit import reaches the writer, including stored bytes:
        // it checks the format and records this receiver's observation.
        // The blob writer deduplicates bytes within the same transaction.
        let mut metadata = Vec::new();
        let mut group = Vec::new();
        for ImportItem {
            path: at,
            origin,
            facts,
            staged: captured,
        } in items
        {
            let mut batch = self.import_batch(
                &at,
                origin,
                captured.member,
                facts,
                captured.prepared.hash(),
                captured.prepared.len(),
            );
            batch
                .observation
                .as_mut()
                .expect("import observation")
                .container = captured.container;
            batch.new_blob = Some(polylogue_store::NewBlob::whole(
                captured.prepared.hash(),
                captured.prepared.len(),
            ));
            metadata.push((at, origin, facts, batch.input.clone()));
            group.push(polylogue_store::staging::PreparedBatch {
                batch,
                files: vec![captured.prepared],
            });
        }
        // Independently submitted paths share the normal commit. If a
        // member's refusal rolled that commit back, retry each path as its
        // own group so the other paths can still commit. Prepared bytes are
        // shared, so retaining them for a retry doesn't encode them twice.
        let written = if path_counts.len() == 1 {
            self.writer.store_group(group)?
        } else {
            let written = self.writer.store_group(
                group
                    .iter()
                    .map(|item| polylogue_store::staging::PreparedBatch {
                        batch: item.batch.clone(),
                        files: item.files.clone(),
                    })
                    .collect(),
            )?;
            if written.len() == metadata.len()
                && written
                    .iter()
                    .all(|outcome| outcome.as_ref().is_err_and(|error| error.cause().recurs()))
            {
                let mut group = group.into_iter();
                let mut retried = Vec::with_capacity(written.len());
                for &count in path_counts {
                    retried.extend(
                        self.writer
                            .store_group(group.by_ref().take(count).collect())?,
                    );
                }
                retried
            } else {
                written
            }
        };
        let outcomes = written
            .into_iter()
            .map(|outcome| outcome.map(|committed| committed.stored))
            .collect();
        self.finish_import_group(metadata, outcomes, report)
    }

    fn finish_import_group(
        &mut self,
        metadata: Vec<(PathBuf, &'static OriginSpec, Option<FileFacts>, InputKey)>,
        outcomes: Vec<polylogue_store::Result<StoredInput>>,
        report: &mut ImportReport,
    ) -> Result<Vec<Option<StoredImport>>, EngineError> {
        // The writer answers one outcome per batch, in order: a short or
        // long answer would pair members with other members' outcomes.
        if outcomes.len() != metadata.len() {
            return Err(EngineError::internal(format!(
                "the writer answered {} outcomes for {} import members",
                outcomes.len(),
                metadata.len()
            )));
        }
        // The bytes are committed: the parse gets until `live_every` from now.
        self.import_deadline
            .get_or_insert_with(|| Instant::now() + self.config.live_every);
        let mut accepted = Vec::with_capacity(metadata.len());
        // Retain the raw group before feeding independent line streams (any
        // input its origin reads line by line) to the pool. Repeated inputs
        // or paths need the preceding parse checkpoint. Other formats keep
        // their authored and document execution order.
        const LINE_PLANS: usize = 128;
        let mut lines: Vec<Plan> = Vec::with_capacity(LINE_PLANS);
        for ((at, origin, facts, input), outcome) in metadata.into_iter().zip(outcomes) {
            // The parser is opened once per member, to learn how it reads.
            let reads = ParserKind::of(origin, &at);
            let batch_lines = reads == ParserKind::Lines;
            if !batch_lines
                || outcome.is_err()
                || lines.len() == LINE_PLANS
                || lines
                    .iter()
                    .any(|plan| plan.input.id == input.id || plan.path == at)
            {
                self.execute_plans(std::mem::take(&mut lines), &mut report.pass)?;
            }
            let stored = match outcome {
                Ok(stored) => stored,
                Err(error) if error.code() == polylogue_model::Code::ScopeChanged => {
                    return Err(polylogue_store::StoreError::ScopeChanged.into());
                }
                Err(error) => {
                    report
                        .pass
                        .errors
                        .push(polylogue_model::Failure::new(at.display(), &error));
                    accepted.push(None);
                    continue;
                }
            };
            if stored.already_stored {
                report.already_stored.push(at.clone());
            } else {
                report.imported.push(at.clone());
                report.pass.bytes_stored += stored.length;
            }
            let plan = self.stored_import_plan(&at, origin, reads, input, &stored, facts);
            if plan.is_err() {
                self.execute_plans(std::mem::take(&mut lines), &mut report.pass)?;
            }
            let plan = plan?;
            accepted.push(Some(StoredImport {
                path: at,
                origin,
                stored,
                executed: plan.is_some(),
            }));
            if let Some(plan) = plan {
                if batch_lines {
                    lines.push(plan);
                } else {
                    self.execute_plans(vec![plan], &mut report.pass)?;
                }
            }
        }
        self.execute_plans(lines, &mut report.pass)?;
        Ok(accepted)
    }

    pub(crate) fn restore_captured_authored(
        &mut self,
        plan: &crate::plan::Plan,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        if plan.origin.name != polylogue_sources::polylogue_bundle::ORIGIN {
            return Ok(());
        }
        let stored = self.reads.reader().and_then(|reader| {
            let chain = match plan.change {
                Change::Reparse { chain } => chain,
                _ => {
                    reader
                        .latest_chain(&plan.input.id)?
                        .ok_or_else(|| {
                            polylogue_store::StoreError::internal(
                                "a stored bundle has no committed source revision",
                            )
                        })?
                        .chain
                }
            };
            reader.stored_chain(&plan.input.id, chain, plan.size)
        })?;
        polylogue_store::fault::check("import.before_authored_restore", &plan.input.id)?;
        // The replay carries errors as text: a failed write is kept typed
        // beside it, so only the bundle's own bytes count against its chain.
        let mut restore_failed = None;
        let replayed =
            authored::read_authored_log(stored.reader(Arc::clone(&self.blobs)), |entry| {
                let outcome = entry.restore(&self.writer).map_err(|error| {
                    let text = error.to_string();
                    restore_failed = Some(error);
                    text
                })?;
                if outcome.repeat {
                    pass.authored.present += 1;
                } else {
                    pass.authored.applied += 1;
                }
                Ok(())
            });
        if let Some(error) = restore_failed {
            return Err(error.into());
        }
        replayed.map_err(polylogue_model::ChainFailure::malformed)?;
        polylogue_store::fault::check("import.after_authored_restore", &plan.input.id)?;
        Ok(())
    }

    fn restore_bundle_authored(
        &mut self,
        path: &Path,
        file: &mut impl std::io::Read,
        report: &mut ImportReport,
    ) -> Result<(), EngineError> {
        let mut restore_failed = None;
        let result = authored::read_authored_log(file, |entry| {
            let outcome = entry.restore(&self.writer).map_err(|error| {
                let text = error.to_string();
                restore_failed = Some(error);
                text
            })?;
            if outcome.repeat {
                report.user_state.present += 1;
            } else {
                report.user_state.applied += 1;
            }
            Ok(())
        });
        if let Some(error) = restore_failed {
            report.pass.errors.push(
                polylogue_model::Failure::new(path.display(), &error).doing("authored restoration"),
            );
        } else if let Err(error) = result {
            report.pass.errors.push(polylogue_model::Failure::stated(
                path.display(),
                polylogue_model::Cause::Content,
                polylogue_model::Code::Import,
                format!("authored restoration: {error}"),
            ));
        }
        Ok(())
    }

    fn import_batch(
        &self,
        path: &Path,
        origin: &'static OriginSpec,
        member: Option<polylogue_store::ImportMember>,
        facts: Option<FileFacts>,
        hash: polylogue_model::BlobHash,
        size: u64,
    ) -> polylogue_store::Batch {
        let mut observation = self.observation(path, facts);
        observation.import = member.map(|mut member| {
            member.format = Some(origin.name.into());
            member
        });
        let mut batch = crate::plan::batch(
            crate::plan::input_key(hash.to_string(), origin, true),
            Change::First,
            size,
        );
        batch.observation = Some(observation);
        batch.capture_read = Some(
            self.source_read_context(
                path,
                origin.name,
                polylogue_store::source_read::ReadRoute::ExplicitImport,
            )
            .finish(
                polylogue_store::source_read::RawRange {
                    start: 0,
                    end: size,
                },
                hash,
            ),
        );
        batch
    }

    fn stored_import_plan(
        &self,
        path: &Path,
        origin: &'static OriginSpec,
        reads: ParserKind,
        input: InputKey,
        stored: &StoredInput,
        facts: Option<FileFacts>,
    ) -> Result<Option<Plan>, EngineError> {
        let size = stored.length;
        if origin.support != Support::Parsed {
            return Ok(None);
        }
        // Bytes this import stored have no parse yet; only bytes stored
        // before have a state to read.
        let state = if stored.already_stored {
            self.import_reads
                .reader()?
                .chain_state(&input.id, stored.chain)?
        } else {
            polylogue_model::chain::ChainState::Unparsed
        };
        let need = polylogue_model::chain::parse_need(&state, &import_chain_facts(origin, stored));
        if need == ParseNeed::No {
            return Ok(None);
        }
        // A line import interrupted at a record boundary goes on from there.
        let resume_from = match need {
            ParseNeed::Extend { from }
                if reads == ParserKind::Lines && (1..size).contains(&from) =>
            {
                from
            }
            _ => 0,
        };
        let interrupted_lines = resume_from > 0;
        let source = if interrupted_lines {
            // The ordinary stored-input loader reopens this checkpoint and
            // starts range reads at its confirmed cursor.
            pool::Bytes::Unloaded {
                chain: stored.chain,
                length: size,
                decoded: false,
            }
        } else {
            let chain = self
                .import_reads
                .reader()?
                .stored_chain(&input.id, stored.chain, size)?;
            if reads == ParserKind::Export {
                pool::Bytes::Stored(Arc::new(chain))
            } else {
                pool::Bytes::Import(Arc::new(Mutex::new(read::ImportedBlobReader::from_chain(
                    chain,
                    Arc::clone(&self.blobs),
                ))))
            }
        };
        let mut plan = Plan::stored(
            path.to_path_buf(),
            origin,
            input,
            Change::Unchanged,
            facts,
            size,
            resume_from,
            source,
            self.config.chunk,
            false,
        );
        plan.parser_chain = Some(stored.chain);
        plan.input_finished = true;
        // The operator is waiting on an import.
        plan.priority = Priority::Live;
        Ok(Some(plan))
    }
}

fn import_chain_facts(origin: &OriginSpec, stored: &StoredInput) -> ChainFacts {
    ChainFacts {
        stored: stored.length,
        repeated_by: None,
        own_from: 0,
        parser: Some(origin.parse_version()),
        finished: true,
    }
}

/// A member's name as text. Bytes that are not UTF-8 are written as `%XX`
/// for every byte, as a nested member's are, so distinct names stay distinct.
fn member_name(name: &std::ffi::OsStr) -> String {
    let bytes = name.as_encoded_bytes();
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_owned(),
        Err(_) => bytes.iter().map(|byte| format!("%{byte:02X}")).collect(),
    }
}

/// The import membership of a member at `at` of the import of `path`; a
/// container's member is named by its raw name in the container.
fn import_member(
    path: &Path,
    at: &Path,
    container_name: Option<String>,
    import_id: String,
    options: &ImportOptions,
) -> polylogue_store::ImportMember {
    polylogue_store::ImportMember {
        version: 1,
        import_id,
        authorship: Some(
            options
                .authorship
                .clone()
                .unwrap_or_else(default_import_authorship),
        ),
        member: if let Some(name) = container_name {
            name
        } else if at == path {
            member_name(at.file_name().unwrap_or_default())
        } else {
            member_name(at.strip_prefix(path).unwrap_or(at).as_os_str())
        },
        format: None,
    }
}

fn default_import_authorship() -> polylogue_model::authorship::Authorship {
    polylogue_model::authorship::Authorship {
        author: polylogue_model::Author::Script("polylogue-import".into()),
        via: polylogue_model::authorship::Channel::Import,
    }
}

fn classify_accepted(
    report: &mut ImportReport,
    package: &mut ImportPackage,
    at: &Path,
    container_member: Option<ImportContainerMember>,
    origin: &OriginSpec,
) {
    report.members.push(ImportClassification {
        path: at.to_path_buf(),
        container_member,
        origin: Some(origin.name.into()),
        class: match origin.support {
            Support::Parsed => "parsed",
            Support::NoParser => "no parser yet",
            Support::Kept => "asset",
        }
        .into(),
        reason: None,
    });
    if origin.support == Support::Kept {
        package.assets += 1;
    }
}

/// One immutable read at one receiving location and by one author.
/// Retrying that read keeps its namespace; another path, receiver,
/// member body or author establishes a different namespace.
fn import_identity<'a>(
    machine: &str,
    path: &Path,
    authorship: Option<&polylogue_model::authorship::Authorship>,
    members: impl Iterator<Item = (&'a Path, polylogue_model::BlobHash)>,
) -> String {
    let mut digest = blake3::Hasher::new();
    digest.update(b"polylogue-import-1\0");
    let mut field = |value: &[u8]| {
        digest.update(&(value.len() as u64).to_le_bytes());
        digest.update(value);
    };
    field(machine.as_bytes());
    field(path.as_os_str().as_encoded_bytes());
    field(&serde_json::to_vec(&authorship).expect("authorship encodes"));
    for (path, hash) in members {
        field(path.as_os_str().as_encoded_bytes());
        field(&hash.0);
    }
    format!("import:{}", digest.finalize())
}

/// File facts and length must still describe the descriptor that was captured.
fn unchanged(file: &std::fs::File, before: FileFacts, length: u64) -> std::io::Result<()> {
    if FileFacts::of(&file.metadata()?) != before || length != before.size {
        return Err(std::io::Error::other(
            polylogue_store::StoreError::SourceChanged("source changed during import"),
        ));
    }
    Ok(())
}

/// A completed import: its bytes hashed and compressed into a private file.
pub(crate) struct StagedImport {
    prepared: polylogue_store::staging::PreparedBytes,
    member: Option<polylogue_store::ImportMember>,
    container: Option<polylogue_store::InContainer>,
}

/// The bytes a zip file starts with.
pub(super) const ZIP_MAGIC: &[u8] = b"PK\x03\x04";

/// The origin of export members no parser reads: kept as bytes.
pub(super) const KEPT: &str = "export-file";

/// `path` itself when it is a file, every file below it when it is a
/// directory, sorted so an import's order does not depend on the
/// filesystem. Symbolic links are not followed into directories.
pub(super) fn files_under(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        // A link to a directory, or a broken link, has no bytes to stage.
        if !meta.file_type().is_symlink() || std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    entries.sort();
    for entry in entries {
        files_under(&entry, out)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
