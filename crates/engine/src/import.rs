//! Importing exports and other files by hand: a file, a
//! directory of them, or a nested container. A declared package structure
//! fixes the origins of its members before any bytes are committed.

use super::*;
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatus};
use polylogue_sources::origin::Arrival;
use polylogue_store::Change;
use polylogue_store::staging::{PreparedBatch, StoredInput};
use std::collections::HashSet;

mod authored;
pub(crate) mod exports;
mod package;
mod recognition;

struct StoredImport {
    path: PathBuf,
    origin: &'static OriginSpec,
    stored: StoredInput,
    asset: Option<ImportAssetMember>,
}

struct ImportAssetMember {
    import_id: String,
    member: String,
    sidecar: Option<String>,
}

/// An accepted import and the exact population its readability describes.
pub struct AcceptedImport {
    pub(crate) report: ImportReport,
    packages: Vec<Vec<StoredImport>>,
}

struct ImportItem {
    classification: Option<usize>,
    path: PathBuf,
    origin: &'static OriginSpec,
    facts: Option<FileFacts>,
    staged: StagedImport,
}

/// One path of an import while its members arrive.
struct ImportRun {
    package: ImportPackage,
    path: PathBuf,
    import_id: String,
    original: Option<polylogue_model::BlobHash>,
    original_stored: bool,
    stored: Vec<StoredImport>,
    /// Members handed on, refused ones included.
    members: usize,
}

/// Most members of one import committed in one group.
const IMPORT_GROUP_MEMBERS: usize = 4096;
/// Most input bytes of one import's group, past which the group closes.
const IMPORT_GROUP_BYTES: u64 = 64 << 20;

/// Capture sends original bytes and observations straight to the
/// archive. No generation or reader is kept alive by a package walk.
pub struct FileImport {
    pub archive: Archive,
    pub machine: String,
    pub host: String,
    pub clock: polylogue_model::WallClock,
    pub writer: polylogue_store::archive::writer::ArchiveSender,
}

/// Scheduling hint for one bounded commit. The inputs commit itself is
/// discoverable even if the caller disappears before sending this hint.
pub struct ReceivedFiles {
    pub(crate) through: u64,
    pub(crate) inputs: Vec<String>,
    pub(crate) retry_authored: bool,
}

impl Engine {
    /// A stopped import can leave its original bundle committed before
    /// restoring its authored records. Reopen that capture from the
    /// archive's record of it.
    /// Index-only workers never restore authored state.
    pub(crate) fn resume_bundle_imports(&mut self, report: &mut Report) -> Result<(), EngineError> {
        if !self.bundles_to_restore {
            return Ok(());
        }
        let receiver = self.file_import();
        let pending = self.reads.reader()?.authored_bundles()?;
        let mut authored_position = 0;
        for (input, chain, length) in pending {
            self.archive.stop().check()?;
            match receiver.restore_bundle_records(
                &input,
                chain,
                length,
                report,
                &mut authored_position,
            ) {
                Ok(()) => {}
                Err(EngineError::Chain(failure)) => {
                    report.errors.push(
                        polylogue_model::Failure::new(&input, &failure)
                            .doing("restore authored records"),
                    );
                }
                Err(error) => return Err(error),
            }
        }
        self.bundles_to_restore = false;
        Ok(())
    }

    /// Imports immutable content identified by the BLAKE3 of its original
    /// bytes. The writer confirms a matching stored extent or commits the
    /// newly prepared bytes before they are parsed.
    /// Origins read as whole documents still parse one document in one job.
    pub fn import(&mut self, paths: &[PathBuf]) -> Result<ImportReport, EngineError> {
        self.import_with_options(paths, &ImportOptions::default())
    }

    pub fn file_import(&self) -> FileImport {
        FileImport {
            archive: self.archive.clone(),
            machine: self.config.machine.clone(),
            host: self.config.host.clone(),
            clock: self.config.clock.clone(),
            writer: self.writer.archive().clone(),
        }
    }

    /// Offline callers drive the ordinary scheduler between bounded groups.
    pub fn import_with_options(
        &mut self,
        paths: &[PathBuf],
        options: &ImportOptions,
    ) -> Result<ImportReport, EngineError> {
        let started = Instant::now();
        let mut progress = Report::default();
        let mut deadline = None;
        let mut accepted = self.file_import().accept(
            paths,
            options,
            || Ok(()),
            |group| {
                let through = group.through;
                self.received_files(group);
                // Dispatch work while the package reader is still producing.
                // A single tick can run before the index follows this commit.
                let until =
                    *deadline.get_or_insert_with(|| Instant::now() + self.config.live_every);
                self.drive_catch_up(&mut progress, Some(until), |engine| {
                    Ok(engine.catch_up.looked_through() >= through)
                })
            },
        )?;
        if !options.dry_run && accepted.has_members() {
            self.drive_catch_up(&mut progress, deadline, |engine| {
                Ok(accepted.observe_for_reply(&engine.import_reads.reader()?)?)
            })?;
            self.flush(&mut progress)?;
            // The scheduler serves other inputs too. Attribute only failures
            // of this import to the caller.
            let own: HashSet<_> = accepted
                .packages
                .iter()
                .flatten()
                .flat_map(|member| {
                    [
                        member.path.display().to_string(),
                        member.stored.input.clone(),
                    ]
                })
                .collect();
            progress
                .errors
                .retain(|failure| own.contains(&failure.subject));
            accepted.report.work.add(progress);
            accepted.observe_for_reply(&self.import_reads.reader()?)?;
            // Readability is local to this request. The work report also
            // tells an offline caller if background summaries remain.
            accepted.report.work.summaries_pending = self.writer.summaries_pending()? > 0;
        }
        accepted.report.work.seconds = started.elapsed().as_secs_f64();
        Ok(accepted.into_report())
    }

    pub(crate) fn received_files(&mut self, group: ReceivedFiles) {
        self.bundles_to_restore |= group.retry_authored;
        self.catch_up.judge(group.inputs);
    }
}

impl FileImport {
    /// An online caller prepares files in its own background turn. The
    /// loop learns of already-committed work and never waits on a path.
    pub fn submit(
        &self,
        paths: &[PathBuf],
        options: &ImportOptions,
        inbox: &crossbeam_channel::Sender<LoopMsg>,
        check: impl Fn() -> polylogue_store::Result<()>,
    ) -> Result<AcceptedImport, EngineError> {
        let accepted = self.accept(paths, options, check, |group| {
            // The producer still owns a committed receipt even if the
            // scheduler stops before it can use a notice.
            inbox.send(LoopMsg::Received(group)).ok();
            Ok(())
        });
        let work = match &accepted {
            Ok(receipt) => receipt.report.work.clone(),
            Err(error) => Report {
                errors: vec![polylogue_model::Failure::new("import", error)],
                ..Report::default()
            },
        };
        // The caller still gets the import outcome when the reporting loop is gone.
        inbox.send(LoopMsg::ImportWork(Box::new(work))).ok();
        accepted
    }

    /// Walk, prepare and commit without borrowing the engine or waiting
    /// for interpretation. Check the caller again before each handover.
    fn accept(
        &self,
        paths: &[PathBuf],
        options: &ImportOptions,
        check: impl Fn() -> polylogue_store::Result<()>,
        mut received: impl FnMut(ReceivedFiles) -> Result<(), EngineError>,
    ) -> Result<AcceptedImport, EngineError> {
        let started = Instant::now();
        let mut report = ImportReport::default();
        // One write group may contain members of several paths. Each path
        // still has its own import identity and report.
        let mut runs = Vec::<ImportRun>::new();
        let mut queued = Vec::new();
        let mut queued_bytes = 0;
        let mut unstored = Vec::new();
        // What a dry run would store, so a repeated member reads as already
        // stored as it would in the real import.
        let mut planned = HashSet::new();
        for path in paths {
            check()?;
            self.archive.stop().check()?;
            let mut current = None;
            let mut failed = None;
            let walked = package::walk(
                path,
                self.archive.paths(),
                options.origin.as_deref(),
                &mut |walked| match walked {
                    package::Walked::Top(top) => {
                        current = Some(runs.len());
                        runs.push(self.begin_import(path, &top, options));
                        Ok(())
                    }
                    package::Walked::Member(member) => {
                        let at = current.expect("the top is walked before its members");
                        let item = self
                            .import_member(
                                &mut runs[at],
                                *member,
                                options,
                                &mut report,
                                &mut unstored,
                                &mut planned,
                            )
                            .map_err(|error| {
                                failed = Some(error);
                                std::io::Error::other("the import stopped")
                            })?;
                        if let Some(item) = item {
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
                                    &check,
                                    &mut received,
                                )
                                .map_err(|error| {
                                    failed = Some(error);
                                    std::io::Error::other("the import stopped")
                                })?;
                            }
                        }
                        Ok(())
                    }
                    package::Walked::Listing(place) => {
                        if !options.dry_run {
                            unstored.push(polylogue_store::UnstoredMember {
                                place: *place,
                                length: None,
                            });
                        }
                        Ok(())
                    }
                },
            );
            if let Some(error) = failed {
                return Err(error);
            }
            polylogue_store::cancellation::check_current()?;
            match walked {
                Ok(refused) => {
                    for (file, error) in refused {
                        recognition::file_refused(&mut report, &file, error);
                    }
                }
                Err(error) => recognition::file_refused(&mut report, path, error),
            }
            if let Some(at) = current
                && runs[at].members == 0
            {
                runs.pop();
            }
        }
        self.store_queued_imports(&mut runs, queued, &mut report, &check, &mut received)?;
        if !unstored.is_empty() {
            check()?;
            let position = self.writer.record_unstored_members(unstored)?;
            report.position.inputs = report.position.inputs.max(position.inputs);
        }
        let mut stored_packages = Vec::with_capacity(runs.len());
        for mut run in runs {
            if run.original_stored {
                run.package.original = run.original;
            }
            report.packages.push(run.package);
            stored_packages.push(run.stored);
        }
        report.user_state.applied = report.work.authored.applied;
        report.user_state.present = report.work.authored.present;
        let pending = stored_packages
            .iter()
            .flatten()
            .filter(|member| has_parse(member.origin) || member.asset.is_some())
            .map(|member| member.path.clone())
            .collect::<Vec<_>>();
        if !pending.is_empty() {
            report.readable = Readable::Incomplete {
                pending,
                failed: Vec::new(),
            };
        }
        report.work.seconds = started.elapsed().as_secs_f64();
        Ok(AcceptedImport {
            report,
            packages: stored_packages,
        })
    }
}

impl AcceptedImport {
    pub fn into_report(self) -> ImportReport {
        self.report
    }

    pub fn has_members(&self) -> bool {
        self.packages.iter().any(|package| !package.is_empty())
    }

    fn parsed_inputs(&self) -> Option<Vec<String>> {
        self.has_members().then(|| {
            self.packages
                .iter()
                .flatten()
                .filter(|member| has_parse(member.origin))
                .map(|member| member.stored.input.clone())
                .collect()
        })
    }

    /// Observe under the request's read limit. If derived summaries
    /// are pending, use the ordinary summary worker's exact-input priority path.
    pub fn observe_for_reply(
        &mut self,
        reader: &polylogue_store::Reader<'_>,
    ) -> polylogue_store::Result<bool> {
        let settled = self.observe(reader)?;
        if self.report.work.summaries_pending
            && let Some(inputs) = self.parsed_inputs()
        {
            self.report.work.sessions_summarized += reader.summarize_import(&inputs)?;
            return self.observe(reader);
        }
        Ok(settled)
    }

    /// Refreshes this receipt from one read-only snapshot. Returns true when
    /// no accepted member still needs parsing or summaries.
    pub fn observe(
        &mut self,
        reader: &polylogue_store::Reader<'_>,
    ) -> polylogue_store::Result<bool> {
        let Some(inputs) = self.parsed_inputs() else {
            return Ok(true);
        };
        let report = &mut self.report;
        if !reader
            .projected_archive_position()?
            .index_covers(&report.position)
        {
            return Ok(false);
        }
        let summaries_pending = reader.import_inputs_with_pending_summaries(&inputs)?;
        let mut pending = Vec::new();
        let mut failed = Vec::new();
        let mut counts = Vec::new();
        let mut record_outcomes = Vec::new();
        for members in &self.packages {
            let inputs = members
                .iter()
                .map(|member| member.stored.input.clone())
                .collect::<Vec<_>>();
            counts.push(reader.import_counts(&inputs)?);
            for member in members {
                use polylogue_store::assets::ImportAssetState;

                let input = &member.stored.input;
                let mut waits_for_assets = false;
                if let Some(asset) = &member.asset {
                    match reader.import_asset_state(
                        &member.stored,
                        &asset.import_id,
                        &asset.member,
                        asset.sidecar.as_deref(),
                    )? {
                        ImportAssetState::Pending => waits_for_assets = true,
                        ImportAssetState::Ready => {}
                        ImportAssetState::Failed(error) => {
                            failed.push(polylogue_model::Failure::stated(
                                member.path.display(),
                                polylogue_model::Cause::Content,
                                polylogue_model::Code::Import,
                                error,
                            ))
                        }
                    }
                }
                if !has_parse(member.origin) {
                    if waits_for_assets {
                        pending.push(member.path.clone());
                    }
                    continue;
                }
                let state = reader.chain_state(input, member.stored.chain)?;
                let mut facts = import_chain_facts(member.origin, &member.stored);
                if member.origin.name == polylogue_sources::hook_spool::ORIGIN {
                    facts.parser = Some(
                        reader.hook_parse_version(
                            input,
                            member.stored.chain,
                            facts
                                .parser
                                .as_deref()
                                .expect("a parsed import has a version"),
                        )?,
                    );
                }
                let outcomes = state.counts();
                if state.version() == facts.parser.as_deref()
                    && (outcomes.skipped != 0 || outcomes.unreadable != 0)
                {
                    record_outcomes.push(ImportRecordOutcome {
                        path: member.path.clone(),
                        records: reader.import_record_outcomes(
                            input,
                            member.stored.chain,
                            outcomes,
                        )?,
                    });
                }
                match polylogue_model::chain::status(&state, &facts) {
                    ChainStatus::Done
                        if !waits_for_assets && !summaries_pending.contains(input) => {}
                    ChainStatus::Refused { .. } | ChainStatus::Failed { .. } => {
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
        for (package, counts) in report.packages.iter_mut().zip(counts) {
            package.sessions = counts.sessions;
            package.documents = counts.documents;
        }
        report.record_outcomes = record_outcomes;
        report.work.summaries_pending = !summaries_pending.is_empty();
        let settled = pending.is_empty();
        let unreadable = report
            .record_outcomes
            .iter()
            .any(|outcome| outcome.records.counts.unreadable > 0);
        report.readable = if settled && failed.is_empty() && !unreadable {
            Readable::Now
        } else {
            Readable::Incomplete { pending, failed }
        };
        Ok(settled)
    }
}

impl FileImport {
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
                &self.machine,
                path,
                options.authorship.as_ref(),
                top.iter().map(|(at, hash)| (at.as_path(), *hash)),
            ),
            original: None,
            stored: Vec::new(),
            original_stored: false,
            members: 0,
        }
    }

    /// Classifies one member and returns the original to store.
    fn import_member(
        &self,
        run: &mut ImportRun,
        member: package::Member,
        options: &ImportOptions,
        report: &mut ImportReport,
        unstored: &mut Vec<polylogue_store::UnstoredMember>,
        planned: &mut HashSet<polylogue_model::BlobHash>,
    ) -> Result<Option<ImportItem>, EngineError> {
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
            let (tried, syntax) = recognition::refused_reading(
                &member.path,
                &mut member.bytes.reader()?,
                options.origin.as_deref(),
            )?;
            recognition::refuse(report, &member.path, reason.clone(), tried, syntax);
            // A refused member of a container is not stored, but it stays in
            // the container's listing, with any entries it carries.
            if let Some(place) = member.in_container
                && !options.dry_run
            {
                unstored.push(polylogue_store::UnstoredMember {
                    place,
                    length: Some(member.bytes.len()),
                });
            }
            report.members.push(ImportClassification {
                path: member.path,
                container_member,
                origin: None,
                class: "refused".into(),
                reason: Some(reason),
                accepted: None,
            });
            return Ok(None);
        };
        let classification = report.members.len();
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
            report.work.errors.push(polylogue_model::Failure::stated(
                member.path.display(),
                polylogue_model::Cause::Content,
                polylogue_model::Code::Import,
                format!("kept as a file, not expanded: {reason}"),
            ));
        }
        if options.dry_run {
            // An import is named by its bytes: the member is already stored
            // when the archive or an earlier member of this run holds them.
            let hash = member.bytes.hash();
            let known = self.archive.latest_revision(&hash.to_string())?.is_some();
            if !planned.insert(hash) || known {
                report.already_stored.push(member.path);
            } else {
                report.imported.push(member.path);
            }
            return Ok(None);
        }
        if member.in_container.is_none() && member.path == run.path {
            run.original = Some(member.bytes.hash());
        }
        let name = member.container_name();
        let captured = StagedImport {
            prepared: member.bytes,
            member: Some(import_member(
                &run.path,
                &member.path,
                name,
                run.import_id.clone(),
                member.not_expanded,
                options,
            )),
            container: member.in_container,
        };
        Ok(Some(ImportItem {
            classification: Some(classification),
            path: member.path,
            origin,
            facts: None,
            staged: captured,
        }))
    }

    /// Stores a bounded group and returns its results to each path's report.
    fn store_queued_imports(
        &self,
        runs: &mut [ImportRun],
        queued: Vec<(usize, ImportItem)>,
        report: &mut ImportReport,
        check: &impl Fn() -> polylogue_store::Result<()>,
        received: &mut impl FnMut(ReceivedFiles) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if queued.is_empty() {
            return Ok(());
        }
        report.scratch_peak = report
            .scratch_peak
            .max(polylogue_store::staging::held_bytes());
        self.archive.stop().check()?;
        check()?;
        let paths: Vec<_> = queued.iter().map(|(path, _)| *path).collect();
        let stored = self.store_import_groups(queued, report)?;
        let mut group = ReceivedFiles {
            through: report.position.inputs,
            inputs: Vec::new(),
            retry_authored: false,
        };
        let mut any = false;
        for (at, member) in paths.into_iter().zip(stored) {
            let Some(member) = member else { continue };
            any = true;
            if has_parse(member.origin) {
                group.inputs.push(member.stored.input.clone());
            }
            if member.origin.name == polylogue_sources::polylogue_bundle::ORIGIN
                && let Err(error) = self.restore_bundle_records(
                    &member.stored.input,
                    member.stored.chain,
                    member.stored.length,
                    &mut report.work,
                    &mut report.position.authored,
                )
            {
                group.retry_authored = true;
                report.work.errors.push(
                    polylogue_model::Failure::new(member.path.display(), &error)
                        .doing("restore authored records"),
                );
            }
            let run = &mut runs[at];
            run.original_stored |= member.path == run.path;
            run.stored.push(member);
        }
        if any {
            received(group)?;
        }
        Ok(())
    }

    fn store_import_groups(
        &self,
        items: Vec<(usize, ImportItem)>,
        report: &mut ImportReport,
    ) -> Result<Vec<Option<StoredImport>>, EngineError> {
        let mut metadata = Vec::with_capacity(items.len());
        // Each path is an independent commit unit. The writer commits the
        // accepted units in one turn and replies in their submission order.
        let mut groups = Vec::<Vec<_>>::new();
        let mut current = None;
        for (run, item) in items {
            if current != Some(run) {
                groups.push(Vec::new());
                current = Some(run);
            }
            let ImportItem {
                classification,
                path: at,
                origin,
                facts,
                staged: captured,
            } = item;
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
            let asset = batch
                .observation
                .as_ref()
                .and_then(|observation| observation.import.as_ref())
                .and_then(|membership| {
                    let (_, sidecar) =
                        polylogue_store::assets::member_projection(origin.name, membership)?;
                    Some(ImportAssetMember {
                        import_id: membership.import_id.clone(),
                        member: membership.member.clone(),
                        sidecar,
                    })
                });
            metadata.push((at, origin, classification, asset));
            groups
                .last_mut()
                .expect("the path has a commit unit")
                .push(PreparedBatch::new(batch, vec![captured.prepared]));
        }
        let committed = self.writer.commit_groups(groups)?;
        if committed.outcome.iter().any(Result::is_ok) {
            report.position.inputs = report.position.inputs.max(committed.position.inputs);
        }
        self.finish_import_group(metadata, committed.outcome, report)
    }

    fn finish_import_group(
        &self,
        metadata: Vec<(
            PathBuf,
            &'static OriginSpec,
            Option<usize>,
            Option<ImportAssetMember>,
        )>,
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
        let mut accepted = Vec::with_capacity(metadata.len());
        for ((at, origin, classification, asset), outcome) in metadata.into_iter().zip(outcomes) {
            let stored = match outcome {
                Ok(stored) => stored,
                Err(error) => {
                    report
                        .work
                        .errors
                        .push(polylogue_model::Failure::new(at.display(), &error));
                    accepted.push(None);
                    continue;
                }
            };
            if let Some(classification) = classification {
                report.members[classification].accepted = Some(ImportedMember {
                    input: stored.input.clone(),
                    chain: stored.chain,
                    bytes: stored.length,
                });
            }
            if stored.already_stored {
                report.already_stored.push(at.clone());
            } else {
                report.imported.push(at.clone());
                report.work.bytes_stored += stored.bytes_written;
            }
            accepted.push(Some(StoredImport {
                path: at,
                origin,
                stored,
                asset,
            }));
        }
        Ok(accepted)
    }

    fn restore_bundle_records(
        &self,
        input: &str,
        chain: i64,
        length: u64,
        report: &mut Report,
        authored_position: &mut u64,
    ) -> Result<(), EngineError> {
        let stored = self.archive.stored_chain(input, chain, length)?;
        polylogue_store::fault::check("import.before_authored_restore", input)?;
        let mut vectors = None;
        let mut restore_failed = None;
        let restored =
            authored::read_effects(stored.reader(Arc::new(self.archive.blobs()?)), |entry| {
                let outcome = match entry.restore(&self.writer, &self.archive, &mut vectors) {
                    Ok(Some(outcome)) => outcome,
                    Ok(None) => return Ok(()),
                    Err(polylogue_store::StoreError::Conflict(id)) => {
                        let error = polylogue_store::StoreError::Conflict(id.clone());
                        report.errors.push(
                            polylogue_model::Failure::new(id, &error)
                                .doing("restore bundle record"),
                        );
                        return Ok(());
                    }
                    Err(error) => {
                        let text = error.to_string();
                        restore_failed = Some(error);
                        return Err(text);
                    }
                };
                *authored_position = (*authored_position).max(outcome.position.authored);
                if outcome.outcome.repeat {
                    report.authored.present += 1;
                } else {
                    report.authored.applied += 1;
                }
                Ok(())
            });
        if let Some(error) = restore_failed {
            return Err(error.into());
        }
        restored.map_err(polylogue_model::ChainFailure::malformed)?;
        polylogue_store::fault::check("import.after_authored_restore", input)?;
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
        let mut observation =
            crate::capture::observation(&self.machine, &self.host, &self.clock, path, facts);
        observation.import = member.map(|mut member| {
            member.format = Some(origin.name.into());
            member
        });
        let mut batch = crate::capture::batch(
            crate::parse::input_key(hash.to_string(), origin, true),
            Change::First,
            size,
        );
        batch.observation = Some(observation);
        batch.capture_read = Some(
            crate::source_read::SourceReadContext::new(
                &self.machine,
                &self.clock,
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
}

fn import_chain_facts(origin: &OriginSpec, stored: &StoredInput) -> ChainFacts {
    ChainFacts {
        not_expanded: None,
        stored: stored.length,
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
    not_expanded: Option<String>,
    options: &ImportOptions,
) -> polylogue_store::ImportMember {
    polylogue_store::ImportMember {
        not_expanded,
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
        accepted: None,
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
    check_current()?;
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        // A link to a directory or a broken link has no bytes to stage.
        // Other targets go through the same descriptor check as plain paths.
        if !meta.file_type().is_symlink() || std::fs::metadata(path).is_ok_and(|m| !m.is_dir()) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
        .map(|entry| {
            check_current()?;
            entry.map(|entry| entry.path())
        })
        .collect::<std::io::Result<_>>()?;
    entries.sort();
    for entry in entries {
        files_under(&entry, out)?;
    }
    Ok(())
}

fn check_current() -> std::io::Result<()> {
    polylogue_store::cancellation::check_current().map_err(std::io::Error::other)
}

#[cfg(test)]
pub(crate) mod tests;
