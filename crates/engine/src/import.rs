//! Importing exports and other files by hand: a file, a
//! directory of them, or a nested container. A declared package structure
//! fixes the origins of its members before any bytes are committed.

use super::*;
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatus};
use polylogue_sources::origin::Arrival;
use polylogue_store::ImportMember;
use polylogue_store::staging::{Op, PreparedBytes, Store, StoredInput};
use std::collections::HashSet;

mod authored;
pub(crate) mod exports;
mod package;
mod packs;
mod recognition;
#[cfg(any(test, feature = "fixture"))]
mod whole;

/// One accepted file of an import.
struct ImportedFile {
    /// The path of the request it belongs to, by its place there.
    run: usize,
    /// Its place in the report's `members`.
    classification: usize,
    path: PathBuf,
    origin: &'static OriginSpec,
    member: Option<ImportMember>,
}

impl ImportedFile {
    /// Whether a file of this name is read, not only kept.
    fn has_parse(&self) -> bool {
        has_parse(self.origin) && self.origin.reads(&self.path)
    }

    /// The import membership its attachments and sidecars resolve through,
    /// and the sidecar it is, for a member that has a row of its own.
    fn asset(&self) -> Option<(&ImportMember, Option<String>)> {
        let member = self.member.as_ref()?;
        let (_, sidecar) = polylogue_store::assets::member_projection(self.origin.name, member)?;
        Some((member, sidecar))
    }
}

/// An accepted import and the exact population its readability describes.
pub struct AcceptedImport {
    pub(crate) report: ImportReport,
    packages: Vec<Vec<(ImportedFile, StoredInput)>>,
}

/// One path of an import while its members arrive.
struct ImportRun {
    package: ImportPackage,
    path: PathBuf,
    import_id: String,
    original: Option<polylogue_model::BlobHash>,
    original_stored: bool,
    stored: Vec<(ImportedFile, StoredInput)>,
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
    pub(crate) inputs: Vec<String>,
}

impl Engine {
    pub fn file_import(&self) -> FileImport {
        FileImport {
            archive: self.archive.clone(),
            machine: self.config.machine.clone(),
            host: self.config.host.clone(),
            clock: self.config.clock.clone(),
            writer: self.writer.archive().clone(),
        }
    }

    pub(crate) fn received_files(&mut self, group: ReceivedFiles) {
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
        let mut report = ImportReport {
            dry_run: options.dry_run,
            ..Default::default()
        };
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
            if polylogue_store::pack::is_pack(path) {
                packs::import(self, path, options, &mut report, &check, &mut received)?;
                continue;
            }
            let mut current = None;
            let mut failed = None;
            let walked =
                package::walk(
                    path,
                    self.archive.paths(),
                    options,
                    &mut |walked| match walked {
                        package::Walked::Top(top) => {
                            current = Some(runs.len());
                            runs.push(self.begin_import(path, &top, options));
                            Ok(())
                        }
                        package::Walked::Member(member) => {
                            let at = current.expect("the top is walked before its members");
                            let bytes = member.bytes.len();
                            let item = self
                                .import_member(
                                    at,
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
                                queued_bytes += bytes;
                                queued.push(item);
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
        let pending = stored_packages
            .iter()
            .flatten()
            .filter(|(file, _)| file.has_parse() || file.asset().is_some())
            .map(|(file, _)| file.path.clone())
            .collect::<Vec<_>>();
        let pending = [packs::unread(&report), pending].concat();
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
                .filter(|(file, _)| file.has_parse())
                .map(|(_, stored)| stored.input.clone())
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
                .map(|(_, stored)| stored.input.clone())
                .collect::<Vec<_>>();
            counts.push(reader.import_counts(&inputs)?);
            for (file, stored) in members {
                use polylogue_store::assets::ImportAssetState;

                let input = &stored.input;
                let mut waits_for_assets = false;
                if let Some((import, sidecar)) = file.asset() {
                    match reader.import_asset_state(
                        stored,
                        &import.import_id,
                        &import.member,
                        sidecar.as_deref(),
                    )? {
                        ImportAssetState::Pending => waits_for_assets = true,
                        ImportAssetState::Ready => {}
                        ImportAssetState::Failed(error) => {
                            failed.push(polylogue_model::Failure::stated(
                                file.path.display(),
                                polylogue_model::Cause::Content,
                                polylogue_model::Code::Import,
                                error,
                            ))
                        }
                    }
                }
                // The same bytes can lie in an export under several names;
                // the archive reads them under one.
                let reads = file.has_parse()
                    && (!file.origin.documents_only()
                        || reader.reads_input(input, file.origin.name)?);
                if !reads {
                    if waits_for_assets {
                        pending.push(file.path.clone());
                    }
                    continue;
                }
                let state = reader.chain_state(input, stored.chain)?;
                let facts = import_chain_facts(file.origin, stored);
                let outcomes = state.counts();
                if state.version() == facts.parser.as_deref()
                    && (outcomes.skipped != 0 || outcomes.unreadable != 0)
                {
                    record_outcomes.push(ImportRecordOutcome {
                        path: file.path.clone(),
                        records: reader.import_record_outcomes(input, stored.chain, outcomes)?,
                    });
                }
                match polylogue_model::chain::status(&state, &facts) {
                    ChainStatus::Done
                        if !waits_for_assets && !summaries_pending.contains(input) => {}
                    ChainStatus::Refused { .. } | ChainStatus::Failed { .. } => {
                        if let ChainState::Failed { failure, .. } = state {
                            failed
                                .push(polylogue_model::Failure::new(file.path.display(), &failure));
                        }
                    }
                    _ => pending.push(file.path.clone()),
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
    #[allow(clippy::too_many_arguments)]
    fn import_member(
        &self,
        at: usize,
        run: &mut ImportRun,
        member: package::Member,
        options: &ImportOptions,
        report: &mut ImportReport,
        unstored: &mut Vec<polylogue_store::UnstoredMember>,
        planned: &mut HashSet<polylogue_model::BlobHash>,
    ) -> Result<Option<(ImportedFile, Store)>, EngineError> {
        run.members += 1;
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
        let membership = import_member(
            &run.path,
            &member.path,
            member.container_name(),
            run.import_id.clone(),
            member.not_expanded,
            origin,
            options,
        );
        let mut step =
            self.import_step(&member.path, origin, Some(membership.clone()), member.bytes)?;
        step.seen.as_mut().expect("an import is seen").container = member.in_container;
        let file = ImportedFile {
            run: at,
            classification,
            path: member.path,
            origin,
            member: Some(membership),
        };
        Ok(Some((file, step)))
    }

    /// Stores a bounded group and returns its results to each path's report.
    fn store_queued_imports(
        &self,
        runs: &mut [ImportRun],
        queued: Vec<(ImportedFile, Store)>,
        report: &mut ImportReport,
        check: &impl Fn() -> polylogue_store::Result<()>,
        received: &mut impl FnMut(ReceivedFiles) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if queued.is_empty() {
            return Ok(());
        }
        self.archive.stop().check()?;
        check()?;
        let stored = self.store_import_groups(queued, report)?;
        let mut group = ReceivedFiles { inputs: Vec::new() };
        let any = !stored.is_empty();
        for (file, stored) in stored {
            if file.has_parse() {
                group.inputs.push(stored.input.clone());
            }
            if file.origin.name == polylogue_sources::polylogue_bundle::ORIGIN
                && let Err(error) = self.restore_bundle_records(
                    &stored.input,
                    stored.chain,
                    stored.length,
                    &mut report.work,
                    &mut report.position.authored,
                )
            {
                report.work.errors.push(
                    polylogue_model::Failure::new(file.path.display(), &error)
                        .doing("restore authored records"),
                );
            }
            let run = &mut runs[file.run];
            run.original_stored |= file.path == run.path;
            run.stored.push((file, stored));
        }
        if any {
            received(group)?;
        }
        Ok(())
    }

    /// Commits the files and reports each: every path of the request is an
    /// independent commit unit, and the writer answers its steps in their
    /// order. Returns the stored ones.
    fn store_import_groups(
        &self,
        queued: Vec<(ImportedFile, Store)>,
        report: &mut ImportReport,
    ) -> Result<Vec<(ImportedFile, StoredInput)>, EngineError> {
        let mut units = Vec::<Vec<Store>>::new();
        let mut files = Vec::<ImportedFile>::with_capacity(queued.len());
        for (file, step) in queued {
            if files.last().is_none_or(|last| last.run != file.run) {
                units.push(Vec::new());
            }
            units.last_mut().expect("the path's unit").push(step);
            files.push(file);
        }
        let committed = self.writer.commit_groups(units)?;
        if committed.outcome.iter().any(Result::is_ok) {
            report.position.inputs = report.position.inputs.max(committed.position.inputs);
        }
        let mut accepted = Vec::with_capacity(files.len());
        for (file, outcome) in files.into_iter().zip(committed.outcome) {
            let stored = match outcome {
                Ok(stored) => stored,
                Err(error) => {
                    let failure = polylogue_model::Failure::new(file.path.display(), &error);
                    report.work.errors.push(failure);
                    continue;
                }
            };
            report.members[file.classification].accepted = Some(ImportedMember {
                input: stored.input.clone(),
                chain: stored.chain,
                bytes: stored.length,
            });
            if stored.already_stored {
                report.already_stored.push(file.path.clone());
            } else {
                report.imported.push(file.path.clone());
                report.work.bytes_stored += stored.bytes_written;
            }
            accepted.push((file, stored));
        }
        Ok(accepted)
    }

    /// Restores a stored bundle's authored records. Nothing resumes this after
    /// an interruption: importing the bundle again restores what is missing.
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

    /// The step that stores a member under the hash of its bytes, or records
    /// that this import holds bytes stored before.
    fn import_step(
        &self,
        path: &Path,
        origin: &'static OriginSpec,
        member: Option<ImportMember>,
        bytes: PreparedBytes,
    ) -> polylogue_store::Result<Store> {
        let mut seen =
            crate::capture::observation(&self.machine, &self.host, &self.clock, path, None);
        seen.import = member;
        let input = crate::parse::input_key(bytes.hash().to_string(), origin, true);
        let op = Op::Replace {
            over: None,
            first: true,
            body: self.archive.prepare_import(bytes)?,
        };
        Ok(Store::new(input, op, Some(seen)))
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
    origin: &OriginSpec,
    options: &ImportOptions,
) -> ImportMember {
    ImportMember {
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
        format: Some(origin.name.into()),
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
    // Of the files an export carries beside its conversations, only its
    // lists have a reader.
    let asset = origin.support == Support::Kept || !origin.reads(at);
    report.members.push(ImportClassification {
        path: at.to_path_buf(),
        container_member,
        origin: Some(origin.name.into()),
        class: match origin.support {
            _ if asset => "asset",
            Support::Parsed => "parsed",
            Support::NoParser if origin.documents_only() => "parsed",
            Support::NoParser => "no parser yet",
            Support::Kept => "asset",
        }
        .into(),
        reason: None,
        accepted: None,
    });
    if asset {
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
