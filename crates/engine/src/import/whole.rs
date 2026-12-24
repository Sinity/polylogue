//! An import a test waits for: the engine's own loop is driven until what was
//! imported is read. The daemon submits an import instead
//! ([`super::FileImport::submit`]), and its loop reads on.
use super::*;

impl Engine {
    /// Imports `paths` and reads them.
    pub fn import(&mut self, paths: &[PathBuf]) -> Result<ImportReport, EngineError> {
        self.import_with_options(paths, &ImportOptions::default())
    }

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
                let through = self.writer.archive().committed_position().inputs;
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
                Ok(accepted.observe_for_reply(&engine.reads.reader()?)?)
            })?;
            self.flush(&mut progress)?;
            // The scheduler serves other inputs too. Attribute only failures
            // of this import to the caller.
            let own: HashSet<_> = accepted
                .packages
                .iter()
                .flatten()
                .flat_map(|(file, stored)| [file.path.display().to_string(), stored.input.clone()])
                .collect();
            progress
                .errors
                .retain(|failure| own.contains(&failure.subject));
            accepted.report.work.add(progress);
            accepted.observe_for_reply(&self.reads.reader()?)?;
            // Readability is local to this request. The work report also
            // tells an offline caller if background summaries remain.
            accepted.report.work.summaries_pending = self.writer.summaries_pending()? > 0;
        }
        accepted.report.work.seconds = started.elapsed().as_secs_f64();
        Ok(accepted.into_report())
    }
}
