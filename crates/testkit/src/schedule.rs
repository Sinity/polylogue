//! How files reach an archive: the order they are written in, each whole or
//! in appends cut at any byte, and between any two steps a new engine on the
//! same archive or the index deleted and built again.

use crate::{ClaudeHome, File, delete_index};
use std::io::Write as _;

pub const WHOLE_FILES: u64 = 64 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    /// The most one job of the engine reads.
    pub chunk: u64,
    pub steps: Vec<ScheduleStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleStep {
    /// Appends the file's bytes from where the last write ended up to `end`.
    Write { file: usize, end: usize },
    /// Runs the engine until nothing is pending.
    Store,
    /// Drops the engine and starts another on the same archive.
    Restart,
    /// Drops the engine, deletes the index and stores again, building it
    /// from the stored bytes.
    Rebuild,
}

impl Schedule {
    /// Every file written whole, in order, then stored once.
    pub fn whole(files: &[File]) -> Self {
        let mut steps: Vec<ScheduleStep> = files
            .iter()
            .enumerate()
            .map(|(file, f)| ScheduleStep::Write {
                file,
                end: f.bytes.len(),
            })
            .collect();
        steps.push(ScheduleStep::Store);
        Self {
            chunk: WHOLE_FILES,
            steps,
        }
    }
}

impl ClaudeHome {
    /// Writes `files` into the home and stores them as `schedule` says,
    /// ending with a store. Every file must be complete by the end. Returns
    /// the engine, for a caller that runs it again.
    pub fn deliver(
        &self,
        files: &[File],
        schedule: &Schedule,
    ) -> (polylogue_engine::Engine, polylogue_store::ArchiveLock) {
        let mut written = vec![0; files.len()];
        let mut engine = Some(self.engine(schedule.chunk));
        for step in &schedule.steps {
            match *step {
                ScheduleStep::Write { file, end } => {
                    let f = &files[file];
                    let path = self.path_of(f);
                    std::fs::create_dir_all(path.parent().expect("a source directory")).unwrap();
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .unwrap()
                        .write_all(&f.bytes[written[file]..end])
                        .unwrap();
                    written[file] = end;
                }
                ScheduleStep::Store => {
                    let (engine, _) = engine.as_mut().expect("an engine");
                    store_pass(engine);
                }
                ScheduleStep::Restart => {
                    drop(engine.take());
                    engine = Some(self.engine(schedule.chunk));
                }
                ScheduleStep::Rebuild => {
                    drop(engine.take());
                    delete_index(&self.root);
                    let (mut e, lock) = self.engine(schedule.chunk);
                    store_pass(&mut e);
                    engine = Some((e, lock));
                }
            }
        }
        for (file, f) in files.iter().enumerate() {
            assert_eq!(
                written[file],
                f.bytes.len(),
                "{} is incomplete",
                f.path.display()
            );
        }
        let (mut engine, lock) = engine.expect("an engine");
        store_pass(&mut engine);
        (engine, lock)
    }

    /// Where `file` lies in this home.
    pub fn path_of(&self, file: &File) -> std::path::PathBuf {
        self.home.join(&file.path)
    }
}

/// Runs one complete pass and reports a failure where it happened.
pub fn store_pass(engine: &mut polylogue_engine::Engine) -> polylogue_engine::Pass {
    let pass = engine.run_pass().expect("a pass");
    assert!(pass.errors.is_empty(), "{pass:?}");
    pass
}
