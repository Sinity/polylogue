//! A disposable copy of the path winners, before filesystem comparison.
//! One inputs.db snapshot covers both the cut proof and every subsequent
//! revision and sighting. Filesystem changes never pass through this file.

use super::*;
use crate::{archive::commit_identity, source::ArchiveSchema};
use std::io::{BufReader, BufWriter, Write};

#[derive(Serialize, serde::Deserialize)]
struct Positions {
    machine: String,
    commit: u64,
    identity: String,
    files: Vec<KnownInput>,
}

impl Reader<'_> {
    /// Restore the last committed positions before the ordinary capture walk.
    /// Only the capture worker publishes this optional restart aid.
    pub fn resume_watched_inputs(&self, machine: &str) -> Result<Vec<KnownInput>> {
        crate::fault::check("read.watched_inputs", machine)?;
        let conn = self.conn()?;
        let path = self.archive().paths().watched_positions();
        let head = self.read_position()?.inputs as u64;
        let identity = |cut| commit_identity::at(conn, ArchiveSchema::Inputs, cut);
        let files = if let Some(mut old) = Positions::load(&path)
            && old.machine == machine
            && old.commit <= head
            && identity(old.commit)?.as_ref() == Some(&old.identity)
        {
            if old.commit == head {
                return Ok(old.files);
            }
            old.advance(conn)?;
            old.files
        } else if crate::stored_chains::imports_only(conn)? {
            Vec::new()
        } else {
            self.known_inputs_at(machine, None, false)?
        };
        let Some(identity) = identity(head)? else {
            return Ok(files);
        };
        let current = Positions {
            machine: machine.to_owned(),
            commit: head,
            identity,
            files,
        };
        if let Err(error) = current.save(&path) {
            crate::log!(warning, "could not save watched positions: {error}");
        }
        Ok(current.files)
    }
}

impl Positions {
    fn load(path: &Path) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let reader = zstd::Decoder::new(file).ok()?;
        // Read to EOF, including the frame checksum, before accepting any row.
        let mut old: Self = serde_json::from_reader(BufReader::new(reader)).ok()?;
        for file in &mut old.files {
            file.path = String::from_utf8_lossy(&file.path_bytes).into_owned();
        }
        Some(old)
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut staged = tempfile::NamedTempFile::new_in(path.parent().expect("home"))?;
        let mut encoder = zstd::Encoder::new(staged.as_file_mut(), 1)?;
        encoder.include_checksum(true)?;
        {
            let mut out = BufWriter::new(&mut encoder);
            serde_json::to_writer(&mut out, self)?;
            out.flush()?;
        }
        encoder.finish()?;
        staged.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    fn advance(&mut self, conn: &Connection) -> Result<()> {
        // An append need not have an observation. An observation can also
        // change which alias owns the last revision, even on a taken path.
        let mut touched = HashSet::new();
        let mut imported = HashSet::new();
        let mut changes = conn
            .prepare("SELECT input, kind='imported' FROM inputs.revision WHERE commit_number>?1")?;
        let mut rows = changes.query([self.commit])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if row.get::<_, bool>(1)? {
                imported.insert(id.clone());
            }
            touched.insert(id);
        }
        let mut paths = HashMap::<Vec<u8>, HashMap<String, i64>>::new();
        let mut sightings = conn.prepare(
            "SELECT path_bytes, input, number FROM inputs.observation
             WHERE commit_number>?1 AND +machine=?2",
        )?;
        let mut rows = sightings.query(params![self.commit, self.machine])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(1)?;
            touched.insert(id.clone());
            let n: i64 = row.get(2)?;
            let entry = paths.entry(row.get(0)?).or_default().entry(id).or_insert(n);
            *entry = (*entry).max(n);
        }
        let mut obscured = Vec::new();
        self.files.retain(|file| {
            if imported.contains(&file.input_id) {
                // A manual import can uncover a previously losing input.
                obscured.push(file.path_bytes.clone());
            } else if touched.contains(&file.input_id) || paths.contains_key(&file.path_bytes) {
                let n = file.observation_number;
                let entry = paths
                    .entry(file.path_bytes.clone())
                    .or_default()
                    .entry(file.input_id.clone())
                    .or_insert(n);
                *entry = (*entry).max(n);
            } else {
                return true;
            }
            false
        });
        for path in obscured {
            let candidates = observations_at(conn, &self.machine, &path)?;
            paths.insert(path, candidates);
        }
        positions_at(
            conn,
            &self.machine,
            paths.into_values().collect(),
            false,
            &mut self.files,
        )
    }
}
