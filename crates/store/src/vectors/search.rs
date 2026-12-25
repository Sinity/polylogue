//! The compact search form of one embedding space, in memory: every stored
//! vector cut to its first [`SEARCH_DIMS`] values and kept as signed bytes,
//! in stored order, with the text each belongs to. A query scores the texts
//! it selects against these, then re-scores its best [`RESCORED`] from the
//! stored f32 values ([`Similarity`]).
//!
//! Records are held in fixed blocks that later sets share: a set extended by
//! appended rows copies only its last, partial block and the map from text
//! to newest record. An earlier database snapshot sees a newer set's first
//! records ([`LoadedVectors::until`]).
//!
//! A record's values are nine tenths of it. Those read from the search file
//! stay pages of that file, which the kernel can drop and read again; only
//! the values of records added since are memory of this process.

use super::Vectors;
use crate::read::Reader;
use crate::{Result, StoreError};
use polylogue_model::LockExt;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Values kept of each vector for the scan. The providers' vectors order
/// their values by importance, so the first 512 of 1024 rank as the whole
/// vector does; the f32 re-score reads all of them.
pub const SEARCH_DIMS: usize = 512;

/// Records per block.
const BLOCK: usize = 16_384;

/// A text hash as records hold it: at most this many bytes.
pub(super) const HASH_BYTES: usize = 32;

/// The largest value of a quantized query. A record's dot product with it
/// stays far inside an i32 at any [`SEARCH_DIMS`].
const QUERY_SCALE: f32 = 2047.0;

/// Consecutive records, column by column.
#[derive(Clone, Default)]
struct Block {
    /// The `vector` row each record was made from.
    ids: Vec<i64>,
    /// The text hash, zero-padded, and its length.
    hashes: Vec<[u8; HASH_BYTES]>,
    hash_lens: Vec<u8>,
    /// The factor a record's values are scaled by.
    scales: Vec<f32>,
    /// The record before this one whose text shares its map key, or
    /// `u32::MAX`.
    earlier: Vec<u32>,
    /// The values of the first records, where a search file holds them.
    mapped: Option<MappedValues>,
    /// The values of the records after those: signed bytes.
    values: Vec<u8>,
}

/// The values of consecutive records in a search file.
#[derive(Clone)]
pub(super) struct MappedValues {
    pub file: Arc<memmap2::Mmap>,
    /// Where the first record's values start, and the bytes from one
    /// record's to the next's.
    pub start: usize,
    pub stride: usize,
    pub records: usize,
}

impl Block {
    /// The values of the block's record `at`, `dims` signed bytes.
    fn values(&self, at: usize, dims: usize) -> &[u8] {
        let mapped = self.mapped.as_ref().map_or(0, |mapped| mapped.records);
        match &self.mapped {
            Some(mapped) if at < mapped.records => {
                &mapped.file[mapped.start + at * mapped.stride..][..dims]
            }
            _ => &self.values[(at - mapped) * dims..][..dims],
        }
    }
}

/// One record as it is stored in a search file.
pub(super) struct Record<'a> {
    pub id: i64,
    pub hash: &'a [u8],
    pub scale: f32,
    /// Signed bytes.
    pub values: &'a [u8],
}

/// Every vector of one embedding space, as of one revision of its keys.
#[derive(Clone)]
pub struct LoadedVectors {
    /// The space's name: the one embedding key, or the family's.
    pub key: String,
    pub(super) keys: Vec<String>,
    /// The sum of the keys' revisions in the snapshot that supplied the rows.
    pub revision: i64,
    /// Values in each stored vector; 0 while the set is empty.
    pub dims: usize,
    /// Rows the load or extension that made this set read from the store.
    pub rows_read: usize,
    /// Read whole from the store instead of extending an earlier set: a
    /// search file of the earlier set does not describe this one.
    pub(super) reread: bool,
    /// The revision and record count of the set this one extended.
    pub(super) extends: Option<(i64, usize)>,
    /// Records this set sees; the blocks may hold a newer set's too.
    len: usize,
    blocks: Vec<Arc<Block>>,
    /// The newest record of each map key.
    newest: Arc<HashMap<u64, u32>>,
}

/// The map key of a text hash: its first bytes and its length.
fn map_key(hash: &[u8]) -> u64 {
    let mut first = [0u8; 8];
    let n = hash.len().min(8);
    first[..n].copy_from_slice(&hash[..n]);
    u64::from_le_bytes(first) ^ ((hash.len() as u64) << 56)
}

/// The first [`SEARCH_DIMS`] values of `values` at the length of the whole
/// vector, so a unit vector stays one.
fn leading(values: &[f32]) -> impl Iterator<Item = f32> + '_ {
    let kept = &values[..values.len().min(SEARCH_DIMS)];
    let length = |values: &[f32]| {
        values
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt()
    };
    let factor = if kept.len() == values.len() {
        1.0
    } else {
        let part = length(kept);
        if part > 0.0 {
            (length(values) / part) as f32
        } else {
            0.0
        }
    };
    kept.iter().map(move |value| value * factor)
}

impl LoadedVectors {
    pub(super) fn empty(space: &super::Space) -> Self {
        Self {
            key: space.name.clone(),
            keys: space.keys.clone(),
            revision: 0,
            dims: 0,
            rows_read: 0,
            reread: false,
            extends: None,
            len: 0,
            blocks: Vec::new(),
            newest: Arc::default(),
        }
    }

    pub fn vectors(&self) -> usize {
        self.len
    }

    /// The bytes of this process's memory the set takes, pages of its
    /// search file not counted.
    pub fn memory_bytes(&self) -> usize {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|block| {
                block.ids.capacity() * size_of::<i64>()
                    + block.hashes.capacity() * HASH_BYTES
                    + block.hash_lens.capacity()
                    + block.scales.capacity() * size_of::<f32>()
                    + block.earlier.capacity() * size_of::<u32>()
                    + block.values.capacity()
            })
            .sum();
        // One control byte beside each entry.
        blocks + self.newest.capacity() * (size_of::<(u64, u32)>() + 1)
    }

    /// This set as the set of `space`, whose keys it is brought to next. A
    /// model's first vector adds its key to a space; every row under a new
    /// key is later than the rows this set holds.
    pub fn in_space(&self, space: &super::Space) -> Self {
        Self {
            key: space.name.clone(),
            keys: space.keys.clone(),
            ..self.clone()
        }
    }

    /// Values kept of each vector for the scan.
    pub fn search_dims(&self) -> usize {
        self.dims.min(SEARCH_DIMS)
    }

    /// The `vector` row of the last record, 0 when empty.
    pub(super) fn through(&self) -> i64 {
        match self.len {
            0 => 0,
            len => self.id(len - 1),
        }
    }

    pub(super) fn id(&self, record: usize) -> i64 {
        self.blocks[record / BLOCK].ids[record % BLOCK]
    }

    /// Whether the blocks hold records this set does not see.
    fn is_part(&self) -> bool {
        self.blocks
            .iter()
            .map(|block| block.ids.len())
            .sum::<usize>()
            > self.len
    }

    /// This set as the snapshot that sees `vector` rows up to `id` and has
    /// `revision` sees it, when only appended rows separate the two.
    pub(super) fn until(&self, id: i64, revision: i64) -> Option<Self> {
        let mut low = 0;
        let mut high = self.len;
        while low < high {
            let middle = usize::midpoint(low, high);
            if self.id(middle) <= id {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        let later = i64::try_from(self.len - low).ok()?;
        (self.revision.checked_sub(revision) == Some(later)).then(|| Self {
            revision,
            rows_read: 0,
            reread: false,
            extends: None,
            len: low,
            ..self.clone()
        })
    }

    /// This set followed by the rows a snapshot at `revision` appended.
    /// `None` for a part of a newer set, which is never extended.
    pub(super) fn extended(&self, revision: i64) -> Option<Extension> {
        if self.is_part() {
            return None;
        }
        let mut set = self.clone();
        set.extends = Some((self.revision, self.len));
        set.revision = revision;
        set.rows_read = 0;
        set.reread = false;
        Some(Extension {
            newest: (*self.newest).clone(),
            set,
        })
    }

    pub(super) fn record(&self, record: usize) -> Record<'_> {
        let block = &self.blocks[record / BLOCK];
        let at = record % BLOCK;
        let dims = self.search_dims();
        Record {
            id: block.ids[at],
            hash: &block.hashes[at][..usize::from(block.hash_lens[at])],
            scale: block.scales[at],
            values: block.values(at, dims),
        }
    }

    /// The records of `hash`'s text, newest first.
    fn records_of<'a>(&'a self, hash: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
        let mut next = self.newest.get(&map_key(hash)).copied();
        std::iter::from_fn(move || {
            loop {
                let record = next.filter(|record| *record != u32::MAX)? as usize;
                let block = &self.blocks[record / BLOCK];
                let at = record % BLOCK;
                next = Some(block.earlier[at]);
                if record < self.len
                    && &block.hashes[at][..usize::from(block.hash_lens[at])] == hash
                {
                    return Some(record);
                }
            }
        })
    }

    /// The similarity of texts to `query`, a vector of the stored dimension,
    /// scored as a query asks for them: nothing is scored here.
    pub fn similarity(self: &Arc<Self>, query: &[f32]) -> Result<Similarity> {
        let newest = (0..self.len).map(|record| self.record(record).id).max();
        self.similarity_through(query, newest.unwrap_or(0))
    }

    /// As [`Self::similarity`], over the vectors stored up to the row
    /// `through`: what an earlier page of the same query ranked over,
    /// whatever was stored since.
    fn similarity_through(self: &Arc<Self>, query: &[f32], through: i64) -> Result<Similarity> {
        if query.len() != self.dims && self.vectors() > 0 {
            return Err(StoreError::internal(format!(
                "the query vector has {} values; vectors under {} have {}",
                query.len(),
                self.key,
                self.dims
            )));
        }
        let leading: Vec<f32> = leading(query).collect();
        let largest = leading
            .iter()
            .fold(0f32, |most, value| most.max(value.abs()));
        let scale = if largest > 0.0 {
            largest / QUERY_SCALE
        } else {
            1.0
        };
        Ok(Similarity {
            loaded: Arc::clone(self),
            query: query.to_vec(),
            leading: leading
                .iter()
                .map(|value| (value / scale).round() as i16)
                .collect(),
            leading_scale: scale,
            scores: (0..self.len).map(|_| AtomicU32::new(UNSCORED)).collect(),
            asked: (0..self.len).map(|_| AtomicBool::new(false)).collect(),
            exact: Mutex::default(),
            vectors_scored: AtomicUsize::new(0),
            rescored: AtomicBool::new(false),
            ranked: Mutex::default(),
            driven_from: AtomicUsize::new(0),
            through,
        })
    }
}

/// A set being extended by appended rows.
pub(super) struct Extension {
    set: LoadedVectors,
    newest: HashMap<u64, u32>,
}

impl Extension {
    pub(super) fn dims(&self) -> usize {
        self.set.dims
    }

    /// The space's name and its keys as a JSON list.
    pub(super) fn space(&self) -> (String, String) {
        (
            self.set.key.clone(),
            serde_json::to_string(&self.set.keys).expect("strings serialize"),
        )
    }

    /// Appends the stored vector of `vector` row `id`.
    pub(super) fn push(&mut self, id: i64, hash: &[u8], values: &[f32]) -> Result<()> {
        let leading: Vec<f32> = leading(values).collect();
        let largest = leading
            .iter()
            .fold(0f32, |most, value| most.max(value.abs()));
        let scale = if largest > 0.0 { largest / 127.0 } else { 1.0 };
        let bytes: Vec<u8> = leading
            .iter()
            .map(|value| ((value / scale).round().clamp(-127.0, 127.0) as i8).cast_unsigned())
            .collect();
        if self.set.dims == 0 {
            self.set.dims = values.len();
        }
        self.push_record(&Record {
            id,
            hash,
            scale,
            values: &bytes,
        })?;
        self.set.rows_read += 1;
        Ok(())
    }

    /// Appends a record of a search file, whose values stay at `at` in it.
    pub(super) fn push_mapped(
        &mut self,
        record: &Record<'_>,
        file: &Arc<memmap2::Mmap>,
        at: usize,
        stride: usize,
    ) -> Result<()> {
        self.push_record(&Record {
            values: &[],
            ..*record
        })?;
        let block = Arc::make_mut(self.set.blocks.last_mut().expect("the record's block"));
        block
            .mapped
            .get_or_insert_with(|| MappedValues {
                file: Arc::clone(file),
                start: at,
                stride,
                records: 0,
            })
            .records += 1;
        Ok(())
    }

    fn push_record(&mut self, record: &Record<'_>) -> Result<()> {
        if record.hash.len() > HASH_BYTES {
            return Err(StoreError::stored_data(format!(
                "a stored vector under {} names its text by {} bytes, more than a hash has",
                self.set.key,
                record.hash.len()
            )));
        }
        let number = u32::try_from(self.set.len)
            .ok()
            .filter(|number| *number != u32::MAX)
            .ok_or_else(|| StoreError::internal("more vectors than the search form numbers"))?;
        if self.set.len.is_multiple_of(BLOCK) {
            self.set.blocks.push(Arc::default());
        }
        let block = Arc::make_mut(self.set.blocks.last_mut().expect("a last block"));
        let mut hash = [0u8; HASH_BYTES];
        hash[..record.hash.len()].copy_from_slice(record.hash);
        block.ids.push(record.id);
        block.hashes.push(hash);
        block.hash_lens.push(record.hash.len() as u8);
        block.scales.push(record.scale);
        block.earlier.push(
            self.newest
                .insert(map_key(record.hash), number)
                .unwrap_or(u32::MAX),
        );
        block.values.extend_from_slice(record.values);
        self.set.len += 1;
        Ok(())
    }

    /// Sets the stored dimension of a set read from a search file.
    pub(super) fn set_dims(&mut self, dims: usize) {
        self.set.dims = dims;
    }

    pub(super) fn finish(mut self) -> LoadedVectors {
        self.newest.shrink_to_fit();
        self.set.newest = Arc::new(self.newest);
        self.set
    }
}

/// Texts re-scored from their stored f32 vectors after the scan: the best
/// this many of the selected texts.
pub const RESCORED: usize = 200;

/// A record no query has scored: a NaN no dot product gives.
const UNSCORED: u32 = u32::MAX;

/// Texts' similarities to one query, looked up by text hash while a query
/// runs (`pl_similarity`, [`Reader::with_similarity`]). A text is scored
/// from the compact records when a query first asks for it, so the work is
/// the selected rows' texts, not every loaded vector; [`Reader::rank_selection`]
/// then re-scores the best [`RESCORED`] of them from their stored f32
/// vectors, which fixes the order where the compact form tied or misordered.
pub struct Similarity {
    loaded: Arc<LoadedVectors>,
    query: Vec<f32>,
    /// The query's leading values as integers, and the factor they are
    /// scaled by.
    leading: Vec<i16>,
    leading_scale: f32,
    /// Each record's score as f32 bits, [`UNSCORED`] until computed.
    scores: Vec<AtomicU32>,
    /// Whether a query asked for each record's text's similarity.
    asked: Vec<AtomicBool>,
    /// Texts re-scored from their stored vectors.
    exact: Mutex<HashMap<Box<[u8]>, f32>>,
    vectors_scored: AtomicUsize,
    rescored: AtomicBool,
    /// Texts best first by their compact score, as far as a page has
    /// needed them.
    ranked: Mutex<Ranked>,
    /// The number of best texts a page driven by them starts from: enough
    /// to hold every re-scored text; 0 until such a page is prepared.
    driven_from: AtomicUsize,
    /// The newest stored vector row this ranks by; rows stored after it
    /// are not read, so every page of one query ranks the same vectors.
    through: i64,
}

impl std::fmt::Debug for Similarity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Similarity").finish_non_exhaustive()
    }
}

/// Every record's compact score and number, ordered best first up to
/// `sorted`, and the distinct texts of that ordered part with their best
/// chunk's score.
#[derive(Default)]
struct Ranked {
    scored: bool,
    order: Vec<(f32, usize)>,
    sorted: usize,
    texts: Vec<(Box<[u8]>, f32)>,
    seen: std::collections::HashSet<Box<[u8]>>,
}

/// The best texts by compact score: each text's hash and score, best
/// first, and the score of the next best text, `None` when every text is
/// among them.
pub struct BestTexts {
    pub texts: Vec<(Box<[u8]>, f32)>,
    pub next: Option<f32>,
}

/// A selection holding fewer than one in this many of the best texts is
/// ranked by scoring its own texts, as a word search's scope drives when
/// its texts are this rare among the word's (docs/search.md).
pub const SPARSE: usize = 64;

/// The text IDs of the best texts taken so far, each with its place among
/// them, and how many texts were mapped.
#[derive(Default)]
pub(crate) struct TextIds {
    pub ids: Vec<(i64, usize)>,
    mapped: usize,
}

impl TextIds {
    /// The IDs as the JSON array the statements bind.
    pub fn json(&self) -> crate::SqlValue {
        crate::SqlValue::Text(
            serde_json::Value::from(self.ids.iter().map(|(id, _)| *id).collect::<Vec<_>>())
                .to_string(),
        )
    }
}

/// Records scored between two deadline checks: a few milliseconds' work.
const SCORED_BETWEEN_CHECKS: usize = 65_536;

/// Threads that score every record. The search file is seldom in memory
/// when a query comes, and one thread takes its pages one read after the
/// other.
const SCORING_THREADS: usize = 4;

/// Best score first, then the record's number, so equal scores have one
/// order in every plan.
fn best_first(a: &(f32, usize), b: &(f32, usize)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

impl Similarity {
    /// Exact model snapshot and seed supplying this query's scores.
    pub(crate) fn count_inputs(&self) -> (&str, i64, usize, blake3::Hash) {
        let mut query = blake3::Hasher::new();
        for component in &self.query {
            query.update(&component.to_bits().to_le_bytes());
        }
        (
            &self.loaded.key,
            self.through,
            self.loaded.dims,
            query.finalize(),
        )
    }

    /// What a continuation of this ranking is pinned to: the newest stored
    /// vector row it ranks by. Row numbers are never reused, so the pin
    /// names the same vectors after a restart.
    pub fn pin(&self) -> String {
        self.through.to_string()
    }

    /// This ranking over the vectors `pin` names, as the page that recorded
    /// it ranked; `None` when `pin` is not one.
    pub fn pinned(&self, pin: &str) -> Option<Self> {
        let through: i64 = pin.parse().ok()?;
        // Row IDs are never reused, so a pin above every loaded row names
        // vectors this store never held (a store restored from an older
        // copy, which reuses them).
        if through > self.through {
            return None;
        }
        if self.query.is_empty() {
            return Some(Self::unknown());
        }
        self.loaded.similarity_through(&self.query, through).ok()
    }

    /// No text's similarity is known: a `similar:` ranking whose query
    /// vector could not be had keeps every row, unranked.
    pub fn unknown() -> Self {
        Self {
            loaded: Arc::new(LoadedVectors::empty(&super::Space::default())),
            query: Vec::new(),
            leading: Vec::new(),
            leading_scale: 1.0,
            scores: Vec::new(),
            asked: Vec::new(),
            exact: Mutex::default(),
            vectors_scored: AtomicUsize::new(0),
            rescored: AtomicBool::new(false),
            ranked: Mutex::default(),
            driven_from: AtomicUsize::new(0),
            through: 0,
        }
    }

    pub(super) fn loaded(&self) -> &LoadedVectors {
        &self.loaded
    }

    pub(super) fn is_rescored(&self) -> bool {
        self.rescored.load(Ordering::Acquire)
    }

    fn score(&self, record: usize) -> f32 {
        let known = self.scores[record].load(Ordering::Relaxed);
        if known != UNSCORED {
            return f32::from_bits(known);
        }
        self.vectors_scored.fetch_add(1, Ordering::Relaxed);
        self.score_first(record)
    }

    /// Scores a record not scored yet, leaving the count to the caller.
    fn score_first(&self, record: usize) -> f32 {
        let stored = self.loaded.record(record);
        let dot: i32 = stored
            .values
            .iter()
            .zip(&self.leading)
            .map(|(value, query)| i32::from(value.cast_signed()) * i32::from(*query))
            .sum();
        let score = dot as f32 * stored.scale * self.leading_scale;
        self.scores[record].store(score.to_bits(), Ordering::Relaxed);
        score
    }

    /// Scores every record this ranking reads, on [`SCORING_THREADS`]
    /// threads, this one among them. It calls `check` between its blocks of
    /// records, and the others stop with it.
    fn score_all(&self, check: &dyn Fn() -> Result<()>) -> Result<()> {
        let records = self.loaded.vectors();
        let next = AtomicUsize::new(0);
        let score_block = || -> bool {
            let start = next.fetch_add(SCORED_BETWEEN_CHECKS, Ordering::Relaxed);
            let mut first = 0;
            for record in start..(start + SCORED_BETWEEN_CHECKS).min(records) {
                if self.scores[record].load(Ordering::Relaxed) == UNSCORED
                    && self.loaded.record(record).id <= self.through
                {
                    self.score_first(record);
                    first += 1;
                }
            }
            self.vectors_scored.fetch_add(first, Ordering::Relaxed);
            start < records
        };
        let helpers = records
            .div_ceil(SCORED_BETWEEN_CHECKS)
            .min(SCORING_THREADS)
            .saturating_sub(1);
        std::thread::scope(|scope| {
            for _ in 0..helpers {
                // Without a helper the others score its share.
                std::thread::Builder::new()
                    .name("polylogue-score".into())
                    .spawn_scoped(scope, || while score_block() {})
                    .ok();
            }
            loop {
                if let Err(stopped) = check() {
                    next.store(records, Ordering::Relaxed);
                    return Err(stopped);
                }
                if !score_block() {
                    return Ok(());
                }
            }
        })
    }

    /// The best similarity of a text's chunks.
    pub fn of(&self, hash: &[u8]) -> Option<f32> {
        if self.is_rescored()
            && let Some(score) = self.exact.locked().get(hash)
        {
            return Some(*score);
        }
        self.loaded
            .records_of(hash)
            .filter(|record| self.loaded.record(*record).id <= self.through)
            .map(|record| {
                self.asked[record].store(true, Ordering::Relaxed);
                self.score(record)
            })
            .reduce(f32::max)
    }

    /// Whether the text has a vector this ranking reads, without scoring.
    pub fn has_vector(&self, hash: &[u8]) -> bool {
        self.loaded
            .records_of(hash)
            .any(|record| self.loaded.record(record).id <= self.through)
    }

    /// Compact records scored so far.
    pub fn vectors_scored(&self) -> usize {
        self.vectors_scored.load(Ordering::Relaxed)
    }

    /// Re-scores the best [`RESCORED`] texts scored so far from their
    /// stored f32 vectors in `store`, once.
    pub fn rescore(&self, store: &Vectors) -> Result<()> {
        if self.is_rescored() || self.loaded.vectors() == 0 {
            return Ok(());
        }
        // The texts the query asked for, not every text a page driven by
        // the best texts scored.
        let mut scored: Vec<(f32, usize)> = self
            .asked
            .iter()
            .enumerate()
            .filter(|(_, asked)| asked.load(Ordering::Relaxed))
            .map(|(record, _)| (self.score(record), record))
            .collect();
        // A text's chunks are records of their own: its best one places it.
        // The best records are taken a few times RESCORED at a time, until
        // they name that many texts, so the whole selection is never sorted.
        let mut best: Vec<&[u8]> = Vec::with_capacity(RESCORED);
        let mut seen = std::collections::HashSet::new();
        let mut taken = 0;
        while best.len() < RESCORED && taken < scored.len() {
            let more = (taken + RESCORED * 4).min(scored.len());
            if more < scored.len() {
                scored[taken..].select_nth_unstable_by(more - taken, best_first);
            }
            scored[taken..more].sort_unstable_by(best_first);
            for (_, record) in &scored[taken..more] {
                let hash = self.loaded.record(*record).hash;
                if seen.insert(hash) {
                    best.push(hash);
                    if best.len() == RESCORED {
                        break;
                    }
                }
            }
            taken = more;
        }
        self.rescore_texts(store, &best)
    }

    /// Re-scores `texts` from their stored f32 vectors in `store`: the
    /// best [`RESCORED`] texts of a selection, however they were found.
    pub fn rescore_texts(&self, store: &Vectors, texts: &[&[u8]]) -> Result<()> {
        let stored = store.stored(&self.loaded.keys, texts, self.through)?;
        let mut exact = self.exact.locked();
        for (hash, chunks) in stored {
            let score = chunks
                .iter()
                .map(|values| values.iter().zip(&self.query).map(|(a, q)| a * q).sum())
                .reduce(f32::max);
            if let Some(score) = score {
                exact.insert(hash.into_boxed_slice(), score);
            }
        }
        self.rescored.store(true, Ordering::Release);
        Ok(())
    }

    /// The `n` best texts of every loaded vector by compact score, best
    /// first, and the compact score of the next best text. Every record is
    /// scored once, the first time ([`Self::score_all`]), calling `check`
    /// so that a read past its deadline stops; only as much of the order
    /// as asked for is sorted.
    pub fn best_texts(&self, n: usize, check: &dyn Fn() -> Result<()>) -> Result<BestTexts> {
        let mut ranked = self.ranked.locked();
        if !ranked.scored {
            self.score_all(check)?;
            ranked.order = (0..self.loaded.vectors())
                .filter(|record| self.loaded.record(*record).id <= self.through)
                .map(|record| (self.score(record), record))
                .collect();
            ranked.scored = true;
        }
        let Ranked {
            order,
            sorted,
            texts,
            seen,
            ..
        } = &mut *ranked;
        while texts.len() <= n && *sorted < order.len() {
            let more = (*sorted + (4 * (n + 1 - texts.len())).max(1024)).min(order.len());
            if more < order.len() {
                order[*sorted..].select_nth_unstable_by(more - *sorted, best_first);
            }
            order[*sorted..more].sort_unstable_by(best_first);
            for (score, record) in &order[*sorted..more] {
                let hash = self.loaded.record(*record).hash;
                if !seen.contains(hash) {
                    seen.insert(hash.into());
                    texts.push((hash.into(), *score));
                }
            }
            *sorted = more;
        }
        Ok(BestTexts {
            texts: texts[..n.min(texts.len())].to_vec(),
            next: texts.get(n).map(|(_, score)| *score),
        })
    }

    /// How many texts have a compact score of at least `score`: where a
    /// continuation's rows begin among the best texts.
    pub fn texts_scoring_at_least(
        &self,
        score: f32,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<usize> {
        let mut n = RESCORED;
        loop {
            let best = self.best_texts(n, check)?;
            match best.next {
                Some(next) if next >= score => n = n.saturating_mul(2),
                _ => {
                    return Ok(best
                        .texts
                        .partition_point(|(_, text_score)| *text_score >= score));
                }
            }
        }
    }

    /// The number of best texts a page driven by them starts from, once
    /// prepared ([`Reader::prepare_best_texts`]).
    pub fn driven_from(&self) -> Option<usize> {
        match self.driven_from.load(Ordering::Acquire) {
            0 => None,
            n => Some(n),
        }
    }
}

impl Reader<'_> {
    /// Scores the texts of the rows `members` selects (a statement whose
    /// `_near` column asks `pl_similarity` for each selected row's texts)
    /// from the compact records, then re-scores the best [`RESCORED`] from
    /// their stored f32 vectors. Rows the query reads afterwards rank by
    /// these scores.
    pub(crate) fn rank_selection(
        &self,
        similarity: &Arc<Similarity>,
        members: &str,
        params: &[crate::SqlValue],
    ) -> Result<()> {
        if similarity.loaded().vectors() == 0 || similarity.is_rescored() {
            return Ok(());
        }
        crate::sql_functions::with_similarity(Arc::clone(similarity), || {
            self.query_counts(
                &format!("SELECT count(*), count(_near) FROM ({members})"),
                params,
            )
        })?;
        self.check()?;
        similarity.rescore(&*self.vectors()?)
    }

    /// Extends `ids` with the text IDs of `texts` it has not mapped yet, in
    /// their order; a text the index no longer holds has none.
    pub(crate) fn extend_text_ids(
        &self,
        texts: &[(Box<[u8]>, f32)],
        ids: &mut TextIds,
    ) -> Result<()> {
        let new = &texts[ids.mapped.min(texts.len())..];
        let wanted: Vec<&[u8]> = new.iter().map(|(hash, _)| &**hash).collect();
        let found = crate::row_keys::read(self.conn()?, crate::row_keys::Keyed::Text, &wanted)?;
        for (offset, (hash, _)) in new.iter().enumerate() {
            for id in found.get(&**hash).into_iter().flatten() {
                ids.ids.push((*id, ids.mapped + offset));
            }
        }
        ids.mapped = texts.len().max(ids.mapped);
        Ok(())
    }

    /// Prepares a page driven by the best texts: finds, best first, the
    /// best [`RESCORED`] texts that selected rows hold (`selected_texts`
    /// names them among given text IDs) and re-scores them, as
    /// [`Self::rank_selection`] re-scores the best of the selection's
    /// texts, so either plan ranks every row by the same scores. A page
    /// then starts from as many best texts as held those. `false` when the
    /// selection holds fewer than one in [`SPARSE`] of the best texts: it
    /// then scores its own texts, which costs less.
    pub(crate) fn prepare_best_texts(
        &self,
        similarity: &Arc<Similarity>,
        selected_texts: &str,
        params: &[crate::SqlValue],
    ) -> Result<bool> {
        if similarity.loaded().vectors() == 0 {
            return Ok(false);
        }
        if similarity.driven_from().is_some() {
            return Ok(true);
        }
        let check = || self.check();
        let mut ids = TextIds::default();
        let mut n = RESCORED * 4;
        loop {
            self.check()?;
            let best = similarity.best_texts(n, &check)?;
            self.extend_text_ids(&best.texts, &mut ids)?;
            let mut bound = params.to_vec();
            bound.push(ids.json());
            let mut held = std::collections::HashSet::new();
            self.query_each(selected_texts, &bound, |row| {
                if let Some(id) = row.get("text_id").and_then(serde_json::Value::as_i64) {
                    held.insert(id);
                }
                Ok::<_, StoreError>(())
            })?;
            let mut places: Vec<usize> = ids
                .ids
                .iter()
                .filter(|(id, _)| held.contains(id))
                .map(|(_, place)| *place)
                .collect();
            places.sort_unstable();
            places.dedup();
            if places.len() >= RESCORED || best.next.is_none() {
                let rescored: Vec<&[u8]> = places
                    .iter()
                    .take(RESCORED)
                    .map(|place| &*best.texts[*place].0)
                    .collect();
                similarity.rescore_texts(&*self.vectors()?, &rescored)?;
                let from = places.get(RESCORED - 1).map_or(n, |place| place + 1);
                similarity.driven_from.store(from.max(1), Ordering::Release);
                return Ok(true);
            }
            if places.len().saturating_mul(SPARSE) < n {
                return Ok(false);
            }
            n = n.saturating_mul(2);
        }
    }

    /// Runs `f` with `pl_similarity(text_hash)` answering from
    /// `similarity`, on this thread, where the reader's queries run; a
    /// query that ranks by none has none.
    pub fn with_similarity<T>(
        &self,
        similarity: Option<Arc<Similarity>>,
        f: impl FnOnce() -> T,
    ) -> T {
        match similarity {
            Some(similarity) => crate::sql_functions::with_similarity(similarity, f),
            None => f(),
        }
    }
}
