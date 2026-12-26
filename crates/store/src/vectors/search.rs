//! The compact search form of one embedding space: every stored vector cut
//! to its first [`SEARCH_DIMS`] values and kept as signed bytes, in stored
//! order, with the text each belongs to. A query scores the texts it selects
//! against these, then re-scores its best [`RESCORED`] from the stored f32
//! values ([`Similarity`]).
//!
//! The records are the bytes of the space's search file, mapped, so the
//! kernel can drop and read them again; this process's own memory holds the
//! map from text to records. A set may hold rows stored after a reader's
//! snapshot: every ranking names the last row it sees.

use super::{Space, Vectors};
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

/// A text hash as records hold it: at most this many bytes.
const HASH_BYTES: usize = 32;

/// The largest value of a quantized query. A record's dot product with it
/// stays far inside an i32 at any [`SEARCH_DIMS`].
const QUERY_SCALE: f32 = 2047.0;

/// The bytes of one record of a space whose vectors have `dims` values: the
/// `vector` row, the text hash's length, the hash zero-padded, the factor
/// the values are scaled by, and the values as signed bytes.
pub(super) fn record_bytes(dims: usize) -> usize {
    8 + 1 + HASH_BYTES + 4 + dims.min(SEARCH_DIMS)
}

/// The record of the stored vector of `vector` row `id`.
pub(super) fn record_of(id: i64, hash: &[u8], values: &[f32]) -> Result<Vec<u8>> {
    if hash.len() > HASH_BYTES {
        return Err(StoreError::stored_data(format!(
            "a stored vector names its text by {} bytes, more than a hash has",
            hash.len()
        )));
    }
    let leading: Vec<f32> = leading(values).collect();
    let largest = leading
        .iter()
        .fold(0f32, |most, value| most.max(value.abs()));
    let scale = if largest > 0.0 { largest / 127.0 } else { 1.0 };
    let mut out = Vec::with_capacity(record_bytes(values.len()));
    let mut padded = [0u8; HASH_BYTES];
    padded[..hash.len()].copy_from_slice(hash);
    out.extend(id.to_le_bytes());
    out.push(hash.len() as u8);
    out.extend(padded);
    out.extend(scale.to_le_bytes());
    out.extend(
        leading
            .iter()
            .map(|value| ((value / scale).round().clamp(-127.0, 127.0) as i8).cast_unsigned()),
    );
    Ok(out)
}

struct Record<'a> {
    id: i64,
    hash: &'a [u8],
    scale: f32,
    /// Signed bytes.
    values: &'a [u8],
}

/// Where a set's records are.
pub(super) enum Records {
    /// In the space's search file, after `0` bytes of header.
    File(usize, memmap2::Mmap),
    /// In this process: the file could not be written, or the set is of a
    /// snapshot the file does not describe.
    Memory(Vec<u8>),
}

impl Records {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::File(header, map) => &map[*header..],
            Self::Memory(bytes) => bytes,
        }
    }
}

/// Every vector of one embedding space, as of one revision of its keys.
pub struct LoadedVectors {
    pub space: Space,
    /// The sum of the keys' revisions in the snapshot that supplied the rows.
    pub revision: i64,
    /// Values in each stored vector; 0 while the set is empty.
    pub dims: usize,
    pub(super) records: Records,
    /// The newest record of each map key.
    newest: HashMap<u64, u32>,
    /// For each record the one before it whose text shares its map key, or
    /// `u32::MAX`.
    earlier: Vec<u32>,
    /// Dropped when the set's memory has been freed: the last field.
    pub on_free: Option<Box<dyn std::any::Any + Send + Sync>>,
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
    /// The set of the first `count` of `records`, which begin with those of
    /// `base`. Refused when records are missing or not in row order.
    pub(super) fn new(
        space: &Space,
        revision: i64,
        dims: usize,
        records: Records,
        count: usize,
        base: Option<&Self>,
    ) -> Result<Self> {
        let unreadable = || StoreError::stored_data("the vector records are not whole");
        let (newest, earlier) = base
            .map(|base| (base.newest.clone(), base.earlier.clone()))
            .unwrap_or_default();
        let mut set = Self {
            space: space.clone(),
            revision,
            dims,
            records,
            newest,
            earlier,
            on_free: None,
        };
        count
            .checked_mul(record_bytes(dims))
            .filter(|bytes| *bytes <= set.records.bytes().len())
            .ok_or_else(unreadable)?;
        for number in set.vectors()..count {
            let last = set.through();
            let record = set.record(number);
            if record.id <= last {
                return Err(unreadable());
            }
            let key = map_key(record.hash);
            // The largest index marks the end of a collision chain.
            let Ok(number) = u32::try_from(number) else {
                return Err(unreadable());
            };
            if number == u32::MAX {
                return Err(unreadable());
            }
            set.earlier
                .push(set.newest.insert(key, number).unwrap_or(u32::MAX));
        }
        Ok(set)
    }

    pub fn vectors(&self) -> usize {
        self.earlier.len()
    }

    /// The bytes of this process's memory the set takes, pages of its
    /// search file not counted.
    pub fn memory_bytes(&self) -> usize {
        let records = match &self.records {
            Records::File(..) => 0,
            Records::Memory(bytes) => bytes.capacity(),
        };
        // One control byte beside each entry.
        records
            + self.earlier.capacity() * size_of::<u32>()
            + self.newest.capacity() * (size_of::<(u64, u32)>() + 1)
    }

    /// The `vector` row of the last record, 0 when empty.
    pub(super) fn through(&self) -> i64 {
        self.vectors().checked_sub(1).map_or(0, |at| self.id(at))
    }

    /// The records of rows up to `through`: they come first.
    fn seen(&self, through: i64) -> usize {
        let (mut low, mut high) = (0, self.vectors());
        while low < high {
            let middle = usize::midpoint(low, high);
            if self.id(middle) <= through {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// Whether a snapshot at `revision` whose last row is `through` holds
    /// exactly this set's rows up to there: only appended rows separate the
    /// two, since any other change raises the revision without adding one.
    pub fn answers(&self, revision: i64, through: i64) -> bool {
        self.revision.checked_sub(revision)
            == i64::try_from(self.vectors() - self.seen(through)).ok()
    }

    fn id(&self, record: usize) -> i64 {
        self.record(record).id
    }

    fn record(&self, number: usize) -> Record<'_> {
        const HASH: usize = 9;
        const SCALE: usize = HASH + HASH_BYTES;
        let size = record_bytes(self.dims);
        let bytes = &self.records.bytes()[number * size..][..size];
        let hash_len = usize::from(bytes[8]).min(HASH_BYTES);
        Record {
            id: i64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")),
            hash: &bytes[HASH..HASH + hash_len],
            scale: f32::from_le_bytes(bytes[SCALE..SCALE + 4].try_into().expect("4 bytes")),
            values: &bytes[SCALE + 4..],
        }
    }

    /// The records of `hash`'s text, newest first.
    fn records_of<'a>(&'a self, hash: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
        let link = |record: u32| (record != u32::MAX).then_some(record as usize);
        let newest = self.newest.get(&map_key(hash)).copied();
        std::iter::successors(newest.and_then(link), move |at| link(self.earlier[*at]))
            .filter(move |at| self.record(*at).hash == hash)
    }

    /// The similarity of texts to `query`, a vector of the stored dimension,
    /// scored as a query asks for them: nothing is scored here.
    pub fn similarity(self: &Arc<Self>, query: &[f32]) -> Result<Similarity> {
        self.similarity_through(query, i64::MAX)
    }

    /// As [`Self::similarity`], over the vectors stored up to the row
    /// `through`: what a reader's snapshot holds, or what an earlier page of
    /// the same query ranked over, whatever was stored since.
    pub fn similarity_through(self: &Arc<Self>, query: &[f32], through: i64) -> Result<Similarity> {
        if query.len() != self.dims && self.vectors() > 0 {
            return Err(StoreError::internal(format!(
                "the query vector has {} values; vectors under {} have {}",
                query.len(),
                self.space.name,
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
        let seen = self.seen(through);
        Ok(Similarity {
            loaded: Arc::clone(self),
            query: query.to_vec(),
            leading: leading
                .iter()
                .map(|value| (value / scale).round() as i16)
                .collect(),
            leading_scale: scale,
            scores: (0..seen).map(|_| AtomicU32::new(UNSCORED)).collect(),
            asked: (0..seen).map(|_| AtomicBool::new(false)).collect(),
            exact: Mutex::default(),
            vectors_scored: AtomicUsize::new(0),
            rescored: AtomicBool::new(false),
            ranked: Mutex::default(),
            driven_from: AtomicUsize::new(0),
            through: seen.checked_sub(1).map_or(0, |at| self.id(at)),
        })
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
    /// The score of each record it sees as f32 bits, [`UNSCORED`] until
    /// computed.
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
            &self.loaded.space.name,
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
            loaded: Arc::new(LoadedVectors {
                space: Space::default(),
                revision: 0,
                dims: 0,
                records: Records::Memory(Vec::new()),
                newest: HashMap::new(),
                earlier: Vec::new(),
                on_free: None,
            }),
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

    /// The records this ranks by: those of rows up to `through`.
    fn records(&self) -> usize {
        self.scores.len()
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
        let records = self.records();
        let next = AtomicUsize::new(0);
        let score_block = || -> bool {
            let start = next.fetch_add(SCORED_BETWEEN_CHECKS, Ordering::Relaxed);
            let mut first = 0;
            for record in start..(start + SCORED_BETWEEN_CHECKS).min(records) {
                if self.scores[record].load(Ordering::Relaxed) == UNSCORED {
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
            .filter(|record| *record < self.records())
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
            .any(|record| record < self.records())
    }

    /// Compact records scored so far.
    pub fn vectors_scored(&self) -> usize {
        self.vectors_scored.load(Ordering::Relaxed)
    }

    /// Re-scores the best [`RESCORED`] texts scored so far from their
    /// stored f32 vectors in `store`, once.
    pub fn rescore(&self, store: &Vectors) -> Result<()> {
        if self.is_rescored() || self.records() == 0 {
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
        let stored = store.stored(&self.loaded.space.keys, texts, self.through)?;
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
            ranked.order = (0..self.records())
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
        if similarity.records() == 0 || similarity.is_rescored() {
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
        if similarity.records() == 0 {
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
