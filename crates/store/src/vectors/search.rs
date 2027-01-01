//! Both plans rank by the same full dot product. The best-text plan
//! visits texts in descending order of an upper bound on that score.
//!
//! The records are the bytes of the space's search file, mapped, so the
//! kernel can drop and read them again; this process's own memory holds the
//! map from text to records. A set may hold rows stored after a reader's
//! snapshot: every ranking names the last row it sees.

use super::{Space, bounds, records};
use crate::read::Reader;
use crate::{Result, StoreError};
use polylogue_model::LockExt;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Where a set's records are.
pub(super) enum Records {
    /// In the space's search file, after `0` bytes of header.
    File(usize, memmap2::Mmap),
    /// An unnamed scratch file, never appended to by a later snapshot.
    Temporary(memmap2::Mmap),
    /// An empty set or a synthetic test.
    Memory(Vec<u8>),
}

impl Records {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::File(header, map) => &map[*header..],
            Self::Temporary(map) => map,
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
        records::length(count, dims)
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
            Records::File(..) | Records::Temporary(_) => 0,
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

    fn record(&self, number: usize) -> records::Record<'_> {
        records::read(self.records.bytes(), number, self.dims)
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
        let seen = self.seen(through);
        Ok(Similarity {
            source: Candidates::Mapped(Arc::clone(self)),
            query: query.to_vec(),
            seed: None,
            compact: bounds::query(query),
            seen,
            scores: (0..seen.div_ceil(SCORE_PAGE))
                .map(|_| OnceLock::new())
                .collect(),
            vectors_scored: AtomicUsize::new(0),
            ranked: Mutex::default(),
            driven_from: AtomicUsize::new(0),
            through: seen.checked_sub(1).map_or(0, |at| self.id(at)),
        })
    }
}

/// Initial batch of distinct texts for a page. This only controls SQL work.
const BATCH: usize = 200;

/// A record no query has scored: a NaN no dot product gives.
const UNSCORED: u32 = u32::MAX;

// A scoped query may touch only a few of millions of records. Allocate
// their scores in 4 KiB pages, shared across exact and best-text visits.
const SCORE_PAGE: usize = 512;

struct Score {
    exact: AtomicU32,
    upper: AtomicU32,
}

enum Candidates {
    Mapped(Arc<LoadedVectors>),
    Selected {
        space: Space,
        keys: String,
        item: polylogue_model::Reference,
    },
    Unknown,
}

/// Texts' similarities to one query, looked up by text hash while a query
/// runs (`pl_similarity`, [`Reader::with_similarity`]). Only exact scores
/// reach SQL. Upper bounds decide which texts to visit first.
pub struct Similarity {
    source: Candidates,
    query: Vec<f32>,
    seed: Option<polylogue_model::Reference>,
    compact: bounds::Quantized<i16>,
    seen: usize,
    scores: Vec<OnceLock<Box<[Score]>>>,
    vectors_scored: AtomicUsize,
    /// Texts best first by their upper bound, as far as a page has
    /// needed them.
    ranked: Mutex<Ranked>,
    /// Initial number of candidate texts, zero until the page is prepared.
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

/// Every record's upper bound and number, ordered best first up to
/// `sorted`, and the distinct texts of that ordered part with their best
/// chunk's upper bound.
#[derive(Default)]
struct Ranked {
    scored: bool,
    order: Vec<(f32, usize)>,
    sorted: usize,
    texts: Vec<(Box<[u8]>, f32)>,
    seen: std::collections::HashSet<Box<[u8]>>,
}

/// The best texts by upper bound: each text's hash and bound, best
/// first, and the bound of the next best text, `None` when every text is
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
const SCORED_BETWEEN_CHECKS: usize = 16_384;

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
            match &self.source {
                Candidates::Mapped(set) => &set.space.name,
                Candidates::Selected { space, .. } => &space.name,
                Candidates::Unknown => "",
            },
            self.through,
            self.query.len(),
            query.finalize(),
        )
    }

    /// What a continuation of this ranking is pinned to: the newest stored
    /// vector row it ranks by. Row numbers are never reused, so the pin
    /// names the same vectors after a restart.
    pub fn pin(&self) -> String {
        // A numeric-only pin used mixed prefix and full scores. Its page
        // boundary cannot continue in full-score order after an upgrade.
        format!("f32:{}", self.through)
    }

    /// This ranking over the vectors `pin` names, as the page that recorded
    /// it ranked; `None` when `pin` is not one.
    pub fn pinned(&self, reader: &Reader<'_>, pin: &str) -> Result<Option<Self>> {
        let Some(through) = pin.strip_prefix("f32:").and_then(|n| n.parse::<i64>().ok()) else {
            return Ok(None);
        };
        // Row IDs are never reused, so a pin above every loaded row names
        // vectors this store never held (a store restored from an older
        // copy, which reuses them).
        if through < 0 || through > self.through {
            return Ok(None);
        }
        // A later fill can add chunks to the seed itself. Pin both sides
        // of the dot product before comparing against the cursor's score.
        match &self.source {
            Candidates::Unknown => Ok(Some(Self::unknown())),
            Candidates::Selected { space, item, .. } => space
                .stored_seed(reader, item, through)?
                .selected()
                .map(Some),
            Candidates::Mapped(loaded) => match &self.seed {
                Some(seed) => loaded
                    .space
                    .stored_seed(reader, seed, through)?
                    .rank(loaded)
                    .map(Some),
                None => loaded.similarity_through(&self.query, through).map(Some),
            },
        }
    }

    /// No text's similarity is known: a `similar:` ranking whose query
    /// vector could not be had keeps every row, unranked.
    pub fn unknown() -> Self {
        Self {
            source: Candidates::Unknown,
            query: Vec::new(),
            seed: None,
            compact: bounds::query(&[]),
            seen: 0,
            scores: Vec::new(),
            vectors_scored: AtomicUsize::new(0),
            ranked: Mutex::default(),
            driven_from: AtomicUsize::new(0),
            through: 0,
        }
    }

    /// The records this ranks by: those of rows up to `through`.
    fn records(&self) -> usize {
        self.seen
    }

    fn slot(&self, record: usize) -> &Score {
        let page = record / SCORE_PAGE;
        let scores = self.scores[page].get_or_init(|| {
            let count = SCORE_PAGE.min(self.seen - page * SCORE_PAGE);
            (0..count)
                .map(|_| Score {
                    exact: AtomicU32::new(UNSCORED),
                    upper: AtomicU32::new(UNSCORED),
                })
                .collect()
        });
        &scores[record % SCORE_PAGE]
    }

    #[cfg(test)]
    pub(super) fn allocated_scores(&self) -> usize {
        self.scores
            .iter()
            .filter_map(OnceLock::get)
            .map(|p| p.len())
            .sum()
    }

    fn score(&self, loaded: &LoadedVectors, store: &super::Vectors, record: usize) -> Result<f32> {
        let slot = self.slot(record);
        let known = slot.exact.load(Ordering::Relaxed);
        if known != UNSCORED {
            return Ok(f32::from_bits(known));
        }
        if slot.upper.load(Ordering::Relaxed) == UNSCORED {
            self.vectors_scored.fetch_add(1, Ordering::Relaxed);
        }
        let stored = loaded.record(record);
        let bytes: Vec<u8> = store
            .conn
            .prepare_cached("SELECT vector FROM vectors.vector WHERE id = ?1 AND text_hash = ?2")?
            .query_row(rusqlite::params![stored.id, stored.hash], |row| row.get(0))?;
        let score = self.dot(&bytes)?;
        slot.exact.store(score.to_bits(), Ordering::Relaxed);
        Ok(score)
    }

    fn bound(&self, loaded: &LoadedVectors, record: usize) -> f32 {
        if loaded.dims > bounds::MAX_DIMS {
            f32::INFINITY
        } else {
            self.compact.upper(loaded.record(record).bound)
        }
    }

    /// Scores every record this ranking reads, on [`SCORING_THREADS`]
    /// threads, this one among them. It calls `check` between its blocks of
    /// records, and the others stop with it.
    fn score_all(&self, loaded: &LoadedVectors, check: &dyn Fn() -> Result<()>) -> Result<()> {
        let records = self.records();
        let next = AtomicUsize::new(0);
        let score_block = || -> bool {
            let start = next.fetch_add(SCORED_BETWEEN_CHECKS, Ordering::Relaxed);
            let mut first = 0;
            for record in start..(start + SCORED_BETWEEN_CHECKS).min(records) {
                let slot = self.slot(record);
                if slot.upper.load(Ordering::Relaxed) == UNSCORED {
                    slot.upper
                        .store(self.bound(loaded, record).to_bits(), Ordering::Relaxed);
                    if slot.exact.load(Ordering::Relaxed) == UNSCORED {
                        first += 1;
                    }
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

    fn dot(&self, bytes: &[u8]) -> Result<f32> {
        if bytes.len() != self.query.len() * 4 {
            return Err(StoreError::stored_data(
                "stored vector has the wrong length",
            ));
        }
        let score: f32 = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&self.query)
            .map(|(bytes, q)| f32::from_le_bytes(*bytes) * q)
            .sum();
        Ok(score)
    }

    /// The best similarity of a text's chunks.
    pub fn of(&self, store: &super::Vectors, hash: &[u8]) -> Result<Option<f32>> {
        let mut best: Option<f32> = None;
        let mut include = |score: f32| best = Some(best.map_or(score, |prior| prior.max(score)));
        match &self.source {
            Candidates::Unknown => (),
            Candidates::Mapped(loaded) => {
                for record in loaded
                    .records_of(hash)
                    .filter(|record| *record < self.records())
                {
                    include(self.score(loaded, store, record)?);
                }
            }
            Candidates::Selected { keys, .. } => {
                let mut statement = store.conn.prepare_cached(
                    "SELECT vector FROM vectors.vector WHERE text_hash=?1
                     AND embedding_key IN (SELECT value FROM json_each(?2)) AND id<=?3",
                )?;
                let mut rows = statement.query(rusqlite::params![hash, keys, self.through])?;
                while let Some(row) = rows.next()? {
                    include(self.dot(&row.get::<_, Vec<u8>>(0)?)?);
                    self.vectors_scored.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Ok(best)
    }

    /// Whether the text has a vector this ranking reads, without scoring.
    pub fn has_vector(&self, store: &super::Vectors, hash: &[u8]) -> Result<bool> {
        match &self.source {
            Candidates::Unknown => Ok(false),
            Candidates::Mapped(loaded) => Ok(loaded
                .records_of(hash)
                .any(|record| record < self.records())),
            Candidates::Selected { keys, .. } => Ok(store
                .conn
                .prepare_cached(
                    "SELECT 1 FROM vectors.vector WHERE text_hash=?1
                 AND embedding_key IN (SELECT value FROM json_each(?2)) AND id<=?3 LIMIT 1",
                )?
                .exists(rusqlite::params![hash, keys, self.through])?),
        }
    }

    /// Records evaluated so far, by bound or full score.
    pub fn vectors_scored(&self) -> usize {
        self.vectors_scored.load(Ordering::Relaxed)
    }

    /// The `n` best texts of every loaded vector by upper bound, best
    /// first, and the upper bound of the next best text. Every record is
    /// scored once, the first time ([`Self::score_all`]), calling `check`
    /// so that a read past its deadline stops; only as much of the order
    /// as asked for is sorted.
    pub fn best_texts(&self, n: usize, check: &dyn Fn() -> Result<()>) -> Result<BestTexts> {
        let Candidates::Mapped(loaded) = &self.source else {
            return Ok(BestTexts {
                texts: Vec::new(),
                next: None,
            });
        };
        let mut ranked = self.ranked.locked();
        if !ranked.scored {
            self.score_all(loaded, check)?;
            ranked.order = (0..self.records())
                .map(|record| {
                    (
                        f32::from_bits(self.slot(record).upper.load(Ordering::Relaxed)),
                        record,
                    )
                })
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
                let hash = loaded.record(*record).hash;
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

    /// How many texts have an upper bound of at least `score`: where a
    /// continuation's rows begin among the best texts.
    pub fn texts_scoring_at_least(
        &self,
        score: f32,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<usize> {
        let mut n = BATCH;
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

    /// Start a page from a batch of selected texts by upper bound. When
    /// selected texts are sparse, scoring the selection directly is cheaper.
    pub(crate) fn prepare_best_texts(
        &self,
        similarity: &Arc<Similarity>,
        selected_texts: &str,
        params: &[crate::SqlValue],
    ) -> Result<()> {
        if similarity.records() == 0 || similarity.driven_from().is_some() {
            return Ok(());
        }
        let check = || self.check();
        let mut ids = TextIds::default();
        let mut n = BATCH * 4;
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
            if places.len() >= BATCH || best.next.is_none() {
                let from = places.get(BATCH - 1).map_or(n, |place| place + 1);
                similarity.driven_from.store(from.max(1), Ordering::Release);
                return Ok(());
            }
            if places.len().saturating_mul(SPARSE) < n {
                return Ok(());
            }
            n = n.saturating_mul(2);
        }
    }

    /// Runs `f` with `pl_similarity(text_hash)` answering from
    /// `similarity`, on this thread, where the reader's queries run; a
    /// query that ranks by none has none.
    pub fn with_similarity<T, E: From<StoreError>>(
        &self,
        similarity: Option<Arc<Similarity>>,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        match similarity {
            Some(similarity) => {
                if !matches!(similarity.source, Candidates::Unknown) {
                    drop(self.vectors()?);
                }
                crate::sql_functions::with_similarity(similarity, self.vectors.clone(), f)
            }
            None => f(),
        }
    }
}

/// A stored seed resolved before a request needs the search file.
pub struct StoredSeed<'a> {
    space: &'a Space,
    item: &'a polylogue_model::Reference,
    through: i64,
    query: Vec<f32>,
}

impl StoredSeed<'_> {
    /// A small selection already has its candidate texts. Look up their
    /// chunks through the archive's text index instead of mapping all bounds.
    pub fn selected(self) -> Result<Similarity> {
        Ok(Similarity {
            source: Candidates::Selected {
                space: self.space.clone(),
                keys: self.space.keys_json()?,
                item: self.item.clone(),
            },
            query: self.query,
            through: self.through,
            ..Similarity::unknown()
        })
    }

    pub fn rank(self, loaded: &Arc<LoadedVectors>) -> Result<Similarity> {
        if &loaded.space != self.space {
            return Err(StoreError::internal(
                "the seed and candidates use different spaces",
            ));
        }
        let mut ranking = loaded.similarity_through(&self.query, self.through)?;
        ranking.seed = Some(self.item.clone());
        ranking.through = self.through;
        Ok(ranking)
    }
}

impl Space {
    /// Normalize the sum of distinct text chunks in the same order as the
    /// search file (hash ascending, newest chunk first). An unavailable
    /// seed must not require loading unrelated vectors.
    pub fn stored_seed<'a>(
        &'a self,
        reader: &Reader<'_>,
        seed: &'a polylogue_model::Reference,
        through: i64,
    ) -> Result<StoredSeed<'a>> {
        use polylogue_model::Reference;
        let conn = reader.conn()?;
        let vectors = reader.vectors()?;
        let mut sum = Vec::<f64>::new();
        let keys = self.keys_json()?;
        let mut components = vectors.conn.prepare_cached(
            "SELECT vector FROM vectors.vector WHERE text_hash=?1
             AND embedding_key IN (SELECT value FROM json_each(?2))
             AND id<=?3 ORDER BY id DESC",
        )?;
        let mut include = |hash: &[u8]| -> Result<()> {
            reader.check()?;
            let mut chunks = components.query(rusqlite::params![hash, keys, through])?;
            while let Some(row) = chunks.next()? {
                let bytes: Vec<u8> = row.get(0)?;
                if sum.is_empty() {
                    sum.resize(bytes.len() / 4, 0.0);
                }
                if bytes.is_empty() || bytes.len() != sum.len() * 4 {
                    return Err(StoreError::stored_data(
                        "stored vector has the wrong length",
                    ));
                }
                for (value, chunk) in sum.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *value += f64::from(f32::from_le_bytes(*chunk));
                }
            }
            Ok(())
        };
        match seed {
            Reference::Annotation(id) => {
                if let Some(serde_json::Value::String(text)) =
                    reader.annotation(id)?.and_then(|a| a.fact.value)
                {
                    include(blake3::hash(text.as_bytes()).as_bytes())?;
                }
            }
            Reference::Message(_) | Reference::Session(_) => {
                let (from, id) = match seed {
                    Reference::Message(id) => (
                        "message m JOIN block b ON b.message_pk=m.pk".to_owned(),
                        id.to_string(),
                    ),
                    // Blocks are indexed by message. Starting at the
                    // session column of block would scan the whole archive.
                    Reference::Session(id) => (
                        format!(
                            "session m CROSS JOIN message part INDEXED BY message_session
                               ON part.session_pk IN ({})
                             CROSS JOIN block b ON b.message_pk=part.pk",
                            crate::query::fields::descendants("m")
                        ),
                        id.to_string(),
                    ),
                    _ => unreachable!(),
                };
                let mut statement = conn.prepare(&format!("SELECT DISTINCT t.hash FROM {from} JOIN text t ON t.id=b.text_id WHERE m.id=?1 ORDER BY t.hash"))?;
                let mut rows = statement.query([id])?;
                while let Some(row) = rows.next()? {
                    include(&row.get::<_, Vec<u8>>(0)?)?;
                }
            }
            _ => return Err(StoreError::invalid("unsupported similarity seed")),
        }
        let norm = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(StoreError::invalid(
                "the seed has no usable stored vector in this embedding space",
            ));
        }
        let query = sum
            .into_iter()
            .map(|v| (v / norm) as f32)
            .collect::<Vec<_>>();
        Ok(StoredSeed {
            space: self,
            item: seed,
            through,
            query,
        })
    }
}
