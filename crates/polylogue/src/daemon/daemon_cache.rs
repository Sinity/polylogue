//! DaemonCache state: what the daemon keeps between requests so common answers
//! come without reloading or recomputing.
//!
//! - **Vectors**: the set `similar:` ranks by, one at a time. It follows the
//!   newest snapshot that asked for it, and older snapshots read the part of
//!   it they hold. One request loads or extends it while others that need it
//!   wait. After a change that was no append, older snapshots need a set of
//!   their own: one such set exists at a time, shared by the requests of its
//!   revision and freed with the last of them.
//! - **Query vectors**: the vector for each recent `similar:` text, so a
//!   repeated or paged query neither reads nor waits again and ranks by the
//!   same values. A text's vector is the one stored in `vectors.db` when
//!   there is one; otherwise, with model calls on, the provider's answer,
//!   which is stored, so no text is paid for twice. Concurrent reads of one
//!   text share one lookup and one provider call: one provider call per
//!   query text is in flight.
//!
//! SQL reads and quantization do not hold the vector cache mutex.

use crate::embeddings::Provider;
use polylogue_model::LockExt as _;
use polylogue_store::Reader;
use polylogue_store::vectors::{LoadedVectors, SearchFile, Similarity, Space};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Keep repeated `similar:` searches warm while bounding retained vector memory.
const QUERY_VECTORS: usize = 256;

/// The most recently used entries, by key, at most `capacity`.
struct RecentlyUsed<V> {
    capacity: usize,
    entries: VecDeque<(String, V)>,
}

impl<V: Clone> RecentlyUsed<V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<V> {
        let at = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(at)?;
        let value = entry.1.clone();
        self.entries.push_back(entry);
        Some(value)
    }

    fn put(&mut self, key: String, value: V) {
        self.entries.retain(|(k, _)| k != &key);
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, value));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Work counters since the daemon started, for `status`: vector loads and
/// reused query vectors.
#[derive(Default)]
struct Counts {
    vector_loads: AtomicU64,
    query_vectors_reused: AtomicU64,
}

/// Loaded vectors, and whether a request has its turn at them.
#[derive(Default)]
struct VectorSlot<S> {
    set: S,
    taken: bool,
}

/// A request's turn at a slot. It ends when this is dropped, however the
/// load ended, and wakes the requests waiting.
struct Turn<S>(Arc<Awaited<VectorSlot<S>>>);

impl<S> Drop for Turn<S> {
    fn drop(&mut self) {
        self.0.value.locked().taken = false;
        self.0.changed.notify_all();
    }
}

/// The space and revision of the older snapshots' set, and the set while a
/// request uses it.
type OlderVectors = ((String, i64), std::sync::Weak<LoadedVectors>);

struct QueryVectors {
    recent: RecentlyUsed<Arc<Vec<f32>>>,
    loading: std::collections::HashMap<String, Arc<SharedLoad<Vec<f32>>>>,
}

/// A provider call shared by requests for the same key.
type SharedLoad<T> = Awaited<Option<Result<Arc<T>, String>>>;

/// A value requests wait for.
#[derive(Default)]
struct Awaited<T> {
    value: Mutex<T>,
    changed: std::sync::Condvar,
}

/// The daemon's warm answers: loaded similarity vectors, query vectors and
/// in-flight provider calls.
pub struct DaemonCache {
    clock: polylogue_model::WallClock,
    archive: polylogue_store::Archive,
    /// The held set. Whoever has the turn alone uses its search file.
    vectors: Arc<Awaited<VectorSlot<Option<Arc<LoadedVectors>>>>>,
    /// The set of snapshots older than a change that was no append. Its turn
    /// lasts as long as the set, so no second one is loaded beside it.
    older: Arc<Awaited<VectorSlot<OlderVectors>>>,
    query_vectors: Mutex<QueryVectors>,
    counts: Counts,
    resident: Mutex<polylogue_store::ResidentView>,
    /// Embedding requests admitted and not yet recorded.
    spending: crate::embeddings::Spending,
    /// What the background fill last reported, for `status`.
    embedding: Mutex<Option<crate::protocol::status::EmbeddingFill>>,
}

/// The cache lock guards only pointer swaps, never SQL or quantization, so
/// a plain lock is held for microseconds.
fn cache_lock<T>(lock: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, String> {
    lock.lock()
        .map_err(|error| format!("read cache poisoned: {error}"))
}

impl DaemonCache {
    pub fn new(archive: &polylogue_store::Archive, clock: polylogue_model::WallClock) -> Self {
        let origins = polylogue_sources::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect::<Vec<_>>();
        polylogue_store::selection::shipped_bindings(&origins)
            .expect("shipped query declarations prepare");
        Self {
            archive: archive.clone(),
            clock,
            vectors: Arc::default(),
            older: Arc::default(),
            spending: Default::default(),
            embedding: Mutex::default(),
            query_vectors: Mutex::new(QueryVectors {
                recent: RecentlyUsed::new(QUERY_VECTORS),
                loading: Default::default(),
            }),
            counts: Counts::default(),
            resident: Mutex::default(),
        }
    }

    /// The loaded vectors of the space `similar:` ranks by, and the last
    /// row of the reader's snapshot, which limits what it reads of them.
    /// `None`: no vectors for this provider.
    pub fn vectors(
        &self,
        reader: &Reader<'_>,
        provider: &Provider,
    ) -> Result<Option<(Arc<LoadedVectors>, i64)>, String> {
        let space = reader
            .vectors()
            .and_then(|store| provider.space(&store))
            .map_err(|e| e.to_string())?;
        space
            .map(|space| self.vectors_of(reader, &space))
            .transpose()
    }

    /// The held set when it answers the reader's snapshot. Otherwise a newer
    /// snapshot brings the set, or the search file, to its own revision, and
    /// an older one reads the older snapshots' set.
    fn vectors_of(
        &self,
        reader: &Reader<'_>,
        space: &Space,
    ) -> Result<(Arc<LoadedVectors>, i64), String> {
        let text = |error: polylogue_store::StoreError| error.to_string();
        reader.check().map_err(text)?;
        let (revision, through) = reader
            .vectors()
            .and_then(|store| Ok((store.revision(space)?, store.last_row()?)))
            .map_err(text)?;
        let base = self.vectors.when(|held| {
            let set = held.set.clone().filter(|set| set.space.name == space.name);
            if set
                .as_ref()
                .is_none_or(|set| set.revision <= revision && !set.answers(revision, through))
            {
                if held.taken {
                    return None;
                }
                held.taken = true;
            }
            Some(set)
        })?;
        if let Some(set) = &base {
            if set.answers(revision, through) {
                return Ok((Arc::clone(set), through));
            }
            if set.revision > revision {
                return Ok((self.older_vectors(reader, space, revision)?, through));
            }
        }
        let _turn: Turn<Option<Arc<LoadedVectors>>> = Turn(Arc::clone(&self.vectors));
        if base.is_none() {
            self.counts.vector_loads.fetch_add(1, Ordering::Relaxed);
        }
        let set = reader
            .vectors()
            .and_then(|store| {
                SearchFile::of(&self.archive, &store.archive_id()?, space).bring(&store, base)
            })
            .map_err(text)?;
        // A stopped daemon keeps nothing it loaded.
        reader.check().map_err(text)?;
        cache_lock(&self.vectors.value)?.set = Some(Arc::clone(&set));
        Ok((set, through))
    }

    /// The set of the older snapshots at `revision`, in a private
    /// mapping: the one other requests of that revision use, or this
    /// reader's own once no request uses another.
    fn older_vectors(
        &self,
        reader: &Reader<'_>,
        space: &Space,
        revision: i64,
    ) -> Result<Arc<LoadedVectors>, String> {
        let wanted = (space.name.clone(), revision);
        let shared = self.older.when(|older| {
            // Upgraded only to be returned: freeing a set takes this lock,
            // so its last use must not end here.
            if older.set.0 == wanted
                && let Some(set) = older.set.1.upgrade()
            {
                return Some(Some(set));
            }
            (!std::mem::replace(&mut older.taken, true)).then_some(None)
        })?;
        if let Some(set) = shared {
            return Ok(set);
        }
        let turn = Turn(Arc::clone(&self.older));
        self.counts.vector_loads.fetch_add(1, Ordering::Relaxed);
        let mut set = reader
            .vectors()
            .and_then(|store| store.load(space))
            .map_err(|error| error.to_string())?;
        set.on_free = Some(Box::new(turn));
        let set = Arc::new(set);
        cache_lock(&self.older.value)?.set = (wanted, Arc::downgrade(&set));
        self.older.changed.notify_all();
        Ok(set)
    }

    /// Texts' similarity to `text`, for `similar:`, scored as the query
    /// asks for them.
    pub fn similarity(
        &self,
        reader: &Reader<'_>,
        provider: &Provider,
        text: &str,
    ) -> polylogue_store::Result<Arc<Similarity>> {
        use polylogue_model::Reason;
        let loaded = self.vectors(reader, provider);
        reader.check()?;
        let loaded = loaded.map_err(|problem| Reason::EmbeddingStore { problem })?;
        let Some((loaded, through)) = loaded else {
            return Err(Reason::NoVectors {
                model: provider.model.clone(),
            }
            .into());
        };
        if let Some(seed) = polylogue_query::selection::stored_seed(text) {
            return loaded.similar_to_item(reader, &seed, through).map(Arc::new);
        }
        let query = self.query_vector(provider, text);
        reader.check()?;
        let query = query.map_err(|problem| {
            if problem == crate::embeddings::CALLS_OFF {
                Reason::EmbeddingCallsOff {}
            } else if let Some(problem) = problem.strip_prefix(crate::embeddings::PAUSED) {
                Reason::EmbeddingLimit {
                    problem: problem.into(),
                }
            } else {
                Reason::EmbeddingProvider { problem }
            }
        })?;
        loaded.similarity_through(&query, through).map(Arc::new)
    }

    /// The vector for `text`: kept from an earlier read, taken from a
    /// lookup or call another read has in flight, read from the stored
    /// query vectors, or, with model calls on, asked for and stored. It is
    /// asked for before the request takes a reader, so neither the call nor
    /// a wait for another read's call holds one.
    pub(crate) fn query_vector(
        &self,
        provider: &Provider,
        text: &str,
    ) -> Result<Arc<Vec<f32>>, String> {
        let text = &crate::embeddings::query_text(text);
        // A query vector depends on the provider's space and the text only.
        let key = &format!("{}\0{text}", provider.key_beginnings().join("\0"));
        // Check recent results and register a load under the same lock. A
        // completed load cannot leave a reader acting on an earlier miss.
        let (flight, leader) = {
            let mut cache = cache_lock(&self.query_vectors)?;
            if let Some(vector) = cache.recent.get(key) {
                self.counts
                    .query_vectors_reused
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(vector);
            }
            match cache.loading.get(key) {
                Some(flight) => (Arc::clone(flight), false),
                None => {
                    let flight = Arc::new(SharedLoad::default());
                    cache.loading.insert(key.to_owned(), Arc::clone(&flight));
                    (flight, true)
                }
            }
        };
        if !leader {
            self.counts
                .query_vectors_reused
                .fetch_add(1, Ordering::Relaxed);
            return flight.when(|answer| answer.clone())?;
        }
        // Waiting reads hear how the call ended, however it ends.
        struct CacheFill<'a> {
            warm: &'a DaemonCache,
            key: &'a str,
            flight: Arc<SharedLoad<Vec<f32>>>,
        }
        impl Drop for CacheFill<'_> {
            fn drop(&mut self) {
                self.flight
                    .value
                    .locked()
                    .get_or_insert_with(|| Err("the provider call did not finish".into()));
                self.warm.query_vectors.locked().loading.remove(self.key);
                self.flight.changed.notify_all();
            }
        }
        let land = CacheFill {
            warm: self,
            key,
            flight,
        };
        let result = self.stored_or_asked(provider, text).map(Arc::new);
        if let Ok(vector) = &result {
            cache_lock(&self.query_vectors)?
                .recent
                .put(key.to_owned(), Arc::clone(vector));
        }
        *cache_lock(&land.flight.value)? = Some(result.clone());
        drop(land);
        result
    }

    /// The stored vector of `text` (NFC), or the provider's answer, stored
    /// under its query key, when model calls are on and the spending limits
    /// admit the request: the configured model first, then the cheapest.
    fn stored_or_asked(&self, provider: &Provider, text: &str) -> Result<Vec<f32>, String> {
        // One page read at most: a lookup by key.
        const CACHE_KIB: i64 = 64;
        let stored = polylogue_store::vectors::Vectors::snapshot(&self.archive, CACHE_KIB)
            .and_then(|store| store.query_vector(&provider.key_beginnings(), text))
            .map_err(|e| e.to_string())?;
        if let Some(vector) = stored {
            return Ok(vector);
        }
        if !provider.calls {
            return Err(crate::embeddings::CALLS_OFF.into());
        }
        let store = polylogue_store::vectors::Vectors::writer(&self.archive, CACHE_KIB)
            .map_err(|e| e.to_string())?;
        // A query text takes the route of a text of one chunk: free tokens
        // of either model before a paid one.
        let mut paused = String::new();
        for (model, tokens) in provider.routes(false) {
            let model = &provider.models[model];
            let bought = self.spending.buy(
                &store,
                provider,
                model,
                tokens,
                std::slice::from_ref(&text.to_owned()),
                true,
                &self.clock,
            );
            let mut bought = match bought {
                Ok(bought) => bought,
                Err(crate::embeddings::EmbedError::Paused(reason)) => {
                    paused = reason;
                    continue;
                }
                Err(error) => return Err(error.to_string()),
            };
            let vector = bought.vectors.remove(0);
            // A failed store keeps the ranking: the vector is kept in memory
            // and asked for again only after the daemon restarts. What it
            // cost is counted all the same.
            if let Err(error) = store.put_bought_query_vector(
                &provider.query_key(&model.name, vector.len()),
                text,
                &vector,
                bought.call.as_ref(),
                &self.clock,
            ) {
                polylogue_store::log!(error, "storing a query vector: {error}");
                bought.count(&store, &self.clock);
            }
            return Ok(vector);
        }
        Err(format!("{}{paused}", crate::embeddings::PAUSED))
    }

    /// Drops everything; the next requests rebuild what they use.
    pub fn clear(&self) {
        self.vectors.value.locked().set = None;
        if let Ok(mut q) = self.query_vectors.lock() {
            q.recent.clear();
        }
    }

    pub fn summary(&self) -> crate::protocol::status::CacheSummary {
        use crate::protocol::status::{CacheSummary, Vectors};
        // The view is copied out, so its lock is not held while the set's
        // own locks are taken.
        let resident = self.resident.locked().clone();
        let held = self.vectors.value.locked().set.clone();
        let vectors = held.map(|loaded| Vectors {
            key: loaded.space.name.clone(),
            vectors: loaded.vectors(),
            memory_bytes: loaded.memory_bytes() as u64,
        });
        CacheSummary {
            vectors,
            vector_loads: self.counts.vector_loads.load(Ordering::Relaxed),
            query_vectors_reused: self.counts.query_vectors_reused.load(Ordering::Relaxed),
            resident: resident.summary(),
        }
    }

    /// What admits and counts every request to a paid embedding provider.
    pub(crate) fn spending(&self) -> &crate::embeddings::Spending {
        &self.spending
    }

    /// Keeps what the fill reports; true when it differs from before.
    pub(crate) fn set_embedding(
        &self,
        status: Option<crate::protocol::status::EmbeddingFill>,
    ) -> bool {
        let mut held = self.embedding.locked();
        let changed = *held != status;
        *held = status;
        changed
    }

    /// What the background embedding fill last reported.
    pub(crate) fn embedding(&self) -> Option<crate::protocol::status::EmbeddingFill> {
        self.embedding.locked().clone()
    }

    /// The resident set the last preparation filled, for `status`.
    pub(crate) fn set_resident(&self, view: polylogue_store::ResidentView) {
        *self.resident.locked() = view;
    }
}

impl<T: Send + 'static> Awaited<T> {
    /// What `take` gets from the value once it gets something, which another
    /// request makes possible; the read's deadline bounds the wait and its
    /// cancellation wakes it.
    fn when<R>(self: &Arc<Self>, take: impl Fn(&mut T) -> Option<R>) -> Result<R, String> {
        use polylogue_store::read::limit::ReadLimit;
        let mut value = cache_lock(&self.value)?;
        if let Some(taken) = take(&mut value) {
            return Ok(taken);
        }
        drop(value);
        ReadLimit::set_stage("vector wait");
        let limit = ReadLimit::current();
        let _wake: Option<polylogue_store::cancellation::CancellationWake> =
            limit.as_ref().map(|limit| {
                let awaited = Arc::clone(self);
                limit.cancellation.on_cancel(move || {
                    // The waiter reports poison. Cancellation still needs to wake it.
                    let held = awaited.value.locked();
                    awaited.changed.notify_all();
                    drop(held);
                })
            });
        let poisoned = |error: &dyn std::fmt::Display| format!("read cache poisoned: {error}");
        let mut value = cache_lock(&self.value)?;
        loop {
            if let Some(limit) = &limit {
                limit.check().map_err(|error| error.to_string())?;
            }
            if let Some(taken) = take(&mut value) {
                return Ok(taken);
            }
            value = match limit.as_ref().and_then(ReadLimit::remaining) {
                Some(left) => {
                    self.changed
                        .wait_timeout(value, left)
                        .map_err(|error| poisoned(&error))?
                        .0
                }
                None => self.changed.wait(value).map_err(|error| poisoned(&error))?,
            };
        }
    }
}

#[cfg(test)]
mod tests;
