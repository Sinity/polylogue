//! `archive/vectors.db`, attached as `vectors`: purchased vectors keyed by
//! embedding key and NFC text hash, never destroyed by a reindex, and the
//! record of what was sent to a paid provider (`provider_call`).
//! The texts come from `index.db`'s `text` table; a vector outlives every
//! index instance because the hash, not the row, names its text.
//!
//! A stored vector keeps the key of the model that made it. Search ranks one
//! [`Space`] at a time: the keys of the models a provider documents as one
//! space, at one dimension. It holds every vector of the space in memory in a
//! compact form ([`LoadedVectors`], [`search`]) and scores only the texts a
//! query selects, each by its best chunk, then re-scores the best
//! [`RESCORED`] of them from their stored f32 values ([`Similarity`]). The
//! compact form is also kept in a file beside the index ([`SearchFile`]), so
//! a start does not read every stored value.
//!
//! The daemon keeps loaded vectors by space revision (the sum of
//! `key_revision` over the space's keys, each raised by this writer in each
//! transaction that changes a key's rows) read from the same SQLite snapshot
//! as their rows, and brings them to another revision by reading only
//! appended rows when the revision shows an append-only change
//! ([`Vectors::bring`]), and reloading the snapshot after a replacement.
//! [`writes`] is a coarse process-local invalidation counter for query
//! continuations, not the identity of a loaded snapshot. Query vectors the
//! provider answered are stored too ([`Vectors::query_vector`]), so a query
//! text is paid for once and ranks with model calls off.

use crate::ConnExt as _;
use crate::archive::{Archive, OpenState};
use crate::row::{Rows as _, Statement, row};
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, ToSql, Transaction, TransactionBehavior, params};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};

mod prose;
mod search;
mod search_file;

pub use prose::{ProseCursor, ProseText};
pub(crate) use search::TextIds;
pub use search::{BestTexts, LoadedVectors, RESCORED, SEARCH_DIMS, SPARSE, Similarity};
pub use search_file::SearchFile;

/// Characters per chunk: a text longer than this is embedded in chunks of
/// this many characters of its NFC form, and its best chunk ranks it. Every
/// vector row records it (`vector.chunk_chars`), so a later change leaves
/// earlier chunks meaning what they meant. A restored vector was cut at it
/// too: the predecessor's vectors are of texts no longer than one chunk.
pub const CHUNK_CHARS: usize = 6000;

pub use polylogue_model::bundle::StoredVector;
use polylogue_model::bundle::VectorRecord;

/// What became of one vector given to [`Vectors::restore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorRestoreOutcome {
    /// Its row was written.
    Stored,
    /// No write is needed: the same values are present, or the address
    /// already has a newer purchase.
    Present,
    /// Not written, for the reason given.
    Refused(String),
}

/// One vector to store.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    pub text_hash: Vec<u8>,
    pub chunk: u32,
    /// Unit length; the scan's dot product is the cosine similarity.
    pub values: Vec<f32>,
}

/// The embedding keys one search ranks together: a single key, or the keys
/// of the models a provider documents as sharing a space, at one dimension.
/// Each stored vector keeps the key of the model that made it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Space {
    /// What loaded vectors and counts are identified by.
    pub name: String,
    pub keys: Vec<String>,
}

impl From<&str> for Space {
    /// The space of one embedding key.
    fn from(key: &str) -> Self {
        Self {
            name: key.to_owned(),
            keys: vec![key.to_owned()],
        }
    }
}

impl From<&String> for Space {
    fn from(key: &String) -> Self {
        key.as_str().into()
    }
}

impl From<&Space> for Space {
    fn from(space: &Space) -> Self {
        space.clone()
    }
}

impl Space {
    fn keys_json(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.keys)?)
    }
}

/// One request sent to a paid provider, to record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderCall {
    pub provider: String,
    pub model: String,
    /// A query text; otherwise documents.
    pub query: bool,
    pub inputs: u64,
    /// The provider's count, or the request's upper bound when its answer
    /// was lost (`reported` false).
    pub tokens: u64,
    pub reported: bool,
    /// The model's one-time free allowance in tokens, and its price in
    /// pico-USD per token beyond it, when the request was sent.
    pub free_allowance: u64,
    pub pico_usd_per_token: i128,
}

/// Vectors per embedding key, for `status`.
#[derive(
    Debug, Clone, Default, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct VectorStatus {
    pub keys: Vec<KeyStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeyStatus {
    pub key: String,
    /// The values in each vector under the key; absent while the key holds
    /// no vector, only refused texts.
    pub dims: Option<u32>,
    pub texts: u64,
    pub vectors: u64,
    pub failures: u64,
}

row! {
    struct VectorBytes {
        vector: Vec<u8>,
    }
    statements {
        // The first of the given key beginnings that holds the text wins.
        const QUERY = "SELECT q.vector FROM json_each(?1) beginning JOIN vectors.query_vector q
               ON substr(q.embedding_key, 1, length(beginning.value)) = beginning.value
             WHERE q.text_hash = ?2
             ORDER BY beginning.key, q.embedding_key LIMIT 1";
        const AT_ADDRESS = "SELECT vector FROM vectors.vector WHERE text_hash = ?1 AND embedding_key = ?2 AND chunk = ?3 AND chunk_chars = ?4";
    }
}

row! {
    struct TextVector {
        text_hash: Vec<u8>,
        vector: Vec<u8>,
    }
    statements {
        const OF_TEXTS = "SELECT text_hash, vector FROM vectors.vector WHERE id <= ?1 AND embedding_key IN (SELECT value FROM json_each(?2)) AND text_hash IN (?3)";
    }
}

row! {
    struct TextChunk {
        text_hash: Vec<u8>,
        chunk: u32,
    }
    statements {
        const OF_TEXTS = "SELECT text_hash,chunk FROM vectors.vector WHERE embedding_key IN (SELECT value FROM json_each(?1)) AND chunk_chars=?2 AND text_hash IN (?)";
    }
}

row! {
    struct RefusedText {
        text_hash: Vec<u8>,
    }
    statements {
        const OF_TEXTS = "SELECT text_hash FROM vectors.vector_failure WHERE embedding_key IN (SELECT value FROM json_each(?1)) AND text_hash IN (?)";
    }
}

row! {
    struct TextPurchase { model:String, chunk:i64, dims:i64, vector:Vec<u8>, embedded_at:i64, }
    statements {
        const FOR_TEXT = "SELECT embedding_key AS model,chunk,dims,vector,embedded_at FROM vectors.vector
            WHERE text_hash=?1 AND chunk_chars=?2 ORDER BY embedding_key,chunk";
    }
}

row! {
    struct PurchasedVector {
        id: i64,
        dims: i64,
        vector: Vec<u8>,
        embedded_at: i64,
    }
    statements {
        const AT_ADDRESS = "SELECT id,dims,vector,embedded_at FROM vectors.vector WHERE text_hash = ?1 AND embedding_key = ?2 AND chunk = ?3 AND chunk_chars = ?4";
    }
}

row! {
    struct SpaceVector {
        id: i64,
        text_hash: Vec<u8>,
        dims: i64,
        vector: Vec<u8>,
    }
    statements {
        const AFTER_ID = "SELECT id, text_hash, dims, vector FROM vectors.vector WHERE id > ?2 AND embedding_key IN (SELECT value FROM json_each(?1)) ORDER BY id";
    }
}

row! {
    struct KeyRevision {
        embedding_key: String,
        revision: i64,
    }
    statements {
        const ALL = "SELECT embedding_key, revision FROM vectors.key_revision ORDER BY embedding_key";
    }
}

row! {
    struct ModelCounts {
        embedding_key: String,
        dims: Option<i64>,
        texts: i64,
        vectors: i64,
        failures: i64,
    }
    statements {
        const ALL = "WITH stored AS (
                 SELECT embedding_key, max(dims) AS dims, count(DISTINCT text_hash) AS texts,
                        count(*) AS vectors
                 FROM vectors.vector GROUP BY embedding_key),
               refused AS (SELECT embedding_key, count(*) AS failures
                 FROM vectors.vector_failure GROUP BY embedding_key)
             SELECT key.embedding_key, stored.dims, coalesce(stored.texts, 0) AS texts,
                    coalesce(stored.vectors, 0) AS vectors, coalesce(refused.failures, 0) AS failures
             FROM (SELECT embedding_key FROM stored UNION SELECT embedding_key FROM refused) key
             LEFT JOIN stored ON stored.embedding_key = key.embedding_key
             LEFT JOIN refused ON refused.embedding_key = key.embedding_key
             ORDER BY key.embedding_key";
    }
}

row! {
    /// What one model has been sent: since the archive began, and since the
    /// start of a month.
    #[derive(Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ModelSent {
        pub provider: String,
        pub model: String,
        /// Tokens sent since the archive began.
        pub tokens: i64,
        /// Of those, tokens inside the model's free allowance.
        pub free_tokens: i64,
        /// Requests since the month began, and what they cost in nano-USD.
        pub month_calls: i64,
        pub month_tokens: i64,
        pub month_cost_nusd: i64,
    }
    statements {
        // Stream contributions in primary key order. GROUP BY would sort
        // every call on disk just to produce a handful of model totals.
        const AFTER = "SELECT provider, model, tokens, free_tokens,
                    sent_at >= ?1 AS month_calls,
                    CASE WHEN sent_at >= ?1 THEN tokens ELSE 0 END AS month_tokens,
                    CASE WHEN sent_at >= ?1 THEN cost_nusd ELSE 0 END AS month_cost_nusd
             FROM vectors.provider_call WHERE id > ?2";
    }
}

impl ModelSent {
    fn add(&mut self, row: &Self) -> Result<()> {
        // Keep SQLite SUM's signed overflow check across the prefix boundary.
        let add = |a: i64, b: i64| {
            a.checked_add(b)
                .ok_or_else(|| StoreError::stored_data("provider call total integer overflow"))
        };
        self.tokens = add(self.tokens, row.tokens)?;
        self.free_tokens = add(self.free_tokens, row.free_tokens)?;
        self.month_calls = add(self.month_calls, row.month_calls)?;
        self.month_tokens = add(self.month_tokens, row.month_tokens)?;
        self.month_cost_nusd = add(self.month_cost_nusd, row.month_cost_nusd)?;
        Ok(())
    }
}

/// One committed prefix of the append-only call record, shared by the
/// vector handles of one open archive. Only the totals per model survive.
#[derive(Debug, Default)]
pub(crate) struct ProviderCalls(Mutex<CallTotals>);

#[derive(Debug, Clone, Default)]
struct CallTotals {
    through: i64,
    month_start: i64,
    models: BTreeMap<(String, String), ModelSent>,
}

impl ProviderCalls {
    // Read the end and the suffix in the caller's transaction. A writer
    // counts before inserting its call, so even a rollback leaves this
    // prefix valid. The lifetime allowance is independent of the month.
    fn totals(&self, conn: &Connection, month_start: Option<i64>) -> Result<CallTotals> {
        let through: i64 =
            conn.scalar("SELECT coalesce(max(id), 0) FROM vectors.provider_call", [])?;
        let mut totals = self.0.locked().clone();
        let start = month_start.unwrap_or(totals.month_start);
        if totals.through > through || totals.month_start != start {
            totals = CallTotals {
                month_start: start,
                ..Default::default()
            };
        }
        if totals.through == through {
            return Ok(totals);
        }
        let _flow = conn.each(&ModelSent::AFTER, params![start, totals.through], |row| {
            let key = (row.provider.clone(), row.model.clone());
            if let Some(total) = totals.models.get_mut(&key) {
                total.add(&row)?;
            } else {
                totals.models.insert(key, row);
            }
            Ok(ControlFlow::Continue(()))
        })?;
        totals.through = through;
        let mut held = self.0.locked();
        if held.through <= through {
            *held = totals.clone();
        }
        Ok(totals)
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(
    index: &mut crate::row::Check<'_>,
    embeddings: &mut crate::row::Check<'_>,
) {
    prose::declared_rows(index);
    embeddings.row::<VectorBytes>();
    embeddings.row::<TextVector>();
    embeddings.row::<TextChunk>();
    embeddings.row::<RefusedText>();
    embeddings.row::<PurchasedVector>();
    embeddings.row::<TextPurchase>();
    embeddings.row::<SpaceVector>();
    embeddings.row::<KeyRevision>();
    embeddings.row::<ModelCounts>();
    embeddings.row::<ModelSent>();
}

/// The embeddings database. One process writes it (the daemon's embedding
/// fill); each reader owns its optional connection.
pub struct Vectors {
    conn: Connection,
    owner: Arc<OpenState>,
    writable: bool,
}

impl Vectors {
    pub(crate) fn for_reader(
        archive: &Archive,
        cache_kib: i64,
        writable: bool,
        limit: Option<&crate::read::limit::ReadLimit>,
    ) -> Result<Self> {
        archive.stop().check()?;
        let owner = Arc::clone(&archive.state);
        let _lease = writable.then(|| owner.write_lease()).transpose()?;
        // Main is `:memory:` and the file is attached as `vectors`, as on
        // every connection that names an archive table.
        let conn = Connection::open_with_flags(
            ":memory:",
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE
                | rusqlite::OpenFlags::SQLITE_OPEN_CREATE
                | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX
                | rusqlite::OpenFlags::SQLITE_OPEN_URI,
        )?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        let paths = &archive.paths;
        if writable {
            crate::activity::trace_statements(&conn, crate::activity::Connection::Writer);
            // Vectors are paid for; each committed batch must survive a power
            // loss, not only a process crash (the attach syncs every commit).
            // One sync per batch costs little next to the provider call that
            // produced it.
            crate::source::attach_writable(&conn, paths, crate::source::ArchiveSchema::Vectors)?;
        } else {
            crate::activity::trace_statements(&conn, crate::activity::Connection::Reader);
            crate::source::attach(&conn, paths, &[crate::source::ArchiveSchema::Vectors])?;
            if let Some(limit) = limit {
                limit.install(&conn)?;
            }
        }
        conn.pragma_update(Some("vectors"), "cache_size", -cache_kib)?;
        conn.pragma_update(Some("vectors"), "mmap_size", 0)?;
        let vectors = Self {
            conn,
            owner,
            writable,
        };
        if !writable {
            vectors.conn.execute_batch("BEGIN")?;
            // A deferred transaction takes its cut at the first read of the
            // attached database. Pin it before this archive owner can retire.
            vectors.archive_id()?;
            archive.stop().check()?;
        }
        Ok(vectors)
    }

    fn write<T>(&self, apply: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        if !self.writable {
            return Err(StoreError::invalid("a vector snapshot cannot write"));
        }
        let _lease = self.owner.write_lease()?;
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let result = apply(&tx)?;
        tx.commit()?;
        Ok(result)
    }

    /// A read-only handle on its own snapshot of the embeddings database,
    /// for query-vector lookups outside a reader.
    pub fn snapshot(archive: &Archive, cache_kib: i64) -> Result<Self> {
        Self::for_reader(archive, cache_kib, false, None)
    }

    /// A writable handle outside any reader, for the daemon storing the
    /// query vectors the provider answered.
    pub fn writer(archive: &Archive, cache_kib: i64) -> Result<Self> {
        Self::for_reader(archive, cache_kib, true, None)
    }

    /// The identity of the archive this file belongs to.
    pub fn archive_id(&self) -> Result<String> {
        let _read = self.read_transaction()?;
        self.conn.scalar(
            "SELECT value FROM vectors.meta WHERE key = 'archive_id'",
            [],
        )
    }

    /// The stored vector of a query text (NFC) under an embedding key
    /// starting with one of `beginnings`, the earliest listed that holds
    /// one.
    pub fn query_vector(&self, beginnings: &[String], text: &str) -> Result<Option<Vec<f32>>> {
        let _read = self.read_transaction()?;
        let found = self.conn.maybe(
            &VectorBytes::QUERY,
            params![serde_json::to_string(beginnings)?, query_text_hash(text)],
        )?;
        Ok(found.map(|row| floats(&row.vector)))
    }

    /// Stores the provider's vector for a query text (NFC) under its
    /// embedding key. A text already stored under the key keeps the vector
    /// stored first, the one every earlier ranking used.
    pub fn put_query_vector(
        &self,
        key: &str,
        text: &str,
        values: &[f32],
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        self.put_bought_query_vector(key, text, values, None, clock)
    }

    /// [`Self::put_query_vector`] together with the request that bought the
    /// vector, in one transaction.
    pub fn put_bought_query_vector(
        &self,
        key: &str,
        text: &str,
        values: &[f32],
        call: Option<&ProviderCall>,
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.write(|tx| {
            tx.execute(
                "INSERT INTO vectors.query_vector(embedding_key, text_hash, vector, embedded_at)
                 VALUES (?1, ?2, ?3, ?4) ON CONFLICT(embedding_key, text_hash) DO NOTHING",
                params![key, query_text_hash(text), bytes, clock.now_ms()],
            )?;
            if let Some(call) = call {
                record_call(tx, &self.owner.provider_calls, call, clock)?;
            }
            Ok(())
        })
    }

    /// Records a request that bought nothing to store: one whose answer was
    /// lost after it was sent.
    pub fn record_call(
        &self,
        call: &ProviderCall,
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        self.write(|tx| {
            record_call(tx, &self.owner.provider_calls, call, clock)?;
            crate::fault::check("vectors.call", &call.model)?;
            Ok(())
        })
    }

    /// What each model has been sent since the archive began, and since
    /// `month_start` (milliseconds).
    pub fn sent(&self, month_start: i64) -> Result<Vec<ModelSent>> {
        let _read = self.read_transaction()?;
        Ok(self
            .owner
            .provider_calls
            .totals(&self.conn, Some(month_start))?
            .models
            .into_values()
            .collect())
    }

    /// The stored f32 vectors of `hashes` under `keys`, every chunk of each
    /// stored up to the row `through`: what a ranking pinned there reads.
    fn stored(
        &self,
        keys: &[String],
        hashes: &[&[u8]],
        through: i64,
    ) -> Result<HashMap<Vec<u8>, Vec<Vec<f32>>>> {
        let mut out: HashMap<Vec<u8>, Vec<Vec<f32>>> = HashMap::new();
        if hashes.is_empty() {
            return Ok(out);
        }
        let _read = self.read_transaction()?;
        let placeholders = (0..hashes.len())
            .map(|index| format!("?{}", index + 3))
            .collect::<Vec<_>>()
            .join(",");
        let mut arguments = vec![
            rusqlite::types::Value::Integer(through),
            rusqlite::types::Value::Text(serde_json::to_string(keys)?),
        ];
        arguments.extend(
            hashes
                .iter()
                .map(|hash| rusqlite::types::Value::Blob(hash.to_vec())),
        );
        let select = TextVector::OF_TEXTS;
        let statement = Statement::<TextVector>::built(select.sql().replacen(
            "IN (?3)",
            &format!("IN ({placeholders})"),
            1,
        ));
        let _flow = self
            .conn
            .each(&statement, rusqlite::params_from_iter(arguments), |row| {
                out.entry(row.text_hash)
                    .or_default()
                    .push(floats(&row.vector));
                Ok(ControlFlow::Continue(()))
            })?;
        Ok(out)
    }

    pub(crate) fn writable(&self) -> bool {
        self.writable
    }

    // Writable handles end each read transaction before their next put or fail.
    // Read-only handles keep the read transaction their reader started.
    fn read_transaction(&self) -> Result<Option<rusqlite::Transaction<'_>>> {
        let read = if self.writable() {
            Some(rusqlite::Transaction::new_unchecked(
                &self.conn,
                rusqlite::TransactionBehavior::Deferred,
            )?)
        } else {
            None
        };
        Ok(read)
    }

    // A page of messages may hold arbitrarily many texts. Bind a bounded
    // number of hashes at a time for both primary-key lookups.
    fn for_hashes<R: crate::row::Row>(
        &self,
        select: &Statement<R>,
        fixed: &[&dyn ToSql],
        hashes: &[&[u8]],
        mut visit: impl FnMut(R),
    ) -> Result<()> {
        let _read = self.read_transaction()?;
        for page in hashes.chunks(512) {
            let placeholders = vec!["?"; page.len()].join(",");
            let statement = Statement::<R>::built(
                select
                    .sql()
                    .replace("IN (?)", &format!("IN ({placeholders})")),
            );
            let args = fixed
                .iter()
                .copied()
                .chain(page.iter().map(|hash| hash as &dyn ToSql));
            let _flow = self
                .conn
                .each(&statement, rusqlite::params_from_iter(args), |row| {
                    visit(row);
                    Ok(ControlFlow::Continue(()))
                })?;
        }
        Ok(())
    }

    /// The chunks stored for each of `hashes` under the space's keys, cut
    /// at the current chunk length. A text without a vector is absent.
    pub fn stored_chunks(
        &self,
        space: impl Into<Space>,
        hashes: &[&[u8]],
    ) -> Result<HashMap<Vec<u8>, HashSet<u32>>> {
        let mut stored: HashMap<Vec<u8>, HashSet<u32>> = HashMap::new();
        self.for_hashes(
            &TextChunk::OF_TEXTS,
            &[&space.into().keys_json()?, &(CHUNK_CHARS as i64)],
            hashes,
            |row| {
                stored.entry(row.text_hash).or_default().insert(row.chunk);
            },
        )?;
        Ok(stored)
    }

    /// Missing chunk identities for one space and a page of whole texts,
    /// each with its number of chunks.
    pub fn missing_chunks(
        &self,
        space: impl Into<Space>,
        texts: &[(Vec<u8>, usize)],
    ) -> Result<HashMap<Vec<u8>, HashSet<u32>>> {
        let hashes: Vec<&[u8]> = texts.iter().map(|(hash, _)| hash.as_slice()).collect();
        let stored = self.stored_chunks(space, &hashes)?;
        let mut missing = HashMap::new();
        for (hash, chunks) in texts {
            let held = stored.get(hash);
            let mut absent = HashSet::new();
            for chunk in 0..*chunks {
                let chunk = crate::ResultExt::or_internal(
                    u32::try_from(chunk),
                    "embedding chunk identity is out of range",
                )?;
                if !held.is_some_and(|held| held.contains(&chunk)) {
                    absent.insert(chunk);
                }
            }
            missing.insert(hash.clone(), absent);
        }
        Ok(missing)
    }

    /// Which of this page's texts were permanently refused under one of
    /// the space's keys. The primary key starts with the text hash.
    pub fn rejected(&self, space: impl Into<Space>, hashes: &[&[u8]]) -> Result<HashSet<Vec<u8>>> {
        let mut rejected = HashSet::new();
        self.for_hashes(
            &RefusedText::OF_TEXTS,
            &[&space.into().keys_json()?],
            hashes,
            |row| {
                rejected.insert(row.text_hash);
            },
        )?;
        Ok(rejected)
    }

    /// Stores every purchased vector, keyed by its content. A vector is
    /// written once: the same values again are already stored, and different
    /// values for the same text, key and chunk are refused, since the stored
    /// one was paid for. Nothing of a refused call is stored.
    pub fn put(
        &mut self,
        key: &str,
        vectors: &[Vector],
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        self.put_bought(key, vectors, None, clock)
    }

    /// [`Self::put`] together with the request that bought the vectors, in
    /// one transaction: a vector is stored exactly when its request is
    /// counted.
    pub fn put_bought(
        &mut self,
        key: &str,
        vectors: &[Vector],
        call: Option<&ProviderCall>,
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        self.write(|tx| {
            let mut stored = 0;
            {
                let mut insert = tx.prepare_cached(
                    "INSERT INTO vectors.vector(text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at)
                     VALUES (?1, ?2, ?3, ?7, ?4, ?5, ?6)",
                )?;
                let now = clock.now_ms();
                for v in vectors {
                    let bytes: Vec<u8> = v.values.iter().flat_map(|f| f.to_le_bytes()).collect();
                    let known = tx.maybe(
                        &VectorBytes::AT_ADDRESS,
                        params![v.text_hash, key, v.chunk, CHUNK_CHARS as i64],
                    )?;
                    match known {
                        Some(known) if known.vector == bytes => {}
                        Some(_) => {
                            return Err(StoreError::internal(format!(
                                "the embeddings store holds a different vector for chunk {} of this text under {key}",
                                v.chunk
                            )));
                        }
                        None => {
                            insert.execute(params![
                                v.text_hash,
                                key,
                                v.chunk,
                                v.values.len() as i64,
                                bytes,
                                now,
                                CHUNK_CHARS as i64
                            ])?;
                            stored += 1;
                        }
                    }
                }
            }
            raise_revision(tx, key, stored)?;
            if let Some(call) = call {
                record_call(tx, &self.owner.provider_calls, call, clock)?;
            }
            crate::fault::check("vectors.put", key)?;
            Ok(())
        })
    }

    /// Only vectors of the selected text travel. Query vectors and provider
    /// request records do not belong to a selected message.
    pub fn for_text(&self, hash: polylogue_model::BlobHash) -> Result<Vec<VectorRecord>> {
        let _read = self.read_transaction()?;
        Ok(self
            .conn
            .all(
                &TextPurchase::FOR_TEXT,
                params![&hash.0[..], CHUNK_CHARS as i64],
            )?
            .into_iter()
            .map(|row| {
                VectorRecord::new(
                    hash,
                    StoredVector {
                        text_hash: hash.0.to_vec(),
                        model: row.model,
                        chunk: row.chunk,
                        dims: row.dims,
                        vector: row.vector,
                        embedded_at: row.embedded_at,
                    },
                )
            })
            .collect())
    }

    pub fn import_vector(&mut self, record: &VectorRecord) -> Result<VectorRestoreOutcome> {
        let mut outcomes = self.restore_purchases(std::slice::from_ref(&record.purchase), false)?;
        outcomes
            .pop()
            .ok_or_else(|| StoreError::internal("missing vector import outcome"))
    }

    /// Stores vectors bought for another archive exactly as they were: the
    /// same text hash, key, chunk, values and known purchase time. At one
    /// address the newest known purchase wins, including a newer time for
    /// identical values. Older imports leave that newest value in
    /// place. Conflicting dimensions are refused; equal-time conflicting
    /// values cannot be ordered and are also refused.
    /// Original source stores keep the earlier paid values.
    pub fn restore(&mut self, vectors: &[StoredVector]) -> Result<Vec<VectorRestoreOutcome>> {
        self.restore_purchases(vectors, true)
    }

    fn restore_purchases(
        &mut self,
        vectors: &[StoredVector],
        replace_older: bool,
    ) -> Result<Vec<VectorRestoreOutcome>> {
        self.write(|tx| {
            let mut out = Vec::with_capacity(vectors.len());
            // Rows written under each key, for its revision.
            let mut changed: HashMap<&str, i64> = HashMap::new();
            {
                let mut insert = tx.prepare_cached(
                    "INSERT INTO vectors.vector(text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at)
                     VALUES (?1, ?2, ?3, ?7, ?4, ?5, ?6)",
                )?;
                let mut update = tx
                    .prepare_cached("UPDATE vectors.vector SET vector=?2,embedded_at=?3 WHERE id=?1")?;
                for v in vectors {
                    if v.dims.checked_mul(4).filter(|_| v.dims > 0)
                        != i64::try_from(v.vector.len()).ok()
                    {
                        out.push(VectorRestoreOutcome::Refused(format!(
                            "it holds {} bytes, not {} four-byte values",
                            v.vector.len(),
                            v.dims
                        )));
                        continue;
                    }
                    let known = tx.maybe(
                        &PurchasedVector::AT_ADDRESS,
                        params![v.text_hash, v.model, v.chunk, CHUNK_CHARS as i64],
                    )?;
                    out.push(match known {
                        Some(row) if row.dims != v.dims => VectorRestoreOutcome::Refused(
                            "this address has another vector dimension under the same embedding key".into(),
                        ),
                        Some(row) if !replace_older && row.vector != v.vector => VectorRestoreOutcome::Refused("this address holds different vector values".into()),
                        Some(_) if !replace_older => VectorRestoreOutcome::Present,
                        Some(row) if row.embedded_at > v.embedded_at => VectorRestoreOutcome::Present,
                        Some(row) if row.embedded_at == v.embedded_at => {
                            if row.vector == v.vector {
                                VectorRestoreOutcome::Present
                            } else {
                                VectorRestoreOutcome::Refused("this address holds different vector values with the same purchase time".into())
                            }
                        }
                        Some(row) => {
                            update.execute(params![row.id,v.vector,v.embedded_at])?;
                            *changed.entry(v.model.as_str()).or_default() += 1;
                            VectorRestoreOutcome::Stored
                        },
                        None => {
                            insert.execute(params![
                                v.text_hash,
                                v.model,
                                v.chunk,
                                v.dims,
                                v.vector,
                                v.embedded_at,
                                CHUNK_CHARS as i64
                            ])?;
                            *changed.entry(v.model.as_str()).or_default() += 1;
                            VectorRestoreOutcome::Stored
                        }
                    });
                }
            }
            for (key, rows) in &changed {
                raise_revision(tx, key, *rows)?;
            }
            Ok(out)
        })
    }

    /// A text the provider permanently rejected, with its error as given.
    pub fn fail(
        &self,
        key: &str,
        text_hash: &[u8],
        error: &str,
        clock: &polylogue_model::WallClock,
    ) -> Result<()> {
        self.write(|tx| {
            tx.execute(
                "INSERT INTO vectors.vector_failure(text_hash, embedding_key, error, failed_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(text_hash, embedding_key) DO UPDATE SET error = excluded.error,
                     failed_at = excluded.failed_at",
                params![text_hash, key, error, clock.now_ms()],
            )?;
            raise_revision(tx, key, 1)?;
            Ok(())
        })
    }

    /// The space of the document keys that start with one of `beginnings`
    /// (`provider/model/`) and hold vectors, named `name` with the
    /// dimension in place of `{dims}`. Keys of several dimensions do not
    /// share a space: the dimension with the most writes is the one ranked.
    /// `None`: no such key.
    pub fn space(&self, name: &str, beginnings: &[String]) -> Result<Option<Space>> {
        let _read = self.read_transaction()?;
        // Dimension to its keys and their writes.
        let mut by_dims: std::collections::BTreeMap<u32, (i64, Vec<String>)> = Default::default();
        for row in self.conn.all(&KeyRevision::ALL, [])? {
            let dims = beginnings.iter().find_map(|beginning| {
                row.embedding_key
                    .strip_prefix(beginning.as_str())?
                    .strip_suffix("/document/unit")?
                    .parse::<u32>()
                    .ok()
                    .filter(|dims| *dims > 0)
            });
            if let Some(dims) = dims {
                let entry = by_dims.entry(dims).or_default();
                entry.0 += row.revision;
                entry.1.push(row.embedding_key);
            }
        }
        Ok(by_dims
            .into_iter()
            .max_by_key(|(dims, (writes, _))| (*writes, *dims))
            .map(|(dims, (_, keys))| Space {
                name: name.replace("{dims}", &dims.to_string()),
                keys,
            }))
    }

    /// Revision of a space in this handle's SQLite read snapshot: the sum
    /// of its keys' revisions.
    pub fn revision(&self, space: impl Into<Space>) -> Result<i64> {
        self.conn.scalar(
            "SELECT coalesce(sum(revision), 0) FROM vectors.key_revision
             WHERE embedding_key IN (SELECT value FROM json_each(?1))",
            [space.into().keys_json()?],
        )
    }

    /// Every vector of `space` in memory, for `similar:`, in the compact
    /// form ([`search`]): similarities within about 1% of the stored ones,
    /// which the f32 re-score of a query's best texts then corrects.
    pub fn load(&self, space: impl Into<Space>) -> Result<LoadedVectors> {
        self.bring(&LoadedVectors::empty(&space.into()))
    }

    /// `base` brought to this handle's snapshot. The writer raises a key's
    /// revision once per row it changes ([`raise_revision`]). When the
    /// revision moved by exactly the number of appended rows, the earlier
    /// records are shared; a snapshot older than `base` sees its first
    /// records. Any other change, including replacement or paid-time
    /// update, reads the snapshot whole instead of keeping stale values.
    pub fn bring(&self, base: &LoadedVectors) -> Result<LoadedVectors> {
        let _read = self.read_transaction()?;
        let space = Space {
            name: base.key.clone(),
            keys: base.keys.clone(),
        };
        let revision = self.revision(&space)?;
        if revision < base.revision {
            let last: i64 = self
                .conn
                .scalar("SELECT coalesce(max(id), 0) FROM vectors.vector", [])?;
            if let Some(part) = base.until(last, revision) {
                return Ok(part);
            }
        } else if let Some(extension) = base.extended(revision) {
            let loaded = self.read_after(extension, base.through())?;
            if base.vectors() == 0
                || revision.checked_sub(base.revision) == i64::try_from(loaded.rows_read).ok()
            {
                return Ok(loaded);
            }
            let mut whole = self.read_whole(&space, revision)?;
            whole.rows_read += loaded.rows_read;
            return Ok(whole);
        }
        self.read_whole(&space, revision)
    }

    fn read_whole(&self, space: &Space, revision: i64) -> Result<LoadedVectors> {
        let extension = LoadedVectors::empty(space)
            .extended(revision)
            .expect("an empty set is whole");
        let mut whole = self.read_after(extension, 0)?;
        whole.reread = true;
        whole.extends = None;
        Ok(whole)
    }

    fn read_after(&self, mut extension: search::Extension, through: i64) -> Result<LoadedVectors> {
        let (key, keys) = extension.space();
        crate::fault::check("vectors.read", &key)?;
        let _flow = self
            .conn
            .each(&SpaceVector::AFTER_ID, params![keys, through], |row| {
                let dims = usize::try_from(row.dims).unwrap_or(0);
                let expected = match extension.dims() {
                    0 => dims,
                    known => known,
                };
                if dims != expected {
                    return Err(StoreError::stored_data(format!(
                        "a stored vector under {key} has {dims} values, not {expected}"
                    )));
                }
                if row.vector.len() != dims * 4 {
                    return Err(StoreError::stored_data(format!(
                        "a stored vector under {key} has {} bytes, not {}",
                        row.vector.len(),
                        dims * 4
                    )));
                }
                extension.push(row.id, &row.text_hash, &floats(&row.vector))?;
                Ok(ControlFlow::Continue(()))
            })?;
        Ok(extension.finish())
    }

    /// Every key that holds a vector or a refused text. A key counts its
    /// refusals whether or not any of its texts has a vector: the refusal
    /// recorded before a provider's first vector tells the dimensions is
    /// under a key of its own.
    pub fn status(&self) -> Result<VectorStatus> {
        let _read = self.read_transaction()?;
        let keys = self
            .conn
            .all(&ModelCounts::ALL, [])?
            .into_iter()
            .map(|row| KeyStatus {
                key: row.embedding_key,
                dims: row.dims.map(|dims| dims as u32),
                texts: row.texts as u64,
                vectors: row.vectors as u64,
                failures: row.failures as u64,
            })
            .collect();
        Ok(VectorStatus { keys })
    }
}

/// Little-endian f32 values.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Raises `key`'s revision by `changed`, the `vector` and `vector_failure`
/// rows of the key this transaction inserted, changed or deleted, in the
/// same transaction. A loaded copy compares the revision with the rows it
/// read after its last id ([`Vectors::bring`]), so every changed row counts.
fn raise_revision(tx: &Connection, key: &str, changed: i64) -> Result<()> {
    if changed == 0 {
        return Ok(());
    }
    tx.prepare_cached(
        "INSERT INTO vectors.key_revision(embedding_key, revision) VALUES (?1, ?2)
         ON CONFLICT(embedding_key) DO UPDATE SET revision = revision + excluded.revision",
    )?
    .execute(params![key, changed])?;
    Ok(())
}

/// A query text's key in `query_vector`: the BLAKE3 hash of its NFC bytes.
fn query_text_hash(text: &str) -> Vec<u8> {
    blake3::hash(text.as_bytes()).as_bytes().to_vec()
}

/// Inserts `call`'s row. The tokens inside the model's free allowance are
/// those the allowance still had when this transaction ran; the rest cost
/// the model's price, rounded once to nano-USD.
fn record_call(
    tx: &Connection,
    calls: &ProviderCalls,
    call: &ProviderCall,
    clock: &polylogue_model::WallClock,
) -> Result<()> {
    let sent = calls
        .totals(tx, None)?
        .models
        .get(&(call.provider.clone(), call.model.clone()))
        .map_or(0, |model| model.tokens);
    let free_left = call
        .free_allowance
        .saturating_sub(u64::try_from(sent).unwrap_or(u64::MAX));
    let free = call.tokens.min(free_left);
    let cost = polylogue_model::money::rounded_quotient(
        i128::from(call.tokens - free).saturating_mul(call.pico_usd_per_token),
        1_000,
    )
    .and_then(|nusd| i64::try_from(nusd).ok())
    .ok_or_else(|| StoreError::internal("a provider request's cost is out of range"))?;
    tx.execute(
        "INSERT INTO vectors.provider_call(sent_at, provider, model, input_type, inputs, tokens, reported, free_tokens, cost_nusd)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            clock.now_ms(),
            call.provider,
            call.model,
            if call.query { "query" } else { "document" },
            call.inputs as i64,
            call.tokens as i64,
            call.reported,
            free as i64,
            cost
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
