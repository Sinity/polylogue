//! SQL functions for read and schema connections, so compiled queries can
//! read what the index stores compressed and group by the operator's
//! logical day without a second pass in Rust:
//!
//! - `pl_text(body)`: a compressed UTF-8 body (a delivery's) decompressed;
//! - `pl_text_at(group_body, start, length)`: a stored text or JSON piece,
//!   from its `content_group` body and its place in it (a `text` row's, a
//!   block's body or data, an event's fields or data;
//!   [`crate::content`] has the expressions);
//! - `pl_content(group_body, start, length)`: the same piece as bytes;
//! - `pl_has_attachments(block_body)`: whether the stored block carries
//!   any [attachments](polylogue_model::Block::attachments);
//! - `pl_pastes(data)`: text entries in a recorded prompt history event;
//! - `pl_drift()`: format changes from the current parse report;
//! - `pl_attachments(message, position)`: the current file slots in one original block;
//! - `pl_group_body(body, at, length)`: a content group's bytes, from its
//!   row or from the index's content file
//!   ([`crate::content::register_group_body`]);
//! - `pl_key(text)`: [`polylogue_model::text::key`], for case- and
//!   accent-blind substring tests;
//! - `pl_words(text, term, prefix)`: [`polylogue_model::text::has_words`],
//!   word and prefix terms on units that search their text without an index;
//! - `pl_lower(text)`: the text in lower case, every script's letters
//!   included (SQLite's `lower` folds ASCII only);
//! - `pl_contains_lower(text, lowered)`: substring in lowercased text, with
//!   the needle already lowercased by the compiler;
//! - `pl_glob(text, pattern)`: the shared language's glob match;
//! - `pl_random(text_key, decimal_seed)`: a seeded integer order value;
//! - `pl_percentile(x, p)`, `pl_integer_percentile(x, p)`: nearest-rank
//!   percentiles of the known values; a `p` outside 0 to 100 is refused;
//! - `pl_day(ms)`, `pl_week(ms)`, `pl_month(ms)`, `pl_weekday(ms)`,
//!   `pl_month_day(ms)`, `pl_hour(ms)`, `pl_year(ms)`: calendar labels and
//!   numbers of an instant on the logical day ([`register_calendar`]);
//! - `pl_reads(origin, path)`: whether the origin reads an input at `path`
//!   ([`crate::read::reads_path`]); true with no path for an origin that
//!   reads every input it stores;
//! - `pl_directories_above(path)`: a JSON array of the directory and each
//!   one above it, in the form directories are stored in;
//! - `pl_summary_current(name, version)`, `pl_is_prompt(role, kind)`,
//!   `pl_source_alias(values, fallback)`: model rules over stored names;
//! - `pl_reference(…)`, `pl_reference_message(reference)`,
//!   `pl_reference_session(reference)`, `pl_reference_page(reference)`:
//!   references printed and read by the
//!   one parser (`sql_functions/references.rs`);
//! - `pl_slot_body(value, targets, field)`: a heading, live question or
//!   placed reference interpreted through the Page model;
//! - `pl_live(live_facts, grew_at, now, part)`: one part of a session's live
//!   view at `now` ([`polylogue_model::live::view`]): `state`, `until`,
//!   `since`, `waiting_on`, `stall`, `process_alive` or `rank`;
//! - `pl_has_vector(text_hash)`: whether the text has a vector the current
//!   `near:` query ranks by, without scoring it.
//! - `pl_similarity(text_hash)`: the text's similarity to the query text of
//!   a `near:` ranking ([`with_similarity`]), NULL for a text with no
//!   vector or outside such a query;
//! - `pl_chat_turn(…)`, `pl_import_job(…)`: where a web-chat turn or an
//!   import job stands at an instant, from its events (`extension_states`).
//!
//! `pl_outlier(session_pk)` compares a session to its repository peers in the pinned read.
//! Calendar labels and similarities depend on the explicit operation scope.
//! The functions over directories ([`crate::places::attribution`]) read the
//! index's `checkout` rows once per revision of them.
//! `pl_composed_keys(session_pk, id)` reads the current snapshot's ordered
//! message keys, NULL for an incomplete history.

use polylogue_model::LockExt as _;
use query_language::time::{Clock, DaySetting};
use rusqlite::Connection;
use rusqlite::functions::{Context, FunctionFlags};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

const FLAGS: FunctionFlags = FunctionFlags::SQLITE_UTF8.union(FunctionFlags::SQLITE_DETERMINISTIC);

/// Functions that index tables, triggers and views need on every connection.
pub(crate) fn register_index(conn: &Connection) -> rusqlite::Result<()> {
    crate::content::register_group_body(conn)?;
    conn.create_scalar_function("pl_lower", 1, FLAGS, |ctx| {
        Ok(ctx
            .get::<Option<String>>(0)?
            .map(|text| text.to_lowercase()))
    })?;
    conn.create_scalar_function("pl_contains_lower", 2, FLAGS, |ctx| {
        let Some(text) = ctx.get_raw(0).as_str_or_null()? else {
            return Ok(None);
        };
        let needle = ctx.get_or_create_aux(1, |value| {
            let text = value.as_str()?;
            Ok::<_, rusqlite::types::FromSqlError>((
                text.is_ascii(),
                memchr::memmem::Finder::new(text).into_owned(),
            ))
        })?;
        // A literal lowercase ASCII hit survives Unicode lowercasing.
        // On a miss, lower the entire source as before, including context
        // such as Greek final sigma. Preserve embedded NULs in both.
        Ok(Some(
            (needle.0 && needle.1.find(text.as_bytes()).is_some())
                || needle.1.find(text.to_lowercase().as_bytes()).is_some(),
        ))
    })?;
    conn.create_scalar_function("pl_key", 1, FLAGS, |ctx| {
        Ok(ctx
            .get::<Option<String>>(0)?
            .map(|t| polylogue_model::text::key(&t)))
    })?;
    conn.create_scalar_function("pl_reads", 2, FLAGS, |ctx| {
        let origin: String = ctx.get(0)?;
        let path: Option<Vec<u8>> = ctx.get(1)?;
        let path = path.map(|bytes| {
            let path: std::ffi::OsString = std::os::unix::ffi::OsStringExt::from_vec(bytes);
            std::path::PathBuf::from(path)
        });
        Ok(crate::read::reads_path(&origin, path.as_deref()))
    })?;
    conn.create_scalar_function("pl_directories_above", 1, FLAGS, |ctx| {
        Ok(ctx.get::<Option<String>>(0)?.map(|path| {
            serde_json::to_string(&crate::session_sql::directories_above(&path))
                .expect("strings serialize")
        }))
    })?;
    conn.create_scalar_function("pl_source_alias", 2, FLAGS, |ctx| {
        let values: String = ctx.get(0)?;
        let fallback: String = ctx.get(1)?;
        let values: Vec<Option<String>> = serde_json::from_str(&values)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
        let targets = values
            .into_iter()
            .flatten()
            .collect::<std::collections::BTreeSet<_>>();
        if targets.len() > 1 {
            return Err(rusqlite::Error::UserFunctionError(
                "record alias has conflicting resolved messages".into(),
            ));
        }
        Ok(targets.into_iter().next().unwrap_or(fallback))
    })
}

#[allow(unsafe_code)]
fn composed_keys(ctx: &mut Context<'_>) -> rusqlite::Result<Option<String>> {
    let pk = ctx.get(0)?;
    let id: String = ctx.get(1)?;
    // SAFETY: only synchronous reads on the calling thread, confined to
    // this callback. They must see the statement's pinned transaction.
    let conn = unsafe { ctx.get_connection()? };
    let keys = polylogue_model::SessionId::parse(&id)
        .map_err(crate::StoreError::stored_data)
        .and_then(|id| crate::read::composed_keys(&conn, pk, &id));
    match keys {
        Ok(keys) => Ok(Some(keys)),
        Err(crate::StoreError::IncompleteParents(_)) => Ok(None),
        Err(error) => Err(crate::cancellation::function_error(error)),
    }
}

/// Keep the provider's entry keys, even when two slots have the same
/// bytes. A cache key alone cannot attest to the bytes of a known paste.
fn pastes(ctx: &mut Context<'_>) -> rusqlite::Result<Option<String>> {
    let Some(data) = ctx.get::<Option<String>>(0)? else {
        return Ok(None);
    };
    let value: serde_json::Value = serde_json::from_str(&data)
        .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))?;
    let Some(entries) = value["pastedContents"].as_object() else {
        return Ok(None);
    };
    let mut rows = serde_json::Map::new();
    for (slot, entry) in entries {
        if entry["type"] != "text" || slot.is_empty() {
            continue;
        }
        let row = if let Some(text) = entry["content"].as_str() {
            let hash = polylogue_model::BlobHash::of(text.as_bytes());
            serde_json::json!({"state": "exact", "hash": format!("blake3:{hash}"), "text": text})
        } else if let Some(key) = entry["contentHash"].as_str().filter(|s| !s.is_empty()) {
            serde_json::json!({"state": "hash_only", "hash": format!("claude-code:{key}")})
        } else {
            continue;
        };
        rows.insert(slot.clone(), row);
    }
    Ok(Some(serde_json::Value::Object(rows).to_string()))
}

#[allow(unsafe_code)]
fn drift(ctx: &mut Context<'_>) -> rusqlite::Result<String> {
    // SAFETY: only synchronous SELECTs on the calling thread, confined to
    // this callback so the report reads the query's pinned transaction.
    let conn = unsafe { ctx.get_connection()? };
    let report =
        crate::unexpected_fields::read(&conn, None).map_err(crate::cancellation::function_error)?;
    serde_json::to_string(&report.drift)
        .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))
}

pub fn register(conn: &Connection) -> rusqlite::Result<()> {
    register_with_prices(conn, std::sync::Arc::new(crate::archive::Prices::builtin()))
}

pub(crate) fn register_with_prices(
    conn: &Connection,
    prices: std::sync::Arc<crate::archive::Prices>,
) -> rusqlite::Result<()> {
    temporal::register(conn)?;
    register_index(conn)?;
    conn.create_scalar_function("pl_pastes", 1, FLAGS, pastes)?;
    conn.create_scalar_function("pl_drift", 0, FunctionFlags::SQLITE_UTF8, drift)?;
    crate::cost::register(conn, std::sync::Arc::clone(&prices.catalog))?;
    crate::row_keys::register_rows_found(conn)?;
    crate::places::attribution::register(conn)?;
    conn.create_scalar_function(
        "pl_composed_keys",
        2,
        FunctionFlags::SQLITE_UTF8,
        composed_keys,
    )?;
    conn.create_scalar_function("pl_glob", 2, FLAGS, |ctx| {
        let text: Option<String> = ctx.get(0)?;
        let pattern: Option<String> = ctx.get(1)?;
        Ok(text
            .zip(pattern)
            .map(|(text, pattern)| query_language::glob::matches(&text, &pattern)))
    })?;
    aggregates::register(conn)?;
    extension_states::register(conn)?;
    conn.create_scalar_function("pl_live", 4, FLAGS, |ctx| {
        use polylogue_model::live::{LiveFacts, view};
        use rusqlite::types::Value;
        let facts: Option<LiveFacts> = ctx
            .get::<Option<String>>(0)?
            .map(|text| serde_json::from_str(&text))
            .transpose()
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
        let grew_at: Option<i64> = ctx.get(1)?;
        let now: i64 = ctx.get(2)?;
        let part: String = ctx.get(3)?;
        let v = view(facts.as_ref(), grew_at, now);
        let text = |t: Option<&'static str>| t.map_or(Value::Null, |t| Value::Text(t.into()));
        let int = |n: Option<i64>| n.map_or(Value::Null, Value::Integer);
        Ok(match part.as_str() {
            "state" => text(Some(v.state.as_str())),
            "running" => Value::Integer(i64::from(v.running())),
            "until" => int(v.until),
            "since" => int(v.since),
            "waiting_on" => text(v.waiting_on.map(|w| w.as_str())),
            "stall" => text(v.stall.map(|s| s.as_str())),
            "process_alive" => int(v.process_alive.map(i64::from)),
            "rank" => Value::Integer(i64::from(v.state.rank())),
            other => {
                return Err(rusqlite::Error::UserFunctionError(
                    format!("pl_live has no part {other:?}").into(),
                ));
            }
        })
    })?;
    references::register(conn)?;
    page_slots::register(conn)?;
    conn.create_scalar_function("pl_summary_current", 2, FLAGS, move |ctx| {
        let name = ctx.get_raw(0).as_str()?;
        let version = ctx.get_raw(1).as_str()?;
        Ok(crate::summary::VERSIONS
            .get(name)
            .is_some_and(|wanted| wanted == version))
    })?;
    // The first text of an agent's message and the block naming its sender
    // and recipient, as stored.
    conn.create_scalar_function("pl_from_peer", 2, FLAGS, |ctx| {
        let parties: Option<serde_json::Value> = ctx
            .get::<Option<String>>(1)?
            .map(|body| serde_json::from_str(&body))
            .transpose()
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
        let text = ctx.get_raw(0).as_str_or_null()?;
        Ok(polylogue_model::from_peer(
            text.unwrap_or_default(),
            parties.as_ref().and_then(|body| body.get("data")),
        ))
    })?;
    conn.create_scalar_function("pl_is_prompt", 2, FLAGS, |ctx| {
        let role: String = ctx.get(0)?;
        let kind: Option<String> = ctx.get(1)?;
        Ok(polylogue_model::Role::from_name(&role).is_some_and(|role| {
            polylogue_model::is_prompt(
                role,
                kind.as_deref()
                    .and_then(polylogue_model::PromptKind::from_name),
            )
        }))
    })?;
    conn.create_scalar_function("pl_text", 1, FLAGS, |ctx| {
        decompress(ctx, 0).map(|b| b.map(|b| String::from_utf8_lossy(&b).into_owned()))
    })?;
    conn.create_scalar_function("pl_text_at", 3, FLAGS, |ctx| {
        let Some(body) = ctx.get_raw(0).as_blob_or_null()? else {
            return Ok(None);
        };
        crate::content::text(body, ctx.get(1)?, ctx.get(2)?)
            .map(Some)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
    })?;
    conn.create_scalar_function("pl_content", 3, FLAGS, |ctx| {
        let Some(body) = ctx.get_raw(0).as_blob_or_null()? else {
            return Ok(None);
        };
        crate::content::slice(body, ctx.get(1)?, ctx.get(2)?)
            .map(Some)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
    })?;
    conn.create_scalar_function("pl_has_attachments", 1, FLAGS, |ctx| {
        let block: polylogue_model::Block = crate::encoding::read_json(ctx.get_raw(0).as_blob()?)
            .map_err(crate::cancellation::function_error)?;
        Ok(!block.attachments().is_empty())
    })?;
    conn.create_scalar_function("pl_words", 3, FLAGS, |ctx| {
        let Some(text) = ctx.get::<Option<String>>(0)? else {
            return Ok(None);
        };
        let term: String = ctx.get(1)?;
        let prefix: bool = ctx.get(2)?;
        Ok(Some(polylogue_model::text::has_words(&text, &term, prefix)))
    })?;
    conn.create_scalar_function("pl_random", 2, FLAGS, |ctx| {
        // Callers cast numeric row keys to TEXT. Hash opaque string IDs as
        // bytes so numeric-looking IDs keep their spelling and precision.
        let key: String = ctx.get(0)?;
        let seed: String = ctx.get(1)?;
        let seed: u64 = seed
            .parse()
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
        let mut digest = blake3::Hasher::new();
        digest.update(b"polylogue-random-order-v1\0");
        digest.update(&seed.to_le_bytes());
        digest.update(key.as_bytes());
        let bytes: [u8; 8] = digest.finalize().as_bytes()[..8]
            .try_into()
            .expect("eight hash bytes");
        Ok(i64::from_le_bytes(bytes))
    })?;
    conn.create_aggregate_function(
        "pl_percentile",
        2,
        FLAGS,
        Percentile::<f64> {
            order: f64::total_cmp,
        },
    )?;
    conn.create_aggregate_function(
        "pl_integer_percentile",
        2,
        FLAGS,
        Percentile::<i64> { order: i64::cmp },
    )?;
    conn.create_scalar_function("pl_annotation_hash", 1, FLAGS, |ctx| {
        let value = ctx.get::<Option<String>>(0)?;
        Ok(value
            .and_then(|json| serde_json::from_str::<String>(&json).ok())
            .map(|body| blake3::hash(body.as_bytes()).as_bytes().to_vec()))
    })?;
    conn.create_scalar_function("pl_has_vector", 1, FunctionFlags::SQLITE_UTF8, |ctx| {
        vector_value(ctx.get(0)?, |ranking, store, hash| {
            ranking.has_vector(store, hash).map(Some)
        })
    })?;
    conn.create_scalar_function("pl_similarity", 1, FunctionFlags::SQLITE_UTF8, |ctx| {
        vector_value(ctx.get(0)?, |ranking, store, hash| {
            ranking.of(store, hash).map(|score| score.map(f64::from))
        })
    })?;
    Ok(())
}

fn vector_value<T>(
    hash: Option<Vec<u8>>,
    read: impl FnOnce(
        &crate::vectors::Similarity,
        &crate::vectors::Vectors,
        &[u8],
    ) -> crate::Result<Option<T>>,
) -> rusqlite::Result<Option<T>> {
    let Some(hash) = hash else {
        return Ok(None);
    };
    SIMILARITY.with(|slot| {
        let active = slot.borrow();
        let Some(active) = active.as_ref() else {
            return Ok(None);
        };
        let vectors = active
            .vectors
            .try_borrow()
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
        let Some(store) = vectors.as_ref() else {
            return Ok(None);
        };
        read(&active.similarity, store, &hash)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
    })
}

thread_local! {
    /// The similarities `pl_similarity` answers from while a `near:` query
    /// runs on this thread.
    static SIMILARITY: RefCell<Option<ActiveRanking>> =
        const { RefCell::new(None) };
}

struct ActiveRanking {
    similarity: std::sync::Arc<crate::vectors::Similarity>,
    vectors: crate::read::VectorSlot,
}

/// The similarities `pl_similarity` answers from on this thread, if any.
pub(crate) fn current_similarity() -> Option<std::sync::Arc<crate::vectors::Similarity>> {
    SIMILARITY.with(|similarity| similarity.borrow().as_ref().map(|s| s.similarity.clone()))
}

/// Count caches bind the active vector snapshot and query vector.
pub(crate) fn similarity_count_inputs() -> Option<(String, i64, usize, [u8; 32])> {
    SIMILARITY.with(|similarity| {
        similarity.borrow().as_ref().map(|similarity| {
            let (key, revision, dims, query) = similarity.similarity.count_inputs();
            (key.to_owned(), revision, dims, *query.as_bytes())
        })
    })
}

/// Runs `f` with `pl_similarity` answering from `similarity`; the previous
/// answer source comes back afterwards, also when `f` panics.
pub(crate) fn with_similarity<T>(
    similarity: std::sync::Arc<crate::vectors::Similarity>,
    vectors: crate::read::VectorSlot,
    f: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<ActiveRanking>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            SIMILARITY.with(|s| *s.borrow_mut() = previous);
        }
    }
    let _restore: Restore = Restore(SIMILARITY.with(|s| {
        s.borrow_mut().replace(ActiveRanking {
            similarity,
            vectors,
        })
    }));
    f()
}

/// `pl_percentile(x, p)` and `pl_integer_percentile(x, p)`: the nearest-rank
/// p-th percentile of the known values (unknown ones are left out, as in
/// `avg`); NULL when none is known. The integer form compares integers
/// (money in nano-USD), so values above 2^53 keep every digit.
struct Percentile<T> {
    order: fn(&T, &T) -> std::cmp::Ordering,
}

fn percentile_out_of_range(p: impl std::fmt::Display) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(format!("percentile {p} lies outside 0 to 100").into())
}

impl<T> rusqlite::functions::Aggregate<(Vec<T>, u64), Option<T>> for Percentile<T>
where
    T: rusqlite::types::FromSql
        + rusqlite::types::ToSql
        + Copy
        + std::panic::RefUnwindSafe
        + std::panic::UnwindSafe
        + 'static,
{
    fn init(&self, _: &mut Context<'_>) -> rusqlite::Result<(Vec<T>, u64)> {
        Ok((vec![], 50_000))
    }

    fn step(&self, ctx: &mut Context<'_>, acc: &mut (Vec<T>, u64)) -> rusqlite::Result<()> {
        if let Some(x) = ctx.get::<Option<T>>(0)? {
            acc.0.push(x);
        }
        // Kept in thousandths of a percent: a whole percentile ranks
        // exactly, a fractional one at its thousandth rounded up.
        // A percentile outside 0..=100 is refused, as the shared language's
        // nearest_rank refuses it, never clamped to the nearest end.
        acc.1 = match ctx.get_raw(1) {
            rusqlite::types::ValueRef::Integer(p @ 0..=100) => p as u64 * 1000,
            rusqlite::types::ValueRef::Integer(p) => return Err(percentile_out_of_range(p)),
            _ => match ctx.get::<f64>(1)? {
                p if (0.0..=100.0).contains(&p) => (p * 1000.0).ceil() as u64,
                p => return Err(percentile_out_of_range(p)),
            },
        };
        Ok(())
    }

    fn finalize(
        &self,
        _: &mut Context<'_>,
        acc: Option<(Vec<T>, u64)>,
    ) -> rusqlite::Result<Option<T>> {
        let Some((mut values, p)) = acc else {
            return Ok(None);
        };
        if values.is_empty() {
            return Ok(None);
        }
        values.sort_by(self.order);
        // The rank is exact integer arithmetic: a float product such as
        // 0.07 * 100 rounds up a rank too far.
        let rank = (p * values.len() as u64).div_ceil(100_000).max(1);
        Ok(Some(
            values[usize::try_from(rank)
                .unwrap_or(usize::MAX)
                .min(values.len())
                - 1],
        ))
    }
}

fn decompress(ctx: &Context<'_>, i: usize) -> rusqlite::Result<Option<Vec<u8>>> {
    let Some(packed) = ctx.get::<Option<Vec<u8>>>(i)? else {
        return Ok(None);
    };
    crate::encoding::unpack_bytes(&packed)
        .map(Some)
        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
}

/// The pool retains the functions with a physical connection. The clock
/// follows the operation, while repository comparisons follow the snapshot.
#[derive(Clone, Default)]
pub(crate) struct ReadFunctions {
    pub calendar: CalendarContext,
    snapshot: Arc<Mutex<Option<ReadSnapshot>>>,
}

struct ReadSnapshot {
    stop: crate::cancellation::Cancellation,
    limit: Option<crate::read::limit::ReadLimit>,
    scope: crate::read::scope::ReadScopeToken,
    cache: Arc<crate::read::outliers::Cache>,
    winners: Option<Arc<std::collections::HashSet<i64>>>,
}

impl ReadFunctions {
    pub(crate) fn checkout(
        &self,
        scope: crate::read::scope::ReadScopeToken,
        cache: Arc<crate::read::outliers::Cache>,
        stop: crate::cancellation::Cancellation,
        limit: Option<crate::read::limit::ReadLimit>,
    ) {
        *self.snapshot.locked() = Some(ReadSnapshot {
            stop,
            limit,
            scope,
            cache,
            winners: None,
        });
    }

    pub(crate) fn checkin(&self) {
        self.snapshot.locked().take();
    }

    pub(crate) fn end_snapshot(&self) {
        if let Some(held) = self.snapshot.locked().as_mut() {
            held.winners = None;
        }
    }

    #[allow(unsafe_code)]
    pub(crate) fn register(
        &self,
        conn: &Connection,
        archive: crate::Archive,
    ) -> rusqlite::Result<()> {
        let held = Arc::clone(&self.snapshot);
        conn.create_scalar_function(
            "pl_attachments",
            2,
            FunctionFlags::SQLITE_UTF8,
            move |ctx| {
                let id: String = ctx.get(0)?;
                let position: String = ctx.get(1)?;
                // SAFETY: the borrowed connection is used only for synchronous
                // SELECTs inside this callback, on the running statement's thread.
                let conn = unsafe { ctx.get_connection()? };
                let slot = held.locked();
                let read = slot.as_ref().expect("checked out reader");
                crate::assets::AssetRead {
                    conn: &conn,
                    archive: &archive,
                    scope: &read.scope,
                    limit: read.limit.as_ref(),
                }
                .attachments(&id, &position)
                .map_err(crate::cancellation::function_error)
            },
        )?;
        register_calendar(conn, &self.calendar)?;
        let held = Arc::clone(&self.snapshot);
        conn.create_scalar_function("pl_outlier", 1, FunctionFlags::SQLITE_UTF8, move |ctx| {
            let pk = ctx.get::<Option<i64>>(0)?;
            let mut slot = held.locked();
            let ReadSnapshot {
                stop,
                limit,
                scope,
                cache,
                winners,
            } = slot.as_mut().expect("checked out reader");
            let set = match winners {
                Some(set) => set,
                empty @ None => {
                    // A direct checkout need not run inside a request scope.
                    // SQL progress callbacks cannot interrupt a condvar wait.
                    let compare = || outlier_sessions(ctx, scope, cache);
                    let read = || match limit.as_ref() {
                        Some(limit) => limit.scope(compare),
                        None => compare(),
                    };
                    empty.insert(crate::cancellation::under(stop, read)?)
                }
            };
            // Preserve SQL IN for a missing owner, including an empty set.
            Ok(match pk {
                Some(pk) => Some(set.contains(&pk)),
                None if set.is_empty() => Some(false),
                None => None,
            })
        })
    }
}

#[allow(unsafe_code)]
fn outlier_sessions(
    ctx: &Context<'_>,
    scope: &crate::read::scope::ReadScopeToken,
    cache: &crate::read::outliers::Cache,
) -> rusqlite::Result<Arc<std::collections::HashSet<i64>>> {
    // SAFETY: this synchronous SELECT stays on the calling thread, inside
    // this callback, using the reader's transaction and price functions.
    let conn = unsafe { ctx.get_connection()? };
    cache
        .compare(&conn, scope)
        .map_err(crate::cancellation::function_error)
}

/// One connection's calendar scope. Cached statements consult this scope at
/// execution, and nested reads restore the preceding resolved setting.
#[derive(Clone, Default)]
pub(crate) struct CalendarContext(Arc<Mutex<Vec<DaySetting>>>);
impl CalendarContext {
    pub(crate) fn with_clock<T>(&self, clock: &Clock, f: impl FnOnce() -> T) -> T {
        struct Restore(CalendarContext);
        impl Drop for Restore {
            fn drop(&mut self) {
                self.0.0.lock().expect("calendar scope lock").pop();
            }
        }
        self.0
            .lock()
            .expect("calendar scope lock")
            .push(clock.day.clone());
        let _restore: Restore = Restore(self.clone());
        f()
    }
}
fn register_calendar(conn: &Connection, context: &CalendarContext) -> rusqlite::Result<()> {
    use crate::calendar::*;
    for (name, label) in [
        (
            "pl_day",
            day_label as fn(&DaySetting, i64) -> crate::Result<String>,
        ),
        ("pl_week", week_label),
        ("pl_month", month_label),
        ("pl_weekday", weekday_label),
        ("pl_month_day", month_day_label),
    ] {
        register_calendar_value(conn, context, name, label)?;
    }
    register_calendar_value(conn, context, "pl_hour", hour_number)?;
    register_calendar_value(conn, context, "pl_year", year_number)
}

/// One calendar function of an instant, read on the logical day of the
/// operation's clock; NULL for an unknown instant.
fn register_calendar_value<T: rusqlite::ToSql + 'static>(
    conn: &Connection,
    context: &CalendarContext,
    name: &str,
    value: fn(&DaySetting, i64) -> crate::Result<T>,
) -> rusqlite::Result<()> {
    let context = context.clone();
    conn.create_scalar_function(name, 1, FunctionFlags::SQLITE_UTF8, move |ctx| {
        let Some(ms) = ctx.get::<Option<i64>>(0)? else {
            return Ok(None);
        };
        let day = context
            .0
            .lock()
            .expect("calendar scope lock")
            .last()
            .cloned()
            .ok_or_else(|| {
                rusqlite::Error::UserFunctionError(
                    "calendar functions require an explicit operation clock".into(),
                )
            })?;
        value(&day, ms)
            .map(Some)
            .map_err(|error| rusqlite::Error::UserFunctionError(Box::new(error)))
    })
}

#[cfg(test)]
mod tests;

mod aggregates;
mod extension_states;
mod page_slots;
mod references;
mod temporal;
