//! BM25 over distinct live tool outputs. Contentless-delete indexes made
//! by SQLite 3.53 retain deleted row and token totals even after opening
//! and optimizing in 3.55. Use the live totals committed with the postings
//! and SQLite’s own phrase counts and document lengths.
#![allow(unsafe_code)]

use crate::{Result, StoreError};
use rusqlite::Connection;
use rusqlite::ffi;
use rusqlite::functions::FunctionFlags;
use std::ffi::{CStr, c_int, c_void};

/// Registers the ranking functions on `conn`.
pub(super) fn register(conn: &Connection) -> Result<()> {
    // SAFETY: the handle belongs to `conn`, which is open for the whole
    // call; FTS5 keeps the functions with the connection.
    unsafe {
        let api = fts5_api(conn.handle())?;
        let create = (*api)
            .xCreateFunction
            .ok_or_else(|| StoreError::internal("FTS5 cannot add functions"))?;
        if create(
            api,
            c"pl_bm25".as_ptr(),
            std::ptr::null_mut(),
            Some(bm25),
            None,
        ) != ffi::SQLITE_OK
        {
            return Err(StoreError::internal("FTS5 refused a ranking function"));
        }
    }
    conn.create_scalar_function(
        "pl_output_matches",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DIRECTONLY,
        |ctx| {
            let words = ctx.get_or_create_aux(0, |value| {
                super::prose::FullWords::new(value.as_str().map_err(StoreError::stored_data)?)
            })?;
            let id: i64 = ctx.get(1)?;
            // SAFETY: nested reads only, on the calling thread and within
            // this callback, to see the same transaction as the FTS cursor.
            let conn = unsafe { ctx.get_connection()? };
            let text =
                crate::text_rows::read(&conn, id).map_err(crate::cancellation::function_error)?;
            // A word this long that the text lacks stood in the file its
            // entry also holds.
            Ok(words.matches(&text)
                || crate::text_rows::entry_source(&conn, id)
                    .map_err(crate::cancellation::function_error)?
                    .is_some_and(|source| source.has_file()))
        },
    )?;
    Ok(())
}

/// The FTS5 API of the connection `db`.
unsafe fn fts5_api(db: *mut ffi::sqlite3) -> Result<*mut ffi::fts5_api> {
    let mut statement = std::ptr::null_mut();
    // SAFETY: `db` is an open connection; the statement is finalized before
    // returning, and the bound pointer outlives the step that fills it.
    unsafe {
        let code = ffi::sqlite3_prepare_v2(
            db,
            c"SELECT fts5(?1)".as_ptr(),
            -1,
            &mut statement,
            std::ptr::null_mut(),
        );
        if code != ffi::SQLITE_OK {
            return Err(StoreError::internal("FTS5 is not available"));
        }
        let mut api: *mut ffi::fts5_api = std::ptr::null_mut();
        ffi::sqlite3_bind_pointer(
            statement,
            1,
            (&mut api as *mut *mut ffi::fts5_api).cast(),
            c"fts5_api_ptr".as_ptr(),
            None,
        );
        ffi::sqlite3_step(statement);
        ffi::sqlite3_finalize(statement);
        if api.is_null() {
            return Err(StoreError::internal("FTS5 is not available"));
        }
        Ok(api)
    }
}

/// One phrase's BM25 contribution, shared by prose and tool output.
pub(super) fn contribution(idf: f64, frequency: f64, length: f64, average: f64) -> f64 {
    const K1: f64 = 1.2;
    const B: f64 = 0.75;
    idf * ((frequency * (K1 + 1.0)) / (frequency + K1 * (1.0 - B + B * length / average)))
}

/// How much a phrase held by `hits` of `rows` entries tells them apart.
pub(super) fn idf(rows: i64, hits: i64) -> f64 {
    let idf = (((rows - hits) as f64 + 0.5) / (hits as f64 + 0.5)).ln();
    if idf <= 0.0 { 1e-6 } else { idf }
}

/// What one statement's `pl_bm25` computes once: each phrase's IDF and the
/// average row length, from live postings and totals.
struct Bm25Statistics {
    idf: Vec<f64>,
    average: f64,
    frequency: Vec<f64>,
    prefix: Option<Prefix>,
}

/// For one phrase, its contribution decreases with document length.
/// Even a zero-length text matching once cannot beat this ceiling.
/// Once the prefix is full of strictly better hits, further single
/// matches cannot supply either a row or the boundary score.
struct Prefix {
    ceiling: f64,
    remaining: i64,
    last: i64,
}

unsafe extern "C" fn drop_prepared(data: *mut c_void) {
    // SAFETY: the pointer was made by `Box::into_raw` in `bm25` and SQLite
    // frees it once.
    drop(unsafe { Box::from_raw(data.cast::<Bm25Statistics>()) });
}

unsafe fn fail(ctx: *mut ffi::sqlite3_context, message: &CStr) {
    // SAFETY: `ctx` is the context of the running call.
    unsafe { ffi::sqlite3_result_error(ctx, message.as_ptr(), -1) };
}

/// Fails the call for a full-text call that returned `code`. A read stopped
/// at its deadline or cancelled interrupts whatever statement is running,
/// the index's own included: that stays an interrupt, so the caller sees a
/// stopped read and not unreadable stored data.
unsafe fn fail_from(ctx: *mut ffi::sqlite3_context, code: c_int, message: &CStr) {
    // SAFETY: `ctx` is the context of the running call.
    unsafe {
        if code == ffi::SQLITE_INTERRUPT {
            ffi::sqlite3_result_error_code(ctx, code);
        } else {
            fail(ctx, message);
        }
    }
}

/// `pl_bm25(table, expression, entries, tokens, prefix)`. A scoped search probes
/// rowids one by one. FTS5 clears its cursor data on each probe, so keep
/// phrase weights on the bound expression for this statement instead.
unsafe extern "C" fn bm25(
    api: *const ffi::Fts5ExtensionApi,
    fts: *mut ffi::Fts5Context,
    ctx: *mut ffi::sqlite3_context,
    count: c_int,
    values: *mut *mut ffi::sqlite3_value,
) {
    // SAFETY: FTS5 calls this with its API, the query's context and the
    // call's arguments, all valid for the duration of the call.
    unsafe {
        let api = &*api;
        let (Some(query_phrase), Some(phrases), Some(inst_count), Some(inst), Some(column_size)) = (
            api.xQueryPhrase,
            api.xPhraseCount,
            api.xInstCount,
            api.xInst,
            api.xColumnSize,
        ) else {
            return fail(ctx, c"FTS5 lacks a function pl_bm25 needs");
        };
        if count != 4 {
            return fail(ctx, c"pl_bm25 needs the expression, live totals and prefix");
        }
        let cached = ffi::sqlite3_get_auxdata(ctx, 1).cast::<Bm25Statistics>();
        let mut fresh = None;
        let prepared = if let Some(cached) = cached.as_mut() {
            cached
        } else {
            let rows = ffi::sqlite3_value_int64(*values.add(1));
            let tokens = ffi::sqlite3_value_int64(*values.add(2));
            let phrase_count = phrases(fts);
            let mut weights = Vec::new();
            for phrase in 0..phrase_count {
                let mut hits = 0i64;
                let code =
                    query_phrase(fts, phrase, (&mut hits as *mut i64).cast(), Some(count_row));
                if code != ffi::SQLITE_OK {
                    return fail_from(ctx, code, c"pl_bm25 could not count a phrase");
                }
                weights.push(idf(rows, hits));
            }
            let average = tokens as f64 / rows as f64;
            let remaining = ffi::sqlite3_value_int64(*values.add(3));
            let prefix = match weights.as_slice() {
                [weight] if remaining > 0 => Some(Prefix {
                    ceiling: contribution(*weight, 1.0, 0.0, average),
                    remaining,
                    last: i64::MIN,
                }),
                _ => None,
            };
            fresh.insert(Bm25Statistics {
                prefix,
                frequency: vec![0.0; weights.len()],
                idf: weights,
                average,
            })
        };
        prepared.frequency.fill(0.0);
        let mut instances = 0;
        let code = inst_count(fts, &mut instances);
        if code != ffi::SQLITE_OK {
            return fail_from(ctx, code, c"pl_bm25 could not read the row's matches");
        }
        if let [frequency] = prepared.frequency.as_mut_slice() {
            if instances == 1 && prepared.prefix.as_ref().is_some_and(|p| p.remaining == 0) {
                // SQL discards this row before it can expose a rank.
                ffi::sqlite3_result_double(ctx, 0.0);
                return;
            }
            *frequency = f64::from(instances);
        } else {
            for i in 0..instances {
                let (mut phrase, mut column, mut offset) = (0, 0, 0);
                let code = inst(fts, i, &mut phrase, &mut column, &mut offset);
                if code != ffi::SQLITE_OK {
                    return fail_from(ctx, code, c"pl_bm25 could not read the row's matches");
                }
                if let Some(frequency) = prepared.frequency.get_mut(phrase as usize) {
                    *frequency += 1.0;
                }
            }
        }
        let mut length = 0;
        let code = column_size(fts, -1, &mut length);
        if code != ffi::SQLITE_OK {
            return fail_from(ctx, code, c"pl_bm25 could not read the row's length");
        }
        let d = f64::from(length);
        let mut score = 0.0;
        for (idf, frequency) in prepared.idf.iter().zip(&prepared.frequency) {
            score += contribution(*idf, *frequency, d, prepared.average);
        }
        if let Some(prefix) = &mut prepared.prefix
            && prefix.remaining > 0
            && score > prefix.ceiling
            && let Some(rowid) = api.xRowid
        {
            // Re-evaluating an expression must never count one text twice.
            let id = rowid(fts);
            if id > prefix.last {
                prefix.last = id;
                prefix.remaining -= 1;
            }
        }
        ffi::sqlite3_result_double(ctx, -score);
        if let Some(fresh) = fresh {
            // SQLite may discard the data immediately. Transfer ownership
            // only after the last use in this call.
            ffi::sqlite3_set_auxdata(
                ctx,
                1,
                Box::into_raw(Box::new(fresh)).cast(),
                Some(drop_prepared),
            );
        }
    }
}

unsafe extern "C" fn count_row(
    _api: *const ffi::Fts5ExtensionApi,
    _fts: *mut ffi::Fts5Context,
    rows: *mut c_void,
) -> c_int {
    // SAFETY: `rows` is the counter `bm25` passed to xQueryPhrase.
    unsafe { *rows.cast::<i64>() += 1 };
    ffi::SQLITE_OK
}
