//! Paid vectors and what was paid for them, as their records state them and
//! as vectors.db keeps them.

use super::container::values;
use super::graph::Contents;
use super::records::{Extent, ProviderCall, QueryVector, Record, Vector, VectorFailure};
use super::{Outcome, malformed};
use crate::row::{Rows as _, row};
use crate::vectors::{Vectors, raise_revision};
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use std::ops::ControlFlow;

/// Values laid in one blob, at most, unless one vector is longer.
const VALUES_BYTES: usize = 4 << 20;

row! {
    struct VectorRow {
        text_hash: [u8; 32],
        embedding_key: String,
        chunk: i64,
        chunk_chars: i64,
        dims: i64,
        vector: Vec<u8>,
        embedded_at: i64,
    }
    statements {
        const ALL = "SELECT text_hash, embedding_key, chunk, chunk_chars, dims, vector, embedded_at
            FROM vectors.vector ORDER BY id";
    }
}

row! {
    struct QueryVectorRow {
        text_hash: [u8; 32],
        embedding_key: String,
        vector: Vec<u8>,
        embedded_at: i64,
    }
    statements {
        const ALL = "SELECT text_hash, embedding_key, vector, embedded_at
            FROM vectors.query_vector ORDER BY embedding_key, text_hash";
    }
}

row! {
    struct FailureRow {
        text_hash: [u8; 32],
        embedding_key: String,
        error: String,
        failed_at: i64,
    }
    statements {
        const ALL = "SELECT text_hash, embedding_key, error, failed_at
            FROM vectors.vector_failure ORDER BY text_hash, embedding_key";
        const OF = "SELECT text_hash, embedding_key, error, failed_at
            FROM vectors.vector_failure WHERE text_hash = ?1 AND embedding_key = ?2";
    }
}

row! {
    struct CallRow {
        recorder: String,
        sequence: i64,
        sent_at: i64,
        provider: String,
        model: String,
        input_type: String,
        inputs: i64,
        tokens: i64,
        reported: bool,
        free_tokens: i64,
        cost_nusd: i64,
    }
    statements {
        const ALL = "SELECT recorder, sequence, sent_at, provider, model, input_type, inputs, tokens,
                reported, free_tokens, cost_nusd
            FROM vectors.provider_call ORDER BY recorder, sequence";
        const OF = "SELECT recorder, sequence, sent_at, provider, model, input_type, inputs, tokens,
                reported, free_tokens, cost_nusd
            FROM vectors.provider_call WHERE recorder = ?1 AND sequence = ?2";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<VectorRow>();
    check.row::<QueryVectorRow>();
    check.row::<FailureRow>();
    check.row::<CallRow>();
}

impl CallRow {
    fn record(self) -> ProviderCall {
        ProviderCall {
            recorder: self.recorder,
            sequence: self.sequence,
            sent_at: self.sent_at,
            provider: self.provider,
            model: self.model,
            input_type: self.input_type,
            inputs: self.inputs,
            tokens: self.tokens,
            reported: self.reported,
            free_tokens: self.free_tokens,
            cost_nusd: self.cost_nusd,
        }
    }
}

/// The values of the vectors admitted together, read from the pack one blob
/// at a time, as an export lays them.
#[derive(Default)]
pub(super) struct Values {
    open: Option<(BlobHash, Vec<u8>)>,
}

impl Values {
    pub(super) fn of(&mut self, contents: &Contents, range: Extent) -> Result<Vec<u8>> {
        let Extent(blob, start, length) = range;
        if self.open.as_ref().is_none_or(|(held, _)| *held != blob) {
            self.open = None;
            let catalog = contents.blob_at(blob)?;
            self.open = Some((blob, values(&contents.pack, &catalog)?));
        }
        let (_, bytes) = self.open.as_ref().expect("the blob just read");
        bytes
            .get(start as usize..(start + length) as usize)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| malformed(format!("blob {blob}"), "it ends before a vector does"))
    }
}

/// A record for vectors.db with the values it names.
pub(super) type Given = (Record, Option<Vec<u8>>);

/// Admits records in one commit. A vector already here stays, whatever
/// another purchase of the same text returned.
pub(super) fn admit(vectors: &Vectors, records: &[Given]) -> Result<Vec<Outcome>> {
    vectors.write(|tx| {
        let outcomes = records
            .iter()
            .map(|(record, values)| match (record, values) {
                (Record::Vector(vector), Some(values)) => vector_row(tx, vector, values),
                (Record::QueryVector(vector), Some(values)) => query_row(tx, vector, values),
                (Record::VectorFailure(failure), None) => failure_row(tx, failure),
                (Record::ProviderCall(call), None) => call_row(tx, call),
                _ => Err(StoreError::internal(
                    "a record sent to another file's writer",
                )),
            })
            .collect::<Result<_>>()?;
        crate::fault::check("pack.restored", "vectors")?;
        Ok(outcomes)
    })
}

fn known(same: bool) -> Outcome {
    if same {
        Outcome::Repeated
    } else {
        Outcome::Conflicting
    }
}

fn vector_row(tx: &Connection, given: &Vector, values: &[u8]) -> Result<Outcome> {
    let address = params![
        &given.text_hash.0[..],
        given.embedding_key,
        given.chunk_chars,
        given.chunk
    ];
    let held: Option<Vec<u8>> = tx.value(
        "SELECT vector FROM vectors.vector
         WHERE text_hash = ?1 AND embedding_key = ?2 AND chunk_chars = ?3 AND chunk = ?4",
        address,
    )?;
    if let Some(held) = held {
        return Ok(known(held == values));
    }
    tx.prepare_cached(
        "INSERT INTO vectors.vector(text_hash, embedding_key, chunk_chars, chunk, dims, vector,
             embedded_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?
    .execute(params![
        &given.text_hash.0[..],
        given.embedding_key,
        given.chunk_chars,
        given.chunk,
        given.dims,
        values,
        given.embedded_at
    ])?;
    raise_revision(tx, &given.embedding_key, 1)?;
    Ok(Outcome::Accepted)
}

fn query_row(tx: &Connection, given: &QueryVector, values: &[u8]) -> Result<Outcome> {
    let held: Option<Vec<u8>> = tx.value(
        "SELECT vector FROM vectors.query_vector WHERE embedding_key = ?1 AND text_hash = ?2",
        params![given.embedding_key, &given.text_hash.0[..]],
    )?;
    if let Some(held) = held {
        return Ok(known(held == values));
    }
    tx.prepare_cached(
        "INSERT INTO vectors.query_vector(embedding_key, text_hash, vector, embedded_at)
         VALUES (?1, ?2, ?3, ?4)",
    )?
    .execute(params![
        given.embedding_key,
        &given.text_hash.0[..],
        values,
        given.embedded_at
    ])?;
    Ok(Outcome::Accepted)
}

fn failure_row(tx: &Connection, given: &VectorFailure) -> Result<Outcome> {
    let address = params![&given.text_hash.0[..], given.embedding_key];
    if let Some(held) = tx.maybe(&FailureRow::OF, address)? {
        return Ok(known(
            held.error == given.error && held.failed_at == given.failed_at,
        ));
    }
    tx.prepare_cached(
        "INSERT INTO vectors.vector_failure(text_hash, embedding_key, error, failed_at)
         VALUES (?1, ?2, ?3, ?4)",
    )?
    .execute(params![
        &given.text_hash.0[..],
        given.embedding_key,
        given.error,
        given.failed_at
    ])?;
    raise_revision(tx, &given.embedding_key, 1)?;
    Ok(Outcome::Accepted)
}

fn call_row(tx: &Connection, given: &ProviderCall) -> Result<Outcome> {
    if let Some(held) = tx.maybe(&CallRow::OF, params![given.recorder, given.sequence])? {
        return Ok(known(held.record() == *given));
    }
    tx.prepare_cached(
        "INSERT INTO vectors.provider_call(recorder, sequence, sent_at, provider, model,
             input_type, inputs, tokens, reported, free_tokens, cost_nusd)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?
    .execute(params![
        given.recorder,
        given.sequence,
        given.sent_at,
        given.provider,
        given.model,
        given.input_type,
        given.inputs,
        given.tokens,
        given.reported,
        given.free_tokens,
        given.cost_nusd
    ])?;
    Ok(Outcome::Accepted)
}

/// Gathers vectors until their values fill a blob.
#[derive(Default)]
struct Gathered {
    values: Vec<u8>,
    records: Vec<Record>,
}

impl Gathered {
    fn add(
        &mut self,
        values: &[u8],
        record: impl FnOnce(Extent) -> Record,
        write: &mut impl FnMut(&[u8], Vec<Record>) -> Result<()>,
    ) -> Result<()> {
        if self.values.len() + values.len() > VALUES_BYTES {
            self.flush(write)?;
        }
        // The blob is named when it is full.
        let range = Extent(
            BlobHash([0; 32]),
            self.values.len() as u64,
            values.len() as u64,
        );
        self.values.extend_from_slice(values);
        self.records.push(record(range));
        Ok(())
    }

    fn flush(&mut self, write: &mut impl FnMut(&[u8], Vec<Record>) -> Result<()>) -> Result<()> {
        if self.records.is_empty() {
            return Ok(());
        }
        let blob = BlobHash::of(&self.values);
        let mut records = std::mem::take(&mut self.records);
        for record in &mut records {
            if let Record::Vector(Vector { values, .. })
            | Record::QueryVector(QueryVector { values, .. }) = record
            {
                values.0 = blob;
            }
        }
        write(&self.values, records)?;
        self.values.clear();
        Ok(())
    }
}

/// A vector record as a pack that carries it is known by: without the place
/// of its values, which each pack chooses.
pub(super) fn placeless(record: &Record) -> Record {
    let mut record = record.clone();
    if let Record::Vector(Vector { values, .. }) | Record::QueryVector(QueryVector { values, .. }) =
        &mut record
    {
        *values = Extent(BlobHash([0; 32]), 0, values.2);
    }
    record
}

/// Every record of vectors.db `wanted` answers for, each time with the bytes
/// of one blob of values, which are empty for records that name none.
pub(super) fn export(
    conn: &Connection,
    wanted: impl Fn(&Record) -> Result<bool>,
    mut write: impl FnMut(&[u8], Vec<Record>) -> Result<()>,
) -> Result<()> {
    let mut gathered = Gathered::default();
    let _flow = conn.each(&VectorRow::ALL, [], |row| {
        let record = |values| {
            Record::Vector(Vector {
                text_hash: BlobHash(row.text_hash),
                embedding_key: row.embedding_key.clone(),
                chunk: row.chunk,
                chunk_chars: row.chunk_chars,
                dims: row.dims,
                values,
                embedded_at: row.embedded_at,
            })
        };
        let unplaced = Extent(BlobHash([0; 32]), 0, row.vector.len() as u64);
        if wanted(&record(unplaced))? {
            gathered.add(&row.vector, record, &mut write)?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    let _flow = conn.each(&QueryVectorRow::ALL, [], |row| {
        let record = |values| {
            Record::QueryVector(QueryVector {
                text_hash: BlobHash(row.text_hash),
                embedding_key: row.embedding_key.clone(),
                values,
                embedded_at: row.embedded_at,
            })
        };
        let unplaced = Extent(BlobHash([0; 32]), 0, row.vector.len() as u64);
        if wanted(&record(unplaced))? {
            gathered.add(&row.vector, record, &mut write)?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    gathered.flush(&mut write)?;
    let _flow = conn.each(&FailureRow::ALL, [], |row| {
        let record = Record::VectorFailure(VectorFailure {
            text_hash: BlobHash(row.text_hash),
            embedding_key: row.embedding_key,
            error: row.error,
            failed_at: row.failed_at,
        });
        if wanted(&record)? {
            write(&[], vec![record])?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    let _flow = conn.each(&CallRow::ALL, [], |row| {
        let record = Record::ProviderCall(row.record());
        if wanted(&record)? {
            write(&[], vec![record])?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(())
}
