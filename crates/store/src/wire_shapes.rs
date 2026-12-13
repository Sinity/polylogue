//! Wire shape observations from the parser's existing full-depth walk.
//!
//! A parse's coverage and counts commit with its parsed rows. The saved
//! cursor accepts each byte range once; a new parse version gets separate
//! rows. Occurrences state order, identity and optional time.
#[cfg(test)]
use crate::ParsePart;
use crate::writer::PreparedPart;
use crate::{OptionExt as _, ResultExt as _};
use crate::{Result, StoreError};
use polylogue_model::WireShape;
use polylogue_model::batch::{ExportCursor, ExportDeliverySource, ReadRange};
mod export;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The commit that confirmed the parse's source. Sequence is the inputs.db
/// commit order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ParseCommit {
    pub sequence: i64,
    pub id: Option<String>,
    pub observation: Option<String>,
    pub observed_at_ms: Option<i64>,
}

/// The committed source described by this parse step. Time may be unknown;
/// occurrence order decides even when observation clocks disagree.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub input_pk: i64,
    pub input: &'a str,
    pub format: &'a str,
    pub chain: i64,
    pub length: u64,
    pub commit_sequence: i64,
    pub commit_id: Option<&'a str>,
    pub observation: Option<&'a str>,
    pub observed_at_ms: Option<i64>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Occurrence {
    pub commit_number: i64,
    pub id: Option<String>,
    pub input: String,
    pub chain: i64,
    pub covered: ReadRange,
    pub observation: Option<String>,
    pub observed_at: Option<i64>,
}
impl From<Source<'_>> for Occurrence {
    fn from(source: Source<'_>) -> Self {
        Self {
            commit_number: source.commit_sequence,
            id: source.commit_id.map(str::to_owned),
            input: source.input.to_owned(),
            chain: source.chain,
            covered: ReadRange::Bytes {
                start: 0,
                end: source.length,
            },
            observation: source.observation.map(str::to_owned),
            observed_at: source.observed_at_ms,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TypeObservation {
    pub count: u64,
    pub first: Occurrence,
    pub last: Occurrence,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PathShape {
    pub format: String,
    pub parse_version: String,
    pub record_kind: String,
    pub path: String,
    pub table: Option<String>,
    pub parses: u64,
    pub types: BTreeMap<String, TypeObservation>,
    pub expected: Vec<String>,
    pub dynamic_map: bool,
    pub known_kinds: Vec<String>,
    pub unknown_kind_count: u64,
    pub unknown_table_count: u64,
    pub unused_count: u64,
    pub first: Occurrence,
    pub last: Occurrence,
    pub complete_presence: Option<Occurrence>,
    pub present_in_latest: bool,
}
impl PathShape {
    /// The record kind this path belongs to, within its format, version and table.
    fn record_key(&self) -> (String, String, String, Option<String>) {
        (
            self.format.clone(),
            self.parse_version.clone(),
            self.record_kind.clone(),
            self.table.clone(),
        )
    }
}

polylogue_model::stored_names! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub enum ParseStatus {
        Complete => "complete",
        Incomplete => "incomplete",
        Partial => "partial",
        Unreadable => "unreadable",
        Refused => "refused",
        Failed => "failed",
        Unknown => "unknown",
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ParseTotals {
    pub format: String,
    pub parse_version: String,
    pub parses: u64,
    pub inputs: u64,
    pub current_parses: u64,
    pub states: BTreeMap<ParseStatus, u64>,
    pub parsed_bytes: u64,
    pub known_source_bytes: u64,
    pub unknown_lengths: u64,
    pub first: Option<Occurrence>,
    pub last: Option<Occurrence>,
}
impl ParseTotals {
    pub fn status(&self) -> ParseStatus {
        if self.states.len() == 1 {
            self.states
                .keys()
                .next()
                .copied()
                .unwrap_or(ParseStatus::Unknown)
        } else {
            ParseStatus::Incomplete
        }
    }
}
/// Reads the active parses of each chain by default; history is an explicit request.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scope<'a> {
    pub format: Option<&'a str>,
    pub parse_version: Option<&'a str>,
    pub history: bool,
}
impl<'a> Scope<'a> {
    pub fn current(format: Option<&'a str>) -> Self {
        Self {
            format,
            parse_version: None,
            history: false,
        }
    }
    pub fn history(format: Option<&'a str>, parse_version: Option<&'a str>) -> Self {
        Self {
            format,
            parse_version,
            history: true,
        }
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    NewPath,
    TypeChanged,
    StoppedField,
    UnknownKind,
    UnknownTable,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DriftReason {
    /// Present bytes directly establish a new path or a declaration mismatch.
    Seen,
    /// An absence in comparable complete records does not establish that an
    /// optional field was removed from the provider's format.
    MaybeOptional,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Drift {
    pub kind: Kind,
    pub shape: PathShape,
    pub coverage: ParseStatus,
    pub reason: DriftReason,
    pub compared_with: Vec<ParseTotals>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Report {
    pub shapes: Vec<PathShape>,
    pub drift: Vec<Drift>,
    pub coverage: Vec<ParseTotals>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct ChainParse {
    input: String,
    parsed_to: u64,
    length: u64,
    /// The last step read through the end of the bytes it was given.
    reached_end: bool,
    /// The input was refused by its origin's shape check.
    #[serde(default)]
    refused: bool,
    unreadable: u64,
    prefix_missing: bool,
    first: Occurrence,
    last: Occurrence,
    last_start: u64,
    last_end: u64,
    last_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    export_cursor: Option<ExportCursor>,
    #[serde(default)]
    refused_export: bool,
    /// The latest occurrence at which this parse, since its last reset,
    /// covered its whole source: a path counted now and first seen at or
    /// before it was present in a complete parse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    completed: Option<Occurrence>,
    /// The latest completion before the last reset: a path the reset left
    /// uncounted and last seen at or before it was present in a complete parse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    completed_before_reset: Option<Occurrence>,
}
const FIND_OCCURRENCE: &str = "SELECT position FROM field_shape_occurrence
    WHERE input_pk=?1 AND chain=?2 AND parser_version=?3 AND occurrence=?4";

/// The number of an occurrence among its parse's occurrences, numbered from 1 in
/// the order they were first cited.
fn occurrence_number(
    tx: &Connection,
    source: Source<'_>,
    version: &str,
    occurrence: &Occurrence,
) -> Result<i64> {
    let json = serde_json::to_string(occurrence)?;
    let key = params![source.input_pk, source.chain, version, json];
    if let Some(number) = tx
        .prepare_cached(FIND_OCCURRENCE)?
        .query_row(key, |row| row.get(0))
        .optional()?
    {
        return Ok(number);
    }
    Ok(tx
        .prepare_cached("INSERT INTO field_shape_occurrence(input_pk,chain,parser_version,position,occurrence) SELECT ?1,?2,?3,coalesce(max(position),0)+1,?4 FROM field_shape_occurrence WHERE input_pk=?1 AND chain=?2 AND parser_version=?3 RETURNING position")?
        .query_row(key, |row| row.get(0))?)
}

impl ChainParse {
    /// Records that the parse now covers its whole source.
    fn complete(&mut self, source: Source<'_>, occurrence: &Occurrence) {
        self.completed = Some(if matches!(occurrence.covered, ReadRange::Bytes { .. }) {
            Occurrence::from(source)
        } else {
            occurrence.clone()
        });
    }

    fn status(&self) -> ParseStatus {
        if self.unreadable > 0 {
            ParseStatus::Unreadable
        } else if self.refused {
            ParseStatus::Refused
        } else if self.reached_end && !self.prefix_missing && self.parsed_to >= self.length {
            ParseStatus::Complete
        } else {
            ParseStatus::Partial
        }
    }
}

/// The observations to update if this step writes rows. A reset keeps
/// historical occurrences even when its old cursor cannot be used.
pub(crate) struct CheckedPart {
    previous: Option<ChainParse>,
}

/// Check the callback once before either the rows or their counts change.
/// None means this export delivery is already committed.
pub(crate) fn check_part(
    tx: &Connection,
    input: &str,
    chain: i64,
    length: u64,
    step: &PreparedPart,
) -> Result<Option<CheckedPart>> {
    let stored = tx
        .prepare_cached(concat!(
            "SELECT w.state, w.active AND NOT EXISTS (
                 SELECT 1 FROM parse_state p WHERE p.input_pk=w.input_pk AND p.chain=w.chain
                 AND ",
            crate::parse_state::checkpoint_version!(),
            "<>?3)
             FROM field_shape_parse w JOIN input_key i ON i.pk=w.input_pk
             WHERE i.id=?1 AND w.chain=?2 AND w.parser_version=?3"
        ))?
        .query_row(params![input, chain, step.parse_version], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?))
        })
        .optional()?;
    let (previous, reusable) = match stored {
        Some((json, reusable)) => (Some(serde_json::from_str(&json)?), reusable),
        None => (None, false),
    };
    if !export::accept(previous.as_ref().filter(|_| reusable), length, step)? {
        return Ok(None);
    }
    Ok(Some(CheckedPart { previous }))
}

/// Apply before or after the parse checkpoint, in the same transaction.
/// A complete reset replaces current counts, keeping first/last occurrences and
/// the rows of older parse versions. A step that ends inside the committed
/// frontier is ignored as already counted (only the last range's hash is kept,
/// so its bytes are not compared); a step that starts inside the frontier and
/// extends past it, or repeats the last range with different bytes, fails.
#[cfg(test)]
fn apply(tx: &Connection, source: Source<'_>, step: &ParsePart) -> Result<()> {
    let step = &step.clone().prepare(|_| Ok(None))?;
    if let Some(accepted) = check_part(tx, source.input, source.chain, source.length, step)? {
        apply_accepted(tx, source, step, accepted, false)?;
    }
    Ok(())
}

pub(crate) fn apply_accepted(
    tx: &Connection,
    source: Source<'_>,
    step: &PreparedPart,
    CheckedPart { previous }: CheckedPart,
    replacement: bool,
) -> Result<()> {
    // Only a whole-chain byte replacement can restart the aggregate.
    if replacement && (!step.reset || step.delivery.is_some()) {
        return Err(StoreError::internal(
            "wire replacement requires its first reset step",
        ));
    }
    // A failed parse observed no records; its standing is the parse state's.
    if step
        .failure
        .as_ref()
        .is_some_and(|failure| failure.kind != polylogue_model::ChainFailureKind::Refused)
    {
        if step.reset {
            // It starts the chain over: the shapes the parse before it
            // counted are those of an earlier parse, as after a parse by
            // another parser version.
            tx.prepare_cached(
                "UPDATE field_shape_parse SET active=0 WHERE input_pk=?1 AND chain=?2 AND active=1",
            )?
            .execute(params![source.input_pk, source.chain])?;
        }
        return Ok(());
    }
    if step.parsed_upto < step.start || step.parsed_upto > source.length {
        return Err(StoreError::internal(
            "wire step lies outside its committed source",
        ));
    }
    let mut occurrence = Occurrence::from(source);
    occurrence.covered = match step.delivery {
        Some(delivery) => ReadRange::Export {
            source: delivery.source,
        },
        None => ReadRange::Bytes {
            start: step.start,
            end: step.parsed_upto,
        },
    };
    let export_delivery = step.delivery.is_some();
    let reset = if export_delivery {
        step.reset
    } else {
        step.reset || step.start == 0
    };
    let unreadable = step
        .counts
        .unreadable
        .values()
        .copied()
        .try_fold(0u64, add)?;
    let hash = if let Some(delivery) = step.delivery {
        delivery.body_hash.to_string()
    } else {
        blake3::hash(&serde_json::to_vec(&(
            step.start,
            step.parsed_upto,
            reset,
            &step.counts.wire_shapes,
            step.counts.records,
            unreadable,
        ))?)
        .to_hex()
        .to_string()
    };
    // The observations are of the parse's rows and follow them. A step
    // from the chain's first byte that ends before the observations do
    // starts the parse again: the row writer drops the chain's rows and
    // takes its parse position back to this step's end, so the observations
    // start again here too. Taken as seen already, they would stay ahead of
    // the rows they describe.
    let restarts = step.reset
        && previous
            .as_ref()
            .is_some_and(|old| step.parsed_upto < old.parsed_to);
    let duplicate = !replacement
        && !export_delivery
        && !restarts
        && previous.as_ref().is_some_and(|old| {
            step.parsed_upto <= old.parsed_to
                && (step.parsed_upto < old.parsed_to
                    || step.start != old.last_start
                    || hash == old.last_hash)
        });
    if let Some(old) = &previous
        && !export_delivery
        && !replacement
        && step.parsed_upto == old.last_end
        && step.start == old.last_start
        && hash != old.last_hash
    {
        return Err(StoreError::internal(
            "the same wire source range has different observations under one parse version",
        ));
    }
    if duplicate {
        if let Some(mut old) = previous {
            let prefix_missing = !step.reset && old.prefix_missing;
            let coverage_changed = prefix_missing != old.prefix_missing;
            old.prefix_missing = prefix_missing;
            let at_checkpoint = step.parsed_upto == old.parsed_to;
            let reaches_end = step.at_end && step.parsed_upto >= source.length;
            // A partial append can move the observed end without adding
            // a record. Keep the previous completion and update the length
            // inspected by this parse, without letting a retry shrink it.
            let inspected_more = at_checkpoint && step.at_end && source.length > old.length;
            if coverage_changed
                || inspected_more
                || (at_checkpoint && reaches_end && !old.reached_end)
            {
                if (reaches_end || inspected_more) && !old.refused {
                    old.reached_end = true;
                }
                old.length = old.length.max(source.length);
                old.last = occurrence.clone();
                if old.status() == ParseStatus::Complete {
                    old.complete(source, &occurrence);
                }
                tx.prepare_cached("UPDATE field_shape_parse SET state=?4 WHERE input_pk=?1 AND chain=?2 AND parser_version=?3")?.execute(params![source.input_pk,source.chain,step.parse_version,serde_json::to_string(&old)?])?;
            }
        }
        return Ok(());
    }
    let export_refusal = export_delivery && export::is_refusal(step);
    let mut chain_parse = ChainParse {
        input: source.input.to_owned(),
        parsed_to: step.parsed_upto,
        length: source.length,
        reached_end: step.at_end && step.failure.is_none(),
        refused: step.failure.is_some(),
        prefix_missing: if reset {
            false
        } else {
            previous.as_ref().is_none_or(|old| {
                old.prefix_missing || (!export_delivery && step.start != old.parsed_to)
            })
        },
        unreadable,
        first: if export_delivery && step.reset {
            occurrence.clone()
        } else {
            previous
                .as_ref()
                .map_or_else(|| occurrence.clone(), |old| old.first.clone())
        },
        last: occurrence.clone(),
        last_start: step.start,
        last_end: step.parsed_upto,
        last_hash: hash,
        refused_export: export_refusal,
        completed: previous
            .as_ref()
            .filter(|_| !reset)
            .and_then(|old| old.completed.clone()),
        completed_before_reset: previous.as_ref().and_then(|old| {
            if reset {
                old.completed
                    .clone()
                    .or_else(|| old.completed_before_reset.clone())
            } else {
                old.completed_before_reset.clone()
            }
        }),
        export_cursor: if export_refusal {
            None
        } else {
            step.delivery
                .as_ref()
                .map(|delivery| delivery.cursor())
                .transpose()
                .map_err(crate::StoreError::internal)?
        },
    };
    if let Some(old) = &previous
        && !reset
    {
        chain_parse.unreadable = add(old.unreadable, chain_parse.unreadable)?;
    }
    // A missing prefix is incomplete even if this suffix reached EOF.
    if previous.is_none() && step.start != 0 && !step.reset && !export_delivery {
        chain_parse.reached_end = false;
    }
    if chain_parse.status() == ParseStatus::Complete {
        chain_parse.complete(source, &occurrence);
    }
    tx.prepare_cached(
        "UPDATE field_shape_parse SET active=0 WHERE input_pk=?1 AND chain=?2 AND active=1",
    )?
    .execute(params![source.input_pk, source.chain])?;
    tx.prepare_cached("INSERT INTO field_shape_parse(input_pk,chain,parser_version,origin,active,state) VALUES (?1,?2,?3,?4,1,?5) ON CONFLICT(input_pk,chain,parser_version) DO UPDATE SET origin=excluded.origin,active=1,state=excluded.state")?.execute(params![source.input_pk,source.chain,step.parse_version,source.format,serde_json::to_string(&chain_parse)?])?;
    if !reset && step.counts.wire_shapes.is_empty() {
        return Ok(());
    }
    let parse_key = params![source.input_pk, source.chain, step.parse_version];
    let stored: String = tx
        .prepare_cached(
            "SELECT shapes FROM field_shape_parse WHERE input_pk=?1 AND chain=?2 AND parser_version=?3",
        )?
        .query_row(parse_key, |row| row.get(0))?;
    let mut shapes: BTreeMap<(String, String, String), PackedShape> =
        serde_json::from_str::<Vec<PackedShape>>(&stored)?
            .into_iter()
            .map(|shape| ((shape.k.clone(), shape.p.clone(), shape.t.clone()), shape))
            .collect();
    if reset {
        // A reset replaces the counts; where each path was first and last
        // seen stays.
        for shape in shapes.values_mut() {
            shape.uk = 0;
            shape.ut = 0;
            shape.u = 0;
            for counted in shape.ty.values_mut() {
                counted.0 = 0;
            }
        }
    }
    if !step.counts.wire_shapes.is_empty() {
        let number = occurrence_number(tx, source, &step.parse_version, &occurrence)?;
        let mut declared = Vec::with_capacity(step.counts.wire_shapes.len());
        for observation in step.counts.wire_shapes.values() {
            validate(observation)?;
            let table_key = serde_json::to_string(&observation.table)?;
            let shape = shapes
                .entry((
                    observation.record_kind.clone(),
                    observation.path.clone(),
                    table_key.clone(),
                ))
                .or_insert_with(|| PackedShape {
                    k: observation.record_kind.clone(),
                    p: observation.path.clone(),
                    t: table_key.clone(),
                    f: number,
                    ..PackedShape::default()
                });
            shape.uk = shape
                .uk
                .checked_add(stored_count(observation.unknown_kind_count)?)
                .ok_or_else(overflow)?;
            shape.ut = shape
                .ut
                .checked_add(stored_count(observation.unknown_table_count)?)
                .ok_or_else(overflow)?;
            shape.u = shape
                .u
                .checked_add(stored_count(observation.unused_count)?)
                .ok_or_else(overflow)?;
            shape.l = number;
            for (json_type, &count) in &observation.types {
                if count == 0 {
                    continue;
                }
                let counted = shape
                    .ty
                    .entry(json_type.clone())
                    .or_insert((0, number, number));
                counted.0 = counted
                    .0
                    .checked_add(stored_count(count)?)
                    .ok_or_else(overflow)?;
                counted.2 = number;
            }
            declared.push((observation, table_key));
        }
        declare(tx, source.format, &step.parse_version, &declared)?;
    }
    let packed: Vec<&PackedShape> = shapes.values().collect();
    tx.prepare_cached(
        "UPDATE field_shape_parse SET shapes=?4 WHERE input_pk=?1 AND chain=?2 AND parser_version=?3",
    )?
    .execute(params![
        source.input_pk,
        source.chain,
        step.parse_version,
        serde_json::to_string(&packed)?
    ])?;
    Ok(())
}

/// One path of one record kind in a chain's parse as `field_shape_parse.shapes`
/// packs it (read through the views `field_shape` and `field_shape_type`):
/// record kind, path and table key; unknown kinds, unknown tables and unused
/// counts; the positions of the occurrences it was first and last seen at;
/// and per JSON type its count and first and last positions.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
struct PackedShape {
    k: String,
    p: String,
    t: String,
    uk: i64,
    ut: i64,
    u: i64,
    f: i64,
    l: i64,
    ty: BTreeMap<String, (i64, i64, i64)>,
}

fn overflow() -> StoreError {
    StoreError::internal("a field-shape count leaves SQLite's integer range")
}

/// Records what a parse version declares about each observed path, once per
/// format; the same version declaring otherwise is refused. Reads only
/// this step's keys and inserts newly observed declarations in batches.
fn declare(
    tx: &Connection,
    format: &str,
    version: &str,
    observed: &[(&WireShape, String)],
) -> Result<()> {
    let mut stored = BTreeMap::<(String, String, String), (String, bool, String)>::new();
    {
        let keys: Vec<_> = observed
            .iter()
            .map(|(observation, table_key)| {
                (
                    observation.record_kind.as_str(),
                    observation.path.as_str(),
                    table_key.as_str(),
                )
            })
            .collect();
        let requested = serde_json::to_string(&keys)?;
        // Requested keys drive primary-key lookups, regardless of catalog size.
        let mut statement = tx.prepare_cached(
            "SELECT d.record_kind,d.path,d.table_key,d.expected,d.dynamic_map,d.known_kinds
             FROM json_each(?3) requested
             CROSS JOIN field_shape_declaration d
             WHERE d.origin=?1 AND d.parser_version=?2
               AND d.record_kind=json_extract(requested.value,'$[0]')
               AND d.path=json_extract(requested.value,'$[1]')
               AND d.table_key=json_extract(requested.value,'$[2]')",
        )?;
        let mut rows = statement.query(params![format, version, requested])?;
        while let Some(row) = rows.next()? {
            stored.insert(
                (row.get(0)?, row.get(1)?, row.get(2)?),
                (row.get(3)?, row.get(4)?, row.get(5)?),
            );
        }
    }
    let mut new = Vec::new();
    for (observation, table_key) in observed {
        let expected = serde_json::to_string(&observation.expected)?;
        let known_kinds = serde_json::to_string(&observation.known_kinds)?;
        let key = (
            observation.record_kind.clone(),
            observation.path.clone(),
            table_key.clone(),
        );
        match stored.get(&key) {
            Some((stored_expected, stored_dynamic_map, stored_known_kinds))
                if *stored_expected == expected
                    && *stored_dynamic_map == observation.dynamic_map
                    && *stored_known_kinds == known_kinds => {}
            Some(_) => {
                return Err(StoreError::internal(format!(
                    "wire declarations changed without a parse version change: {format} {version} \
                     declares {} {} {table_key} otherwise",
                    observation.record_kind, observation.path
                )));
            }
            None => {
                stored.insert(
                    key,
                    (
                        expected.clone(),
                        observation.dynamic_map,
                        known_kinds.clone(),
                    ),
                );
                new.push(vec![
                    rusqlite::types::Value::Text(format.to_owned()),
                    rusqlite::types::Value::Text(version.to_owned()),
                    rusqlite::types::Value::Text(observation.record_kind.clone()),
                    rusqlite::types::Value::Text(observation.path.clone()),
                    rusqlite::types::Value::Text(table_key.clone()),
                    rusqlite::types::Value::Text(expected),
                    rusqlite::types::Value::Integer(i64::from(observation.dynamic_map)),
                    rusqlite::types::Value::Text(known_kinds),
                ]);
            }
        }
    }
    for chunk in new.chunks(100) {
        let sql = format!(
            "INSERT INTO field_shape_declaration(origin,parser_version,record_kind,path,table_key,expected,dynamic_map,known_kinds) VALUES {}",
            vec!["(?,?,?,?,?,?,?,?)"; chunk.len()].join(",")
        );
        tx.prepare_cached(&sql)?
            .execute(rusqlite::params_from_iter(chunk.iter().flatten()))?;
    }
    Ok(())
}

/// A count as SQLite stores it; sums that leave the range are refused there.
fn stored_count(count: u64) -> Result<i64> {
    crate::to_i64(count, "wire count exceeds its representation")
}
fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .or_internal("wire count exceeds its representation")
}

fn validate(shape: &WireShape) -> Result<()> {
    const TYPES: [&str; 6] = ["null", "boolean", "number", "string", "array", "object"];
    if shape
        .types
        .keys()
        .chain(shape.expected.iter())
        .any(|kind| !TYPES.contains(&kind.as_str()))
    {
        return Err(StoreError::internal("wire shape has an unknown JSON type"));
    }
    if !shape.path.is_empty() && !shape.path.starts_with('/') {
        return Err(StoreError::internal("wire path is not canonical"));
    }
    for part in shape.path.split('/').skip(1) {
        let mut chars = part.chars();
        while let Some(ch) = chars.next() {
            if ch == '~' && !matches!(chars.next(), Some('0' | '1' | '2' | '3')) {
                return Err(StoreError::internal("wire path has an invalid escape"));
            }
        }
    }
    Ok(())
}
mod read;
pub use read::read;

#[cfg(test)]
mod tests;

impl crate::Reader<'_> {
    pub fn wire_shapes(&self, scope: Scope<'_>) -> Result<Report> {
        read(self.conn()?, scope)
    }
}
