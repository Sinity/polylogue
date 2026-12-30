//! The drift report: what the current parses of each origin met, compared
//! with what their parsers declare.

use crate::source::{committed_through, parse_commit};
use crate::{OptionExt as _, Result, ResultExt as _};
use polylogue_model::JsonType;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The last record known to hold a field, and the commit that captured it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LastSeen {
    pub input: String,
    pub chain: i64,
    /// Where the record ends in the chain. For a declared field, of which
    /// only the chain that held it is known, where its parse ends.
    pub end: u64,
    pub commit_number: i64,
    pub observation: Option<String>,
    pub observed_at: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TypeSeen {
    pub count: u64,
    pub last: LastSeen,
}

/// One field of one kind of record: what was unexpected of it, over every
/// chain read by one parser version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Field {
    pub format: String,
    pub parse_version: String,
    pub record_kind: String,
    pub path: String,
    pub table: Option<String>,
    /// The chains that held it so.
    pub parses: u64,
    /// The types of its unexpected or unused values. Values the parser
    /// expects and reads are not counted.
    pub types: BTreeMap<JsonType, TypeSeen>,
    pub expected: Vec<JsonType>,
    pub dynamic_map: bool,
    pub known_kinds: Vec<String>,
    pub unknown_kind_count: u64,
    pub unknown_table_count: u64,
    pub unused_count: u64,
    pub last: LastSeen,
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
    }
}

/// How much of an origin's chains one parser version has read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ParseTotals {
    pub format: String,
    pub parse_version: String,
    pub parses: u64,
    pub inputs: u64,
    pub states: BTreeMap<ParseStatus, u64>,
    pub parsed_bytes: u64,
    pub known_source_bytes: u64,
    /// The chain whose parsed bytes were captured last.
    pub last: LastSeen,
}

impl ParseTotals {
    pub fn status(&self) -> ParseStatus {
        match self.states.keys().collect::<Vec<_>>()[..] {
            [status] => *status,
            _ => ParseStatus::Incomplete,
        }
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DriftKind {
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
    pub kind: DriftKind,
    pub field: Field,
    pub coverage: ParseStatus,
    pub reason: DriftReason,
    pub compared_with: Vec<ParseTotals>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Report {
    pub fields: Vec<Field>,
    pub drift: Vec<Drift>,
    pub coverage: Vec<ParseTotals>,
}

/// A place in a chain by when it was captured: by the commit, then by names
/// that do not depend on the index.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Seen {
    commit: u64,
    input: String,
    chain: i64,
    end: u64,
}

impl Seen {
    fn new(conn: &Connection, input: &str, chain: i64, end: u64) -> Result<Self> {
        Ok(Self {
            commit: committed_through(conn, input, chain, end)?
                .or_stored("a parse has no committed source prefix")?,
            input: input.to_owned(),
            chain,
            end,
        })
    }

    fn look_up(self, conn: &Connection) -> Result<LastSeen> {
        let commit = parse_commit(conn, &self.input, self.chain, self.end, None)?;
        Ok(LastSeen {
            input: self.input,
            chain: self.chain,
            end: self.end,
            commit_number: commit.sequence,
            observation: commit.observation,
            observed_at: commit.observed_at_ms,
        })
    }
}

/// The parses of one origin under one parser version.
struct Group {
    format: String,
    version: String,
    inputs: BTreeSet<String>,
    parses: u64,
    states: BTreeMap<ParseStatus, u64>,
    parsed_bytes: u64,
    known_source_bytes: u64,
    last: Seen,
}

struct ChainRead {
    group: usize,
    parsed: Seen,
}

/// By input key and chain.
type Chains = HashMap<(i64, i64), ChainRead>;

/// One field within a group: record kind, path and table.
type FieldKey = (usize, String, String, String);

struct Unexpected {
    parses: u64,
    last_chain: (i64, i64),
    types: BTreeMap<JsonType, (u64, Seen)>,
    expected: Vec<JsonType>,
    dynamic_map: bool,
    known_kinds: Vec<String>,
    unknown_kinds: u64,
    unknown_tables: u64,
    unused: u64,
}

impl Unexpected {
    fn last(&self) -> &Seen {
        let seen = self.types.values().map(|(_, last)| last);
        seen.max().expect("a field has a type")
    }
}

/// Which chains held a field at all.
struct Held {
    parses: u64,
    last: Seen,
    in_latest: bool,
    expected: Vec<JsonType>,
}

impl Held {
    fn add(&mut self, seen: &Seen, latest: bool) {
        self.parses += 1;
        self.in_latest |= latest;
        if *seen > self.last {
            self.last = seen.clone();
        }
    }
}

impl crate::Reader<'_> {
    /// What the current parses met that their parsers do not declare, for one
    /// origin or all.
    pub fn unexpected_fields(&self, origin: Option<&str>) -> Result<Report> {
        read(self.conn()?, origin)
    }
}

pub(crate) fn read(conn: &Connection, origin: Option<&str>) -> Result<Report> {
    let (groups, chains) = chains(conn, origin)?;
    let latest = |chain: &ChainRead| chain.parsed.commit == groups[chain.group].last.commit;
    let mut unexpected = unexpected(conn, origin, &chains)?;
    let (mut held, latest_kinds) = held(conn, origin, &chains, &latest)?;
    for (key, field) in &unexpected {
        if held.contains_key(key) {
            continue;
        }
        // Not declared, so each value of it was unexpected.
        let last = field.last().clone();
        let in_latest = field
            .types
            .values()
            .any(|(_, last)| last.commit == groups[key.0].last.commit);
        held.insert(
            key.clone(),
            Held {
                parses: field.parses,
                last,
                in_latest,
                expected: Vec::new(),
            },
        );
    }
    let coverage = groups
        .iter()
        .map(|group| totals(conn, group))
        .collect::<Result<Vec<_>>>()?;
    let mut report = Report::default();
    for (key, field) in &unexpected {
        let status = coverage[key.0].status();
        let field = reported(conn, &groups, key, field)?;
        for kind in seen_drift(&field) {
            report.drift.push(Drift {
                kind,
                field: field.clone(),
                coverage: status,
                reason: DriftReason::Seen,
                compared_with: Vec::new(),
            });
        }
        report.fields.push(field);
    }
    for (key, held) in held {
        let (group, kind, path, table) = &key;
        let compared = &coverage[*group];
        if held.in_latest
            || path.is_empty()
            || compared.status() != ParseStatus::Complete
            || !latest_kinds.contains(&(*group, kind.clone(), table.clone()))
        {
            continue;
        }
        let field = match unexpected.remove(&key) {
            Some(field) => {
                let mut stopped = reported(conn, &groups, &key, &field)?;
                let seen = field.last();
                // A value the parser expected may have come later than the
                // last it did not.
                if (&seen.input, seen.chain) != (&held.last.input, held.last.chain) {
                    stopped.last = held.last.look_up(conn)?;
                }
                stopped
            }
            None => Field {
                format: groups[*group].format.clone(),
                parse_version: groups[*group].version.clone(),
                record_kind: kind.clone(),
                path: path.clone(),
                table: named(table),
                parses: held.parses,
                types: BTreeMap::new(),
                expected: held.expected,
                dynamic_map: false,
                known_kinds: Vec::new(),
                unknown_kind_count: 0,
                unknown_table_count: 0,
                unused_count: 0,
                last: held.last.look_up(conn)?,
            },
        };
        report.drift.push(Drift {
            kind: DriftKind::StoppedField,
            field,
            coverage: ParseStatus::Complete,
            reason: DriftReason::MaybeOptional,
            compared_with: vec![compared.clone()],
        });
    }
    report.coverage = coverage;
    report.drift.sort_by(newest_first);
    Ok(report)
}

/// The parses of the selected origin's chains, by origin and parser version.
fn chains(conn: &Connection, origin: Option<&str>) -> Result<(Vec<Group>, Chains)> {
    let mut groups: Vec<Group> = Vec::new();
    let mut chains = HashMap::new();
    let mut statement = conn.prepare_cached(
        "SELECT p.input_pk, p.chain, i.id, i.origin, p.parser_version, p.parsed_length,
                max(p.parsed_length + p.waiting, coalesce(
                    (SELECT e.chain_offset + e.length FROM inputs.extent e
                     WHERE e.input = i.id AND e.chain = p.chain
                     ORDER BY e.chain_offset DESC LIMIT 1), 0)) AS known,
                CASE WHEN p.state = 'failed' AND p.failure_kind = 'refused' THEN 'refused'
                     WHEN p.state = 'failed' THEN 'failed'
                     WHEN p.unreadable > 0 THEN 'unreadable'
                     ELSE 'complete' END
         FROM parse_state p JOIN input_key i ON i.pk = p.input_pk
         WHERE ?1 IS NULL OR i.origin = ?1
         ORDER BY i.origin, p.parser_version",
    )?;
    let mut rows = statement.query(params![origin])?;
    while let Some(row) = rows.next()? {
        let (input_pk, chain, input): (i64, i64, String) = (row.get(0)?, row.get(1)?, row.get(2)?);
        let (format, version): (String, String) = (row.get(3)?, row.get(4)?);
        let (parsed, known): (u64, u64) = (row.get(5)?, row.get(6)?);
        let status: String = row.get(7)?;
        let status = match ParseStatus::from_name(&status).or_stored("an unknown parse status")? {
            // An export is parsed to its end with its last delivery.
            ParseStatus::Complete if parsed < known => ParseStatus::Partial,
            status => status,
        };
        let seen = Seen::new(conn, &input, chain, parsed)?;
        if groups
            .last()
            .is_none_or(|group| (&group.format, &group.version) != (&format, &version))
        {
            groups.push(Group {
                format,
                version,
                inputs: BTreeSet::new(),
                parses: 0,
                states: BTreeMap::new(),
                parsed_bytes: 0,
                known_source_bytes: 0,
                last: seen.clone(),
            });
        }
        let at = groups.len() - 1;
        let group = &mut groups[at];
        group.inputs.insert(input);
        group.parses += 1;
        *group.states.entry(status).or_default() += 1;
        group.parsed_bytes += parsed;
        group.known_source_bytes += known;
        if seen > group.last {
            group.last = seen.clone();
        }
        chains.insert(
            (input_pk, chain),
            ChainRead {
                group: at,
                parsed: seen,
            },
        );
    }
    Ok((groups, chains))
}

fn unexpected(
    conn: &Connection,
    origin: Option<&str>,
    chains: &Chains,
) -> Result<BTreeMap<FieldKey, Unexpected>> {
    let mut fields = BTreeMap::<FieldKey, Unexpected>::new();
    let mut statement = conn.prepare_cached(
        "SELECT u.input_pk, u.chain, u.record_kind, u.path, u.source_table, u.json_type, u.count,
                u.unused, u.unknown_kinds, u.unknown_table, u.expected, u.dynamic_map,
                u.known_kinds, u.last_end
         FROM unexpected_field u JOIN input_key i ON i.pk = u.input_pk
         WHERE ?1 IS NULL OR i.origin = ?1
         ORDER BY u.input_pk, u.chain",
    )?;
    let mut rows = statement.query(params![origin])?;
    while let Some(row) = rows.next()? {
        let chain = (row.get(0)?, row.get(1)?);
        let read = chains
            .get(&chain)
            .or_stored("fields of a chain without a parse")?;
        let json_type: String = row.get(5)?;
        let json_type = JsonType::from_name(&json_type).or_stored("an unknown JSON type")?;
        let count: u64 = row.get(6)?;
        let seen = Seen::new(conn, &read.parsed.input, read.parsed.chain, row.get(13)?)?;
        let key = (read.group, row.get(2)?, row.get(3)?, row.get(4)?);
        if !fields.contains_key(&key) {
            let field = Unexpected {
                parses: 0,
                last_chain: (0, 0),
                types: BTreeMap::new(),
                expected: json(row, 10)?,
                dynamic_map: row.get(11)?,
                known_kinds: json(row, 12)?,
                unknown_kinds: 0,
                unknown_tables: 0,
                unused: 0,
            };
            fields.insert(key.clone(), field);
        }
        let field = fields.get_mut(&key).expect("added above");
        if field.last_chain != chain {
            field.last_chain = chain;
            field.parses += 1;
        }
        field.unused += row.get::<_, u64>(7)?;
        field.unknown_kinds += row.get::<_, u64>(8)?;
        if row.get(9)? {
            field.unknown_tables += count;
        }
        let of_type = field
            .types
            .entry(json_type)
            .or_insert_with(|| (0, seen.clone()));
        of_type.0 += count;
        if seen > of_type.1 {
            of_type.1 = seen;
        }
    }
    Ok(fields)
}

/// The declared fields the chains held, by path, and the kinds of record
/// (with their tables) in the chains captured last.
#[allow(clippy::type_complexity)]
fn held(
    conn: &Connection,
    origin: Option<&str>,
    chains: &Chains,
    latest: &impl Fn(&ChainRead) -> bool,
) -> Result<(BTreeMap<FieldKey, Held>, BTreeSet<(usize, String, String)>)> {
    let mut declarations: HashMap<Vec<u8>, Vec<(String, Vec<JsonType>)>> = conn
        .prepare_cached("SELECT hash, fields FROM field_declaration")?
        .query_and_then([], |row| Ok((row.get(0)?, json(row, 1)?)))?
        .collect::<Result<_>>()?;
    let mut latest_kinds = BTreeSet::new();
    // By declaration first: a path is spelled out once for all chains.
    let mut sets = BTreeMap::<(usize, String, String, Vec<u8>), Vec<Option<Held>>>::new();
    let mut statement = conn.prepare_cached(
        "SELECT h.input_pk, h.chain, h.record_kind, h.source_table, h.declaration, h.held
         FROM held_field h JOIN input_key i ON i.pk = h.input_pk
         WHERE ?1 IS NULL OR i.origin = ?1",
    )?;
    let mut rows = statement.query(params![origin])?;
    while let Some(row) = rows.next()? {
        let read = chains
            .get(&(row.get(0)?, row.get(1)?))
            .or_stored("fields of a chain without a parse")?;
        let (kind, table): (String, String) = (row.get(2)?, row.get(3)?);
        let in_latest = latest(read);
        if in_latest {
            latest_kinds.insert((read.group, kind.clone(), table.clone()));
        }
        let bits: Vec<u8> = row.get(5)?;
        let set = sets
            .entry((read.group, kind, table, row.get(4)?))
            .or_default();
        set.resize_with(bits.len() * 8, || None);
        for (at, held) in set.iter_mut().enumerate() {
            if bits[at / 8] & (1 << (at % 8)) == 0 {
                continue;
            }
            held.get_or_insert_with(|| Held {
                parses: 0,
                last: read.parsed.clone(),
                in_latest: false,
                expected: Vec::new(),
            })
            .add(&read.parsed, in_latest);
        }
    }
    let mut fields = BTreeMap::<FieldKey, Held>::new();
    for ((group, kind, table, declaration), set) in sets {
        let declared = declarations
            .get_mut(&declaration)
            .or_stored("held fields without their declaration")?;
        for (held, (path, expected)) in set.into_iter().zip(declared) {
            let Some(held) = held else { continue };
            fields
                .entry((group, kind.clone(), path.clone(), table.clone()))
                .and_modify(|known| {
                    known.parses += held.parses;
                    known.in_latest |= held.in_latest;
                    if held.last > known.last {
                        known.last = held.last.clone();
                    }
                })
                .or_insert_with(|| Held {
                    expected: expected.clone(),
                    ..held
                });
        }
    }
    Ok((fields, latest_kinds))
}

fn totals(conn: &Connection, group: &Group) -> Result<ParseTotals> {
    Ok(ParseTotals {
        format: group.format.clone(),
        parse_version: group.version.clone(),
        parses: group.parses,
        inputs: group.inputs.len() as u64,
        states: group.states.clone(),
        parsed_bytes: group.parsed_bytes,
        known_source_bytes: group.known_source_bytes,
        last: group.last.clone().look_up(conn)?,
    })
}

fn reported(
    conn: &Connection,
    groups: &[Group],
    (group, kind, path, table): &FieldKey,
    field: &Unexpected,
) -> Result<Field> {
    Ok(Field {
        format: groups[*group].format.clone(),
        parse_version: groups[*group].version.clone(),
        record_kind: kind.clone(),
        path: path.clone(),
        table: named(table),
        parses: field.parses,
        types: field
            .types
            .iter()
            .map(|(json_type, (count, last))| {
                let last = last.clone().look_up(conn)?;
                Ok((
                    *json_type,
                    TypeSeen {
                        count: *count,
                        last,
                    },
                ))
            })
            .collect::<Result<_>>()?,
        expected: field.expected.clone(),
        dynamic_map: field.dynamic_map,
        known_kinds: field.known_kinds.clone(),
        unknown_kind_count: field.unknown_kinds,
        unknown_table_count: field.unknown_tables,
        unused_count: field.unused,
        last: field.last().clone().look_up(conn)?,
    })
}

/// What the presence of a field's values already establishes.
fn seen_drift(field: &Field) -> impl Iterator<Item = DriftKind> {
    let declared = !field.expected.is_empty();
    let mistyped = field
        .types
        .keys()
        .any(|json_type| !field.expected.contains(json_type));
    [
        (
            !declared && !field.path.is_empty() && !field.dynamic_map,
            DriftKind::NewPath,
        ),
        (declared && mistyped, DriftKind::TypeChanged),
        (field.unknown_kind_count > 0, DriftKind::UnknownKind),
        (field.unknown_table_count > 0, DriftKind::UnknownTable),
    ]
    .into_iter()
    .filter_map(|(found, kind)| found.then_some(kind))
}

fn newest_first(left: &Drift, right: &Drift) -> Ordering {
    let latest = |drift: &Drift| {
        let compared = drift.compared_with.iter().map(|with| &with.last);
        let newest = compared.chain([&drift.field.last]);
        newest.map(|last| last.commit_number).max()
    };
    let name = |drift: &Drift| {
        let field = &drift.field;
        (
            field.format.clone(),
            field.parse_version.clone(),
            field.record_kind.clone(),
            field.path.clone(),
            drift.kind,
            field.table.clone(),
        )
    };
    latest(right)
        .cmp(&latest(left))
        .then_with(|| name(left).cmp(&name(right)))
}

fn named(table: &str) -> Option<String> {
    (!table.is_empty()).then(|| table.to_owned())
}

fn json<T: serde::de::DeserializeOwned>(row: &rusqlite::Row<'_>, at: usize) -> Result<T> {
    serde_json::from_str(&row.get::<_, String>(at)?)
        .or_stored("a field's stored declaration is no JSON")
}
