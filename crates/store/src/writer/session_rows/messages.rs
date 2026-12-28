//! Message statements and the projection composed from them.
//! A statement keeps its source identity when selection, field credit or
//! displayed membership changes.

use super::*;
use crate::content::ContentRange;
use crate::encoding::ParseLayout;
use polylogue_model::IdKind;
use polylogue_model::bundle::BlockUnion;
use polylogue_model::read::{MessagePlace, measured_message_entries};
use rusqlite::types::{ToSql, ToSqlOutput};
use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::rc::Rc;

#[cfg(test)]
mod tests;

/// One chain's statement of a message.
#[derive(Debug, Clone)]
pub(crate) struct MessageStatement {
    pub pk: i64,
    pub message_pk: Option<i64>,
    /// How it stands apart from that message's row, as last composed.
    pub apart: Option<i64>,
    pub input_pk: i64,
    pub input: String,
    pub chain: i64,
    /// The message and its session as the chain names them.
    pub id: String,
    pub session: String,
    /// Its place in its chain.
    pub position: i64,
    pub record_position: i64,
    pub order_time: Option<i64>,
    pub at: Option<i64>,
    pub route: Route,
    pub completion: FinishState,
    /// Where the message's ID came from.
    pub id_kind: IdKind,
    pub hash: Vec<u8>,
    /// The hash of the blocks it holds; `None` when it holds none.
    pub blocks_hash: Option<Vec<u8>>,
    /// Where its content is stored.
    pub stored: ContentRange,
    /// The original block count and the ordinals it holds.
    pub layout: ParseLayout,
    /// Its texts by local block position.
    pub text_keys: String,
    pub start: i64,
    pub length: i64,
    pub response_key: Option<String>,
    pub content_name: Option<String>,
}

impl MessageStatement {
    pub(in crate::writer) fn source_order(&self) -> (&str, i64, &str, &str) {
        (&self.input, self.chain, &self.id, &self.session)
    }

    fn session_key(&self) -> (String, String) {
        (
            self.id.clone(),
            statement_session(&self.id, &self.session).to_owned(),
        )
    }

    pub(crate) fn place(&self) -> (i64, i64) {
        (self.position, self.record_position)
    }

    /// Whether both say the same of the message. Statements of one version
    /// in the same stored piece name the same texts.
    fn says_the_same(&self, other: &Self) -> bool {
        let placed = |existing: &Self| {
            (
                existing.place(),
                existing.order_time,
                existing.at,
                existing.start,
                existing.length,
                existing.route,
                existing.completion,
                existing.id_kind,
            )
        };
        placed(self) == placed(other)
            && (
                &self.session,
                &self.hash,
                self.stored,
                &self.layout,
                &self.response_key,
                &self.content_name,
                &self.text_keys,
                &self.blocks_hash,
            ) == (
                &other.session,
                &other.hash,
                other.stored,
                &other.layout,
                &other.response_key,
                &other.content_name,
                &other.text_keys,
                &other.blocks_hash,
            )
    }

    fn display_order(&self) -> Vec<u8> {
        polylogue_model::session_order::message_order(
            self.order_time,
            &self.input,
            self.position,
            self.record_position,
        )
    }

    /// The message is named by its content.
    pub(crate) fn content_named(&self) -> bool {
        self.id_kind == IdKind::Content
    }
}

const STATEMENTS: &str =
    "SELECT p.input_pk,i.id,p.chain,p.message_id,p.session_id,p.position,p.record_position,
            p.order_time,p.at,p.route,p.finish_state,p.id_kind,p.hash,p.content_group,
            p.content_start,p.content_length,p.block_shape,p.text_keys,p.source_start,p.source_length,
            p.response_key,p.content_name,p.pk,p.message_pk,p.blocks_hash,p.apart
     FROM message_parse p JOIN input_key i ON i.pk=p.input_pk";

fn statement(r: &rusqlite::Row<'_>) -> rusqlite::Result<MessageStatement> {
    Ok(MessageStatement {
        pk: r.get(22)?,
        message_pk: r.get(23)?,
        apart: r.get(25)?,
        input_pk: r.get(0)?,
        input: r.get(1)?,
        chain: r.get(2)?,
        id: r.get(3)?,
        session: r.get(4)?,
        position: r.get(5)?,
        record_position: r.get(6)?,
        order_time: r.get(7)?,
        at: r.get(8)?,
        route: r.name(9)?,
        completion: r.name(10)?,
        id_kind: r.name(11)?,
        hash: r.get(12)?,
        blocks_hash: r.get(24)?,
        stored: ContentRange {
            group: r.get(13)?,
            start: r.get(14)?,
            length: r.get(15)?,
        },
        layout: r.get(16)?,
        text_keys: r.get(17)?,
        start: r.get(18)?,
        length: r.get(19)?,
        response_key: r.get(20)?,
        content_name: r.get(21)?,
    })
}

fn statements(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
) -> Result<Vec<MessageStatement>> {
    Ok(conn
        .prepare_cached(sql)?
        .query_map(params, statement)?
        .collect::<rusqlite::Result<_>>()?)
}

static BY_PK: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| format!("{STATEMENTS} WHERE p.pk=?1"));
/// The shown row of a message ID, and the inputs of the statements other
/// than the selected one that supply its field groups.
const SHOWN_ROW: &str =
    "SELECT pk,copy_of,statement_pk,session_order,session_pk FROM message WHERE id=?1";
const COPIED: &str = "SELECT 1 FROM message INDEXED BY message_copy WHERE copy_of=?1 LIMIT 1";
/// Whether a statement of the ID holds a sparse view, which composition
/// checks against every other statement.
const SPARSE_STATED: &str = "SELECT 1 FROM message_parse INDEXED BY message_parse_sparse
     WHERE typeof(block_shape)='blob' AND message_id=?1 LIMIT 1";
const SUPPLIER_INPUTS: &str = "SELECT i.id FROM message_route r
     JOIN message_parse p ON p.pk=r.statement_pk JOIN input_key i ON i.pk=p.input_pk
     WHERE r.message_pk=?1";
const INPUT_STATES: &str =
    "SELECT 1 FROM message_parse WHERE input_pk=?1 AND chain=?2 AND message_id=?3 LIMIT 1";
static BY_ID: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| format!("{STATEMENTS} WHERE p.message_id=?1"));
static THIS_CHAIN_STATEMENTS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "{STATEMENTS} WHERE p.input_pk=?2 AND p.chain=?3
                            AND p.message_id IN (SELECT value FROM json_each(?1))"
    )
});
const INDEPENDENT_STATEMENTS: &str =
    "SELECT message_id,session_id,hash,block_shape,content_group,content_start,content_length
       FROM message_parse WHERE pk IN (
            SELECT (SELECT w.pk FROM message_parse w
                      WHERE w.message_id=json_each.value
                      AND (w.input_pk<>?2 OR w.chain<>?3) LIMIT 1)
            FROM json_each(?1))";
const TAIL: &str = "SELECT position,record_position,order_time FROM message_parse
    WHERE input_pk=?1 AND chain=?2 AND session_id=?3
    ORDER BY position DESC,record_position DESC,message_id DESC LIMIT 1";
const PREDECESSOR: &str = "SELECT order_time FROM message_parse
    WHERE input_pk=?1 AND chain=?2 AND session_id=?3
      AND (position,record_position,message_id)<(?4,?5,?6)
    ORDER BY position DESC,record_position DESC,message_id DESC LIMIT 1";
const ORDER_PAGE: &str =
    "SELECT position,record_position,message_id,pk,at,order_time FROM message_parse
    WHERE input_pk=?1 AND chain=?2 AND session_id=?3
      AND (position,record_position,message_id)>=(?4,?5,?6)
      AND (?7 IS NULL OR pk<>?7)
    ORDER BY position,record_position,message_id LIMIT ?8";
const SPARSE_NAMES: &str =
    "SELECT DISTINCT message_id FROM message_parse WHERE typeof(block_shape)='blob'
       AND message_id IN (SELECT value FROM json_each(?1))";
const SPARSE_SESSIONS: &str =
    "SELECT DISTINCT message_id FROM message_parse WHERE typeof(block_shape)='blob'
       AND session_id IN (SELECT value FROM json_each(?1))";
const SHARED_PIECES: &str = "SELECT content_group,content_start,content_length FROM message_parse
     WHERE message_id=?1 AND hash=?2
       AND typeof(block_shape)='integer' AND content_length=?3";
const STATED_KEYS: &str =
    "SELECT message_id,content_group,content_start FROM message_parse WHERE session_id=?1";
/// The statements of a session that read its parent facts: those whose
/// message is shown elsewhere or nowhere (`apart` 2) and, for ancestry, those
/// stating other content than their message's selected statement (1).
const PARENT_CONSUMERS: &str = "SELECT message_id,content_group,content_start
     FROM message_parse INDEXED BY message_parse_apart
     WHERE session_id=?1 AND apart IS NOT NULL AND apart>=?2";
/// The statements of a range of keys, as the end of a fill resolves them.
const STATED_IN_RANGE: &str =
    "SELECT pk,message_id,session_id FROM message_parse WHERE pk BETWEEN ?1 AND ?2 ORDER BY pk";
const SHOWN_KEYS: &str = "SELECT m.id,p.message_id,p.session_id FROM message m
     LEFT JOIN message_parse p ON p.pk=m.statement_pk WHERE m.session_pk=?1";

#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    [
        BY_ID.as_str(),
        THIS_CHAIN_STATEMENTS.as_str(),
        INDEPENDENT_STATEMENTS,
        TAIL,
        PREDECESSOR,
        ORDER_PAGE,
        SPARSE_NAMES,
        SPARSE_SESSIONS,
        SHARED_PIECES,
        STATED_KEYS,
        PARENT_CONSUMERS,
        STATED_IN_RANGE,
        SHOWN_KEYS,
        BY_PK.as_str(),
        SHOWN_ROW,
        COPIED,
        SPARSE_STATED,
        SUPPLIER_INPUTS,
        INPUT_STATES,
    ]
    .into_iter()
    .map(str::to_owned)
    .chain(replacement_reads(StatementKind::Message))
    .collect()
}

/// The statements made under the stated ID `id`.
pub(crate) fn statements_of(conn: &Connection, id: &str) -> Result<Vec<MessageStatement>> {
    statements(conn, &BY_ID, [id])
}

/// A statement of the same message from another input or chain. It can supply
/// an independent parent edge or reusable bytes.
/// Its statement and placement are read only at publication.
#[derive(Clone)]
struct IndependentStatement {
    session: String,
    hash: Vec<u8>,
    layout: ParseLayout,
    stored: ContentRange,
}

#[derive(Default)]
struct KnownStatements {
    independent: Option<IndependentStatement>,
    this_chain: Vec<MessageStatement>,
}

fn known_statements(
    conn: &Connection,
    ids: &[&str],
    (input, chain): (i64, i64),
    new_input: bool,
) -> Result<HashMap<String, KnownStatements>> {
    let mut found = HashMap::<String, KnownStatements>::new();
    if ids.is_empty() {
        return Ok(found);
    }
    let list = serde_json::to_string(ids)?;
    if !new_input {
        for existing in statements(conn, &THIS_CHAIN_STATEMENTS, params![list, input, chain])? {
            found
                .entry(existing.id.clone())
                .or_default()
                .this_chain
                .push(existing);
        }
    }
    let mut query = conn.prepare_cached(INDEPENDENT_STATEMENTS)?;
    let mut rows = query.query(params![list, input, chain])?;
    while let Some(row) = rows.next()? {
        found.entry(row.get(0)?).or_default().independent = Some(IndependentStatement {
            session: row.get(1)?,
            hash: row.get(2)?,
            layout: row.get(3)?,
            stored: ContentRange {
                group: row.get(4)?,
                start: row.get(5)?,
                length: row.get(6)?,
            },
        });
    }
    Ok(found)
}

/// Visit just the keys needed to schedule a reduction. The reducer loads
/// the full statements when it evaluates each key.
pub(super) fn visit_stated_keys(
    conn: &Connection,
    session: &str,
    scope: MessageScope,
    mut visit: impl FnMut(&str, ContentPlace) -> Result<()>,
) -> Result<()> {
    let reach = if scope == MessageScope::Ancestry {
        1
    } else {
        2
    };
    let (sql, args) = match scope {
        MessageScope::Whole => (STATED_KEYS, params![session]),
        _ => (PARENT_CONSUMERS, params![session, reach]),
    };
    let mut query = conn.prepare_cached(sql)?;
    let mut rows = query.query(args)?;
    while let Some(row) = rows.next()? {
        let id = row
            .get_ref(0)?
            .as_str()
            .map_err(|error| StoreError::stored(0, error.to_string()))?;
        visit(id, (row.get(1)?, row.get(2)?))?;
    }
    Ok(())
}

/// Alias changes reach both the shown row and its selected source's name.
pub(super) fn visit_shown_keys(
    conn: &Connection,
    session_pk: i64,
    mut visit: impl FnMut(String, Option<(String, String)>) -> Result<()>,
) -> Result<()> {
    let mut query = conn.prepare_cached(SHOWN_KEYS)?;
    let mut rows = query.query([session_pk])?;
    while let Some(row) = rows.next()? {
        visit(
            row.get(0)?,
            row.get::<_, Option<String>>(1)?.zip(row.get(2)?),
        )?;
    }
    Ok(())
}

/// The texts a statement's text blocks hold, in block order, whatever its
/// other blocks: two statements with the same sequence state the same text.
fn text_sequence(existing: &MessageStatement) -> Result<Vec<i64>> {
    let map: BTreeMap<usize, i64> = serde_json::from_str(&existing.text_keys)?;
    Ok(map.into_values().collect())
}

/// Eligibility needs only an edge endpoint, even when many inputs
/// state that endpoint. An ancestry dispute reads the actual edges.
/// `stating` keeps the sessions that state each name while one message is
/// composed: its statements, one for each fork, mostly name the same parent.
fn parent_is_stated(
    tx: &Connection,
    ids: &mut Identities<'_>,
    stating: &mut HashMap<String, HashSet<String>>,
    session: &str,
    id: &str,
) -> Result<bool> {
    let shown = ids.named_in(session, id)?;
    for name in ids.stated_messages(&shown)? {
        if ids.named_in(session, &name)? != shown {
            continue;
        }
        let sessions = match stating.entry(name) {
            Entry::Occupied(known) => known.into_mut(),
            Entry::Vacant(unknown) => {
                let sessions = tx
                    .prepare_cached("SELECT session_id FROM message_parse WHERE message_id=?1")?
                    .query_map([unknown.key()], |row| row.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                unknown.insert(sessions)
            }
        };
        if ids
            .stated(session)?
            .iter()
            .any(|stated| sessions.contains(stated))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Resolve stated names in the reading session before following ancestry.
fn statements_in(
    tx: &Connection,
    ids: &mut Identities<'_>,
    session: &str,
    id: &str,
) -> Result<Vec<MessageStatement>> {
    let shown = ids.named_in(session, id)?;
    let mut standing = Vec::new();
    for name in ids.stated_messages(&shown)? {
        for existing in statements_of(tx, &name)? {
            if ids.session(&existing.session)? == session
                && ids.named_in(session, &existing.id)? == shown
            {
                standing.push(existing);
            }
        }
    }
    Ok(standing)
}

/// A message's header was read from content rather than from what is prepared.
fn header_decoded() {
    #[cfg(any(test, feature = "fixture"))]
    super::super::counted::HEADERS_DECODED.add(1);
}

/// The distinct raw parent edges the session's statements supply, with
/// their names resolved in that session.
fn stated_parents(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    ids: &mut Identities<'_>,
    session: &str,
    id: &str,
) -> Result<Vec<String>> {
    let mut parents = BTreeSet::new();
    let mut read = BTreeSet::new();
    for existing in statements_in(tx, ids, session, id)? {
        if !read.insert(existing.hash) {
            continue;
        }
        header_decoded();
        let (message, _) =
            crate::encoding::read_message_fields(reader.bytes(tx, existing.stored)?)?;
        if let Some(parent) = &message.parent {
            parents.insert(ids.named_in(session, &parent.to_string())?);
        }
    }
    Ok(parents.into_iter().collect())
}

impl ParseFacts {
    fn chatgpt_start(
        &mut self,
        tx: &Connection,
        existing: &MessageStatement,
    ) -> Result<Option<Timestamp>> {
        let key = (existing.input_pk, existing.chain, existing.session.clone());
        if let Some(&start) = self.chatgpt_starts.get(&key) {
            return Ok(start);
        }
        let record: Option<String> = tx.scalar_optional(
            "SELECT session_json FROM session_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            params![existing.input_pk, existing.chain, existing.session],
        )?;
        let start = record
            .map(|record| serde_json::from_str::<Session>(&record))
            .transpose()?
            .as_ref()
            .and_then(parses::intrinsic_start);
        self.chatgpt_starts.insert(key, start);
        Ok(start)
    }
}

/// For a statement of an export, the newest message time its export
/// states (`parse_state.stated_activity_at`): two exports of one
/// conversation are two readings of it, and the later one holds what the
/// provider added since. An export delivers its conversations newest
/// first, so the time is final from its first delivery on, before any
/// conversation that could tie with another export's is composed. Other
/// routes give none: two live files stating one message are an original
/// and a copy, which recency does not rank.
impl ParseFacts {
    fn export_activity_at(
        &mut self,
        tx: &Connection,
        existing: &MessageStatement,
    ) -> Result<Option<i64>> {
        if existing.route != Route::Export {
            return Ok(None);
        }
        let key = (existing.input_pk, existing.chain);
        if let Some(&known) = self.export_observed.get(&key) {
            return Ok(known);
        }
        let observed = tx
            .prepare_cached(
                "SELECT stated_activity_at FROM parse_state WHERE input_pk = ?1 AND chain = ?2",
            )?
            .query_row(params![existing.input_pk, existing.chain], |r| {
                r.get::<_, Option<i64>>(0)
            })
            .optional()?
            .flatten();
        self.export_observed.insert(key, observed);
        Ok(observed)
    }
}

/// What [`MessageStatement::stated`] gives.
const STATED: [&str; 20] = [
    "session_id",
    "source_start",
    "source_length",
    "position",
    "record_position",
    "order_time",
    "at",
    "route",
    "finish_state",
    "id_kind",
    "hash",
    "response_key",
    "content_name",
    "content_group",
    "content_start",
    "content_length",
    "text_keys",
    "block_shape",
    "blocks_hash",
    "message_id",
];

impl MessageStatement {
    /// The columns a restatement writes again, then its ID.
    fn stated(&self) -> Result<[ToSqlOutput<'_>; STATED.len()]> {
        Ok([
            self.session.to_sql()?,
            self.start.to_sql()?,
            self.length.to_sql()?,
            self.position.to_sql()?,
            self.record_position.to_sql()?,
            self.order_time.to_sql()?,
            self.at.to_sql()?,
            ToSqlOutput::from(self.route.as_str()),
            ToSqlOutput::from(self.completion.as_str()),
            ToSqlOutput::from(self.id_kind.as_str()),
            self.hash.to_sql()?,
            self.response_key.to_sql()?,
            self.content_name.to_sql()?,
            self.stored.group.to_sql()?,
            self.stored.start.to_sql()?,
            self.stored.length.to_sql()?,
            self.text_keys.to_sql()?,
            ToSqlOutput::Owned(self.layout.value()?),
            self.blocks_hash.to_sql()?,
            self.id.to_sql()?,
        ])
    }

    /// Writes what the chain now states over its statement `pk`.
    fn restate(&self, tx: &Connection, pk: i64) -> Result<()> {
        static UPDATE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
            format!(
                "UPDATE message_parse SET {}=? WHERE pk=?",
                STATED[..STATED.len() - 1].join("=?,")
            )
        });
        let stated = self.stated()?;
        tx.prepare_cached(&UPDATE)?
            .execute(rusqlite::params_from_iter(
                stated[..STATED.len() - 1]
                    .iter()
                    .chain(std::iter::once(&ToSqlOutput::from(pk))),
            ))?;
        Ok(())
    }
}

/// A statement its chain makes for the first time, with the measured
/// blocks composition can use.
struct FirstStatement<'a> {
    statement: MessageStatement,
    prepared: Option<(&'a PreparedMessage, &'a MeasuredBlocks, Vec<Option<i64>>)>,
}

/// Writes them together and hands them to `touched`. One insert gives its
/// rows consecutive keys: nothing else writes the table meanwhile, and none
/// of these rows conflicts.
fn store_first(
    tx: &Connection,
    source: (i64, i64),
    mut firsts: Vec<FirstStatement<'_>>,
    touched: &mut ChangedNames,
) -> Result<()> {
    static INSERT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "INSERT INTO message_parse({},input_pk,chain)",
            STATED.join(",")
        )
    });
    if !seed_append(tx, &mut firsts, touched)? {
        for first in &firsts {
            dirty_order(&first.statement, touched);
        }
    }
    let replaced = touched.replaced.contains_key(&source);
    let mut pks = Vec::with_capacity(firsts.len());
    for chunk in firsts.chunks(parses::ROWS_PER_INSERT) {
        let rows = chunk
            .iter()
            .map(|first| {
                let mut row = Vec::with_capacity(STATED.len() + 2);
                row.extend(first.statement.stated()?);
                row.extend([ToSqlOutput::from(source.0), ToSqlOutput::from(source.1)]);
                Ok(row)
            })
            .collect::<Result<Vec<_>>>()?;
        parses::insert_rows(tx, &INSERT, STATED.len() + 2, &rows)?;
        let after_last = tx.last_insert_rowid() + 1;
        pks.extend(after_last - chunk.len() as i64..after_last);
    }
    for (pk, first) in pks.into_iter().zip(firsts) {
        let FirstStatement {
            statement,
            prepared,
        } = first;
        if statement.layout.is_complete() && !replaced {
            // It may state what the shown statement states
            // ([`CompositionWork::screen_message_additions`]).
            touched.sessions.insert(statement.session.clone());
            if !statement.id_kind.is_native() {
                touched.named_sessions.insert(statement.session.clone());
            }
            touched
                .message_additions
                .entry(statement.id.clone())
                .or_default()
                .push((pk, (statement.stored.group, statement.stored.start)));
        } else {
            touch(&statement, touched);
        }
        if let Some((packed, measured, text_ids)) = prepared {
            touched
                .prepared
                .admit(statement, packed, measured, text_ids);
        }
    }
    Ok(())
}

/// Links a statement to the row it belongs to, with how it stands apart
/// from it (`message_parse.apart`).
fn set_membership(
    tx: &Connection,
    statement_pk: i64,
    message_pk: Option<i64>,
    apart: Option<i64>,
) -> Result<()> {
    tx.prepare_cached("UPDATE message_parse SET message_pk=?2, apart=?3 WHERE pk=?1")?
        .execute(params![statement_pk, message_pk, apart])?;
    Ok(())
}

/// What a transaction changed under one stated message ID.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ChangedMessage {
    /// A stored piece to visit in content order when the change wrote one.
    pub place: Option<(i64, i64)>,
}

impl ChangedMessage {
    pub(in crate::writer) fn merge(&mut self, unit: Self) {
        if let Some(place) = unit.place {
            self.place = Some(self.place.map_or(place, |old| old.min(place)));
        }
    }
}

fn order_rank(key: &[u8]) -> (bool, &[u8]) {
    (
        polylogue_model::session_order::order_time(key).is_none(),
        key,
    )
}

fn touch(existing: &MessageStatement, touched: &mut ChangedNames) {
    let place = (existing.stored.group, existing.stored.start);
    touched
        .messages
        .entry(existing.id.clone())
        .or_default()
        .merge(ChangedMessage { place: Some(place) });
    touched.sessions.insert(existing.session.clone());
    if !existing.id_kind.is_native() {
        touched.named_sessions.insert(existing.session.clone());
    }
}

fn touch_member(
    tx: &Connection,
    existing: &MessageStatement,
    touched: &mut ChangedNames,
) -> Result<()> {
    if let Some(pk) = existing.message_pk
        && let Some(id) =
            tx.scalar_optional::<String>("SELECT id FROM message WHERE pk=?1", [pk])?
        && id != existing.id
    {
        touched.messages.entry(id).or_default();
    }
    Ok(())
}

/// A partial view can disagree with another source about a shared
/// ordinal or complete a version whose hash it does not reproduce. Refuse
/// that input inside its unit, without deciding any display fields.
pub(in crate::writer) fn validate_sparse(tx: &Connection, touched: &ChangedNames) -> Result<()> {
    if touched.messages.is_empty()
        && touched.message_additions.is_empty()
        && touched.whole.is_empty()
    {
        return Ok(());
    }
    // No aliases can lead to sparse statements when the partial index is empty.
    if !tx.exists("SELECT EXISTS(SELECT 1 FROM message_parse INDEXED BY message_parse_sparse WHERE typeof(block_shape)='blob')", [])? {
        return Ok(());
    }
    let mut ids = Identities::new(tx);
    let mut names = BTreeSet::new();
    for id in touched
        .messages
        .keys()
        .chain(touched.message_additions.keys())
    {
        names.insert(id.clone());
        let shown = ids.message(id)?;
        names.extend(ids.stated_messages(&shown)?);
    }
    let mut sessions = BTreeSet::new();
    for name in &touched.whole {
        sessions.insert(name.clone());
        let shown = ids.session(name)?;
        sessions.extend(ids.stated(&shown)?);
    }
    let mut sparse = BTreeSet::new();
    for (sql, keys) in [(SPARSE_NAMES, names), (SPARSE_SESSIONS, sessions)] {
        if keys.is_empty() {
            continue;
        }
        for name in tx
            .prepare_cached(sql)?
            .query_map([serde_json::to_string(&keys)?], |r| r.get::<_, String>(0))?
        {
            let name = name?;
            sparse.insert(ids.message(&name)?);
            sparse.insert(name);
        }
    }
    let mut reader = crate::content::Reader::with_group_cache();
    for shown in sparse {
        let mut standing = Vec::new();
        for stated_id in ids.stated_messages(&shown)? {
            for existing in statements_of(tx, &stated_id)? {
                let session = ids.session(&existing.session)?;
                if ids.named_in(&session, &existing.id)? == shown {
                    standing.push(existing);
                }
            }
        }
        for suppliers in sparse_versions(&standing).values() {
            if suppliers.len() > 1 {
                parses::merge_version(tx, &mut reader, suppliers)?;
            }
        }
    }
    Ok(())
}

/// Other messages read membership and raw parent edges, never this key's
/// displayed parent. A changed statement need not change either fact.
fn parent_facts(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    touched: &mut ChangedNames,
    independent: Option<&IndependentStatement>,
    before: Option<&MessageStatement>,
    after: Option<(&MessageStatement, &Option<MessageId>)>,
) -> Result<()> {
    let mut parent = |stored: ContentRange| -> Result<_> {
        Ok(
            crate::encoding::read_message_fields(reader.bytes(tx, stored)?)?
                .0
                .parent,
        )
    };
    // A correction in place cannot change membership.
    if let (Some(old), Some((new, row))) = (before, after)
        && old.session == new.session
    {
        if old.hash != new.hash
            && touched.message_facts.get(&old.session) != Some(&MessageScope::Ancestry)
            && parent(old.stored)?.as_ref() != row.as_ref()
        {
            touched
                .message_facts
                .insert(old.session.clone(), MessageScope::Ancestry);
        }
        return Ok(());
    }

    // A move loses one statement and gains another. An overlapping source
    // that still states the same edge establishes locality in either
    // direction, even if the two versions have different text.
    let lost = before.map(|existing| (existing, None));
    let gained = after.map(|(existing, row)| (existing, Some(row)));
    for (existing, incoming) in lost.into_iter().chain(gained) {
        if touched.message_facts.get(&existing.session) == Some(&MessageScope::Ancestry) {
            continue;
        }
        if let Some(other) = independent.filter(|other| other.session == existing.session) {
            if other.hash == existing.hash {
                continue;
            }
            let edge = match incoming {
                Some(row) => row.clone(),
                None => parent(existing.stored)?,
            };
            if edge.is_none() || edge == parent(other.stored)? {
                continue;
            }
        }
        // With no independent statement left, withdrawing a statement can also
        // remove an edge. Avoid decoding every withdrawn singleton.
        let scope = if incoming.is_some_and(Option::is_none) {
            MessageScope::Membership
        } else {
            MessageScope::Ancestry
        };
        touched
            .message_facts
            .insert(existing.session.clone(), scope);
    }
    Ok(())
}

fn withdraw(
    tx: &Connection,
    existing: &MessageStatement,
    touched: &mut ChangedNames,
) -> Result<()> {
    dirty_order(existing, touched);
    touch(existing, touched);
    touch_member(tx, existing, touched)?;
    touched.released_groups.insert(existing.stored.group);
    parses::release_text_keys(touched, &existing.text_keys)?;
    tx.prepare_cached("DELETE FROM message_parse WHERE pk=?1")?
        .execute([existing.pk])?;
    // Hook fields are stated by chain and message ID.
    tx.prepare_cached(
        "DELETE FROM message_hook_field WHERE input_pk=?1 AND chain=?2 AND message_id=?3
           AND NOT EXISTS(SELECT 1 FROM message_parse WHERE input_pk=?1 AND chain=?2 AND message_id=?3)",
    )?
    .execute(params![existing.input_pk, existing.chain, existing.id])?;
    Ok(())
}

/// Read only IDs with missing statements. A native ChatGPT ID may be restated
/// in one conversation and withdrawn in another in the very same chain.
pub(in crate::writer) fn withdraw_unrestated(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    restated: &Restated,
    touched: &mut ChangedNames,
) -> Result<()> {
    let missing: BTreeSet<_> = restated
        .messages
        .iter()
        .filter_map(|((id, _), seen)| (!seen).then_some(id.as_str()))
        .collect();
    let mut reader = crate::content::Reader::with_group_cache();
    let mut missing = missing.into_iter();
    loop {
        let page: Vec<_> = missing.by_ref().take(256).collect();
        if page.is_empty() {
            return Ok(());
        }
        for found in known_statements(tx, &page, (input_pk, chain), false)?.into_values() {
            for existing in &found.this_chain {
                if restated.messages.get(&existing.session_key()) == Some(&false) {
                    parent_facts(
                        tx,
                        &mut reader,
                        touched,
                        found.independent.as_ref(),
                        Some(existing),
                        None,
                    )?;
                    withdraw(tx, existing, touched)?;
                }
            }
        }
    }
}

type Coordinate = (i64, i64, String);
pub(in crate::writer) type OrderChanges = BTreeMap<(i64, i64, String), (Coordinate, Coordinate)>;

/// A run strictly after an intact prefix can carry its maximum directly
/// into the inserts. A move, a tie with stored rows or an unsorted run
/// needs the ordinary fold over the final statements instead.
fn seed_append(
    tx: &Connection,
    rows: &mut [FirstStatement<'_>],
    touched: &ChangedNames,
) -> Result<bool> {
    let Some(first) = rows.first() else {
        return Ok(true);
    };
    let start = &first.statement;
    let key = (start.input_pk, start.chain, start.session.clone());
    if touched.order.contains_key(&key)
        || rows.windows(2).any(|pair| {
            let a = &pair[0].statement;
            let b = &pair[1].statement;
            a.session != b.session || (a.place(), &a.id) >= (b.place(), &b.id)
        })
    {
        return Ok(false);
    }
    let tail: Option<(i64, i64, Option<i64>)> = tx
        .prepare_cached(TAIL)?
        .query_row(params![key.0, key.1, key.2], |r| <(_, _, _)>::try_from(r))
        .optional()?;
    let mut running = None;
    if let Some((pos, record, time)) = tail {
        if (pos, record) >= start.place() {
            return Ok(false);
        }
        running = time;
    }
    for row in rows {
        running = running.max(row.statement.at);
        row.statement.order_time = running;
    }
    Ok(true)
}

fn dirty_order(existing: &MessageStatement, touched: &mut ChangedNames) {
    let key = (
        existing.position,
        existing.record_position,
        existing.id.clone(),
    );
    let (first, last) = touched
        .order
        .entry((existing.input_pk, existing.chain, existing.session.clone()))
        .or_insert_with(|| (key.clone(), key.clone()));
    if key < *first {
        *first = key;
    } else if key > *last {
        *last = key;
    }
}

/// Only surviving statements contribute. Before the interval the prefix is
/// intact. Beyond it an unchanged maximum proves the entire suffix intact.
pub(in crate::writer) fn fold_order(tx: &Connection, touched: &mut ChangedNames) -> Result<()> {
    const PAGE: usize = 256;
    for ((input, chain, session), (mut start, last)) in std::mem::take(&mut touched.order) {
        let mut running: Option<i64> = tx
            .prepare_cached(PREDECESSOR)?
            .query_row(
                params![input, chain, session, start.0, start.1, start.2],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let mut resume: Option<i64> = None;
        loop {
            let mut updates = Vec::new();
            let mut done = false;
            {
                let mut query = tx.prepare_cached(ORDER_PAGE)?;
                let mut rows = query.query(params![
                    input, chain, session, start.0, start.1, start.2, resume, PAGE
                ])?;
                let mut count = 0;
                while let Some(row) = rows.next()? {
                    count += 1;
                    start = (row.get(0)?, row.get(1)?, row.get(2)?);
                    let pk: i64 = row.get(3)?;
                    resume = Some(pk);
                    running = running.max(row.get(4)?);
                    if running != row.get::<_, Option<i64>>(5)? {
                        updates.push((pk, running, start.2.clone()));
                    } else if start > last {
                        done = true;
                        break;
                    }
                }
                done |= count < PAGE;
            }
            for (pk, time, id) in updates {
                tx.prepare_cached("UPDATE message_parse SET order_time=?2 WHERE pk=?1")?
                    .execute(params![pk, time])?;
                touched.messages.entry(id).or_default();
            }
            if done {
                break;
            }
        }
    }
    Ok(())
}

/// The key of every text the messages `indexes` of `step` hold, by hash:
/// those stored, and the rest inserted here with keys counted from the last
/// one given out.
fn step_texts(
    tx: &Connection,
    step: &PreparedPart,
    indexes: impl Iterator<Item = usize>,
) -> Result<HashMap<[u8; 32], i64>> {
    let mut wanted = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in indexes {
        for hash in step.rows.messages[i].1.texts.iter().flatten() {
            if seen.insert(*hash) {
                wanted.push(*hash);
            }
        }
    }
    let mut resolved = crate::row_keys::find(tx, crate::row_keys::Keyed::Text, &wanted)?;
    if resolved.len() == wanted.len() {
        return Ok(resolved);
    }
    // A text's key is never given out twice (docs/archive.md, text): the
    // next one follows the highest ever given.
    let mut next: i64 = tx.scalar(
        "SELECT max(coalesce((SELECT seq FROM sqlite_sequence WHERE name='text'), 0),
                    coalesce((SELECT max(id) FROM text), 0))",
        [],
    )?;
    let mut groups = HashMap::<[u8; 32], i64>::new();
    let mut rows = Vec::new();
    for hash in wanted {
        if resolved.contains_key(&hash) {
            continue;
        }
        let prepared = step
            .rows
            .texts
            .get(&hash)
            .ok_or_else(|| StoreError::Internal("a new text has no prepared bytes".into()))?;
        let group = match groups.get(&prepared.group.hash) {
            Some(group) => *group,
            None => {
                let group = crate::content::store(tx, prepared.group)?;
                groups.insert(prepared.group.hash, group);
                group
            }
        };
        next += 1;
        let (start, length) = prepared.text.place()?;
        rows.push(vec![
            Value::Integer(next),
            Value::Blob(hash.to_vec()),
            Value::Integer(group),
            Value::Integer(start),
            Value::Integer(length),
        ]);
        resolved.insert(hash, next);
    }
    parses::insert_rows(
        tx,
        "INSERT INTO text(id, hash, group_id, start, length)",
        5,
        &rows,
    )?;
    Ok(resolved)
}

fn text_keys(
    texts: &[Option<[u8; 32]>],
    resolved: &HashMap<[u8; 32], i64>,
    mut ids: Option<&mut [Option<i64>]>,
) -> Result<String> {
    let mut keys = BTreeMap::new();
    for (idx, hash) in texts.iter().enumerate() {
        if let Some(hash) = hash {
            let key = *resolved
                .get(hash)
                .ok_or_else(|| StoreError::internal("a message's text is not among its step's"))?;
            keys.insert(idx, key);
            if let Some(ids) = &mut ids {
                ids[idx] = Some(key);
            }
        }
    }
    Ok(serde_json::to_string(&keys)?)
}

/// One selected occurrence and the other observations of its source slot.
struct Slot {
    index: usize,
    place: (i64, i64),
    occurrences: Vec<usize>,
}

fn slots(step: &PreparedPart) -> Result<BTreeMap<String, BTreeMap<String, Slot>>> {
    let mut slots = BTreeMap::<String, BTreeMap<String, Slot>>::new();
    let mut in_record = BTreeMap::<u64, i64>::new();
    for (i, (row, _)) in step.rows.messages.iter().enumerate() {
        let offset = parses::position(row.offset)?;
        let place = match step.message_position(i)? {
            Some(order) => (order, 0),
            None => {
                let next = in_record.entry(row.offset).or_default();
                *next += 1;
                (offset, *next - 1)
            }
        };
        let id = row.id.to_string();
        let key = statement_session(&id, &row.session().to_string()).to_owned();
        let slot = slots
            .entry(id)
            .or_default()
            .entry(key)
            .or_insert_with(|| Slot {
                index: i,
                place,
                occurrences: Vec::new(),
            });
        slot.occurrences.push(i);
        let previous = step.rows.messages[slot.index].0.offset;
        // The first equal offset wins within a forward callback, the
        // last within a restatement.
        let preferred = if step.repeats_whole_conversations {
            row.offset >= previous
        } else {
            row.offset < previous
        };
        if preferred {
            slot.index = i;
            slot.place = place;
        }
    }
    Ok(slots)
}

enum Body {
    Prepared,
    Retained,
    Shared(ContentRange),
    Union { prior: bool, fragments: Vec<usize> },
}

struct Edit {
    index: usize,
    place: (i64, i64),
    prior: Option<MessageStatement>,
    independent: Option<IndependentStatement>,
    keep_place: bool,
    body: Body,
}

/// Compare pieces while selecting slots for one prepared part. Group numbers
/// are local to this part and row IDs belong to the current index transaction.
struct SourceReader<'a> {
    step: &'a PreparedPart,
    stored: &'a mut crate::content::Reader,
    // Keep only the latest comparison for each incoming frame.
    group_matches: HashMap<usize, (i64, bool)>,
    decoded: Option<(usize, Vec<u8>)>,
}

impl SourceReader<'_> {
    fn same_piece(
        &mut self,
        tx: &Connection,
        place: crate::content::PieceLocation,
        stored: ContentRange,
    ) -> Result<bool> {
        if u64::try_from(stored.length).ok() != Some(place.length) {
            return Ok(false);
        }
        let group = self.step.rows.content.get(place.group)?;
        // The full compressed hash names one immutable frame. An equal
        // range in that frame proves equality without inflating either copy.
        if u64::try_from(stored.start).ok() == Some(place.start) {
            let same = match self.group_matches.get(&place.group) {
                Some(&(id, same)) if id == stored.group => same,
                _ => {
                    let same = tx.scalar(
                        "SELECT hash=?2 FROM content_group WHERE id=?1",
                        params![stored.group, group.hash],
                    )?;
                    self.group_matches.insert(place.group, (stored.group, same));
                    same
                }
            };
            if same {
                return Ok(true);
            }
        }

        // Neighbours and omissions can change the frame or move the piece.
        if self
            .decoded
            .as_ref()
            .is_none_or(|(index, _)| *index != place.group)
        {
            self.decoded = Some((place.group, crate::content::decode(&group.body)?));
        }
        let packed = self
            .decoded
            .as_ref()
            .and_then(|(_, bytes)| {
                bytes.get(place.start as usize..(place.start + place.length) as usize)
            })
            .ok_or_else(|| StoreError::internal("a prepared piece lies outside its group"))?;
        Ok(self.stored.bytes(tx, stored)? == packed)
    }

    fn reuse(
        &mut self,
        tx: &Connection,
        i: usize,
        own: Option<&MessageStatement>,
        independent: Option<&IndependentStatement>,
    ) -> Result<Body> {
        let step = self.step;
        let (row, incoming) = &step.rows.messages[i];
        if let Some(own) = own
            && own.hash == incoming.hash
            && own.layout == incoming.layout()
            && self.same_piece(tx, incoming.content, own.stored)?
        {
            // A partial view names the complete version. Its packed
            // piece omits dictionary text, so a replacement must still
            // resolve the actual texts it brought.
            return Ok(if incoming.has_all_blocks() {
                Body::Retained
            } else {
                Body::Shared(own.stored)
            });
        }
        // A stored-field marker refers to bytes in its own chain. The
        // same marker in a different chain need not name the same value.
        if let Some(independent) = independent
            && row.attributes.stored_fields.is_empty()
        {
            if independent.hash == incoming.hash
                && independent.layout == incoming.layout()
                && self.same_piece(tx, incoming.content, independent.stored)?
            {
                return Ok(Body::Shared(independent.stored));
            }
            if incoming.has_all_blocks() {
                let mut pieces = tx.prepare_cached(SHARED_PIECES)?;
                let mut rows = pieces.query(params![
                    row.id.to_string(),
                    incoming.hash,
                    incoming.content.length
                ])?;
                while let Some(piece) = rows.next()? {
                    let stored = ContentRange {
                        group: piece.get(0)?,
                        start: piece.get(1)?,
                        length: piece.get(2)?,
                    };
                    if stored != independent.stored
                        && self.same_piece(tx, incoming.content, stored)?
                    {
                        return Ok(Body::Shared(stored));
                    }
                }
            }
        }
        Ok(Body::Prepared)
    }

    /// An equal offset in a later callback can finish a growing message.
    /// A pre-reset statement can supply bytes, never the chosen statement or a sparse
    /// fragment.
    fn select(
        &mut self,
        tx: &Connection,
        slot: Slot,
        prior: Option<MessageStatement>,
        independent: Option<IndependentStatement>,
        live: bool,
    ) -> Result<Option<Edit>> {
        let step = self.step;
        let Slot {
            index,
            place,
            occurrences,
        } = slot;
        let (row, chosen) = &step.rows.messages[index];
        let offset = parses::position(row.offset)?;
        let current = prior.as_ref().filter(|_| live);
        let kept = current.filter(|old| {
            if step.repeats_whole_conversations {
                old.start > offset
            } else {
                old.start < offset
            }
        });
        let hash = kept.map_or(chosen.hash.as_slice(), |old| old.hash.as_slice());
        let same = current.filter(|old| old.hash == hash);
        let fragments: Vec<_> = occurrences
            .into_iter()
            .filter(|&i| step.rows.messages[i].1.hash.as_slice() == hash)
            .collect();
        let partial = same.is_some_and(|old| !old.layout.is_complete())
            || fragments
                .iter()
                .any(|&i| !step.rows.messages[i].1.has_all_blocks());
        let keep_place = kept.is_some();
        let body = if partial && !fragments.is_empty() && (fragments.len() > 1 || same.is_some()) {
            Body::Union {
                prior: same.is_some(),
                fragments,
            }
        } else if keep_place {
            return Ok(None);
        } else {
            self.reuse(tx, index, prior.as_ref(), independent.as_ref())?
        };
        Ok(Some(Edit {
            index,
            place,
            prior,
            independent,
            keep_place,
            body,
        }))
    }
}

/// Finish all omissions in the prepared frames before placing any of
/// their surviving messages or events.
fn select_edits(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &PreparedPart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
    stored: &mut crate::content::Reader,
) -> Result<Vec<Edit>> {
    let source = (chain.input_pk, chain.chain);
    let mut reader = SourceReader {
        step,
        group_matches: HashMap::new(),
        stored,
        decoded: None,
    };
    let mut edits = Vec::new();
    let mut names = slots(step)?.into_iter();
    loop {
        let page: Vec<_> = names.by_ref().take(256).collect();
        if page.is_empty() {
            break;
        }
        let ids: Vec<_> = page.iter().map(|(id, _)| id.as_str()).collect();
        let mut previous = known_statements(tx, &ids, source, chain.new_input)?;
        for (id, slots) in page {
            let mut found = previous.remove(&id).unwrap_or_default();
            for (key, slot) in slots {
                let position = found
                    .this_chain
                    .iter()
                    .position(|old| key.is_empty() || old.session == key);
                let prior = position.map(|pos| found.this_chain.swap_remove(pos));
                let live = touched.replaced.get_mut(&source).is_none_or(|replacement| {
                    replacement.rows.messages.insert((id.clone(), key), true) == Some(true)
                });
                for &i in &slot.occurrences {
                    if i != slot.index {
                        groups.omit(step.rows.messages[i].1.content);
                    }
                }
                let selected = slot.index;
                let edit = reader.select(tx, slot, prior, found.independent.clone(), live)?;
                if !matches!(edit.as_ref().map(|edit| &edit.body), Some(Body::Prepared)) {
                    groups.omit(step.rows.messages[selected].1.content);
                }
                edits.extend(edit);
            }
        }
    }
    edits.sort_unstable_by_key(|edit| edit.index);
    Ok(edits)
}

/// The messages a part states, by what tells them apart within their chain.
pub(in crate::writer) fn keys(step: &PreparedPart) -> Result<Vec<(String, String)>> {
    Ok(slots(step)?
        .into_iter()
        .flat_map(|(id, slots)| slots.into_keys().map(move |key| (id.clone(), key)))
        .collect())
}

/// Whether [`write`] would leave every message of a replacement's part as
/// its chain stores it. A part that states a message twice, or states hook
/// fields, is left to the writer.
pub(in crate::writer) fn are_stored(
    conn: &Connection,
    source: &parses::ChainSource<'_>,
    step: &PreparedPart,
    stated: &Restated,
) -> Result<bool> {
    if step.rows.messages.iter().any(|(row, _)| {
        !row.attributes.hook_fields.is_empty() || !row.attributes.declared_injections.is_empty()
    }) {
        return Ok(false);
    }
    let mut stored = crate::content::Reader::with_group_cache();
    let mut reader = SourceReader {
        step,
        group_matches: HashMap::new(),
        stored: &mut stored,
        decoded: None,
    };
    let mut names = slots(step)?.into_iter();
    loop {
        let page: Vec<_> = names.by_ref().take(256).collect();
        if page.is_empty() {
            return Ok(true);
        }
        let ids: Vec<_> = page.iter().map(|(id, _)| id.as_str()).collect();
        let mut known = HashMap::<String, Vec<MessageStatement>>::new();
        for own in statements(
            conn,
            &THIS_CHAIN_STATEMENTS,
            params![serde_json::to_string(&ids)?, source.input_pk, source.chain],
        )? {
            known.entry(own.id.clone()).or_default().push(own);
        }
        for (id, slots) in page {
            let mut own = known.remove(&id).unwrap_or_default();
            for (key, slot) in slots {
                let position = own
                    .iter()
                    .position(|old| key.is_empty() || old.session == key);
                let Some(position) = position.filter(|_| slot.occurrences.len() == 1) else {
                    return Ok(false);
                };
                let prior = own.swap_remove(position);
                let live = stated.messages.get(&(id.clone(), key)) == Some(&true);
                // None: an earlier part's statement of it stands.
                let Some(edit) = reader.select(conn, slot, Some(prior), None, live)? else {
                    continue;
                };
                let (Body::Retained, false, Some(prior)) =
                    (edit.body, edit.keep_place, &edit.prior)
                else {
                    return Ok(false);
                };
                let (row, prepared) = &step.rows.messages[edit.index];
                let restated = stated_in(
                    source,
                    row,
                    edit.place,
                    Some(prior),
                    StatedContent {
                        hash: prepared.hash.to_vec(),
                        blocks_hash: prepared.blocks_hash.map(|hash| hash.to_vec()),
                        stored: prior.stored,
                        layout: prepared.layout(),
                        text_keys: prior.text_keys.clone(),
                    },
                )?;
                if !prior.says_the_same(&restated) {
                    return Ok(false);
                }
            }
        }
    }
}

/// A statement's content as it is or would be stored.
struct StatedContent {
    hash: Vec<u8>,
    blocks_hash: Option<Vec<u8>>,
    stored: ContentRange,
    layout: ParseLayout,
    text_keys: String,
}

/// The statement a part makes of a message at `place`, with its content.
fn stated_in(
    chain: &parses::ChainSource<'_>,
    row: &crate::writer::batch::MessageFacts,
    place: (i64, i64),
    own: Option<&MessageStatement>,
    content: StatedContent,
) -> Result<MessageStatement> {
    let route = row.route(chain.route);
    let offset = parses::position(row.offset)?;
    Ok(MessageStatement {
        pk: 0,
        message_pk: own.and_then(|prior| prior.message_pk),
        apart: own.and_then(|prior| prior.apart),
        input_pk: chain.input_pk,
        input: chain.input.to_owned(),
        chain: chain.chain,
        id: row.id.to_string(),
        session: row.session().to_string(),
        position: place.0,
        record_position: place.1,
        // Seed new rows with their own time. The final fold may
        // raise it and never trusts a value inside the interval.
        order_time: own.map_or(row.at.map(Timestamp::unix_ms), |prior| prior.order_time),
        at: row.at.map(Timestamp::unix_ms),
        route,
        completion: row.completion(route),
        id_kind: row.id_kind,
        start: offset,
        length: parses::position(row.end.max(row.offset))? - offset,
        response_key: row.response.clone(),
        content_name: row.content_name.clone(),
        hash: content.hash,
        blocks_hash: content.blocks_hash,
        stored: content.stored,
        layout: content.layout,
        text_keys: content.text_keys,
    })
}

/// Apply one edit per source slot.
pub(in crate::writer) fn write(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &PreparedPart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
) -> Result<()> {
    if step.rows.messages.is_empty() {
        return Ok(());
    }
    let mut reader = crate::content::Reader::with_group_cache();
    let edits = select_edits(tx, chain, step, groups, touched, &mut reader)?;
    let texts = step_texts(
        tx,
        step,
        edits
            .iter()
            .filter(|e| matches!(e.body, Body::Prepared | Body::Shared(_)))
            .map(|e| e.index),
    )?;
    let mut firsts = Vec::new();
    for edit in edits {
        let Edit {
            index: i,
            place,
            prior,
            independent,
            keep_place,
            body,
        } = edit;
        let (row, prepared) = &step.rows.messages[i];
        let own = prior.as_ref();
        let (evidence, replace_fields) = match &body {
            Body::Union { prior, fragments } => (fragments.as_slice(), !prior),
            _ => (std::slice::from_ref(&i), true),
        };
        parses::write_hook_fields(
            tx,
            chain,
            evidence.iter().map(|&i| &step.rows.messages[i].0),
            &row.id.to_string(),
            replace_fields && own.is_some(),
        )?;
        let mut resolved = None;
        let (layout, hash, blocks_hash, content, keys) = match body {
            Body::Union { prior, fragments } => {
                let mut union = if prior {
                    let old = own.expect("a live fragment");
                    let value = parses::read_known_parse(
                        tx,
                        &mut reader,
                        &old.text_keys,
                        &old.layout,
                        &old.hash,
                        old.stored,
                    )?;
                    Some(BlockUnion::new(value.message, value.selection)?)
                } else {
                    None
                };
                for index in fragments {
                    let incoming = step.rows.message_value(index)?;
                    let view = step.rows.messages[index].1.selection();
                    if let Some(union) = &mut union {
                        union.add(incoming, view)?;
                    } else {
                        union = Some(BlockUnion::new(incoming, view)?);
                    }
                }
                let (mut message, selection) = union.expect("at least one fragment").finish()?;
                let mut packer = crate::content::Packer::default();
                // Each decoded block already carries its source markers.
                // The merged local indices can differ from either input's.
                let merged =
                    PreparedMessage::projected(&mut message, &selection, &[], &mut packer)?;
                let packed = packer.finish()?;
                let content = if let Some(old) = own
                    && old.hash == merged.hash
                    && old.layout == merged.layout()
                    && {
                        let previous = reader.bytes(tx, old.stored)?;
                        packed.with_piece(merged.content, |bytes| Ok(bytes == previous))?
                    } {
                    old.stored
                } else {
                    crate::content::StoredGroupRows::new(&packed).place(tx, merged.content)?
                };
                // Every text is either already held by the live statement or
                // present in this callback's prepared text groups.
                let keys = parses::resolve_text_keys(tx, &merged.texts, &step.rows.texts)?;
                (
                    merged.layout(),
                    merged.hash,
                    merged.blocks_hash,
                    content,
                    keys,
                )
            }
            Body::Retained => {
                let old = own.expect("compared the prior body");
                (
                    prepared.layout(),
                    prepared.hash,
                    prepared.blocks_hash,
                    old.stored,
                    old.text_keys.clone(),
                )
            }
            body => {
                let content = if let Body::Shared(range) = body {
                    range
                } else {
                    groups.place(tx, prepared.content)?
                };
                resolved = row
                    .projection
                    .as_ref()
                    .map(|_| vec![None; prepared.texts.len()]);
                let keys = text_keys(&prepared.texts, &texts, resolved.as_deref_mut())?;
                (
                    prepared.layout(),
                    prepared.hash,
                    prepared.blocks_hash,
                    content,
                    keys,
                )
            }
        };
        let content = StatedContent {
            hash: hash.to_vec(),
            blocks_hash: blocks_hash.map(|hash| hash.to_vec()),
            stored: content,
            layout,
            text_keys: keys,
        };
        let existing = if keep_place {
            MessageStatement {
                hash: content.hash,
                blocks_hash: content.blocks_hash,
                stored: content.stored,
                layout: content.layout,
                text_keys: content.text_keys,
                ..own.expect("a retained place").clone()
            }
        } else {
            stated_in(chain, row, place, own, content)?
        };
        if own.is_some_and(|old| old.says_the_same(&existing)) {
            continue;
        }
        parent_facts(
            tx,
            &mut reader,
            touched,
            independent.as_ref(),
            own,
            Some((&existing, &row.parent)),
        )?;
        if let Some(old) = own
            && (old.place() != existing.place()
                || old.session != existing.session
                || old.at != existing.at)
        {
            dirty_order(old, touched);
            dirty_order(&existing, touched);
        }
        let measured = row.projection.as_ref().zip(resolved);
        let Some(old) = own else {
            firsts.push(FirstStatement {
                statement: existing,
                prepared: measured.map(|(measured, text_ids)| (prepared, &**measured, text_ids)),
            });
            continue;
        };
        if old.stored.group != existing.stored.group {
            touched.released_groups.insert(old.stored.group);
        }
        if old.text_keys != existing.text_keys {
            parses::release_text_keys(touched, &old.text_keys)?;
        }
        touch(old, touched);
        touch_member(tx, old, touched)?;
        existing.restate(tx, old.pk)?;
        touch(&existing, touched);
        if let Some((measured, text_ids)) = measured {
            touched
                .prepared
                .admit(existing, prepared, measured, text_ids);
        }
    }
    store_first(tx, (chain.input_pk, chain.chain), firsts, touched)
}

type Piece = (i64, i64, i64);

#[derive(PartialEq, Eq, Hash)]
enum HeaderSource<'a> {
    Piece(Piece),
    Union(&'a [u8]),
}

/// One interpretation of a piece or sparse union in its stated session.
/// Source-specific evidence stays on the candidate that supplied it.
struct MessageHeader {
    message: Message,
    blocks: usize,
    session: String,
    sparse: Option<SparseSummary>,
}

/// A packed piece omits dictionary text. Equal ranges alone are therefore
/// insufficient, even in one transaction. A chosen statement must name the exact
/// version, complete layout and text mapping. Placement and provenance
/// always come from the chosen statement.
type PreparedKey = (Piece, [u8; 32]);

#[derive(Debug)]
pub(in crate::writer) struct PreparedValues {
    values: HashMap<PreparedKey, (String, Box<ProjectedBlocks>)>,
    pub(super) charge: usize,
    /// The bytes the values may hold: what the batch's messages carry
    /// beyond it is read back from their stored bytes at composition.
    limit: usize,
}

impl Default for PreparedValues {
    fn default() -> Self {
        Self::with_limit(32 << 20)
    }
}

impl PreparedValues {
    pub(in crate::writer) fn with_limit(limit: usize) -> Self {
        Self {
            values: HashMap::new(),
            charge: 0,
            limit,
        }
    }

    fn admit(
        &mut self,
        existing: MessageStatement,
        packed: &PreparedMessage,
        measured: &MeasuredBlocks,
        text_ids: Vec<Option<i64>>,
    ) {
        let range = existing.stored;
        let key = ((range.group, range.start, range.length), packed.hash);
        // The callback owns its facts until the commit succeeds or retries.
        // Also charge the table, placed offsets, ordinals and resolved keys.
        let charge = measured.charge
            + 3 * size_of::<(PreparedKey, String, Box<ProjectedBlocks>)>()
            + size_of::<ProjectedBlocks>()
            - size_of::<MeasuredBlocks>()
            + existing.text_keys.capacity()
            + text_ids.capacity() * size_of::<Option<i64>>()
            + text_ids.len() * (size_of::<u64>() + size_of::<crate::content::ContentPiece>());
        self.insert(key, charge, || {
            let mut measured = measured.clone();
            measured.charge = charge;
            (
                existing.text_keys,
                Box::new(ProjectedBlocks {
                    measured,
                    selection: packed.selection(),
                    pieces: parses::placed(range, &packed.pieces),
                    text_ids,
                }),
            )
        });
    }

    fn insert(
        &mut self,
        key: PreparedKey,
        charge: usize,
        value: impl FnOnce() -> (String, Box<ProjectedBlocks>),
    ) {
        if self.charge + charge <= self.limit
            && let std::collections::hash_map::Entry::Vacant(slot) = self.values.entry(key)
        {
            self.charge += charge;
            slot.insert(value());
        }
    }

    pub(in crate::writer) fn merge(&mut self, unit: Self) {
        for (key, entry) in unit.values {
            self.insert(key, entry.1.measured.charge, || entry);
        }
    }

    fn take(&mut self, existing: &MessageStatement) -> Option<ProjectedBlocks> {
        let range = existing.stored;
        let key: PreparedKey = (
            (range.group, range.start, range.length),
            existing.hash.as_slice().try_into().ok()?,
        );
        let (keys, value) = self.values.get(&key)?;
        if existing.layout != ParseLayout::Complete(value.pieces.len())
            || existing.text_keys != *keys
        {
            return None;
        }
        self.values.remove(&key).map(|(_, value)| *value)
    }
}

/// Group all standing suppliers, including those not chosen. Only
/// versions with sparse observations need a union. A complete candidate
/// still reads its own piece and keeps its own statement credit.
type SparseVersions<'a> = BTreeMap<&'a [u8], Vec<&'a MessageStatement>>;

fn sparse_versions(standing: &[MessageStatement]) -> SparseVersions<'_> {
    let mut versions = SparseVersions::new();
    for existing in standing {
        if !existing.layout.is_complete() {
            versions.entry(&existing.hash).or_default();
        }
    }
    if !versions.is_empty() {
        for existing in standing {
            if let Some(sources) = versions.get_mut(existing.hash.as_slice()) {
                sources.push(existing);
            }
        }
        for sources in versions.values_mut() {
            sources.sort_unstable_by(|a, b| a.source_order().cmp(&b.source_order()));
        }
    }
    versions
}

/// Evidence for ranking a version at one destination in this publication.
/// No block payload survives the comparison with the next version.
struct SparseSummary {
    blocks: Option<[u8; 32]>,
    texts: Vec<i64>,
}

impl SparseSummary {
    fn of(value: parses::StoredParse) -> Result<(Message, usize, Self)> {
        let parses::StoredParse {
            mut message,
            selection,
            text_ids,
            ..
        } = value;
        let count = message.blocks.len();
        // The fragment's stored hash cannot establish agreement. Holes and
        // their original positions distinguish otherwise identical views.
        let blocks = if selection.block_count == count as u64 {
            message.blocks_hash()?.map(|hash| hash.0)
        } else {
            Some(crate::encoding::value_hash(&(
                selection.block_count,
                selection.block_ordinals,
                &message.blocks,
            ))?)
        };
        message.blocks = Vec::new();
        Ok((
            message,
            count,
            Self {
                blocks,
                texts: text_ids.into_iter().flatten().collect(),
            },
        ))
    }
}

/// Whether `complete` continues `partial`: the same blocks and more, or the
/// same blocks with the last nonempty text continued in place.
fn continues(partial: &[Block], complete: &[Block]) -> bool {
    if complete.len() < partial.len() {
        return false;
    }
    if complete.starts_with(partial) {
        return true;
    }
    let Some((last, earlier)) = partial.split_last() else {
        return false;
    };
    complete.starts_with(earlier)
        && matches!((last, &complete[earlier.len()]),
            (Block::Text { text: start }, Block::Text { text: whole })
                if !start.is_empty() && whole.len() > start.len() && whole.starts_with(start))
}

/// Whether `partial` is `whole` read while it was written: the same blocks,
/// each text of it the start of the text in its place.
fn caught_while_written(partial: &[Block], whole: &[Block]) -> bool {
    partial.len() == whole.len()
        && partial.iter().zip(whole).all(|(part, block)| {
            part == block
                || matches!((part, block),
                    (Block::Text { text: start }, Block::Text { text: all }) if all.starts_with(start.as_str()))
        })
}

/// The ID of a conversation's own message for a shown ID its origin shows
/// with other content: `<origin>:<conversation>~<hash>`, the hash the first
/// sixteen hex digits of the BLAKE3 of the shown ID, a newline and the
/// message's text blocks joined by blank lines. It depends on the source's
/// ID and content alone, never on what arrived before.
pub(crate) fn own_copy_name(shown: &str, conversation: &str, blocks: &[Block]) -> Result<String> {
    let session = SessionId::parse(conversation).map_err(StoreError::internal)?;
    let text = blocks
        .iter()
        .filter_map(|block| match block {
            Block::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let hash = blake3::hash(format!("{shown}\n{text}").as_bytes()).to_hex();
    Ok(format!(
        "{}:{}~{}",
        session.origin().as_str(),
        session.native().as_str(),
        &hash.as_str()[..16]
    ))
}

/// One eligible statement and the evidence used to compare it. Its
/// resolved placement can differ from its original stated session.
struct Candidate<'a> {
    statement: &'a MessageStatement,
    header: Rc<MessageHeader>,
    kind: Option<SessionKind>,
    observed: Option<i64>,
    fullness: Option<compose::Fullness>,
}

/// The cloud session a record belongs to, when a copy of it says that it
/// came out of one: the transcripts of that session's own machine say so
/// nowhere, and each names the record in a session of its own. A copy whose
/// cloud session is known goes before one that names none.
fn cloud_owner(candidates: &[Candidate<'_>]) -> Option<String> {
    let (_, session) = candidates
        .iter()
        .filter(|claim| {
            let attrs = &claim.header.message.attrs;
            attrs.contains_key(polylogue_model::cloud::COPIED_OUT)
        })
        .map(|claim| {
            let session = &claim.header.session;
            (claim.statement.session == *session, session)
        })
        .min()?;
    Some(session.clone())
}

impl Candidate<'_> {
    /// A compactor's replay can complete a native Claude Code response, but
    /// its own session and parent describe the replay's placement.
    fn completes(
        &self,
        partial: &Self,
        tx: &Connection,
        reader: &mut crate::content::Reader,
    ) -> Result<bool> {
        let (current, original) = (self.statement, partial.statement);
        let message = &self.header.message;
        let prior = &partial.header.message;
        if self.kind != Some(SessionKind::Compaction)
            || partial.kind != Some(SessionKind::Main)
            || current.id != original.id
            || !current.id.starts_with("claude-code:")
            || current.content_named()
            || original.content_named()
            || !current.layout.is_complete()
            || !original.layout.is_complete()
            || message.role != polylogue_model::Role::Assistant
            || message.prompt_kind.is_some()
            || prior.prompt_kind.is_some()
            || matches!((&current.response_key, &original.response_key),
                (Some(a), Some(b)) if a != b)
        {
            return Ok(false);
        }
        let mut blocks = |claim: &Self| {
            let existing = claim.statement;
            parses::read_known_parse(
                tx,
                reader,
                &existing.text_keys,
                &existing.layout,
                &existing.hash,
                existing.stored,
            )
            .map(|parse| parse.message.blocks)
        };
        let original = blocks(partial)?;
        let complete = blocks(self)?;
        Ok(original != complete && continues(&original, &complete))
    }

    fn texts(&self) -> Result<Cow<'_, [i64]>> {
        match &self.header.sparse {
            Some(summary) => Ok(Cow::Borrowed(&summary.texts)),
            None => text_sequence(self.statement).map(Cow::Owned),
        }
    }

    fn parse(&self) -> compose::StatedMessage<'_> {
        compose::StatedMessage {
            input: &self.statement.input,
            route: self.statement.route,
            kind: self.kind,
            session: &self.header.session,
            observed: self.observed,
            completion: self.statement.completion,
            fullness: self.fullness,
            hash: &self.statement.hash,
            blocks: match &self.header.sparse {
                Some(summary) => summary.blocks.as_ref().map(|hash| hash.as_slice()),
                None => self.statement.blocks_hash.as_deref(),
            },
            has_content: self.header.blocks > 0,
            message: &self.header.message,
        }
    }
}

#[derive(Debug)]
struct ProjectedBlocks {
    measured: MeasuredBlocks,
    selection: polylogue_model::bundle::ShownBlocks,
    pieces: Vec<crate::content::ContentPiece>,
    text_ids: Vec<Option<i64>>,
}

pub(super) struct ReducedMessage<'a> {
    pub(super) content: &'a MessageStatement,
    pub(super) groups: Vec<(FieldGroup, &'a MessageStatement)>,
    header: Message,
    value: ProjectedBlocks,
    pub(super) session: String,
    order: Vec<u8>,
    in_progress: bool,
}

/// The statements of one shown message ID at the commit position.
pub(super) struct Selected {
    pub(super) standing: Vec<MessageStatement>,
    /// The statements that compete for its rows, in source order: each
    /// input's newest chain's, without retracted ones.
    pub(super) candidates: Vec<usize>,
    /// Content-named statements a newer complete chain of their input no
    /// longer holds: they belong to no row.
    pub(super) retracted: Vec<bool>,
    /// The origin's place: the least order key of the candidates.
    place: Option<Vec<u8>>,
}

/// One conversation's row of a shown message ID: the origin's (`None`)
/// or another conversation's own copy.
pub(super) struct ConversationRow<'s> {
    pub(super) conversation: Option<String>,
    /// Its statements, as indexes into [`Selected::standing`].
    pub(super) members: Vec<usize>,
    pub(super) id: String,
    pub(super) reduced: ReducedMessage<'s>,
}

/// A statement and its link to one of the rows its ID is shown with.
struct Member {
    pk: i64,
    /// Its row and how it stood apart from it before.
    was: (Option<i64>, Option<i64>),
    /// Its row now, as an index into [`ResolvedMessage::rows`].
    row: Option<usize>,
    /// How it stands apart from that row (`message_parse.apart`).
    apart: Option<i64>,
}

/// Everything the statements of one shown message ID give, ready to write.
pub(in crate::writer) struct ResolvedMessage {
    pub(super) shown: String,
    standing: Vec<Member>,
    rows: Vec<ResolvedRow>,
}

struct ResolvedRow {
    /// The row is another conversation's own copy of the shown message.
    copy: bool,
    session: String,
    message: NewMessage,
    /// The statements that supply field groups besides the selected one.
    groups: Vec<(&'static str, i64)>,
}

/// The rows an ID is shown with before it is composed: (row, session row)
/// and each copy's (row, ID, session row).
#[derive(Default)]
pub(super) struct ShownRows {
    row: Option<(i64, i64)>,
    copies: Vec<(i64, String, i64)>,
}

impl<'c> Reducer<'c> {
    /// What the statements of the shown ID `shown` give.
    pub(super) fn resolve(&mut self, shown: &str) -> Result<ResolvedMessage> {
        let selected = self
            .select_statements(shown, None)?
            .expect("unrestricted selection");
        self.resolve_selected(shown, &selected)
    }

    fn resolve_selected(&mut self, shown: &str, selected: &Selected) -> Result<ResolvedMessage> {
        let mut rows = Vec::with_capacity(1);
        // Each row's statements, and what its selected one states.
        let mut states = Vec::with_capacity(1);
        for row in self.conversation_rows(shown, selected)? {
            let ConversationRow {
                conversation,
                members,
                id,
                mut reduced,
            } = row;
            let message = self.bind_message(&id, &mut reduced)?;
            let mut groups: Vec<_> = reduced
                .groups
                .iter()
                .map(|(group, source)| (group.as_str(), source.pk))
                .collect();
            groups.sort_unstable();
            states.push((members, &reduced.content.hash));
            rows.push(ResolvedRow {
                copy: conversation.is_some(),
                session: reduced.session,
                message,
                groups,
            });
        }
        let mut standing = Vec::with_capacity(selected.standing.len());
        for (i, statement) in selected.standing.iter().enumerate() {
            // The row its conversation shows, or the origin's: a statement
            // an input's newer chain supersedes still belongs to that one.
            // A retracted one belongs to none.
            let row = (!selected.retracted[i] && !rows.is_empty())
                .then(|| states.iter().position(|(members, _)| members.contains(&i)))
                .map(|row| row.unwrap_or(0));
            let apart = match row {
                Some(row) if rows[row].session == self.ids.session(&statement.session)? => {
                    (statement.hash != *states[row].1).then_some(1)
                }
                _ => Some(2),
            };
            standing.push(Member {
                pk: statement.pk,
                was: (statement.message_pk, statement.apart),
                row,
                apart,
            });
        }
        Ok(ResolvedMessage {
            shown: shown.to_owned(),
            standing,
            rows,
        })
    }

    /// The shown messages whose first statement is among those with the
    /// keys `first..=last`, each resolved from all of its statements: the
    /// ranges of the table together resolve every shown message once.
    pub(super) fn resolve_range(
        &mut self,
        (first, last): (i64, i64),
    ) -> Result<Vec<ResolvedMessage>> {
        let conn = self.conn;
        let mut resolved = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // Release the range cursor before resolving any bodies. The
        // statements and bindings are fixed for the duration of this fill,
        // but the writer commits other ranges while this worker resolves.
        let keys = conn
            .prepare_cached(STATED_IN_RANGE)?
            .query_map([first, last], |r| <(i64, String, String)>::try_from(r))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (pk, id, session) in keys {
            let shown = self.shown_message(&session, &id)?;
            if seen.contains(&shown) {
                continue;
            }
            if let Some(selected) = self.select_statements(&shown, Some(pk))? {
                resolved.push(self.resolve_selected(&shown, &selected)?);
            }
            seen.insert(shown);
        }
        Ok(resolved)
    }

    fn body(
        &mut self,
        existing: &MessageStatement,
        versions: &SparseVersions<'_>,
    ) -> Result<parses::StoredParse> {
        #[cfg(any(test, feature = "fixture"))]
        super::super::counted::VALUES_READ.add(1);
        if !existing.layout.is_complete() {
            return parses::merge_version(
                self.conn,
                &mut self.reader,
                &versions[existing.hash.as_slice()],
            );
        }
        parses::read_known_parse(
            self.conn,
            &mut self.reader,
            &existing.text_keys,
            &existing.layout,
            &existing.hash,
            existing.stored,
        )
    }

    /// The statements of shown ID `shown` at the commit position, which of
    /// them compete for its rows, and where the origin is placed.
    /// During a fill only the earliest statement owns the decision.
    /// Stop at the first witness of an earlier owner, after resolving
    /// aliases so equal stated IDs in different sessions stay distinct.
    fn select_statements(&mut self, shown: &str, owner: Option<i64>) -> Result<Option<Selected>> {
        let tx = self.conn;
        let mut standing = Vec::new();
        for stated_id in self.ids.stated_messages(shown)? {
            let mut query = tx.prepare_cached(&BY_ID)?;
            let mut rows = query.query([stated_id])?;
            while let Some(row) = rows.next()? {
                let existing = statement(row)?;
                if self.shown_message(&existing.session, &existing.id)? == shown {
                    if owner.is_some_and(|pk| existing.pk < pk) {
                        return Ok(None);
                    }
                    standing.push(existing);
                }
            }
        }
        // Each input counts once, with its newest chain stating this message.
        // Superseded content names remain available as source facts.
        let mut candidates: Vec<usize> = (0..standing.len()).collect();
        self.facts.keep_newest_chains(tx, &mut candidates, |&i| {
            (standing[i].input_pk, standing[i].chain)
        })?;
        let mut retracted = vec![false; standing.len()];
        for (i, existing) in standing.iter().enumerate() {
            retracted[i] = existing.content_named()
                && self
                    .facts
                    .newer_complete(tx, existing.input_pk, existing.chain)?;
        }
        candidates.retain(|&i| !retracted[i]);
        candidates.sort_unstable_by_key(|&i| standing[i].source_order());
        // The origin keeps the place every statement of the ID gives it, so
        // a conversation's own message never moves the origin's among its
        // neighbours, which those statements also place.
        let place = candidates
            .iter()
            .map(|&i| standing[i].display_order())
            .min_by(|a, b| order_rank(a).cmp(&order_rank(b)));
        if let Some(pk) = owner
            && !standing.iter().any(|s| s.pk == pk)
        {
            return Ok(None);
        }
        Ok(Some(Selected {
            standing,
            candidates,
            retracted,
            place,
        }))
    }

    /// The row each conversation that recorded `shown` shows of it: the
    /// origin's under `shown`, and each other's under its own copy's name
    /// ([`own_copy_name`]).
    pub(super) fn conversation_rows<'s>(
        &mut self,
        shown: &str,
        selected: &'s Selected,
    ) -> Result<Vec<ConversationRow<'s>>> {
        let Selected {
            standing,
            candidates,
            place,
            ..
        } = selected;
        let groups = if candidates.is_empty() {
            Vec::new()
        } else {
            self.conversations(standing, candidates.clone())?
        };
        let mut rows = Vec::with_capacity(groups.len());
        for (conversation, members) in groups {
            let mut reduced = self.reduce_message(shown, standing, &members)?;
            let id = match &conversation {
                None => {
                    if let Some(place) = place {
                        reduced.order = place.clone();
                    }
                    shown.to_owned()
                }
                Some(conversation) => {
                    let versions = sparse_versions(standing);
                    let body = self.body(reduced.content, &versions)?;
                    let id = own_copy_name(shown, conversation, &body.message.blocks)?;
                    reduced.header.id = MessageId::parse(&id).map_err(StoreError::internal)?;
                    reduced.header.session =
                        SessionId::parse(conversation).map_err(StoreError::internal)?;
                    reduced.session = conversation.clone();
                    id
                }
            };
            rows.push(ConversationRow {
                conversation,
                members,
                id,
                reduced,
            });
        }
        Ok(rows)
    }

    /// The statements of one shown ID by the conversation that recorded
    /// them, the origin's first (`None`). A statement in a copy run of its
    /// chain belongs to the run's child; any other to its shown session. A
    /// compaction's restatement, a statement without blocks or of only some
    /// of them, and one that agrees with the origin's (the same blocks, the
    /// same texts, or a reading caught while the origin's was written)
    /// belong to the origin.
    fn conversations(
        &mut self,
        standing: &[MessageStatement],
        candidates: Vec<usize>,
    ) -> Result<Vec<(Option<String>, Vec<usize>)>> {
        let tx = self.conn;
        let first = &standing[candidates[0]].blocks_hash;
        if candidates
            .iter()
            .all(|&i| standing[i].blocks_hash == *first)
        {
            return Ok(vec![(None, candidates)]);
        }
        // conversation -> (members, the sessions its copies came from)
        let mut by: BTreeMap<String, (Vec<usize>, BTreeSet<String>)> = BTreeMap::new();
        let mut shared = Vec::new();
        for &i in &candidates {
            let existing = &standing[i];
            if existing.blocks_hash.is_none()
                || !existing.layout.is_complete()
                || self.facts.kind(tx, existing)? == Some(SessionKind::Compaction)
            {
                shared.push(i);
                continue;
            }
            let copy: Option<(String, String)> = tx
                .prepare_cached(
                    "SELECT p.child_id,p.parent_id FROM shared_prefix p
                     WHERE p.input_pk=?1 AND p.chain=?2 AND p.child_id<>?3
                       AND ((p.mode='from_chain' AND p.parent_id=?3)
                            OR EXISTS(SELECT 1 FROM shared_prefix_message w
                                      WHERE w.prefix_pk=p.pk AND w.message_id=?4))
                     ORDER BY p.child_id LIMIT 1",
                )?
                .query_row(
                    params![
                        existing.input_pk,
                        existing.chain,
                        existing.session,
                        existing.id
                    ],
                    |row| <(String, String)>::try_from(row),
                )
                .optional()?;
            let (conversation, from) = match copy {
                Some((child, parent)) => {
                    (self.ids.session(&child)?, Some(self.ids.session(&parent)?))
                }
                None => (self.ids.session(&existing.session)?, None),
            };
            let entry = by.entry(conversation).or_default();
            entry.0.push(i);
            entry.1.extend(from);
        }
        if by.len() < 2 {
            return Ok(vec![(None, candidates)]);
        }
        let names: Vec<String> = by.keys().cloned().collect();
        let mut origins = Vec::new();
        for origin in &names {
            let mut all = true;
            for other in names.iter().filter(|other| *other != origin) {
                let copied = by[other].1.contains(origin);
                if !copied
                    && !tx.exists(
                        "SELECT EXISTS(SELECT 1 FROM link_parse WHERE child_id=?1 AND parent_id=?2
                                         AND kind<>'reference')
                             OR EXISTS(SELECT 1 FROM shared_prefix WHERE child_id=?1 AND parent_id=?2)",
                        params![other, origin],
                    )?
                {
                    all = false;
                    break;
                }
            }
            if all {
                origins.push(origin.clone());
            }
        }
        // Without one recorded origin the conversations are not known to
        // copy one another, and their statements compose one message.
        let [origin] = origins.as_slice() else {
            return Ok(vec![(None, candidates)]);
        };
        let origin = origin.clone();
        let (mut kept, _) = by.remove(&origin).expect("the origin is a conversation");
        let mut groups = Vec::new();
        for (conversation, (members, _)) in by {
            if self.agrees(standing, &kept, &members)? {
                kept.extend(members);
            } else {
                groups.push((Some(conversation), members));
            }
        }
        kept.extend(shared);
        kept.sort_unstable_by_key(|&i| standing[i].source_order());
        groups.insert(0, (None, kept));
        Ok(groups)
    }

    /// Whether some statement of `members` says what one of `origin` says.
    fn agrees(
        &mut self,
        standing: &[MessageStatement],
        origin: &[usize],
        members: &[usize],
    ) -> Result<bool> {
        for &m in members {
            for &o in origin {
                let (copy, original) = (&standing[m], &standing[o]);
                if copy.blocks_hash == original.blocks_hash {
                    return Ok(true);
                }
                let texts = text_sequence(copy)?;
                if !texts.is_empty() && texts == text_sequence(original)? {
                    return Ok(true);
                }
                if copy.completion == FinishState::InProgress && original.layout.is_complete() {
                    let blocks = |tx, reader: &mut _, s: &MessageStatement| {
                        parses::read_known_parse(
                            tx,
                            reader,
                            &s.text_keys,
                            &s.layout,
                            &s.hash,
                            s.stored,
                        )
                        .map(|parse| parse.message.blocks)
                    };
                    let partial = blocks(self.conn, &mut self.reader, copy)?;
                    let whole = blocks(self.conn, &mut self.reader, original)?;
                    if caught_while_written(&partial, &whole) {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Finds how full each reading of a cloud session's item is, where they
    /// disagree on it: retrieved records of the session and the copies made
    /// of it repeat its items, each as the item stood or as much of it as the
    /// copying program kept.
    fn measure_readings(
        &mut self,
        candidates: &mut [Candidate<'_>],
        versions: &SparseVersions<'_>,
    ) -> Result<()> {
        if candidates
            .windows(2)
            .all(|pair| pair[0].statement.blocks_hash == pair[1].statement.blocks_hash)
        {
            return Ok(());
        }
        let mut of_cloud = false;
        for candidate in candidates.iter() {
            let attrs = &candidate.header.message.attrs;
            of_cloud |= attrs.contains_key(polylogue_model::cloud::COPIED_OUT)
                || self
                    .facts
                    .is_cloud_snapshot(self.conn, candidate.statement.input_pk)?;
        }
        if !of_cloud {
            return Ok(());
        }
        let mut known = HashMap::new();
        for candidate in candidates {
            let fullness = match known.entry(candidate.statement.blocks_hash.as_ref()) {
                std::collections::hash_map::Entry::Occupied(found) => *found.get(),
                std::collections::hash_map::Entry::Vacant(unknown) => {
                    let body = self.body(candidate.statement, versions)?;
                    *unknown.insert(compose::Fullness::of(&body.message.blocks))
                }
            };
            candidate.fullness = Some(fullness);
        }
        Ok(())
    }

    /// Resolve a message at the accepted statement set before changing its row.
    fn reduce_message<'a>(
        &mut self,
        id: &str,
        standing: &'a [MessageStatement],
        members: &[usize],
    ) -> Result<ReducedMessage<'a>> {
        let tx = self.conn;
        let versions = sparse_versions(standing);
        let (main, owner, groups, header) = if let [only] = members {
            (*only, None, Vec::new(), None)
        } else {
            // Nothing can borrow these fields after this selection. Even a
            // large repeated piece needs just one header while its statements live.
            let mut headers = HashMap::new();
            let mut candidates = Vec::with_capacity(members.len());
            for &i in members {
                let existing = &standing[i];
                let range = existing.stored;
                let source = if existing.layout.is_complete() {
                    HeaderSource::Piece((range.group, range.start, range.length))
                } else {
                    HeaderSource::Union(&existing.hash)
                };
                use std::collections::hash_map::Entry;
                let header = match headers.entry((existing.session.as_str(), source)) {
                    Entry::Occupied(slot) => Rc::clone(slot.get()),
                    Entry::Vacant(slot) => {
                        let (mut message, blocks, sparse) = if existing.layout.is_complete() {
                            header_decoded();
                            let (message, blocks) = crate::encoding::read_message_fields(
                                self.reader.bytes(tx, range)?,
                            )?;
                            (message, blocks, None)
                        } else {
                            let (message, blocks, summary) =
                                SparseSummary::of(self.body(existing, &versions)?)?;
                            (message, blocks, Some(summary))
                        };
                        let session = self.ids.session(&existing.session)?;
                        if let Some(parent) = &message.parent {
                            let stated = parent.to_string();
                            let named = self.ids.named_in(&session, &stated)?;
                            if named != stated {
                                message.parent =
                                    Some(MessageId::parse(&named).map_err(StoreError::internal)?);
                            }
                        }
                        Rc::clone(slot.insert(Rc::new(MessageHeader {
                            message,
                            blocks,
                            session,
                            sparse,
                        })))
                    }
                };
                if existing.layout.is_complete() {
                    existing.layout.check_count(header.blocks)?;
                }
                candidates.push(Candidate {
                    statement: existing,
                    header,
                    kind: self.facts.kind(tx, existing)?,
                    observed: self.facts.export_activity_at(tx, existing)?,
                    fullness: None,
                });
            }
            self.measure_readings(&mut candidates, &versions)?;
            let owner = if candidates
                .iter()
                .all(|claim| claim.header.session == candidates[0].header.session)
            {
                None
            } else if id.starts_with("chatgpt:") {
                self.chatgpt_owner(id, &candidates)?
            } else {
                cloud_owner(&candidates)
            };
            let composed = {
                let inputs: Vec<_> = candidates.iter().map(Candidate::parse).collect();
                let ids = std::cell::RefCell::new(&mut self.ids);
                let reader = std::cell::RefCell::new(&mut self.reader);
                let known = &mut self.stated_parents;
                let mut resolved = BTreeMap::new();
                let mut stating = HashMap::new();
                let mut main_texts = None;
                let mut twins = HashMap::new();
                compose::message::<StoreError>(
                    &inputs,
                    owner.as_deref(),
                    |partial, copy| {
                        candidates[copy].completes(
                            &candidates[partial],
                            tx,
                            &mut reader.borrow_mut(),
                        )
                    },
                    |n| {
                        let Some(parent) = &inputs[n].message.parent else {
                            return Ok(false);
                        };
                        let key = (parent.to_string(), &candidates[n].header.session);
                        if let Some(&answer) = resolved.get(&key) {
                            return Ok(answer);
                        }
                        let answer = parent_is_stated(
                            tx,
                            &mut ids.borrow_mut(),
                            &mut stating,
                            key.1,
                            &key.0,
                        )?;
                        resolved.insert(key, answer);
                        Ok(answer)
                    },
                    |n, main| {
                        // The statement chosen for content is fixed for this comparison.
                        // Each sparse version has one ordered text sequence.
                        let candidate = &candidates[n];
                        let hash = candidate.statement.hash.as_slice();
                        if candidate.header.sparse.is_some()
                            && let Some(&same) = twins.get(hash)
                        {
                            return Ok(same);
                        }
                        let texts = candidate.texts()?;
                        if texts.is_empty() {
                            return Ok(false);
                        }
                        if main_texts.is_none() {
                            main_texts = Some(candidates[main].texts()?);
                        }
                        let same = main_texts.as_ref() == Some(&texts);
                        if candidate.header.sparse.is_some() {
                            twins.insert(hash, same);
                        }
                        Ok(same)
                    },
                    |session, id| {
                        let key = (session.to_owned(), id.to_owned());
                        if let Some(parents) = known.get(&key) {
                            return Ok(parents.clone());
                        }
                        let parents = stated_parents(
                            tx,
                            &mut reader.borrow_mut(),
                            &mut ids.borrow_mut(),
                            session,
                            id,
                        )?;
                        known.insert(key, parents.clone());
                        Ok(parents)
                    },
                )?
                .expect("statements are not empty")
            };
            let groups: Vec<_> = composed
                .groups
                .into_iter()
                .map(|(group, n)| (group, &standing[members[n]]))
                .collect();
            let main = members[composed.main];
            let session =
                owner.unwrap_or_else(|| candidates[composed.placement].header.session.clone());
            (main, Some(session), groups, Some(composed.message))
        };
        let content = &standing[main];
        // Selection already composed a header for multiple statements. A
        // singleton takes the fields its parse prepared with its blocks.
        let (mut message, value) = if let Some(mut value) = self.prepared.take(content) {
            let prepared = value.measured.header.take();
            let message = match (header, prepared) {
                (Some(message), _) => message,
                (None, Some(message)) => {
                    #[cfg(debug_assertions)]
                    {
                        let stored = crate::encoding::read_message_fields(
                            self.reader.bytes(tx, content.stored)?,
                        )?
                        .0;
                        debug_assert_eq!(stored, *message, "a prepared header is its stored one");
                    }
                    *message
                }
                (None, None) => {
                    header_decoded();
                    let (message, count) = crate::encoding::read_message_fields(
                        self.reader.bytes(tx, content.stored)?,
                    )?;
                    content.layout.check_count(count)?;
                    message
                }
            };
            (message, value)
        } else {
            let mut stored = self.body(content, &versions)?;
            let value = ProjectedBlocks {
                measured: MeasuredBlocks::of(std::mem::take(&mut stored.message.blocks)),
                selection: stored.selection,
                pieces: stored.pieces,
                text_ids: stored.text_ids,
            };
            (header.unwrap_or(stored.message), value)
        };
        let session = match owner {
            Some(owner) => owner,
            None => self.ids.session(&content.session)?,
        };
        message.id = MessageId::parse(id).map_err(StoreError::internal)?;
        message.session = SessionId::parse(&session).map_err(StoreError::internal)?;
        if let Some(parent) = &message.parent {
            let renamed = self.ids.named_in(&session, &parent.to_string())?;
            message.parent = Some(MessageId::parse(&renamed).map_err(StoreError::internal)?);
        }
        // Another statement can establish that this response finished
        // without contributing a stop reason to the shown content.
        let in_progress = content.completion == FinishState::InProgress
            && members
                .iter()
                .all(|&i| standing[i].completion != FinishState::Finished);
        // An unknown order time never pulls the message to the start.
        let order = members
            .iter()
            .map(|&i| standing[i].display_order())
            .min_by(|a, b| order_rank(a).cmp(&order_rank(b)))
            .expect("statements are not empty");
        Ok(ReducedMessage {
            content,
            groups,
            header: message,
            value,
            session,
            order,
            in_progress,
        })
    }

    /// Resolve value, price, placement and block columns together for
    /// new and existing destinations under the same final identities.
    pub(super) fn bind_message(
        &mut self,
        id: &str,
        reduced: &mut ReducedMessage<'_>,
    ) -> Result<NewMessage> {
        let ReducedMessage {
            content,
            header: message,
            value,
            session,
            order,
            in_progress,
            ..
        } = reduced;
        let place = RowPlace {
            order,
            in_progress: *in_progress,
            original_blocks: (value.selection.block_count != value.pieces.len() as u64)
                .then_some(value.selection.block_count),
            statement_pk: content.pk,
        };
        message.blocks = std::mem::take(&mut value.measured.blocks);
        if value.pieces.len() != message.blocks.len()
            || value.text_ids.len() != message.blocks.len()
            || value.measured.metrics.len() != message.blocks.len()
        {
            return Err(StoreError::Internal(
                "prepared message differs from its parsed blocks".into(),
            ));
        }
        value.selection.validate(message.blocks.len())?;
        let markers = if *in_progress {
            Vec::new()
        } else {
            polylogue_model::markup::extract(message)
                .into_iter()
                .map(Into::into)
                .collect()
        };
        let new_row = message_row(
            value_columns(
                message,
                crate::encoding::time_bytes(message.at, message.time_accuracy())?,
                value.measured.words,
            ),
            &place,
        );
        let origin = message.session.origin().as_str().to_owned();
        let mut blocks = Vec::with_capacity(message.blocks.len());
        for (idx, (block, piece)) in message.blocks.iter().zip(&value.pieces).enumerate() {
            let ordinal = value.selection.block_ordinals[idx];
            let mut facts = block_facts(block);
            facts.call_id = facts
                .call_id
                .as_deref()
                .map(|call| self.ids.call(session, &origin, call))
                .transpose()?;
            blocks.push(NewBlock {
                facts,
                text_id: value.text_ids[idx],
                piece: *piece,
                call: call_facts(block),
                result: matches!(block, Block::ToolResult { .. }).then(|| ResultOutcome::of(block)),
                source_position: (ordinal != idx as u64).then(|| ordinal.to_string()),
            });
        }
        // Match the input counts by value_columns, after pricing
        // the full value. Entries use the body's provider call IDs, while
        // the resolved IDs above belong to pairing.
        let usage = &mut message.usage;
        for count in [
            &mut usage.input,
            &mut usage.cached_input,
            &mut usage.cache_write,
        ] {
            *count = count.filter(|n| i64::try_from(*n).is_ok());
        }
        let entries = self.with_entries.then(|| {
            measured_message_entries(
                message,
                &value.selection.block_ordinals,
                MessagePlace::default(),
                std::mem::take(&mut value.measured.metrics),
            )
        });
        let at = message.at.map(Timestamp::unix_ms);
        let parent = message.parent.as_ref().map(ToString::to_string);
        Ok(NewMessage {
            turn: message
                .attrs
                .get("turn_id")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            pk: None,
            id: id.to_owned(),
            session_pk: 0,
            parent,
            at,
            order: std::mem::take(order),
            row: new_row,
            markers,
            blocks,
            entries,
        })
    }

    fn chatgpt_owner(&mut self, id: &str, candidates: &[Candidate<'_>]) -> Result<Option<String>> {
        let tx = self.conn;
        let claims = candidates
            .iter()
            .map(|candidate| {
                let message = &candidate.header.message;
                Ok(compose::ChatGptPlacement {
                    session: &candidate.header.session,
                    message,
                    start: self.facts.chatgpt_start(tx, candidate.statement)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut copies = tx.prepare_cached(
            "SELECT DISTINCT r.child_id, r.parent_id FROM shared_prefix_message m
             JOIN shared_prefix r ON r.pk=m.prefix_pk
             WHERE m.message_id=?1 AND r.mode='listed'",
        )?;
        let copies = copies.query_map([id], |row| <(String, String)>::try_from(row))?;
        compose::chatgpt_owner(claims, copies.map(|copy| Ok(copy?)))
    }
}

impl CompositionWork<'_, '_> {
    /// Joins first statements of an ID by their chain to the shown message
    /// when composing it again cannot change any row; any other is composed.
    ///
    /// Such a statement `a` must state, in every fact composition reads,
    /// what the statement shown (`s`) states: content and block hashes,
    /// stated session, route, completion, ID kind, session kind and export
    /// time, with complete layouts. Then:
    /// - placement: a known order time outranks an unknown one, even though
    ///   unknown times sort first on display. By that rule `a` cannot
    ///   improve the placement shown;
    /// - grouping: no conversation holds a copy of the message, and `a` has
    ///   `s`'s blocks, so it joins `s`'s conversation;
    /// - integrity: no statement of the ID holds a sparse view, whose
    ///   agreement with every other statement composition checks;
    /// - fields: each field group comes from the first of its eligible
    ///   statements by an order whose last tie-break is the input ID. `a`
    ///   is eligible wherever `s` is and ties `s` up to the input, so it
    ///   can supply a group only in place of a statement of the same
    ///   content, which states the same values; with an input ID after `s`'s
    ///   and after every other supplier's it supplies none.
    ///
    /// `a`'s input states nothing else of the ID, so no input's newest
    /// chain changes and nothing is retracted.
    pub(super) fn screen_message_additions(&mut self, touched: &mut ChangedNames) -> Result<()> {
        for (id, added) in std::mem::take(&mut touched.message_additions) {
            if touched.messages.contains_key(&id) {
                continue;
            }
            let pks: Vec<i64> = added.iter().map(|(pk, _)| *pk).collect();
            match self.joins_shown(&id, &pks)? {
                Some((shown, session_pk, key)) => {
                    for pk in pks {
                        set_membership(self.context.tx, pk, shown.message_pk, shown.apart)?;
                    }
                    self.context.changes.repeated_message(session_pk, key);
                }
                None => {
                    let change = touched.messages.entry(id).or_default();
                    for (_, place) in added {
                        change.merge(ChangedMessage { place: Some(place) });
                    }
                }
            }
        }
        Ok(())
    }

    /// The shown statement the statements `pks` of `id` join, if they change
    /// no row, with its session's key and its place there.
    fn joins_shown(
        &mut self,
        id: &str,
        pks: &[i64],
    ) -> Result<Option<(MessageStatement, i64, crate::summary::Key)>> {
        let tx = self.context.tx;
        let Some((message_pk, copy_of, shown, order, session_pk)) = tx
            .prepare_cached(SHOWN_ROW)?
            .query_row([id], |row| {
                <(i64, Option<String>, Option<i64>, Vec<u8>, i64)>::try_from(row)
            })
            .optional()?
        else {
            return Ok(None);
        };
        let Some(shown) = shown else { return Ok(None) };
        let found = |sql: &str| -> Result<bool> {
            Ok(tx
                .prepare_cached(sql)?
                .query_row([id], |_| Ok(()))
                .optional()?
                .is_some())
        };
        if copy_of.is_some() || found(COPIED)? || found(SPARSE_STATED)? {
            return Ok(None);
        }
        let Some(main) = statements(tx, &BY_PK, [shown])?.pop() else {
            return Ok(None);
        };
        if main.id != id || !main.layout.is_complete() {
            return Ok(None);
        }
        let suppliers: Vec<String> = tx
            .prepare_cached(SUPPLIER_INPUTS)?
            .query_map([message_pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let main_kind = self.reducer.facts.kind(tx, &main)?;
        let main_observed = self.reducer.facts.export_activity_at(tx, &main)?;
        let main_capture = self.reducer.facts.is_capture(tx, main.input_pk)?;
        let mut inputs = BTreeSet::from([main.input_pk]);
        for &pk in pks {
            let Some(added) = statements(tx, &BY_PK, [pk])?.pop() else {
                return Ok(None);
            };
            let same = added.id == main.id
                && added.hash == main.hash
                && added.blocks_hash == main.blocks_hash
                && added.session == main.session
                && added.route == main.route
                && added.completion == main.completion
                && added.id_kind == main.id_kind
                && added.layout.is_complete()
                && order_rank(&added.display_order()) >= order_rank(&order)
                && added.input.as_str() > main.input.as_str()
                && suppliers
                    .iter()
                    .all(|input| added.input.as_str() > input.as_str())
                && inputs.insert(added.input_pk);
            // A content-named statement a newer complete chain of its input
            // no longer holds is retracted: it belongs to no row, which
            // full selection decides.
            // Marks of repeated messages tell a capture's parses from others.
            if !same
                || self.reducer.facts.is_capture(tx, added.input_pk)? != main_capture
                || self.reducer.facts.kind(tx, &added)? != main_kind
                || self.reducer.facts.export_activity_at(tx, &added)? != main_observed
                || (added.content_named()
                    && self
                        .reducer
                        .facts
                        .newer_complete(tx, added.input_pk, added.chain)?)
            {
                return Ok(None);
            }
            for chain in self.input_chains(added.input_pk)? {
                if chain != added.chain
                    && tx
                        .prepare_cached(INPUT_STATES)?
                        .query_row(params![added.input_pk, chain, id], |_| Ok(()))
                        .optional()?
                        .is_some()
                {
                    return Ok(None);
                }
            }
        }
        let key = crate::summary::Key::message(&order, id);
        Ok(Some((main, session_pk, key)))
    }

    /// Compose the projections of one shown ID from its statements at the
    /// commit position, then link every associated statement to its row.
    /// Each conversation shows what its own source recorded: the origin
    /// keeps the ID, and a conversation whose statements say something else
    /// shows its own message, named by its content ([`own_copy_name`]).
    pub(super) fn compose_message(
        &mut self,
        shown: &str,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<Vec<String>> {
        match self.shown_rows(shown)? {
            Ok(rows) => {
                let resolved = self.reducer.resolve(shown)?;
                self.write_message(resolved, rows, fresh)
            }
            Err(origin) => self.compose_message(&origin, fresh),
        }
    }

    /// The rows `shown` has now. A conversation's own message is composed
    /// with the ID it shares, which is given instead.
    pub(super) fn shown_rows(&self, shown: &str) -> Result<std::result::Result<ShownRows, String>> {
        let tx = self.context.tx;
        let row: Option<(i64, i64, Option<String>)> = tx
            .prepare_cached("SELECT pk,session_pk,copy_of FROM message WHERE id=?1")?
            .query_row([shown], |row| <(i64, i64, Option<String>)>::try_from(row))
            .optional()?;
        if let Some((_, _, Some(origin))) = &row
            && origin != shown
        {
            return Ok(Err(origin.clone()));
        }
        let copies = tx
            .prepare_cached("SELECT pk,id,session_pk FROM message WHERE copy_of=?1")?
            .query_map([shown], |row| <(i64, String, i64)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Ok(ShownRows {
            row: row.map(|(pk, session_pk, _)| (pk, session_pk)),
            copies,
        }))
    }

    /// Writes what the statements of a shown ID give where it differs from
    /// the rows `shown_rows` it has; returns the sessions that show it.
    pub(super) fn write_message(
        &mut self,
        resolved: ResolvedMessage,
        shown_rows: ShownRows,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<Vec<String>> {
        let tx = self.context.tx;
        let ShownRows { row, copies } = shown_rows;
        let ResolvedMessage {
            shown,
            standing,
            rows,
        } = resolved;
        if standing.is_empty() && row.is_none() && copies.is_empty() {
            return Ok(Vec::new());
        }
        self.composed += 1;
        let mut sessions = Vec::new();
        let mut produced: Vec<i64> = Vec::with_capacity(rows.len());
        for resolved in rows {
            let ResolvedRow {
                copy,
                session,
                mut message,
                groups,
            } = resolved;
            let existing = if copy {
                copies
                    .iter()
                    .find(|(_, copy, _)| *copy == message.id)
                    .map(|(pk, _, session_pk)| (*pk, *session_pk))
            } else {
                row
            };
            message.place(self.session_row(&session)?);
            sessions.push(session);
            if let Some(entries) = message.entries.take() {
                self.context.changes.projected_message(&message.id, entries);
            }
            if !copy
                && existing.is_none()
                && copies.is_empty()
                && standing.len() == 1
                && standing[0].was.0.is_none()
                && standing[0].apart.is_none()
            {
                // A single statement has no exceptional supplying statements. The paged
                // insert links it by statement_pk and pairs its calls.
                debug_assert!(groups.is_empty());
                fresh.push(message);
                return Ok(sessions);
            }
            let pk = self.show_message(message, &groups, existing)?;
            let copy_of = copy.then_some(shown.as_str());
            if tx
                .prepare_cached("UPDATE message SET copy_of=?2 WHERE pk=?1 AND copy_of IS NOT ?2")?
                .execute(params![pk, copy_of])?
                > 0
            {
                self.written += 1;
            }
            produced.push(pk);
        }
        let ours: Vec<(i64, i64, String)> = row
            .map(|(pk, session_pk)| (pk, session_pk, shown))
            .into_iter()
            .chain(
                copies
                    .into_iter()
                    .map(|(pk, id, session_pk)| (pk, session_pk, id)),
            )
            .collect();
        for (pk, session_pk, id) in &ours {
            if !produced.contains(pk) {
                // The session that showed it is settled again: a conversation
                // shown only by its own copy ends with it.
                if let Some(session) = tx
                    .prepare_cached("SELECT id FROM session WHERE pk=?1")?
                    .query_row([session_pk], |row| row.get::<_, String>(0))
                    .optional()?
                {
                    sessions.push(session);
                }
                self.remove_message(*pk, *session_pk, id)?;
                self.written += 1;
            }
        }
        for member in &standing {
            let now = (member.row.map(|row| produced[row]), member.apart);
            if let Some(old) = member.was.0
                && Some(old) != now.0
                && !ours.iter().any(|(pk, ..)| *pk == old)
                && let Some((old_id, session_pk)) = tx
                    .prepare_cached("SELECT id,session_pk FROM message WHERE pk=?1")?
                    .query_row([old], |row| <(String, i64)>::try_from(row))
                    .optional()?
            {
                self.displaced.push(old_id);
                self.context.changes.whole_session(session_pk);
            }
            if member.was != now {
                set_membership(tx, member.pk, now.0, now.1)?;
            }
        }
        Ok(sessions)
    }

    pub(super) fn insert_page(&mut self, fresh: &mut Vec<NewMessage>) -> Result<()> {
        write_messages(
            self.context.tx,
            self.context.changes,
            fresh,
            true,
            Dependents {
                calls: &mut self.calls,
                events: &mut self.events,
                ids: &mut self.reducer.ids,
            },
        )?;
        self.written += fresh.len() as u64;
        fresh.clear();
        Ok(())
    }

    fn show_message(
        &mut self,
        mut message: NewMessage,
        routes: &[(&str, i64)],
        row: Option<(i64, i64)>,
    ) -> Result<i64> {
        let tx = self.context.tx;
        let mut written = false;
        let mut replace_blocks = true;
        if let Some((pk, old_session)) = row {
            message.pk = Some(pk);
            self.context.changes.message(tx, pk)?;
            let before = self.stored_message_columns(pk)?;
            let changed: Vec<usize> = (0..MESSAGE_COLUMNS.len())
                .filter(|&n| before[n] != message.row[n])
                .collect();
            replace_blocks = changed
                .iter()
                .any(|&n| HELD_BY_BLOCKS.contains(&MESSAGE_COLUMNS[n]))
                || !self.shows_blocks(pk, &message.blocks)? && !self.moves_blocks(pk, &message)?;
            if !changed.is_empty() {
                self.update_message(pk, &message.row, &changed)?;
                written = true;
            }
            if replace_blocks {
                self.clear_blocks(pk)?;
                if old_session != message.session_pk {
                    self.context.changes.session(old_session);
                }
            }
        }
        let pk = if replace_blocks {
            self.events_after(&message.id, true)?;
            written = true;
            write_messages(
                tx,
                self.context.changes,
                std::slice::from_mut(&mut message),
                false,
                Dependents {
                    calls: &mut self.calls,
                    events: &mut self.events,
                    ids: &mut self.reducer.ids,
                },
            )?[0]
        } else {
            let pk = message
                .pk
                .expect("an unchanged block set belongs to an existing message");
            self.compose_dependents(pk, &message.id, message.session_pk)?;
            pk
        };
        let stored_routes = tx.prepare_cached(
            "SELECT field_group,statement_pk FROM message_route WHERE message_pk=?1 ORDER BY field_group",
        )?
        .query_map([pk], |row| <(String, i64)>::try_from(row))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
        if !stored_routes
            .iter()
            .map(|(group, source)| (group.as_str(), *source))
            .eq(routes.iter().copied())
        {
            tx.prepare_cached("DELETE FROM message_route WHERE message_pk=?1")?
                .execute([pk])?;
            for (group, source) in routes {
                tx.prepare_cached(
                    "INSERT INTO message_route(message_pk,field_group,statement_pk) VALUES (?1,?2,?3)",
                )?.execute(params![pk, group, source])?;
            }
            written = true;
        }
        self.written += u64::from(written);
        Ok(pk)
    }

    /// What is computed from a composed message and so computed again with
    /// it, whether or not composition changed its rows: its session's
    /// summaries, the events that follow it, and the pairing of the calls
    /// it makes or answers. Each compares before it writes. Which outcomes
    /// a call is paired with, and where an event that follows the message
    /// is placed, depend on more than the message's own columns (the names
    /// its session has, the statements beside it), so an unchanged row
    /// does not say they are unchanged.
    pub(super) fn compose_dependents(&mut self, pk: i64, id: &str, session_pk: i64) -> Result<()> {
        self.context.changes.session(session_pk);
        self.events_after(id, false)?;
        for call in self
            .tx()
            .prepare_cached(
                "SELECT DISTINCT call_id FROM block WHERE message_pk=?1 AND call_id IS NOT NULL",
            )?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            self.calls.insert((session_pk, call?));
        }
        Ok(())
    }

    /// Points the message's block rows at `message`'s content where that is
    /// all that differs. A group holds what a parse states of a message
    /// beside its blocks, so any other change of it stores the same blocks
    /// at another place. Every value the block and call rows hold is
    /// compared; what they do not hold is read from the content.
    fn moves_blocks(&mut self, message_pk: i64, message: &NewMessage) -> Result<bool> {
        let tx = self.context.tx;
        let mut statement = tx.prepare_cached(
            "SELECT b.pk,b.position,b.text_id,b.call_id,b.source_position,b.kind,
                    b.blob_hash,b.media_type,b.file_name,b.size,b.url,b.direction,b.encrypted,
                    b.other_type,t.pk IS NOT NULL,t.poll,t.tool,t.action,t.directory,t.command,
                    t.path,t.run_by_script,t.command_norm
             FROM block b LEFT JOIN tool_call t ON t.call_block_pk=b.pk
             WHERE b.message_pk=?1 ORDER BY b.position",
        )?;
        let mut stored = statement.query([message_pk])?;
        let mut pks = Vec::with_capacity(message.blocks.len());
        while let Some(row) = stored.next()? {
            let Some(block) = message.blocks.get(pks.len()) else {
                return Ok(false);
            };
            let text = |n: usize| row.get::<_, Option<String>>(n);
            let mut same = row.get::<_, i64>(1)? == pks.len() as i64
                && row.get::<_, Option<i64>>(2)? == block.text_id
                && text(3)? == block.facts.call_id
                && text(4)? == block.source_position
                && text(5)?.as_deref() == Some(block.facts.kind)
                && row.get::<_, bool>(14)? == block.call.is_some();
            for (n, value) in block.facts.tail.iter().enumerate() {
                same = same && row.get::<_, Value>(6 + n)? == *value;
            }
            if let (true, Some(call)) = (same, &block.call) {
                same = row.get::<_, bool>(15)? == call.poll
                    && text(16)? == call.tool
                    && text(17)?.as_deref() == Some(call.action)
                    && text(18)? == call.directory
                    && text(19)? == call.command
                    && text(20)? == call.path
                    && row.get::<_, bool>(21)? == call.run_by_script
                    && text(22)? == call.command_norm;
            }
            if !same {
                return Ok(false);
            }
            pks.push(row.get::<_, i64>(0)?);
        }
        if pks.len() != message.blocks.len() {
            return Ok(false);
        }
        for (pk, block) in pks.into_iter().zip(&message.blocks) {
            tx.prepare_cached(
                "UPDATE block SET content_group=?2,content_start=?3,content_length=?4,
                        data_length=?5 WHERE pk=?1",
            )?
            .execute(params![
                pk,
                block.piece.group,
                block.piece.start,
                block.piece.length,
                block.piece.data_length
            ])?;
        }
        tx.prepare_cached("DELETE FROM message_marker WHERE message_pk=?1")?
            .execute([message_pk])?;
        for marker in &message.markers {
            super::insert::insert_marker(tx, message_pk, marker)?;
        }
        self.written += 1;
        Ok(true)
    }

    /// The piece, text and resolved call together identify the block
    /// value. A sparse projection also preserves the source ordinal.
    fn shows_blocks(&self, message_pk: i64, blocks: &[NewBlock]) -> Result<bool> {
        let stored = self
            .tx()
            .prepare_cached(
                "SELECT position,text_id,call_id,source_position,content_group,content_start,
                        content_length,data_length FROM block WHERE message_pk=?1 ORDER BY position",
            )?
            .query_map([message_pk], |r| Ok((
                <(i64, Option<i64>, Option<String>, Option<String>)>::try_from(r)?,
                crate::content::ContentPiece::of(r, 4)?,
            )))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(stored.len() == blocks.len()
            && stored.iter().zip(blocks).enumerate().all(
                |(idx, (((position, text_id, call_id, source_position), piece), block))| {
                    *position == idx as i64
                        && *text_id == block.text_id
                        && *call_id == block.facts.call_id
                        && *source_position == block.source_position
                        && *piece == block.piece
                },
            ))
    }
}
