//! Retained message statements and the projection composed from them.
//! A statement keeps its source identity when selection, field credit or
//! displayed membership changes.

use super::*;
use crate::content::ContentRange;
use crate::encoding::ParseLayout;
use polylogue_model::IdKind;
use polylogue_model::bundle::BlockUnion;
use polylogue_model::read::{MessagePlace, measured_message_entries};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::rc::Rc;

#[cfg(test)]
mod tests;

/// One chain's statement of a message.
#[derive(Debug, Clone)]
pub(crate) struct MessageStatement {
    pub pk: i64,
    pub message_pk: Option<i64>,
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
    /// The message is named by its content.
    pub content_named: bool,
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
        let placed = |held: &Self| {
            (
                held.place(),
                held.order_time,
                held.at,
                held.start,
                held.length,
                held.route,
                held.completion,
                held.content_named,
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
        crate::encoding::message_order_key(
            self.order_time,
            &self.input,
            self.position,
            self.record_position,
        )
    }

    fn id_kind(&self) -> &'static str {
        if self.content_named {
            "content"
        } else {
            "native"
        }
    }
}

const STATEMENTS: &str =
    "SELECT p.input_pk,i.id,p.chain,p.message_id,p.session_id,p.position,p.record_position,
            p.order_time,p.at,p.route,p.finish_state,p.id_kind='content',p.hash,p.content_group,
            p.content_start,p.content_length,p.block_shape,p.text_keys,p.source_start,p.source_length,
            p.response_key,p.content_name,p.pk,p.message_pk,p.blocks_hash
     FROM message_parse p JOIN input_key i ON i.pk=p.input_pk";

fn statement(r: &rusqlite::Row<'_>) -> rusqlite::Result<MessageStatement> {
    #[cfg(test)]
    crate::writer::record::MESSAGE_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(MessageStatement {
        pk: r.get(22)?,
        message_pk: r.get(23)?,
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
        content_named: r.get(11)?,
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

static BY_ID: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| format!("{STATEMENTS} WHERE p.message_id=?1"));
static OWN_CLAIMS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "{STATEMENTS} WHERE p.input_pk=?2 AND p.chain=?3
                            AND p.message_id IN (SELECT value FROM json_each(?1))"
    )
});
const WITNESSES: &str =
    "SELECT message_id,session_id,hash,block_shape,content_group,content_start,content_length
       FROM message_parse WHERE pk IN (
            SELECT (SELECT w.pk FROM message_parse w WHERE w.message_id=json_each.value
                      AND (w.input_pk<>?2 OR w.chain<>?3) LIMIT 1)
            FROM json_each(?1))";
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
     WHERE message_id=?1 AND hash=?2 AND typeof(block_shape)='integer' AND content_length=?3";
const STATED_KEYS: &str =
    "SELECT message_id,content_group,content_start FROM message_parse WHERE session_id=?1";
const PARENT_CONSUMERS: &str =
    "SELECT p.message_id,p.content_group,p.content_start FROM message_parse p
     LEFT JOIN message m ON m.pk=p.message_pk
     LEFT JOIN message_parse selected ON selected.pk=m.statement_pk
     WHERE p.session_id=?1 AND (m.session_pk IS NOT (SELECT pk FROM session WHERE id=?2)
                               OR (?3 AND p.hash IS NOT selected.hash))";
const SHOWN_KEYS: &str = "SELECT m.id,p.message_id,p.session_id FROM message m
     LEFT JOIN message_parse p ON p.pk=m.statement_pk WHERE m.session_pk=?1";

#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    [
        BY_ID.as_str(),
        OWN_CLAIMS.as_str(),
        WITNESSES,
        PREDECESSOR,
        ORDER_PAGE,
        SPARSE_NAMES,
        SPARSE_SESSIONS,
        SHARED_PIECES,
        STATED_KEYS,
        PARENT_CONSUMERS,
        SHOWN_KEYS,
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

/// A witness establishes an independent parent edge or reusable bytes.
/// Its vote and placement are read only at publication.
#[derive(Clone)]
struct Witness {
    session: String,
    hash: Vec<u8>,
    layout: ParseLayout,
    stored: ContentRange,
}

#[derive(Default)]
struct Admission {
    witness: Option<Witness>,
    own: Vec<MessageStatement>,
}

fn admission(
    conn: &Connection,
    ids: &[&str],
    (input, chain): (i64, i64),
) -> Result<HashMap<String, Admission>> {
    let mut found = HashMap::<String, Admission>::new();
    if ids.is_empty() {
        return Ok(found);
    }
    let list = serde_json::to_string(ids)?;
    for held in statements(conn, &OWN_CLAIMS, params![list, input, chain])? {
        found.entry(held.id.clone()).or_default().own.push(held);
    }
    let mut query = conn.prepare_cached(WITNESSES)?;
    let mut rows = query.query(params![list, input, chain])?;
    while let Some(row) = rows.next()? {
        #[cfg(test)]
        crate::writer::record::WITNESS_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        found.entry(row.get(0)?).or_default().witness = Some(Witness {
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
    shown: &str,
    scope: MessageScope,
    mut visit: impl FnMut(&str, ContentPlace) -> Result<()>,
) -> Result<()> {
    let (sql, args) = match scope {
        MessageScope::Whole => (STATED_KEYS, params![session]),
        _ => (
            PARENT_CONSUMERS,
            params![session, shown, scope == MessageScope::Ancestry],
        ),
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
fn text_sequence(held: &MessageStatement) -> Result<Vec<i64>> {
    let map: BTreeMap<usize, i64> = serde_json::from_str(&held.text_keys)?;
    Ok(map.into_values().collect())
}

/// Eligibility needs only an edge endpoint, even when many inputs
/// state that endpoint. An ancestry dispute reads the actual edges.
fn parent_is_stated(
    tx: &Connection,
    ids: &mut Identities<'_>,
    session: &str,
    id: &str,
) -> Result<bool> {
    let shown = ids.named_in(session, id)?;
    for name in ids.stated_messages(&shown)? {
        if ids.named_in(session, &name)? != shown {
            continue;
        }
        for stated in ids.stated(session)? {
            if tx.exists(
                "SELECT EXISTS(SELECT 1 FROM message_parse WHERE message_id=?1 AND session_id=?2)",
                params![name, stated],
            )? {
                return Ok(true);
            }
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
        for held in statements_of(tx, &name)? {
            if ids.session(&held.session)? == session && ids.named_in(session, &held.id)? == shown {
                standing.push(held);
            }
        }
    }
    Ok(standing)
}

/// The distinct raw parent edges the session's statements supply, with
/// their names resolved in that session.
fn stated_parents(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    headers: &mut MessageHeaders,
    ids: &mut Identities<'_>,
    session: &str,
    id: &str,
) -> Result<Vec<String>> {
    let mut parents = BTreeSet::new();
    let mut read = BTreeSet::new();
    for held in statements_in(tx, ids, session, id)? {
        if !read.insert(held.hash) {
            continue;
        }
        let header = headers.read(held.stored, || {
            crate::encoding::read_message_fields(reader.bytes(tx, held.stored)?)
        })?;
        if let Some(parent) = &header.message.parent {
            parents.insert(ids.named_in(session, &parent.to_string())?);
        }
    }
    Ok(parents.into_iter().collect())
}

impl ParseFacts {
    fn chatgpt_start(
        &mut self,
        tx: &Connection,
        held: &MessageStatement,
    ) -> Result<Option<Timestamp>> {
        let key = (held.input_pk, held.chain, held.session.clone());
        if let Some(&start) = self.chatgpt_starts.get(&key) {
            return Ok(start);
        }
        let record: Option<String> = tx.scalar_optional(
            "SELECT session_json FROM session_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            params![held.input_pk, held.chain, held.session],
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
        held: &MessageStatement,
    ) -> Result<Option<i64>> {
        if held.route != Route::Export {
            return Ok(None);
        }
        let key = (held.input_pk, held.chain);
        if let Some(&known) = self.export_observed.get(&key) {
            return Ok(known);
        }
        let observed = tx
            .prepare_cached(
                "SELECT stated_activity_at FROM parse_state WHERE input_pk = ?1 AND chain = ?2",
            )?
            .query_row(params![held.input_pk, held.chain], |r| {
                r.get::<_, Option<i64>>(0)
            })
            .optional()?
            .flatten();
        self.export_observed.insert(key, observed);
        Ok(observed)
    }
}

const UPSERT: &str =
    "INSERT INTO message_parse(pk,input_pk,chain,message_id,session_id,source_start,
             source_length,position,record_position,order_time,at,route,finish_state,id_kind,hash,
             response_key,content_name,content_group,content_start,content_length,text_keys,
             block_shape,blocks_hash)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23)
         ON CONFLICT(pk) DO UPDATE SET
             session_id=excluded.session_id,source_start=excluded.source_start,
             source_length=excluded.source_length,position=excluded.position,
             record_position=excluded.record_position,order_time=excluded.order_time,
             at=excluded.at,route=excluded.route,finish_state=excluded.finish_state,
             id_kind=excluded.id_kind,hash=excluded.hash,response_key=excluded.response_key,
             content_name=excluded.content_name,content_group=excluded.content_group,
             content_start=excluded.content_start,content_length=excluded.content_length,
             text_keys=excluded.text_keys,block_shape=excluded.block_shape,
             blocks_hash=excluded.blocks_hash";

fn store_claim(tx: &Connection, held: &MessageStatement, old: Option<i64>) -> Result<()> {
    let layout = held.layout.value()?;
    tx.prepare_cached(UPSERT)?.execute(params![
        old,
        held.input_pk,
        held.chain,
        held.id,
        held.session,
        held.start,
        held.length,
        held.position,
        held.record_position,
        held.order_time,
        held.at,
        held.route.as_str(),
        held.completion.as_str(),
        held.id_kind(),
        held.hash,
        held.response_key,
        held.content_name,
        held.stored.group,
        held.stored.start,
        held.stored.length,
        held.text_keys,
        layout,
        held.blocks_hash,
    ])?;
    Ok(())
}

fn set_membership(tx: &Connection, statement_pk: i64, message_pk: Option<i64>) -> Result<()> {
    tx.prepare_cached(
        "UPDATE message_parse SET message_pk=?2 WHERE pk=?1 AND message_pk IS NOT ?2",
    )?
    .execute(params![statement_pk, message_pk])?;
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
    (crate::encoding::order_time_of(key).is_none(), key)
}

fn touch(held: &MessageStatement, touched: &mut ChangedNames) {
    let place = (held.stored.group, held.stored.start);
    touched
        .messages
        .entry(held.id.clone())
        .or_default()
        .merge(ChangedMessage { place: Some(place) });
    touched.sessions.insert(held.session.clone());
}

fn touch_member(
    tx: &Connection,
    held: &MessageStatement,
    touched: &mut ChangedNames,
) -> Result<()> {
    if let Some(pk) = held.message_pk
        && let Some(id) =
            tx.scalar_optional::<String>("SELECT id FROM message WHERE pk=?1", [pk])?
        && id != held.id
    {
        touched.messages.entry(id).or_default();
    }
    Ok(())
}

/// A partial view can disagree with another source about a shared
/// ordinal or complete a version whose hash it does not reproduce. Refuse
/// that input inside its savepoint, without deciding any display fields.
pub(in crate::writer) fn validate_sparse(tx: &Connection, touched: &ChangedNames) -> Result<()> {
    if touched.messages.is_empty() && touched.whole.is_empty() {
        return Ok(());
    }
    let mut ids = Identities::new(tx);
    let mut names = BTreeSet::new();
    for id in touched.messages.keys() {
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
            for held in statements_of(tx, &stated_id)? {
                let session = ids.session(&held.session)?;
                if ids.named_in(&session, &held.id)? == shown {
                    standing.push(held);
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
/// displayed parent. A changed vote need not change either fact.
fn parent_facts(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    touched: &mut ChangedNames,
    witness: Option<&Witness>,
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

    // A move loses one claim and gains another. An overlapping source
    // that still states the same edge establishes locality in either
    // direction, even if the two versions have different text.
    let lost = before.map(|held| (held, None));
    let gained = after.map(|(held, row)| (held, Some(row)));
    for (held, incoming) in lost.into_iter().chain(gained) {
        if touched.message_facts.get(&held.session) == Some(&MessageScope::Ancestry) {
            continue;
        }
        if let Some(other) = witness.filter(|other| other.session == held.session) {
            if other.hash == held.hash {
                continue;
            }
            let edge = match incoming {
                Some(row) => row.clone(),
                None => parent(held.stored)?,
            };
            if edge.is_none() || edge == parent(other.stored)? {
                continue;
            }
        }
        // With no remaining witness, withdrawing a claim can also
        // remove an edge. Avoid decoding every withdrawn singleton.
        let scope = if incoming.is_some_and(Option::is_none) {
            MessageScope::Membership
        } else {
            MessageScope::Ancestry
        };
        touched.message_facts.insert(held.session.clone(), scope);
    }
    Ok(())
}

fn withdraw(tx: &Connection, held: &MessageStatement, touched: &mut ChangedNames) -> Result<()> {
    dirty_order(held, touched);
    touch(held, touched);
    touch_member(tx, held, touched)?;
    touched.released_groups.insert(held.stored.group);
    parses::release_text_keys(touched, &held.text_keys)?;
    tx.prepare_cached("DELETE FROM message_parse WHERE pk=?1")?
        .execute([held.pk])?;
    // Hook fields are stated by chain and message ID.
    tx.prepare_cached(
        "DELETE FROM message_hook_field WHERE input_pk=?1 AND chain=?2 AND message_id=?3
           AND NOT EXISTS(SELECT 1 FROM message_parse WHERE input_pk=?1 AND chain=?2 AND message_id=?3)",
    )?
    .execute(params![held.input_pk, held.chain, held.id])?;
    Ok(())
}

/// Read only IDs with missing claims. A native ChatGPT ID may be restated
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
        for found in admission(tx, &page, (input_pk, chain))?.into_values() {
            for held in &found.own {
                if restated.messages.get(&held.session_key()) == Some(&false) {
                    parent_facts(
                        tx,
                        &mut reader,
                        touched,
                        found.witness.as_ref(),
                        Some(held),
                        None,
                    )?;
                    withdraw(tx, held, touched)?;
                }
            }
        }
    }
}

type Coordinate = (i64, i64, String);
pub(in crate::writer) type OrderChanges = BTreeMap<(i64, i64, String), (Coordinate, Coordinate)>;

fn dirty_order(held: &MessageStatement, touched: &mut ChangedNames) {
    let key = (held.position, held.record_position, held.id.clone());
    let (first, last) = touched
        .order
        .entry((held.input_pk, held.chain, held.session.clone()))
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
            .ok_or_else(|| StoreError::Invalid("a new text has no prepared bytes".into()))?;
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
    witness: Option<Witness>,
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
        witness: Option<&Witness>,
    ) -> Result<Body> {
        let step = self.step;
        let (row, incoming) = &step.rows.messages[i];
        if let Some(own) = own
            && own.hash == incoming.hash
            && own.layout == incoming.layout()
            && self.same_piece(tx, incoming.content, own.stored)?
        {
            // A sparse view names the complete version. Its packed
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
        if let Some(witness) = witness
            && row.attributes.stored_fields.is_empty()
        {
            if witness.hash == incoming.hash
                && witness.layout == incoming.layout()
                && self.same_piece(tx, incoming.content, witness.stored)?
            {
                return Ok(Body::Shared(witness.stored));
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
                    if stored != witness.stored && self.same_piece(tx, incoming.content, stored)? {
                        return Ok(Body::Shared(stored));
                    }
                }
            }
        }
        Ok(Body::Prepared)
    }

    /// An equal offset in a later callback can finish a growing message.
    /// A pre-reset claim can lend bytes, never a vote or a sparse fragment.
    fn select(
        &mut self,
        tx: &Connection,
        slot: Slot,
        prior: Option<MessageStatement>,
        witness: Option<Witness>,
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
            self.reuse(tx, index, prior.as_ref(), witness.as_ref())?
        };
        Ok(Some(Edit {
            index,
            place,
            prior,
            witness,
            keep_place,
            body,
        }))
    }
}

/// Finish all omissions in the prepared frames before placing any of
/// their surviving messages or events.
fn select_edits(
    tx: &Connection,
    source: (i64, i64),
    step: &PreparedPart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
    stored: &mut crate::content::Reader,
) -> Result<Vec<Edit>> {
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
        let mut previous = admission(tx, &ids, source)?;
        for (id, slots) in page {
            let mut found = previous.remove(&id).unwrap_or_default();
            for (key, slot) in slots {
                let position = found
                    .own
                    .iter()
                    .position(|old| key.is_empty() || old.session == key);
                let prior = position.map(|pos| found.own.swap_remove(pos));
                let live = touched.replaced.get_mut(&source).is_none_or(|replacement| {
                    replacement.rows.messages.insert((id.clone(), key), true) == Some(true)
                });
                for &i in &slot.occurrences {
                    if i != slot.index {
                        groups.omit(step.rows.messages[i].1.content);
                    }
                }
                let selected = slot.index;
                let edit = reader.select(tx, slot, prior, found.witness.clone(), live)?;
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
    let edits = select_edits(
        tx,
        (chain.input_pk, chain.chain),
        step,
        groups,
        touched,
        &mut reader,
    )?;
    let texts = step_texts(
        tx,
        step,
        edits
            .iter()
            .filter(|e| matches!(e.body, Body::Prepared | Body::Shared(_)))
            .map(|e| e.index),
    )?;
    for edit in edits {
        let Edit {
            index: i,
            place,
            prior,
            witness,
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
                // Every text is either already held by the live claim or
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
        let route = row.route(chain.route);
        let offset = parses::position(row.offset)?;
        let hash = hash.to_vec();
        let blocks_hash = blocks_hash.map(|hash| hash.to_vec());
        let held = if keep_place {
            MessageStatement {
                hash,
                blocks_hash,
                stored: content,
                layout,
                text_keys: keys,
                ..own.expect("a retained place").clone()
            }
        } else {
            MessageStatement {
                pk: 0,
                message_pk: own.and_then(|prior| prior.message_pk),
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
                content_named: row.id_kind == IdKind::Content,
                start: offset,
                length: parses::position(row.end.max(row.offset))? - offset,
                response_key: row.response.clone(),
                content_name: row.content_name.clone(),
                hash,
                blocks_hash,
                stored: content,
                layout,
                text_keys: keys,
            }
        };
        if own.is_some_and(|old| old.says_the_same(&held)) {
            continue;
        }
        parent_facts(
            tx,
            &mut reader,
            touched,
            witness.as_ref(),
            own,
            Some((&held, &row.parent)),
        )?;
        if own.is_none_or(|old| {
            old.place() != held.place() || old.session != held.session || old.at != held.at
        }) {
            if let Some(old) = own {
                dirty_order(old, touched);
            }
            dirty_order(&held, touched);
        }
        if let Some(old) = own {
            if old.stored.group != held.stored.group {
                touched.released_groups.insert(old.stored.group);
            }
            if old.text_keys != held.text_keys {
                parses::release_text_keys(touched, &old.text_keys)?;
            }
            touch(old, touched);
            touch_member(tx, old, touched)?;
        }
        store_claim(tx, &held, own.map(|old| old.pk))?;
        touch(&held, touched);
        if let (Some(measured), Some(text_ids)) = (&row.projection, resolved) {
            touched.prepared.admit(held, prepared, measured, text_ids);
        }
    }
    Ok(())
}

#[derive(Clone)]
struct MessageHeader {
    message: Message,
    blocks: usize,
}

type HeaderKey = (i64, i64, i64);

/// A packed piece omits dictionary text. Equal ranges alone are therefore
/// insufficient, even in one transaction. A winner must name the exact
/// version, complete layout and text mapping. Placement and provenance
/// always come from the elected statement.
type PreparedKey = (HeaderKey, [u8; 32]);

#[derive(Default, Debug)]
pub(in crate::writer) struct PreparedValues {
    values: HashMap<PreparedKey, (String, Box<ProjectedBlocks>)>,
    pub(super) charge: usize,
}

impl PreparedValues {
    const LIMIT: usize = 32 * 1024 * 1024;

    fn admit(
        &mut self,
        held: MessageStatement,
        packed: &PreparedMessage,
        measured: &MeasuredBlocks,
        text_ids: Vec<Option<i64>>,
    ) {
        let range = held.stored;
        let key = ((range.group, range.start, range.length), packed.hash);
        // The callback owns its facts until admission succeeds or retries.
        // Also charge the table, placed offsets, ordinals and resolved keys.
        let charge = measured.charge
            + 3 * size_of::<(PreparedKey, String, Box<ProjectedBlocks>)>()
            + size_of::<ProjectedBlocks>()
            - size_of::<MeasuredBlocks>()
            + held.text_keys.capacity()
            + text_ids.capacity() * size_of::<Option<i64>>()
            + text_ids.len() * (size_of::<u64>() + size_of::<crate::content::ContentPiece>());
        self.insert(key, charge, || {
            let mut measured = measured.clone();
            measured.charge = charge;
            (
                held.text_keys,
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
        if self.charge + charge <= Self::LIMIT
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

    fn take(&mut self, held: &MessageStatement) -> Option<ProjectedBlocks> {
        let range = held.stored;
        let key: PreparedKey = (
            (range.group, range.start, range.length),
            held.hash.as_slice().try_into().ok()?,
        );
        let (keys, value) = self.values.get(&key)?;
        if held.layout != ParseLayout::Complete(value.pieces.len()) || held.text_keys != *keys {
            return None;
        }
        self.values.remove(&key).map(|(_, value)| *value)
    }
}

/// Content ranges are immutable during one composition pass on one index
/// transaction. Carrying rows may move, and another transaction or index
/// may use the same numbers for different ranges.
pub(super) struct MessageHeaders {
    entries: HashMap<HeaderKey, (usize, Rc<MessageHeader>)>,
    order: VecDeque<HeaderKey>,
    charge: usize,
    bytes: usize,
    count: usize,
    pub(super) work: super::super::record::MessageReadWork,
}

impl Default for MessageHeaders {
    fn default() -> Self {
        Self::new(8 * 1024 * 1024, 1024)
    }
}

impl MessageHeaders {
    fn new(bytes: usize, count: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            charge: 0,
            bytes,
            count,
            work: Default::default(),
        }
    }

    fn read(
        &mut self,
        range: ContentRange,
        load: impl FnOnce() -> Result<(Message, usize)>,
    ) -> Result<Rc<MessageHeader>> {
        let key = (range.group, range.start, range.length);
        if let Some((_, header)) = self.entries.get(&key) {
            self.work.header_hits += 1;
            return Ok(Rc::clone(header));
        }
        self.work.header_decodes += 1;
        let (message, blocks) = load()?;
        let header = Rc::new(MessageHeader { message, blocks });
        // Charge the full encoded range and an allowance for its decoded
        // allocations. A large claim stays with just its consuming reduction.
        let Ok(width) = usize::try_from(range.length) else {
            return Ok(header);
        };
        if width > 64 * 1024 {
            return Ok(header);
        }
        let charge = size_of::<MessageHeader>()
            + size_of::<(HeaderKey, usize, Rc<MessageHeader>)>()
            + 4 * width;
        if charge > self.bytes || self.count == 0 {
            return Ok(header);
        }
        while self.order.len() == self.count || self.charge + charge > self.bytes {
            let oldest = self
                .order
                .pop_front()
                .expect("over budget with a cached header");
            let (old_charge, _) = self.entries.remove(&oldest).expect("cached header");
            self.charge -= old_charge;
            self.work.header_evictions += 1;
        }
        self.charge += charge;
        self.work.peak_header_charge = self.work.peak_header_charge.max(self.charge as u64);
        self.entries.insert(key, (charge, Rc::clone(&header)));
        self.order.push_back(key);
        Ok(header)
    }
}

/// Group all standing suppliers, including those without a vote. Only
/// versions with sparse observations need a union. A complete candidate
/// still reads its own piece and keeps its own statement credit.
type SparseVersions<'a> = BTreeMap<&'a [u8], Vec<&'a MessageStatement>>;

fn sparse_versions(standing: &[MessageStatement]) -> SparseVersions<'_> {
    let mut versions = SparseVersions::new();
    for held in standing {
        if !held.layout.is_complete() {
            versions.entry(&held.hash).or_default();
        }
    }
    if !versions.is_empty() {
        for held in standing {
            if let Some(sources) = versions.get_mut(held.hash.as_slice()) {
                sources.push(held);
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
    header: Rc<MessageHeader>,
    blocks: Option<[u8; 32]>,
    texts: Vec<i64>,
}

impl SparseSummary {
    fn of(value: parses::StoredParse) -> Result<Self> {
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
        Ok(Self {
            header: Rc::new(MessageHeader {
                message,
                blocks: count,
            }),
            blocks,
            texts: text_ids.into_iter().flatten().collect(),
        })
    }
}

/// One eligible statement and the evidence used to compare it. Its
/// resolved placement can differ from its original stated session.
struct Candidate<'a> {
    statement: &'a MessageStatement,
    header: Rc<MessageHeader>,
    sparse: Option<&'a SparseSummary>,
    kind: Option<SessionKind>,
    session: String,
    observed: Option<i64>,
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
            || current.content_named
            || original.content_named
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
            let held = claim.statement;
            parses::read_known_parse(
                tx,
                reader,
                &held.text_keys,
                &held.layout,
                &held.hash,
                held.stored,
            )
            .map(|parse| parse.message.blocks)
        };
        let original = blocks(partial)?;
        let complete = blocks(self)?;
        if complete.len() < original.len() {
            return Ok(false);
        }
        if complete.starts_with(&original) {
            return Ok(complete.len() > original.len());
        }
        let Some((last, earlier)) = original.split_last() else {
            return Ok(false);
        };
        Ok(complete.starts_with(earlier)
            && matches!((last, &complete[earlier.len()]),
                (Block::Text { text: start }, Block::Text { text: whole })
                    if !start.is_empty() && whole.len() > start.len() && whole.starts_with(start)))
    }

    fn texts(&self) -> Result<Cow<'_, [i64]>> {
        match self.sparse {
            Some(summary) => Ok(Cow::Borrowed(&summary.texts)),
            None => text_sequence(self.statement).map(Cow::Owned),
        }
    }

    fn parse(&self) -> compose::MessageClaim<'_> {
        compose::MessageClaim {
            input: &self.statement.input,
            route: self.statement.route,
            kind: self.kind,
            session: &self.session,
            observed: self.observed,
            completion: self.statement.completion,
            hash: &self.statement.hash,
            blocks: match self.sparse {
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

struct ReducedMessage<'a> {
    content: &'a MessageStatement,
    groups: Vec<(FieldGroup, &'a MessageStatement)>,
    header: Message,
    value: ProjectedBlocks,
    session: String,
    order: Vec<u8>,
    in_progress: bool,
}

impl<'c> CompositionWork<'_, 'c> {
    fn body(
        &mut self,
        held: &MessageStatement,
        versions: &SparseVersions<'_>,
    ) -> Result<parses::StoredParse> {
        self.headers.work.full_values += 1;
        if !held.layout.is_complete() {
            return parses::merge_version(
                self.context.tx,
                &mut self.reader,
                &versions[held.hash.as_slice()],
            );
        }
        parses::read_known_parse(
            self.context.tx,
            &mut self.reader,
            &held.text_keys,
            &held.layout,
            &held.hash,
            held.stored,
        )
    }

    /// Compose one projection from its statements at the accepted cut,
    /// then link every associated statement to it.
    pub(super) fn compose_message(
        &mut self,
        shown: &str,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<Option<String>> {
        let tx = self.context.tx;
        let row: Option<(i64, i64)> = tx
            .prepare_cached("SELECT pk,session_pk FROM message WHERE id=?1")?
            .query_row([shown], |row| <(i64, i64)>::try_from(row))
            .optional()?;
        let mut standing = Vec::new();
        for stated_id in self.ids.stated_messages(shown)? {
            for held in statements_of(tx, &stated_id)? {
                if self.shown_message(&held)? != shown {
                    continue;
                }
                if let Some(old) = held.message_pk
                    && row.is_none_or(|(pk, _)| pk != old)
                    && let Some((old_id, session_pk)) = tx
                        .prepare_cached("SELECT id,session_pk FROM message WHERE pk=?1")?
                        .query_row([old], |row| <(String, i64)>::try_from(row))
                        .optional()?
                {
                    self.displaced.push(old_id);
                    self.context.changes.whole_session(session_pk);
                }
                standing.push(held);
            }
        }
        if standing.is_empty() && row.is_none() {
            return Ok(None);
        }
        // Each input votes from its newest chain stating this message.
        // Superseded content names remain available as source facts.
        let mut candidates: Vec<usize> = (0..standing.len()).collect();
        self.facts.keep_newest_chains(tx, &mut candidates, |&i| {
            (standing[i].input_pk, standing[i].chain)
        })?;
        let mut retracted = vec![false; standing.len()];
        for (i, held) in standing.iter().enumerate() {
            retracted[i] =
                held.content_named && self.facts.newer_complete(tx, held.input_pk, held.chain)?;
        }
        candidates.retain(|&i| !retracted[i]);
        candidates.sort_unstable_by_key(|&i| standing[i].source_order());
        if row.is_none() && !candidates.is_empty() {
            self.counts.inserted_messages += 1;
        } else {
            self.counts.composed_messages += 1;
        }
        let (shown_pk, session) = if candidates.is_empty() {
            if let Some((pk, session_pk)) = row {
                self.remove_message(pk, session_pk, shown)?;
                self.counts.written_messages += 1;
            }
            (None, None)
        } else {
            let mut reduced = self.reduce_message(shown, &standing, &candidates)?;
            let bound = self.bind_message(shown, &mut reduced)?;
            if row.is_none() && standing.len() == 1 && standing[0].message_pk.is_none() {
                // A single voter has no exceptional donors. The paged
                // insert links it by statement_pk and pairs its calls.
                debug_assert!(reduced.groups.is_empty());
                fresh.push(bound);
                return Ok(Some(reduced.session));
            }
            let pk = self.show_message(bound, &reduced.groups, row)?;
            (Some(pk), Some(reduced.session))
        };
        for (i, held) in standing.iter().enumerate() {
            let membership = shown_pk.filter(|_| !retracted[i]);
            if held.message_pk != membership {
                set_membership(tx, held.pk, membership)?;
            }
        }
        Ok(session)
    }

    /// Resolve a message at the accepted statement set before changing its row.
    fn reduce_message<'a>(
        &mut self,
        id: &str,
        standing: &'a [MessageStatement],
        members: &[usize],
    ) -> Result<ReducedMessage<'a>> {
        let tx = self.context.tx;
        let versions = sparse_versions(standing);
        let (main, owner, groups, header) = if let [only] = members {
            (*only, None, Vec::new(), None)
        } else {
            let mut summaries = HashMap::new();
            for &i in members {
                let held = &standing[i];
                if !held.layout.is_complete()
                    && let std::collections::hash_map::Entry::Vacant(slot) =
                        summaries.entry(held.hash.as_slice())
                {
                    slot.insert(SparseSummary::of(self.body(held, &versions)?)?);
                }
            }
            let mut candidates = Vec::with_capacity(members.len());
            for &i in members {
                let held = &standing[i];
                let kind = self.facts.kind(tx, held)?;
                let observed = self.facts.export_activity_at(tx, held)?;
                let (mut header, sparse) = if held.layout.is_complete() {
                    let header = self.headers.read(held.stored, || {
                        crate::encoding::read_message_fields(self.reader.bytes(tx, held.stored)?)
                    })?;
                    held.layout.check_count(header.blocks)?;
                    (header, None)
                } else {
                    let summary = &summaries[held.hash.as_slice()];
                    (Rc::clone(&summary.header), Some(summary))
                };
                let session = self.ids.session(&held.session)?;
                if let Some(parent) = &header.message.parent {
                    let stated = parent.to_string();
                    let named = self.ids.named_in(&session, &stated)?;
                    if named != stated {
                        Rc::make_mut(&mut header).message.parent =
                            Some(MessageId::parse(&named).map_err(StoreError::invalid)?);
                    }
                }
                candidates.push(Candidate {
                    statement: held,
                    header,
                    sparse,
                    kind,
                    session,
                    observed,
                });
            }
            let owner = if id.starts_with("chatgpt:")
                && candidates
                    .iter()
                    .any(|claim| claim.session != candidates[0].session)
            {
                self.chatgpt_owner(id, &candidates)?
            } else {
                None
            };
            let composed = {
                let inputs: Vec<_> = candidates.iter().map(Candidate::parse).collect();
                let ids = std::cell::RefCell::new(&mut self.ids);
                let reader = std::cell::RefCell::new(&mut self.reader);
                let headers = &mut self.headers;
                let known = &mut self.stated_parents;
                let mut resolved = BTreeMap::new();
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
                        let key = (parent.to_string(), &candidates[n].session);
                        if let Some(&answer) = resolved.get(&key) {
                            return Ok(answer);
                        }
                        let answer = parent_is_stated(tx, &mut ids.borrow_mut(), key.1, &key.0)?;
                        resolved.insert(key, answer);
                        Ok(answer)
                    },
                    |n, main| {
                        // The content winner is fixed for this comparison.
                        // Each sparse version has one ordered text sequence.
                        let candidate = &candidates[n];
                        let hash = candidate.statement.hash.as_slice();
                        if candidate.sparse.is_some()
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
                        if candidate.sparse.is_some() {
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
                            headers,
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
                owner.unwrap_or_else(|| candidates.swap_remove(composed.placement).session);
            (main, Some(session), groups, Some(composed.message))
        };
        let content = &standing[main];
        // Election already composed a header for multiple voters. A
        // singleton only needs its packed fields if its blocks are ready.
        let (mut message, value) = if let Some(value) = self.prepared.take(content) {
            self.headers.work.prepared_values += 1;
            let message = match header {
                Some(message) => message,
                None => {
                    self.headers.work.header_decodes += 1;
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
        message.id = MessageId::parse(id).map_err(StoreError::invalid)?;
        message.session = SessionId::parse(&session).map_err(StoreError::invalid)?;
        if let Some(parent) = &message.parent {
            let renamed = self.ids.named_in(&session, &parent.to_string())?;
            message.parent = Some(MessageId::parse(&renamed).map_err(StoreError::invalid)?);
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

    pub(super) fn insert_page(&mut self, fresh: &mut Vec<NewMessage>) -> Result<()> {
        write_messages(
            self.context.tx,
            self.context.changes,
            fresh,
            true,
            Dependents {
                calls: &mut self.calls,
                events: &mut self.events,
            },
        )?;
        self.counts.written_messages += fresh.len() as u64;
        fresh.clear();
        Ok(())
    }

    /// Resolve value, price, placement and block columns together for
    /// new and existing destinations under the same final identities.
    fn bind_message(&mut self, id: &str, reduced: &mut ReducedMessage<'_>) -> Result<NewMessage> {
        let ReducedMessage {
            content,
            header: message,
            value,
            session,
            order,
            in_progress,
            ..
        } = reduced;
        let session_pk = self.session_row(session)?;
        let place = RowPlace {
            session_pk,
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
            return Err(StoreError::Invalid(
                "prepared message differs from its parsed blocks".into(),
            ));
        }
        value.selection.validate(message.blocks.len())?;
        let new_row = message_row(
            value_columns(
                message,
                crate::encoding::time_bytes(message.at, message.time_accuracy())?,
                value.measured.words,
                self.context.catalog,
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
        // Match the input counts retained by value_columns, after pricing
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
        self.context.changes.projected_message(
            id,
            measured_message_entries(
                message,
                &value.selection.block_ordinals,
                MessagePlace::default(),
                std::mem::take(&mut value.measured.metrics),
            ),
        );
        let at = message.at.map(Timestamp::unix_ms);
        let parent = message.parent.as_ref().map(ToString::to_string);
        Ok(NewMessage {
            pk: None,
            id: id.to_owned(),
            session_pk,
            parent,
            at,
            order: std::mem::take(order),
            row: new_row,
            blocks,
        })
    }

    fn show_message(
        &mut self,
        mut message: NewMessage,
        groups: &[(FieldGroup, &MessageStatement)],
        row: Option<(i64, i64)>,
    ) -> Result<i64> {
        let tx = self.context.tx;
        let mut written = false;
        let mut replace_blocks = true;
        if let Some((pk, old_session)) = row {
            message.pk = Some(pk);
            self.context.changes.message(tx, pk)?;
            let before = self.stored_message_columns(pk)?;
            replace_blocks = before[..CONTENT_COLUMNS] != message.row[..CONTENT_COLUMNS]
                || !self.shows_blocks(pk, &message.blocks)?;
            if before != message.row {
                self.update_message(&UPDATE_MESSAGE, pk, &message.row)?;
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
                },
            )?[0]
        } else {
            let pk = message
                .pk
                .expect("an unchanged block set belongs to an existing message");
            self.compose_dependents(pk, &message.id, message.session_pk)?;
            pk
        };
        let mut routes: Vec<_> = groups
            .iter()
            .map(|(group, source)| (group.as_str(), source.pk))
            .collect();
        routes.sort_unstable();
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
        self.counts.written_messages += u64::from(written);
        Ok(pk)
    }

    fn chatgpt_owner(&mut self, id: &str, candidates: &[Candidate<'_>]) -> Result<Option<String>> {
        let tx = self.context.tx;
        let claims = candidates
            .iter()
            .map(|candidate| {
                let message = &candidate.header.message;
                Ok(compose::ChatGptPlacement {
                    session: &candidate.session,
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
