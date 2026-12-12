//! Retained message statements and the projection composed from them.
//! A statement keeps its source identity when selection, field credit or
//! displayed membership changes.

use super::*;
use crate::content::ContentRange;
use crate::encoding::ParseLayout;
use polylogue_model::IdKind;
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
static WITNESSES: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "{STATEMENTS} WHERE p.pk IN (
            SELECT (SELECT w.pk FROM message_parse w WHERE w.message_id=json_each.value
                      AND (w.input_pk<>?2 OR w.chain<>?3) LIMIT 1)
            FROM json_each(?1))"
    )
});
const SHOWN_IDS: &str = "SELECT id FROM message WHERE id IN (SELECT value FROM json_each(?1))";
const CHAIN_ORDER: &str = "SELECT session_id,message_id,position,record_position,order_time,pk,at
     FROM message_parse WHERE input_pk=?1 AND chain=?2";
const SPARSE_NAMES: &str =
    "SELECT DISTINCT message_id FROM message_parse WHERE typeof(block_shape)='blob'
       AND message_id IN (SELECT value FROM json_each(?1))";
const SPARSE_SESSIONS: &str =
    "SELECT DISTINCT message_id FROM message_parse WHERE typeof(block_shape)='blob'
       AND session_id IN (SELECT value FROM json_each(?1))";
const SHARED_PIECES: &str = "SELECT content_group,content_start,content_length FROM message_parse
     WHERE message_id=?1 AND hash=?2 AND typeof(block_shape)='integer' AND content_length=?3";
const SESSION_END: &str = "SELECT position,record_position,order_time FROM chain_session_end
     WHERE input_pk=?1 AND chain=?2 AND session_id=?3";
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
        WITNESSES.as_str(),
        SHOWN_IDS,
        CHAIN_ORDER,
        SPARSE_NAMES,
        SPARSE_SESSIONS,
        SHARED_PIECES,
        SESSION_END,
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

#[derive(Default)]
struct Admission {
    shown: bool,
    witness: Option<MessageStatement>,
    own: Vec<MessageStatement>,
}

impl Admission {
    fn unclaimed(&self) -> bool {
        !self.shown && self.witness.is_none() && self.own.is_empty()
    }

    fn of(&self, session: &str) -> Option<&MessageStatement> {
        self.own
            .iter()
            .find(|held| session.is_empty() || held.session == session)
    }
}

/// Read the chain's claims, one independent witness per ID, and existence
/// of a projection. Full competing sets are read only for composition.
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
    for held in statements(conn, &WITNESSES, params![list, input, chain])? {
        let id = held.id.clone();
        found.entry(id).or_default().witness = Some(held);
    }
    for shown in conn
        .prepare_cached(SHOWN_IDS)?
        .query_map([&list], |row| row.get::<_, String>(0))?
    {
        found.entry(shown?).or_default().shown = true;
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
             blocks_hash=excluded.blocks_hash
         RETURNING pk";

fn store_claim(tx: &Connection, held: &MessageStatement, old: Option<i64>) -> Result<i64> {
    let layout = held.layout.value()?;
    Ok(tx.prepare_cached(UPSERT)?.query_row(
        params![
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
        ],
        |row| row.get(0),
    )?)
}

fn set_membership(tx: &Connection, statement_pk: i64, message_pk: Option<i64>) -> Result<()> {
    tx.prepare_cached(
        "UPDATE message_parse SET message_pk=?2 WHERE pk=?1 AND message_pk IS NOT ?2",
    )?
    .execute(params![statement_pk, message_pk])?;
    Ok(())
}

/// What a transaction changed under one stated message ID.
#[derive(Debug, Default)]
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
        let mut checked = BTreeSet::new();
        for held in &standing {
            if standing.len() > 1 && !held.layout.is_complete() && checked.insert(&held.hash) {
                merge_sparse(tx, &mut reader, &held.hash, &standing)?;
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
    claims: &Admission,
    before: Option<&MessageStatement>,
    after: Option<(&MessageStatement, &Message)>,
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
            && parent(old.stored)? != row.parent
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
        if let Some(other) = claims
            .witness
            .as_ref()
            .filter(|other| other.session == held.session)
        {
            if other.hash == held.hash {
                continue;
            }
            let edge = match incoming {
                Some(row) => row.parent.clone(),
                None => parent(held.stored)?,
            };
            if edge.is_none() || edge == parent(other.stored)? {
                continue;
            }
        }
        // With no remaining witness, withdrawing a claim can also
        // remove an edge. Avoid decoding every withdrawn singleton.
        let scope = if incoming.is_some_and(|row| row.parent.is_none()) {
            MessageScope::Membership
        } else {
            MessageScope::Ancestry
        };
        touched.message_facts.insert(held.session.clone(), scope);
    }
    Ok(())
}

fn withdraw(tx: &Connection, held: &MessageStatement, touched: &mut ChangedNames) -> Result<()> {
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
                    parent_facts(tx, &mut reader, touched, &found, Some(held), None)?;
                    withdraw(tx, held, touched)?;
                }
            }
        }
    }
}

/// Where a chain's messages of one session end.
#[derive(Debug, Clone, Copy)]
struct SessionEnd {
    place: (i64, i64),
    order_time: Option<i64>,
}

fn session_end(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    session: &str,
) -> Result<Option<SessionEnd>> {
    Ok(tx
        .prepare_cached(SESSION_END)?
        .query_row(params![chain.input_pk, chain.chain, session], |r| {
            Ok(SessionEnd {
                place: (r.get(0)?, r.get(1)?),
                order_time: r.get(2)?,
            })
        })
        .optional()?)
}

fn set_session_end(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    session: &str,
    end: SessionEnd,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO chain_session_end(input_pk,chain,session_id,position,record_position,order_time)
         VALUES (?1,?2,?3,?4,?5,?6)
         ON CONFLICT(input_pk,chain,session_id) DO UPDATE SET position=excluded.position,
             record_position=excluded.record_position,order_time=excluded.order_time",
    )?
    .execute(params![
        chain.input_pk,
        chain.chain,
        session,
        end.place.0,
        end.place.1,
        end.order_time
    ])?;
    Ok(())
}

/// A step that moves earlier statements must recompute the running time
/// in source order. Only the source's coordinates and times participate.
struct InPlace {
    place: (i64, i64),
    id: String,
    at: Option<i64>,
    source: OrderSource,
}

enum OrderSource {
    Step(usize),
    Stored { pk: i64, order_time: Option<i64> },
}

/// Read the chain once for all sessions that need reordering, excluding
/// claims not yet stated by a replacement.
fn read_order(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    touched: &ChangedNames,
    sessions: &mut BTreeMap<String, Vec<InPlace>>,
    stepped: &HashSet<(String, String)>,
) -> Result<()> {
    let replacing = touched.replaced.get(&(chain.input_pk, chain.chain));
    let mut query = tx.prepare_cached(CHAIN_ORDER)?;
    let mut rows = query.query(params![chain.input_pk, chain.chain])?;
    while let Some(row) = rows.next()? {
        let session: String = row.get(0)?;
        let Some(ordered) = sessions.get_mut(&session) else {
            continue;
        };
        let id: String = row.get(1)?;
        let key = statement_session(&id, &session);
        let stated = (id.clone(), key.to_owned());
        if stepped.contains(&stated)
            || replacing.is_some_and(|old| old.rows.messages.get(&stated) != Some(&true))
        {
            continue;
        }
        ordered.push(InPlace {
            place: (row.get(2)?, row.get(3)?),
            id,
            at: row.get(6)?,
            source: OrderSource::Stored {
                pk: row.get(5)?,
                order_time: row.get(4)?,
            },
        });
    }
    Ok(())
}

/// The place of each message of a step in its chain: its position, then
/// its order within its record when it has no position of its own.
fn message_places(step: &ParsePart) -> Result<Vec<(i64, i64)>> {
    // Messages one record holds share its offset; their order in the record
    // breaks the tie.
    let mut in_record = BTreeMap::<u64, i64>::new();
    step.output
        .messages
        .iter()
        .enumerate()
        .map(|(i, row)| {
            Ok(match step.message_position(i)? {
                Some(order) => (order, 0),
                None => {
                    let next = in_record.entry(row.offset).or_default();
                    *next += 1;
                    (parses::position(row.offset)?, *next - 1)
                }
            })
        })
        .collect()
}

/// The key of every text the messages `indexes` of `step` hold, by hash:
/// those stored, and the rest inserted here with keys counted from the last
/// one given out.
fn step_texts(
    tx: &Connection,
    step: &ParsePart,
    indexes: &[usize],
) -> Result<HashMap<[u8; 32], i64>> {
    let mut wanted = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &i in indexes {
        for hash in step.prepared.messages[i].texts.iter().flatten() {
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
            .prepared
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

fn text_keys(texts: &[Option<[u8; 32]>], resolved: &HashMap<[u8; 32], i64>) -> Result<String> {
    let mut keys = BTreeMap::new();
    for (idx, hash) in texts.iter().enumerate() {
        if let Some(hash) = hash {
            let key = resolved
                .get(hash)
                .ok_or_else(|| StoreError::internal("a message's text is not among its step's"))?;
            keys.insert(idx, *key);
        }
    }
    Ok(serde_json::to_string(&keys)?)
}

/// Whether a stored statement holds the same bytes as a prepared message.
/// Version equality alone does not establish it: some packs name values
/// left in their own chain's bytes by their place there, so equal bytes
/// mean the same only within one chain (`own`).
fn same_bytes(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    step: &ParsePart,
    index: usize,
    (hash, layout, stored): (&[u8], &ParseLayout, ContentRange),
    own: bool,
    decoded: &mut Option<(usize, Vec<u8>)>,
) -> Result<bool> {
    let incoming = &step.prepared.messages[index];
    if hash != incoming.hash
        || u64::try_from(stored.length).ok() != Some(incoming.content.length)
        || incoming.layout() != *layout
        || (!own
            && !step.output.messages[index]
                .attributes
                .stored_fields
                .is_empty())
    {
        return Ok(false);
    }
    same_piece(tx, reader, step, index, stored, decoded)
}

fn same_piece(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    step: &ParsePart,
    index: usize,
    stored: ContentRange,
    decoded: &mut Option<(usize, Vec<u8>)>,
) -> Result<bool> {
    let incoming = &step.prepared.messages[index];
    // The step's pieces lie in its groups in order: the group decoded for
    // the piece before serves this one.
    let place = incoming.content;
    if decoded
        .as_ref()
        .is_none_or(|(group, _)| *group != place.group)
    {
        *decoded = Some((
            place.group,
            crate::content::decode(&step.prepared.content.get(place.group)?.body)?,
        ));
    }
    let packed = decoded
        .as_ref()
        .and_then(|(_, bytes)| {
            bytes.get(place.start as usize..(place.start + place.length) as usize)
        })
        .ok_or_else(|| StoreError::internal("a prepared piece lies outside its group"))?;
    Ok(reader.bytes(tx, stored)? == packed)
}

/// Which sessions are shown under their own ID and show no copy.
struct PlainSessions<'a, 'c> {
    ids: &'a mut Identities<'c>,
    known: HashMap<String, bool>,
}

impl PlainSessions<'_, '_> {
    fn is(&mut self, session: &str) -> Result<bool> {
        if let Some(plain) = self.known.get(session) {
            return Ok(*plain);
        }
        let plain = self.ids.session(session)? == session && self.ids.copies(session)?.is_empty();
        self.known.insert(session.to_owned(), plain);
        Ok(plain)
    }

    /// Whether the sessions a message's own names are scoped to are plain:
    /// its session and the one its ID names. A message of such a session
    /// names its parent and its calls as its source did
    /// ([`Identities::named_in`]).
    fn names_only(&mut self, session: &str, id: &str) -> Result<bool> {
        if !self.is(session)? {
            return Ok(false);
        }
        match super::super::identity::message_session(id) {
            Some(named) => self.is(&named),
            None => Ok(true),
        }
    }
}

/// What a step's messages meet in the index, read before any of them is
/// written.
#[derive(Default)]
pub(in crate::writer) struct StepMessages {
    ids: Vec<String>,
    /// The messages of the step that are taken, in step order, and whether
    /// the chain keeps each as its statement of the message.
    taken: Vec<usize>,
    repeated: HashSet<String>,
    keeps: Vec<bool>,
    places: Vec<(i64, i64)>,
    order_times: Vec<Option<i64>>,
    stored: HashMap<String, Admission>,
    /// Stored pieces that hold the bytes a taken message holds.
    shared: HashMap<usize, ContentRange>,
    /// The step's content groups packed without the pieces `shared` names.
    pub repacked: HashMap<usize, crate::content::RepackedGroup>,
}

/// Reads what the messages of a parse step meet in the index and settles
/// the order times of the statements the chain keeps.
pub(in crate::writer) fn read(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<StepMessages> {
    if step.output.messages.is_empty() {
        return Ok(StepMessages::default());
    }
    let places = message_places(step)?;
    let restates = step.repeats_whole_conversations;
    // A statement the step makes more than once is reduced to one: a
    // chain that restates whole conversations keeps its last, any other
    // its first. Statements of one version that each select some of its
    // blocks (a bundle's partial views) are taken in turn and merged.
    let mut by_id = BTreeMap::<(&str, &str), Vec<usize>>::new();
    let ids: Vec<String> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.id.to_string())
        .collect();
    let sessions: Vec<String> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.session.to_string())
        .collect();
    for (i, id) in ids.iter().enumerate() {
        by_id
            .entry((id, statement_session(id, &sessions[i])))
            .or_default()
            .push(i);
    }
    let mut taken = Vec::with_capacity(by_id.len());
    let mut keeps = vec![false; ids.len()];
    let mut distinct = Vec::with_capacity(by_id.len());
    let mut repeated = HashSet::new();
    for ((id, _), of_id) in by_id {
        if distinct.last() == Some(&id) {
            repeated.insert(id.to_owned());
        } else {
            distinct.push(id);
        }
        let winner = if restates {
            *of_id.last().expect("a statement")
        } else {
            of_id[0]
        };
        let chosen = &step.prepared.messages[winner];
        if of_id.iter().any(|&other| {
            let other = &step.prepared.messages[other];
            other.hash == chosen.hash && !other.same_layout(chosen)
        }) {
            repeated.insert(id.to_owned());
            keeps[of_id[0]] = true;
            taken.extend(of_id);
        } else {
            keeps[winner] = true;
            taken.push(winner);
        }
    }
    taken.sort_unstable();
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
    let mut stored = admission(tx, &distinct, (chain.input_pk, chain.chain))?;
    let mut reader = crate::content::Reader::with_group_cache();

    // Which statements the chain keeps: where it first states a message,
    // or where it last does when it restates whole conversations.
    let own_of = |i: usize| {
        stored
            .get(&ids[i])
            .and_then(|found| found.of(statement_session(&ids[i], &sessions[i])))
    };
    for &i in &taken {
        let offset = parses::position(step.output.messages[i].offset)?;
        // A statement from before the replacement began stands for the
        // replaced parse, not for this one.
        let own = own_of(i).filter(|own| {
            !replacing
                || touched.replaced[&(chain.input_pk, chain.chain)]
                    .rows
                    .messages
                    .get(&own.session_key())
                    == Some(&true)
        });
        keeps[i] &= !own.is_some_and(|own| {
            if restates {
                offset < own.start
            } else {
                offset > own.start
            }
        });
    }

    // Order times: the latest source time of each kept statement and the
    // chain's statements before it in its session. A step whose kept
    // statements all come after the chain's stored ones continues from
    // where they end; any other is placed among them.
    let mut order_times = vec![None; ids.len()];
    let mut by_session = BTreeMap::<String, Vec<usize>>::new();
    for &i in &taken {
        if keeps[i] {
            by_session
                .entry(step.output.messages[i].message.session.to_string())
                .or_default()
                .push(i);
        }
    }
    let mut reordered = BTreeMap::new();
    let mut stepped = HashSet::new();
    for &i in &taken {
        if keeps[i]
            && let Some(old) = own_of(i)
            && old.session != sessions[i]
        {
            reordered
                .entry(old.session.clone())
                .or_insert_with(Vec::new);
            stepped.insert((
                ids[i].clone(),
                statement_session(&ids[i], &old.session).to_owned(),
            ));
        }
    }
    for (session, indexes) in &mut by_session {
        // Statements a source gives one place are ordered by their IDs, as
        // the session's order breaks its ties.
        indexes.sort_by(|&a, &b| (places[a], &ids[a]).cmp(&(places[b], &ids[b])));
        let end = session_end(tx, chain, session)?;
        let at = |i: usize| step.output.messages[i].message.at.map(Timestamp::unix_ms);
        let after_end = end.is_none_or(|end| end.place < places[indexes[0]]);
        if after_end && (!restates || end.is_none()) && !reordered.contains_key(session) {
            let mut time = end.and_then(|end| end.order_time);
            for &i in indexes.iter() {
                time = time.max(at(i));
                order_times[i] = time;
            }
            let last = *indexes.last().expect("a kept statement");
            set_session_end(
                tx,
                chain,
                session,
                SessionEnd {
                    place: places[last],
                    order_time: time,
                },
            )?;
            continue;
        }
        let ordered = reordered.entry(session.clone()).or_default();
        ordered.reserve(indexes.len());
        for &i in indexes.iter() {
            stepped.insert((
                ids[i].clone(),
                statement_session(&ids[i], session).to_owned(),
            ));
            ordered.push(InPlace {
                place: places[i],
                id: ids[i].clone(),
                at: at(i),
                source: OrderSource::Step(i),
            });
        }
    }
    if !reordered.is_empty() {
        read_order(tx, chain, touched, &mut reordered, &stepped)?;
    }
    for (session, mut ordered) in reordered {
        ordered.sort_by(|a, b| (a.place, &a.id).cmp(&(b.place, &b.id)));
        let mut time = None;
        let mut last = None;
        for placed in ordered {
            time = time.max(placed.at);
            last = Some(SessionEnd {
                place: placed.place,
                order_time: time,
            });
            match placed.source {
                OrderSource::Step(i) => order_times[i] = time,
                OrderSource::Stored { pk, order_time } if order_time != time => {
                    tx.prepare_cached("UPDATE message_parse SET order_time=?2 WHERE pk=?1")?
                        .execute(params![pk, time])?;
                    touched.messages.entry(placed.id.clone()).or_default();
                    touched.sessions.insert(session.clone());
                    // A sparse extension of this statement must also use
                    // the new time in the snapshot read before placement.
                    if let Some(found) = stored.get_mut(&placed.id) {
                        for stated in &mut found.own {
                            if stated.session == session {
                                stated.order_time = time;
                            }
                        }
                    }
                }
                OrderSource::Stored { .. } => {}
            }
        }
        if let Some(last) = last {
            set_session_end(tx, chain, &session, last)?;
        } else {
            tx.prepare_cached(
                "DELETE FROM chain_session_end WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            )?
            .execute(params![chain.input_pk, chain.chain, session])?;
        }
    }

    // A statement that holds the bytes a stored statement of its message
    // holds names that piece and stores nothing; the groups it would have
    // been stored in are packed without it.
    let mut shared = HashMap::<usize, ContentRange>::new();
    let mut decoded = None;
    if replacing {
        let mut remaining = Vec::with_capacity(taken.len());
        for i in taken {
            let id = &ids[i];
            let row = &step.output.messages[i];
            let offset = parses::position(row.offset)?;
            let length = parses::position(row.end.max(row.offset))? - offset;
            let route = row.route(chain.route);
            let own = stored
                .get(id)
                .and_then(|found| found.of(statement_session(id, &sessions[i])));
            if keeps[i]
                && !repeated.contains(id.as_str())
                && let Some(own) = own
                && own.session == sessions[i]
                && own.place() == places[i]
                && own.order_time == order_times[i]
                && own.at == row.message.at.map(Timestamp::unix_ms)
                && own.start == offset
                && own.length == length
                && own.route == route
                && own.completion == FinishState::of(&row.message, route)
                && own.content_named == (row.id_kind == IdKind::Content)
                && own.response_key == row.response
                && own.content_name.as_deref() == crate::chain_names::unnumbered_message_id(row)
                && own.layout == step.prepared.messages[i].layout()
                && same_bytes(
                    tx,
                    &mut reader,
                    step,
                    i,
                    (&own.hash, &own.layout, own.stored),
                    true,
                    &mut decoded,
                )?
            {
                let restated = touched
                    .replaced
                    .get_mut(&(chain.input_pk, chain.chain))
                    .expect("a replacement");
                restated.rows.messages.insert(own.session_key(), true);
                parses::write_hook_fields(tx, chain, step, i, id, true)?;
                shared.insert(i, own.stored);
            } else {
                remaining.push(i);
            }
        }
        taken = remaining;
    }
    for &i in &taken {
        if !keeps[i] {
            continue;
        }
        if let Some(found) = stored.get(&ids[i]) {
            let own = found.of(statement_session(&ids[i], &sessions[i]));
            if let Some(own) = own
                && same_bytes(
                    tx,
                    &mut reader,
                    step,
                    i,
                    (&own.hash, &own.layout, own.stored),
                    true,
                    &mut decoded,
                )?
            {
                shared.insert(i, own.stored);
                continue;
            }
            if let Some(witness) = &found.witness
                && same_bytes(
                    tx,
                    &mut reader,
                    step,
                    i,
                    (&witness.hash, &witness.layout, witness.stored),
                    false,
                    &mut decoded,
                )?
            {
                shared.insert(i, witness.stored);
                continue;
            }
            let incoming = &step.prepared.messages[i];
            if incoming.has_all_blocks()
                && step.output.messages[i].attributes.stored_fields.is_empty()
            {
                let mut pieces = tx.prepare_cached(SHARED_PIECES)?;
                let mut rows =
                    pieces.query(params![ids[i], incoming.hash, incoming.content.length])?;
                while let Some(row) = rows.next()? {
                    let stored = ContentRange {
                        group: row.get(0)?,
                        start: row.get(1)?,
                        length: row.get(2)?,
                    };
                    if same_piece(tx, &mut reader, step, i, stored, &mut decoded)? {
                        shared.insert(i, stored);
                        break;
                    }
                }
            }
        }
    }
    let mut repacked = HashMap::new();
    if !shared.is_empty() {
        let mut kept_groups: std::collections::HashSet<usize> = step
            .prepared
            .events
            .iter()
            .map(|event| event.content.group)
            .collect();
        let mut omitted = HashMap::<usize, Vec<std::ops::Range<u64>>>::new();
        for (index, value) in step.prepared.messages.iter().enumerate() {
            let piece = value.content;
            if shared.contains_key(&index) {
                omitted
                    .entry(piece.group)
                    .or_default()
                    .push(piece.start..piece.start + piece.length);
            } else {
                kept_groups.insert(piece.group);
            }
        }
        for (group, ranges) in omitted {
            if kept_groups.contains(&group) {
                repacked.insert(
                    group,
                    crate::content::RepackedGroup::new(step.prepared.content.get(group)?, ranges)?,
                );
            }
        }
    }
    Ok(StepMessages {
        ids,
        taken,
        repeated,
        keeps,
        places,
        order_times,
        stored,
        shared,
        repacked,
    })
}

/// Writes the message statements a parse step makes, from what [`read`]
/// found.
pub(in crate::writer) fn write(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &ParsePart,
    read: StepMessages,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
) -> Result<()> {
    let StepMessages {
        ids,
        taken,
        repeated,
        keeps,
        places,
        order_times,
        mut stored,
        shared,
        repacked: _,
    } = read;
    if taken.is_empty() {
        return Ok(());
    }
    let mut reader = crate::content::Reader::with_group_cache();
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
    let written: Vec<usize> = taken.iter().copied().filter(|&i| keeps[i]).collect();
    let mut texts: Option<HashMap<[u8; 32], i64>> = None;
    let message_rows = match &step.message_rows {
        Some(rows) if rows.route == chain.route && rows.price_hash == chain.prices.hash => {
            std::sync::Arc::clone(rows)
        }
        _ => std::sync::Arc::new(crate::writer::message_rows::of_part(
            step,
            chain.route,
            chain.prices,
        )?),
    };
    let mut ids_now = Identities::new(tx);
    let mut plain = PlainSessions {
        ids: &mut ids_now,
        known: HashMap::new(),
    };
    let mut facts = ParseFacts::default();
    let mut sessions = BTreeMap::<String, i64>::new();
    let mut new_messages = Vec::new();
    let mut met = std::collections::HashSet::new();
    for &i in &taken {
        let row = &step.output.messages[i];
        let prepared = &step.prepared.messages[i];
        let id = &ids[i];
        let found = if !repeated.contains(id) || met.insert(id.as_str()) {
            stored.remove(id).unwrap_or_default()
        } else {
            admission(tx, &[id.as_str()], (chain.input_pk, chain.chain))?
                .remove(id)
                .unwrap_or_default()
        };
        let session = row.message.session.to_string();
        let own = found.of(statement_session(id, &session));
        // Statements of one version that each select some of its blocks
        // are one statement holding every block any of them selected.
        let merged = match own {
            Some(own)
                if own.hash == prepared.hash
                    && (!prepared.has_all_blocks() || !own.layout.is_complete())
                    && (!replacing
                        || touched.replaced[&(chain.input_pk, chain.chain)]
                            .rows
                            .messages
                            .get(&own.session_key())
                            == Some(&true)) =>
            {
                let previous = parses::read_known_parse(
                    tx,
                    &mut reader,
                    &own.text_keys,
                    &own.layout,
                    &own.hash,
                    own.stored,
                )?;
                let mut incoming = row.message.clone();
                let stored_value = step.prepared.message_value(i)?;
                crate::writer::attachments::restore_values(
                    &mut incoming.blocks,
                    &stored_value.blocks,
                )?;
                Some(
                    previous
                        .selection
                        .merge(&previous.message, &prepared.selection(), &incoming)?
                        .ok_or(polylogue_model::bundle::BundleError::SourceVersionMismatch)?,
                )
            }
            _ => None,
        };
        if !keeps[i] && merged.is_none() {
            continue;
        }
        if replacing {
            touched
                .replaced
                .get_mut(&(chain.input_pk, chain.chain))
                .expect("a replacement")
                .rows
                .messages
                .insert(
                    (id.clone(), statement_session(id, &session).to_owned()),
                    true,
                );
        }
        // Only an unclaimed key with no possible renaming may go
        // straight to the display. Overlap requires reduction of
        // this key, regardless of whether its session needs work.
        let alone = found.unclaimed()
            && !repeated.contains(id.as_str())
            && plain.names_only(&session, id)?
            && prepared.has_all_blocks()
            && message_rows.messages[i].is_some()
            && !(row.id_kind == IdKind::Content
                && facts.newer_complete(tx, chain.input_pk, chain.chain)?);
        // A merge is a new value: its content and texts are prepared here.
        let (layout, hash, blocks_hash, content, keys) = match merged {
            Some((mut message, selection)) => {
                let mut packer = crate::content::Packer::default();
                let stored_fields = &step.output.messages[i].attributes.stored_fields;
                let merged = PreparedMessage::projected(
                    &mut message,
                    &selection,
                    stored_fields,
                    &mut packer,
                )?;
                let packed = packer.finish()?;
                let content =
                    crate::content::StoredGroupRows::new(&packed).place(tx, merged.content)?;
                let mut merged_texts = step.prepared.texts.clone();
                merged_texts.add(
                    message
                        .blocks
                        .iter()
                        .filter_map(crate::encoding::block_text),
                )?;
                let mut keys = BTreeMap::new();
                for (idx, hash) in merged.texts.iter().enumerate() {
                    if let Some(hash) = hash {
                        keys.insert(
                            idx,
                            crate::text_rows::resolve(tx, hash, merged_texts.get(hash))?,
                        );
                    }
                }
                (
                    merged.layout(),
                    merged.hash,
                    merged.blocks_hash,
                    content,
                    serde_json::to_string(&keys)?,
                )
            }
            None => {
                let content = match shared.get(&i) {
                    Some(&content) => content,
                    None => groups.place(tx, prepared.content)?,
                };
                if texts.is_none() {
                    texts = Some(step_texts(tx, step, &written)?);
                }
                let keys = text_keys(&prepared.texts, texts.as_ref().expect("resolved above"))?;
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
        // A merge alone keeps the place and time of the statement it joins.
        let kept_place = match own {
            Some(own) if !keeps[i] => Some(own),
            _ => None,
        };
        let mut held = MessageStatement {
            pk: 0,
            message_pk: own.and_then(|claim| claim.message_pk),
            input_pk: chain.input_pk,
            input: chain.input.to_owned(),
            chain: chain.chain,
            id: id.clone(),
            session,
            position: kept_place.map_or(places[i].0, |own| own.position),
            record_position: kept_place.map_or(places[i].1, |own| own.record_position),
            order_time: kept_place.map_or(order_times[i], |own| own.order_time),
            at: kept_place.map_or(row.message.at.map(Timestamp::unix_ms), |own| own.at),
            route: kept_place.map_or(route, |own| own.route),
            completion: kept_place
                .map_or(FinishState::of(&row.message, route), |own| own.completion),
            content_named: kept_place
                .map_or(row.id_kind == IdKind::Content, |own| own.content_named),
            hash: hash.to_vec(),
            blocks_hash: blocks_hash.map(|hash| hash.to_vec()),
            stored: content,
            layout,
            text_keys: keys,
            start: kept_place.map_or(offset, |own| own.start),
            length: kept_place.map_or(parses::position(row.end.max(row.offset))? - offset, |own| {
                own.length
            }),
            response_key: kept_place
                .map_or_else(|| row.response.clone(), |own| own.response_key.clone()),
            content_name: kept_place.map_or_else(
                || crate::chain_names::unnumbered_message_id(row).map(str::to_owned),
                |own| own.content_name.clone(),
            ),
        };
        parses::write_hook_fields(tx, chain, step, i, id, own.is_some())?;
        if own.is_some_and(|own| own.says_the_same(&held)) {
            continue;
        }
        parent_facts(
            tx,
            &mut reader,
            touched,
            &found,
            own,
            Some((&held, &row.message)),
        )?;
        if let Some(own) = own {
            if own.stored.group != held.stored.group {
                touched.released_groups.insert(own.stored.group);
            }
            if own.text_keys != held.text_keys {
                parses::release_text_keys(touched, &own.text_keys)?;
            }
            touch(own, touched);
            touch_member(tx, own, touched)?;
        }
        held.pk = store_claim(tx, &held, own.map(|claim| claim.pk))?;
        if !alone {
            touch(&held, touched);
            continue;
        }
        let shown = message_rows.messages[i].as_ref().expect("checked above");
        let session_pk = match sessions.get(&held.session) {
            Some(pk) => *pk,
            None => {
                let pk = match session_pk(tx, &held.session)? {
                    Some(pk) => pk,
                    None => insert_session(tx, &held.session, touched.counter)?,
                };
                sessions.insert(held.session.clone(), pk);
                pk
            }
        };
        let order = held.display_order();
        let resolved = texts.as_ref().expect("resolved above");
        let blocks = shown
            .blocks
            .iter()
            .zip(&prepared.pieces)
            .map(|(block, piece)| {
                Ok(NewBlock {
                    facts: block.facts.clone(),
                    text_id: match &block.text {
                        Some(hash) => Some(*resolved.get(hash).ok_or_else(|| {
                            StoreError::internal("a block's text is not among its step's")
                        })?),
                        None => None,
                    },
                    piece: crate::content::ContentPiece {
                        group: content.group,
                        start: content.start + piece.start as i64,
                        length: piece.length as i64,
                        data_length: piece.data_length.map(|n| n as i64),
                    },
                    call: block.call.clone(),
                    result: block.result.clone(),
                    source_position: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        new_messages.push(NewMessage {
            pk: None,
            id: id.clone(),
            session_pk,
            parent: shown.parent.clone(),
            at: shown.at,
            row: message_row(
                shown.values.clone(),
                &RowPlace {
                    session_pk,
                    order: &order,
                    in_progress: shown.in_progress,
                    original_blocks: None,
                    statement_pk: held.pk,
                },
            ),
            order,
            blocks,
        });
        touched.sessions.insert(held.session.clone());
    }
    touched.inserted += new_messages.len() as u64;
    let mut events = BTreeSet::new();
    write_messages(
        tx,
        chain.changes,
        &mut new_messages,
        true,
        Dependents {
            calls: &mut touched.unpaired,
            events: &mut events,
        },
    )?;
    touched.events.extend(events);
    Ok(())
}

#[derive(Clone)]
struct MessageHeader {
    message: Message,
    blocks: usize,
}

type HeaderKey = (i64, i64, i64);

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

enum MessageCandidate {
    Fields(Rc<MessageHeader>),
    Sparse {
        value: Box<ParsedMessage>,
        blocks: Option<[u8; 32]>,
    },
}

impl MessageCandidate {
    fn sparse(value: ParsedMessage) -> Result<Self> {
        // The stored block hash covers just the fragment. Compare what this
        // version would show, including the positions of any remaining holes.
        let blocks = if value.selection.block_count == value.message.blocks.len() as u64 {
            value.message.blocks_hash()?.map(|hash| hash.0)
        } else {
            Some(crate::encoding::value_hash(&(
                value.selection.block_count,
                &value.selection.block_ordinals,
                &value.message.blocks,
            ))?)
        };
        Ok(Self::Sparse {
            value: Box::new(value),
            blocks,
        })
    }

    fn fields(&self) -> (&Message, bool) {
        match self {
            Self::Fields(header) => (&header.message, header.blocks > 0),
            Self::Sparse { value, .. } => (&value.message, !value.message.blocks.is_empty()),
        }
    }
}

/// One eligible statement and the evidence used to compare it. Its
/// resolved placement can differ from its original stated session.
struct Candidate<'a> {
    position: usize,
    statement: &'a MessageStatement,
    value: MessageCandidate,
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
        let (message, _) = self.value.fields();
        let (prior, _) = partial.value.fields();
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

    fn texts(&self) -> Result<Vec<i64>> {
        match &self.value {
            MessageCandidate::Fields(_) => text_sequence(self.statement),
            MessageCandidate::Sparse { value, .. } => {
                Ok(value.text_ids.iter().flatten().copied().collect())
            }
        }
    }

    fn parse(&self) -> compose::MessageClaim<'_> {
        let (message, has_content) = self.value.fields();
        compose::MessageClaim {
            input: &self.statement.input,
            route: self.statement.route,
            main: self.kind.is_none_or(|kind| kind == SessionKind::Main),
            session: &self.session,
            observed: self.observed,
            completion: self.statement.completion,
            hash: &self.statement.hash,
            blocks: match &self.value {
                MessageCandidate::Fields(_) => self.statement.blocks_hash.as_deref(),
                MessageCandidate::Sparse { blocks, .. } => {
                    blocks.as_ref().map(|hash| hash.as_slice())
                }
            },
            has_content,
            message,
        }
    }
}

#[derive(Hash, PartialEq, Eq)]
struct EquivalentClaim<'a> {
    extent: HeaderKey,
    block_count: usize,
    blocks: Option<&'a [u8]>,
    texts: &'a str,
    route: Route,
    completion: FinishState,
    main: bool,
    explicit: bool,
}

/// Shrink the input to the pure field reducer. The caller certifies a
/// single unchanged session and complete layouts at the accepted cut.
/// Each class has the same payload and the same field and parent eligibility.
/// Credit and structural rank may favor different occurrences of that
/// payload. Preserve both and preserve the input's stable tie order.
fn equivalent_sources(
    standing: &[MessageStatement],
    source_facts: &[(usize, Option<SessionKind>, Option<i64>)],
) -> Vec<usize> {
    let mut classes = HashMap::<EquivalentClaim<'_>, (usize, usize)>::new();
    let credited = |n: usize| {
        let (i, _, observed) = source_facts[n];
        let source = &standing[i];
        (
            compose::credited_source_order(observed, &source.hash, &source.input),
            n,
        )
    };
    let structural = |n: usize| {
        let (i, _, _) = source_facts[n];
        let source = &standing[i];
        (
            compose::structural_source_order(&source.hash, &source.input),
            n,
        )
    };
    for (n, &(i, kind, _)) in source_facts.iter().enumerate() {
        let source = &standing[i];
        let ParseLayout::Complete(block_count) = &source.layout else {
            unreachable!("only complete claims can share a reducer input");
        };
        let range = source.stored;
        let key = EquivalentClaim {
            extent: (range.group, range.start, range.length),
            block_count: *block_count,
            blocks: source.blocks_hash.as_deref(),
            texts: &source.text_keys,
            route: source.route,
            completion: source.completion,
            main: kind.is_none_or(|kind| kind == SessionKind::Main),
            explicit: kind.is_some_and(|kind| kind != SessionKind::Compaction),
        };
        let (credit, structure) = classes.entry(key).or_insert((n, n));
        if credited(n) < credited(*credit) {
            *credit = n;
        }
        if structural(n) < structural(*structure) {
            *structure = n;
        }
    }
    let mut kept: Vec<usize> = classes.into_values().flat_map(|(a, b)| [a, b]).collect();
    kept.sort_unstable();
    kept.dedup();
    kept
}

fn merge_sparse(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    hash: &[u8],
    standing: &[MessageStatement],
) -> Result<Option<parses::StoredParse>> {
    let mut versions: Vec<_> = standing.iter().filter(|held| held.hash == hash).collect();
    versions.sort_unstable_by(|a, b| {
        (&a.input, a.chain, &a.id, &a.session).cmp(&(&b.input, b.chain, &b.id, &b.session))
    });
    parses::merge_version(
        tx,
        reader,
        hash,
        versions
            .into_iter()
            .map(|held| (held.text_keys.clone(), held.layout.clone(), held.stored))
            .collect(),
    )
}

struct ReducedMessage<'a> {
    content: &'a MessageStatement,
    groups: Vec<(FieldGroup, &'a MessageStatement)>,
    value: ParsedMessage,
    session: String,
    order: Vec<u8>,
    in_progress: bool,
}

impl<'c> CompositionWork<'_, 'c> {
    /// A sparse statement shows every block its version's statements hold.
    fn value(
        &mut self,
        held: &MessageStatement,
        standing: &[MessageStatement],
    ) -> Result<ParsedMessage> {
        self.headers.work.full_values += 1;
        if !held.layout.is_complete()
            && let Some(merged) =
                merge_sparse(self.context.tx, &mut self.reader, &held.hash, standing)?
        {
            return ParsedMessage::of(merged);
        }
        ParsedMessage::of(parses::read_known_parse(
            self.context.tx,
            &mut self.reader,
            &held.text_keys,
            &held.layout,
            &held.hash,
            held.stored,
        )?)
    }

    /// Compose one projection from its statements at the accepted cut,
    /// then link every associated statement to it.
    pub(super) fn compose_message(&mut self, shown: &str) -> Result<Option<String>> {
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
        self.composed += 1;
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
        candidates.sort_unstable_by(|&a, &b| {
            let a = &standing[a];
            let b = &standing[b];
            (&a.input, a.chain, &a.id, &a.session).cmp(&(&b.input, b.chain, &b.id, &b.session))
        });
        let (shown_pk, session) = if candidates.is_empty() {
            if let Some((pk, session_pk)) = row {
                self.remove_message(pk, session_pk, shown)?;
                self.written += 1;
            }
            (None, None)
        } else {
            let reduced = self.reduce_message(shown, &standing, &candidates)?;
            let (pk, session) = self.show_message(shown, reduced, row)?;
            (Some(pk), Some(session))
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
        let (main, owner, groups, mut value) = if let [only] = members {
            (
                *only,
                None,
                Vec::new(),
                self.value(&standing[*only], standing)?,
            )
        } else {
            let session = &standing[members[0]].session;
            // Small unrelated sets need no class table. Large sets can
            // have repeats anywhere; let the linear grouping find them.
            let can_compact = members.len() > 2
                && (members.len() > 8
                    || members.iter().enumerate().any(|(n, &i)| {
                        members[..n]
                            .iter()
                            .any(|&j| standing[i].stored == standing[j].stored)
                    }))
                && members
                    .iter()
                    .all(|&i| standing[i].session == *session && standing[i].layout.is_complete())
                && self.ids.session_unaliased(session)?;
            let prepared = if can_compact {
                let mut facts = Vec::with_capacity(members.len());
                for &i in members {
                    let held = &standing[i];
                    facts.push((
                        i,
                        self.facts.kind(tx, held)?,
                        self.facts.export_activity_at(tx, held)?,
                    ));
                }
                let selected = equivalent_sources(standing, &facts);
                Some((facts, selected))
            } else {
                None
            };
            let capacity = prepared
                .as_ref()
                .map_or(members.len(), |(_, selected)| selected.len());
            let mut candidates = Vec::with_capacity(capacity);
            let mut selected = prepared
                .as_ref()
                .map(|(_, selected)| selected.iter().copied().peekable());
            for (n, &i) in members.iter().enumerate() {
                if let Some(selected) = &mut selected
                    && selected.next_if_eq(&n).is_none()
                {
                    continue;
                }
                let held = &standing[i];
                let (_, kind, observed) = match &prepared {
                    Some((facts, _)) => facts[n],
                    None => (
                        i,
                        self.facts.kind(tx, held)?,
                        self.facts.export_activity_at(tx, held)?,
                    ),
                };
                let mut value = if held.layout.is_complete() {
                    let header = self.headers.read(held.stored, || {
                        crate::encoding::read_message_fields(self.reader.bytes(tx, held.stored)?)
                    })?;
                    held.layout.check_count(header.blocks)?;
                    MessageCandidate::Fields(header)
                } else {
                    MessageCandidate::sparse(self.value(held, standing)?)?
                };
                let session = self.ids.session(&held.session)?;
                if let Some(parent) = &value.fields().0.parent {
                    let stated = parent.to_string();
                    let named = self.ids.named_in(&session, &stated)?;
                    if named != stated {
                        let message = match &mut value {
                            MessageCandidate::Fields(header) => &mut Rc::make_mut(header).message,
                            MessageCandidate::Sparse { value, .. } => &mut value.message,
                        };
                        message.parent =
                            Some(MessageId::parse(&named).map_err(StoreError::invalid)?);
                    }
                }
                candidates.push(Candidate {
                    position: i,
                    statement: held,
                    value,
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
            let mut composed = {
                let inputs: Vec<_> = candidates.iter().map(Candidate::parse).collect();
                let ids = std::cell::RefCell::new(&mut self.ids);
                let reader = std::cell::RefCell::new(&mut self.reader);
                let headers = &mut self.headers;
                let known = &mut self.stated_parents;
                let mut resolved = BTreeMap::new();
                compose::message::<StoreError>(
                    &inputs,
                    owner.as_deref(),
                    |n| {
                        Ok(candidates[n]
                            .kind
                            .is_some_and(|kind| kind != SessionKind::Compaction))
                    },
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
                        let answer =
                            !statements_in(tx, &mut ids.borrow_mut(), key.1, &key.0)?.is_empty();
                        resolved.insert(key, answer);
                        Ok(answer)
                    },
                    |n, main| {
                        // Two statements without text say nothing alike.
                        let texts = candidates[n].texts()?;
                        Ok(!texts.is_empty() && texts == candidates[main].texts()?)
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
                .map(|(group, n)| (group, candidates[n].statement))
                .collect();
            let placement_session = (composed.placement != composed.main)
                .then(|| candidates[composed.placement].session.clone());
            let owner = owner.or(placement_session);
            let content = candidates.swap_remove(composed.main);
            let main = content.position;
            let chosen = content.statement;
            let mut value = match content.value {
                MessageCandidate::Fields(..) => self.value(chosen, standing)?,
                MessageCandidate::Sparse { value, .. } => *value,
            };
            composed.message.blocks = std::mem::take(&mut value.message.blocks);
            value.message = composed.message;
            (main, Some(owner.unwrap_or(content.session)), groups, value)
        };
        let content = &standing[main];
        let session = match owner {
            Some(owner) => owner,
            None => self.ids.session(&content.session)?,
        };
        value.message.id = MessageId::parse(id).map_err(StoreError::invalid)?;
        value.message.session = SessionId::parse(&session).map_err(StoreError::invalid)?;
        if let Some(parent) = &value.message.parent {
            let renamed = self.ids.named_in(&session, &parent.to_string())?;
            value.message.parent = Some(MessageId::parse(&renamed).map_err(StoreError::invalid)?);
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
            value,
            session,
            order,
            in_progress,
        })
    }

    /// Write the displayed value and its selected source and field donors.
    fn show_message(
        &mut self,
        id: &str,
        reduced: ReducedMessage<'_>,
        row: Option<(i64, i64)>,
    ) -> Result<(i64, String)> {
        let tx = self.context.tx;
        let ReducedMessage {
            content,
            groups,
            value,
            session,
            order,
            in_progress,
        } = reduced;
        let session_pk = self.session_row(&session)?;
        let place = RowPlace {
            session_pk,
            order: &order,
            in_progress,
            original_blocks: (value.selection.block_count != value.pieces.len() as u64)
                .then_some(value.selection.block_count),
            statement_pk: content.pk,
        };
        let mut routes: Vec<_> = groups
            .iter()
            .map(|(group, source)| (group.as_str(), source.pk))
            .collect();
        routes.sort_unstable();
        let message = &value.message;
        if value.pieces.len() != message.blocks.len()
            || value.text_ids.len() != message.blocks.len()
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
                value.words,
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
                .map(|call| self.ids.call(&session, &origin, call))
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
        let at = message.at.map(Timestamp::unix_ms);
        let parent = message.parent.as_ref().map(ToString::to_string);
        let mut written = false;
        let pk = if let Some((pk, old_session)) = row {
            self.context.changes.message(tx, pk)?;
            let before = self.stored_message_columns(pk)?;
            let replace_blocks = before[..CONTENT_COLUMNS] != new_row[..CONTENT_COLUMNS]
                || !self.shows_blocks(pk, &blocks)?;
            if before != new_row {
                self.update_message(&UPDATE_MESSAGE, pk, &new_row)?;
                written = true;
            }
            if replace_blocks {
                self.clear_blocks(pk)?;
                if old_session != session_pk {
                    self.context.changes.session(old_session);
                }
                self.events_after(id, true)?;
                write_messages(
                    tx,
                    self.context.changes,
                    &mut [NewMessage {
                        pk: Some(pk),
                        id: id.to_owned(),
                        session_pk,
                        parent,
                        at,
                        order,
                        row: Vec::new(),
                        blocks,
                    }],
                    false,
                    Dependents {
                        calls: &mut self.calls,
                        events: &mut self.events,
                    },
                )?;
                written = true;
            }
            pk
        } else {
            let pk = write_messages(
                tx,
                self.context.changes,
                &mut [NewMessage {
                    pk: None,
                    id: id.to_owned(),
                    session_pk,
                    parent,
                    at,
                    order,
                    row: new_row,
                    blocks,
                }],
                false,
                Dependents {
                    calls: &mut self.calls,
                    events: &mut self.events,
                },
            )?[0];
            self.events_after(id, true)?;
            written = true;
            pk
        };
        self.compose_dependents(pk, id, session_pk)?;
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
        Ok((pk, session))
    }

    fn chatgpt_owner(&mut self, id: &str, candidates: &[Candidate<'_>]) -> Result<Option<String>> {
        let tx = self.context.tx;
        let claims = candidates
            .iter()
            .map(|candidate| {
                let (message, _) = candidate.value.fields();
                Ok(compose::ChatGptPlacement {
                    session: &candidate.session,
                    message,
                    start: self.facts.chatgpt_start(tx, candidate.statement)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut copies = tx.prepare_cached(
            "SELECT DISTINCT child_id, parent_id FROM shared_prefix_message WHERE message_id=?1",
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
