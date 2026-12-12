//! Message statements. A message's row carries the statement it is shown
//! from: the input, chain, byte range, place in the chain, route, hash and
//! content piece on the row are that statement's. Every other statement of
//! the same message is a row of `message_other_parse`, beside it. A stored
//! statement is on exactly one of the two, and which one sits on the row is
//! what composition chooses, so it does not depend on the order the
//! statements arrived in.
//!
//! A step's message that nothing has stated goes straight onto a new row,
//! as its own statement shows it. One its chain stated before is compared
//! with that statement and written only where it differs. An independent
//! repeat of the direct carrier can be reduced with it immediately. Other
//! changes require all standing statements at publication.

use super::*;
use crate::content::ContentRange;
use crate::encoding::ParseLayout;
use polylogue_model::IdKind;
use std::collections::VecDeque;
use std::rc::Rc;

#[cfg(test)]
mod tests;

/// What a message's row shows besides the statement it carries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShownMessage {
    pub pk: i64,
    pub id: String,
    pub session_pk: i64,
    /// All fields and names come directly from the carrying statement.
    direct: bool,
    cost_nusd: Option<i64>,
    order: Vec<u8>,
}

/// Where a statement is stored.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kept {
    /// On the row of the message it is shown as.
    OnRow(ShownMessage),
    /// Beside the row of the message it states, when that message is shown.
    Beside(Option<i64>),
    /// Not stored yet.
    Nowhere,
}

/// Identity of a retained statement, including when its carrying row is
/// replaced or the composed message changes owner or ID.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct StatementKey {
    id: String,
    input_pk: i64,
    chain: i64,
    stated_session: String,
}

/// One chain's statement of a message.
#[derive(Debug, Clone)]
pub(crate) struct MessageStatement {
    pub kept: Kept,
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
    /// Its texts by local block position; none on a row whose block rows
    /// name them.
    pub text_keys: Option<String>,
    pub start: i64,
    pub length: i64,
    pub response_key: Option<String>,
    pub content_name: Option<String>,
}

impl MessageStatement {
    pub(crate) fn of(&self, input_pk: i64, chain: i64) -> bool {
        self.input_pk == input_pk && self.chain == chain
    }

    fn session_key(&self) -> (String, String) {
        (
            self.id.clone(),
            statement_session(&self.id, &self.session).to_owned(),
        )
    }

    pub(super) fn key(&self) -> StatementKey {
        StatementKey {
            id: self.id.clone(),
            input_pk: self.input_pk,
            chain: self.chain,
            stated_session: self.session.clone(),
        }
    }

    pub(crate) fn place(&self) -> (i64, i64) {
        (self.position, self.record_position)
    }

    pub(crate) fn row(&self) -> Option<&ShownMessage> {
        match &self.kept {
            Kept::OnRow(row) => Some(row),
            _ => None,
        }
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
            ) == (
                &other.session,
                &other.hash,
                other.stored,
                &other.layout,
                &other.response_key,
                &other.content_name,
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

    /// Its texts by local block position.
    pub(crate) fn texts(&self, conn: &Connection) -> Result<String> {
        match (&self.text_keys, &self.kept) {
            (Some(keys), _) => Ok(keys.clone()),
            (None, Kept::OnRow(row)) => Ok(conn
                .prepare_cached(
                    "SELECT json_group_object(position, text_id ORDER BY position) FROM block
                     WHERE message_pk=?1 AND text_id IS NOT NULL",
                )?
                .query_row([row.pk], |r| r.get(0))?),
            (None, _) => Ok("{}".to_owned()),
        }
    }

    fn id_kind(&self) -> &'static str {
        if self.content_named {
            "content"
        } else {
            "native"
        }
    }
}

macro_rules! source_at {
    () => {
        "CASE WHEN EXISTS(SELECT 1 FROM message_route t WHERE t.message_pk=m.pk AND t.field_group='time')
              THEN m.stated_at ELSE m.at END"
    };
}

/// The statement a message row carries, then what the row shows.
macro_rules! row_columns {
    () => {
        concat!("m.input_pk,i.id,m.source_chain,coalesce(m.stated_id,m.id),
    coalesce(m.stated_session,s.id),m.position,m.record_position,m.order_time,",
    source_at!(),
    ",m.route,m.finish_state,m.id_kind='content',m.version_hash,m.content_group,m.content_start,
    m.content_length,m.block_shape,m.text_keys,m.source_start,m.source_length,m.response_key,
    m.content_name,m.pk,m.id,m.session_pk,NULL,m.blocks_hash,
    m.stated_id IS NULL AND m.stated_session IS NULL AND m.text_keys IS NULL
      AND NOT EXISTS(SELECT 1 FROM message_route t WHERE t.message_pk=m.pk),m.cost_nusd,m.session_order")
    };
}
macro_rules! row_tables {
    () => {
        "message m JOIN input_key i ON i.pk=m.input_pk JOIN session s ON s.pk=m.session_pk"
    };
}
/// The statements on message rows: a condition on `m` follows.
const ON_ROW: &str = concat!(row_columns!(), " FROM ", row_tables!());

/// The statements beside message rows, in the columns of [`ON_ROW`]: a
/// condition on `o` follows.
const BESIDE: &str =
    "o.input_pk,i.id,o.chain,o.message_id,o.session_id,o.position,o.record_position,
    o.order_time,o.at,o.route,o.finish_state,o.id_kind='content',o.hash,o.content_group,
    o.content_start,o.content_length,o.block_shape,o.text_keys,o.source_start,o.source_length,
    o.response_key,o.content_name,NULL,NULL,NULL,o.message_pk,o.blocks_hash,NULL,NULL,NULL
 FROM message_other_parse o JOIN input_key i ON i.pk=o.input_pk";

fn statement(r: &rusqlite::Row<'_>) -> rusqlite::Result<MessageStatement> {
    #[cfg(test)]
    crate::writer::record::MESSAGE_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let kept = match r.get::<_, Option<i64>>(22)? {
        Some(pk) => Kept::OnRow(ShownMessage {
            pk,
            id: r.get(23)?,
            session_pk: r.get(24)?,
            direct: r.get(27)?,
            cost_nusd: r.get(28)?,
            order: r.get(29)?,
        }),
        None => Kept::Beside(r.get(25)?),
    };
    Ok(MessageStatement {
        kept,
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
        blocks_hash: r.get(26)?,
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
    into: &mut Vec<MessageStatement>,
) -> Result<()> {
    let mut query = conn.prepare_cached(sql)?;
    for found in query.query_map(params, statement)? {
        into.push(found?);
    }
    Ok(())
}

/// The statements made under one stated message ID, and the row of the
/// message shown under that ID when there is one (it may carry a statement
/// made under another ID).
#[derive(Debug, Default)]
pub(crate) struct Stated {
    pub statements: Vec<MessageStatement>,
    pub shown: Option<ShownMessage>,
}

/// A replacement beside the row supersedes the claim still on it.
fn own_claim<'a>(
    claims: &'a [MessageStatement],
    input_pk: i64,
    chain: i64,
    session: &str,
) -> Option<&'a MessageStatement> {
    let mut own = claims
        .iter()
        .filter(|held| held.of(input_pk, chain) && (session.is_empty() || held.session == session));
    let first = own.next()?;
    Some(match own.next() {
        Some(second) if first.row().is_some() => second,
        _ => first,
    })
}

/// Reduction consumes one key at a time. The row shown under this name
/// can carry another name's statement, and a row shown elsewhere can
/// carry this one's. Keep the two probes disjoint even during a move.
static STATED: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "SELECT {ON_ROW} WHERE m.id=?1
         UNION ALL SELECT {ON_ROW} WHERE m.stated_id=?1 AND m.id<>?1
         UNION ALL SELECT {BESIDE} WHERE o.message_id=?1"
    )
});

pub(crate) fn stated(conn: &Connection, id: &str) -> Result<Stated> {
    let mut found = Stated::default();
    let mut query = conn.prepare_cached(&STATED)?;
    for held in query.query_map([id], statement)? {
        let held = held?;
        if let Some(row) = held.row()
            && row.id == id
        {
            found.shown = Some(row.clone());
        }
        if held.id == id {
            found.statements.push(held);
        }
    }
    Ok(found)
}

#[derive(Debug, Default)]
struct Admission {
    shown: Option<i64>,
    witnesses: Vec<MessageStatement>,
    own: Vec<MessageStatement>,
}

impl Admission {
    fn unclaimed(&self) -> bool {
        self.shown.is_none() && self.witnesses.is_empty() && self.own.is_empty()
    }

    fn of(&self, input: i64, chain: i64, session: &str) -> Option<&MessageStatement> {
        own_claim(&self.own, input, chain, session)
    }
}

fn admission(
    conn: &Connection,
    ids: &[&str],
    (input, chain): (i64, i64),
    earlier: Option<&ChangedNames>,
    touched: &ChangedNames,
) -> Result<HashMap<String, Admission>> {
    let mut found = HashMap::<String, Admission>::new();
    if ids.is_empty() {
        return Ok(found);
    }
    let retired = |id: &str, source, number, session: &str| {
        [earlier, Some(touched)]
            .into_iter()
            .flatten()
            .any(|names| departed(names, id, source, number, session))
    };
    let list = serde_json::to_string(ids)?;
    // A direct carrier is both the witness for sharing and the current
    // reduction. Read it once, also when it belongs to the incoming chain.
    let mut carriers = conn.prepare_cached(&format!("SELECT {ON_ROW} WHERE {ROWS_SHOWN_UNDER}"))?;
    for held in carriers.query_map([&list], statement)? {
        let held = held?;
        let row = held.row().expect("carrier");
        let entry = found.entry(row.id.clone()).or_default();
        entry.shown = Some(row.pk);
        if held.id == row.id && !retired(&held.id, held.input_pk, held.chain, &held.session) {
            if held.of(input, chain) {
                entry.own = vec![held];
            } else {
                entry.witnesses = vec![held];
            }
        }
    }
    // Unplaced and retracted statements can exist without a carrier.
    // One witness rules out a direct insert and can prove that
    // withdrawing the carrier leaves its parent edge in place.
    let missing: Vec<_> = ids
        .iter()
        .copied()
        .filter(|id| found.get(*id).is_none_or(|entry| !entry.own.is_empty()))
        .collect();
    let mut others = Vec::new();
    statements(
        conn,
        &format!("SELECT {ON_ROW} WHERE {ROWS_STATED_UNDER}"),
        [&list],
        &mut others,
    )?;
    statements(
        conn,
        &format!("SELECT {BESIDE} WHERE {OWN_BESIDE}"),
        params![list, input, chain],
        &mut others,
    )?;
    if !missing.is_empty() {
        statements(
            conn,
            &format!("SELECT {BESIDE} WHERE {FIRST_BESIDE}"),
            params![serde_json::to_string(&missing)?, input, chain],
            &mut others,
        )?;
    }
    for held in others {
        let entry = found.entry(held.id.clone()).or_default();
        if held.row().is_some() && retired(&held.id, held.input_pk, held.chain, &held.session) {
            continue;
        }
        if held.of(input, chain) {
            entry.own.push(held);
        } else {
            entry.witnesses.push(held);
        }
    }
    Ok(found)
}

/// What the writer finds message statements by: a chain, a stated session
/// or stated IDs, each for the statements on rows and for those beside
/// them.
const CHAIN_ORDER: &str = concat!(
    "SELECT coalesce(m.stated_session,s.id),coalesce(m.stated_id,m.id),
            m.position,m.record_position,m.order_time,m.pk,",
    source_at!(),
    " FROM message m JOIN session s ON s.pk=m.session_pk
      WHERE m.input_pk=?1 AND m.source_chain=?2
      UNION ALL
      SELECT session_id,message_id,position,record_position,order_time,NULL,at
      FROM message_other_parse WHERE input_pk=?1 AND chain=?2"
);
const ROWS_SHOWN_UNDER: &str = "m.id IN (SELECT value FROM json_each(?1))";
const ROWS_STATED_UNDER: &str = "m.stated_id IS NOT NULL
    AND m.stated_id IN (SELECT value FROM json_each(?1))";
const OWN_BESIDE: &str = "o.input_pk=?2 AND o.chain=?3
    AND o.message_id IN (SELECT value FROM json_each(?1))";
const FIRST_BESIDE: &str = "o.rowid IN (
    SELECT (SELECT p.rowid FROM message_other_parse p WHERE p.message_id=json_each.value LIMIT 1)
    FROM json_each(?1)) AND (o.input_pk<>?2 OR o.chain<>?3)";
/// Both carriers and alternates can state a partial view. Detect the
/// version's sparse statements after admission, even when the incoming
/// piece was complete or reused content already in the batch.
const SPARSE_NAMES: &str =
    "SELECT coalesce(stated_id,id) FROM message WHERE typeof(block_shape)='blob'
       AND coalesce(stated_id,id) IN (SELECT value FROM json_each(?1))
     UNION
     SELECT message_id FROM message_other_parse WHERE typeof(block_shape)='blob'
       AND message_id IN (SELECT value FROM json_each(?1))";
/// A version different from the carrier can already be stored beside it.
/// Read only candidate locations, never other chains' placement or text.
const HAS_ALTERNATES: &str = "SELECT 1 FROM message_other_parse WHERE message_id=?1 LIMIT 1";
const OTHER_PIECES: &str = "SELECT content_group, content_start, content_length
    FROM message_other_parse WHERE message_id=?1 AND hash=?2
    AND typeof(block_shape)='integer' AND content_length=?3";
/// Where a chain's messages of one session end.
const SESSION_END: &str = "SELECT position,record_position,order_time FROM chain_session_end
     WHERE input_pk=?1 AND chain=?2 AND session_id=?3";

/// Every statement the writer reads message statements with, for the test
/// of their plans.
#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    let rows = [ROWS_SHOWN_UNDER, ROWS_STATED_UNDER]
        .map(|found_by| format!("SELECT {ON_ROW} WHERE {found_by}"));
    rows.into_iter()
        .chain(
            [OWN_BESIDE, FIRST_BESIDE]
                .map(|condition| format!("SELECT {BESIDE} WHERE {condition}")),
        )
        .chain([STATED.clone()])
        .chain(replacement_reads(StatementKind::Message))
        .chain(
            [
                CHAIN_ORDER,
                OTHER_CHAIN,
                HAS_ALTERNATES,
                OTHER_PIECES,
                SPARSE_NAMES,
                STATED_CARRIER_KEYS,
                STATED_ELSEWHERE_KEYS,
                PARENT_CONSUMERS,
                STATED_ALTERNATE_KEYS,
                SHOWN_CARRIER_KEYS,
                SESSION_END,
            ]
            .map(str::to_owned),
        )
        .collect()
}

/// The statements made under the stated ID `id`.
pub(crate) fn statements_of(conn: &Connection, id: &str) -> Result<Vec<MessageStatement>> {
    Ok(stated(conn, id)?.statements)
}

const STATED_CARRIER_KEYS: &str =
    "SELECT coalesce(m.stated_id,m.id),m.content_group,m.content_start FROM message m
     WHERE m.session_pk=(SELECT pk FROM session WHERE id=?1) AND m.stated_session IS NULL";
const STATED_ELSEWHERE_KEYS: &str =
    "SELECT coalesce(m.stated_id,m.id),m.content_group,m.content_start FROM message m
     WHERE m.stated_session=?1";
const STATED_ALTERNATE_KEYS: &str =
    "SELECT o.message_id,o.content_group,o.content_start FROM message_other_parse o
     WHERE o.session_id=?1";
/// Parent resolution can read a foreign claim even when its parent was
/// previously unresolved. Within the shown session only different source
/// versions can disagree about the parent. Newly staged or detached claims
/// have no carrier against which to establish that equivalence.
const PARENT_CONSUMERS: &str =
    "SELECT o.message_id,o.content_group,o.content_start FROM message_other_parse o
     LEFT JOIN message m ON m.pk=o.message_pk
     WHERE o.session_id=?1 AND (m.session_pk IS NOT (SELECT pk FROM session WHERE id=?2)
                               OR (?3 AND o.hash IS NOT m.version_hash))";
const SHOWN_CARRIER_KEYS: &str =
    "SELECT m.id,coalesce(m.stated_id,m.id),m.stated_session FROM message m
     WHERE m.session_pk=?1";

/// Visit just the keys needed to schedule a reduction. The reducer loads
/// the full statements when it evaluates each key.
pub(super) fn visit_stated_keys(
    conn: &Connection,
    session: &str,
    shown: &str,
    scope: MessageScope,
    mut visit: impl FnMut(&str, ContentPlace) -> Result<()>,
) -> Result<()> {
    // A foreign content source can be the carrier itself. Its raw parent
    // is just as much a dependency as a parent supplied by an alternate.
    let mut read = |sql: &str, args: &[&dyn rusqlite::ToSql]| -> Result<()> {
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
    };
    read(STATED_ELSEWHERE_KEYS, params![session])?;
    if scope == MessageScope::Whole {
        read(STATED_CARRIER_KEYS, params![session])?;
        read(STATED_ALTERNATE_KEYS, params![session])
    } else {
        read(
            PARENT_CONSUMERS,
            params![session, shown, scope == MessageScope::Ancestry],
        )
    }
}

/// Visit the shown row IDs as well as the names their claims actually
/// state. An alias can move a claim elsewhere and leave its old row due.
pub(super) fn visit_shown_carriers(
    conn: &Connection,
    session_pk: i64,
    mut visit: impl FnMut(String, &str, Option<&str>) -> Result<()>,
) -> Result<()> {
    let mut query = conn.prepare_cached(SHOWN_CARRIER_KEYS)?;
    let mut rows = query.query([session_pk])?;
    while let Some(row) = rows.next()? {
        visit(
            row.get(0)?,
            row.get_ref(1)?
                .as_str()
                .map_err(|error| StoreError::stored(1, error.to_string()))?,
            row.get_ref(2)?
                .as_str_or_null()
                .map_err(|error| StoreError::stored(2, error.to_string()))?,
        )?;
    }
    Ok(())
}

/// The statement on the row of the message shown under `id`.
pub(crate) fn on_row_of(conn: &Connection, id: &str) -> Result<Option<MessageStatement>> {
    let mut found = Vec::new();
    statements(
        conn,
        &format!("SELECT {ON_ROW} WHERE m.id=?1"),
        [id],
        &mut found,
    )?;
    Ok(found.pop())
}

/// The statement `chain` of `input_pk` makes of the stated ID `id`.
pub(crate) fn one(
    conn: &Connection,
    input_pk: i64,
    chain: i64,
    id: &str,
) -> Result<Option<MessageStatement>> {
    let found = stated(conn, id)?;
    if id.starts_with("chatgpt:") {
        // A source lookup for the shown message uses its main route's
        // stated conversation, even when another conversation owns it.
        if let Some(main) = found.statements.iter().find(|held| held.row().is_some()) {
            return Ok(own_claim(&found.statements, input_pk, chain, &main.session).cloned());
        }
    }
    Ok(own_claim(&found.statements, input_pk, chain, "").cloned())
}

/// The texts a statement's text blocks hold, in block order, whatever its
/// other blocks: two statements with the same sequence state the same text.
fn text_sequence(tx: &Connection, held: &MessageStatement) -> Result<Vec<i64>> {
    let map: BTreeMap<String, i64> = serde_json::from_str(&held.texts(tx)?)?;
    let mut ordered: Vec<(i64, i64)> = map
        .into_iter()
        .map(|(position, text)| Ok((position.parse::<i64>().map_err(StoreError::invalid)?, text)))
        .collect::<Result<_>>()?;
    ordered.sort_unstable();
    Ok(ordered.into_iter().map(|(_, text)| text).collect())
}

/// Whether a statement is part of the accepted cut. A departed claim
/// can still occupy its shown row until placement; a replacement beside
/// that row is already part of the cut, even with the same source key.
fn supports_composition(held: &MessageStatement, withdrawn: &BTreeSet<StatementKey>) -> bool {
    held.row().is_none() || !withdrawn.contains(&held.key())
}

/// The parents the statements of the stated ID `id` in the shown session
/// `session` state, each once: what composition walks to tell which of two
/// stated parents is nearer. They are read from the statements, not from
/// composed rows, so the answer does not depend on which message was
/// composed first.
fn stated_parents(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    headers: &mut MessageHeaders,
    ids: &mut Identities<'_>,
    session: &str,
    id: &str,
    withdrawn: &BTreeSet<StatementKey>,
) -> Result<Vec<String>> {
    let mut parents = Vec::new();
    let mut read = BTreeSet::new();
    for held in stated(tx, id)?.statements {
        if !supports_composition(&held, withdrawn) {
            continue;
        }
        // Statements of one version state the same parent.
        if ids.session(&held.session)? != session || !read.insert(held.hash.clone()) {
            continue;
        }
        let header = headers.read(held.stored, || {
            crate::encoding::read_message_fields(reader.bytes(tx, held.stored)?)
        })?;
        if let Some(parent) = header.message.parent.as_ref().map(ToString::to_string)
            && !parents.contains(&parent)
        {
            parents.push(parent);
        }
    }
    Ok(parents)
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

const INSERT_BESIDE: &str = "INSERT INTO message_other_parse(input_pk,chain,message_id,session_id,source_start,source_length,
             position,record_position,order_time,at,route,finish_state,id_kind,hash,response_key,
             content_name,content_group,content_start,content_length,text_keys,block_shape,message_pk,
             blocks_hash)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23)";
static REPLACE_BESIDE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "{INSERT_BESIDE}
         ON CONFLICT(input_pk,chain,message_id,session_id) DO UPDATE SET
             source_start=excluded.source_start,source_length=excluded.source_length,
             position=excluded.position,record_position=excluded.record_position,
             order_time=excluded.order_time,at=excluded.at,route=excluded.route,
             finish_state=excluded.finish_state,id_kind=excluded.id_kind,hash=excluded.hash,
             response_key=excluded.response_key,content_name=excluded.content_name,
             content_group=excluded.content_group,content_start=excluded.content_start,
             content_length=excluded.content_length,text_keys=excluded.text_keys,
             block_shape=excluded.block_shape,message_pk=excluded.message_pk,
             blocks_hash=excluded.blocks_hash"
    )
});

/// Puts a statement beside the row `message_pk` of the message it states.
fn put_beside(
    insert: &mut rusqlite::CachedStatement<'_>,
    held: &MessageStatement,
    text_keys: &str,
    message_pk: Option<i64>,
    holds: &mut parses::AlternateTextHolds,
) -> Result<()> {
    write_beside(insert, held, text_keys, message_pk)?;
    holds.change("{}", text_keys)
}

fn write_beside(
    insert: &mut rusqlite::CachedStatement<'_>,
    held: &MessageStatement,
    text_keys: &str,
    message_pk: Option<i64>,
) -> Result<()> {
    insert.execute(params![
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
        text_keys,
        held.layout.value()?,
        message_pk,
        held.blocks_hash,
    ])?;
    Ok(())
}

fn take_from_beside(
    tx: &Connection,
    held: &MessageStatement,
    holds: &mut parses::AlternateTextHolds,
) -> Result<()> {
    let removed = tx.prepare_cached(
        "DELETE FROM message_other_parse WHERE input_pk=?1 AND chain=?2 AND message_id=?3 AND session_id=?4",
    )?
    .execute(params![held.input_pk, held.chain, held.id, held.session])?;
    if removed == 1 {
        holds.change(held.text_keys.as_deref().expect("alternate keys"), "{}")?;
    }
    Ok(())
}

/// Records which message row a statement beside it belongs to.
pub(super) fn set_beside(
    tx: &Connection,
    held: &MessageStatement,
    message_pk: Option<i64>,
) -> Result<()> {
    tx.prepare_cached(
        "UPDATE message_other_parse SET message_pk=?5
         WHERE input_pk=?1 AND chain=?2 AND message_id=?3 AND session_id=?4 AND message_pk IS NOT ?5",
    )?
    .execute(params![held.input_pk, held.chain, held.id, held.session, message_pk])?;
    Ok(())
}

/// What a transaction did to the statements made under one stated message
/// ID.
#[derive(Debug, Default)]
pub(crate) struct ChangedMessage {
    /// A stored piece to visit in content order when the change wrote one.
    pub place: Option<(i64, i64)>,
    /// Chains whose statement of it is withdrawn while it still sits on the
    /// message's row: composition hands the row to another statement or
    /// removes it.
    pub(super) withdrawn: Vec<StatementKey>,
    /// When this batch supplied every alternate, its distinct complete
    /// versions can be found without searching earlier inputs repeatedly.
    pieces: Option<BTreeMap<[u8; 32], ContentRange>>,
}

impl ChangedMessage {
    pub(in crate::writer) fn merge(&mut self, unit: Self) {
        if let Some(place) = unit.place {
            self.place = Some(self.place.map_or(place, |old| old.min(place)));
        }
        self.withdrawn.extend(unit.withdrawn);
        if let Some(pieces) = unit.pieces {
            self.pieces.get_or_insert_default().extend(pieces);
        }
    }
}

fn order_rank(key: &[u8]) -> (bool, &[u8]) {
    (crate::encoding::order_time_of(key).is_none(), key)
}

/// Another chain can remove a vote as well as add one. Check for
/// claims even on chains that have no saved parse position.
const OTHER_CHAIN: &str = "SELECT 1 FROM message WHERE input_pk=?1 AND source_chain<?2
     UNION ALL SELECT 1 FROM message WHERE input_pk=?1 AND source_chain>?2
     UNION ALL SELECT 1 FROM message_other_parse WHERE input_pk=?1 AND chain<?2
     UNION ALL SELECT 1 FROM message_other_parse WHERE input_pk=?1 AND chain>?2
     UNION ALL SELECT 1 FROM parse_state WHERE input_pk=?1 AND chain<>?2 LIMIT 1";

/// An independent source repeating the complete, direct carrier changes
/// only two minima: credit and display order. Apply both in the unit's
/// savepoint. Return the statement to store beside the row. A later
/// correction, withdrawal or dependency change still sees both claims.
fn add_repeat<'a>(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    facts: &mut ParseFacts,
    old: &'a MessageStatement,
    next: &'a MessageStatement,
    message: &Message,
) -> Result<Option<(&'a MessageStatement, &'a ShownMessage)>> {
    let Some(row) = old.row() else {
        return Ok(None);
    };
    if !row.direct
        || old.session != next.session
        || old.route != next.route
        || old.at != next.at
        || old.completion != next.completion
        || old.stored != next.stored
        || old.hash != next.hash
        || old.blocks_hash != next.blocks_hash
        || !next.layout.is_complete()
        || old.layout != next.layout
        || row.cost_nusd != message_cost(&chain.prices.catalog, message)
        || facts.kind(tx, old)? != facts.kind(tx, next)?
    {
        return Ok(None);
    }
    // A ChatGPT node's eligibility for ownership also depends on
    // the stating conversation's intrinsic start.
    if next.id.starts_with("chatgpt:")
        && facts.chatgpt_start(tx, old)? != facts.chatgpt_start(tx, next)?
    {
        return Ok(None);
    }
    // Structural order compares route and version hash before input.
    // Both are unchanged. The input tie cannot reorder distinct parents:
    // the parent is part of the version, including for sparse views
    // (validate_sparse checks agreement of the headers).
    let at = facts.export_activity_at(tx, next)?;
    let prior = facts.export_activity_at(tx, old)?;
    let better = compose::credited_source_order(at, &next.hash, &next.input)
        < compose::credited_source_order(prior, &old.hash, &old.input);
    let order = next.display_order();
    if order_rank(&order) < order_rank(&row.order) {
        chain.changes.message(tx, row.pk)?;
        tx.prepare_cached("UPDATE message SET session_order=?2 WHERE pk=?1")?
            .execute(params![row.pk, order])?;
    }
    if !better {
        return Ok(Some((next, row)));
    }
    // Only the source coordinates move. In particular, leave the
    // independent order, completion evidence and block rows in place.
    tx.prepare_cached(
        "UPDATE message SET input_pk=?2,source_chain=?3,source_start=?4,source_length=?5,
         position=?6,record_position=?7,order_time=?8,id_kind=?9,response_key=?10,content_name=?11
         WHERE pk=?1",
    )?
    .execute(params![
        row.pk,
        next.input_pk,
        next.chain,
        next.start,
        next.length,
        next.position,
        next.record_position,
        next.order_time,
        next.id_kind(),
        next.response_key,
        next.content_name,
    ])?;
    Ok(Some((old, row)))
}

/// The direct consumer of a changed claim, in content order.
fn touch(held: &MessageStatement, touched: &mut ChangedNames) {
    let place = (held.stored.group, held.stored.start);
    let change = touched.messages.entry(held.id.clone()).or_default();
    change.place = Some(change.place.map_or(place, |before| before.min(place)));
    touched.sessions.insert(held.session.clone());
}

/// The old carrier can still be in SQLite beside the new statement
/// until composition moves or removes it.
fn departed(touched: &ChangedNames, id: &str, input_pk: i64, chain: i64, session: &str) -> bool {
    touched.messages.get(id).is_some_and(|change| {
        change.withdrawn.iter().any(|old| {
            old.input_pk == input_pk && old.chain == chain && old.stated_session == session
        })
    })
}

/// A replaced carrier can still be the visible row. Keep its row identity
/// but never use that retired statement for a continuation or parent proof.
fn discard_departed(found: &mut Stated, earlier: Option<&ChangedNames>, touched: &ChangedNames) {
    found.statements.retain(|held| {
        held.row().is_none()
            || ![earlier, Some(touched)]
                .into_iter()
                .flatten()
                .any(|changes| {
                    departed(changes, &held.id, held.input_pk, held.chain, &held.session)
                })
    });
}

/// A partial view can disagree with another source about a shared
/// ordinal or complete a version whose hash it does not reproduce. Refuse
/// that input inside its savepoint, without deciding any display fields.
pub(in crate::writer) fn validate_sparse(
    tx: &Connection,
    earlier: Option<&ChangedNames>,
    touched: &ChangedNames,
) -> Result<()> {
    if touched.messages.is_empty() && touched.repeats.is_empty() {
        return Ok(());
    }
    let names = serde_json::to_string(
        &touched
            .messages
            .keys()
            .chain(touched.repeats.keys())
            .collect::<Vec<_>>(),
    )?;
    let mut sparse = tx.prepare_cached(SPARSE_NAMES)?;
    let mut ids = Identities::new(tx);
    let mut reader = crate::content::Reader::with_group_cache();
    for id in sparse.query_map([names], |r| r.get::<_, String>(0))? {
        let id = id?;
        for shown in BTreeSet::from([ids.message(&id)?, id]) {
            let mut standing = Vec::new();
            for stated_id in ids.stated_messages(&shown)? {
                let mut found = stated(tx, &stated_id)?;
                discard_departed(&mut found, earlier, touched);
                for held in found.statements {
                    let session = ids.session(&held.session)?;
                    if ids.named_in(&session, &held.id)? == shown {
                        standing.push(held);
                    }
                }
            }
            let mut checked = BTreeSet::new();
            for held in &standing {
                if standing.len() > 1 && !held.layout.is_complete() && checked.insert(&held.hash) {
                    let keys = standing
                        .iter()
                        .map(|other| other.texts(tx))
                        .collect::<Result<Vec<_>>>()?;
                    merge_sparse(tx, &mut reader, &held.hash, &standing, &keys)?;
                }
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
            .witnesses
            .iter()
            .find(|other| other.session == held.session)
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

/// Withdraws a statement: one beside its message's row is removed, one on
/// the row is left for composition to replace.
fn withdraw(tx: &Connection, held: &MessageStatement, touched: &mut ChangedNames) -> Result<()> {
    touched.released_groups.insert(held.stored.group);
    if held.row().is_some()
        && let Some(keys) = &held.text_keys
    {
        touched
            .released_texts
            .extend(serde_json::from_str::<BTreeMap<usize, i64>>(keys)?.into_values());
    }
    touch(held, touched);
    match &held.kept {
        Kept::OnRow(_) => touched
            .messages
            .entry(held.id.clone())
            .or_default()
            .withdrawn
            .push(held.key()),
        _ => take_from_beside(tx, held, &mut touched.alternate_holds)?,
    }
    tx.prepare_cached(
        "DELETE FROM message_hook_field WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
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
    earlier: Option<&ChangedNames>,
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
        for found in admission(tx, &page, (input_pk, chain), earlier, touched)?.into_values() {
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
    Stored {
        carrier: Option<i64>,
        order_time: Option<i64>,
    },
}

/// Read the chain once for all sessions that need reordering. Exclude the
/// previous parse and any departed carrier still awaiting composition.
fn read_order(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    touched: &ChangedNames,
    sessions: &mut BTreeMap<String, Vec<InPlace>>,
    stepped: &HashSet<(&str, &str)>,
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
        if stepped.contains(&(id.as_str(), key))
            || replacing.is_some_and(|old| {
                old.rows.messages.get(&(id.clone(), key.to_owned())) != Some(&true)
            })
        {
            continue;
        }
        let carrier: Option<i64> = row.get(5)?;
        if carrier.is_some()
            && [chain.earlier, Some(touched)]
                .into_iter()
                .flatten()
                .any(|changes| departed(changes, &id, chain.input_pk, chain.chain, &session))
        {
            continue;
        }
        ordered.push(InPlace {
            place: (row.get(2)?, row.get(3)?),
            id,
            at: row.get(6)?,
            source: OrderSource::Stored {
                carrier,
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
        || !incoming.has_all_blocks()
        || !layout.is_complete()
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
    let mut stored = admission(
        tx,
        &distinct,
        (chain.input_pk, chain.chain),
        chain.earlier,
        touched,
    )?;
    let mut reader = crate::content::Reader::with_group_cache();

    // Which statements the chain keeps: where it first states a message,
    // or where it last does when it restates whole conversations.
    let own_of = |i: usize| {
        stored.get(&ids[i]).and_then(|found| {
            found.of(
                chain.input_pk,
                chain.chain,
                statement_session(&ids[i], &sessions[i]),
            )
        })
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
    for (session, indexes) in &mut by_session {
        // Statements a source gives one place are ordered by their IDs, as
        // the session's order breaks its ties.
        indexes.sort_by(|&a, &b| (places[a], &ids[a]).cmp(&(places[b], &ids[b])));
        let end = session_end(tx, chain, session)?;
        let at = |i: usize| step.output.messages[i].message.at.map(Timestamp::unix_ms);
        let after_end = end.is_none_or(|end| end.place < places[indexes[0]]);
        if after_end && (!restates || end.is_none()) {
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
        let mut ordered = Vec::with_capacity(indexes.len());
        for &i in indexes.iter() {
            stepped.insert((ids[i].as_str(), statement_session(&ids[i], session)));
            ordered.push(InPlace {
                place: places[i],
                id: ids[i].clone(),
                at: at(i),
                source: OrderSource::Step(i),
            });
        }
        reordered.insert(session.clone(), ordered);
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
                OrderSource::Stored {
                    carrier,
                    order_time,
                } if order_time != time => {
                    if let Some(pk) = carrier {
                        tx.prepare_cached("UPDATE message SET order_time=?2 WHERE pk=?1")?
                            .execute(params![pk, time])?;
                    } else {
                        tx.prepare_cached(
                            "UPDATE message_other_parse SET order_time=?5
                             WHERE input_pk=?1 AND chain=?2 AND message_id=?3 AND session_id=?4",
                        )?
                        .execute(params![
                            chain.input_pk,
                            chain.chain,
                            placed.id,
                            session,
                            time
                        ])?;
                    }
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
            let own = stored.get(id).and_then(|found| {
                found.of(
                    chain.input_pk,
                    chain.chain,
                    statement_session(id, &sessions[i]),
                )
            });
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
            let own = found.of(
                chain.input_pk,
                chain.chain,
                statement_session(&ids[i], &sessions[i]),
            );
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
            for witness in &found.witnesses {
                if same_bytes(
                    tx,
                    &mut reader,
                    step,
                    i,
                    (&witness.hash, &witness.layout, witness.stored),
                    false,
                    &mut decoded,
                )? {
                    shared.insert(i, witness.stored);
                    break;
                }
            }
            let incoming = &step.prepared.messages[i];
            if !shared.contains_key(&i)
                && incoming.has_all_blocks()
                && step.output.messages[i].attributes.stored_fields.is_empty()
            {
                // Build a version lookup only for competing content. An
                // empty alternate set proves the lookup covers every piece
                // added since. Older populations stay in SQLite. A hash
                // hit still requires equal packed bytes.
                let id = &ids[i];
                let earlier = chain
                    .earlier
                    .and_then(|names| names.messages.get(id))
                    .and_then(|change| change.pieces.as_ref());
                let change = touched.messages.entry(id.clone()).or_default();
                if earlier.is_some()
                    || (change.pieces.is_none()
                        && tx.scalar_optional::<i64>(HAS_ALTERNATES, [id])?.is_none())
                {
                    change.pieces.get_or_insert_default();
                }
                if let Some(pieces) = &change.pieces {
                    let Some(&range) = pieces
                        .get(&incoming.hash)
                        .or_else(|| earlier?.get(&incoming.hash))
                    else {
                        continue;
                    };
                    if same_piece(tx, &mut reader, step, i, range, &mut decoded)? {
                        shared.insert(i, range);
                        continue;
                    }
                }
                let mut pieces = tx.prepare_cached(OTHER_PIECES)?;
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
    let mut insert_beside = tx.prepare_cached(INSERT_BESIDE)?;
    // An initial export delivery can still be assigning its activity
    // time. Replacement headers can be transient until the last part.
    // Both use the accepted-cut reducer.
    let independent = !shared.is_empty()
        && touched.replaced.is_empty()
        && step.delivery.is_none_or(|delivery| delivery.ordinal != 0)
        && tx
            .scalar_optional::<i64>(OTHER_CHAIN, params![chain.input_pk, chain.chain])?
            .is_none();
    let mut met = std::collections::HashSet::new();
    for &i in &taken {
        let row = &step.output.messages[i];
        let prepared = &step.prepared.messages[i];
        let id = &ids[i];
        let found = if !repeated.contains(id) || met.insert(id.as_str()) {
            stored.remove(id).unwrap_or_default()
        } else {
            admission(
                tx,
                &[id.as_str()],
                (chain.input_pk, chain.chain),
                chain.earlier,
                touched,
            )?
            .remove(id)
            .unwrap_or_default()
        };
        let session = row.message.session.to_string();
        let own = found.of(chain.input_pk, chain.chain, statement_session(id, &session));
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
                    &own.texts(tx)?,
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
                    Some(serde_json::to_string(&keys)?),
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
                // A direct statement names its texts through its block rows.
                let keys = if alone {
                    None
                } else {
                    Some(text_keys(
                        &prepared.texts,
                        texts.as_ref().expect("resolved above"),
                    )?)
                };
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
        let held = MessageStatement {
            kept: Kept::Nowhere,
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
        // Do not move the carrier if we already owe a full reduction.
        // Equal complete versions have the same parent, packed extent
        // and texts. Only one new alternate hold is needed either way.
        if independent
            && shared.contains_key(&i)
            && found.own.is_empty()
            && let [old] = found.witnesses.as_slice()
            && ![Some(&*touched), chain.earlier]
                .into_iter()
                .flatten()
                .any(|names| names.messages.contains_key(id) || names.whole.contains(&held.session))
            && plain.names_only(&held.session, id)?
            && let Some((alternate, shown)) =
                add_repeat(tx, chain, &mut facts, old, &held, &row.message)?
        {
            put_beside(
                &mut insert_beside,
                alternate,
                held.text_keys
                    .as_deref()
                    .expect("a shared claim has its text keys"),
                Some(shown.pk),
                &mut touched.alternate_holds,
            )?;
            touched
                .repeats
                .insert(id.clone(), (shown.pk, shown.session_pk));
            touched.sessions.insert(held.session.clone());
            continue;
        }
        if held.layout.is_complete() && !found.unclaimed() {
            let change = touched.messages.entry(id.clone()).or_default();
            if change.pieces.is_some()
                || chain
                    .earlier
                    .and_then(|names| names.messages.get(id))
                    .is_some_and(|change| change.pieces.is_some())
            {
                change
                    .pieces
                    .get_or_insert_default()
                    .insert(hash, held.stored);
            }
        }
        parent_facts(
            tx,
            &mut reader,
            touched,
            &found,
            own,
            Some((&held, &row.message)),
        )?;
        match own {
            Some(own) => {
                if own.stored.group != held.stored.group {
                    touched.released_groups.insert(own.stored.group);
                }
                if own.row().is_some()
                    && let Some(keys) = &own.text_keys
                    && own.text_keys != held.text_keys
                {
                    touched
                        .released_texts
                        .extend(serde_json::from_str::<BTreeMap<usize, i64>>(keys)?.into_values());
                }
                // The changed statement waits beside the row that carries
                // the one it replaces: composition shows the message from
                // the statements that stand.
                if own.row().is_some() {
                    touched
                        .messages
                        .entry(id.clone())
                        .or_default()
                        .withdrawn
                        .push(own.key());
                } else if own.session != held.session {
                    // Other origins let a later statement change the session
                    // a chain names for this ID.
                    take_from_beside(tx, own, &mut touched.alternate_holds)?;
                }
                let keys = held.text_keys.as_deref().unwrap_or("{}");
                if let Kept::Beside(row) = own.kept
                    && own.session == held.session
                {
                    write_beside(&mut tx.prepare_cached(&REPLACE_BESIDE)?, &held, keys, row)?;
                    touched
                        .alternate_holds
                        .change(own.text_keys.as_deref().expect("alternate keys"), keys)?;
                } else {
                    let row = match own.kept {
                        Kept::Beside(row) => row,
                        _ => None,
                    };
                    put_beside(
                        &mut insert_beside,
                        &held,
                        keys,
                        row,
                        &mut touched.alternate_holds,
                    )?;
                }
                touch(own, touched);
                touch(&held, touched);
            }
            None => {
                if !alone {
                    put_beside(
                        &mut insert_beside,
                        &held,
                        held.text_keys.as_deref().unwrap_or("{}"),
                        found.shown,
                        &mut touched.alternate_holds,
                    )?;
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
                            shown_id: id,
                            shown_session: &held.session,
                            in_progress: shown.in_progress,
                            original_blocks: None,
                            stated_at: None,
                            text_keys: None,
                            statement: &held,
                        },
                    )?,
                    order,
                    blocks,
                });
                touched.sessions.insert(held.session.clone());
            }
        }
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
    for event in events {
        touched.events.entry(event).or_default();
    }
    Ok(())
}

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
        keys: &[String],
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
                &keys[claim.position],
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

    fn texts(&self, tx: &Connection) -> Result<Vec<i64>> {
        match &self.value {
            MessageCandidate::Fields(_) => text_sequence(tx, self.statement),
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
    keys: &[String],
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
            texts: &keys[i],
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
    all_keys: &[String],
) -> Result<Option<parses::StoredParse>> {
    let mut versions: Vec<_> = standing
        .iter()
        .zip(all_keys)
        .filter(|(other, _)| other.hash == hash)
        .collect();
    versions.sort_by(|a, b| {
        (&a.0.input, a.0.chain, a.0.input_pk, &a.0.id).cmp(&(
            &b.0.input,
            b.0.chain,
            b.0.input_pk,
            &b.0.id,
        ))
    });
    let versions: Vec<_> = versions
        .into_iter()
        .map(|(other, keys)| (keys.clone(), other.layout.clone(), other.stored))
        .collect();
    parses::merge_version(tx, reader, hash, versions)
}

/// One composed value with its carrying statement and independent credits.
/// References identify original evidence, irrespective of its layout.
struct ReducedMessage<'a> {
    content: &'a MessageStatement,
    text_keys: &'a str,
    groups: Vec<(FieldGroup, &'a MessageStatement)>,
    /// None when the complete body is already shown in place.
    value: Option<ParsedMessage>,
    session: String,
    order: Vec<u8>,
    in_progress: bool,
}

impl<'c> CompositionWork<'_, 'c> {
    /// A statement's value; one holding some of its version's blocks shows
    /// every block the statements of that version hold.
    fn value(
        &mut self,
        held: &MessageStatement,
        keys: &str,
        standing: &[MessageStatement],
        all_keys: &[String],
    ) -> Result<ParsedMessage> {
        self.headers.work.full_values += 1;
        let stored = parses::read_known_parse(
            self.context.tx,
            &mut self.reader,
            keys,
            &held.layout,
            &held.hash,
            held.stored,
        )?;
        let stored = if stored.selection.block_count == stored.message.blocks.len() as u64 {
            stored
        } else {
            match merge_sparse(
                self.context.tx,
                &mut self.reader,
                &held.hash,
                standing,
                all_keys,
            )? {
                Some(merged) => merged,
                None => stored,
            }
        };
        ParsedMessage::of(stored)
    }

    /// Composes the message shown as `shown` from every statement that
    /// names it, and writes its row where it differs: the chosen statement
    /// goes onto the row and the others stand beside it. Returns the
    /// sessions it is shown in.
    pub(super) fn compose_message(
        &mut self,
        shown: &str,
        withdrawn: &mut BTreeSet<StatementKey>,
        names_unchanged: bool,
    ) -> Result<Vec<String>> {
        let tx = self.context.tx;
        // The statements that stand, and the rows that carry one of the
        // message's statements or its ID.
        let mut rows = BTreeMap::<i64, ShownMessage>::new();
        let mut carrying = BTreeSet::<i64>::new();
        let mut standing = Vec::new();
        let mut departed = Vec::new();
        for stated_id in self.ids.stated_messages(shown)? {
            let found = stated(tx, &stated_id)?;
            if stated_id == shown
                && let Some(row) = found.shown
            {
                rows.insert(row.pk, row);
            }
            for held in found.statements {
                // A stated ID names this message from the sessions that
                // show it under this ID, and another from the rest.
                if self.shown_message(&held)? != shown {
                    continue;
                }
                match held.row() {
                    Some(row) => {
                        rows.insert(row.pk, row.clone());
                        carrying.insert(row.pk);
                        // A withdrawn statement is seen on its row once:
                        // what the row carries after this composition is
                        // a statement that stands.
                        let key = held.key();
                        if withdrawn.contains(&key) {
                            departed.push(key);
                        } else {
                            standing.push(held);
                        }
                    }
                    None => standing.push(held),
                }
            }
        }
        // A row under one of these IDs that carries a statement of another
        // message: the statement comes off it and its own message is
        // composed with it.
        for row in rows.values() {
            // A withdrawn statement leaves with the row instead, and is seen
            // there for the last time: a statement on a row under its key
            // later stands.
            if !carrying.contains(&row.pk)
                && let Some(other) = on_row_of(tx, &row.id)?
            {
                let key = other.key();
                if withdrawn.contains(&key) {
                    departed.push(key);
                } else {
                    put_beside(
                        &mut tx.prepare_cached(INSERT_BESIDE)?,
                        &other,
                        &other.texts(tx)?,
                        None,
                        &mut self.alternate_holds,
                    )?;
                    let message = self.shown_message(&other)?;
                    self.displaced.push(message);
                }
            }
        }
        // A statement that stood beside the row of another message (the
        // one its stated ID named before a copy's name changed hands):
        // that message is composed without it, and its session summarized
        // again from its first row.
        for held in &standing {
            if let Kept::Beside(Some(beside)) = &held.kept
                && !rows.contains_key(beside)
                && let Some((other, session_pk)) = tx
                    .prepare_cached("SELECT id, session_pk FROM message WHERE pk=?1")?
                    .query_row([beside], |row| <(String, i64)>::try_from(row))
                    .optional()?
            {
                self.displaced.push(other);
                self.context.changes.whole_session(session_pk);
            }
        }
        if standing.is_empty() && rows.is_empty() {
            return Ok(Vec::new());
        }
        self.composed += 1;
        let keys = standing
            .iter()
            .map(|held| held.texts(tx))
            .collect::<Result<Vec<_>>>()?;
        // Each input's statement from its newest chain that states the
        // message; a newer complete chain can stop stating a content-named
        // one.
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
        // One chain can state a message under two IDs or in two sessions.
        candidates.sort_by(|&a, &b| {
            (
                &standing[a].input,
                standing[a].chain,
                &standing[a].id,
                &standing[a].session,
            )
                .cmp(&(
                    &standing[b].input,
                    standing[b].chain,
                    &standing[b].id,
                    &standing[b].session,
                ))
        });
        let mut shown_row = None;
        let mut main = None;
        let mut sessions = Vec::new();
        if !candidates.is_empty() {
            let row = rows.values().find(|row| row.id == shown).cloned();
            let (from, reduced) = self.reduce_message(
                shown,
                &standing,
                &keys,
                &candidates,
                withdrawn,
                names_unchanged,
            )?;
            let (pk, session) = self.show_message(shown, reduced, row)?;
            shown_row = Some(pk);
            main = Some(from);
            sessions.push(session);
        }
        // Every other statement stands beside the message's row; one a
        // newer chain no longer holds stands beside none.
        for (i, held) in standing.iter().enumerate() {
            if main == Some(i) {
                continue;
            }
            let row = shown_row.filter(|_| !retracted[i]);
            match &held.kept {
                Kept::Beside(now) if *now == row => {}
                Kept::Beside(_) => set_beside(tx, held, row)?,
                _ => put_beside(
                    &mut tx.prepare_cached(INSERT_BESIDE)?,
                    held,
                    &keys[i],
                    row,
                    &mut self.alternate_holds,
                )?,
            }
        }
        for row in rows.values() {
            if shown_row != Some(row.pk) {
                self.remove_message(row.pk, row.session_pk, &row.id)?;
                self.written += 1;
            }
        }
        // Supporting reads may stop excluding these keys only when the
        // old rows have been replaced or removed.
        for key in departed {
            withdrawn.remove(&key);
        }
        Ok(sessions)
    }

    /// Resolve a message at the accepted statement set before changing its row.
    fn reduce_message<'a>(
        &mut self,
        id: &str,
        standing: &'a [MessageStatement],
        keys: &'a [String],
        members: &[usize],
        withdrawn: &BTreeSet<StatementKey>,
        names_unchanged: bool,
    ) -> Result<(usize, ReducedMessage<'a>)> {
        let tx = self.context.tx;
        let (main, owner, groups, mut value) = if let [only] = members {
            (
                *only,
                None,
                Vec::new(),
                Some(self.value(&standing[*only], &keys[*only], standing, keys)?),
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
                let selected = equivalent_sources(standing, keys, &facts);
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
                let value = if held.layout.is_complete() {
                    let header = self.headers.read(held.stored, || {
                        crate::encoding::read_message_fields(self.reader.bytes(tx, held.stored)?)
                    })?;
                    held.layout.check_count(header.blocks)?;
                    MessageCandidate::Fields(header)
                } else {
                    MessageCandidate::sparse(self.value(held, &keys[i], standing, keys)?)?
                };
                candidates.push(Candidate {
                    position: i,
                    statement: held,
                    value,
                    kind,
                    session: self.ids.session(&held.session)?,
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
                            keys,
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
                        let mut answer = false;
                        for held in &stated(tx, &key.0)?.statements {
                            if supports_composition(held, withdrawn)
                                && ids.borrow_mut().session(&held.session)? == *key.1
                            {
                                answer = true;
                                break;
                            }
                        }
                        resolved.insert(key, answer);
                        Ok(answer)
                    },
                    |n, main| {
                        // Two statements without text say nothing alike.
                        let texts = candidates[n].texts(tx)?;
                        Ok(!texts.is_empty() && texts == candidates[main].texts(tx)?)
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
                            withdrawn,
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
            // Field selection and provenance are final. If both statements
            // show this exact complete piece with the same text keys, no
            // body, block or call can change. A name change can rewrite
            // parent and call IDs even when the packed bytes stay the same.
            let retained = names_unchanged
                && owner.is_none()
                && groups.is_empty()
                && chosen.layout.is_complete()
                && chosen.session == content.session
                && chosen.id == id
                && chosen.row().is_none_or(|row| row.id == id)
                && standing.iter().enumerate().any(|(n, old)| {
                    old.row().is_some_and(|row| {
                        // A catalog change can precede the next summary
                        // pass. Equal source bytes do not prove equal cost.
                        row.direct
                            && row.id == id
                            && row.cost_nusd
                                == message_cost(self.context.catalog, &composed.message)
                    }) && old.session == chosen.session
                        && old.stored == chosen.stored
                        && old.hash == chosen.hash
                        && old.blocks_hash == chosen.blocks_hash
                        && old.layout == chosen.layout
                        && keys[n] == keys[main]
                });
            let value = if retained {
                None
            } else {
                let mut value = match content.value {
                    MessageCandidate::Fields(..) => {
                        self.value(chosen, &keys[main], standing, keys)?
                    }
                    MessageCandidate::Sparse { value, .. } => *value,
                };
                composed.message.blocks = std::mem::take(&mut value.message.blocks);
                value.message = composed.message;
                Some(value)
            };
            (main, Some(owner.unwrap_or(content.session)), groups, value)
        };
        let content = &standing[main];
        let session = match owner {
            Some(owner) => owner,
            None => self.ids.session(&content.session)?,
        };
        if let Some(value) = &mut value {
            value.message.id = MessageId::parse(id).map_err(StoreError::invalid)?;
            value.message.session = SessionId::parse(&session).map_err(StoreError::invalid)?;
            if let Some(parent) = &value.message.parent {
                let renamed = self.ids.named_in(&session, &parent.to_string())?;
                value.message.parent =
                    Some(MessageId::parse(&renamed).map_err(StoreError::invalid)?);
            }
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
        Ok((
            main,
            ReducedMessage {
                content,
                text_keys: &keys[main],
                groups,
                value,
                session,
                order,
                in_progress,
            },
        ))
    }

    /// Put a completed reduction on the row and save its field provenance.
    fn show_message(
        &mut self,
        id: &str,
        reduced: ReducedMessage<'_>,
        row: Option<ShownMessage>,
    ) -> Result<(i64, String)> {
        let tx = self.context.tx;
        let ReducedMessage {
            content: held,
            text_keys,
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
            shown_id: id,
            shown_session: &session,
            in_progress,
            original_blocks: value.as_ref().and_then(|v| {
                (v.selection.block_count != v.pieces.len() as u64)
                    .then_some(v.selection.block_count)
            }),
            stated_at: groups
                .iter()
                .any(|(group, _)| *group == FieldGroup::Time)
                .then_some(held.at),
            text_keys: (!held.layout.is_complete()).then_some(text_keys),
            statement: held,
        };
        let moving = matches!(held.kept, Kept::Beside(_));
        if moving {
            take_from_beside(tx, held, &mut self.alternate_holds)?;
        }
        let Some(value) = value else {
            let pk = row.expect("retained message has a carrier").pk;
            self.context.changes.message(tx, pk)?;
            if moving {
                self.update_message(&UPDATE_PLACEMENT, pk, &placement_columns(&place)?)?;
            } else {
                tx.prepare_cached(
                    "UPDATE message SET session_order=?2,in_progress=?3
                     WHERE pk=?1 AND (session_order IS NOT ?2 OR in_progress IS NOT ?3)",
                )?
                .execute(params![pk, order, in_progress])?;
            }
            self.compose_dependents(pk, id, session_pk)?;
            return Ok((pk, session));
        };
        let mut routes: Vec<_> = groups
            .iter()
            .map(|(group, source)| (group.as_str().to_owned(), source.key()))
            .collect();
        routes.sort();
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
        )?;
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
        let mut stored_routes = Vec::new();
        let (pk, rows_kept) = match row {
            Some(row) => {
                let pk = row.pk;
                let before = self.stored_message_columns(pk)?;
                stored_routes = tx
                    .prepare_cached(
                        "SELECT field_group,input_pk,chain,message_id,session_id FROM message_route
                         WHERE message_pk=?1 ORDER BY field_group",
                    )?
                    .query_map([pk], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            StatementKey {
                                input_pk: row.get(1)?,
                                chain: row.get(2)?,
                                id: row.get(3)?,
                                stated_session: row.get(4)?,
                            },
                        ))
                    })?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                self.context.changes.message(tx, pk)?;
                if before[..CONTENT_COLUMNS] == new_row[..CONTENT_COLUMNS]
                    && self.shows_blocks(pk, &blocks)?
                {
                    // The block and call rows stay. The same blocks
                    // may be stored elsewhere (another statement of the
                    // content): they name it there.
                    self.move_blocks(pk, &value.pieces)?;
                    if before[CONTENT_COLUMNS..] != new_row[CONTENT_COLUMNS..] {
                        self.update_message(&UPDATE_PLACEMENT, pk, &new_row[CONTENT_COLUMNS..])?;
                    }
                    (pk, true)
                } else {
                    self.clear_blocks(pk)?;
                    self.update_message(&UPDATE_MESSAGE, pk, &new_row)?;
                    if row.session_pk != session_pk {
                        self.context.changes.session(row.session_pk);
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
                    (pk, false)
                }
            }
            None => {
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
                (pk, false)
            }
        };
        self.compose_dependents(pk, id, session_pk)?;
        // Two claims in a joint export can exchange field credit without
        // changing any displayed value or block.
        let credits_changed = stored_routes != routes;
        if credits_changed {
            if !stored_routes.is_empty() {
                tx.prepare_cached("DELETE FROM message_route WHERE message_pk=?1")?
                    .execute([pk])?;
            }
            for (group, source) in &routes {
                tx.prepare_cached(
                    "INSERT INTO message_route(message_pk,field_group,input_pk,chain,message_id,session_id)
                     VALUES (?1,?2,?3,?4,?5,?6)",
                )?
                .execute(params![pk, group, source.input_pk, source.chain, source.id, source.stated_session])?;
            }
        }
        if !rows_kept || credits_changed {
            self.written += 1;
        }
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

    /// Whether a message's block rows are `blocks` in all but where their
    /// content lies: the same blocks of the source's message in the same
    /// places, naming the same texts and calls. Equal content columns do
    /// not say so: statements that each hold some blocks of one version
    /// can hold others with the same words, and a call ID follows the
    /// names its session has.
    fn shows_blocks(&self, message_pk: i64, blocks: &[NewBlock]) -> Result<bool> {
        let stored = self
            .tx()
            .prepare_cached(
                "SELECT position,kind,text_id,call_id,source_position FROM block
                 WHERE message_pk=?1 ORDER BY position",
            )?
            .query_map([message_pk], |r| {
                <(i64, String, Option<i64>, Option<String>, Option<String>)>::try_from(r)
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(stored.len() == blocks.len()
            && stored.iter().zip(blocks).enumerate().all(
                |(idx, ((position, kind, text_id, call_id, source_position), block))| {
                    *position == idx as i64
                        && kind == block.facts.kind
                        && *text_id == block.text_id
                        && *call_id == block.facts.call_id
                        && *source_position == block.source_position
                },
            ))
    }

    /// Points a message's blocks at the pieces given, where they differ.
    fn move_blocks(&self, message_pk: i64, pieces: &[crate::content::ContentPiece]) -> Result<()> {
        let stored = self
            .tx()
            .prepare_cached(
                "SELECT position,content_group,content_start,content_length,data_length FROM block
                 WHERE message_pk=?1 ORDER BY position",
            )?
            .query_map([message_pk], |r| {
                Ok((r.get::<_, i64>(0)?, crate::content::ContentPiece::of(r, 1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (idx, before) in stored {
            let piece = usize::try_from(idx)
                .ok()
                .and_then(|idx| pieces.get(idx))
                .ok_or_else(|| StoreError::Invalid("a shown block has no piece".into()))?;
            if *piece != before {
                self.tx()
                    .prepare_cached(
                        "UPDATE block SET content_group=?3,content_start=?4,content_length=?5,data_length=?6
                         WHERE message_pk=?1 AND position=?2",
                    )?
                    .execute(params![
                        message_pk,
                        idx,
                        piece.group,
                        piece.start,
                        piece.length,
                        piece.data_length
                    ])?;
            }
        }
        Ok(())
    }
}
