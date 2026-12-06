//! A chain's parse in the parse tables (schema/index.sql, parses):
//! writing the rows a parse step states, and deleting a parse. Every row
//! carries its input and chain and holds what the chain's records say about
//! one thing, so writing or deleting a parse touches no other parse.
//! What a step changed is collected in [`ChangedNames`]; the session rows of those
//! things are computed afterwards from the parses present
//! ([`super::shown`]).
use super::*;
use polylogue_model::{FinishState, IdKind, Route};
use rusqlite::types::Value;
use std::collections::{BTreeMap, BTreeSet};

/// The things whose parses a transaction changed, by the names their
/// parses give them.
#[derive(Debug, Default)]
pub(crate) struct ChangedNames {
    /// Sessions whose parses changed, as stated.
    pub sessions: BTreeSet<String>,
    /// Sessions to compose whole because the replacement did not compare
    /// its events, or because a copy's name may now name another session.
    pub whole: BTreeSet<String>,
    /// Messages by (stated session, stated message ID), with a stored piece
    /// to visit in content order when the change wrote one.
    pub messages: BTreeMap<(String, String), ChangedMessage>,
    /// Events, as (stated session, stated event ID).
    pub events: BTreeSet<(Option<String>, String)>,
    /// Link statements, as stated.
    pub links: BTreeSet<Vec<u8>>,
    pub documents: BTreeSet<String>,
    /// Calls whose background outcomes changed: (stated session, call ID).
    pub calls: BTreeSet<(String, String)>,
    /// Text rows a deleted parse row held; those no parse holds any
    /// more leave before the commit.
    pub released_texts: BTreeSet<i64>,
    /// Content groups a deleted or replaced parse row named; those nothing
    /// names any more leave before the commit, once the session rows name the
    /// parses present.
    pub released_groups: BTreeSet<i64>,
    /// Messages inserted as their parts' plans composed them
    /// ([`super::session_rows::FreshPart`]); they are not among `messages`.
    pub planned: u64,
    /// A stored row read by capture diagnostics was inserted, changed or removed.
    pub capture_counts_changed: bool,
    pub planning: Planning,
}

#[derive(Debug, Default)]
pub(crate) struct ChangedMessage {
    pub place: Option<(i64, i64)>,
    pub previous: Option<([u8; 32], crate::content::ContentRange)>,
}

impl ChangedNames {
    fn wrote_message(
        &mut self,
        session: String,
        id: String,
        content: crate::content::ContentRange,
    ) {
        let place = &mut self.messages.entry((session, id)).or_default().place;
        let written = (content.group, content.start);
        *place = Some(place.map_or(written, |before| before.min(written)));
    }
}

/// What a transaction takes plans with ([`super::plan`]).
#[derive(Debug, Default)]
pub(crate) struct Planning {
    /// The names written since the plans in flight were read. `None`
    /// writes every row by composing from the parses present (a recompute,
    /// which states nothing new).
    pub recent: Option<std::sync::Arc<super::plan::RecentWrites>>,
    /// The names this transaction has written so far.
    pub tx: super::plan::TxWrites,
    /// The transaction's commit number.
    pub counter: i64,
}

impl Planning {
    /// The plan `step`'s rows are written from: the one its worker made
    /// when nothing it read was written since, else one made here, on the
    /// writer's transaction, before the step's rows go in.
    fn plan_for(
        &mut self,
        tx: &Connection,
        chain: &Chain<'_>,
        batch: &Batch,
        step: &ParsePart,
        replaced: Option<&BTreeMap<(String, String), ChangedMessage>>,
    ) -> Result<Option<std::sync::Arc<super::PartPlan>>> {
        let names = super::plan::PartNames::of(step);
        let written_to = (chain.input, chain.chain);
        let plan = match &self.recent {
            // A test arms this point to compose every message from the
            // parses present, as a message several inputs state is.
            Some(_) if crate::fault::check("write.unplanned", chain.input).is_err() => None,
            Some(recent) => match &step.planned {
                Some(plan)
                    if replaced.is_none()
                        && plan.route == batch.input.route
                        && plan.chain.is_none_or(|planned| planned == chain.chain)
                        && recent.current(plan, &names, &self.tx, written_to) =>
                {
                    super::record::plan(true);
                    Some(std::sync::Arc::clone(plan))
                }
                _ => {
                    let made = super::plan::plan(
                        tx,
                        &super::plan::PlanRead::of(tx)?,
                        &batch.input,
                        Some(chain.chain),
                        step,
                        replaced,
                    )?;
                    if made.is_some() {
                        super::record::plan(false);
                    }
                    made.map(std::sync::Arc::new)
                }
            },
            None => None,
        };
        self.tx.record(names.written(step));
        if chain.chains_change {
            self.tx.chain_changed(chain.input, chain.chain);
        }
        Ok(plan)
    }
}

/// The chain a step's rows belong to and what they are written with.
pub(crate) struct Chain<'a> {
    pub input_pk: i64,
    pub input: &'a str,
    pub route: Route,
    pub chain: i64,
    /// The record commit the rows were read at, kept with each row.
    pub committed: Option<i64>,
    /// The transaction's change summary: relations named by copied-prefix
    /// facts are recorded before they change.
    pub changes: &'a crate::change_summary::ChangeSummary,
    /// The chain gains or loses its parse with this step, which decides
    /// which content-named messages of the input's older chains are held.
    pub holds_changed: bool,
    /// The chain gains or loses its parse state with this step: the
    /// input's set of parsed chains, which a plan of any of its parts
    /// read, changes.
    pub chains_change: bool,
    pub comparing_replacement: bool,
}

/// The coordinates of a link as its chain states them: its natural key.
pub(crate) fn link_statement(link: &Link) -> Result<Vec<u8>> {
    link.validate().map_err(|e| StoreError::Invalid(e.into()))?;
    Ok(serde_json::to_vec(&(
        link.parent.to_string(),
        link.child.to_string(),
        link.kind.as_str(),
        link.reason.map(|reason| reason.as_str()),
        link.branch_point.as_ref().map(ToString::to_string),
        link.call_id.as_deref(),
    ))?)
}

/// An event's ID: its content ID when it names a session; otherwise an ID
/// of its input record, since an event about its input is that record's.
pub(crate) fn event_id(
    input: &str,
    chain: i64,
    event: &Event,
    content_id: &str,
    occurrence: u64,
) -> Result<String> {
    if event.session.is_some() {
        return Ok(content_id.to_owned());
    }
    let (start, end) = event
        .range
        .filter(|(start, end)| start < end)
        .ok_or_else(|| {
            StoreError::Invalid("an event about its input has no record range".into())
        })?;
    if input.is_empty() || event.after.is_some() {
        return Err(StoreError::Invalid(
            "an input event needs its input identity and cannot follow a message".into(),
        ));
    }
    let mut hash = blake3::Hasher::new_derive_key("polylogue input event v1");
    hash.update(&(input.len() as u64).to_le_bytes());
    hash.update(input.as_bytes());
    hash.update(&chain.to_le_bytes());
    hash.update(&start.to_le_bytes());
    hash.update(&end.to_le_bytes());
    hash.update(&occurrence.to_le_bytes());
    hash.update(content_id.as_bytes());
    Ok(hash.finalize().to_hex().to_string())
}

fn position(value: u64) -> Result<i64> {
    i64::try_from(value)
        .map_err(|_| StoreError::Invalid("a source position exceeds SQLite's integer range".into()))
}

/// The parse tables, and the per-chain tables that are part of a parse.
const READING_TABLES: &[&str] = &[
    "session_parse",
    "session_alias",
    "message_parse",
    "message_alias",
    "event_parse",
    "link_parse",
    "document_parse",
    "background_outcome",
    "message_hook_field",
    "shared_prefix_message",
    "shared_prefix",
    "parse_unused",
    "complete_export",
    "repository",
];

/// Deletes a chain's parse: its rows in every parse table. What they
/// stated is recorded in `touched` so the session rows are computed again, and
/// the texts they held are released.
pub(crate) fn delete(
    tx: &Connection,
    changes: &crate::change_summary::ChangeSummary,
    input_pk: i64,
    chain: i64,
    compare_events: bool,
    touched: &mut ChangedNames,
) -> Result<()> {
    let key = params![input_pk, chain];
    let strings = |sql: &str| -> Result<Vec<String>> {
        Ok(tx
            .prepare_cached(sql)?
            .query_map(key, |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    };
    for session in strings(
        "SELECT session_id FROM session_parse WHERE input_pk=?1 AND chain=?2
         UNION SELECT session_id FROM message_parse WHERE input_pk=?1 AND chain=?2",
    )? {
        if compare_events
            && !tx.exists(
                "SELECT EXISTS(SELECT 1 FROM session_alias WHERE alias=?1 AND session_id<>?1)
                 OR EXISTS(SELECT 1 FROM session_alias WHERE session_id=?1 AND alias<>?1)",
                [&session],
            )?
        {
            // Old and new records give the affected IDs. A copy whose
            // name changed still needs the whole session below.
            touched.planning.tx.sessions.insert(session.clone());
            touched.sessions.insert(session);
        } else {
            touched.whole.insert(session);
        }
    }
    for alias in strings("SELECT alias FROM session_alias WHERE input_pk=?1 AND chain=?2")? {
        touch_copy(tx, &alias, touched)?;
    }
    for row in tx
        .prepare_cached(
            "SELECT session_id,message_id,hash,content_group,content_start,content_length
             FROM message_parse WHERE input_pk=?1 AND chain=?2",
        )?
        .query_map(key, |row| {
            let key = (row.get::<_, String>(0)?, row.get::<_, String>(1)?);
            let previous = if compare_events {
                Some((
                    row.get(2)?,
                    crate::content::ContentRange {
                        group: row.get(3)?,
                        start: row.get(4)?,
                        length: row.get(5)?,
                    },
                ))
            } else {
                None
            };
            Ok((key, previous))
        })?
    {
        let (key, previous) = row?;
        touched.messages.entry(key).or_default().previous = previous;
    }
    if !compare_events {
        for row in tx
            .prepare_cached(
                "SELECT session_id,event_id FROM event_parse WHERE input_pk=?1 AND chain=?2",
            )?
            .query_map(key, |row| <(Option<String>, String)>::try_from(row))?
        {
            let (session, id) = row?;
            touched.whole.extend(session.iter().cloned());
            touched.events.insert((session, id));
        }
    }
    for row in tx
        .prepare_cached("SELECT statement FROM link_parse WHERE input_pk=?1 AND chain=?2")?
        .query_map(key, |row| row.get::<_, Vec<u8>>(0))?
    {
        touched.links.insert(row?);
    }
    touched.documents.extend(strings(
        "SELECT document_id FROM document_parse WHERE input_pk=?1 AND chain=?2",
    )?);
    for row in tx
        .prepare_cached(
            "SELECT session_id,call_id FROM background_outcome WHERE input_pk=?1 AND chain=?2",
        )?
        .query_map(key, |row| <(String, String)>::try_from(row))?
    {
        touched.calls.insert(row?);
    }
    for id in tx
        .prepare_cached(
            "SELECT k.value FROM message_parse p CROSS JOIN json_each(p.text_keys) k
             WHERE p.input_pk=?1 AND p.chain=?2
             UNION SELECT k.value FROM document_parse p CROSS JOIN json_each(p.text_keys) k
             WHERE p.input_pk=?1 AND p.chain=?2",
        )?
        .query_map(key, |row| row.get::<_, i64>(0))?
    {
        touched.released_texts.insert(id?);
    }
    for group in tx
        .prepare_cached(
            "SELECT content_group FROM message_parse WHERE input_pk=?1 AND chain=?2
             UNION SELECT content_group FROM event_parse WHERE input_pk=?1 AND chain=?2",
        )?
        .query_map(key, |row| row.get::<_, i64>(0))?
    {
        touched.released_groups.insert(group?);
    }
    // Copied-prefix facts name both sessions; either may read differently.
    for session in strings(
        "SELECT parent_id FROM shared_prefix WHERE input_pk=?1 AND chain=?2
         UNION SELECT child_id FROM shared_prefix WHERE input_pk=?1 AND chain=?2",
    )? {
        touched.sessions.insert(session);
    }
    for child in strings("SELECT child_id FROM shared_prefix WHERE input_pk=?1 AND chain=?2")? {
        changes.link_child(tx, &child)?;
    }
    crate::writer::fragment::retract(tx, input_pk, chain)?;
    if !touched.capture_counts_changed {
        // Skipped counts and other kinds outside capture diagnostics are
        // still deleted below, but do not change the report's evidence.
        touched.capture_counts_changed = tx
            .prepare_cached(concat!(
                "SELECT EXISTS(SELECT 1 FROM parse_unused WHERE input_pk=?1 AND chain=?2 AND ",
                crate::read::capture_count_item!(),
                ")"
            ))?
            .query_row(key, |row| row.get(0))?;
    }
    for table in READING_TABLES {
        tx.prepare_cached(&format!(
            "DELETE FROM {table} WHERE input_pk=?1 AND chain=?2"
        ))?
        .execute(key)?;
    }
    Ok(())
}

/// The event parses before a chain is replaced. Compare them with the
/// final parses so intermediate statements of the same event cannot
/// invalidate its shown row or summaries.
pub(crate) struct ReplacedEvents {
    format: Option<String>,
    events: BTreeMap<String, EventFacts>,
}

#[derive(PartialEq)]
struct EventFacts {
    session: Option<String>,
    after: Option<String>,
    route: String,
    position: i64,
    start: Option<i64>,
    length: Option<i64>,
    hash: Vec<u8>,
    imported: String,
    content: crate::content::ContentPiece,
}

impl ReplacedEvents {
    pub(crate) fn load(tx: &Connection, input: &str, chain: i64) -> Result<Self> {
        let Some((input_pk, format)) = tx
            .prepare_cached("SELECT pk,origin FROM input_key WHERE id=?1")?
            .query_row([input], |row| <(i64, String)>::try_from(row))
            .optional()?
        else {
            return Ok(Self {
                format: None,
                events: BTreeMap::new(),
            });
        };
        Ok(Self {
            format: Some(format),
            events: event_facts(tx, input_pk, chain)?,
        })
    }

    pub(crate) fn finish(
        mut self,
        tx: &Connection,
        input: &InputKey,
        chain: i64,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        let input_pk: i64 = tx.scalar("SELECT pk FROM input_key WHERE id=?1", [&input.id])?;
        let same_format = self.format.as_deref() == Some(input.format.as_str());
        let mut reader = crate::content::Reader::default();
        let mut identities = super::identity::Identities::new(tx);
        // This replacement's other facts still use their normal composition.
        touched.events.clear();
        for (id, mut after) in event_facts(tx, input_pk, chain)? {
            if let Some(before) = self.events.remove(&id) {
                if before.content != after.content
                    && same_piece_bytes(tx, &mut reader, before.content, after.content)?
                {
                    // Keep the piece the shown row already names even when
                    // the new parse packed the same event in another group.
                    tx.prepare_cached(
                        "UPDATE event_parse SET content_group=?4,content_start=?5
                         WHERE input_pk=?1 AND chain=?2 AND event_id=?3",
                    )?
                    .execute(params![
                        input_pk,
                        chain,
                        id,
                        before.content.group,
                        before.content.start
                    ])?;
                    touched.released_groups.insert(after.content.group);
                    after.content = before.content;
                }
                if same_format && before == after {
                    continue;
                }
                touch_event(tx, &mut reader, &mut identities, &id, &before, touched)?;
            }
            touch_event(tx, &mut reader, &mut identities, &id, &after, touched)?;
        }
        for (id, before) in self.events {
            touch_event(tx, &mut reader, &mut identities, &id, &before, touched)?;
        }
        Ok(())
    }
}

fn event_facts(tx: &Connection, input_pk: i64, chain: i64) -> Result<BTreeMap<String, EventFacts>> {
    Ok(tx
        .prepare_cached(
            "SELECT event_id,session_id,after_message_id,route,position,source_start,source_length,hash,imported_sources,
                 content_group,content_start,content_length,data_length
             FROM event_parse WHERE input_pk=?1 AND chain=?2",
        )?
        .query_map(params![input_pk, chain], |row| {
            Ok((
                row.get(0)?,
                EventFacts {
                    session: row.get(1)?,
                    after: row.get(2)?,
                    route: row.get(3)?,
                    position: row.get(4)?,
                    start: row.get(5)?,
                    length: row.get(6)?,
                    hash: row.get(7)?,
                    imported: row.get(8)?,
                    content: crate::content::ContentPiece::of(row, 9)?,
                },
            ))
        })?
        .collect::<rusqlite::Result<_>>()?)
}

/// Whether two stored pieces hold the same bytes, data included.
pub(crate) fn same_piece_bytes(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    before: crate::content::ContentPiece,
    after: crate::content::ContentPiece,
) -> Result<bool> {
    if (before.length, before.data_length) != (after.length, after.data_length) {
        return Ok(false);
    }
    let whole = |piece: crate::content::ContentPiece| crate::content::ContentRange {
        group: piece.group,
        start: piece.start,
        length: piece.length + piece.data_length.unwrap_or(0),
    };
    let before = reader.bytes(tx, whole(before))?.to_vec();
    Ok(before == reader.bytes(tx, whole(after))?)
}

fn touch_event(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    identities: &mut super::identity::Identities<'_>,
    id: &str,
    facts: &EventFacts,
    touched: &mut ChangedNames,
) -> Result<()> {
    touched
        .events
        .insert((facts.session.clone(), id.to_owned()));
    if let Some(session) = &facts.session {
        let composed_session = identities.session(session)?;
        let renamed = composed_session != *session
            || match &facts.after {
                Some(after) => identities.message(after)? != *after,
                None => false,
            };
        if renamed {
            // An old shown ID still needs composing after its parse leaves.
            let event = read_event(tx, reader, facts.content)?;
            let (_, shown_id) = identities.event(&event, id)?;
            touched
                .events
                .insert((Some(composed_session.clone()), shown_id));
        }
        if renamed || !identities.copies(&composed_session)?.is_empty() {
            // Different stated IDs can name one shown event through copies.
            touched.whole.insert(composed_session);
        }
    }
    Ok(())
}

/// A copy's name gained or lost a recording session: the copy and every
/// session recording the name may now read differently.
fn touch_copy(tx: &Connection, alias: &str, touched: &mut ChangedNames) -> Result<()> {
    touched.whole.insert(alias.to_owned());
    for session in tx
        .prepare_cached("SELECT DISTINCT session_id FROM session_alias WHERE alias=?1")?
        .query_map([alias], |row| row.get::<_, String>(0))?
    {
        touched.whole.insert(session?);
    }
    Ok(())
}

/// One stored parse of a message, as far as a step continuing the chain
/// needs it.
struct StoredMessageParse {
    start: i64,
    hash: Vec<u8>,
    layout: crate::encoding::ParseLayout,
    group: i64,
    text_keys: String,
}

/// Writes the rows one parse step states into its chain's parse.
pub(crate) fn write(
    tx: &Connection,
    chain: &Chain<'_>,
    batch: &Batch,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    let key = params![chain.input_pk, chain.chain];
    let replaced = chain.comparing_replacement.then_some(&touched.messages);
    let plan = touched
        .planning
        .plan_for(tx, chain, batch, step, replaced)?;
    let mut groups = crate::content::StoredGroupRows::new(&step.prepared.content);
    if let Some(plan) = &plan {
        groups.use_repacked(&plan.repacked);
    }
    write_sessions(tx, chain, step, touched)?;
    let placed = write_messages(tx, chain, step, &mut groups, plan.clone(), touched)?;
    write_documents(tx, chain, step, touched)?;
    write_events(
        tx,
        chain,
        step,
        &mut groups,
        plan.as_deref(),
        &placed,
        touched,
    )?;
    for alias in &step.output.aliases {
        tx.prepare_cached(
            "INSERT INTO message_alias(input_pk,chain,name,target,source_start,source_length) VALUES (?1,?2,?3,?4,?5,?6-?5)
             ON CONFLICT(input_pk,chain,name) DO UPDATE SET target=excluded.target,source_start=excluded.source_start,source_length=excluded.source_length",
        )?
        .execute(params![
            chain.input_pk,
            chain.chain,
            alias.name.to_string(),
            alias.target.as_ref().map(ToString::to_string),
            position(alias.offset)?,
            position(alias.end)?
        ])?;
    }
    write_links(tx, chain, step, touched)?;
    for prefix in &step.output.prefix_copies {
        write_prefix_copy(
            tx,
            chain,
            &prefix.parent.to_string(),
            &prefix.child.to_string(),
            prefix.explicit_members,
            touched,
        )?;
    }
    for member in &step.output.prefix_members {
        let (parent, child) = (member.parent.to_string(), member.child.to_string());
        let source = member
            .source
            .clone()
            .unwrap_or_else(|| polylogue_model::PrefixSource {
                input: chain.input.to_owned(),
                chain: chain.chain,
                parse_version: step.parse_version.clone(),
            });
        tx.prepare_cached("INSERT INTO shared_prefix_message(input_pk,chain,parent_id,child_id,message_id,source_input,source_chain,source_version,position,record_position,commit_number) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11) ON CONFLICT DO UPDATE SET commit_number=coalesce(max(shared_prefix_message.commit_number,excluded.commit_number),shared_prefix_message.commit_number,excluded.commit_number)")?
            .execute(params![chain.input_pk,chain.chain,parent,child,member.message.to_string(),source.input,source.chain,source.parse_version,member.position[0].to_string(),member.position[1].to_string(),chain.committed])?;
        write_prefix_copy(tx, chain, &parent, &child, true, touched)?;
    }
    if batch
        .input
        .route
        .lists_every_conversation(&batch.input.format)
    {
        let mut latest = HashMap::<&str, i64>::new();
        for row in &step.output.messages {
            if let Some(at) = row.message.at.map(Timestamp::unix_ms) {
                let origin = latest
                    .entry(row.message.session.origin().as_str())
                    .or_insert(at);
                *origin = (*origin).max(at);
            }
        }
        for (origin, at) in latest {
            tx.prepare_cached(
                "INSERT INTO complete_export(input_pk,chain,origin,latest_at) VALUES (?1,?2,?3,?4)
                 ON CONFLICT(input_pk,chain,origin) DO UPDATE SET latest_at=max(latest_at,excluded.latest_at)",
            )?
            .execute(params![chain.input_pk, chain.chain, origin, at])?;
        }
    }
    for lookup in &step.output.repo_lookups {
        crate::repo_lookup::upsert_lookup(tx, lookup, chain.input_pk, chain.chain)?;
    }
    write_background_outcomes(tx, chain, step, touched)?;
    step.prepared
        .fragments
        .apply(tx, chain.input_pk, chain.chain, step.parsed_upto, |_| {
            Ok(chain.committed)
        })?;
    if chain.holds_changed {
        // Once a more recent chain is parsed, another chain's content-named
        // messages that it no longer holds are gone (`current_message_parse`).
        // Chain numbers do not order chains by recency, so every other chain
        // of the input is composed again.
        for row in tx
            .prepare_cached(
                "SELECT session_id,message_id FROM message_parse
                 WHERE input_pk=?1 AND chain<>?2 AND id_kind='content'",
            )?
            .query_map(key, |row| <(String, String)>::try_from(row))?
        {
            touched.messages.entry(row?).or_default();
        }
    }
    Ok(())
}

fn write_background_outcomes(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut named = step
        .output
        .background
        .iter()
        .enumerate()
        .filter_map(|(n, update)| update.call_id.as_deref().map(|id| (n, update, id)))
        .peekable();
    if named.peek().is_none() {
        return Ok(());
    }
    let mut last: i64 = tx.scalar(
        "SELECT coalesce(max(position),-1) FROM background_outcome WHERE input_pk=?1 AND chain=?2",
        params![chain.input_pk, chain.chain],
    )?;
    let mut insert = tx.prepare_cached(
        "INSERT INTO background_outcome(input_pk,chain,session_id,call_id,position,body) VALUES (?1,?2,?3,?4,?5,?6)
         ON CONFLICT(input_pk,chain,session_id,call_id) DO UPDATE SET position=excluded.position,body=excluded.body",
    )?;
    for (n, update, call_id) in named {
        // Replacing a previous outcome also puts this row last in its chain.
        last = last
            .checked_add(1 + n as i64)
            .ok_or_else(|| StoreError::internal("background outcome position overflow"))?;
        let session = update.session.to_string();
        insert.execute(params![
            chain.input_pk,
            chain.chain,
            session,
            call_id,
            last,
            serde_json::to_string(update)?
        ])?;
        touched.calls.insert((session, call_id.to_owned()));
    }
    Ok(())
}

fn write_prefix_copy(
    tx: &Connection,
    chain: &Chain<'_>,
    parent: &str,
    child: &str,
    explicit_members: bool,
    touched: &mut ChangedNames,
) -> Result<()> {
    chain.changes.link_child(tx, child)?;
    tx.prepare_cached(
        "INSERT INTO shared_prefix(input_pk,chain,parent_id,child_id,commit_number,explicit_members) VALUES (?1,?2,?3,?4,?5,?6)
         ON CONFLICT DO UPDATE SET explicit_members=max(explicit_members,excluded.explicit_members),
         commit_number=coalesce(max(shared_prefix.commit_number,excluded.commit_number),shared_prefix.commit_number,excluded.commit_number)",
    )?
    .execute(params![chain.input_pk, chain.chain, parent, child, chain.committed, explicit_members])?;
    touched.sessions.insert(parent.to_owned());
    touched.sessions.insert(child.to_owned());
    Ok(())
}

fn write_sessions(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    for session in &step.output.sessions {
        let id = session.id.to_string();
        let stored: Option<String> = tx.scalar_optional(
            "SELECT session_json FROM session_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            params![chain.input_pk, chain.chain, id],
        )?;
        let stored: Option<Session> = stored
            .map(|facts| serde_json::from_str(&facts))
            .transpose()?;
        let mut merged = stored.clone().unwrap_or_else(|| session.clone());
        merged.merge(session);
        tx.prepare_cached(
            "INSERT INTO session_parse(input_pk,chain,session_id,session_json,commit_number) VALUES (?1,?2,?3,?4,?5)
             ON CONFLICT(input_pk,chain,session_id) DO UPDATE SET session_json=excluded.session_json,
             commit_number=coalesce(max(session_parse.commit_number,excluded.commit_number),session_parse.commit_number,excluded.commit_number)",
        )?
        .execute(params![chain.input_pk, chain.chain, id, serde_json::to_string(&merged)?, chain.committed])?;
        let before: BTreeSet<String> = stored
            .iter()
            .flat_map(|s| s.aliases.iter().map(ToString::to_string))
            .collect();
        let after: BTreeSet<String> = merged.aliases.iter().map(ToString::to_string).collect();
        if before != after {
            tx.prepare_cached(
                "DELETE FROM session_alias WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            )?
            .execute(params![chain.input_pk, chain.chain, id])?;
            for alias in &after {
                tx.prepare_cached(
                    "INSERT INTO session_alias(input_pk,chain,session_id,alias) VALUES (?1,?2,?3,?4)",
                )?
                .execute(params![chain.input_pk, chain.chain, id, alias])?;
            }
            for alias in before.symmetric_difference(&after) {
                touch_copy(tx, alias, touched)?;
            }
        }
        // The session's kind decides whether its messages' parses come from
        // a main session and whether it was explicitly recorded.
        if stored
            .as_ref()
            .is_some_and(|stored| stored.kind != merged.kind)
        {
            for row in tx
                .prepare_cached(
                    "SELECT message_id FROM message_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
                )?
                .query_map(params![chain.input_pk, chain.chain, id], |row| row.get::<_, String>(0))?
            {
                touched.messages.entry((id.clone(), row?)).or_default();
            }
        }
        touched.sessions.insert(id);
    }
    Ok(())
}

/// Resolves the body's text keys in local block order. Positions with no
/// separate text need no entry.
fn resolve_text_keys(
    tx: &Connection,
    texts: &[Option<[u8; 32]>],
    packed: &crate::text_rows::PreparedTexts,
    resolved: Option<&std::collections::HashMap<[u8; 32], i64>>,
) -> Result<String> {
    let mut keys = BTreeMap::new();
    for (idx, hash) in texts.iter().enumerate() {
        let Some(hash) = hash else { continue };
        let key = match resolved {
            Some(resolved) => resolved[hash],
            None => crate::text_rows::resolve(tx, hash, packed.get(hash))?,
        };
        keys.insert(idx, key);
    }
    Ok(serde_json::to_string(&keys)?)
}

fn release_text_keys(touched: &mut ChangedNames, keys: &str) -> Result<()> {
    touched
        .released_texts
        .extend(serde_json::from_str::<BTreeMap<usize, i64>>(keys)?.into_values());
    Ok(())
}

/// Rows one multi-row `INSERT` writes at most: enough to amortize the
/// statement over a batch (layout/WRITE-PATH.md 2.3, about 100 rows per
/// statement), well under SQLite's 32,766 bound on parameters for the
/// widest row written this way.
pub(crate) const ROWS_PER_INSERT: usize = 100;

/// Inserts `rows` with `head` (`INSERT INTO t(c1,...)`), a statement per
/// [`ROWS_PER_INSERT`] rows of `width` values each.
pub(crate) fn insert_rows<T: rusqlite::ToSql>(
    tx: &Connection,
    head: &str,
    width: usize,
    rows: &[impl AsRef<[T]>],
) -> Result<()> {
    for chunk in rows.chunks(ROWS_PER_INSERT) {
        let row = format!("({})", vec!["?"; width].join(","));
        let sql = format!(
            "{head} VALUES {}",
            vec![row.as_str(); chunk.len()].join(",")
        );
        tx.prepare_cached(&sql)?
            .execute(rusqlite::params_from_iter(
                chunk.iter().flat_map(AsRef::as_ref),
            ))?;
    }
    Ok(())
}

/// A step's messages as the batched path writes them ([`write_new_messages`]):
/// the one parse kept of each message ID, and for each session the order
/// time its first new parse continues from.
struct NewMessages {
    /// The place of each of the step's messages in its chain
    /// ([`message_places`]).
    places: Vec<(i64, i64)>,
    /// Indexes into the step's messages, in step order.
    kept: Vec<usize>,
    running: BTreeMap<String, Option<i64>>,
}

/// Whether a step's messages go in with the batched path, and which: none
/// of the step's message IDs is stored in its chain yet, and each session's
/// new parses come after every parse the chain already holds for it (a
/// first parse, a later part of a long file, an append). A message ID the
/// step states more than once is one parse: a chain that restates whole
/// conversations keeps its last statement, any other its first, as the
/// per-row path does when it meets the repeat. A repeat of the kept
/// statement's version selecting other blocks (a bundle's partial views) is
/// merged by the per-row path, which this declines to. `None` sends the step
/// to the per-row path.
fn new_messages(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    places: Vec<(i64, i64)>,
) -> Result<Option<NewMessages>> {
    let mut by_id = BTreeMap::<String, Vec<usize>>::new();
    for (i, row) in step.output.messages.iter().enumerate() {
        by_id.entry(row.message.id.to_string()).or_default().push(i);
    }
    let mut kept = Vec::with_capacity(by_id.len());
    for statements in by_id.values() {
        let winner = if step.repeats_whole_conversations {
            *statements.last().expect("a statement")
        } else {
            statements[0]
        };
        let chosen = &step.prepared.messages[winner];
        for &other in statements {
            let other = &step.prepared.messages[other];
            if other.hash == chosen.hash && !other.same_layout(chosen) {
                return Ok(None);
            }
        }
        kept.push(winner);
    }
    kept.sort_unstable();
    // Nothing in an empty chain can compete with these parses or supply
    // their running order times. Check its indexed prefix once.
    if kept.is_empty()
        || !tx.exists(
            "SELECT EXISTS(SELECT 1 FROM message_parse WHERE input_pk=?1 AND chain=?2)",
            params![chain.input_pk, chain.chain],
        )?
    {
        return Ok(Some(NewMessages {
            places,
            kept,
            running: BTreeMap::new(),
        }));
    }
    let ids: Vec<&str> = by_id.keys().map(String::as_str).collect();
    if tx.exists(
        "SELECT EXISTS(SELECT 1 FROM message_parse WHERE input_pk=?1 AND chain=?2
             AND message_id IN (SELECT value FROM json_each(?3)))",
        params![chain.input_pk, chain.chain, serde_json::to_string(&ids)?],
    )? {
        return Ok(None);
    }
    let mut first = BTreeMap::<String, (i64, i64)>::new();
    for &i in &kept {
        let session = step.output.messages[i].message.session.to_string();
        let place = first.entry(session).or_insert(places[i]);
        *place = (*place).min(places[i]);
    }
    let mut running = BTreeMap::new();
    let mut last = tx.prepare_cached(
        "SELECT order_time,position,record_position FROM message_parse
         WHERE input_pk=?1 AND chain=?2 AND session_id=?3
         ORDER BY position DESC,record_position DESC LIMIT 1",
    )?;
    for (session, first_place) in first {
        let tail: Option<(Option<i64>, i64, i64)> = last
            .query_row(params![chain.input_pk, chain.chain, session], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .optional()?;
        // Overlapping the stored positions can change later order times.
        // The per-row path updates those parses as well.
        if tail.is_some_and(|(_, position, record)| (position, record) >= first_place) {
            return Ok(None);
        }
        running.insert(session, tail.and_then(|(time, ..)| time));
    }
    Ok(Some(NewMessages {
        places,
        kept,
        running,
    }))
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
                    (position(row.offset)?, *next - 1)
                }
            })
        })
        .collect()
}

/// [`write_messages`] for a step's new messages ([`new_messages`]): each
/// kept parse's order time is computed here, as the latest source time of
/// it and the parses before it in its session (what
/// [`message_order_times`] keeps), and the parses and their texts are
/// inserted a hundred rows a statement.
fn write_new_messages(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    new: NewMessages,
    groups: &mut crate::content::StoredGroupRows<'_>,
    plan: Option<std::sync::Arc<super::PartPlan>>,
    touched: &mut ChangedNames,
) -> Result<PlacedOrders> {
    let NewMessages {
        places,
        kept,
        mut running,
    } = new;
    // With a plan, every text of the step is resolved at once, and the
    // messages the plan composed are set aside with where their parse rows
    // lie instead of being named for composition.
    let resolved = match &plan {
        Some(plan) => Some(planned_texts(tx, step, &kept, plan)?),
        None => None,
    };
    let fresh_at: HashMap<usize, usize> = plan
        .iter()
        .flat_map(|plan| plan.fresh.iter().enumerate())
        .map(|(n, message)| (message.index, n))
        .collect();
    // A message this transaction has already named for composition (a
    // parse of it was deleted or replaced before this step) still shows its
    // earlier row: composition writes it from the parses present.
    let named: std::collections::HashSet<String> = if plan.is_some() {
        touched.messages.keys().map(|(_, id)| id.clone()).collect()
    } else {
        Default::default()
    };
    let mut placed = Vec::new();
    let mut orders = PlacedOrders::new();
    let mut message_order_times = vec![None; places.len()];
    let mut by_session = BTreeMap::<String, Vec<usize>>::new();
    for &i in &kept {
        by_session
            .entry(step.output.messages[i].message.session.to_string())
            .or_default()
            .push(i);
    }
    for (session, indexes) in &mut by_session {
        indexes.sort_by_key(|&i| places[i]);
        let mut time = running.remove(session).flatten();
        for &i in indexes.iter() {
            time = time.max(step.output.messages[i].message.at.map(Timestamp::unix_ms));
            message_order_times[i] = time;
        }
    }
    let mut parses = Vec::with_capacity(places.len());
    for &i in &kept {
        let (row, prepared) = (&step.output.messages[i], &step.prepared.messages[i]);
        let id = row.message.id.to_string();
        let session = row.message.session.to_string();
        let content = match plan.as_ref().and_then(|plan| plan.shared_content.get(&i)) {
            Some(&content) => content,
            None => groups.place(tx, prepared.content)?,
        };
        let text_keys =
            resolve_text_keys(tx, &prepared.texts, &step.prepared.texts, resolved.as_ref())?;
        let route = row.route(chain.route);
        let message = &row.message;
        let offset = position(row.offset)?;
        let optional = |value: Option<i64>| value.map_or(Value::Null, Value::Integer);
        parses.push(vec![
            Value::Integer(chain.input_pk),
            Value::Integer(chain.chain),
            Value::Text(id.clone()),
            Value::Text(session.clone()),
            Value::Integer(offset),
            Value::Integer(position(row.end.max(row.offset))? - offset),
            Value::Integer(places[i].0),
            Value::Integer(places[i].1),
            optional(message.at.map(Timestamp::unix_ms)),
            optional(message_order_times[i]),
            Value::Text(route.as_str().to_owned()),
            Value::Text(FinishState::of(message, route).as_str().to_owned()),
            Value::Text(
                if row.id_kind == IdKind::Content {
                    "content"
                } else {
                    "native"
                }
                .to_owned(),
            ),
            Value::Blob(prepared.hash.to_vec()),
            prepared.layout().value()?,
            row.response.clone().map_or(Value::Null, Value::Text),
            crate::chain_names::unnumbered_message_id(row)
                .map_or(Value::Null, |name| Value::Text(name.to_owned())),
            Value::Integer(content.group),
            Value::Integer(content.start),
            Value::Integer(content.length),
            Value::Text(text_keys),
        ]);
        write_injection_fields(tx, chain, step, i, &id, false)?;
        match fresh_at.get(&i) {
            Some(&fresh) if !named.contains(&id) && !touched.whole.contains(&session) => {
                orders.insert(id.clone(), message_order_times[i]);
                placed.push(super::session_rows::Placed {
                    fresh,
                    content,
                    order_time: message_order_times[i],
                    position: places[i].0,
                    record_position: places[i].1,
                });
            }
            _ => {
                touched.wrote_message(session, id, content);
            }
        }
    }
    insert_rows(
        tx,
        "INSERT INTO message_parse(input_pk,chain,message_id,session_id,source_start,source_length,
             position,record_position,at,order_time,route,finish_state,id_kind,hash,block_shape,
             response_key,content_name,content_group,content_start,content_length,text_keys)",
        21,
        &parses,
    )?;
    if let (Some(plan), Some(texts)) = (plan, resolved)
        && !placed.is_empty()
    {
        super::session_rows::insert_fresh(
            tx,
            chain.changes,
            super::session_rows::FreshPart {
                plan,
                prepared: &step.prepared.messages,
                input: chain.input.to_owned(),
                input_pk: chain.input_pk,
                chain: chain.chain,
                texts,
                placed,
            },
            touched,
        )?;
    }
    Ok(orders)
}

/// The order time of each message a step inserted as planned, by ID: what
/// an event of the step that follows one of them without a time of its
/// own is placed by.
type PlacedOrders = HashMap<String, Option<i64>>;

/// The key of every text the kept messages of `step` hold, by hash: those
/// the plan found stored, those stored since its read, and the rest
/// inserted here with keys counted from the last one given out.
fn planned_texts(
    tx: &Connection,
    step: &ParsePart,
    kept: &[usize],
    plan: &super::PartPlan,
) -> Result<HashMap<[u8; 32], i64>> {
    let mut resolved = HashMap::new();
    let mut unknown = Vec::new();
    for &i in kept {
        for hash in step.prepared.messages[i].texts.iter().flatten() {
            if resolved.contains_key(hash) {
                continue;
            }
            match plan.texts.get(hash) {
                Some(id) => {
                    resolved.insert(*hash, *id);
                }
                None => {
                    // Marked until its key is known.
                    resolved.insert(*hash, 0);
                    unknown.push(*hash);
                }
            }
        }
    }
    if unknown.is_empty() {
        return Ok(resolved);
    }
    let stored = crate::row_keys::find(tx, crate::row_keys::Keyed::Text, &unknown)?;
    // A text's key is never given out twice (docs/archive.md, text): the
    // next one follows the highest ever given.
    let mut next: i64 = tx.scalar(
        "SELECT max(coalesce((SELECT seq FROM sqlite_sequence WHERE name='text'), 0),
                    coalesce((SELECT max(id) FROM text), 0))",
        [],
    )?;
    let mut groups = HashMap::<[u8; 32], i64>::new();
    let mut rows = Vec::new();
    for hash in unknown {
        if let Some(id) = stored.get(&hash) {
            resolved.insert(hash, *id);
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
    insert_rows(
        tx,
        "INSERT INTO text(id, hash, group_id, start, length)",
        5,
        &rows,
    )?;
    Ok(resolved)
}

fn write_messages(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    plan: Option<std::sync::Arc<super::PartPlan>>,
    touched: &mut ChangedNames,
) -> Result<PlacedOrders> {
    if let Some(new) = new_messages(tx, chain, step, message_places(step)?)? {
        crate::writer::message_step(true);
        return write_new_messages(tx, chain, step, new, groups, plan, touched);
    }
    crate::writer::message_step(false);
    // Messages one record holds share its offset; their order in the record
    // breaks the tie.
    let mut in_record = BTreeMap::<u64, i64>::new();
    // The step's kept parses by session, with their places.
    let mut kept = BTreeMap::<String, Vec<(i64, i64)>>::new();
    for (i, (row, prepared)) in step
        .output
        .messages
        .iter()
        .zip(&step.prepared.messages)
        .enumerate()
    {
        let id = row.message.id.to_string();
        let session = row.message.session.to_string();
        let place = match step.message_position(i)? {
            Some(order) => (order, 0),
            None => {
                let next = in_record.entry(row.offset).or_default();
                *next += 1;
                (position(row.offset)?, *next - 1)
            }
        };
        let stored: Option<StoredMessageParse> = tx
            .prepare_cached(
                "SELECT source_start,hash,block_shape,content_group,text_keys FROM message_parse WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
            )?
            .query_row(params![chain.input_pk, chain.chain, id], |r| {
                Ok(StoredMessageParse {
                    start: r.get(0)?,
                    hash: r.get(1)?,
                    layout: r.get(2)?,
                    group: r.get(3)?,
                    text_keys: r.get(4)?,
                })
            })
            .optional()?;
        let offset = position(row.offset)?;
        // A chain states a message where it first states it; one that
        // restates whole conversations, where it last does.
        let keep = !stored.as_ref().is_some_and(|stored| {
            if step.repeats_whole_conversations {
                offset < stored.start
            } else {
                offset > stored.start
            }
        });
        // Statements of one version that each select some of its blocks
        // are one parse holding every block any of them selected.
        let merged = match &stored {
            Some(stored)
                if stored.hash == prepared.hash
                    && (!prepared.has_all_blocks() || !stored.layout.is_complete()) =>
            {
                let previous = read_message(tx, chain.input_pk, chain.chain, &id)?
                    .ok_or_else(|| StoreError::Invalid("a stored parse has no body".into()))?;
                let mut incoming = row.message.clone();
                let stored_value = step.prepared.message_value(i)?;
                crate::writer::attachments::restore_values(
                    &mut incoming.blocks,
                    &stored_value.blocks,
                )?;
                let (message, selection) = previous
                    .1
                    .merge(&previous.0, &prepared.selection(), &incoming)?
                    .ok_or(polylogue_model::bundle::BundleError::SourceVersionMismatch)?;
                Some((message, selection))
            }
            _ => None,
        };
        if !keep && merged.is_none() {
            continue;
        }
        // A merge is a new value: its content and texts are prepared here.
        let with_merged;
        let (prepared, packed, content) = match merged {
            Some((mut message, selection)) => {
                let mut packer = crate::content::Packer::default();
                let stored = step
                    .output
                    .stored_fields
                    .get(&i)
                    .map_or(&[][..], Vec::as_slice);
                let prepared =
                    PreparedMessage::projected(&mut message, &selection, stored, &mut packer)?;
                let groups = packer.finish()?;
                let content =
                    crate::content::StoredGroupRows::new(&groups).place(tx, prepared.content)?;
                let mut packed = step.prepared.texts.clone();
                packed.add(
                    message
                        .blocks
                        .iter()
                        .filter_map(crate::encoding::block_text),
                )?;
                with_merged = (prepared, packed);
                (&with_merged.0, &with_merged.1, content)
            }
            None => (
                prepared,
                &step.prepared.texts,
                match plan.as_ref().and_then(|plan| plan.shared_content.get(&i)) {
                    Some(&content) => content,
                    None => groups.place(tx, prepared.content)?,
                },
            ),
        };
        let text_keys = resolve_text_keys(tx, &prepared.texts, packed, None)?;
        let layout = prepared.layout().value()?;
        if let Some(stored) = &stored {
            if stored.group != content.group {
                touched.released_groups.insert(stored.group);
            }
            if stored.text_keys != text_keys {
                release_text_keys(touched, &stored.text_keys)?;
            }
        }
        if keep {
            let route = row.route(chain.route);
            let message = &row.message;
            tx.prepare_cached(
                "INSERT INTO message_parse(input_pk,chain,message_id,session_id,source_start,source_length,position,record_position,
                     at,route,finish_state,id_kind,hash,block_shape,response_key,content_name,
                     content_group,content_start,content_length,text_keys)
                 VALUES (?1,?2,?3,?4,?5,?6-?5,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)
                 ON CONFLICT(input_pk,chain,message_id) DO UPDATE SET session_id=excluded.session_id,
                     source_start=excluded.source_start,source_length=excluded.source_length,position=excluded.position,
                     record_position=excluded.record_position,at=excluded.at,route=excluded.route,
                     finish_state=excluded.finish_state,id_kind=excluded.id_kind,hash=excluded.hash,
                     block_shape=excluded.block_shape,response_key=excluded.response_key,content_name=excluded.content_name,
                     content_group=excluded.content_group,
                     content_start=excluded.content_start,content_length=excluded.content_length,
                     text_keys=excluded.text_keys",
            )?
            .execute(params![
                chain.input_pk,
                chain.chain,
                id,
                session,
                offset,
                position(row.end.max(row.offset))?,
                place.0,
                place.1,
                message.at.map(Timestamp::unix_ms),
                route.as_str(),
                FinishState::of(message, route).as_str(),
                if row.id_kind == IdKind::Content { "content" } else { "native" },
                prepared.hash.as_slice(),
                layout,
                row.response,
                crate::chain_names::unnumbered_message_id(row),
                content.group,
                content.start,
                content.length,
                text_keys,
            ])?;
            kept.entry(session.clone()).or_default().push(place);
        } else {
            tx.prepare_cached(
                "UPDATE message_parse SET block_shape=?4,content_group=?5,content_start=?6,content_length=?7,text_keys=?8
                 WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
            )?
            .execute(params![chain.input_pk, chain.chain, id, layout, content.group, content.start, content.length, text_keys])?;
        }
        write_injection_fields(tx, chain, step, i, &id, true)?;
        touched.wrote_message(session, id, content);
    }
    for (session, mut places) in kept {
        places.sort();
        message_order_times(
            tx,
            chain,
            &session,
            places[0],
            step.repeats_whole_conversations,
            touched,
        )?;
    }
    Ok(PlacedOrders::new())
}

/// Gives the chain's parses in `session` from `first` on their order
/// times: the latest source time of each and the parses before it in the
/// chain and session. A step that restates whole conversations starts
/// afresh; any other continues from the parse before its first, so an
/// append reads only its own rows, and a step that reads an earlier message
/// again with another time carries the change through the chain's later
/// parses, as reading the chain in one step would.
fn message_order_times(
    tx: &Connection,
    chain: &Chain<'_>,
    session: &str,
    first: (i64, i64),
    restates: bool,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut running: Option<i64> = if restates {
        None
    } else {
        tx.prepare_cached(
            "SELECT order_time FROM message_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3
             AND (position,record_position)<(?4,?5) ORDER BY position DESC,record_position DESC LIMIT 1",
        )?
        .query_row(params![chain.input_pk, chain.chain, session, first.0, first.1], |r| r.get(0))
        .optional()?
        .flatten()
    };
    let later = tx
        .prepare_cached(
            "SELECT message_id,at,order_time FROM message_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3
             AND (position,record_position)>=(?4,?5) ORDER BY position,record_position",
        )?
        .query_map(params![chain.input_pk, chain.chain, session, first.0, first.1], |r| {
            <(String, Option<i64>, Option<i64>)>::try_from(r)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for (id, at, stored) in later {
        running = running.max(at);
        if running != stored {
            tx.prepare_cached(
                "UPDATE message_parse SET order_time=?4 WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
            )?
            .execute(params![chain.input_pk, chain.chain, id, running])?;
            touched
                .messages
                .entry((session.to_owned(), id))
                .or_default();
        }
    }
    Ok(())
}

fn write_injection_fields(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    index: usize,
    message: &str,
    replaces: bool,
) -> Result<()> {
    use polylogue_model::injection::StatedHookField;
    // A message new to its chain has no fields stored to replace.
    if replaces {
        tx.prepare_cached(
            "DELETE FROM message_hook_field WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
        )?
        .execute(params![chain.input_pk, chain.chain, message])?;
    }
    let insert = |block: u64, field: StatedHookField| -> Result<()> {
        field.validate()?;
        tx.prepare_cached(
            "INSERT OR IGNORE INTO message_hook_field(input_pk,chain,message_id,source_block_position,field) VALUES (?1,?2,?3,?4,?5)",
        )?
        .execute(params![chain.input_pk, chain.chain, message, block.to_string(), serde_json::to_string(&field)?])?;
        Ok(())
    };
    if let Some(stated) = step.output.hook_fields.get(&index) {
        for stated_field in stated {
            insert(
                stated_field.block,
                StatedHookField {
                    input: chain.input.into(),
                    chain: chain.chain,
                    start: stated_field.start,
                    end: stated_field.end,
                    pointer: stated_field.pointer.clone(),
                },
            )?;
        }
    }
    if let Some(injections) = step.output.declared_injections.get(&index) {
        for injection in injections {
            // A forged observed member stays a declaration from another source
            // even if an importer skipped its into_declared conversion.
            let declared = injection.clone().into_declared();
            for field in declared.declared {
                insert(declared.block, field)?;
            }
        }
    }
    Ok(())
}

fn write_documents(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    for (row, prepared) in step.output.documents.iter().zip(&step.prepared.documents) {
        let id = row.document.id.to_string();
        let time = row.document.source_time;
        let stored: Option<(Option<i64>, String, Vec<u8>, String)> = tx
            .prepare_cached(
                "SELECT at,route,hash,text_keys FROM document_parse WHERE input_pk=?1 AND chain=?2 AND document_id=?3",
            )?
            .query_row(params![chain.input_pk, chain.chain, id], |r| <(_, _, _, _)>::try_from(r))
            .optional()?;
        // A chain that holds the document twice keeps the parse the
        // document choice prefers between them.
        if let Some((stored_time, stored_route, stored_hash, _)) = &stored {
            let stored_route = Route::from_name(stored_route)
                .ok_or_else(|| StoreError::stored(0, "unknown stored route"))?;
            let stored_time = stored_time.and_then(Timestamp::from_unix_ms);
            let parses = [
                compose::DocumentParse {
                    input: chain.input,
                    time: stored_time,
                    route: stored_route,
                    hash: stored_hash,
                },
                compose::DocumentParse {
                    input: chain.input,
                    time,
                    route: chain.route,
                    hash: &prepared.hash,
                },
            ];
            if compose::document(&parses) == Some(0) && stored_hash.as_slice() != prepared.hash {
                continue;
            }
        }
        let text_keys = resolve_text_keys(tx, &prepared.texts, &step.prepared.texts, None)?;
        if let Some((_, _, _, old)) = &stored
            && *old != text_keys
        {
            release_text_keys(touched, old)?;
        }
        tx.prepare_cached(
            "INSERT INTO document_parse(input_pk,chain,document_id,route,source_start,source_length,at,at_details,hash,body,text_keys)
             VALUES (?1,?2,?3,?4,?5,?6-?5,?7,?8,?9,?10,?11)
             ON CONFLICT(input_pk,chain,document_id) DO UPDATE SET route=excluded.route,source_start=excluded.source_start,
                 source_length=excluded.source_length,at=excluded.at,at_details=excluded.at_details,hash=excluded.hash,
                 body=excluded.body,text_keys=excluded.text_keys",
        )?
        .execute(params![
            chain.input_pk,
            chain.chain,
            id,
            chain.route.as_str(),
            position(row.offset)?,
            position(row.end)?,
            time.map(Timestamp::unix_ms),
            prepared.time,
            prepared.hash.as_slice(),
            prepared.body,
            text_keys,
        ])?;
        touched.documents.insert(id);
    }
    Ok(())
}

fn write_events(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    plan: Option<&super::PartPlan>,
    placed: &PlacedOrders,
    touched: &mut ChangedNames,
) -> Result<()> {
    if step.output.events.is_empty() {
        return Ok(());
    }
    let ids = step.event_identities(chain.input, chain.chain)?;
    let mut reader = crate::content::Reader::default();
    // The events the plan found only this step to state go in together,
    // with their shown rows; an event this transaction has already named
    // for composition still shows its earlier row and is composed.
    let fresh: HashMap<usize, &str> = plan
        .iter()
        .flat_map(|plan| &plan.fresh_events)
        .map(|(index, id)| (*index, id.as_str()))
        .collect();
    let named: std::collections::HashSet<String> = if fresh.is_empty() {
        Default::default()
    } else {
        touched.events.iter().map(|(_, id)| id.clone()).collect()
    };
    let mut planned = Vec::new();
    for (i, (event, prepared)) in step
        .output
        .events
        .iter()
        .zip(&step.prepared.events)
        .enumerate()
    {
        let id = &ids[i];
        let imported = step.output.imported_events.get(&i);
        let seq = step
            .order_from
            .map(|n| n as i64)
            .or(imported
                .is_none()
                .then_some(event.range)
                .flatten()
                .map(|r| r.0 as i64))
            .or(step
                .repeats_whole_conversations
                .then_some(step.start as i64));
        let content = groups.place(tx, prepared.content)?;
        let fields = crate::content::ContentRange {
            length: prepared.fields_length as i64,
            ..content
        };
        if fresh.get(&i) == Some(&id.as_str())
            && !named.contains(id)
            && let (Some(position), Some(session)) = (seq, &event.session)
            && !touched.whole.contains(&session.to_string())
            // An event without a time of its own is placed by the message
            // it follows: one inserted with this step, or one stored when
            // the plan was read. Following a message composition has yet
            // to write, it is composed after it.
            && let Some(order_time) = match (event.at, &event.after) {
                (Some(at), _) => Some(Some(at.unix_ms())),
                (None, None) => Some(None),
                (None, Some(after)) => {
                    let after = after.to_string();
                    placed.get(&after).copied().or_else(|| {
                        plan.and_then(|plan| plan.followed.get(&after))
                            .map(|order| crate::encoding::order_time_of(order))
                    })
                }
            }
        {
            let range = event.range.unwrap_or((step.start, step.parsed_upto));
            let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
            planned.push(super::session_rows::FreshEvent {
                id: id.clone(),
                session: session.to_string(),
                position,
                after: event.after.as_ref().map(ToString::to_string),
                kind: event.kind.clone(),
                at: time.at,
                until: time.until,
                precision: time.precision_name().map(str::to_owned),
                stated_at: event.at.map(Timestamp::unix_ms),
                start: range.0 as i64,
                length: range.1 as i64 - range.0 as i64,
                hash: prepared.hash,
                content: crate::content::ContentPiece {
                    group: content.group,
                    start: content.start,
                    length: prepared.fields_length as i64,
                    data_length: Some(prepared.data_length() as i64),
                },
                order_time,
            });
            continue;
        }
        let mut original = imported
            .map(|identity| identity.sources.clone())
            .unwrap_or_default();
        // A chain stating the same event again with the same value keeps
        // the sources both statements imported.
        let stored: Option<(Vec<u8>, crate::content::ContentRange, String)> = tx
            .prepare_cached(
                "SELECT hash,content_group,content_start,content_length,imported_sources FROM event_parse
                 WHERE input_pk=?1 AND chain=?2 AND event_id=?3",
            )?
            .query_row(params![chain.input_pk, chain.chain, id], |r| {
                Ok((
                    r.get(0)?,
                    crate::content::ContentRange {
                        group: r.get(1)?,
                        start: r.get(2)?,
                        length: r.get(3)?,
                    },
                    r.get(4)?,
                ))
            })
            .optional()?;
        if let Some((stored_hash, stored_fields, stored_imported)) = stored {
            if stored_fields.group != content.group {
                touched.released_groups.insert(stored_fields.group);
            }
            if stored_hash == prepared.hash
                && reader.bytes(tx, stored_fields)?.to_vec() == reader.bytes(tx, fields)?
            {
                original.extend(serde_json::from_str::<
                    Vec<polylogue_model::bundle::StatedSource>,
                >(&stored_imported)?);
            }
        }
        original.sort();
        original.dedup();
        let range = if imported.is_some() {
            Some((step.start, step.parsed_upto))
        } else {
            event.range.or(Some((step.start, step.parsed_upto)))
        };
        let session = event.session.as_ref().map(ToString::to_string);
        tx.prepare_cached(
            "INSERT INTO event_parse(input_pk,chain,event_id,session_id,route,position,source_start,source_length,
                 after_message_id,kind,at,hash,imported_sources,
                 content_group,content_start,content_length,data_length)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8-?7,?9,?10,?11,?12,?13,?14,?15,?16,?17)
             ON CONFLICT(input_pk,chain,event_id) DO UPDATE SET session_id=excluded.session_id,route=excluded.route,
                 position=excluded.position,source_start=excluded.source_start,source_length=excluded.source_length,
                 after_message_id=excluded.after_message_id,kind=excluded.kind,at=excluded.at,hash=excluded.hash,
                 imported_sources=excluded.imported_sources,
                 content_group=excluded.content_group,content_start=excluded.content_start,
                 content_length=excluded.content_length,data_length=excluded.data_length",
        )?
        .execute(params![
            chain.input_pk,
            chain.chain,
            id,
            session,
            chain.route.as_str(),
            seq.unwrap_or(-1),
            range.map(|r| r.0 as i64),
            range.map(|r| r.1 as i64),
            event.after.as_ref().map(ToString::to_string),
            event.kind,
            event.at.map(Timestamp::unix_ms),
            prepared.hash.as_slice(),
            serde_json::to_string(&original)?,
            content.group,
            content.start,
            prepared.fields_length as i64,
            prepared.data_length() as i64,
        ])?;
        touched.events.insert((session, id.clone()));
    }
    super::session_rows::insert_fresh_events(tx, chain, planned, touched)
}

fn write_links(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    for link in &step.output.links {
        let statement = link_statement(link)?;
        let stored: Option<Vec<u8>> = tx.scalar_optional(
            "SELECT link_json FROM link_parse WHERE input_pk=?1 AND chain=?2 AND statement=?3",
            params![chain.input_pk, chain.chain, statement],
        )?;
        let mut merged = link.clone();
        if let Some(stored) = stored {
            let stored: Link = serde_json::from_slice(&stored)?;
            merged = merge_link(merged, stored);
        }
        tx.prepare_cached(
            "INSERT INTO link_parse(input_pk,chain,statement,parent_id,child_id,kind,reason,route,hash,link_json,commit_number)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)
             ON CONFLICT(input_pk,chain,statement) DO UPDATE SET route=excluded.route,hash=excluded.hash,
                 link_json=excluded.link_json,commit_number=coalesce(max(link_parse.commit_number,excluded.commit_number),link_parse.commit_number,excluded.commit_number)",
        )?
        .execute(params![
            chain.input_pk,
            chain.chain,
            statement,
            link.parent.to_string(),
            link.child.to_string(),
            link.kind.as_str(),
            link.reason.map(|reason| reason.as_str()),
            chain.route.as_str(),
            crate::encoding::value_hash(&merged)?.as_slice(),
            serde_json::to_vec(&merged)?,
            chain.committed,
        ])?;
        touched.links.insert(statement);
    }
    Ok(())
}

/// Observations of the same coordinates combine; disagreements have other
/// statements and stay separate.
pub(crate) fn merge_link(mut link: Link, other: Link) -> Link {
    link.copies_prefix |= other.copies_prefix;
    link.evidence = link.evidence.min(other.evidence);
    link
}

/// A message parse as stored: its value with texts and structured values
/// restored, its block layout, and where each block's piece and text lie.
pub(crate) struct StoredParse {
    pub message: Message,
    pub selection: polylogue_model::bundle::ShownBlocks,
    pub pieces: Vec<crate::content::ContentPiece>,
    pub text_ids: Vec<Option<i64>>,
}

/// A message parse's value and block layout, with its texts restored.
pub(crate) fn read_message(
    conn: &Connection,
    input_pk: i64,
    chain: i64,
    message: &str,
) -> Result<Option<(Message, polylogue_model::bundle::ShownBlocks)>> {
    Ok(read_parse(
        conn,
        &mut crate::content::Reader::default(),
        input_pk,
        chain,
        message,
    )?
    .map(|stored| (stored.message, stored.selection)))
}

/// A message parse as stored ([`StoredParse`]).
pub(crate) fn read_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    input_pk: i64,
    chain: i64,
    message: &str,
) -> Result<Option<StoredParse>> {
    let stored: Option<(crate::encoding::ParseLayout, Vec<u8>, crate::content::ContentRange, String)> = conn
        .prepare_cached(
            "SELECT block_shape,hash,content_group,content_start,content_length,text_keys FROM message_parse
             WHERE input_pk=?1 AND chain=?2 AND message_id=?3",
        )?
        .query_row(params![input_pk, chain, message], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                crate::content::ContentRange {
                    group: r.get(2)?,
                    start: r.get(3)?,
                    length: r.get(4)?,
                },
                r.get(5)?,
            ))
        })
        .optional()?;
    let Some((layout, hash, content, text_keys)) = stored else {
        return Ok(None);
    };
    read_known_parse(conn, reader, &text_keys, &layout, &hash, content).map(Some)
}

/// Reads a parse whose layout, version and content location are known.
pub(crate) fn read_known_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    text_keys: &str,
    layout: &crate::encoding::ParseLayout,
    hash: &[u8],
    content: crate::content::ContentRange,
) -> Result<StoredParse> {
    let (mut message, pieces) =
        crate::encoding::read_message_content(reader.bytes(conn, content)?, true)?;
    let mut text_ids = vec![None; message.blocks.len()];
    restore_texts(conn, text_keys, &mut message.blocks, &mut text_ids)?;
    layout.check_count(message.blocks.len())?;
    let selection = layout.selection(hash)?;
    selection.validate(message.blocks.len())?;
    Ok(StoredParse {
        message,
        selection,
        pieces: placed(content, &pieces),
        text_ids,
    })
}

/// Where each block's piece lies in the content group of `content`.
pub(crate) fn placed(
    content: crate::content::ContentRange,
    pieces: &[crate::encoding::BlockPiece],
) -> Vec<crate::content::ContentPiece> {
    pieces
        .iter()
        .map(|piece| crate::content::ContentPiece {
            group: content.group,
            start: content.start + piece.start as i64,
            length: piece.length as i64,
            data_length: piece.data_length.map(|n| n as i64),
        })
        .collect()
}

/// A document parse's body, with its texts restored.
pub(super) fn read_document(
    conn: &Connection,
    input_pk: i64,
    chain: i64,
    document: &str,
) -> Result<Option<(polylogue_model::Document, Vec<Option<i64>>)>> {
    let stored: Option<(Vec<u8>, String)> = conn
        .prepare_cached("SELECT body,text_keys FROM document_parse WHERE input_pk=?1 AND chain=?2 AND document_id=?3")?
        .query_row(params![input_pk, chain, document], |r| <(_, _)>::try_from(r))
        .optional()?;
    stored
        .map(|(body, keys)| {
            let mut read: polylogue_model::Document = crate::encoding::unpack_json(&body)?;
            let mut text_ids = vec![None; read.blocks.len()];
            restore_texts(conn, &keys, &mut read.blocks, &mut text_ids)?;
            Ok((read, text_ids))
        })
        .transpose()
}

fn restore_texts(
    conn: &Connection,
    keys: &str,
    blocks: &mut [Block],
    text_ids: &mut [Option<i64>],
) -> Result<()> {
    if keys == "{}" {
        return Ok(());
    }
    let mut statement = conn.prepare_cached(
        "SELECT k.key,k.value,pl_group_body(g.body,g.at,g.length),t.start,t.length
         FROM json_each(?1) k LEFT JOIN text t ON t.id=k.value
         LEFT JOIN content_group g ON g.id=t.group_id",
    )?;
    let mut rows = statement.query([keys])?;
    while let Some(row) = rows.next()? {
        let position: String = row.get(0)?;
        let idx = position
            .parse::<usize>()
            .map_err(|_| StoreError::stored_data("a stored text has an invalid block position"))?;
        let text = crate::text_rows::joined(row, 2)?;
        let block = blocks
            .get_mut(idx)
            .ok_or_else(|| StoreError::stored(0, "a stored text names a block the body lacks"))?;
        crate::encoding::restore_text(block, text);
        if crate::encoding::block_text(block).is_some() {
            text_ids[idx] = Some(row.get(1)?);
        }
    }
    Ok(())
}

/// Removes the released content groups nothing names any more.
pub(crate) fn remove_released_groups(tx: &Connection, released: &BTreeSet<i64>) -> Result<()> {
    for &group in released {
        crate::content::release(tx, group)?;
    }
    Ok(())
}

/// Removes the released texts no parse holds any more, with their search
/// entries.
pub(crate) fn remove_released_texts(tx: &Connection, released: &BTreeSet<i64>) -> Result<()> {
    for &id in released {
        let unheld: bool = tx
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM text WHERE id=?1 AND parse_holds=0)")?
            .query_row([id], |r| r.get(0))?;
        if unheld {
            crate::text_rows::remove(tx, id)?;
        }
    }
    Ok(())
}

/// A message version as its parses hold it: parses of one version that
/// each hold some of its blocks (sparse exports) together hold every block
/// any of them holds. `ids` are the message's IDs as its parses name it.
pub(crate) fn read_version(
    conn: &Connection,
    ids: &[String],
    hash: &[u8],
) -> Result<Option<(Message, polylogue_model::bundle::ShownBlocks)>> {
    Ok(
        read_version_parse(conn, &mut crate::content::Reader::default(), ids, hash)?
            .map(|stored| (stored.message, stored.selection)),
    )
}

/// [`read_version`], with where each block's piece lies: each block is named
/// in the content of a parse that holds it.
pub(crate) fn read_version_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    ids: &[String],
    hash: &[u8],
) -> Result<Option<StoredParse>> {
    let mut statement = conn.prepare_cached(
        "SELECT i.id,r.chain,r.input_pk,r.text_keys,r.block_shape,r.content_group,r.content_start,r.content_length
         FROM message_parse r JOIN input_key i ON i.pk=r.input_pk
         WHERE r.message_id=?1 AND r.hash=?2",
    )?;
    let mut found = Vec::new();
    for id in ids {
        let rows = statement.query_map(params![id, hash], |row| {
            Ok((
                (
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    id,
                ),
                (
                    row.get::<_, String>(3)?,
                    row.get::<_, crate::encoding::ParseLayout>(4)?,
                    crate::content::ContentRange {
                        group: row.get(5)?,
                        start: row.get(6)?,
                        length: row.get(7)?,
                    },
                ),
            ))
        })?;
        for row in rows {
            found.push(row?);
        }
    }
    found.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut versions = found.into_iter().map(|(_, (keys, layout, content))| {
        read_known_parse(conn, reader, &keys, &layout, hash, content)
    });
    let Some(mut stored) = versions.next().transpose()? else {
        return Ok(None);
    };
    if stored.selection.block_count == stored.message.blocks.len() as u64 {
        return Ok(Some(stored));
    }
    let mut merged: Option<(Message, polylogue_model::bundle::ShownBlocks)> = None;
    let mut blocks = HashMap::new();
    loop {
        for ((&ordinal, piece), text_id) in stored
            .selection
            .block_ordinals
            .iter()
            .zip(stored.pieces)
            .zip(stored.text_ids)
        {
            blocks.entry(ordinal).or_insert((piece, text_id));
        }
        let (message, selection) = (stored.message, stored.selection);
        let complete = selection.block_count == message.blocks.len() as u64;
        merged = Some(match merged {
            None => (message, selection),
            Some(_) if complete => (message, selection),
            Some((held, held_selection)) => {
                if held_selection.block_count == held.blocks.len() as u64 {
                    (held, held_selection)
                } else {
                    held_selection
                        .merge(&held, &selection, &message)?
                        .ok_or(polylogue_model::bundle::BundleError::SourceVersionMismatch)?
                }
            }
        });
        if let Some((held, held_selection)) = &merged
            && held_selection.block_count == held.blocks.len() as u64
        {
            break;
        }
        let Some(next) = versions.next().transpose()? else {
            break;
        };
        stored = next;
    }
    merged
        .map(|(message, selection)| {
            let mut pieces = Vec::with_capacity(selection.block_ordinals.len());
            let mut text_ids = Vec::with_capacity(selection.block_ordinals.len());
            for ordinal in &selection.block_ordinals {
                let (piece, text_id) = blocks.get(ordinal).ok_or_else(|| {
                    StoreError::Invalid("a merged block has no stored piece".into())
                })?;
                pieces.push(*piece);
                text_ids.push(*text_id);
            }
            Ok(StoredParse {
                message,
                selection,
                pieces,
                text_ids,
            })
        })
        .transpose()
}

/// An event as a stored piece holds it: its fields, then its data.
pub(crate) fn read_event(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    piece: crate::content::ContentPiece,
) -> Result<Event> {
    let mut event: Event = reader.json(conn, piece.body())?;
    if let Some(data) = piece.data() {
        event.data = reader.json(conn, data)?;
    }
    Ok(event)
}

/// One parse of a shown event, with its fields as shown.
pub(crate) struct EventParse {
    pub input: String,
    pub format: String,
    pub chain: i64,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub imported: String,
    pub hash: Vec<u8>,
    pub fields: Vec<u8>,
}

/// The parses a shown event shows: those naming its ID, and those of the
/// copies its session is shown for whose events take that ID there.
pub(crate) fn event_parses(conn: &Connection, event_pk: i64) -> Result<Vec<EventParse>> {
    let (id, session): (String, Option<String>) = conn
        .prepare_cached(
            "SELECT e.id,s.id FROM event e LEFT JOIN session s ON s.pk=e.session_pk WHERE e.pk=?1",
        )?
        .query_row([event_pk], |row| <(String, Option<String>)>::try_from(row))?;
    let mut ids = super::identity::Identities::new(conn);
    let mut stated = vec![(Some(id.clone()), None)];
    if let Some(session) = &session {
        for copy in ids.copies(session)? {
            stated.push((None, Some(copy)));
        }
    }
    let mut found = Vec::new();
    let mut reader = crate::content::Reader::default();
    for (event_id, copy) in stated {
        let mut statement = conn.prepare_cached(
            "SELECT i.id,i.origin,r.chain,r.source_start,r.source_start+r.source_length,r.imported_sources,r.hash,
                 r.event_id,r.content_group,r.content_start,r.content_length,r.data_length
             FROM event_parse r JOIN input_key i ON i.pk=r.input_pk
             WHERE (?1 IS NOT NULL AND r.rowid IN (SELECT value FROM json_each(?1)))
                OR (?2 IS NOT NULL AND r.session_id=?2)",
        )?;
        // The parses naming the ID are found by it; a copy's by its session.
        let named = match &event_id {
            Some(id) => Some(crate::row_keys::read_rows(
                conn,
                crate::row_keys::Keyed::EventParse,
                id,
            )?),
            None => None,
        };
        let rows = statement
            .query_map(params![named, copy], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, Option<u64>>(3)?,
                    r.get::<_, Option<u64>>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Vec<u8>>(6)?,
                    r.get::<_, String>(7)?,
                    crate::content::ContentPiece::of(r, 8)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (input, format, chain, start, end, imported, hash, stated_id, piece) in rows {
            let mut event = read_event(conn, &mut reader, piece)?;
            let (moved, shown) = ids.event(&event, &stated_id)?;
            if shown != id {
                continue;
            }
            if let Some(moved) = moved {
                event = moved;
            }
            event.data = Json::Null;
            found.push(EventParse {
                input,
                format,
                chain,
                start,
                end,
                imported,
                hash,
                fields: serde_json::to_vec(&event)?,
            });
        }
    }
    Ok(found)
}
