//! A chain's parse (schema/index/parse.sql): writing the statements a parse
//! step makes, and starting the replacement of a parse. Every statement
//! names its input and chain and holds what the chain's records say about
//! one thing, so writing or replacing a parse changes exactly the
//! statements that name it. The statements of messages and events are
//! stored with their rows ([`super::session_rows`]). What a step changed is
//! collected in [`ChangedNames`]; the session rows of those things are
//! computed afterwards from the statements present.
use super::*;
use polylogue_model::{Route, statement as compose};
use std::collections::{BTreeMap, BTreeSet};

/// The things whose statements a transaction changed, by the names their
/// parses give them.
#[derive(Debug, Default)]
pub(crate) struct ChangedNames {
    /// The transaction's commit number.
    pub counter: i64,
    /// Sessions whose parses changed, as stated.
    pub sessions: BTreeSet<String>,
    /// Sessions to compose whole, by the names statements give them and by
    /// the sessions those names were shown as when each was named
    /// ([`ChangedNames::compose_whole`]). Used when a change can affect
    /// every claim in the session, such as a new alias.
    pub whole: BTreeSet<String>,
    /// Sessions a chain began to state before any message of theirs, as
    /// stated.
    pub newly_stated: BTreeSet<String>,
    /// Messages whose statements changed, by stated message ID.
    pub messages: BTreeMap<String, super::session_rows::ChangedMessage>,
    /// Sessions whose stated message membership or ancestry has changed.
    pub message_facts: BTreeMap<String, super::session_rows::MessageScope>,
    /// Events whose statements changed, by stated event ID.
    pub events: BTreeMap<String, super::session_rows::ChangedEvent>,
    /// Chains whose parse is being replaced, with what each has stated
    /// again since: when the transaction's rows are finished, the
    /// statements a chain made before and has not made again are withdrawn.
    pub replaced: BTreeMap<(i64, i64), super::statements::ReplacedChain>,
    /// Link statements, as stated.
    pub links: BTreeSet<Vec<u8>>,
    pub documents: BTreeSet<String>,
    /// Calls whose background outcomes changed: (stated session, call ID).
    pub calls: BTreeSet<(String, String)>,
    /// Calls written whose pairing reads stored rows: (session row, call
    /// ID).
    pub unpaired: BTreeSet<(i64, String)>,
    /// Text rows a withdrawn statement listed; those nothing holds any
    /// more leave before the commit.
    pub released_texts: BTreeSet<i64>,
    pub(super) alternate_holds: AlternateTextHolds,
    /// Content groups a withdrawn or replaced statement named; those
    /// nothing names any more leave before the commit, once the session
    /// rows name the statements present.
    pub released_groups: BTreeSet<i64>,
    /// Messages inserted as their own statements show them; they are not
    /// among `messages`.
    pub inserted: u64,
    /// A stored row read by capture diagnostics was inserted, changed or removed.
    pub capture_counts_changed: bool,
}

impl ChangedNames {
    /// Fold a released savepoint into the open transaction. Replacement
    /// inventories never cross this boundary, only their actual withdrawals.
    pub(super) fn merge(&mut self, unit: Self) {
        debug_assert!(unit.replaced.is_empty());
        self.counter = unit.counter;
        self.sessions.extend(unit.sessions);
        self.whole.extend(unit.whole);
        self.newly_stated.extend(unit.newly_stated);
        for (id, change) in unit.messages {
            self.messages.entry(id).or_default().merge(change);
        }
        for (id, scope) in unit.message_facts {
            let held = self.message_facts.entry(id).or_insert(scope);
            *held = (*held).max(scope);
        }
        for (id, event) in unit.events {
            self.events
                .entry(id)
                .or_default()
                .withdrawn
                .extend(event.withdrawn);
        }
        self.links.extend(unit.links);
        self.documents.extend(unit.documents);
        self.calls.extend(unit.calls);
        self.unpaired.extend(unit.unpaired);
        self.released_texts.extend(unit.released_texts);
        self.alternate_holds.merge(unit.alternate_holds);
        self.released_groups.extend(unit.released_groups);
    }

    /// Names for whole composition the session statements call `stated`:
    /// every message, event and link stated under its names is composed
    /// again from the statements present, and its summaries are computed
    /// again from its first row. The session the name is shown as now is
    /// named with it, so the rows it shows are composed whichever session
    /// the name is shown as when the transaction ends.
    pub(crate) fn compose_whole(&mut self, tx: &Connection, stated: &str) -> Result<()> {
        if self.whole.insert(stated.to_owned()) {
            let shown = super::identity::Identities::new(tx).session(stated)?;
            self.whole.insert(shown);
        }
        Ok(())
    }
}

/// Changes in the number of alternate claims holding each text. Each
/// claim holds a text once, regardless of the block positions that name it.
#[derive(Debug, Default)]
pub(super) struct AlternateTextHolds(BTreeMap<i64, i64>);

impl AlternateTextHolds {
    pub(super) fn change(&mut self, before: &str, after: &str) -> Result<()> {
        if before == after {
            return Ok(());
        }
        for (keys, delta) in [(before, -1), (after, 1)] {
            if keys == "{}" {
                continue;
            }
            let mut ids: Vec<_> = serde_json::from_str::<BTreeMap<usize, i64>>(keys)?
                .into_values()
                .collect();
            ids.sort_unstable();
            ids.dedup();
            for id in ids {
                *self.0.entry(id).or_default() += delta;
            }
        }
        Ok(())
    }

    fn merge(&mut self, unit: Self) {
        for (id, delta) in unit.0 {
            *self.0.entry(id).or_default() += delta;
        }
    }

    pub(super) fn apply(self, tx: &Connection, released: &mut BTreeSet<i64>) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let mut update =
            tx.prepare_cached("UPDATE text SET parse_holds=parse_holds+?2 WHERE id=?1")?;
        for (id, delta) in self.0 {
            if delta != 0 && update.execute(params![id, delta])? != 1 {
                return Err(StoreError::stored_data(
                    "an alternate claim names a missing text",
                ));
            }
            // A claim can introduce and then release a new text in one
            // transaction, leaving a net change of zero and no owner.
            if delta <= 0 {
                released.insert(id);
            }
        }
        Ok(())
    }
}

/// The chain a step's rows belong to and what they are written with.
pub(crate) struct Chain<'a> {
    /// Earlier successful units may have retired a carrier still on display.
    pub earlier: Option<&'a ChangedNames>,
    pub input_pk: i64,
    pub input: &'a str,
    pub route: Route,
    pub chain: i64,
    /// The record commit the rows were read at, kept with each row.
    pub committed: Option<i64>,
    /// The transaction's change summary: relations named by copied-prefix
    /// facts are recorded before they change.
    pub changes: &'a crate::change_summary::ChangeSummary,
    pub prices: &'a crate::archive::Prices,
    /// The chain gains or loses its parse with this step, which decides
    /// which content-named messages of the input's older chains are held.
    pub holds_changed: bool,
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

/// A session event otherwise named by its content can explicitly use the
/// occurrence in the source record. An event about its input always does.
pub(crate) fn event_id(
    input: &str,
    chain: i64,
    event: &Event,
    content_id: &str,
    occurrence: u64,
    record_identity: bool,
) -> Result<String> {
    if event.session.is_some() && !record_identity {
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
    let mut hash = blake3::Hasher::new_derive_key(if record_identity {
        "polylogue recorded event v1"
    } else {
        "polylogue input event v1"
    });
    hash.update(&(input.len() as u64).to_le_bytes());
    hash.update(input.as_bytes());
    hash.update(&chain.to_le_bytes());
    hash.update(&start.to_le_bytes());
    hash.update(&end.to_le_bytes());
    hash.update(&occurrence.to_le_bytes());
    if !record_identity {
        hash.update(content_id.as_bytes());
    }
    Ok(hash.finalize().to_hex().to_string())
}

pub(super) fn position(value: u64) -> Result<i64> {
    i64::try_from(value)
        .map_err(|_| StoreError::Invalid("a source position exceeds SQLite's integer range".into()))
}

/// Starts the replacement of a chain's parse: what it states is read
/// ([`super::statements::Named`]), and its rows in the tables that are
/// replaced whole are removed ([`super::statements::TABLES`]). Its message
/// and event statements stay where they are: the steps that follow compare
/// what they state with them, and those not stated again are withdrawn
/// when the transaction's rows are finished ([`finish_replacement`]).
pub(crate) fn start_replacement(
    tx: &Connection,
    changes: &crate::change_summary::ChangeSummary,
    input_pk: i64,
    chain: i64,
    touched: &mut ChangedNames,
) -> Result<()> {
    if let std::collections::btree_map::Entry::Vacant(first) =
        touched.replaced.entry((input_pk, chain))
    {
        // A chain that has stated nothing has no parse to replace: what
        // its first parse states is appended.
        if !super::statements::states_anything(tx, input_pk, chain)? {
            return Ok(());
        }
        let prior = super::statements::ReplacedChain::start(tx, changes, input_pk, chain)?;
        touched.capture_counts_changed |= prior.named.has_capture_counts();
        first.insert(prior);
    }
    for declared in super::statements::TABLES
        .iter()
        .filter(|declared| declared.replaced_whole)
    {
        declared.remove(tx, input_pk, chain)?;
    }
    Ok(())
}

/// A replacement adds only withdrawals to the normal row changes. Facts
/// outside those rows can change the interpretation of either population,
/// including sessions and names the new parse no longer mentions.
pub(super) fn finish_replacement(
    tx: &Connection,
    changes: &crate::change_summary::ChangeSummary,
    (input_pk, chain): (i64, i64),
    prior: super::statements::ReplacedChain,
    earlier: Option<&ChangedNames>,
    touched: &mut ChangedNames,
) -> Result<()> {
    super::session_rows::withdraw_unrestated_messages(
        tx,
        input_pk,
        chain,
        &prior.rows,
        earlier,
        touched,
    )?;
    super::session_rows::withdraw_unrestated_events(tx, input_pk, chain, &prior.rows, touched)?;
    if super::statements::stated_outside_rows(tx, input_pk, chain)? != prior.outside_rows {
        prior.named.changed(tx, touched)?;
        super::statements::Named::read(
            tx,
            changes,
            super::statements::Scope::ReplacedChain(input_pk, chain),
        )?
        .changed(tx, touched)?;
    }
    Ok(())
}

/// A copy's name gained or lost a recording session: the copy and every
/// session recording the name may now read differently.
pub(super) fn touch_copy(tx: &Connection, alias: &str, touched: &mut ChangedNames) -> Result<()> {
    touched.compose_whole(tx, alias)?;
    let recording: Vec<String> = tx
        .prepare_cached("SELECT DISTINCT session_id FROM session_alias WHERE alias=?1")?
        .query_map([alias], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for session in recording {
        touched.compose_whole(tx, &session)?;
    }
    Ok(())
}

/// Writes the rows one parse step states into its chain's parse.
pub(crate) fn write(
    tx: &Connection,
    chain: &Chain<'_>,
    batch: &Batch,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    write_sessions(tx, chain, step, touched)?;
    let mut messages = super::session_rows::read_messages_of_step(tx, chain, step, touched)?;
    let repacked = std::mem::take(&mut messages.repacked);
    let mut groups = crate::content::StoredGroupRows::new(&step.prepared.content);
    groups.use_repacked(&repacked);
    super::session_rows::write_messages_of_step(tx, chain, step, messages, &mut groups, touched)?;
    write_documents(tx, chain, step, touched)?;
    super::session_rows::write_events(tx, chain, step, &mut groups, touched)?;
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
        // A membership observation can arrive after both conversations.
        // Replacement already compares the entire prefix, including losses.
        if member.message.origin().as_str() == "chatgpt"
            && !touched
                .replaced
                .contains_key(&(chain.input_pk, chain.chain))
        {
            let id = member.message.to_string();
            if !touched.messages.contains_key(&id)
                && tx.exists(
                    "SELECT EXISTS(SELECT 1 FROM message_other_parse WHERE message_id=?1)",
                    [&id],
                )?
            {
                touched.messages.entry(id).or_default();
            }
        }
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
    if chain.holds_changed {
        // Once a more recent chain is parsed, another chain's content-named
        // messages that it no longer holds are gone (`current_message_parse`).
        // Chain numbers do not order chains by recency, so every other chain
        // of the input is composed again.
        let held: Vec<(String, String)> = tx
            .prepare_cached(
                "SELECT coalesce(m.stated_id,m.id), coalesce(m.stated_session,s.id)
                 FROM message m JOIN session s ON s.pk=m.session_pk
                 WHERE m.input_pk=?1 AND m.source_chain<>?2 AND m.id_kind='content'
                 UNION ALL SELECT message_id, session_id FROM message_other_parse
                 WHERE input_pk=?1 AND chain<>?2 AND id_kind='content'",
            )?
            .query_map(params![chain.input_pk, chain.chain], |row| {
                <(String, String)>::try_from(row)
            })?
            .collect::<rusqlite::Result<_>>()?;
        for (id, session) in held {
            touched.messages.entry(id).or_default();
            touched.compose_whole(tx, &session)?;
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
    for (_, update, call_id) in named {
        // Replacing a previous outcome also puts this row last in its chain.
        last = last
            .checked_add(1)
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

pub(super) fn intrinsic_start(session: &Session) -> Option<Timestamp> {
    session
        .started
        .filter(|_| session.started_quality == polylogue_model::TimeQuality::Intrinsic)
}

fn write_sessions(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &ParsePart,
    touched: &mut ChangedNames,
) -> Result<()> {
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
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
            // A parse being replaced is compared whole when it ends
            // ([`finish_replacement`]).
            if !replacing {
                for alias in before.symmetric_difference(&after) {
                    touch_copy(tx, alias, touched)?;
                }
            }
        }
        // The reducer reads session presence and kind for route precedence,
        // and a ChatGPT conversation's intrinsic start for shared ownership.
        // A later header can change those facts without stating a message.
        if !replacing
            && stored.as_ref().is_none_or(|old| {
                old.kind != merged.kind
                    || (id.starts_with("chatgpt:")
                        && intrinsic_start(old) != intrinsic_start(&merged))
            })
            && tx.exists(
                "SELECT EXISTS(SELECT 1 FROM session WHERE id=?1)",
                [super::identity::Identities::new(tx).session(&id)?],
            )?
        {
            // The usual first statement comes before any message of the
            // session: no shown message is composed from this chain yet,
            // and only the marks of repeated messages follow from who
            // states the session. Composing the session whole here would
            // cost a build its length for every chain that states it.
            if stored.is_none()
                && !tx.exists(
                    "SELECT EXISTS(SELECT 1 FROM chain_session_end
                     WHERE input_pk=?1 AND chain=?2 AND session_id=?3)",
                    params![chain.input_pk, chain.chain, id],
                )?
            {
                touched.newly_stated.insert(id.clone());
            } else {
                touched.compose_whole(tx, &id)?;
            }
        }
        touched.sessions.insert(id);
    }
    Ok(())
}

/// Resolves a document body's text keys in local block order. Positions
/// with no separate text need no entry.
fn resolve_text_keys(
    tx: &Connection,
    texts: &[Option<[u8; 32]>],
    packed: &crate::text_rows::PreparedTexts,
) -> Result<String> {
    let mut keys = BTreeMap::new();
    for (idx, hash) in texts.iter().enumerate() {
        if let Some(hash) = hash {
            keys.insert(idx, crate::text_rows::resolve(tx, hash, packed.get(hash))?);
        }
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
/// statement over a batch, well under SQLite's 32,766 bound on parameters
/// for the widest row written this way.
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

/// Writes the hook fields a step's message states, replacing those its
/// chain stated of it before.
pub(super) fn write_hook_fields(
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
    let attributes = &step.output.messages[index].attributes;
    for stated_field in &attributes.hook_fields {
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
    for injection in &attributes.declared_injections {
        // A forged observed member stays a declaration from another source
        // even if an importer skipped its into_declared conversion.
        let declared = injection.clone().into_declared();
        for field in declared.declared {
            insert(declared.block, field)?;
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
        let stored: Option<(String, Vec<u8>, String, Vec<u8>)> = tx
            .prepare_cached(
                "SELECT route,hash,text_keys,body FROM document_parse WHERE input_pk=?1 AND chain=?2 AND document_id=?3",
            )?
            .query_row(params![chain.input_pk, chain.chain, id], |r| <(_, _, _, _)>::try_from(r))
            .optional()?;
        // A chain that holds the document twice keeps the parse the
        // document choice prefers between them.
        if let Some((stored_route, stored_hash, _, body)) = &stored {
            let stored_route = Route::from_name(stored_route)
                .ok_or_else(|| StoreError::stored(0, "unknown stored route"))?;
            let order = document_source_order(body)?;
            let parses = [
                compose::DocumentClaim {
                    input: chain.input,
                    source_order: order.revision(),
                    time: order.source_time,
                    route: stored_route,
                    hash: stored_hash,
                },
                compose::DocumentClaim {
                    input: chain.input,
                    source_order: row
                        .document
                        .source_sequence
                        .or(row.document.source_revision),
                    time,
                    route: chain.route,
                    hash: &prepared.hash,
                },
            ];
            if compose::document(&parses) == Some(0) && stored_hash.as_slice() != prepared.hash {
                continue;
            }
        }
        let text_keys = resolve_text_keys(tx, &prepared.texts, &step.prepared.texts)?;
        if let Some((_, _, old, _)) = &stored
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

/// A chain's statement of a message as stored ([`StoredParse`]).
pub(crate) fn read_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    input_pk: i64,
    chain: i64,
    message: &str,
) -> Result<Option<StoredParse>> {
    let Some(held) = super::session_rows::message_statement(conn, input_pk, chain, message)? else {
        return Ok(None);
    };
    read_known_parse(
        conn,
        reader,
        &held.texts(conn)?,
        &held.layout,
        &held.hash,
        held.stored,
    )
    .map(Some)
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

/// The index columns store milliseconds. Version choice uses the exact
/// source time and sequence carried in the packed document.
#[derive(Default, serde::Deserialize)]
pub(super) struct DocumentSourceOrder {
    pub(super) source_time: Option<Timestamp>,
    source_sequence: Option<u64>,
    source_revision: Option<u64>,
}

impl DocumentSourceOrder {
    pub(super) fn revision(&self) -> Option<u64> {
        self.source_sequence.or(self.source_revision)
    }
}

pub(super) fn document_source_order(body: &[u8]) -> Result<DocumentSourceOrder> {
    crate::encoding::unpack_json(body)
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
        // A text stays while a block row names it or a statement kept apart
        // from block rows lists it.
        let unheld: bool = tx
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM text WHERE id=?1 AND parse_holds=0)
                 AND NOT EXISTS(SELECT 1 FROM block WHERE text_id=?1)",
            )?
            .query_row([id], |r| r.get(0))?;
        if unheld {
            crate::text_rows::remove(tx, id)?;
        }
    }
    Ok(())
}

/// A message version as its statements hold it, with where each block's
/// piece lies: statements of one version that each hold some of its blocks
/// (sparse exports) together hold every block any of them holds, and each
/// block is named in the content of a statement that holds it. `ids` are
/// the message's IDs as its statements name it.
pub(crate) fn read_version_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    ids: &[String],
    hash: &[u8],
) -> Result<Option<StoredParse>> {
    let mut found = Vec::new();
    for id in ids {
        for held in super::session_rows::message_statements(conn, id)? {
            if held.hash == hash {
                found.push((
                    (held.input.clone(), held.chain, held.input_pk, id),
                    (held.texts(conn)?, held.layout, held.stored),
                ));
            }
        }
    }
    found.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    merge_version(
        conn,
        reader,
        hash,
        found.into_iter().map(|(_, version)| version).collect(),
    )
}

/// One version of a message from the statements that hold it, each given
/// as its text keys, block layout and content: statements that each hold
/// some of the version's blocks together hold every block any of them
/// holds.
pub(crate) fn merge_version(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    hash: &[u8],
    versions: Vec<(
        String,
        crate::encoding::ParseLayout,
        crate::content::ContentRange,
    )>,
) -> Result<Option<StoredParse>> {
    if versions.iter().all(|(_, layout, _)| layout.is_complete()) {
        return versions
            .into_iter()
            .next()
            .map(|(keys, layout, content)| {
                read_known_parse(conn, reader, &keys, &layout, hash, content)
            })
            .transpose();
    }
    let mut merged: Option<(Message, polylogue_model::bundle::ShownBlocks)> = None;
    let mut blocks = HashMap::new();
    for (keys, layout, content) in versions {
        // Another complete statement of this hash supplies no new blocks.
        // A sparse statement can still disagree after the union is complete.
        if layout.is_complete()
            && merged.as_ref().is_some_and(|(message, selection)| {
                selection.block_count == message.blocks.len() as u64
            })
        {
            continue;
        }
        let stored = read_known_parse(conn, reader, &keys, &layout, hash, content)?;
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
        merged = Some(match merged {
            None => (message, selection),
            Some((held, held_selection)) => held_selection
                .merge(&held, &selection, &message)?
                .ok_or(polylogue_model::bundle::BundleError::SourceVersionMismatch)?,
        });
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
