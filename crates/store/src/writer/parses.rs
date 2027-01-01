//! A chain's parse (schema/index/parse/): writing the statements a parse
//! step makes, and starting the replacement of a parse. Every statement
//! names its input and chain and holds what the chain's records say about
//! one thing, so writing or replacing a parse changes exactly the
//! statements that name it. [`ChangedNames`] names the affected projections
//! for [`super::session_rows`] to compute from the statements present.
use super::*;
use polylogue_model::{Route, statement as compose};
use std::collections::{BTreeMap, BTreeSet};

/// The things whose statements a transaction changed, by the names their
/// parses give them.
#[derive(Debug, Default)]
pub(crate) struct ChangedNames {
    /// The transaction's commit number.
    pub counter: i64,
    /// Only storing statements until the unread fill starts composing.
    pub storing: bool,
    /// Sessions whose parses changed, as stated.
    pub sessions: BTreeSet<String>,
    /// Sessions to compose whole, by the names statements give them and by
    /// the sessions those names were shown as when each was named
    /// ([`ChangedNames::compose_whole`]). Used when a change can affect
    /// every statement in the session, such as a new alias.
    pub whole: BTreeSet<String>,
    /// Sessions whose repeated messages are marked again even if no message
    /// they show changed, as stated: a chain began to state one before any
    /// message of it, or a record retrieved of a cloud session repeats what
    /// others hold, and the session's order follows from all of them.
    pub remarked: BTreeSet<String>,
    /// Messages whose statements changed, by stated message ID.
    pub messages: BTreeMap<String, super::session_rows::ChangedMessage>,
    /// Disposable projections accepted by this unit or its successful predecessors.
    pub(in crate::writer) prepared: super::session_rows::PreparedValues,
    /// Sessions whose stated message membership or ancestry has changed.
    pub message_facts: BTreeMap<String, super::session_rows::MessageScope>,
    /// Displayed IDs to choose a statement for, including destinations that lost a source.
    pub events: BTreeSet<String>,
    /// Written statements grouped by the session whose aliases could
    /// rename them. Previously renamed statements always need resolution.
    pub event_rows: BTreeMap<Option<String>, Vec<i64>>,
    /// Keys of the names without an ID (`event_parse.without_id_key`) that
    /// a statement began or ceased to give.
    pub names_without_id: BTreeSet<i64>,
    /// Hook statements written, with the key of the ID each states: one
    /// that another statement gives as its name without an ID is shown as
    /// that statement's event.
    pub hook_rows: Vec<(i64, i64)>,
    /// Stated sessions that gained or lost a statement of a content or
    /// scoped message: a reference made in the session such a name is
    /// shown in can follow it, whichever arrived first.
    pub named_sessions: BTreeSet<String>,
    /// Chains whose parse is being replaced, with what each has stated
    /// again since: when the transaction's rows are finished, the
    /// statements a chain made before and has not made again are withdrawn.
    pub replaced: BTreeMap<(i64, i64), super::statements::ReplacedChain>,
    /// Link statements, as stated.
    pub links: BTreeSet<Vec<u8>>,
    /// Pairs whose link or copied prefix can change the origin of a
    /// contested message. Several statements can name the same pair.
    pub origin_pairs: BTreeSet<(String, String)>,
    pub documents: BTreeSet<String>,
    /// Directories affected by changed statements, including outside descendants' ancestors.
    pub directories: BTreeSet<String>,
    /// Event IDs whose only change is statements from inputs that stated
    /// nothing for them before, with those statements' rows. Their
    /// selection compares the newcomers with the statement shown instead of
    /// reading every statement of the ID; any other change to the ID takes
    /// it through full selection.
    pub event_additions: BTreeMap<String, Vec<i64>>,
    /// Message IDs a chain stated for the first time, with the statements'
    /// rows and stored places. A statement that states what the shown
    /// statement states joins the shown message without composing it
    /// again; any other is composed ([`super::session_rows`]).
    pub message_additions: BTreeMap<String, Vec<(i64, super::session_rows::ContentPlace)>>,
    /// Calls whose background outcomes changed: (stated session, call ID).
    pub calls: BTreeSet<(String, String)>,
    /// Source coordinates changed inside the current unit.
    pub order: super::session_rows::OrderChanges,
    /// Text rows a withdrawn statement listed; those nothing holds any
    /// more leave when composition applies. A block row holds its text, so
    /// a stale composed row keeps the text it names.
    pub released_texts: BTreeSet<i64>,
    /// Content groups a withdrawn or replaced statement named; those
    /// nothing names any more leave when composition applies, once the
    /// session rows name the statements present
    /// ([`super::session_rows::defer`] keeps them until then).
    pub released_groups: BTreeSet<i64>,
}

impl ChangedNames {
    /// Fold an accepted unit into the open transaction. Replacement
    /// inventories never cross this boundary, only their actual withdrawals.
    pub(super) fn merge(&mut self, unit: Self) {
        debug_assert!(unit.replaced.is_empty());
        self.counter = unit.counter;
        self.sessions.extend(unit.sessions);
        self.whole.extend(unit.whole);
        self.remarked.extend(unit.remarked);
        self.prepared.merge(unit.prepared);
        for (id, change) in unit.messages {
            self.messages.entry(id).or_default().merge(change);
        }
        for (id, scope) in unit.message_facts {
            let held = self.message_facts.entry(id).or_insert(scope);
            *held = (*held).max(scope);
        }
        self.events.extend(unit.events);
        self.named_sessions.extend(unit.named_sessions);
        for (session, rows) in unit.event_rows {
            self.event_rows.entry(session).or_default().extend(rows);
        }
        self.names_without_id.extend(unit.names_without_id);
        self.hook_rows.extend(unit.hook_rows);
        self.links.extend(unit.links);
        self.origin_pairs.extend(unit.origin_pairs);
        self.documents.extend(unit.documents);
        self.directories.extend(unit.directories);
        for (id, added) in unit.message_additions {
            self.message_additions.entry(id).or_default().extend(added);
        }
        for (id, added) in unit.event_additions {
            self.event_additions.entry(id).or_default().extend(added);
        }
        self.calls.extend(unit.calls);
        debug_assert!(unit.order.is_empty());
        self.released_texts.extend(unit.released_texts);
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

/// The chain a step's rows belong to and what they are written with.
pub(crate) struct Chain<'a> {
    pub source: ChainSource<'a>,
    /// This step inserted the input key, so none of its chains has prior rows.
    pub new_input: bool,
    /// The record commit the rows were read at, kept with each row.
    pub committed: Option<i64>,
    /// The transaction's change summary: relations named by copied-prefix
    /// facts are recorded before they change.
    pub changes: &'a crate::change_summary::ChangeSummary,
    /// The chain gains or loses its parse with this step, which decides
    /// which content-named messages of the input's older chains are held.
    pub holds_changed: bool,
}

/// The chain a statement belongs to, and the route it came by.
pub(crate) struct ChainSource<'a> {
    pub input_pk: i64,
    pub input: &'a str,
    pub route: Route,
    pub chain: i64,
}

impl<'a> std::ops::Deref for Chain<'a> {
    type Target = ChainSource<'a>;
    fn deref(&self) -> &ChainSource<'a> {
        &self.source
    }
}

/// The coordinates of a link as its chain states them: its natural key.
pub(crate) fn link_statement(link: &Link) -> Result<Vec<u8>> {
    link.validate()
        .map_err(|e| StoreError::Internal(e.into()))?;
    Ok(serde_json::to_vec(&(
        link.parent.to_string(),
        link.child.to_string(),
        link.kind.as_str(),
        link.reason.map(|reason| reason.as_str()),
        link.branch_point.as_ref().map(ToString::to_string),
        link.call_id.as_deref(),
    ))?)
}

/// A session event is named by its content, an event about its input by its
/// occurrence in the source record.
pub(crate) fn event_id(
    input: &str,
    chain: i64,
    event: &EventFacts,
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
            StoreError::Internal("an event about its input has no record range".into())
        })?;
    if input.is_empty() || event.after.is_some() {
        return Err(StoreError::Internal(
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

pub(super) fn position(value: u64) -> Result<i64> {
    crate::ResultExt::or_internal(
        i64::try_from(value),
        "a source position exceeds SQLite's integer range",
    )
}

/// Start a replacement by removing only rows in the tables replaced
/// whole ([`super::statements::TABLES`]). Compare the chain's messages,
/// aliases, links and events with their stored statements. Withdraw any
/// that the completed parse no longer states ([`finish_replacement`]).
/// `compared` is what the chain states, when a worker has read it already
/// ([`super::compare`]).
pub(crate) fn start_replacement(
    tx: &Connection,
    changes: &crate::change_summary::ChangeSummary,
    input_pk: i64,
    chain: i64,
    compared: Option<super::statements::Restated>,
    touched: &mut ChangedNames,
) -> Result<()> {
    // A chain that has stated nothing has no parse to replace: what its
    // first parse states is appended.
    if !super::statements::states_anything(tx, input_pk, chain)? {
        return Ok(());
    }
    super::statements::ReplacedChain::start(tx, changes, input_pk, chain, compared, touched)?;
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
    (input_pk, chain): (i64, i64),
    prior: super::statements::ReplacedChain,
    touched: &mut ChangedNames,
) -> Result<()> {
    super::session_rows::withdraw_unrestated_messages(tx, input_pk, chain, &prior.rows, touched)?;
    super::session_rows::withdraw_unrestated_events(tx, input_pk, chain, &prior.rows, touched)?;
    prior.finish(tx, input_pk, chain, touched)
}

/// `recording` gained or lost its claim on a copy's name: the copy, the
/// recording session and every session still recording the name may now
/// read differently, whether the name was bound, contested or unclaimed
/// before.
pub(super) fn touch_copy(
    tx: &Connection,
    recording: &str,
    alias: &str,
    touched: &mut ChangedNames,
) -> Result<()> {
    touched.compose_whole(tx, recording)?;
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
    batch: &ParsedChain,
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    write_sessions(tx, chain, step, touched)?;
    let mut groups = crate::content::StoredGroupRows::new(&step.rows.content);
    super::session_rows::write_messages_of_step(tx, chain, step, &mut groups, touched)?;
    write_documents(tx, chain, step, touched)?;
    super::session_rows::write_events(tx, chain, step, &mut groups, touched)?;
    for alias in &step.rows.aliases {
        let name = alias.name.to_string();
        let changed = tx.prepare_cached(
            "INSERT INTO message_alias(input_pk,chain,name,target,source_start,source_length) VALUES (?1,?2,?3,?4,?5,?6-?5)
             ON CONFLICT(input_pk,chain,name) DO UPDATE SET target=excluded.target,source_start=excluded.source_start,source_length=excluded.source_length
             WHERE target IS NOT excluded.target OR source_start<>excluded.source_start
                OR source_length<>excluded.source_length",
        )?
        .execute(params![
            chain.input_pk,
            chain.chain,
            name,
            alias.target.as_ref().map(ToString::to_string),
            position(alias.offset)?,
            position(alias.end)?
        ])?;
        if let Some(prior) = touched.replaced.get_mut(&(chain.input_pk, chain.chain)) {
            prior.missing_aliases.remove(&name);
            prior.aliases_written |= changed != 0;
        }
    }
    write_links(tx, chain, step, touched)?;
    write_copies(tx, chain, step, touched)?;
    if batch
        .input
        .route
        .lists_every_conversation(&batch.input.format)
    {
        let mut latest = HashMap::<&str, i64>::new();
        for (row, _) in &step.rows.messages {
            if let Some(at) = row.at.map(Timestamp::unix_ms) {
                let origin = latest.entry(row.session().origin().as_str()).or_insert(at);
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
    for statement in &step.rows.directories {
        crate::places::state(
            tx,
            statement,
            (chain.input_pk, chain.chain),
            &mut touched.directories,
        )?;
    }
    write_background_outcomes(tx, chain, step, touched)?;
    if chain.holds_changed {
        // Once a more recent chain is parsed, another chain's content-named
        // messages that it no longer holds are gone (`current_message_parse`).
        // Chain numbers do not order chains by recency, so every other chain
        // of the input is composed again.
        let held: Vec<(String, String)> = tx
            .prepare_cached(
                "SELECT message_id, session_id FROM message_parse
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
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut named = step
        .rows
        .background
        .iter()
        .enumerate()
        .filter_map(|(n, update)| update.call_id.as_deref().map(|id| (n, update, id)))
        .peekable();
    if named.peek().is_none() {
        return Ok(());
    }
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
    let mut last: i64 = tx.scalar(
        "SELECT coalesce(max(position),-1) FROM background_outcome WHERE input_pk=?1 AND chain=?2",
        params![chain.input_pk, chain.chain],
    )?;
    let mut insert = tx.prepare_cached(
        "INSERT INTO background_outcome(input_pk,chain,session_id,call_id,position,body,turn_id) VALUES (?1,?2,?3,?4,?5,?6,?7)
         ON CONFLICT(input_pk,chain,session_id,call_id,turn_id) DO UPDATE SET position=excluded.position,body=excluded.body",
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
            serde_json::to_string(update)?,
            update.turn_id.as_deref().unwrap_or("")
        ])?;
        if !replacing {
            touched.calls.insert((session, call_id.to_owned()));
        }
    }
    Ok(())
}

/// Accept each reading once per step, whether the declaration or one of
/// its members arrived first. A declaration with zero members is evidence.
fn write_copies(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    use polylogue_model::{CopyMode, CopyObservation};
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
    let mut runs = HashMap::new();
    for observation in &step.rows.copies {
        let (run, expected) = match observation {
            CopyObservation::Source {
                run,
                expected_members,
            } => (run, *expected_members),
            CopyObservation::Member { run, .. } => (run, None),
        };
        let key = match runs.get(run) {
            Some(&key) if expected.is_none() => key,
            _ => {
                let (parent, child) = (run.parent.to_string(), run.child.to_string());
                let (input, number, version) = match &run.source {
                    Some(source) => (
                        source.input.as_str(),
                        source.chain,
                        source.parse_version.as_str(),
                    ),
                    None => (chain.input, chain.chain, step.parse_version.as_str()),
                };
                chain.changes.link_child(tx, &child)?;
                // A prefix can arrive independently of any link, in a
                // declaration or with its first member. Subsequent parts
                // of the same prefix leave the pair in place.
                if !replacing && !touched.storing && !tx.exists(
                    "SELECT EXISTS(SELECT 1 FROM shared_prefix WHERE parent_id=?1 AND child_id=?2)",
                    params![parent, child],
                )? {
                    touched.origin_pairs.insert((parent.clone(), child.clone()));
                }
                let key: i64 = tx.prepare_cached(
                    "INSERT INTO shared_prefix(input_pk,chain,parent_id,child_id,mode,source_input,source_chain,source_version,expected_members,commit_number)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
                     ON CONFLICT DO UPDATE SET
                       expected_members=coalesce(max(expected_members,excluded.expected_members),expected_members,excluded.expected_members),
                       commit_number=coalesce(max(commit_number,excluded.commit_number),commit_number,excluded.commit_number)
                     RETURNING pk",
                )?.query_row(params![
                    chain.input_pk, chain.chain, parent, child, run.mode.as_str(), input, number,
                    version, expected, chain.committed
                ], |row| row.get(0))?;
                if !replacing {
                    touched.sessions.insert(parent);
                    touched.sessions.insert(child);
                }
                runs.insert(run, key);
                key
            }
        };
        let CopyObservation::Member {
            message,
            position,
            agreeing_blocks,
            ..
        } = observation
        else {
            continue;
        };
        let id = message.to_string();
        let accepted = tx.prepare_cached(
            "INSERT INTO shared_prefix_message(prefix_pk,message_id,position,record_position,agreeing_blocks)
             VALUES (?1,?2,?3,?4,?5)
             ON CONFLICT DO UPDATE SET agreeing_blocks=excluded.agreeing_blocks
             WHERE agreeing_blocks IS excluded.agreeing_blocks",
        )?.execute(params![key,id,position[0].to_string(),position[1].to_string(),agreeing_blocks.as_ref().map(|hash| hash.0.as_slice())])?;
        if accepted == 0 {
            return Err(StoreError::Internal(
                "one copied message gives conflicting block evidence".into(),
            ));
        }

        // Only a listed copy names the original owner. A late observation
        // can settle a contest. Replacement compares membership at its end.
        if run.mode == CopyMode::Listed
            && message.origin().as_str() == "chatgpt"
            && !replacing
            && !touched.messages.contains_key(&id)
            && tx.exists(
                "SELECT EXISTS(SELECT 1 FROM message_parse
                  WHERE message_id=?1 LIMIT 1 OFFSET 1)",
                [&id],
            )?
        {
            touched.messages.entry(id).or_default();
        }
    }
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
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    let replacing = touched
        .replaced
        .contains_key(&(chain.input_pk, chain.chain));
    for session in &step.rows.sessions {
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
        // A thread index can restate every title on each append. The
        // source commit above still advances, but identical merged facts
        // change neither ownership nor summaries. Messages, events and
        // links record their own changes independently.
        if stored.as_ref() == Some(&merged) {
            continue;
        }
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
            // A replacement compares the final aliases when it ends
            // ([`finish_replacement`]).
            if !replacing {
                for alias in before.symmetric_difference(&after) {
                    touch_copy(tx, &id, alias, touched)?;
                }
            }
        }
        // The reducer reads session presence and kind for route precedence,
        // and a ChatGPT conversation's intrinsic start for shared ownership.
        // A later header can change those facts without stating a message.
        if !replacing
            && stored
                .as_ref()
                .is_none_or(|old| super::statements::rank(old) != super::statements::rank(&merged))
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
                    "SELECT EXISTS(SELECT 1 FROM message_parse
                     WHERE input_pk=?1 AND chain=?2 AND session_id=?3)",
                    params![chain.input_pk, chain.chain, id],
                )?
            {
                touched.remarked.insert(id.clone());
            } else {
                touched.compose_whole(tx, &id)?;
            }
        }
        if !replacing {
            touched.sessions.insert(id);
        }
    }
    Ok(())
}

/// Resolves a body's text keys in local block order. Positions
/// with no separate text need no entry.
pub(super) fn resolve_text_keys(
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

pub(super) fn release_text_keys(touched: &mut ChangedNames, keys: &str) -> Result<()> {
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
pub(super) fn write_hook_fields<'a>(
    tx: &Connection,
    chain: &Chain<'_>,
    facts: impl Iterator<Item = &'a MessageFacts>,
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
    for fact in facts {
        let attributes = &fact.attributes;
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
    }
    Ok(())
}

fn write_documents(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    for (row, prepared) in &step.rows.documents {
        let id = row.id.to_string();
        let time = row.source_time;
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
                compose::StatedDocument {
                    input: chain.input,
                    source_order: order.revision(),
                    time: order.source_time,
                    route: stored_route,
                    hash: stored_hash,
                },
                compose::StatedDocument {
                    input: chain.input,
                    source_order: row.source_sequence.or(row.source_revision),
                    time,
                    route: chain.route,
                    hash: &prepared.hash,
                },
            ];
            if compose::document(&parses) == Some(0) && stored_hash.as_slice() != prepared.hash {
                continue;
            }
        }
        let text_keys = resolve_text_keys(tx, &prepared.texts, &step.rows.texts)?;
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

#[derive(Debug)]
pub(super) struct StatedLink {
    link: Link,
    route: Route,
    committed: Option<i64>,
}

impl StatedLink {
    pub(super) fn write(
        &self,
        tx: &Connection,
        input_pk: i64,
        chain: i64,
        statement: &[u8],
    ) -> Result<bool> {
        let link = &self.link;
        let written = tx.prepare_cached(
            "INSERT INTO link_parse(input_pk,chain,statement,parent_id,child_id,kind,reason,route,hash,link_json,commit_number)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)
             ON CONFLICT(input_pk,chain,statement) DO UPDATE SET route=excluded.route,hash=excluded.hash,
                 link_json=excluded.link_json,commit_number=excluded.commit_number
             WHERE (route,hash,commit_number) IS NOT (excluded.route,excluded.hash,excluded.commit_number)",
        )?
        .execute(params![
            input_pk,
            chain,
            statement,
            link.parent.to_string(),
            link.child.to_string(),
            link.kind.as_str(),
            link.reason.map(|reason| reason.as_str()),
            self.route.as_str(),
            crate::encoding::value_hash(link)?.as_slice(),
            serde_json::to_vec(link)?,
            self.committed,
        ])?;
        Ok(written != 0)
    }
}

fn write_links(
    tx: &Connection,
    chain: &Chain<'_>,
    step: &PreparedPart,
    touched: &mut ChangedNames,
) -> Result<()> {
    for link in &step.rows.links {
        let statement = link_statement(link)?;
        let mut stated = StatedLink {
            link: link.clone(),
            route: chain.route,
            committed: chain.committed,
        };
        // A replacement combines only its own observations. Stored
        // evidence can be withdrawn even when the coordinates survive.
        if let Some(prior) = touched.replaced.get_mut(&(chain.input_pk, chain.chain)) {
            if let Some(earlier) = prior.links.remove(&statement) {
                stated.link = merge_link(stated.link, earlier.link);
                stated.committed = stated.committed.max(earlier.committed);
            }
            prior.links.insert(statement, stated);
            continue;
        }
        let stored = tx.prepare_cached(
            "SELECT link_json,commit_number FROM link_parse WHERE input_pk=?1 AND chain=?2 AND statement=?3",
        )?.query_row(params![chain.input_pk, chain.chain, statement], |row| {
            Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, Option<i64>>(1)?))
        }).optional()?;
        if let Some((bytes, committed)) = stored {
            stated.link = merge_link(stated.link, serde_json::from_slice(&bytes)?);
            stated.committed = stated.committed.max(committed);
        } else if link.kind != polylogue_model::LinkKind::Reference
            && !tx.exists(
                "SELECT EXISTS(SELECT 1 FROM link_parse WHERE statement=?1)",
                [&statement],
            )?
        {
            touched
                .origin_pairs
                .insert((link.parent.to_string(), link.child.to_string()));
        }
        if stated.write(tx, chain.input_pk, chain.chain, &statement)? {
            touched.links.insert(statement);
        }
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
    let text_ids = restore_texts(conn, reader, text_keys, &mut message.blocks)?;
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

/// Text keys name local positions, even in a sparse parse. Keep dangling
/// keys visible and let the same reader share groups across statements.
pub(super) fn restore_texts(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    keys: &str,
    blocks: &mut [Block],
) -> Result<Vec<Option<i64>>> {
    let mut text_ids = vec![None; blocks.len()];
    if keys == "{}" {
        return Ok(text_ids);
    }
    let mut statement = conn.prepare_cached(
        "SELECT k.key,k.value,t.group_id,t.start,t.length
         FROM json_each(?1) k LEFT JOIN text t ON t.id=k.value",
    )?;
    let mut rows = statement.query([keys])?;
    while let Some(row) = rows.next()? {
        let idx = row
            .get_ref(0)?
            .as_str()
            .ok()
            .and_then(|position| position.parse::<usize>().ok())
            .ok_or_else(|| {
                StoreError::stored_data("a stored text has an invalid block position")
            })?;
        let block = blocks
            .get_mut(idx)
            .ok_or_else(|| StoreError::stored(0, "a stored text names a block the body lacks"))?;
        let range = crate::content::ContentRange {
            group: row
                .get::<_, Option<i64>>(2)?
                .ok_or_else(|| StoreError::stored(2, "a text row has no group"))?,
            start: row.get(3)?,
            length: row.get(4)?,
        };
        crate::encoding::restore_text(block, reader.text(conn, range)?);
        if crate::encoding::block_text(block).is_some() {
            text_ids[idx] = Some(row.get(1)?);
        }
    }
    Ok(text_ids)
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
#[cfg(test)]
pub(crate) fn read_version_parse(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    ids: &[String],
    hash: &[u8],
) -> Result<Option<StoredParse>> {
    let mut found = Vec::new();
    for id in ids {
        for existing in super::session_rows::message_statements(conn, id)? {
            if existing.hash == hash {
                found.push(existing);
            }
        }
    }
    if found.is_empty() {
        return Ok(None);
    }
    found.sort_unstable_by(|a, b| a.source_order().cmp(&b.source_order()));
    merge_version(conn, reader, &found.iter().collect::<Vec<_>>()).map(Some)
}

/// Read all suppliers of one version in stable source order. The first
/// supplier of each ordinal owns its piece and text together. Every later
/// supplier still has to agree, including complete views.
pub(super) fn merge_version(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    sources: &[&super::session_rows::MessageStatement],
) -> Result<StoredParse> {
    use polylogue_model::bundle::BlockUnion;
    let mut merged: Option<BlockUnion> = None;
    let mut locations = HashMap::new();
    for existing in sources {
        let stored = read_known_parse(
            conn,
            reader,
            &existing.text_keys,
            &existing.layout,
            &existing.hash,
            existing.stored,
        )?;
        for ((&ordinal, piece), text_id) in stored
            .selection
            .block_ordinals
            .iter()
            .zip(stored.pieces)
            .zip(stored.text_ids)
        {
            locations.entry(ordinal).or_insert((piece, text_id));
        }
        if let Some(union) = &mut merged {
            union.add(stored.message, stored.selection)?;
        } else {
            merged = Some(BlockUnion::new(stored.message, stored.selection)?);
        }
    }
    let (message, selection) = merged.expect("a version has a supplier").finish()?;
    let (pieces, text_ids) = selection
        .block_ordinals
        .iter()
        .map(|ordinal| locations[ordinal])
        .unzip();
    Ok(StoredParse {
        message,
        selection,
        pieces,
        text_ids,
    })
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
