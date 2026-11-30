//! Composition on the parse workers. Each message a part states is composed
//! with the other inputs' latest parses of it, as one read of the index found
//! them, before the part reaches the writer. The result is what the writer's
//! own composition gathers and reads back for that message: the parses it
//! would gather, in its order, the composition of their values, and the
//! main parse's value with where its blocks' pieces lie. The writer may take
//! it in place of gathering and reading back when nothing it was made from
//! changed after the read; otherwise it composes the message itself.
//! `applied/write-path.md` (step 5) states the writer's checks.
use super::compose;
use super::identity::{Identities, message_session};
use super::parses;
use super::session_rows::{chain_recency, text_words};
use crate::ConnExt as _;
use crate::row::Columns as _;
use crate::{Result, StoreError};
use polylogue_model::bundle::ShownBlocks;
use polylogue_model::{FieldGroup, FinishState, Message, Route, SessionKind};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeSet, HashMap};

/// The index a composition was read from: its instance and its commit
/// number when the read began.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedAgainst {
    pub(in crate::writer) instance: Option<String>,
    pub(in crate::writer) commit: i64,
}

/// The messages of one part composed against one read of the index. A
/// message the part states that is missing here is composed by the writer.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposedPart {
    pub(in crate::writer) against: ComposedAgainst,
    pub(in crate::writer) messages: Vec<ComposedMessage>,
}

/// One message of a part, composed.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct ComposedMessage {
    /// The message's place in the part's output.
    pub index: usize,
    /// The shown ID the parses were gathered for.
    pub shown: String,
    /// The stated IDs shown as `shown`: the IDs whose parses were gathered.
    pub stated: Vec<String>,
    /// The stated sessions the IDs were resolved through.
    pub sessions: Vec<String>,
    /// Each input's latest parse of the message, in the writer's order (by
    /// input ID, then chain). The part's own parse is [`Source::Part`].
    pub sources: Vec<Source>,
    /// The session kind the part's parse was composed with, when there are
    /// several sources (it decides the main route; one source needs none).
    pub own_kind: Option<SessionKind>,
    /// The source whose content is shown.
    pub main: usize,
    /// Each other field group whose value comes from another source.
    pub groups: Vec<(FieldGroup, usize)>,
    /// The shown value, under the names the part states (the writer renames
    /// a copy's message, session and parent as it does now).
    pub value: ComposedValue,
}

/// A parse composed.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) enum Source {
    /// The part's own parse of the message.
    Part {
        hash: [u8; 32],
        route: Route,
        completion: FinishState,
    },
    /// Another input's latest parse, as the index held it.
    Index(IndexParse),
}

/// Another input's parse: the columns the writer's gather reads.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct IndexParse {
    pub input_pk: i64,
    pub input: String,
    pub chain: i64,
    pub message: String,
    pub session: String,
    pub start: i64,
    pub end: i64,
    pub seq: i64,
    pub position: i64,
    pub order_time: Option<i64>,
    pub route: Route,
    pub completion: FinishState,
    pub content: bool,
    pub hash: Vec<u8>,
}

/// The main source's value with the other groups taken in.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct ComposedValue {
    pub message: Message,
    pub words: i64,
    pub selection: ShownBlocks,
    /// Each block's piece: in the part's own content, or stored.
    pub pieces: Vec<Piece>,
    pub texts: Vec<Option<[u8; 32]>>,
}

/// Where a block's piece lies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::writer) enum Piece {
    /// In the part's own message's content, relative to its start: the
    /// writer places it in the group it stores that content in.
    Part(crate::encoding::BlockPiece),
    /// In a stored content group.
    Stored(crate::content::ContentPiece),
}

/// Composes the messages of a job's parts against one read of the index
/// and keeps the result on each part (`ParsePart::composed`). `chain` is
/// the chain the parts continue, `None` for a new one. A part without
/// prepared rows or messages gets none.
pub fn compose_part(
    archive: &crate::Archive,
    input: &super::InputKey,
    chain: Option<i64>,
    parts: &mut [super::ParsePart],
) -> Result<()> {
    if !parts
        .iter()
        .any(|part| part.prepared.released && !part.output.messages.is_empty())
    {
        return Ok(());
    }
    let conn = archive.open_index_read()?;
    let tx = conn.unchecked_transaction()?;
    let against = tx.query_row(
        "SELECT (SELECT value FROM meta WHERE key='index_instance'),
             COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'),0)",
        [],
        |row| {
            Ok(ComposedAgainst {
                instance: row.get(0)?,
                commit: row.get(1)?,
            })
        },
    )?;
    let mut stated = HashMap::new();
    for part in parts {
        part.composed = compose_with(&tx, &against, input, chain, part, &mut stated)?;
    }
    Ok(())
}

/// The session kinds a job's parts state, by session: the first statement
/// of a chain's session keeps its kind.
type StatedKinds = HashMap<String, SessionKind>;

fn compose_with(
    conn: &Connection,
    against: &ComposedAgainst,
    input: &super::InputKey,
    chain: Option<i64>,
    part: &super::ParsePart,
    stated: &mut StatedKinds,
) -> Result<Option<ComposedPart>> {
    for session in &part.output.sessions {
        stated.entry(session.id.to_string()).or_insert(session.kind);
    }
    if !part.prepared.released || part.output.messages.is_empty() {
        return Ok(None);
    }
    let own_pk: Option<i64> = conn
        .prepare_cached("SELECT pk FROM input_key WHERE id=?1")?
        .query_row([&input.id], |row| row.get(0))
        .optional()?;
    // A part for a chain its input has a newer one than is not the input's
    // latest parse: its messages are the writer's to compose.
    if let (Some(pk), Some(chain)) = (own_pk, chain)
        && newer_parsed_chain(conn, pk, chain_recency(conn, pk, chain)?)?
    {
        return Ok(None);
    }
    let mut times = HashMap::<String, usize>::new();
    for row in &part.output.messages {
        *times.entry(row.message.id.to_string()).or_default() += 1;
    }
    let mut work = Work {
        conn,
        input,
        own_pk,
        chain,
        part,
        stated,
        ids: Identities::new(conn),
        reader: crate::content::Reader::default(),
    };
    let mut messages = Vec::new();
    for index in 0..part.output.messages.len() {
        // A message the part states more than once is kept or merged by
        // the chain's write: the writer composes it.
        if times[&part.output.messages[index].message.id.to_string()] > 1 {
            continue;
        }
        if let Some(message) = work.message(index)? {
            messages.push(message);
        }
    }
    Ok(Some(ComposedPart {
        against: against.clone(),
        messages,
    }))
}

/// Whether a parsed chain of the input is more recent than `rank`.
fn newer_parsed_chain(conn: &Connection, input_pk: i64, rank: i64) -> Result<bool> {
    conn.exists(
        "SELECT EXISTS(SELECT 1 FROM parse_state WHERE input_pk=?1 AND state='parsed'
             AND coalesce(latest_revision, chain) > ?2)",
        params![input_pk, rank],
    )
}

struct Work<'a> {
    conn: &'a Connection,
    input: &'a super::InputKey,
    own_pk: Option<i64>,
    chain: Option<i64>,
    part: &'a super::ParsePart,
    stated: &'a StatedKinds,
    ids: Identities<'a>,
    reader: crate::content::Reader,
}

/// A parse's value as composition takes it.
struct Held {
    message: Message,
    selection: ShownBlocks,
    pieces: Vec<Piece>,
}

impl Held {
    fn complete(&self) -> bool {
        self.selection.block_count == self.message.blocks.len() as u64
    }
}

impl Work<'_> {
    fn message(&mut self, index: usize) -> Result<Option<ComposedMessage>> {
        let row = &self.part.output.messages[index];
        let own_id = row.message.id.to_string();
        let shown = self.ids.message(&own_id)?;
        let stated = self.ids.stated_messages(&shown)?;
        let mut sessions = BTreeSet::from([row.message.session.to_string()]);
        sessions.extend(stated.iter().filter_map(|id| message_session(id)));
        let mut others = Vec::new();
        for id in &stated {
            for parse in self.gather(id)? {
                if let Some(session) = message_session(&parse.message) {
                    sessions.insert(session);
                }
                if self.ids.message(&parse.message)? == shown {
                    others.push(parse);
                }
            }
        }
        if let (Some(pk), Some(chain)) = (self.own_pk, self.chain)
            && others.iter().any(|r| r.input_pk == pk && r.chain == chain)
        {
            // The chain already holds the message: its write keeps or merges.
            return Ok(None);
        }
        // The part's chain is its input's latest: the input's other chains
        // give way to it.
        others.retain(|r| Some(r.input_pk) != self.own_pk);
        let others = self.latest(others)?;
        let prepared = &self.part.prepared.messages[index];
        let route = row.route(self.input.route);
        let completion = FinishState::of(&row.message, route);
        let mut sources: Vec<(String, Source)> = others
            .into_iter()
            .map(|r| (r.input.clone(), Source::Index(r)))
            .collect();
        sources.push((
            self.input.id.clone(),
            Source::Part {
                hash: prepared.hash,
                route,
                completion,
            },
        ));
        // Inputs are distinct, so their IDs alone give the writer's order.
        sources.sort_by(|a, b| a.0.cmp(&b.0));
        let mut values = Vec::with_capacity(sources.len());
        for (_, source) in &sources {
            values.push(Some(self.value(index, source, &stated)?));
        }
        let own_kind = if sources.len() > 1 {
            self.own_kind(&row.message.session.to_string())?
        } else {
            None
        };
        let (main, groups, message) = if sources.len() == 1 {
            let message = values[0].as_ref().expect("loaded").message.clone();
            (0, Vec::new(), message)
        } else {
            let mut kinds = Vec::with_capacity(sources.len());
            for (_, source) in &sources {
                kinds.push(match source {
                    Source::Part { .. } => own_kind,
                    Source::Index(r) => self.parse_kind(r)?,
                });
            }
            let inputs: Vec<_> = sources
                .iter()
                .zip(&values)
                .zip(&kinds)
                .map(|(((input, source), value), kind)| {
                    let (hash, route, completion): (&[u8], _, _) = match source {
                        Source::Part {
                            hash,
                            route,
                            completion,
                        } => (hash, *route, *completion),
                        Source::Index(r) => (&r.hash, r.route, r.completion),
                    };
                    compose::ComposeMessageParse {
                        input,
                        route,
                        main: kind.is_none_or(|kind| kind == SessionKind::Main),
                        completion,
                        hash,
                        message: &value.as_ref().expect("loaded").message,
                    }
                })
                .collect();
            let composed = compose::message(&inputs, |n| {
                Ok(kinds[n].is_some_and(|kind| kind != SessionKind::Compaction))
            })?
            .expect("sources are not empty");
            (composed.main, composed.groups, composed.message)
        };
        let held = values[main].take().expect("loaded");
        held.selection.validate(held.message.blocks.len())?;
        let value = ComposedValue {
            words: text_words(&held.message),
            texts: crate::encoding::text_hashes(&held.message.blocks),
            selection: held.selection,
            pieces: held.pieces,
            message,
        };
        Ok(Some(ComposedMessage {
            index,
            shown,
            stated,
            sessions: sessions.into_iter().collect(),
            sources: sources.into_iter().map(|(_, source)| source).collect(),
            own_kind,
            main,
            groups,
            value,
        }))
    }

    /// Every input's parses of a stated ID.
    fn gather(&self, id: &str) -> Result<Vec<IndexParse>> {
        Ok(self
            .conn
            .prepare_cached(
                "SELECT r.input_pk,i.id,r.chain,r.message_id,r.session_id,r.source_start,r.source_start+r.source_length,r.position,
                     r.record_position,r.order_time,r.route,r.finish_state,r.id_kind='content',r.hash
                 FROM message_parse r JOIN input_key i ON i.pk=r.input_pk WHERE r.message_id=?1",
            )?
            .query_map([id], |r| {
                Ok(IndexParse {
                    input_pk: r.get(0)?,
                    input: r.get(1)?,
                    chain: r.get(2)?,
                    message: r.get(3)?,
                    session: r.get(4)?,
                    start: r.get(5)?,
                    end: r.get(6)?,
                    seq: r.get(7)?,
                    position: r.get(8)?,
                    order_time: r.get(9)?,
                    route: r.name(10)?,
                    completion: r.name(11)?,
                    content: r.get(12)?,
                    hash: r.get(13)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Of each input's parses, those of its most recent chain holding the
    /// message, without a content-named one a more recent parsed chain of
    /// its input no longer holds.
    fn latest(&self, mut parses: Vec<IndexParse>) -> Result<Vec<IndexParse>> {
        let mut recency = HashMap::<(i64, i64), i64>::new();
        let mut newest = HashMap::<i64, i64>::new();
        for r in &parses {
            let rank = match recency.get(&(r.input_pk, r.chain)) {
                Some(rank) => *rank,
                None => {
                    let rank = chain_recency(self.conn, r.input_pk, r.chain)?;
                    recency.insert((r.input_pk, r.chain), rank);
                    rank
                }
            };
            let n = newest.entry(r.input_pk).or_insert(rank);
            *n = (*n).max(rank);
        }
        parses.retain(|r| newest.get(&r.input_pk) == recency.get(&(r.input_pk, r.chain)));
        let mut kept = Vec::with_capacity(parses.len());
        for r in parses {
            if r.content
                && newer_parsed_chain(self.conn, r.input_pk, recency[&(r.input_pk, r.chain)])?
            {
                continue;
            }
            kept.push(r);
        }
        Ok(kept)
    }

    /// The part's own message as the writer will read it back: its prepared
    /// content decoded, with its texts.
    fn own(&self, index: usize) -> Result<Held> {
        let prepared = &self.part.prepared.messages[index];
        let bytes = self.part.prepared.content.read(prepared.content)?;
        let (mut message, pieces) = crate::encoding::read_message_content(&bytes, true)?;
        for (block, stated) in message
            .blocks
            .iter_mut()
            .zip(&self.part.output.messages[index].message.blocks)
        {
            if let Some(text) = crate::encoding::block_text(stated) {
                crate::encoding::restore_text(block, text.to_owned());
            }
        }
        Ok(Held {
            message,
            selection: prepared.block_selection.clone(),
            pieces: pieces.into_iter().map(Piece::Part).collect(),
        })
    }

    fn stored(&mut self, input_pk: i64, chain: i64, message: &str) -> Result<Option<Held>> {
        Ok(
            parses::read_parse(self.conn, &mut self.reader, input_pk, chain, message)?.map(
                |stored| Held {
                    message: stored.message,
                    selection: stored.selection,
                    pieces: stored.pieces.into_iter().map(Piece::Stored).collect(),
                },
            ),
        )
    }

    /// A source's value; a parse holding some of its version's blocks shows
    /// every block the parses of that version hold, the part's own among them.
    fn value(&mut self, index: usize, source: &Source, stated: &[String]) -> Result<Held> {
        let (held, hash) = match source {
            Source::Part { hash, .. } => (self.own(index)?, hash.to_vec()),
            Source::Index(r) => (
                self.stored(r.input_pk, r.chain, &r.message)?
                    .ok_or_else(|| StoreError::Invalid("a message parse has no body".into()))?,
                r.hash.clone(),
            ),
        };
        if held.complete() {
            return Ok(held);
        }
        Ok(self.version(index, stated, &hash)?.unwrap_or(held))
    }

    /// A version as its parses hold it, the part's own parse taken as the
    /// writer will have stored it: parses of one version that each hold
    /// some of its blocks together hold every block any of them holds.
    fn version(&mut self, index: usize, stated: &[String], hash: &[u8]) -> Result<Option<Held>> {
        // (input, chain, input key, ID); the part's own parse is `None`.
        let mut found: Vec<(String, i64, i64, String, bool)> = Vec::new();
        for id in stated {
            let rows = self
                .conn
                .prepare_cached(
                    "SELECT i.id,r.input_pk,r.chain FROM message_parse r JOIN input_key i ON i.pk=r.input_pk
                     WHERE r.message_id=?1 AND r.hash=?2",
                )?
                .query_map(params![id, hash], |row| <(String, i64, i64)>::try_from(row))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            found.extend(
                rows.into_iter()
                    .map(|(input, pk, chain)| (input, chain, pk, id.clone(), false)),
            );
        }
        let prepared = &self.part.prepared.messages[index];
        if prepared.hash[..] == *hash {
            // A new chain is numbered after the input's others.
            found.push((
                self.input.id.clone(),
                self.chain.unwrap_or(i64::MAX),
                self.own_pk.unwrap_or(i64::MAX),
                self.part.output.messages[index].message.id.to_string(),
                true,
            ));
        }
        found.sort_by(|a, b| (&a.0, a.1, a.2, &a.3).cmp(&(&b.0, b.1, b.2, &b.3)));
        let mut merged: Option<(Message, ShownBlocks)> = None;
        let mut pieces = HashMap::<u64, Piece>::new();
        for (_, chain, input_pk, id, own) in found {
            let stored = if own {
                self.own(index)?
            } else {
                match self.stored(input_pk, chain, &id)? {
                    Some(stored) => stored,
                    None => continue,
                }
            };
            for (ordinal, piece) in stored.selection.block_ordinals.iter().zip(&stored.pieces) {
                pieces.entry(*ordinal).or_insert(*piece);
            }
            let complete = stored.complete();
            let (message, selection) = (stored.message, stored.selection);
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
        }
        merged
            .map(|(message, selection)| {
                let pieces = selection
                    .block_ordinals
                    .iter()
                    .map(|ordinal| {
                        pieces.get(ordinal).copied().ok_or_else(|| {
                            StoreError::Invalid("a merged block has no stored piece".into())
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(Held {
                    message,
                    selection,
                    pieces,
                })
            })
            .transpose()
    }

    /// The kind its own chain states for another input's parse's session.
    fn parse_kind(&self, r: &IndexParse) -> Result<Option<SessionKind>> {
        self.session_kind(r.input_pk, r.chain, &r.session)
    }

    /// The kind the part's chain gives its session: the chain's stored
    /// statement, else the first statement among the job's parts.
    fn own_kind(&self, session: &str) -> Result<Option<SessionKind>> {
        if let (Some(pk), Some(chain)) = (self.own_pk, self.chain)
            && let Some(kind) = self.session_kind(pk, chain, session)?
        {
            return Ok(Some(kind));
        }
        Ok(self.stated.get(session).copied())
    }

    fn session_kind(
        &self,
        input_pk: i64,
        chain: i64,
        session: &str,
    ) -> Result<Option<SessionKind>> {
        let kind: Option<Option<String>> = self
            .conn
            .prepare_cached(
                "SELECT json_extract(session_json,'$.kind') FROM session_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            )?
            .query_row(params![input_pk, chain, session], |row| row.get(0))
            .optional()?;
        kind.flatten()
            .map(|kind| {
                SessionKind::from_name(&kind)
                    .ok_or_else(|| StoreError::stored(0, "unknown stored session kind"))
            })
            .transpose()
    }
}
