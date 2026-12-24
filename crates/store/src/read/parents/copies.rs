//! Direct observations, before a branch point or a read filter selects history.
//! A bundle repeats the original reading. Only that reading's own input can
//! expand a chain, even when the bundle also contains later parent messages.
use super::*;
use polylogue_model::{
    BlobHash, CopyMode, CopyRun, PrefixSource,
    bundle::{CopiedFor, CopyDeclaration},
};

row! {
    pub(super) struct CopySource {
        parent_id: SessionId,
        child_id: SessionId,
        mode: CopyMode,
        source_input: String,
        source_chain: i64,
        source_version: String,
        native: bool,
        expected_members: Option<u64>,
        message_id: Option<MessageId>,
        position: Option<String>,
        record_position: Option<String>,
        agreeing_blocks: Option<[u8; 32]>,
        pk: Option<MessagePk>,
        session_pk: Option<SessionPk>,
        owner: Option<SessionId>,
        shown: Option<String>,
    }
}

pub(super) enum Lookup {
    Child,
    Message,
}

impl Lookup {
    // Restrict every arm at its indexed end. In particular a child can
    // declare a run without sending any members, and a member can name
    // a message that does not currently resolve.
    pub(super) fn statement(&self, chatgpt: bool) -> Statement<CopySource> {
        let (join, stored, chain, restated) = match self {
            Self::Child => (
                "LEFT JOIN",
                "p.child_id=?1",
                "p.child_id=?1",
                "o.session_id=?1",
            ),
            Self::Message => ("JOIN", "w.message_id=?1", "m.id=?1", "m.id=?1"),
        };
        // Start at the message on reverse reads. Expanding every child of
        // its owner first would repeat that work for every exported row.
        let (parse_index, prefix_join) = match self {
            Self::Child => ("message_parse_source", "JOIN"),
            Self::Message => ("message_parse_message", "CROSS JOIN"),
        };
        let mut sql = format!(
            "SELECT p.parent_id,p.child_id,p.mode,p.source_input,p.source_chain,p.source_version,
                  i.id=p.source_input AND p.chain=p.source_chain AS native,p.expected_members,
                  w.message_id,w.position,w.record_position,w.agreeing_blocks,
                  coalesce(own.pk,m.pk) AS pk,coalesce(own.session_pk,m.session_pk) AS session_pk,
                  CASE WHEN own.pk IS NULL THEN owner.id ELSE child.id END AS owner,coalesce(own.id,m.id) AS shown
             FROM shared_prefix p JOIN input_key i ON i.pk=p.input_pk
             {join} shared_prefix_message w ON w.prefix_pk=p.pk
             LEFT JOIN session child ON child.id=p.child_id
             LEFT JOIN message own INDEXED BY message_copy ON own.copy_of=w.message_id
                AND own.session_pk=child.pk AND own.duplicate_of IS NULL
             LEFT JOIN message m ON own.pk IS NULL AND m.id=w.message_id AND m.duplicate_of IS NULL AND (
                p.mode='restated' OR m.session_pk=(SELECT pk FROM session WHERE id=p.parent_id)
                OR EXISTS(SELECT 1 FROM message_parse o INDEXED BY message_parse_message WHERE o.message_pk=m.pk
                          AND o.message_id=w.message_id AND o.session_id=p.parent_id)
                OR EXISTS(SELECT 1 FROM shared_prefix prior
                          JOIN shared_prefix_message proof ON proof.prefix_pk=prior.pk
                          WHERE prior.child_id=p.parent_id AND prior.mode<>'restated'
                            AND prior.parent_id=(SELECT id FROM session WHERE pk=m.session_pk)
                            AND proof.message_id=w.message_id))
             LEFT JOIN session owner ON owner.pk=m.session_pk
             WHERE {stored}
             UNION ALL
             SELECT p.parent_id,p.child_id,p.mode,p.source_input,p.source_chain,p.source_version,
                    1,p.expected_members,coalesce(m.copy_of,m.id),CAST(o.position AS TEXT),
                    CAST(o.record_position AS TEXT),NULL,m.pk,m.session_pk,owner.id,m.id
             FROM message m JOIN message_parse o INDEXED BY {parse_index} ON o.message_pk=m.pk
             JOIN session owner ON owner.pk=m.session_pk
             {prefix_join} shared_prefix p ON p.input_pk=o.input_pk AND p.chain=o.chain
               AND p.parent_id=CASE WHEN m.copy_of IS NULL THEN owner.id ELSE o.session_id END
               AND (m.copy_of IS NULL OR p.child_id=owner.id)
             JOIN input_key i ON i.pk=p.input_pk
             WHERE {chain} AND m.duplicate_of IS NULL AND p.mode='from_chain'
               AND p.source_input=i.id AND p.source_chain=p.chain"
        );
        if chatgpt {
            let agreement = crate::session_sql::RESTATED_BLOCKS;
            sql.push_str(&format!(
                " UNION ALL
                 SELECT owner.id,o.session_id,'restated',i.id,o.chain,ps.parser_version,
                        1,NULL,m.id,CAST(o.position AS TEXT),CAST(o.record_position AS TEXT),
                        CASE WHEN {agreement} THEN selected.blocks_hash END,m.pk,m.session_pk,owner.id,m.id
                 FROM message_parse o JOIN message m ON m.pk=o.message_pk
                 JOIN session owner ON owner.pk=m.session_pk
                 JOIN message_parse selected ON selected.pk=m.statement_pk
                 JOIN input_key i ON i.pk=o.input_pk
                 JOIN parse_state ps ON ps.input_pk=o.input_pk AND ps.chain=o.chain
                 WHERE {restated} AND o.message_id=m.id AND m.duplicate_of IS NULL AND o.session_id<>owner.id
                   AND NOT EXISTS(SELECT 1 FROM shared_prefix p
                       JOIN shared_prefix_message w ON w.prefix_pk=p.pk
                       WHERE p.input_pk=o.input_pk AND p.chain=o.chain AND p.child_id=o.session_id
                         AND p.mode='listed' AND w.message_id=m.id)"
            ));
        }
        Statement::built(sql)
    }
}

impl CopySource {
    fn run(&self) -> CopyRun<PrefixSource> {
        CopyRun {
            parent: self.parent_id.clone(),
            child: self.child_id.clone(),
            mode: self.mode,
            source: PrefixSource {
                input: self.source_input.clone(),
                chain: self.source_chain,
                parse_version: self.source_version.clone(),
            },
        }
    }

    fn position(&self) -> Result<[u64; 2]> {
        let coordinate = |value: &Option<String>| {
            value.as_ref().and_then(|s| s.parse().ok()).ok_or_else(|| {
                StoreError::stored_data(format!("invalid copy coordinate {value:?}"))
            })
        };
        Ok([
            coordinate(&self.position)?,
            coordinate(&self.record_position)?,
        ])
    }
}

#[derive(Default)]
struct Observations {
    native: bool,
    expected: Option<u64>,
    members: BTreeMap<(MessageId, [u64; 2]), Option<Key>>,
}

#[derive(Default)]
pub(super) struct Copies(BTreeMap<CopyRun<PrefixSource>, Observations>);

impl Copies {
    pub(super) fn of(conn: &Connection, child: &SessionId) -> Result<Self> {
        let mut copies = Self::default();
        let query = Lookup::Child.statement(child.origin().as_str() == "chatgpt");
        let _flow = conn.each(&query, [child.to_string()], |row| {
            let observed = copies.0.entry(row.run()).or_default();
            observed.native |= row.native;
            observed.expected = observed.expected.max(row.expected_members);
            if let Some(id) = &row.message_id {
                let key = match (row.pk, row.session_pk, row.owner.as_ref(), &row.shown) {
                    (Some(message_pk), Some(session_pk), Some(owner), Some(shown)) => Some(Key {
                        session_pk,
                        session: owner.clone(),
                        message_pk,
                        id: shown.clone(),
                    }),
                    _ => None,
                };
                observed.members.insert((id.clone(), row.position()?), key);
            }
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(copies)
    }

    pub(super) fn listed(&self) -> HashSet<SessionId> {
        self.0
            .keys()
            .filter(|r| r.mode == CopyMode::Listed)
            .map(|r| r.parent.clone())
            .collect()
    }

    /// Branch cuts suppress conditional copy evidence only for this history.
    /// Independent restatements never create an edge to the observed owner.
    pub(super) fn select(self, frame: &mut Frame, members: &HashSet<SessionId>) {
        let lists: HashSet<_> = self
            .0
            .keys()
            .filter(|r| r.mode == CopyMode::Listed)
            .map(|r| (r.parent.clone(), r.source.clone()))
            .collect();
        for (run, observed) in self.0 {
            if run.mode != CopyMode::Restated && !members.contains(&run.parent) {
                continue;
            }
            if run.mode == CopyMode::FromChain
                && lists.contains(&(run.parent.clone(), run.source.clone()))
            {
                continue;
            }
            let available = observed.members.len() as u64;
            if let Some(expected) = observed.expected
                && available < expected
            {
                frame.issues.push(ParentIssue::IncompleteCopy {
                    run: Box::new(run.clone()),
                    expected,
                    available,
                });
            }
            for ((message, position), key) in observed.members {
                match key {
                    // The child's own message for an ID its origin shows
                    // otherwise takes the copied slot in place of the origin's.
                    Some(key) if key.session_pk != frame.pk || key.id != message.to_string() => {
                        frame.copied.push(CopiedKey {
                            source: run.source.clone(),
                            position,
                            key,
                        })
                    }
                    Some(_) => {} // The child's own slot is canonical.
                    None => frame.issues.push(ParentIssue::MissingCopiedMessage {
                        run: Box::new(run.clone()),
                        message,
                        position,
                    }),
                }
            }
        }
    }
}

impl Reader<'_> {
    /// The unfiltered source cut, including empty lists and dormant runs.
    /// A subset cannot supply a new cardinality for the original reading.
    pub fn copy_sources(&self, child: &SessionId) -> Result<Vec<CopyDeclaration>> {
        Ok(Copies::of(self.conn()?, child)?
            .0
            .into_iter()
            .map(|(run, seen)| {
                let count = seen.native.then_some(seen.members.len() as u64);
                CopyDeclaration {
                    run,
                    expected_members: seen.expected.max(count),
                }
            })
            .collect())
    }

    /// Copy evidence from the original travels beside the message even when the current
    /// parent link selects a different prefix or the name is unresolved.
    pub fn copied_for(&self, id: &MessageId) -> Result<Vec<CopiedFor>> {
        let query = Lookup::Message.statement(id.origin().as_str() == "chatgpt");
        let mut copies = std::collections::BTreeSet::new();
        let _flow = self.conn()?.each(&query, [id.to_string()], |row| {
            copies.insert(CopiedFor {
                run: row.run(),
                position: row.position()?,
                agreeing_blocks: row.agreeing_blocks.map(BlobHash),
            });
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(copies.into_iter().collect())
    }
}
