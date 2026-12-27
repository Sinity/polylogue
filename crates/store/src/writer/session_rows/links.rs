//! Links. A relation between two sessions (`session_link`) is computed
//! from every statement the chains make of its parent, child, kind and
//! reason (`link_parse`): statements of the same coordinates are one, taken
//! from the preferred chain with the evidence and copied-prefix observation
//! of them all, and [`crate::lineage::relations`] makes the relations of
//! what remains.

use super::*;

/// A relation's parent, child, kind and reason, as shown.
pub(super) type RelationKey = (String, String, String, Option<String>);

impl CompositionWork<'_, '_> {
    /// Composes the relations the stated link statements name, and every
    /// relation of the sessions composed whole.
    pub(super) fn compose_links(
        &mut self,
        stated: BTreeSet<Vec<u8>>,
        whole: &[String],
    ) -> Result<()> {
        let mut relations = BTreeSet::<RelationKey>::new();
        for statement in stated {
            let (parent, child, kind, reason, ..): (
                String,
                String,
                String,
                Option<String>,
                Option<String>,
                Option<String>,
            ) = serde_json::from_slice(&statement)?;
            relations.insert((
                self.reducer.ids.session(&parent)?,
                self.reducer.ids.session(&child)?,
                kind,
                reason,
            ));
        }
        for session in whole {
            for stated in self.reducer.ids.stated(session)? {
                let named = self
                    .tx()
                    .prepare_cached(
                        "SELECT parent_id,child_id,kind,reason FROM link_parse WHERE parent_id=?1
                         UNION SELECT parent_id,child_id,kind,reason FROM link_parse WHERE child_id=?1",
                    )?
                    .query_map([&stated], |row| <RelationKey>::try_from(row))?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                for (parent, child, kind, reason) in named {
                    relations.insert((
                        self.reducer.ids.session(&parent)?,
                        self.reducer.ids.session(&child)?,
                        kind,
                        reason,
                    ));
                }
            }
            // The relations the session shows, whether or not a statement
            // still names them.
            for relation in self
                .tx()
                .prepare_cached(
                    "SELECT parent_id,child_id,kind,reason FROM session_link WHERE parent_id=?1
                     UNION SELECT parent_id,child_id,kind,reason FROM session_link WHERE child_id=?1",
                )?
                .query_map([session], |row| <RelationKey>::try_from(row))?
            {
                relations.insert(relation?);
            }
        }
        for relation in relations {
            self.compose_relation(relation)?;
        }
        Ok(())
    }

    /// Composes every relation a statement names.
    pub(super) fn compose_every_link(&mut self) -> Result<()> {
        let stated = self
            .tx()
            .prepare("SELECT DISTINCT parent_id,child_id,kind,reason FROM link_parse")?
            .query_map([], |row| <RelationKey>::try_from(row))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut relations = BTreeSet::<RelationKey>::new();
        for (parent, child, kind, reason) in stated {
            relations.insert((
                self.reducer.ids.session(&parent)?,
                self.reducer.ids.session(&child)?,
                kind,
                reason,
            ));
        }
        for relation in relations {
            self.compose_relation(relation)?;
        }
        Ok(())
    }

    /// A stated link's coordinates as shown: its ends and branch point named
    /// as their sessions and messages are shown.
    fn shown_link(&mut self, mut link: Link) -> Result<Link> {
        link.parent = SessionId::parse(&self.reducer.ids.session(&link.parent.to_string())?)
            .map_err(StoreError::internal)?;
        link.child = SessionId::parse(&self.reducer.ids.session(&link.child.to_string())?)
            .map_err(StoreError::internal)?;
        // The branch point is a message of the parent.
        let parent = link.parent.to_string();
        link.branch_point = link
            .branch_point
            .map(|at| {
                MessageId::parse(&self.reducer.ids.named_in(&parent, &at.to_string())?)
                    .map_err(StoreError::internal)
            })
            .transpose()?;
        Ok(link)
    }

    /// Writes the relations between `parent` and `child` of one kind and
    /// reason from every statement of them, so a reader reads the relations
    /// as rows.
    fn compose_relation(&mut self, key: RelationKey) -> Result<()> {
        let resolved = self.relation_rows(&key)?;
        let (parent, child, kind, reason) = key;
        let stored: Vec<crate::lineage::Relation> = self
            .tx()
            .prepare_cached(
                "SELECT branch_point, spawning_call, copies_prefix, evidence, source_chain, input_pk
                 FROM session_link WHERE parent_id=?1 AND child_id=?2 AND kind=?3 AND reason IS ?4
                 ORDER BY branch_point, spawning_call",
            )?
            .query_map(params![parent, child, kind, reason], |r| {
                Ok(crate::lineage::Relation {
                    branch_point: r.get(0)?,
                    spawning_call: r.get(1)?,
                    copies_prefix: r.get(2)?,
                    evidence: r.get(3)?,
                    source_chain: r.get(4)?,
                    input_pk: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        if stored == resolved {
            return Ok(());
        }
        if crate::lineage::is_lineage(&kind) {
            if stored.is_empty() != resolved.is_empty() {
                self.context.changes.linked_sessions_changed();
            }
            crate::lineage::mark_pending(self.tx(), &child)?;
        }
        self.context.changes.link_child(self.tx(), &child)?;
        self.tx()
            .prepare_cached(
                "DELETE FROM session_link WHERE parent_id=?1 AND child_id=?2 AND kind=?3 AND reason IS ?4",
            )?
            .execute(params![parent, child, kind, reason])?;
        for relation in &resolved {
            self.tx()
                .prepare_cached(
                    "INSERT INTO session_link(parent_id,child_id,kind,reason,copies_prefix,branch_point,
                         spawning_call,evidence,source_chain,input_pk)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                )?
                .execute(params![
                    parent,
                    child,
                    kind,
                    reason,
                    relation.copies_prefix,
                    relation.branch_point,
                    relation.spawning_call,
                    relation.evidence,
                    relation.source_chain,
                    relation.input_pk
                ])?;
        }
        for session in [&parent, &child] {
            if let Some(pk) = self.session_pk(session)? {
                self.context.changes.session(pk);
            }
        }
        Ok(())
    }

    /// The relations between `parent` and `child` of one kind and reason
    /// that every statement of them gives, as shown.
    pub(super) fn relation_rows(
        &mut self,
        (parent, child, kind, reason): &RelationKey,
    ) -> Result<Vec<crate::lineage::Relation>> {
        struct LinkStatement {
            input: String,
            input_pk: i64,
            chain: i64,
            route: Route,
            hash: Vec<u8>,
            link: Link,
        }
        // The statements by their shown coordinates.
        let mut by_coordinates = BTreeMap::<Vec<u8>, Vec<LinkStatement>>::new();
        for stated_child in self.reducer.ids.stated(child)? {
            let rows = self
                .tx()
                .prepare_cached(
                    "SELECT i.id,r.input_pk,r.chain,r.route,r.hash,r.link_json FROM link_parse r
                     JOIN input_key i ON i.pk=r.input_pk
                     WHERE r.child_id=?1 AND r.kind=?2 AND r.reason IS ?3",
                )?
                .query_map(params![stated_child, kind, reason], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.name::<Route>(3)?,
                        r.get::<_, Vec<u8>>(4)?,
                        r.get::<_, Vec<u8>>(5)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for (input, input_pk, chain, route, hash, body) in rows {
                let link = self.shown_link(serde_json::from_slice(&body)?)?;
                if link.parent.to_string() != *parent {
                    continue;
                }
                by_coordinates
                    .entry(parses::link_statement(&link)?)
                    .or_default()
                    .push(LinkStatement {
                        input,
                        input_pk,
                        chain,
                        route,
                        hash,
                        link,
                    });
            }
        }
        // One statement for each coordinates: the preferred chain's, with
        // the evidence and copied-prefix observation of them all.
        let mut statements = Vec::new();
        for mut found in by_coordinates.into_values() {
            self.reducer
                .facts
                .keep_newest_chains(self.context.tx, &mut found, |r| (r.input_pk, r.chain))?;
            let Some((selected, _)) = found
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| (compose::value_order(r.route, &r.hash, &r.input), r.chain))
            else {
                continue;
            };
            let source = found.swap_remove(selected);
            let link = found.into_iter().fold(source.link, |link, other| {
                parses::merge_link(link, other.link)
            });
            statements.push((
                (source.input, source.chain),
                crate::lineage::LinkStatement {
                    branch_point: link.branch_point.as_ref().map(ToString::to_string),
                    spawning_call: link.call_id.clone(),
                    copies_prefix: link.copies_prefix,
                    evidence: link.evidence.clone(),
                    source_chain: source.chain,
                    input_pk: source.input_pk,
                },
            ));
        }
        statements.sort_by(|a, b| a.0.cmp(&b.0));
        let statements: Vec<_> = statements.into_iter().map(|(_, stated)| stated).collect();
        Ok(crate::lineage::relations(&statements))
    }
}
