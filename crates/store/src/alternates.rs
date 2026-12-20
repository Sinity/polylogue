//! Alternate rows, current revisions and typed reads. Restored records are
//! applied through the same row codec as new writes.
mod rows;
mod search;
mod sql;
pub(crate) use search::project;
pub(crate) use sql::{current_sql, withdrawn_sql};
#[cfg(test)]
mod tests;

use crate::ResultExt as _;
use crate::annotations::{Entity, current_revisions};
use crate::{Reader, Result, StoreError};
use polylogue_model::user::{UserOutcome, UserRequest};
use polylogue_model::{
    Alternate, AlternateEffect, AlternateKind, AlternatePart, AlternateRelation, Author, BlobHash,
    NewAlternate, Timestamp,
};
use rusqlite::{Connection, params};
use std::collections::BTreeSet;

pub(crate) fn heads(conn: &Connection, root: &str) -> Result<Vec<Alternate>> {
    current_revisions::head_ids(conn, Entity::Alternate, root)?
        .into_iter()
        .map(|id| {
            rows::get(conn, &id)?.ok_or_else(|| StoreError::NotFound(reference_string(root, &id)))
        })
        .collect()
}
pub(crate) fn reference_string(root: &str, id: &str) -> String {
    polylogue_model::Reference::Alternate {
        revision: polylogue_model::RevisionReference::exact(root.into(), id.into()),
        part: None,
    }
    .to_string()
}
pub(crate) use rows::{get as get_record, parts_while};

pub(crate) fn write(
    conn: &Connection,
    r: &UserRequest,
    new: &NewAlternate,
    counter: i64,
) -> Result<UserOutcome> {
    let source = polylogue_model::Reference::parse(&new.source).map_err(|error| {
        polylogue_model::Reason::BadReference {
            text: new.source.clone(),
            problem: error.to_string(),
        }
    })?;
    if !matches!(
        source,
        polylogue_model::Reference::Session(_)
            | polylogue_model::Reference::Message(_)
            | polylogue_model::Reference::Document(_)
            | polylogue_model::Reference::MessageRange { .. }
            | polylogue_model::Reference::Block { .. }
            | polylogue_model::Reference::Span { .. }
            | polylogue_model::Reference::Annotation(polylogue_model::RevisionReference {
                revision: Some(_),
                ..
            })
            | polylogue_model::Reference::Page(polylogue_model::RevisionReference {
                revision: Some(_),
                ..
            })
            | polylogue_model::Reference::Alternate {
                revision: polylogue_model::RevisionReference {
                    revision: Some(_),
                    ..
                },
                ..
            }
    ) {
        return Err(polylogue_model::Reason::AlternateSource {}.into());
    }
    for part in &new.parts {
        polylogue_model::Reference::parse(&part.of).map_err(|error| {
            polylogue_model::Reason::BadReference {
                text: part.of.clone(),
                problem: error.to_string(),
            }
        })?;
    }
    // An alternate is a request's one write; its ID is the written form of
    // the request ID, as an annotation's is.
    let id = authored::write_id(&r.id, 1, 1);
    let root = if let Some(base) = &new.base {
        let previous = rows::get(conn, base)?
            .ok_or_else(|| StoreError::NotFound(format!("alternate {base}")))?;
        let current = heads(conn, &previous.root)?;
        if !current.iter().any(|v| v.id == *base) {
            return Err(StoreError::Stale {
                reference: reference_string(&previous.root, base),
                current: current
                    .iter()
                    .map(|v| reference_string(&v.root, &v.id))
                    .collect(),
            });
        }
        previous.root
    } else {
        id.clone()
    };
    let v = Alternate {
        id: id.clone(),
        root,
        base: new.base.clone(),
        source: new.source.clone(),
        source_hash: new.source_hash,
        kind: new.kind,
        from_lang: new.from_lang.clone(),
        to_lang: new.to_lang.clone(),
        author: r.authorship.author.clone(),
        via: r.authorship.via.as_str().to_owned(),
        method: new.method.clone(),
        machine: r.machine.clone(),
        created_at: rows::millis(r.at)?,
        commit_number: counter.try_into().or_stored("negative alternate counter")?,
    };
    let inserted = rows::insert(conn, &v, counter)?;
    for (n, p) in new.parts.iter().enumerate() {
        rows::insert_part(
            conn,
            &AlternatePart {
                alternate: v.id.clone(),
                n: n as u64,
                of: p.of.clone(),
                of_hash: p.of_hash,
                relation: p.relation,
                body: p.body.clone(),
            },
        )?;
    }
    if inserted {
        current_revisions::recompute(conn, BTreeSet::from([Entity::Alternate.key(&v.root)]))?;
    }
    Ok(UserOutcome { id, repeat: false })
}

pub fn capture(conn: &Connection, _request: &UserRequest, counter: i64) -> Result<AlternateEffect> {
    let mut effect = AlternateEffect::default();
    rows::visit(conn, "WHERE commit_number=?1", Some(counter), |v| {
        rows::parts(conn, &v.id, |p| {
            effect.alternate_parts.push(p);
            Ok(())
        })?;
        effect.alternates.push(v);
        Ok(())
    })?;
    Ok(effect)
}
/// Stores recorded alternates as they are; no stale-base check runs again.
pub(crate) fn insert_facts(
    conn: &Connection,
    effect: &AlternateEffect,
    counter: i64,
) -> Result<BTreeSet<String>> {
    let mut roots = BTreeSet::new();
    for v in &effect.alternates {
        if rows::insert(conn, v, counter)? {
            roots.insert(Entity::Alternate.key(&v.root));
        }
    }
    for p in &effect.alternate_parts {
        rows::insert_part(conn, p)?;
    }
    Ok(roots)
}

/// Check every historical edge before publishing the converted index.
/// Only the conversion sees a complete static population, so it can reuse
/// checked paths even across families with missing predecessors.
pub(crate) fn index_existing(conn: &Connection) -> Result<()> {
    let mut roots = BTreeSet::new();
    let mut checked = BTreeSet::new();
    rows::visit(conn, "", None, |v| {
        rows::check_links(conn, &v, &mut checked).map_err(|error| match error {
            StoreError::Refused(reason) => StoreError::stored_data(format!(
                "inconsistent alternate edge at {}: {reason}",
                reference_string(&v.root, &v.id)
            )),
            error => error,
        })?;
        roots.insert(Entity::Alternate.key(&v.root));
        Ok(())
    })?;
    current_revisions::recompute(conn, roots)
}

impl Reader<'_> {
    pub fn alternate(&self, id: &str) -> Result<Option<Alternate>> {
        rows::get(self.conn()?, id)
    }

    /// Resolve a preferred revision only for sources with alternates. A session
    /// hash streams all its messages, so reuse it within this pinned read.
    pub fn reading_alternate(
        &self,
        source: &polylogue_model::Reference,
        keys: &[String],
        allow_stale: bool,
    ) -> Result<Option<(Alternate, bool)>> {
        let name = source.to_string();
        let conn = self.conn()?;
        if !conn
            .prepare_cached("SELECT 1 FROM authored.alternate WHERE source=?1")?
            .exists([&name])?
        {
            return Ok(None);
        }
        let hash = if let polylogue_model::Reference::Session(session) = source {
            let cached = self.alternate_session.borrow().clone();
            if let Some((id, hash)) = cached
                && &id == session
            {
                hash
            } else {
                let hash = self.reference_hash(source)?;
                self.alternate_session
                    .replace(Some((session.clone(), hash)));
                hash
            }
        } else {
            self.reference_hash(source)?
        };
        let Some(hash) = hash else { return Ok(None) };
        Ok(self
            .selected_alternate(&name, hash, keys, allow_stale)?
            .map(|alternate| {
                let stale = alternate.source_hash != hash;
                (alternate, stale)
            }))
    }

    /// Read just the parts for one body, in the order the author gave them.
    pub fn alternate_parts_for(&self, id: &str, source: &str) -> Result<Vec<AlternatePart>> {
        let mut statement = self.conn()?.prepare_cached("SELECT alternate,position,source,source_hash,relation,body FROM authored.alternate_part WHERE alternate=?1 AND source=?2 ORDER BY position")?;
        let mut rows = statement.query(params![id, source])?;
        let mut parts = Vec::new();
        while let Some(row) = rows.next()? {
            parts.push(rows::part(row)?);
        }
        Ok(parts)
    }

    /// An explicit read may show an earlier source revision. Fresh matches
    /// take precedence within each key; clocks never break an ambiguity.
    pub fn selected_alternate(
        &self,
        source: &str,
        source_hash: BlobHash,
        keys: &[String],
        allow_stale: bool,
    ) -> Result<Option<Alternate>> {
        let conn = self.conn()?;
        let roots: Vec<String> = conn
            .prepare_cached(
                "SELECT DISTINCT root FROM authored.alternate WHERE source=?1 ORDER BY root",
            )?
            .query_map([source], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut candidates = Vec::new();
        // Every current head competes: a root with two heads of the
        // preferred key is ambiguous, as naming that root is.
        for root in roots {
            candidates.extend(heads(conn, &root)?);
        }
        for preference in keys {
            let mut matched: Vec<_> = candidates
                .iter()
                .filter(|v| v.key() == *preference && v.source_hash == source_hash)
                .collect();
            if matched.is_empty() && allow_stale {
                matched = candidates
                    .iter()
                    .filter(|v| v.key() == *preference)
                    .collect();
            }
            if matched.len() > 1 {
                return Err(StoreError::Ambiguous {
                    reference: preference.clone(),
                    candidates: matched
                        .iter()
                        .map(|v| reference_string(&v.root, &v.id))
                        .collect(),
                });
            }
            if let Some(v) = matched.first() {
                return Ok(Some((*v).clone()));
            }
        }
        Ok(None)
    }
}
