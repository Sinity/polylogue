//! A member names a session, optionally on a particular page. A fork is a
//! separate participant. Only recorded continuations and resumes follow it.
use super::*;
use polylogue_model::SessionId;
use std::collections::BTreeMap;

impl crate::Reader<'_> {
    /// Resolve an alias without its leading @. Only a bracketed send supplies
    /// the sender whose pages take precedence over the global alias.
    pub fn member_session(&self, alias: &str, sender: Option<&SessionId>) -> Result<SessionId> {
        let conn = self.conn()?;
        let ids:Vec<String>=conn.values(
            "SELECT a.id FROM authored.annotation a
             JOIN authored.revision_standing s ON s.kind='annotation' AND s.id=a.id AND s.state='current'
             WHERE a.kind='member' AND (a.key=?1 OR ?2)",params![alias,sender.is_some()])?;
        let mut shared = BTreeSet::new();
        let mut members = Vec::new();
        for id in ids {
            let member = get(conn, &id)?
                .ok_or_else(|| StoreError::stored_data("current member is missing"))?;
            let Some(Reference::Session(session)) = member.fact.about().next() else {
                return Err(StoreError::stored_data("member has no session"));
            };
            let pages: BTreeSet<_> = member
                .fact
                .links
                .iter()
                .filter_map(|link| match (&link.role, &link.reference) {
                    (LinkRole::MemberOf, Reference::Page(page)) => Some(page.root.clone()),
                    _ => None,
                })
                .collect();
            let matches = member.fact.key.as_deref() == Some(alias);
            if !matches && pages.is_empty() {
                continue;
            }
            let current = self
                .latest_continuation(session)?
                .unwrap_or_else(|| session.clone());
            if sender == Some(&current) {
                shared.extend(pages.iter().cloned());
            }
            if matches {
                members.push((pages, current));
            }
        }
        let mut choices: [BTreeMap<String, SessionId>; 3] = Default::default();
        for (pages, session) in members {
            let priority = if !pages.is_disjoint(&shared) {
                0
            } else if pages.is_empty() {
                1
            } else {
                2
            };
            choices[priority].insert(Reference::Session(session.clone()).to_string(), session);
        }
        let Some(candidates) = choices.into_iter().find(|group| !group.is_empty()) else {
            return Err(StoreError::NotFound(format!("@{alias}")));
        };
        if candidates.len() > 1 {
            return Err(StoreError::Ambiguous {
                reference: format!("@{alias}"),
                candidates: candidates.into_keys().collect(),
            });
        }
        candidates
            .into_values()
            .next()
            .ok_or_else(|| StoreError::NotFound(format!("@{alias}")))
    }
}
