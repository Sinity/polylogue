//! Whole immutable authored requests. A local commit is kept distinct from an
//! event Sinex confirmed.
use super::Reader;
use crate::ConnExt as _;
use crate::row::Rows as _;
use crate::{Result, StoreError};
use polylogue_model::{
    Reference, RevisionReference, authored::PreparedRequest, bundle::AuthoredRecord,
};
use rusqlite::Connection;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthoredReadIssue {
    #[error("the selected family needs one current revision")]
    UnresolvedRevision,
    #[error("the selected effect has no kept immutable request association")]
    MissingAssociation,
    #[error("the selected effect has competing immutable request associations")]
    CompetingAssociations,
    #[error("the authored request has no stored positive local commit position")]
    LocalCommitUnavailable,
    #[error("the accepted request has incomplete stored body, outcome or effects")]
    MissingContent,
}

/// A local commit is not a Sinex event and does not show which source wrote it.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthoredRead {
    Local {
        selected: Reference,
        record: Box<AuthoredRecord>,
    },
    Incomplete {
        issue: AuthoredReadIssue,
    },
}

enum Target {
    Annotation {
        id: String,
        root: String,
        selected: Reference,
    },
    Result {
        id: String,
        selected: Reference,
    },
    Delivery {
        id: String,
        selected: Reference,
    },
    Alternate {
        id: String,
        part: Option<u64>,
        selected: Reference,
    },
}
impl Target {
    fn selected(&self) -> &Reference {
        match self {
            Self::Annotation { selected, .. }
            | Self::Result { selected, .. }
            | Self::Delivery { selected, .. }
            | Self::Alternate { selected, .. } => selected,
        }
    }
    fn matches(&self, prepared: &PreparedRequest) -> bool {
        // Each later event of a delivery is a request of its own whose
        // effect carries the delivery again; the delivery's record is the
        // request that created it.
        if matches!(self, Self::Delivery { .. })
            && !matches!(
                prepared.request.write,
                polylogue_model::user::UserWrite::Deliver(_)
                    | polylogue_model::user::UserWrite::Delivered(_)
                    | polylogue_model::user::UserWrite::Send { .. }
            )
        {
            return false;
        }
        self.matches_effect(&prepared.effect)
    }
    fn matches_effect(&self, effect: &polylogue_model::authored::AuthoredEffect) -> bool {
        match self {
            Self::Annotation { id, root, .. } => effect
                .annotations
                .iter()
                .any(|value| value.id == *id && value.root == *root),
            Self::Result { id, .. } => effect.saved_rows.iter().any(|value| value.id == *id),
            Self::Delivery { id, .. } => effect
                .deliveries
                .iter()
                .any(|value| value.delivery.id == *id),
            Self::Alternate { id, part, .. } => match part {
                None => effect
                    .alternates
                    .alternates
                    .iter()
                    .any(|value| value.id == *id),
                Some(part) => effect
                    .alternates
                    .alternate_parts
                    .iter()
                    .any(|value| value.alternate == *id && value.n == *part),
            },
        }
    }
    /// The requests that can have written the record: those of its commit,
    /// since a request and its records are written together. An annotation
    /// first imported on its own is at an earlier commit than its request,
    /// which its ID names.
    fn candidates(&self, conn: &Connection) -> Result<Vec<String>> {
        let (table, id) = match self {
            Self::Annotation { id, .. } => ("annotation", id),
            Self::Result { id, .. } => ("saved_result", id),
            Self::Delivery { id, .. } => ("delivery", id),
            Self::Alternate { id, .. } => ("alternate", id),
        };
        // One request's annotations are `REQUEST`, or `REQUEST.N` for several.
        let named = id
            .rsplit_once('.')
            .map_or(id.as_str(), |(request, _)| request);
        conn.values(
            &format!(
                "SELECT id FROM authored.request
                 WHERE commit_number=(SELECT commit_number FROM authored.{table} WHERE id=?1)
                 UNION SELECT id FROM authored.request WHERE id IN (?1,?2)"
            ),
            [id.as_str(), named],
        )
    }
}

impl Reader<'_> {
    /// Expands a selected authored effect only to its original whole request.
    /// In primary mode the record stays incomplete until Sinex supplies all of it.
    pub fn authored_record(&self, reference: &Reference) -> Result<Option<AuthoredRead>> {
        if !matches!(
            reference,
            Reference::Request(_)
                | Reference::Annotation(_)
                | Reference::Result { .. }
                | Reference::Delivery(_)
                | Reference::Alternate { .. }
        ) {
            return Err(StoreError::ReferenceUnavailable {
                reference: reference.to_string(),
                reason: "reference has no authored request grain".into(),
            });
        }
        self.conn()?;
        if let Reference::Request(id) = reference {
            let result = self.whole_authored_request(id);
            self.check()?;
            return result;
        }
        let target = match self.authored_target(reference)? {
            Ok(Some(target)) => target,
            Ok(None) => return Ok(None),
            Err(issue) => return Ok(Some(AuthoredRead::Incomplete { issue })),
        };
        let conn = self.conn()?;
        let mut found = None;
        for id in target.candidates(conn)? {
            self.check()?;
            let Some(request) = self.user_request(&id)? else {
                continue;
            };
            let Some(prepared) = crate::authored_records::stored_request(conn, &request.id)? else {
                continue;
            };
            if target.matches(&prepared) {
                if found.is_some() {
                    return Ok(Some(AuthoredRead::Incomplete {
                        issue: AuthoredReadIssue::CompetingAssociations,
                    }));
                }
                found = Some(prepared);
            }
        }
        let Some(prepared) = found else {
            return Ok(Some(AuthoredRead::Incomplete {
                issue: AuthoredReadIssue::MissingAssociation,
            }));
        };
        let commit: i64 = conn.scalar(
            "SELECT commit_number FROM authored.request WHERE id=?1",
            [&prepared.request.id],
        )?;
        if commit <= 0 {
            return Ok(Some(AuthoredRead::Incomplete {
                issue: AuthoredReadIssue::LocalCommitUnavailable,
            }));
        }
        let record = AuthoredRecord {
            reference: format!("request:{}", prepared.request.id),
            commit: commit as u64,
            prepared,
        };
        self.conn()?;
        Ok(Some(AuthoredRead::Local {
            selected: target.selected().clone(),
            record: Box::new(record),
        }))
    }

    fn whole_authored_request(&self, id: &str) -> Result<Option<AuthoredRead>> {
        let conn = self.conn()?;
        let commit: Option<i64> = conn.scalar_optional(
            "SELECT commit_number FROM authored.request WHERE id=?1",
            [id],
        )?;
        let Some(commit) = commit else {
            self.check()?;
            return Ok(None);
        };
        if commit <= 0 {
            self.check()?;
            return Ok(Some(AuthoredRead::Incomplete {
                issue: AuthoredReadIssue::LocalCommitUnavailable,
            }));
        }
        let selected = Reference::Request(id.into());
        let reference = selected.to_string();
        let Some(prepared) = crate::authored_records::portable_request(conn, id)? else {
            return Ok(Some(AuthoredRead::Incomplete {
                issue: AuthoredReadIssue::MissingContent,
            }));
        };
        self.check()?;
        Ok(Some(AuthoredRead::Local {
            selected,
            record: Box::new(AuthoredRecord {
                reference,
                commit: commit as u64,
                prepared,
            }),
        }))
    }

    fn authored_target(
        &self,
        reference: &Reference,
    ) -> Result<std::result::Result<Option<Target>, AuthoredReadIssue>> {
        let conn = self.conn()?;
        Ok(Ok(match reference {
            Reference::Annotation(revision) => {
                let Some(id) = &revision.revision else {
                    return Ok(Err(AuthoredReadIssue::UnresolvedRevision));
                };
                if !conn
                    .prepare_cached("SELECT 1 FROM authored.annotation WHERE id=?1 AND root=?2")?
                    .exists(rusqlite::params![id, revision.root])?
                {
                    return Ok(Ok(None));
                }
                let pinned = RevisionReference::exact(revision.root.clone(), id.clone());
                let selected = Reference::Annotation(pinned);
                Some(Target::Annotation {
                    id: id.clone(),
                    root: revision.root.clone(),
                    selected,
                })
            }

            Reference::Result { id, .. } => {
                if !conn
                    .prepare_cached("SELECT 1 FROM authored.saved_result WHERE id=?1")?
                    .exists([id])?
                {
                    return Ok(Ok(None));
                }
                Some(Target::Result {
                    id: id.clone(),
                    selected: reference.clone(),
                })
            }
            Reference::Delivery(id) => {
                if !conn
                    .prepare_cached("SELECT 1 FROM authored.delivery WHERE id=?1")?
                    .exists([id])?
                {
                    return Ok(Ok(None));
                }
                Some(Target::Delivery {
                    id: id.clone(),
                    selected: reference.clone(),
                })
            }
            Reference::Alternate { revision, part } => {
                let Some(id) = &revision.revision else {
                    return Ok(Err(AuthoredReadIssue::UnresolvedRevision));
                };
                let Some(alternate) = self
                    .alternate(id)?
                    .filter(|alternate| alternate.root == revision.root)
                else {
                    return Ok(Ok(None));
                };
                Some(Target::Alternate {
                    id: alternate.id,
                    part: *part,
                    selected: reference.clone(),
                })
            }
            _ => {
                return Err(StoreError::ReferenceUnavailable {
                    reference: reference.to_string(),
                    reason: "reference has no authored request grain".into(),
                });
            }
        }))
    }
}
