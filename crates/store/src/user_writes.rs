//! The authored writer applies each new request in one transaction: it
//! resolves what the request changes, then stores that change with the request
//! ([`crate::authored_records::commit`]). An assertion can refer to earlier
//! assertions in the same request, so annotations alone are stored as each is
//! resolved. Immutable questions needed by these facts go to the independent
//! query writer before the authored transaction commits.
//!
//! Every write carries a client request ID. The same ID with the same
//! intent writes nothing and returns what the first write created; the
//! same ID with other intent is refused as a conflict.

mod save;
use crate::{Result, StoreError};
use polylogue_model::authored::{AuthoredEffect, PreparedRequest};

use polylogue_model::user::{UserOutcome, UserRequest, UserWrite};

/// Runtime completion, distinct from the immutable stored outcome schema.
#[derive(Debug)]
pub struct WriteResult {
    pub outcome: UserOutcome,
    pub save: Option<polylogue_model::user::SaveReport>,
    /// Exact annotation revisions created by the accepted write, including on retry.
    pub written: Vec<polylogue_model::Reference>,
    /// Resolved tag targets absent from the original accepted write's effects.
    pub already: Vec<polylogue_model::Reference>,
    /// For a revise request, the bases no revision names: refused as stale.
    pub unrevised: Option<Vec<polylogue_model::RevisionReference>>,
}
impl WriteResult {
    pub(crate) fn recorded(
        prepared: &polylogue_model::authored::PreparedRequest,
        outcome: UserOutcome,
    ) -> Result<Self> {
        let save =
            match &prepared.request.write {
                UserWrite::Save(save) => Some(save.outcomes.clone().ok_or_else(|| {
                    StoreError::internal("accepted Save has no resolved outcomes")
                })?),
                _ => None,
            };
        Ok(Self {
            outcome,
            save,
            already: Self::already(&prepared.request, &prepared.effect),
            unrevised: Self::unrevised(&prepared.request, &prepared.effect),
            written: if matches!(prepared.request.write, UserWrite::MarkSeen { .. }) {
                Vec::new()
            } else {
                Self::references(&prepared.effect)
            },
        })
    }
    fn unrevised(
        request: &UserRequest,
        effect: &polylogue_model::authored::AuthoredEffect,
    ) -> Option<Vec<polylogue_model::RevisionReference>> {
        let UserWrite::ReviseAnnotations { bases, .. } = &request.write else {
            return None;
        };
        let revised: std::collections::BTreeSet<_> = effect
            .annotations
            .iter()
            .flat_map(|fact| &fact.links)
            .filter(|link| link.role == polylogue_model::annotation::LinkRole::Revises)
            .filter_map(|link| match &link.reference {
                polylogue_model::Reference::Annotation(base) => Some(base),
                _ => None,
            })
            .collect();
        let unrevised = bases
            .iter()
            .filter(|base| !revised.contains(base))
            .cloned()
            .collect();
        Some(unrevised)
    }
    fn already(
        request: &UserRequest,
        effect: &polylogue_model::authored::AuthoredEffect,
    ) -> Vec<polylogue_model::Reference> {
        let UserWrite::AssertQuery {
            annotation,
            resolved,
            ..
        } = &request.write
        else {
            return Vec::new();
        };
        if annotation.kind != polylogue_model::annotation::AnnotationKind::Tag {
            return Vec::new();
        }
        let written: std::collections::BTreeSet<_> = effect
            .annotations
            .iter()
            .flat_map(|fact| fact.about())
            .collect();
        resolved
            .iter()
            .filter(|target| !written.contains(target))
            .cloned()
            .collect()
    }
    fn references(
        effect: &polylogue_model::authored::AuthoredEffect,
    ) -> Vec<polylogue_model::Reference> {
        effect
            .annotations
            .iter()
            .map(|fact| {
                polylogue_model::Reference::Annotation(polylogue_model::RevisionReference::exact(
                    fact.root.clone(),
                    fact.id.clone(),
                ))
            })
            .collect()
    }
}

/// Trusted inputs prepared outside the serialized request and its retry
/// identity. A client cannot supply the proof of a stored browser frame.
#[derive(Debug, Clone)]
pub struct PreparationContext {
    bindings: polylogue_query::Bindings,
    pub(crate) submission: Option<crate::chat_turns::VerifiedSubmission>,
}
impl PreparationContext {
    pub fn new(origins: Vec<String>) -> Self {
        Self {
            submission: None,
            bindings: polylogue_query::Bindings {
                origins,
                ..Default::default()
            },
        }
    }
    pub(crate) fn bindings(&self) -> &polylogue_query::Bindings {
        &self.bindings
    }
}

pub(crate) struct Preparation<'a> {
    pub reused_page: Option<&'a str>,
    pub submission: Option<&'a crate::chat_turns::VerifiedSubmission>,
    pub saved: Option<crate::annotations::SavedPreparation<'a>>,
}
impl<'a> Preparation<'a> {
    pub(crate) fn plain(saved: Option<crate::annotations::SavedPreparation<'a>>) -> Self {
        Self {
            reused_page: None,
            submission: None,
            saved,
        }
    }
}

/// A new UUIDv7 for a request.
pub fn new_request_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

/// Only the authored writer may turn one of these selections into payloads.
/// `Begin` spends an external attempt, including one whose reply is lost.
pub enum Mailbox {
    Mail {
        anchor: Option<String>,
        /// Earlier claims whose hook states that their answer never reached
        /// it. What they took is given again unless it is known to have
        /// arrived or to be closed.
        unanswered: Vec<String>,
    },
    Standing {
        tool: String,
        input: serde_json::Value,
    },
    Close {
        expected: Vec<String>,
        reason: polylogue_model::delivery::NotSentReason,
    },
    BeginInbox {
        id: String,
        anchor: Option<String>,
    },
    BeginResume {
        id: String,
    },
    Transfer {
        id: String,
    },
    /// Gives a held message its route, unless a hook took it meanwhile:
    /// then nothing is changed.
    Route {
        id: String,
        channel: polylogue_model::live::channel::Channel,
    },
}

pub struct MailRequest {
    pub session: polylogue_model::SessionId,
    pub action: Mailbox,
}

#[derive(Default)]
pub struct Taken {
    pub mail: Vec<(String, String)>,
    pub permission: Option<(String, bool, Option<String>)>,
    pub changed: Vec<String>,
    pub still_pending: bool,
    /// The unanswered claims that had been recorded.
    pub settled: Vec<String>,
}

pub struct TranscriptWatch {
    pub session: String,
    pub delivery: String,
    pub channel: String,
    pub anchor: String,
}

// Only an explicit hook route can take mail. The first irreversible
// attempt spends the delivery even if all it established was uncertainty.
const AVAILABLE: &str = "d.execution='live' AND d.recipient_kind='session'
    AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery=d.id
                    AND e.outcome NOT IN ('used','routed'))";
/// Where a delivery was routed last after it was accepted: a channel, or
/// `held` until its session's live state is settled.
macro_rules! routed {
    () => {
        "(SELECT coalesce(e.channel,'held') FROM authored.delivery_event e WHERE e.delivery=d.id
          AND e.outcome='routed' ORDER BY e.commit_number DESC LIMIT 1)"
    };
}
const QUEUED: &str = concat!("d.event='message' AND ", routed!(), "='resume'");
const HELD: &str = concat!("d.event='message' AND ", routed!(), "='held'");
/// What the session's hook may take.
const MAIL: &str = concat!(
    "d.event IN ('message','notice') AND coalesce(",
    routed!(),
    ",d.channel) IN ('hook','held')"
);

/// Read only IDs for settlement. The writer rechecks eligibility under
/// its write lock and never closes a newer commit.
pub(crate) fn pending(
    conn: &rusqlite::Connection,
    resumes: bool,
    sessions: Option<&[polylogue_model::SessionId]>,
) -> Result<Vec<(String, String)>> {
    let route = if resumes { QUEUED } else { MAIL };
    let scope = if sessions.is_some() {
        "d.recipient_id IN (SELECT value FROM json_each(?1))"
    } else {
        "d.recipient_id IS NOT NULL AND ?1 IS NULL"
    };
    let names = sessions
        .map(|ids| serde_json::to_string(&ids.iter().map(ToString::to_string).collect::<Vec<_>>()))
        .transpose()?;
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT d.recipient_id,d.id FROM authored.delivery d WHERE {AVAILABLE} AND {route}
         AND {scope} ORDER BY d.recipient_id,d.at,d.id"
    ))?;
    Ok(stmt
        .query_map([names], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?)
}

impl Taken {
    /// Adds what the claim `claim` took for `session` and no hook handed
    /// over. All events of one claim carry the time of its request.
    fn take_again(
        &mut self,
        conn: &rusqlite::Connection,
        session: &str,
        claim: &str,
    ) -> Result<()> {
        let Some(stored) = crate::authored_records::stored_request(conn, claim)? else {
            return Ok(());
        };
        self.settled.push(claim.to_owned());
        let mut stmt = conn.prepare_cached(&format!(
            "SELECT d.id,d.body FROM authored.delivery d WHERE d.recipient_kind='session'
             AND d.recipient_id=?1 AND {MAIL}
             AND EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery=d.id
                         AND e.outcome='unknown' AND e.channel='hook' AND e.at=?2)
             AND NOT EXISTS (SELECT 1 FROM authored.delivery_event e WHERE e.delivery=d.id
                         AND e.outcome NOT IN ('unknown','tracking','used','routed'))
             ORDER BY d.at,d.id"
        ))?;
        let mut rows = stmt.query(rusqlite::params![session, stored.request.at.unix_ms()])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if !self.changed.contains(&id) {
                let text = crate::encoding::unpack_text(&row.get::<_, Vec<u8>>(1)?)?;
                self.mail.push((id.clone(), text));
                self.changed.push(id);
            }
        }
        Ok(())
    }
}

impl MailRequest {
    pub(crate) fn select(&self, conn: &rusqlite::Connection) -> Result<Taken> {
        let session = self.session.to_string();
        let mut taken = Taken::default();
        match &self.action {
            Mailbox::Standing { tool, input } => {
                let mut stmt = conn.prepare_cached(&format!(
                    "SELECT d.id,d.control FROM authored.delivery d WHERE d.recipient_id=?1
                     AND d.event='control' AND d.channel='hook' AND {AVAILABLE} ORDER BY d.at,d.id"
                ))?;
                let mut rows = stmt.query([&session])?;
                while let Some(row) = rows.next()? {
                    if let polylogue_model::delivery::Control::Answer {
                        standing: true,
                        approve,
                        text,
                        tool: Some(asked),
                        input: value,
                        ..
                    } = serde_json::from_str(&row.get::<_, String>(1)?)?
                        && asked == *tool
                        && value == *input
                    {
                        let id: String = row.get(0)?;
                        taken.changed.push(id.clone());
                        taken.permission = Some((id, approve, text));
                        break;
                    }
                }
            }
            Mailbox::Mail { .. } | Mailbox::Close { .. } => {
                let expected = match &self.action {
                    Mailbox::Close { expected, .. } => {
                        Some(expected.iter().collect::<std::collections::BTreeSet<_>>())
                    }
                    _ => None,
                };
                if let Mailbox::Mail { unanswered, .. } = &self.action {
                    for claim in unanswered {
                        taken.take_again(conn, &session, claim)?;
                    }
                }
                let body = if expected.is_some() { "NULL" } else { "d.body" };
                let mut stmt = conn.prepare_cached(&format!(
                    "SELECT d.id,{body} FROM authored.delivery d WHERE d.recipient_id=?1 AND {AVAILABLE}
                     AND {MAIL} ORDER BY d.at,d.id"
                ))?;
                let mut rows = stmt.query([&session])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    if let Some(expected) = &expected {
                        if !expected.contains(&id) {
                            taken.still_pending = true;
                            continue;
                        }
                    } else {
                        taken.mail.push((
                            id.clone(),
                            crate::encoding::unpack_text(&row.get::<_, Vec<u8>>(1)?)?,
                        ));
                    }
                    taken.changed.push(id);
                }
            }
            Mailbox::Route { id, .. } => {
                if conn
                    .prepare_cached(&format!(
                        "SELECT 1 FROM authored.delivery d WHERE d.recipient_id=?1 AND d.id=?2
                         AND {AVAILABLE} AND {HELD}"
                    ))?
                    .exists([&session, id])?
                {
                    taken.changed.push(id.clone());
                }
            }
            Mailbox::BeginInbox { id, .. }
            | Mailbox::BeginResume { id }
            | Mailbox::Transfer { id } => {
                let route = if matches!(self.action, Mailbox::BeginInbox { .. }) {
                    concat!(
                        "d.event='message' AND coalesce(",
                        routed!(),
                        ",d.channel)='inbox'"
                    )
                } else {
                    QUEUED
                };
                if !conn
                    .prepare_cached(&format!(
                        "SELECT 1 FROM authored.delivery d WHERE d.recipient_id=?1 AND d.id=?2
                     AND {AVAILABLE} AND {route}"
                    ))?
                    .exists([&session, id])?
                {
                    return Err(StoreError::Conflict(id.clone()));
                }
                taken.changed.push(id.clone());
            }
        }
        Ok(taken)
    }

    pub(crate) fn facts(&self) -> Vec<polylogue_model::authored::DeliveryFacts> {
        use polylogue_model::{DeliveryOutcome, authored::DeliveryFacts, live::channel::Channel};
        let (channel, detail, anchor) = match &self.action {
            Mailbox::Close { reason, .. } => {
                return vec![DeliveryFacts::not_sent(reason.clone(), None)];
            }
            Mailbox::Transfer { .. } => {
                return vec![DeliveryFacts::new(
                    DeliveryOutcome::Routed,
                    Some(Channel::Hook),
                    "unstarted resume transferred to the session hook",
                )];
            }
            Mailbox::Route { channel, .. } => {
                return vec![DeliveryFacts::new(
                    DeliveryOutcome::Routed,
                    Some(*channel),
                    "the session's live state is settled",
                )];
            }
            Mailbox::BeginResume { .. } => (Channel::Resume, "resume launch claimed", None),
            Mailbox::BeginInbox { anchor, .. } => (
                Channel::Inbox,
                "inbox submission claimed, with no acknowledgement",
                anchor.as_ref(),
            ),
            Mailbox::Mail { anchor, .. } => (
                Channel::Hook,
                "claimed by the session's hook; its receipt has not arrived",
                anchor.as_ref(),
            ),
            Mailbox::Standing { .. } => (
                Channel::Hook,
                "permission claimed by the session's hook",
                None,
            ),
        };
        let mut events = vec![DeliveryFacts::new(
            DeliveryOutcome::Unknown,
            Some(channel),
            detail,
        )];
        if let Some(anchor) = anchor {
            events.push(DeliveryFacts::new(
                DeliveryOutcome::Tracking,
                Some(channel),
                anchor,
            ));
        }
        events
    }
}

/// A request's time as the rows it makes store it, in Unix milliseconds. The
/// request itself keeps its full timestamp and retry identity.
pub(crate) fn stored_time(at: polylogue_model::Timestamp) -> polylogue_model::Timestamp {
    polylogue_model::Timestamp::from_unix_ms(at.unix_ms())
        .expect("a stored millisecond timestamp remains representable")
}

/// The deliveries a request carries whole, with the events it records on
/// them. They need no target selection and no readback to fix their effect.
pub(crate) fn literal_deliveries(
    r: &UserRequest,
) -> Vec<polylogue_model::authored::DeliveryChange> {
    use polylogue_model::authored::{DeliveryChange, DeliveryEvent, DeliveryFacts, DeliveryRecord};
    let at = stored_time(r.at);
    let change =
        |id: String, delivery: &polylogue_model::user::Delivery, added_events| DeliveryChange {
            delivery: DeliveryRecord {
                signal: None,
                id,
                prepared: delivery.clone(),
                at,
                events: Vec::new(),
            },
            added_events,
        };
    match &r.write {
        UserWrite::Send { deliveries, .. } => deliveries
            .iter()
            .enumerate()
            .map(|(n, delivery)| change(UserWrite::sent_id(&r.id, n), delivery, Vec::new()))
            .collect(),
        UserWrite::Deliver(delivery) => vec![change(r.id.clone(), delivery, Vec::new())],
        UserWrite::Delivered(delivery) => vec![change(
            r.id.clone(),
            delivery,
            vec![DeliveryEvent {
                request: r.id.clone(),
                at,
                facts: DeliveryFacts::new(
                    polylogue_model::DeliveryOutcome::Delivered,
                    Some(polylogue_model::live::channel::Channel::Hook),
                    "written to the harness hook output",
                ),
            }],
        )],
        _ => Vec::new(),
    }
}

/// Applies one new request in `tx`, which the writer commits. `seq` is the
/// authored.db commit number of this transaction; `original` is the
/// preparation connection (the index with inputs.db, authored.db and
/// queries.db attached read-only) the request's references resolve against.
pub(crate) fn apply_resolving(
    tx: &rusqlite::Connection,
    original: &rusqlite::Connection,
    r: &UserRequest,
    seq: i64,
    preparation: Preparation<'_>,
) -> Result<WriteResult> {
    let (prepared, saved) = resolve(tx, original, r, seq, preparation)?;
    if !matches!(r.write, UserWrite::MarkSeen { .. }) || !prepared.outcome.repeat {
        crate::authored_records::commit(tx, &prepared, saved, seq)?;
    }
    WriteResult::recorded(&prepared, prepared.outcome.clone())
}

/// What the request changes, decided against the records `tx` holds. Nothing
/// but its annotations is stored yet.
fn resolve<'a>(
    tx: &rusqlite::Connection,
    original: &rusqlite::Connection,
    r: &'a UserRequest,
    seq: i64,
    preparation: Preparation<'_>,
) -> Result<(PreparedRequest, Option<crate::selection::SavedParts<'a>>)> {
    let at = r.at.unix_ms();
    let hash = |reference: &polylogue_model::Reference| {
        if !reference.holds_text() {
            return Ok(None);
        }
        use crate::reference::LinkHash;
        match crate::reference::link_hash(original, tx, reference) {
            Ok(LinkHash::Text(hash)) => Ok(Some(hash)),
            Ok(LinkHash::Missing | LinkHash::NotApplicable) => Ok(None),
            // What is named exists. Only the hash of its text is unknown.
            Err(StoreError::ReferenceUnavailable { .. }) if reference.names_whole() => Ok(None),
            Err(error) => Err(error),
        }
    };
    let quote = |reference: &polylogue_model::Reference| {
        crate::reference::link_quote(original, tx, reference)
    };
    let reading = |reference: &polylogue_model::Reference| {
        crate::reference::reading_version(original, reference)
    };
    let mut saved = preparation.saved;
    let mut resolve_saved = |input: crate::annotations::SavedInput<'_>| {
        saved
            .as_mut()
            .ok_or_else(|| StoreError::ReferenceUnavailable {
                reference: format!("request:{}", r.id),
                reason: "trusted saved-query preparation context is missing".into(),
            })?
            .resolve(input)
    };
    let mut accepted = r.clone();
    let mut decoded = None;
    let mut effect = AuthoredEffect {
        deliveries: literal_deliveries(r),
        ..AuthoredEffect::default()
    };
    for change in &effect.deliveries {
        // This request makes the IDs, so a stored one is another request's.
        if crate::authored_records::delivery_stored(tx, &change.delivery)? {
            return Err(StoreError::Conflict(change.delivery.id.clone()));
        }
    }
    let context = crate::annotations::WriteContext {
        request: r,
        counter: seq,
        hash: &hash,
        pin: &|reference, written| {
            crate::reference::citation::pin(original, tx, reference, written)
        },
        quote: &quote,
        reading: &reading,
        facts: &mut effect.annotations,
        reused_page: preparation.reused_page,
    };
    let own = || UserOutcome {
        id: r.id.clone(),
        repeat: false,
    };
    let of = |id: &str| UserOutcome {
        id: id.to_owned(),
        repeat: false,
    };
    let outcome = match &r.write {
        UserWrite::MarkSeen { marks } => {
            let author = r.authorship.author.to_string();
            let statements = crate::annotations::seen::advancing(tx, original, &author, marks)?
                .into_iter()
                .map(|mark| {
                    Ok(polylogue_model::annotation::NewAnnotation {
                        kind: polylogue_model::annotation::AnnotationKind::Seen,
                        key: Some(mark.target),
                        value: Some(serde_json::to_value(
                            polylogue_model::annotation::values::Seen {
                                position: polylogue_model::annotation::values::SeenPosition {
                                    item: mark.item,
                                    at: mark.at.to_string(),
                                },
                            },
                        )?),
                        valid_until: None,
                        links: Vec::new(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if statements.is_empty() {
                // No request or revision to record.
                UserOutcome {
                    repeat: true,
                    ..own()
                }
            } else {
                crate::annotations::write_preparing(tx, &statements, context, &mut resolve_saved)?
            }
        }
        UserWrite::Save(selected) => {
            let (report, kept, parts) = save::resolve(tx, selected, context, &mut resolve_saved)?;
            decoded = Some(parts);
            if let UserWrite::Save(save) = &mut accepted.write {
                save.outcomes = Some(report);
            }
            effect.saved_rows.push(kept);
            own()
        }
        UserWrite::ResolveLine { .. } | UserWrite::Deliver(_) | UserWrite::Delivered(_) => own(),
        UserWrite::Assert { annotations } => {
            crate::annotations::write_preparing(tx, annotations, context, &mut resolve_saved)?
        }
        UserWrite::AssertQuery {
            annotation,
            resolved,
            ..
        } => {
            use polylogue_model::annotation::{LinkRole, NewAnnotationLink};
            if annotation
                .links
                .iter()
                .any(|link| link.role == LinkRole::About)
            {
                return Err(polylogue_model::Reason::QueryAnnotationAboutLinks {}.into());
            }
            // One deliberate write of a single-valued mark revises it; a bulk
            // write over several rows never does. Systematic labelling goes
            // through a field, whose slot includes its author.
            if annotation.kind.spec().single_valued_mark() && resolved.len() > 1 {
                return Err(polylogue_model::Reason::SingleValuedBulk {
                    kind: annotation.kind.as_str().into(),
                    rows: resolved.len(),
                }
                .into());
            }
            let mut targets = std::collections::BTreeSet::new();
            let mut statements = Vec::with_capacity(resolved.len());
            for reference in resolved {
                if !targets.insert(reference) {
                    return Err(StoreError::internal(
                        "a query annotation contains duplicate resolved targets",
                    ));
                }
                let mut statement = annotation.clone();
                statement.links.push(NewAnnotationLink {
                    role: LinkRole::About,
                    reference: reference.clone(),
                });
                statements.push(statement);
            }
            if statements.is_empty() {
                own()
            } else {
                let mut outcome = crate::annotations::write_preparing(
                    tx,
                    &statements,
                    context,
                    &mut resolve_saved,
                )?;
                if annotation.kind == polylogue_model::annotation::AnnotationKind::Tag {
                    // Every tag can already exist while this request is new.
                    outcome.repeat = false;
                }
                outcome
            }
        }
        UserWrite::ReviseAnnotations {
            bases,
            patch,
            patches,
            additions,
        } => crate::annotations::revise_preparing(
            tx,
            bases,
            patch,
            patches,
            additions,
            context,
            &mut resolve_saved,
        )?,
        UserWrite::WithdrawAnnotations { targets, reason } => {
            use polylogue_model::annotation::{
                AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink,
            };
            let targets = save::withdrawal_targets(tx, targets)?;
            let statement = NewAnnotation {
                kind: AnnotationKind::Withdrawal,
                key: None,
                value: reason
                    .as_ref()
                    .map(|reason| serde_json::Value::String(reason.clone())),
                valid_until: None,
                links: targets
                    .iter()
                    .map(|reference| NewAnnotationLink {
                        role: LinkRole::Withdraws,
                        reference: reference.clone(),
                    })
                    .collect(),
            };
            crate::annotations::write_preparing(tx, &[statement], context, &mut resolve_saved)?
        }
        UserWrite::NoticeCommit(commit) => {
            effect = crate::notices::resolve(tx, r, commit)?;
            own()
        }
        UserWrite::Alternate { alternate } => {
            let (id, alternates) = crate::alternates::resolve(tx, r, alternate, seq)?;
            effect.alternates = alternates;
            of(&id)
        }
        UserWrite::Send { deliveries, .. } if deliveries.is_empty() => {
            return Err(StoreError::Invalid("a message needs a recipient".into()));
        }
        UserWrite::Send { message, .. } => crate::annotations::write_preparing(
            tx,
            std::slice::from_ref(&**message),
            context,
            &mut resolve_saved,
        )?,
        UserWrite::DeliveryEvent {
            delivery,
            outcome,
            channel,
            reason,
            detail,
        } => {
            let known = crate::authored_records::prepared_delivery(tx, delivery)?
                .ok_or_else(|| StoreError::NotFound(format!("delivery {delivery}")))?;
            effect
                .deliveries
                .push(polylogue_model::authored::DeliveryChange {
                    delivery: known,
                    added_events: vec![polylogue_model::authored::DeliveryEvent {
                        request: r.id.clone(),
                        at: stored_time(r.at),
                        facts: polylogue_model::authored::DeliveryFacts {
                            outcome: *outcome,
                            channel: *channel,
                            reason: reason.clone(),
                            detail: detail.clone(),
                            chat: None,
                        },
                    }],
                });
            of(delivery)
        }
        UserWrite::ChatClaim { by } => {
            let change = crate::chat_turns::claim(tx, by, r)?;
            let outcome = of(&change.delivery.id);
            effect.deliveries.push(change);
            outcome
        }
        UserWrite::ChatUpdate { delivery, .. } => {
            let change = crate::chat_turns::report(tx, r, preparation.submission)?;
            effect.deliveries.push(change);
            of(delivery)
        }
        UserWrite::ChatDecide {
            delivery,
            approve,
            by,
            detail,
        } => {
            let change =
                crate::chat_turns::decide(tx, delivery, *approve, by, detail.as_deref(), r)?;
            effect.deliveries.push(change);
            of(delivery)
        }
        UserWrite::ChatDecideConversation {
            session,
            approve,
            by,
            detail,
        } => {
            let held = crate::chat_turns::held_turn(tx, session, at)?.id;
            let change = crate::chat_turns::decide(tx, &held, *approve, by, detail.as_deref(), r)?;
            effect.deliveries.push(change);
            of(&held)
        }
        UserWrite::ImportJobStart(new) => {
            let (id, change) = crate::import_jobs::start(tx, new, at, &r.id)?;
            effect.import_jobs.extend(change);
            UserOutcome {
                repeat: id != new.id,
                id,
            }
        }
        UserWrite::ImportJobClaim { by, deferred } => {
            let change = crate::import_jobs::claim(tx, by, deferred, at, &r.id)?;
            let outcome = of(&change.job.id);
            effect.import_jobs.push(change);
            outcome
        }
        UserWrite::ImportJobReport { job, by, report } => {
            let change = crate::import_jobs::report(tx, job, by, report, at, &r.id)?;
            effect.import_jobs.push(change);
            of(job)
        }
        UserWrite::ImportJobCancel { job } => {
            let change = crate::import_jobs::cancel(tx, job, at, &r.id)?;
            effect.import_jobs.push(change);
            of(job)
        }
        UserWrite::SetSetting {
            key,
            value,
            machine,
        } => {
            let value = polylogue_model::settings::parse(
                key,
                value,
                polylogue_model::settings::SettingMode::Standalone,
            )
            .map_err(polylogue_model::Reason::from)?;
            let statement = polylogue_model::annotation::NewAnnotation {
                kind: polylogue_model::annotation::AnnotationKind::Setting,
                key: Some(key.clone()),
                value: Some(serde_json::to_value(
                    polylogue_model::annotation::values::Setting {
                        machine: machine.clone(),
                        value,
                    },
                )?),
                valid_until: None,
                links: Vec::new(),
            };
            crate::annotations::write_preparing(tx, &[statement], context, &mut resolve_saved)?
        }
    };
    // Portable results have always ordered the facts by ID. Per-part
    // outcomes above use placement order, including skipped positions.
    effect.annotations.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    Ok((
        PreparedRequest {
            request: accepted,
            outcome,
            effect,
        },
        decoded,
    ))
}

#[cfg(test)]
pub(crate) mod tests;
