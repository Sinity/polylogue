//! The one annotation write path. Each statement is validated against its
//! kind, then the shared request rules place it: explicit bases must be
//! current, a write without bases goes where its uniqueness slots say, and
//! the writes of one request are numbered and committed together. The stored
//! current-revision index is recomputed for the roots the request affects.
use super::*;
use authored::{Arrival, OnStale, Placed, Plan, Refusal, Refused, Write};
use polylogue_model::Reason;
use polylogue_model::{
    annotation::{AnnotationPatch, Change, NewAnnotation, NewAnnotationLink, values},
    user::{UserOutcome, UserRequest},
};
use std::collections::HashMap;

type Hash<'a> = dyn Fn(&Reference) -> Result<Option<BlobHash>> + 'a;
type Pin<'a> = dyn Fn(&Reference, &str) -> Result<Reference> + 'a;
type QuoteOf<'a> = dyn Fn(&Reference) -> Result<Option<Quote>> + 'a;
type ReadingOf<'a> = dyn Fn(&Reference) -> Result<Option<String>> + 'a;

pub(crate) struct WriteContext<'a> {
    pub request: &'a UserRequest,
    pub counter: i64,
    pub hash: &'a Hash<'a>,
    pub pin: &'a Pin<'a>,
    pub quote: &'a QuoteOf<'a>,
    /// The parser version of a cited message's text now.
    pub reading: &'a ReadingOf<'a>,
    pub facts: &'a mut Vec<AnnotationFact>,
    pub reused_page: Option<&'a str>,
}

fn exact_fact(conn: &Connection, reference: &Reference) -> Result<AnnotationFact> {
    let Reference::Annotation(RevisionReference {
        root,
        revision: Some(id),
    }) = reference
    else {
        return Err(Reason::NotAnExactRevision {
            reference: reference.to_string(),
        }
        .into());
    };
    get(conn, id)?
        .filter(|row| row.fact.root == *root)
        .map(|row| row.fact)
        .ok_or_else(|| StoreError::NotFound(reference.to_string()))
}

/// Check one independent input line before recording a batch. Resolution
/// against other revisions remains the accepting transaction's job.
pub fn check_statement(statement: &NewAnnotation) -> Result<()> {
    let mut prepared = statement.clone();
    text_and_relations(&mut prepared, &|reference, _| Ok(reference.clone()))?;
    shape(&prepared).map(|_| ())
}

fn shape(statement: &NewAnnotation) -> Result<values::Value> {
    statement
        .validate_links()
        .map_err(|error| Reason::BadAnnotationLinks {
            problem: error.to_string(),
        })?;
    let value = values::decode(
        statement.kind,
        statement.key.as_deref(),
        statement.value.as_ref(),
    )
    .map_err(|error| Reason::BadAnnotationValue {
        kind: statement.kind.as_str().into(),
        problem: error.to_string(),
    })?;
    if let values::Value::Comparison(comparison) = &value {
        comparison
            .validate_items(
                statement
                    .links
                    .iter()
                    .filter(|link| link.role == LinkRole::About)
                    .map(|link| &link.reference),
            )
            .map_err(|error| Reason::BadAnnotationValue {
                kind: error.kind,
                problem: error.message,
            })?;
    }
    if let values::Value::Slot(slot) = &value {
        slot.body(
            statement
                .links
                .iter()
                .filter(|link| link.role == LinkRole::About)
                .map(|link| &link.reference),
        )
        .map_err(|error| Reason::BadAnnotationValue {
            kind: statement.kind.as_str().into(),
            problem: error.to_string(),
        })?;
    }
    Ok(value)
}

fn validate_value(
    conn: &Connection,
    request: &UserRequest,
    statement: &mut NewAnnotation,
    live_value: bool,
    saved: &mut SavedResolver<'_>,
    fields: &mut fields::Fields,
) -> Result<values::Value> {
    let mut value = shape(statement)?;
    if let values::Value::Setting(setting) = &mut value {
        **setting = setting
            .as_ref()
            .clone()
            .resolve(
                statement.key.as_deref().expect("setting key checked"),
                &request.machine,
                polylogue_model::settings::SettingMode::Standalone,
            )
            .map_err(Reason::from)?;
        statement.value = Some(serde_json::to_value(setting)?);
    }
    if let values::Value::SavedQuery(value) = &value {
        saved(SavedInput::Stored {
            value,
            changed: live_value,
        })?;
    }
    if let values::Value::FieldValue(answer) = &mut value {
        **answer = fields.fit(conn, statement, answer.as_ref().clone())?;
    }
    Ok(value)
}

fn refusal(kind: &NewAnnotation, refused: Refused<StoreError>) -> StoreError {
    let list = |revisions: Vec<Revision>| -> Vec<String> {
        revisions.iter().map(|r| reference(r).to_string()).collect()
    };
    match refused.refusal {
        Refusal::Stale { base, heads } => StoreError::Stale {
            reference: reference(&base).to_string(),
            current: list(heads),
        },
        Refusal::UnknownBase(base) => StoreError::NotFound(reference(&base).to_string()),
        Refusal::UnknownTarget(target) => {
            StoreError::NotFound(target_reference(&target).to_string())
        }
        Refusal::BasesSpanRoots(_) => Reason::BasesSpanFamilies {}.into(),
        Refusal::Ambiguous { holders } => StoreError::Ambiguous {
            reference: kind
                .key
                .clone()
                .unwrap_or_else(|| kind.kind.as_str().into()),
            candidates: list(holders),
        },
        Refusal::SlotTaken { holders } => Reason::SlotTaken {
            kind: kind.kind.as_str().into(),
            holders: polylogue_model::Names(list(holders)),
        }
        .into(),
        Refusal::Count { declared, written } => crate::StoreError::internal(format!(
            "the request declared {declared} writes and carries {written}"
        )),
        // The plan's key is an encoded graph key, which always names a
        // revision.
        Refusal::Identity(error) => {
            crate::StoreError::internal(format!("an annotation graph key is invalid: {error}"))
        }
        Refusal::Abandoned(write) => {
            crate::StoreError::internal(format!("write {write} of this request was refused"))
        }
        Refusal::Cycle(revision) => Reason::WithdrawalCycle {
            revision: reference(&revision).to_string(),
        }
        .into(),
        Refusal::Links(error) => error,
    }
}

/// Writes statements as one request. A tag about several targets is one
/// write per target, so each target's tag is its own record.
pub(crate) fn write_preparing(
    conn: &Connection,
    statements: &[NewAnnotation],
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<UserOutcome> {
    let mut expanded = Vec::new();
    for statement in statements {
        // Targets a relation names are about-targets of every copy.
        let relations: Vec<&Reference> = statement
            .links
            .iter()
            .filter(|link| link.role.is_relation())
            .map(|link| &link.reference)
            .collect();
        let about = statement
            .links
            .iter()
            .filter(|link| link.role == LinkRole::About && !relations.contains(&&link.reference))
            .count();
        if statement.kind == AnnotationKind::Tag && about > 1 {
            for target in statement.links.iter().filter(|link| {
                link.role == LinkRole::About && !relations.contains(&&link.reference)
            }) {
                let mut single = statement.clone();
                single.links.retain(|link| {
                    link.role != LinkRole::About
                        || link.reference == target.reference
                        || relations.contains(&&link.reference)
                });
                expanded.push(single);
            }
        } else {
            expanded.push(statement.clone());
        }
    }
    let expanded = fields::with_shipped_fields(conn, expanded)?;
    accept(conn, &expanded, true, Stale::Refuse, context, saved).map(|(outcome, _)| outcome)
}

/// Actual placements in statement order, including reused revision identities.
pub(crate) fn write_parts_preparing(
    conn: &Connection,
    statements: &[NewAnnotation],
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<Vec<UserOutcome>> {
    accept(conn, statements, true, Stale::Refuse, context, saved).map(|(_, parts)| parts)
}

fn text_and_relations(
    statement: &mut NewAnnotation,
    pin: &Pin<'_>,
) -> Result<HashMap<Reference, Vec<String>>> {
    let text_links = statement
        .text()
        .map(polylogue_model::markdown::links)
        .transpose()
        .map_err(|error| crate::StoreError::Selection {
            code: match &error {
                polylogue_model::markdown::TextError::NotBuilt { .. } => {
                    polylogue_model::Code::NotBuilt
                }
                _ => polylogue_model::Code::BadValue,
            },
            message: error.to_string(),
        })?
        .unwrap_or_default();
    // These links follow the text, including when an edit clears it.
    statement.links.retain(|link| {
        !matches!(
            link.role,
            LinkRole::Mentions | LinkRole::Cites | LinkRole::Embeds
        )
    });
    let mut span_quotes = HashMap::<Reference, Vec<String>>::new();
    for link in text_links {
        if matches!(
            link.reference,
            Reference::Message(_)
                | Reference::Block { .. }
                | Reference::Document(_)
                | Reference::ToolCall(..)
        ) && !link.quotes.is_empty()
        {
            for written in &link.quotes {
                let reference = pin(&link.reference, written)?;
                if !statement
                    .links
                    .iter()
                    .any(|existing| existing.role == link.role && existing.reference == reference)
                {
                    statement.links.push(NewAnnotationLink {
                        role: link.role,
                        reference,
                    });
                }
            }
            continue;
        }
        if matches!(link.reference, Reference::Span { .. }) && !link.quotes.is_empty() {
            span_quotes
                .entry(link.reference.clone())
                .or_default()
                .extend(link.quotes);
        }
        statement.links.push(NewAnnotationLink {
            role: link.role,
            reference: link.reference,
        });
    }
    // A relation is a statement about the revision it relates to, so it
    // also points `about` it; "everything about X" is then one lookup.
    let relations: Vec<Reference> = statement
        .links
        .iter()
        .filter(|link| link.role.is_relation())
        .map(|link| link.reference.clone())
        .collect();
    for reference in relations {
        if !statement
            .links
            .iter()
            .any(|link| link.role == LinkRole::About && link.reference == reference)
        {
            statement.links.push(NewAnnotationLink {
                role: LinkRole::About,
                reference,
            });
        }
    }
    Ok(span_quotes)
}

/// Only saved definitions and links to current text read the current-revisions
/// index. Placement reads the actual revision graph directly.
fn needs_current(statement: &NewAnnotation) -> bool {
    statement.kind == AnnotationKind::SavedQuery
        || statement.links.iter().any(|link| {
            link.role.uses_text_hash()
                && matches!(
                    &link.reference,
                    Reference::Annotation(RevisionReference { revision: None, .. })
                        | Reference::Span { .. }
                )
        })
}

/// What a verb-written statement whose base is no longer current does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stale {
    /// Refuse the whole request.
    Refuse,
    /// Skip that statement and commit the others; the request is refused
    /// only when every statement was stale. Its ordinal stays unused.
    SkipRow,
}

/// A statement can reuse a revision or propose a new one. The record's
/// header names the exact bases checked against the writer's graph.
struct Resolution {
    part: UserOutcome,
    record: Option<authored::Record<AnnotationFact>>,
    affected: BTreeSet<String>,
}

impl Resolution {
    fn reused(id: String) -> Self {
        Self {
            part: UserOutcome { id, repeat: true },
            record: None,
            affected: BTreeSet::new(),
        }
    }
}

impl WriteContext<'_> {
    /// Resolve against preceding statements in the same transaction. No
    /// annotation, link, standing or receipt is written during this decision.
    fn resolve(
        &self,
        conn: &Connection,
        id: String,
        mut statement: NewAnnotation,
        value: values::Value,
        span_quotes: HashMap<Reference, Vec<String>>,
    ) -> Result<Resolution> {
        let request = self.request;
        pages::bind_links(conn, &mut statement, self.counter)?;
        let unique = statement
            .unique(&value, &request.authorship.author)
            .map_err(|error| Reason::BadAnnotation {
                problem: error.to_string(),
            })?;
        let mut revises = Vec::new();
        let mut withdraws = Vec::new();
        for link in &statement.links {
            match (link.role, &link.reference) {
                (
                    LinkRole::Revises,
                    Reference::Annotation(RevisionReference {
                        root,
                        revision: Some(id),
                    }),
                ) => revises.push(Entity::Annotation.revision(root, id)),
                // Annotations and alternates are separate namespaces: the
                // plan finds each target among the revisions of its own kind.
                (LinkRole::Withdraws, reference) => withdraws.extend(withdrawal_target(reference)),
                _ => {}
            }
        }
        let arrival = Arrival {
            author: request.authorship.author.to_string(),
            via: request.authorship.via.as_str().into(),
            at: request.at.unix_ms(),
            on_stale: match request.authorship.via {
                Channel::Markup | Channel::Import => OnStale::Fork,
                _ => OnStale::Refuse,
            },
        };
        let mut store = StoredLinks::new(conn)?;
        let mut plan = Plan::new(Entity::Annotation.key(&id), 1, arrival, &mut store);
        let (placed, mut planned) = plan
            .add(Write {
                kind: statement.kind.as_str().into(),
                key: statement.key.clone(),
                value: statement.value.clone(),
                body: (),
                revises,
                withdraws,
                unique,
            })
            .and_then(|placed| plan.finish().map(|planned| (placed, planned)))
            .map_err(|error| refusal(&statement, error))?;
        // A captured suggestion must never displace an explicit choice,
        // including a verb committed after the marker reader took its snapshot.
        if request.authorship.via == Channel::Markup
            && statement.kind.spec().single_valued_mark()
            && let Some(record) = planned.records.first()
        {
            for base in &record.header.revises {
                let held = native(&base.rev);
                if get(conn, &held)?.is_some_and(|row| row.fact.via != Channel::Markup) {
                    return Ok(Resolution::reused(held.into_owned()));
                }
            }
        }
        if let Placed::Already { heads } = placed {
            let head = heads.first().expect("an occupied slot has a holder");
            return Ok(Resolution::reused(native(&head.rev).into()));
        }
        let record = planned.records.pop().expect("one placed record");
        let header = &record.header;
        if let values::Value::Field(field) = &value {
            let name = statement.key.as_deref().expect("a field's key is checked");
            let earlier: Vec<_> = header
                .revises
                .iter()
                .map(|base| native(&base.rev))
                .collect();
            fields::check_wording(conn, name, field, earlier.iter().map(AsRef::as_ref))?;
        }
        if conn
            .prepare_cached("SELECT 1 FROM authored.annotation WHERE id=?1")?
            .exists([&id])?
        {
            return Err(StoreError::Conflict(id));
        }
        let links = self.resolve_links(&mut statement, header, &span_quotes)?;
        let fact = canonical_fact(&AnnotationFact::from_request(
            id,
            native(&header.root).into(),
            statement,
            links,
            request,
        ))?;
        Ok(Resolution {
            part: UserOutcome {
                id: fact.id.clone(),
                repeat: false,
            },
            record: Some(authored::Record {
                header: record.header,
                body: fact,
                slots: record.slots,
            }),
            affected: planned.affected_roots,
        })
    }

    fn resolve_links(
        &self,
        statement: &mut NewAnnotation,
        header: &authored::Header,
        span_quotes: &HashMap<Reference, Vec<String>>,
    ) -> Result<Vec<AnnotationLink>> {
        let mut links = Vec::with_capacity(statement.links.len() + header.revises.len());
        for (role, reference) in std::mem::take(&mut statement.links)
            .into_iter()
            .filter(|link| link.role != LinkRole::Revises)
            .map(|link| (link.role, link.reference))
            .chain(
                header
                    .revises
                    .iter()
                    .map(|base| (LinkRole::Revises, reference(base))),
            )
        {
            // A sent message addresses a session identity. Its recipient's
            // changing transcript is not evidence for the message.
            let recipient = statement.kind == AnnotationKind::Message
                && role == LinkRole::About
                && matches!(reference, Reference::Session(_));
            let source_quote = (self.quote)(&reference)?;
            if let LinkRole::Cites = role
                && let Some(quotes) = span_quotes.get(&reference)
                && source_quote
                    .as_ref()
                    .is_some_and(|actual| quotes.iter().any(|written| written != &actual.exact))
            {
                return Err(StoreError::Selection {
                    code: polylogue_model::Code::BadValue,
                    message: format!("the quotation does not match the text of {reference}"),
                });
            }
            links.push(AnnotationLink {
                seen_hash: if role.uses_text_hash() && !recipient {
                    (self.hash)(&reference)?
                } else {
                    None
                },
                quote: source_quote,
                reading_version: if role == LinkRole::Cites {
                    (self.reading)(&reference)?
                } else {
                    None
                },
                role,
                reference,
            });
        }
        Ok(links)
    }
}

/// The caller owns the transaction. Insert each fact before
/// resolving the next statement, so skipped ordinals have no presence.
fn accept(
    conn: &Connection,
    statements: &[NewAnnotation],
    live_value: bool,
    on_stale: Stale,
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<(UserOutcome, Vec<UserOutcome>)> {
    let request = context.request;
    if statements.is_empty() {
        return Err(Reason::NoStatements {}.into());
    }
    let mut parts = Vec::with_capacity(statements.len());
    let mut affected = BTreeSet::new();
    let mut dirty = BTreeSet::new();
    let mut withdrew = false;
    let mut revised = false;
    let mut first_stale = None;
    let mut answered = fields::Fields::default();
    let mut wrote_field = false;
    for (index, original) in statements.iter().enumerate() {
        if index == 0
            && let Some(id) = context.reused_page
        {
            parts.push(UserOutcome {
                id: id.into(),
                repeat: true,
            });
            continue;
        }
        let mut statement = original.clone();
        let span_quotes = text_and_relations(&mut statement, context.pin)?;
        // An answer reads its field by name.
        let names_written = statement.kind == AnnotationKind::Value && wrote_field;
        if !dirty.is_empty() && (names_written || needs_current(&statement)) {
            current_revisions::recompute(conn, std::mem::take(&mut dirty))?;
            wrote_field = false;
        }
        if statement.kind == AnnotationKind::Setting
            && let Some(key) = statement.key.as_deref()
        {
            polylogue_model::settings::authorize_change(key, &request.authorship.author)?;
        }
        let value = validate_value(
            conn,
            request,
            &mut statement,
            live_value,
            saved,
            &mut answered,
        )?;
        let id = authored::write_id(&request.id, index + 1, statements.len());
        let resolved = match context.resolve(conn, id, statement, value, span_quotes) {
            Err(error @ StoreError::Stale { .. }) if on_stale == Stale::SkipRow => {
                first_stale.get_or_insert(error);
                continue;
            }
            result => result?,
        };
        parts.push(resolved.part);
        let Some(record) = resolved.record else {
            continue;
        };
        insert(conn, &record, context.counter)?;
        if record.body.kind == AnnotationKind::Field {
            answered.wrote(record.body.key.as_deref());
            wrote_field = true;
        }
        withdrew |= !record.header.withdraws.is_empty();
        revised |= !record.header.revises.is_empty();
        context.facts.push(record.body);
        dirty.extend(resolved.affected.iter().cloned());
        affected.extend(resolved.affected);
    }
    if parts.is_empty()
        && let Some(stale) = first_stale
    {
        return Err(stale);
    }
    let affected = annotation_roots(affected);
    if request.authorship.author != Author::Operator && (revised || withdrew) {
        // A family withdrawal or a withdrawal of a withdrawal can change
        // the current setting. Check the same roots we will recompute.
        let mut settings = conn.prepare_cached(
            "SELECT DISTINCT key FROM authored.annotation WHERE root=?1 AND kind='setting' AND key IS NOT NULL",
        )?;
        for root in &affected {
            for key in settings.query_map([root], |row| row.get::<_, String>(0))? {
                polylogue_model::settings::authorize_change(&key?, &request.authorship.author)?;
            }
        }
    }
    current_revisions::recompute(conn, dirty)?;
    if withdrew {
        pages::check_restored_names(conn, &affected)?;
    }
    Ok((
        UserOutcome {
            id: parts[0].id.clone(),
            repeat: parts.iter().all(|part| part.repeat),
        },
        parts,
    ))
}

pub(crate) fn revise_preparing(
    conn: &Connection,
    bases: &[RevisionReference],
    patch: &AnnotationPatch,
    patches: &[AnnotationPatch],
    additions: &[NewAnnotation],
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<UserOutcome> {
    let revisions = if patches.is_empty() {
        revision_groups(conn, bases)?
            .iter()
            .map(|group| revision_statement(conn, group, patch))
            .collect::<Result<Vec<_>>>()?
    } else {
        each_family(bases, patches)?
            .iter()
            .map(|(group, patch)| revision_statement(conn, group, patch))
            .collect::<Result<Vec<_>>>()?
    };
    let mut statements = additions.to_vec();
    statements.extend(revisions);
    let live_value = !additions.is_empty()
        || if patches.is_empty() {
            !matches!(patch.value, Change::Keep)
        } else {
            patches
                .iter()
                .any(|patch| !matches!(patch.value, Change::Keep))
        };
    accept(
        conn,
        &statements,
        live_value,
        Stale::SkipRow,
        context,
        saved,
    )
    .map(|(outcome, _)| outcome)
}

/// Bases with their own patches, one revision per family: bases of one
/// family must carry the same patch.
fn each_family<'a>(
    bases: &[RevisionReference],
    patches: &'a [AnnotationPatch],
) -> Result<Vec<(Vec<RevisionReference>, &'a AnnotationPatch)>> {
    if patches.len() != bases.len() {
        return Err(Reason::BadAnnotation {
            problem: format!(
                "{} patches were given for {} bases; give one per base",
                patches.len(),
                bases.len()
            ),
        }
        .into());
    }
    let mut groups: Vec<(Vec<RevisionReference>, &AnnotationPatch)> = Vec::new();
    for (base, patch) in bases.iter().zip(patches) {
        match groups
            .iter_mut()
            .find(|(group, _)| group[0].root == base.root)
        {
            Some((group, same)) if *same == patch => group.push(base.clone()),
            Some(_) => {
                return Err(Reason::BadAnnotation {
                    problem: format!(
                        "two different patches were given for annotation:{}",
                        base.root
                    ),
                }
                .into());
            }
            None => groups.push((vec![base.clone()], patch)),
        }
    }
    Ok(groups)
}

/// The revisions one revise request writes: one per family, so a stale
/// row is refused alone while the others commit. Bases of a kind with a
/// uniqueness slot stay one revision, since naming the heads of several
/// families in one slot is how that slot's conflict is resolved.
fn revision_groups(
    conn: &Connection,
    bases: &[RevisionReference],
) -> Result<Vec<Vec<RevisionReference>>> {
    let mut groups: Vec<Vec<RevisionReference>> = Vec::new();
    for base in bases {
        let kind = exact_fact(conn, &Reference::Annotation(base.clone()))?.kind;
        if kind.spec().uniqueness.is_some() {
            return Ok(vec![bases.to_vec()]);
        }
        match groups.iter_mut().find(|group| group[0].root == base.root) {
            Some(group) => group.push(base.clone()),
            None => groups.push(vec![base.clone()]),
        }
    }
    Ok(groups)
}

/// A revision inherits its base's kind, key, value, expiry and links unless
/// the patch replaces them; the bases become its `revises` links.
pub(crate) fn revision_statement(
    conn: &Connection,
    bases: &[RevisionReference],
    patch: &AnnotationPatch,
) -> Result<NewAnnotation> {
    if bases.is_empty() {
        return Err(Reason::NoExactBase {}.into());
    }
    let mut facts = Vec::new();
    for base in bases {
        facts.push(exact_fact(conn, &Reference::Annotation(base.clone()))?);
    }
    let first = &facts[0];
    // A revised withdrawal would keep withdrawing what the old one named;
    // restoring is withdrawing the withdrawal.
    if first.kind == polylogue_model::annotation::AnnotationKind::Withdrawal {
        return Err(Reason::WithdrawalRevised {}.into());
    }
    // Bases of several families are accepted when they hold one slot of a
    // single-valued kind; the authored plan checks that.
    if facts.iter().any(|fact| fact.kind != first.kind) {
        return Err(Reason::BasesOfSeveralKinds {}.into());
    }
    fn change<T: Clone>(old: Option<T>, change: &Change<T>) -> Option<T> {
        match change {
            Change::Keep => old,
            Change::Set(value) => Some(value.clone()),
            Change::Clear => None,
        }
    }
    let mut statement = NewAnnotation {
        kind: first.kind,
        key: change(first.key.clone(), &patch.key),
        value: change(first.value.clone(), &patch.value),
        valid_until: change(first.valid_until, &patch.valid_until),
        links: patch.links.clone().unwrap_or_else(|| {
            first
                .links
                .iter()
                .filter(|link| link.role != LinkRole::Revises)
                // A changed answer is made under the field's wording now.
                .filter(|link| {
                    first.kind != AnnotationKind::Value
                        || link.role != LinkRole::DerivedFrom
                        || matches!(patch.value, Change::Keep)
                })
                .map(|link| NewAnnotationLink {
                    role: link.role,
                    reference: link.reference.clone(),
                })
                .collect()
        }),
    };
    if statement
        .links
        .iter()
        .any(|link| link.role == LinkRole::Revises)
    {
        return Err(Reason::BasesInLinkPatch {}.into());
    }
    for base in bases {
        statement.links.push(NewAnnotationLink {
            role: LinkRole::Revises,
            reference: Reference::Annotation(base.clone()),
        });
    }
    Ok(statement)
}

#[cfg(test)]
mod tests;
