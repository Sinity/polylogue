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
    settings::SettingMode,
    user::{UserOutcome, UserRequest},
};
use std::collections::HashMap;

type Hash<'a> = dyn Fn(&Reference) -> Result<Option<BlobHash>> + 'a;
type QuoteOf<'a> = dyn Fn(&Reference) -> Result<Option<Quote>> + 'a;

#[derive(Clone, Copy)]
pub(crate) struct WriteContext<'a> {
    pub request: &'a UserRequest,
    pub counter: i64,
    pub hash: &'a Hash<'a>,
    pub quote: &'a QuoteOf<'a>,
    pub mode: SettingMode,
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

fn require_operator_for_setting(key: &str) -> Result<()> {
    if let Some(reason) = polylogue_model::settings::declaration(key)
        .ok()
        .and_then(|spec| spec.operator_only)
    {
        return Err(Reason::OperatorOnlySetting {
            key: key.into(),
            reason: reason.into(),
        }
        .into());
    }
    Ok(())
}

fn validate_value(
    conn: &Connection,
    request: &UserRequest,
    statement: &mut NewAnnotation,
    live_value: bool,
    mode: SettingMode,
    saved: &mut SavedResolver<'_>,
) -> Result<(values::Value, Option<Reference>)> {
    statement
        .validate_links()
        .map_err(|error| Reason::BadAnnotationLinks {
            problem: error.to_string(),
        })?;
    let mut value = values::decode(
        statement.kind,
        statement.key.as_deref(),
        statement.value.as_ref(),
    )
    .map_err(|error| Reason::BadAnnotationValue {
        kind: statement.kind.as_str().into(),
        problem: error.to_string(),
    })?;
    if let values::Value::Setting(setting) = &mut value {
        **setting = setting
            .as_ref()
            .clone()
            .resolve(
                statement.key.as_deref().expect("setting key checked"),
                &request.machine,
                mode,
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
    let rubric = if statement.kind == AnnotationKind::RubricValue {
        let reference = rubric_of(
            conn,
            statement
                .links
                .iter()
                .map(|link| (link.role, &link.reference)),
        )?
        .ok_or(Reason::RubricValueNeedsRubric {})?;
        let values::Value::Rubric(rubric) = exact_fact(conn, &reference)?
            .validate()
            .map_err(crate::StoreError::stored_data)?
        else {
            return Err(Reason::WrongKind {
                reference: reference.to_string(),
                expected: "rubric".into(),
            }
            .into());
        };
        let values::Value::RubricValue(annotation) = &value else {
            return Err(crate::StoreError::internal(
                "a rubric_value statement decoded to another value kind",
            ));
        };
        let key = statement.key.as_deref().expect("annotation key checked");
        let refused = |part: &str| Reason::NotAllowedByRubric {
            key: key.into(),
            part: part.into(),
        };
        if key == "abstain" {
            if !rubric.abstain || !annotation.value.is_string() {
                return Err(refused("an abstention without an allowed text reason").into());
            }
        } else {
            let field = rubric
                .fields
                .iter()
                .find(|field| field.name == key)
                .ok_or_else(|| refused("this field"))?;
            if !field.allows(&annotation.value) {
                return Err(refused("this value").into());
            }
        }
        if annotation.confidence.is_some() && !rubric.confidence {
            return Err(refused("a confidence").into());
        }
        if annotation.rationale.is_some() && rubric.rationale == Some(false) {
            return Err(refused("a rationale").into());
        }
        let mut rubric_run_found = false;
        for origin in statement
            .links
            .iter()
            .filter(|link| link.role == LinkRole::Origin)
        {
            let rubric_run = exact_fact(conn, &origin.reference)?;
            if rubric_run.kind != AnnotationKind::RubricRun
                || rubric_run.author != request.authorship.author
            {
                return Err(Reason::RubricRunNotByAuthor {}.into());
            }
            let values::Value::RubricRun(rubric_run) = rubric_run
                .validate()
                .map_err(crate::StoreError::stored_data)?
            else {
                return Err(crate::StoreError::stored_data(
                    "a rubric_run annotation holds another value kind",
                ));
            };
            if rubric_run.rubric.as_ref() != Some(&reference) {
                return Err(Reason::RubricRunForAnotherRubric {}.into());
            }
            rubric_run_found = true;
        }
        if !rubric_run_found {
            return Err(Reason::RubricRunRequired {}.into());
        }
        Some(reference)
    } else {
        None
    };
    Ok((value, rubric))
}

/// Withdrawals of alternates are checked here; withdrawals of annotations are
/// checked by the request rules, which see this request's earlier writes.
fn check_alternate_targets(conn: &Connection, statement: &NewAnnotation) -> Result<()> {
    for link in &statement.links {
        let (
            LinkRole::Withdraws,
            Reference::Alternate {
                revision,
                part: None,
            },
        ) = (link.role, &link.reference)
        else {
            continue;
        };
        let revisions = AlternateLinks::new(conn)?.revisions(&revision.root)?;
        let found = match &revision.revision {
            None => !revisions.is_empty(),
            Some(id) => revisions.iter().any(|known| known.rev == *id),
        };
        if !found {
            return Err(StoreError::NotFound(link.reference.to_string()));
        }
    }
    Ok(())
}

/// A statement ready to place: its validated content and its slots.
struct PreparedStatement {
    statement: NewAnnotation,
    unique: Option<authored::Unique>,
    span_quotes: HashMap<Reference, Vec<String>>,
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
        Refusal::Abandoned(write) => {
            crate::StoreError::internal(format!("write {write} of this request was refused"))
        }
        Refusal::Cycle(revision) => Reason::WithdrawalCycle {
            revision: revision.to_string(),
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
    accept(conn, &expanded, true, context, saved).map(|(outcome, _)| outcome)
}

/// Actual placements in statement order, including reused revision identities.
pub(crate) fn write_parts_preparing(
    conn: &Connection,
    statements: &[NewAnnotation],
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<Vec<UserOutcome>> {
    accept(conn, statements, true, context, saved).map(|(_, parts)| parts)
}

/// Inserts one write of the request being checked, under the ID it will
/// take, and recomputes its family's current revisions. Only `accept` calls
/// this, inside a savepoint it rolls back.
fn preview(
    conn: &Connection,
    request: &UserRequest,
    id: &str,
    statement: &NewAnnotation,
    counter: i64,
) -> Result<()> {
    let mut root = id.to_owned();
    for link in &statement.links {
        if let (LinkRole::Revises, Reference::Annotation(base)) = (link.role, &link.reference) {
            root = base.root.clone();
        }
    }
    let links = statement
        .links
        .iter()
        .map(|link| AnnotationLink {
            role: link.role,
            reference: link.reference.clone(),
            seen_hash: None,
            quote: None,
        })
        .collect();
    let fact =
        AnnotationFact::from_request(id.into(), root.clone(), statement.clone(), links, request);
    insert(conn, &fact, &[], counter)?;
    current_revisions::recompute(conn, [root].into())
}

fn accept(
    conn: &Connection,
    statements: &[NewAnnotation],
    live_value: bool,
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<(UserOutcome, Vec<UserOutcome>)> {
    let WriteContext {
        request,
        counter,
        hash,
        quote,
        mode,
    } = context;
    if statements.is_empty() {
        return Err(Reason::NoStatements {}.into());
    }
    let operator = request.authorship.author == polylogue_model::Author::Operator;
    // Each write is checked against the archive as it stands after the
    // request's earlier writes, so a later write may name an earlier one (a
    // saved query using one defined before it, an annotation of a rubric
    // written before it). The earlier writes are previewed under their final
    // IDs inside a savepoint that is rolled back before the plan below places
    // them all against the archive as it was.
    conn.execute_batch("SAVEPOINT preview")?;
    let previewed = (|| -> Result<Vec<PreparedStatement>> {
        let mut prepared = Vec::with_capacity(statements.len());
        for (index, original) in statements.iter().enumerate() {
            let mut statement = original.clone();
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
            let mut span_quotes = HashMap::new();
            for link in text_links {
                if matches!(link.reference, Reference::Span { .. }) && !link.quotes.is_empty() {
                    span_quotes.insert(link.reference.clone(), link.quotes);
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
            if !operator
                && statement.kind == AnnotationKind::Setting
                && let Some(key) = statement.key.as_deref()
            {
                require_operator_for_setting(key)?;
            }
            let (value, rubric) =
                validate_value(conn, request, &mut statement, live_value, mode, saved)?;
            check_alternate_targets(conn, &statement)?;
            for link in &statement.links {
                if link.role != LinkRole::Revises {
                    continue;
                }
                if let Reference::Annotation(RevisionReference {
                    revision: Some(id), ..
                }) = &link.reference
                    && let Some(base) = get(conn, id)?
                    && base.fact.kind != statement.kind
                {
                    return Err(Reason::RevisionChangesKind {}.into());
                }
            }
            let unique = statement
                .unique(&value, &request.authorship.author, rubric.as_ref())
                .map_err(|error| Reason::BadAnnotation {
                    problem: error.to_string(),
                })?;
            // Only a write that a later one could name is previewed.
            if index + 1 < statements.len() {
                let id = authored::write_id(&request.id, index + 1, statements.len());
                preview(conn, request, &id, &statement, counter)?;
            }
            prepared.push(PreparedStatement {
                statement,
                unique,
                span_quotes,
            });
        }
        Ok(prepared)
    })();
    conn.execute_batch("ROLLBACK TO preview; RELEASE preview")?;
    let prepared = previewed?;
    let arrival = Arrival {
        author: request.authorship.author.to_string(),
        via: request.authorship.via.as_str().into(),
        at: request.at.unix_ms(),
        on_stale: match request.authorship.via {
            polylogue_model::authorship::Channel::Markup
            | polylogue_model::authorship::Channel::Import => OnStale::Fork,
            _ => OnStale::Refuse,
        },
    };
    let mut store = StoredLinks::new(conn)?;
    let mut plan = Plan::new(request.id.clone(), prepared.len(), arrival, &mut store);
    let mut first = None;
    let mut written = false;
    let mut parts = Vec::with_capacity(statements.len());
    let mut pages = pages::PlannedPages::new(
        &request.id,
        &prepared
            .iter()
            .map(|prepared| &prepared.statement)
            .collect::<Vec<_>>(),
    );
    let mut withdrew = false;
    for (
        index,
        PreparedStatement {
            mut statement,
            mut unique,
            span_quotes,
        },
    ) in prepared.into_iter().enumerate()
    {
        // A page record that later records of the request are placed on
        // makes the page only when no page has the name; it never revises
        // the record of the page that has it.
        if pages.before(conn, index, &mut statement)?
            && let Some(unique) = &mut unique
        {
            unique.when_held = authored::WhenHeld::Already;
        }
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
                ) => revises.push(Revision::new(root, id)),
                (LinkRole::Withdraws, Reference::Annotation(revision)) => {
                    withdraws.push(target(revision))
                }
                _ => {}
            }
        }
        withdrew |= !withdraws.is_empty();
        let write = Write {
            kind: statement.kind.as_str().into(),
            key: statement.key.clone(),
            value: statement.value.clone(),
            body: (statement.clone(), span_quotes),
            revises,
            withdraws,
            unique,
        };
        let placed = plan
            .add(write)
            .map_err(|refused| refusal(&statement, refused))?;
        pages.after(index, &statement, &placed)?;
        match placed {
            Placed::Written { revision, .. } => {
                first.get_or_insert_with(|| revision.rev.clone());
                parts.push(UserOutcome {
                    id: revision.rev,
                    repeat: false,
                });
                written = true;
            }
            Placed::Already { heads } => {
                if let Some(head) = heads.first() {
                    first.get_or_insert(head.rev.clone());
                    parts.push(UserOutcome {
                        id: head.rev.clone(),
                        repeat: true,
                    });
                }
            }
        }
    }
    let planned = plan
        .finish()
        .map_err(|refused| refusal(statements.first().expect("a nonempty request"), refused))?;
    if !operator
        && planned
            .records
            .iter()
            .any(|record| !record.header.revises.is_empty() || !record.header.withdraws.is_empty())
    {
        // A family withdrawal or a withdrawal of a withdrawal can change
        // the current setting. Check the same roots we will recompute.
        let mut settings = conn.prepare_cached(
            "SELECT DISTINCT key FROM authored.annotation WHERE root=?1 AND kind='setting' AND key IS NOT NULL",
        )?;
        for root in &planned.affected_roots {
            for key in settings.query_map([root], |row| row.get::<_, String>(0))? {
                require_operator_for_setting(&key?)?;
            }
        }
    }
    for record in &planned.records {
        let header = &record.header;
        let (statement, span_quotes) = &record.body;
        let mut links = Vec::with_capacity(statement.links.len() + header.revises.len());
        for link in statement
            .links
            .iter()
            .filter(|link| link.role != LinkRole::Revises)
            .map(|link| (link.role, link.reference.clone()))
            .chain(
                header
                    .revises
                    .iter()
                    .map(|base| (LinkRole::Revises, reference(base))),
            )
        {
            let (role, reference) = link;
            // A sent message addresses a session identity. Its recipient's
            // changing transcript is not evidence for the message.
            let recipient = statement.kind == AnnotationKind::Message
                && role == LinkRole::About
                && matches!(reference, Reference::Session(_));
            let source_quote = quote(&reference)?;
            if let LinkRole::Cites = role
                && let Some(quotes) = span_quotes.get(&reference)
            {
                let actual =
                    source_quote
                        .as_ref()
                        .ok_or_else(|| StoreError::ReferenceUnavailable {
                            reference: reference.to_string(),
                            reason: "the cited span has no text to verify the quotation against"
                                .into(),
                        })?;
                if quotes.iter().any(|written| written != &actual.exact) {
                    return Err(StoreError::Selection {
                        code: polylogue_model::Code::BadValue,
                        message: format!("the quotation does not match the text of {reference}"),
                    });
                }
            }
            links.push(AnnotationLink {
                seen_hash: if role.uses_text_hash() && !recipient {
                    hash(&reference)?
                } else {
                    None
                },
                quote: source_quote,
                role,
                reference,
            });
        }
        let fact = canonical_fact(&AnnotationFact::from_request(
            header.rev.clone(),
            header.root.clone(),
            statement.clone(),
            links,
            request,
        ))?;
        insert(conn, &fact, &record.slots, counter)?;
        // A later record of this request may name a family this one starts
        // (a slot showing the note written before it); the text hash of that
        // link reads the family's current revision. A new family holds this
        // one revision, so recomputing it alone moves no other root's rows.
        if fact.id == fact.root {
            current_revisions::recompute(conn, [fact.root.clone()].into())?;
        }
    }
    let restored = if withdrew {
        planned.affected_roots.clone()
    } else {
        Default::default()
    };
    current_revisions::recompute(conn, planned.affected_roots)?;
    pages::check_restored_names(conn, &restored)?;
    Ok((
        UserOutcome {
            id: first.expect("a nonempty request places at least one write"),
            repeat: !written,
        },
        parts,
    ))
}

pub(crate) fn revise_preparing(
    conn: &Connection,
    bases: &[RevisionReference],
    patch: &AnnotationPatch,
    context: WriteContext<'_>,
    saved: &mut SavedResolver<'_>,
) -> Result<UserOutcome> {
    let statement = revision_statement(conn, bases, patch)?;
    accept(
        conn,
        &[statement],
        !matches!(patch.value, Change::Keep),
        context,
        saved,
    )
    .map(|(outcome, _)| outcome)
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
