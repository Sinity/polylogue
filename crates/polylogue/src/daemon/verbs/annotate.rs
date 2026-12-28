//! The verbs that write annotations: `note`, `tag`, `edit`, `withdraw` and
//! `judge`. Notes and tags over the rows are one query annotation, which the
//! writer checks and expands into one annotation per distinct target.
use super::{RowRule, Selection, StepDone, Verb, committed_step};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::protocol::ProductCode as _;
use crate::protocol::line::StepAnswer;
use crate::protocol::not_built;
use crate::protocol::steps::{EditStep, JudgeStep, NoteStep, TagStep, WithdrawStep};
use polylogue_model::annotation::{
    AnnotationFact, AnnotationKind, AnnotationPatch, Change, LinkRole, NewAnnotation,
    NewAnnotationLink, ValueShape,
};
use polylogue_model::user::{StepWrite, UserWrite};
use polylogue_model::{Reference, RevisionReference, Timestamp};
use serde_json::Value;

mod fields;
mod lines;
pub(crate) use fields::{Field, Fill, Set, Sheet};
pub(crate) use lines::ImportLines;

pub(crate) struct Note;
impl Verb for Note {
    type Step = NoteStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: NoteStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        if step.kind.as_deref() == Some("study") {
            return study(&step, selection, call);
        }
        if step.kind.as_deref() == Some("run") {
            let annotation = run_of(&step, selection)?;
            return write_once(call, |reader| {
                for name in &step.fields {
                    if reader.field(name)?.is_none() {
                        return Err(Failure::refusal(
                            polylogue_model::Reason::UnknownAnswerField { name: name.clone() },
                        ));
                    }
                }
                Ok(UserWrite::Assert {
                    annotations: vec![annotation.clone()],
                })
            });
        }
        match on_page(&step, selection)? {
            OnPage::Record(page) => super::page::write_record(&step, page, call),
            OnPage::Heading(page) => super::page::write_heading(&step, page, call),
            OnPage::Placed(page, section) => {
                super::page::write_note(note(&step)?, section, page, call)
            }
            OnPage::About => each(note(&step)?, selection, call),
        }
    }
    fn would(step: &NoteStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        if step.kind.as_deref() == Some("study") {
            study_named(selection)?;
            return Ok(format!("would ask {}", selection.described()));
        }
        if step.kind.as_deref() == Some("run") {
            run_of(step, selection)?;
            return Ok(format!("would open a run in {}", selection.described()));
        }
        Ok(match on_page(step, selection)? {
            OnPage::Record(_) => format!("would write the page record {}", selection.described()),
            OnPage::Heading(_) => format!(
                "would place the heading {:?} on {}",
                step.text,
                selection.described()
            ),
            OnPage::Placed(_, section) => format!(
                "would write a {} and place it under {section:?} on {}",
                note(step)?.kind.as_str(),
                selection.described()
            ),
            OnPage::About => format!(
                "would write a {} about each of {}",
                note(step)?.kind.as_str(),
                selection.described()
            ),
        })
    }
}

/// The name of the study a line selects to write its record.
fn study_named(selection: &Selection) -> Result<&str, Failure> {
    super::study::selected(selection)
        .filter(|study| study.revision.is_none())
        .map(|study| study.root.as_str())
        .ok_or_else(|| {
            Failure::bad_request(
                "a study is written by its name: study:NAME note 'QUESTION' --as study",
            )
        })
}

/// A run in the selected study: what is done, over which rows, answering
/// which fields.
fn run_of(step: &NoteStep, selection: &Selection) -> Result<NewAnnotation, Failure> {
    let usage = || {
        Failure::bad_request(
            "a run is opened in a study: study:NAME note 'WHAT IS DONE' --as run --population result:ID --fields GROUP/NAME",
        )
    };
    let study = super::study::selected(selection)
        .filter(|study| study.revision.is_none())
        .ok_or_else(usage)?;
    let population = step.population.as_deref().ok_or_else(usage)?;
    let mut run = note(step)?;
    run.value = Some(serde_json::json!({"text": step.text, "fields": step.fields}));
    for (role, reference) in [
        (
            LinkRole::About,
            Reference::parse(population).map_err(Failure::bad_value)?,
        ),
        (LinkRole::Scope, Reference::Study(study.clone())),
    ] {
        if !run
            .links
            .iter()
            .any(|link| link.role == role && link.reference == reference)
        {
            run.links.push(NewAnnotationLink { role, reference });
        }
    }
    Ok(run)
}

/// Asks a study's question, or words it anew: the record keeps its root, so
/// everything written into the study stays in it.
fn study(step: &NoteStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
    let asked = study_named(selection)?;
    let mut record = note(step)?;
    write_once(call, |reader| {
        let existing = reader.study_at(
            &RevisionReference {
                root: asked.to_owned(),
                revision: None,
            },
            None,
        )?;
        record.key = Some(
            existing
                .as_ref()
                .map_or(asked, |found| found.name())
                .to_owned(),
        );
        // Words that say nothing of the answer leave what was said before.
        if step.answer_shape.is_none()
            && let Some(shape) = existing
                .and_then(|found| found.current)
                .and_then(|current| current.fact.value)
                .and_then(|value| value.get("answer_shape").cloned())
            && let Some(Value::Object(fields)) = &mut record.value
        {
            fields.insert("answer_shape".into(), shape);
        }
        Ok(UserWrite::Assert {
            annotations: vec![record.clone()],
        })
    })
}

/// What a note step writes: the page record, a heading or a note placed in
/// a section of the page it selects, or a note about each row. A note on a
/// page without `--section` is about the page and places nothing.
enum OnPage<'a> {
    Record(&'a polylogue_model::RevisionReference),
    Heading(&'a polylogue_model::RevisionReference),
    Placed(&'a polylogue_model::RevisionReference, &'a str),
    About,
}

fn on_page<'a>(step: &'a NoteStep, selection: &'a Selection) -> Result<OnPage<'a>, Failure> {
    let page = super::page::selected(selection)?;
    let kind = step.kind.as_deref();
    if (step.check.is_some() || step.expect.is_some())
        && !matches!(kind, Some("claim" | "finding" | "forecast"))
    {
        return Err(Failure::bad_value(
            "use --check with --expect for a claim or finding, or --check alone for a forecast",
        ));
    }
    if kind != Some("decision")
        && (!step.alternatives.is_empty()
            || !step.constraints.is_empty()
            || step.reverse_if.is_some())
    {
        return Err(Failure::bad_request(
            "--alternatives, --constraints and --reverse-if belong to note --as decision",
        ));
    }
    match (page, kind, step.section.as_deref()) {
        (Some(page), Some("page"), _) => Ok(OnPage::Record(page)),
        (Some(page), Some("heading"), _) => Ok(OnPage::Heading(page)),
        (Some(page), _, Some(section)) => Ok(OnPage::Placed(page, section)),
        (None, Some("page" | "heading"), _) => Err(Failure::bad_request(format!(
            "note --as {} writes on a page: select page:NAME",
            kind.unwrap_or_default()
        ))),
        (None, _, Some(_)) => Err(not_built(
            "note --section on a selection that is not a page (select page:NAME)",
            "pages.md#writing",
        )
        .into()),
        _ if step.population.is_some() || !step.fields.is_empty() => Err(Failure::bad_request(
            "--population and --fields belong to note --as run",
        )),
        _ if step.answer_shape.is_some() => Err(Failure::bad_request(
            "--answer-shape belongs to note --as study",
        )),
        _ if step.level.is_some() || step.layout.is_some() || step.brief.is_some() => {
            Err(Failure::bad_request(
                "--level belongs to note --as heading, --layout and --brief to note --as page",
            ))
        }
        _ => Ok(OnPage::About),
    }
}

/// The annotation a note step writes about each row.
fn note(step: &NoteStep) -> Result<NewAnnotation, Failure> {
    let NoteStep {
        text,
        kind,
        key,
        check,
        expect,
        evidence,
        replies_to,
        supports,
        challenges,
        qualifies,
        corrects,
        derived_from,
        blocks,
        scope,
        valid_until,
        section: _,
        level: _,
        layout: _,
        brief: _,
        alternatives,
        constraints,
        reverse_if,
        answer_shape,
        population: _,
        fields: _,
    } = step;
    let kind = match kind.as_deref() {
        None => AnnotationKind::Note,
        Some(name) => note_kind(name)?,
    };
    let mut links = Vec::new();
    for (references, role) in [
        (evidence, LinkRole::Evidence),
        (replies_to, LinkRole::RepliesTo),
        (supports, LinkRole::Supports),
        (challenges, LinkRole::Challenges),
        (qualifies, LinkRole::Qualifies),
        (corrects, LinkRole::Corrects),
        (derived_from, LinkRole::DerivedFrom),
        (blocks, LinkRole::Blocks),
        (scope, LinkRole::Scope),
    ] {
        for text in references {
            links.push(NewAnnotationLink {
                role,
                reference: Reference::parse(text).map_err(Failure::bad_value)?,
            });
        }
    }
    let valid_until = valid_until
        .as_deref()
        .map(|text| {
            serde_json::from_value::<Timestamp>(Value::String(text.to_owned()))
                .map_err(|error| Failure::bad_value(format!("note --valid-until: {error}")))
        })
        .transpose()?;
    // The text of these kinds is a name: a member's alias, a highlight's colour.
    if matches!(kind, AnnotationKind::Member | AnnotationKind::Highlight) {
        if key.is_some() || check.is_some() || expect.is_some() {
            return Err(Failure::bad_value(format!(
                "note --as {} takes its key from its text, and no --key, --check or --expect",
                kind.as_str()
            )));
        }
        return Ok(NewAnnotation {
            kind,
            key: Some(text.clone()),
            value: None,
            valid_until,
            links,
        });
    }
    Ok(NewAnnotation {
        kind,
        key: key.clone(),
        value: Some(if kind == AnnotationKind::Forecast {
            let mut value: Value = serde_json::from_str(text).map_err(|e| {
                Failure::bad_value(format!(
                    "forecast expects probability, horizon and resolution as JSON: {e}"
                ))
            })?;
            if expect.is_some() {
                return Err(Failure::bad_value(
                    "forecast uses --check query:HASH without --expect",
                ));
            }
            if let Some(query) = check {
                let fields = value
                    .as_object_mut()
                    .ok_or_else(|| Failure::bad_value("forecast needs a JSON object"))?;
                if fields
                    .insert("check".into(), serde_json::json!({"query":query}))
                    .is_some()
                {
                    return Err(Failure::bad_value("give the forecast check only once"));
                }
            }
            value
        } else {
            match (check, expect) {
                (None, None) if kind == AnnotationKind::Method => {
                    serde_json::from_str(text).map_err(Failure::bad_value)?
                }
                (None, None) if kind == AnnotationKind::Study => match answer_shape {
                    Some(shape) => serde_json::json!({"question":text,"answer_shape":shape}),
                    None => serde_json::json!({"question":text}),
                },
                (None, None) if kind == AnnotationKind::Decision => {
                    let some = |values: &Vec<String>| (!values.is_empty()).then(|| values.clone());
                    let decided = [
                        ("alternatives", some(alternatives).map(Value::from)),
                        ("constraints", some(constraints).map(Value::from)),
                        ("reverse_if", reverse_if.clone().map(Value::from)),
                    ];
                    let fields: serde_json::Map<_, _> = decided
                        .into_iter()
                        .filter_map(|(name, value)| Some((name.to_owned(), value?)))
                        .collect();
                    if fields.is_empty() {
                        Value::String(text.clone())
                    } else {
                        let mut value = Value::Object(fields);
                        value["text"] = text.clone().into();
                        value
                    }
                }
                (None, None) => Value::String(text.clone()),
                (Some(query), Some(expect)) => {
                    let check = polylogue_model::annotation::values::Check {
                        query: query.clone(),
                        expect: expect.clone(),
                    };
                    check.validate().map_err(Failure::bad_value)?;
                    serde_json::json!({"text":text,"check":check})
                }
                _ => {
                    return Err(Failure::bad_value(
                        "give --check QUERY and --expect together",
                    ));
                }
            }
        }),
        valid_until,
        links,
    })
}

/// The kind `note --as NAME` writes: any kind but `tag`, which has its own
/// verb, and the page kinds, which `page:NAME` selections write. Alternates
/// are designed kinds of note not built yet.
fn note_kind(name: &str) -> Result<AnnotationKind, Failure> {
    if let Some(kind) = AnnotationKind::from_name(name).filter(|kind| {
        !matches!(
            kind,
            AnnotationKind::Tag | AnnotationKind::Page | AnnotationKind::Slot
        )
    }) {
        return Ok(kind);
    }
    let alternate = ["translation:", "transliteration:"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        || matches!(name, "simplification" | "summary");
    Err(if alternate {
        not_built(
            &format!("note --as {name} (an alternate)"),
            "annotations.md#alternates",
        )
        .into()
    } else {
        Failure::bad_value(format!(
            "note --as {name}: not a kind of note; kinds: {}",
            AnnotationKind::NAMES
                .iter()
                .copied()
                .filter(|kind| !matches!(*kind, "tag" | "slot"))
                .chain(["heading"])
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

pub(crate) struct Tag;
impl Verb for Tag {
    type Step = TagStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: TagStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        each(tag(&step)?, selection, call)
    }
    fn would(step: &TagStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        tag(step)?;
        Ok(format!("would tag {} {}", selection.described(), step.name))
    }
}

/// A tag's key and value split at the first `:`.
pub(super) fn tag(step: &TagStep) -> Result<NewAnnotation, Failure> {
    let (key, value) = match step.name.split_once(':') {
        Some((key, value)) => (key, Some(serde_json::json!({"value": value}))),
        None => (step.name.as_str(), None),
    };
    if key.trim().is_empty() {
        return Err(Failure::bad_request(
            "tag needs a name: tag NAME or NAME:VALUE",
        ));
    }
    Ok(NewAnnotation {
        kind: AnnotationKind::Tag,
        key: Some(key.to_owned()),
        value,
        valid_until: None,
        links: Vec::new(),
    })
}

/// One annotation about each distinct target, in first appearance order.
fn each(
    annotation: NewAnnotation,
    selection: &Selection,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let tag = annotation.kind == AnnotationKind::Tag;
    let query = selection
        .query_text()
        .ok_or_else(|| Failure::bad_request("a write needs rows"))?;
    let reader = call.reader()?;
    let accepted = call
        .accepted_line
        .ok_or_else(|| Failure::internal("annotation has no accepted line"))?;
    let selected = selection.references()?;
    if let Some(receipt) = accepted.receipt(&reader, call)? {
        let UserWrite::AssertQuery { resolved, .. } = &receipt.request.write else {
            return Err(polylogue_store::StoreError::Conflict(call.request_id.into()).into());
        };
        return query_annotation_reply(
            call,
            command_surface::Answer::ok(receipt.committed),
            resolved.len(),
            tag,
        );
    }
    // Keep every occurrence on the accepted line. Only this step acts
    // once per target, after Page names have resolved to stable roots.
    let mut resolved = super::page::stored_references(selected, &reader)?;
    let mut seen = std::collections::BTreeSet::new();
    resolved.retain(|reference| seen.insert(reference.clone()));
    let targets = resolved.len();
    let scope = reader.scope_token();
    drop(reader);
    let write = UserWrite::AssertQuery {
        query,
        annotation,
        resolved,
    };
    query_annotation_reply(
        call,
        crate::daemon::service::submit_step_result(call, write, Some(scope)),
        targets,
        tag,
    )
}

fn query_annotation_reply(
    call: &Call<'_>,
    answer: command_surface::Answer<
        polylogue_store::archive::writer::Committed<polylogue_store::user_writes::WriteResult>,
    >,
    targets: usize,
    tag: bool,
) -> Result<StepDone, Failure> {
    let done = committed_step(answer, call, |result| {
        use polylogue_model::user::AssertQueryOutcome;
        if tag && result.written.is_empty() && result.already.len() == targets {
            let mut reply = AssertQueryOutcome::all_tagged(result.already);
            reply.repeat = result.outcome.repeat;
            return StepAnswer::WroteEach(reply);
        }
        StepAnswer::WroteEach(AssertQueryOutcome::new(
            result.outcome,
            targets,
            result.written.len(),
            result.already,
        ))
    })?;
    Ok(empty_without_targets(done, targets))
}

/// A write over no rows answers empty.
fn empty_without_targets(mut done: StepDone, targets: usize) -> StepDone {
    if targets == 0
        && let command_surface::Outcome::Ok(value) = done.answer.outcome
    {
        done.answer.outcome = command_surface::Outcome::Empty(value);
    }
    done
}

pub(crate) struct Edit;
impl Verb for Edit {
    type Step = EditStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: EditStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        validate_replacements(&step, selection)?;
        let missing = std::cell::Cell::new(0);
        let mut done = write_once(call, |reader| {
            if let Some(page) = super::page::selected(selection)?
                && let Some(copy) = step
                    .text
                    .as_deref()
                    .filter(|text| text.starts_with("---\n"))
            {
                let (write, count) = super::page::check_in(copy, page, reader, call.request_id)?;
                missing.set(count);
                return Ok(write);
            }
            if let Some(page) = super::page::selected(selection)? {
                return super::page::edit(&step, page, reader);
            }
            let text = texts(&step, selection)?;
            let annotations = annotations("edit", selection)?;
            edit_write(
                annotations,
                step.key.clone(),
                &text,
                reader,
                &call.invocation.authorship,
            )
        })?;
        if missing.get() > 0 {
            done.answer
                .envelope
                .notes
                .push(super::page::missing_slots(missing.get()));
        }
        Ok(done)
    }
    fn would(step: &EditStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        if super::page::selected(selection)?.is_some() {
            return Ok(format!(
                "would write a new revision of the page record {}",
                selection.described()
            ));
        }
        validate_replacements(step, selection)?;
        texts(step, selection)?;
        annotations("edit", selection)?;
        Ok(format!(
            "would write a new revision of {}",
            selection.described()
        ))
    }
}

fn edit_write(
    mut references: Vec<RevisionReference>,
    key: Option<String>,
    text: &[String],
    reader: &polylogue_store::Reader<'_>,
    authorship: &polylogue_model::authorship::Authorship,
) -> Result<UserWrite, Failure> {
    if references.is_empty() {
        return Err(Failure::bad_request("bases must not be empty"));
    }
    let key = key.map_or(Change::Keep, Change::Set);
    let mut patches = Vec::with_capacity(references.len());
    for (index, reference) in references.iter_mut().enumerate() {
        let fact = stored_annotation(reader, reference)?.fact;
        if fact.kind == AnnotationKind::Setting
            && let Some(key) = fact.key.as_deref()
        {
            polylogue_model::settings::authorize_change(key, &authorship.author)?;
        }
        patches.push(AnnotationPatch {
            key: key.clone(),
            value: Change::Set(edited_value(
                &fact,
                &text[if text.len() == 1 { 0 } else { index }],
            )?),
            ..AnnotationPatch::default()
        });
        *reference = RevisionReference::exact(fact.root, fact.id);
    }
    // Preserve the shared patch for identical edits, including explicit
    // conflict resolution across heads in the same uniqueness slot.
    let patch = if patches.iter().all(|patch| patch == &patches[0]) {
        let patch = patches.swap_remove(0);
        patches.clear();
        patch
    } else {
        AnnotationPatch::default()
    };
    Ok(UserWrite::ReviseAnnotations {
        bases: references,
        patch,
        patches,
        additions: Vec::new(),
    })
}

/// Resolve a new step's targets once. A retry returns the effect and undo
/// its line recorded.
pub(super) fn write_once<W: Into<StepWrite>>(
    call: &Call<'_>,
    prepare: impl FnOnce(&polylogue_store::Reader<'_>) -> Result<W, Failure>,
) -> Result<StepDone, Failure> {
    let reader = call.reader()?;
    let scope = reader.scope_token();
    let accepted_line = call
        .accepted_line
        .ok_or_else(|| Failure::internal("authored step has no accepted line"))?;
    let reply = |receipt: polylogue_store::StepResult| {
        written_step(command_surface::Answer::ok(receipt.committed), call)
    };
    if let Some(receipt) = accepted_line.receipt(&reader, call)? {
        drop(reader);
        return reply(receipt);
    }
    let write = prepare(&reader)?;
    drop(reader);
    match wrote(write.into(), call, Some(scope)) {
        Err(failure) if failure.is(polylogue_model::Code::Conflict) => {
            // Equal lines can prepare in parallel; whichever commits first owns the result.
            match accepted_line.receipt(&call.reader()?, call)? {
                Some(receipt) => reply(receipt),
                None => Err(failure),
            }
        }
        result => result,
    }
}

pub(super) fn edited_value(fact: &AnnotationFact, text: &str) -> Result<Value, Failure> {
    let text = Value::String(text.to_owned());
    let unsupported = || {
        Failure::bad_value(format!(
            "{} has no text that edit can replace",
            fact.reference()
        ))
    };
    match fact.value.as_ref() {
        None | Some(Value::String(_) | Value::Null) => Ok(text),
        Some(Value::Object(fields)) => {
            let field = match fact.kind.spec().value {
                ValueShape::Claim
                | ValueShape::Finding
                | ValueShape::Question
                | ValueShape::Run
                | ValueShape::Message => "text",
                ValueShape::Decision if fields.contains_key("text") => "text",
                ValueShape::Judgment => "reason",
                ValueShape::Study => "question",
                ValueShape::Field => "instruction",
                ValueShape::Role => "instructions",
                ValueShape::SavedQuery => {
                    return Err(Failure::bad_value("use save to change a saved query"));
                }
                _ => return Err(unsupported()),
            };
            let mut fields = fields.clone();
            fields.insert(field.into(), text);
            Ok(Value::Object(fields))
        }
        Some(_) => Err(unsupported()),
    }
}

/// The stored annotation a reference names, or the not-found refusal.
fn stored_annotation(
    reader: &polylogue_store::Reader<'_>,
    reference: &RevisionReference,
) -> Result<polylogue_model::annotation::Annotation, Failure> {
    reader
        .annotation(reference)?
        .ok_or_else(|| Failure::not_found(format!("no annotation {reference}")))
}

/// The new text. Without it the daemon has no editor to open, so the
/// refusal gives the lines that do the same by hand (docs/annotations.md).
fn validate_replacements(step: &EditStep, selection: &Selection) -> Result<(), Failure> {
    if !step.replacements.is_empty()
        && (step.text.is_some()
            || step.replacements.len() != selection.references()?.len()
            || !selection
                .references()?
                .iter()
                .all(|r| matches!(r, Reference::Annotation(base) if base.revision.is_some())))
    {
        return Err(Failure::bad_request(
            "edit needs one replacement per exact annotation revision and no common text",
        ));
    }
    Ok(())
}

fn texts(step: &EditStep, selection: &Selection) -> Result<Vec<String>, Failure> {
    if !step.replacements.is_empty() {
        return Ok(step.replacements.clone());
    }
    step.text.clone().map(|text|vec![text]).ok_or_else(|| {
        let target = selection
            .query_text()
            .map(|text| polylogue_render::shell_quote(&text))
            .unwrap_or_else(|| "SELECTION".into());
        Failure::bad_request(format!(
            "edit needs its new text; with no text a terminal opens your editor. Without one, write the text out with `polylogue {target} read --to FILE.md`, change the file, and check it in with `polylogue import FILE.md`"
        ))
    })
}

/// The rows as annotations, refusing any other row.
fn annotations(verb: &str, selection: &Selection) -> Result<Vec<RevisionReference>, Failure> {
    selection
        .references()?
        .iter()
        .map(|reference| match reference {
            Reference::Annotation(revision) => Ok(revision.clone()),
            other => Err(Failure::bad_request(format!(
                "{verb} acts on annotations; {other} is not one"
            ))),
        })
        .collect()
}

/// A write's outcome as a finished step with its undo line.
fn wrote(
    write: StepWrite,
    call: &Call<'_>,
    scope: Option<polylogue_store::ReadScopeToken>,
) -> Result<StepDone, Failure> {
    written_step(
        crate::daemon::service::submit_step_result(call, write, scope),
        call,
    )
}

/// A committed authored write as its step. A revise request answers with
/// the rows it left unrevised because their base was no longer current,
/// each naming the family's current revisions as of this reply.
fn written_step(
    answer: command_surface::Answer<
        polylogue_store::archive::writer::Committed<polylogue_store::user_writes::WriteResult>,
    >,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let mut stale = Vec::new();
    if let command_surface::Outcome::Ok(committed) | command_surface::Outcome::Empty(committed) =
        &answer.outcome
        && let Some(unrevised) = &committed.outcome.unrevised
        && !unrevised.is_empty()
    {
        let reader = call.reader()?;
        for base in unrevised {
            let current = reader
                .annotation_family_heads(&base.root)?
                .unwrap_or_default()
                .into_iter()
                .map(|id| {
                    Reference::Annotation(RevisionReference::exact(base.root.clone(), id))
                        .to_string()
                })
                .collect();
            stale.push(polylogue_model::user::StaleBase {
                reference: Reference::Annotation(base.clone()).to_string(),
                current,
            });
        }
    }
    committed_step(answer, call, |result| match result.unrevised {
        Some(_) => StepAnswer::Revised(polylogue_model::user::ReviseOutcome {
            id: result.outcome.id,
            repeat: result.outcome.repeat,
            written: result.written.len(),
            refused: stale,
        }),
        None => StepAnswer::Wrote(result.outcome),
    })
}

pub(crate) struct Withdraw;
impl Verb for Withdraw {
    type Step = WithdrawStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(
        step: WithdrawStep,
        selection: &Selection,
        call: &Call<'_>,
    ) -> Result<StepDone, Failure> {
        write_once(call, |reader| {
            let targets = super::page::withdrawn(withdrawn(&step, selection)?, reader)?;
            if targets.is_empty() {
                return Err(Failure::bad_request("targets must not be empty"));
            }
            Ok(UserWrite::WithdrawAnnotations {
                targets,
                reason: step.reason.clone(),
            })
        })
    }
    fn would(step: &WithdrawStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        withdrawn(step, selection)?;
        Ok(format!("would withdraw {}", selection.described()))
    }
}

/// The annotations, alternates and pages a withdrawal names.
fn withdrawn(step: &WithdrawStep, selection: &Selection) -> Result<Vec<Reference>, Failure> {
    let references = selection.references()?;
    if let Some(other) = references.iter().find(|reference| {
        !matches!(
            reference,
            Reference::Annotation(_) | Reference::Alternate { .. } | Reference::Page(_)
        )
    }) {
        let address = other.to_string();
        let query = format!(
            "annotations where about:{}",
            polylogue_query::quoted(&address)
        );
        let request = command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection":query, "all":true,
                "steps":[crate::protocol::verbs::Step::Withdraw(step.clone())]}),
            polylogue_reading::operation::new_run_id().to_string(),
        );
        let line =
            polylogue_render::commands::cli_command(crate::commands::declarations(), &request)
                .map_err(Failure::from)?;
        return Err(Failure::bad_request(format!(
            "withdraw needs annotations or alternates; {} is one of {} selected rows. To withdraw annotations about that row, use {}",
            polylogue_render::terminal::escape(&address), references.len(),
            polylogue_render::terminal::escape(&line),
        )).error.with_suggestion(command_surface::Suggestion::Request(request)).into());
    }
    Ok(references.to_vec())
}

pub(crate) struct Judge;
impl Verb for Judge {
    type Step = JudgeStep;
    const ROWS: RowRule = RowRule::Things;
    fn run(step: JudgeStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        if step.on.is_some() || step.seed.is_some() {
            let comparison = super::compare::judgment(&step, selection)?;
            return write_once(call, |_| {
                Ok(UserWrite::Assert {
                    annotations: vec![comparison.clone()],
                })
            });
        }
        let (notes, key) = verdict(&step, selection)?;
        write_once(call, |reader| {
            let mut annotations = Vec::with_capacity(notes.len());
            for note in notes {
                let Reference::Annotation(reference) = note else {
                    unreachable!("verdict checks the selection")
                };
                let found = stored_annotation(reader, reference)?;
                if found.fact.author == polylogue_model::Author::Operator {
                    return Err(Failure::bad_request(
                        "revise or withdraw the operator's own annotations instead of judging them",
                    ));
                }
                let judgment = NewAnnotation {
                    kind: AnnotationKind::Judgment,
                    key: Some(key.into()),
                    value: step.reason.clone().map(Value::String),
                    links: vec![NewAnnotationLink {
                        role: LinkRole::About,
                        reference: Reference::Annotation(RevisionReference::exact(
                            found.fact.root,
                            found.fact.id,
                        )),
                    }],
                    valid_until: None,
                };
                annotations.push(judgment);
            }
            Ok(UserWrite::Assert { annotations })
        })
    }
    fn would(step: &JudgeStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        if step.on.is_some() || step.seed.is_some() {
            let comparison = super::compare::judgment(step, selection)?;
            return Ok(format!("would compare {} rows", comparison.links.len()));
        }
        let (notes, _) = verdict(step, selection)?;
        Ok(format!(
            "would {} {}",
            step.verdict,
            notes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

fn verdict<'s>(
    step: &JudgeStep,
    selection: &'s Selection,
) -> Result<(&'s [Reference], &'static str), Failure> {
    let references = selection.references()?;
    if references.is_empty() {
        return Err(Failure::bad_request(
            "judge needs an annotation or rows to compare",
        ));
    };
    let key = match step.verdict.as_str() {
        "accept" => "accepted",
        "reject" => "rejected",
        "defer" => "deferred",
        other => {
            return Err(Failure::bad_value(format!(
                "judge {other:?}: an annotation is judged accept, reject or defer"
            )));
        }
    };
    if let Some(other) = references
        .iter()
        .find(|r| !matches!(r, Reference::Annotation(_)))
    {
        return Err(Failure::bad_request(format!(
            "judge acts on annotations; {other} is not one. Use --on DIMENSION to compare rows"
        )));
    }
    Ok((references, key))
}
