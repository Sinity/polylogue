use super::*;
use crate::daemon::verbs::LineSubject;
use polylogue_model::annotation::values::RubricRun;

pub(super) fn population<'a>(
    step: &NoteStep,
    selection: &'a Selection,
) -> Result<&'a Reference, Failure> {
    let LineSubject::Reference(result @ Reference::Result { row: None, .. }) = &selection.given
    else {
        return Err(Failure::bad_value("a rubric run needs one saved result"));
    };
    if step
        != &(NoteStep {
            text: step.text.clone(),
            kind: step.kind.clone(),
            ..Default::default()
        })
    {
        return Err(Failure::bad_value(
            "use result:ID note NAME --as rubric_run",
        ));
    }
    Ok(result)
}

pub(super) fn start(
    step: &NoteStep,
    selection: &Selection,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let result = population(step, selection)?;
    let name = &step.text;
    write_once(call, |reader, previous| {
        let mut annotations = Vec::new();
        let reference = if let Some(previous) = previous {
            // Replaying a run after a local override must still refer to the
            // originally selected definition. Prove its name and population.
            let UserWrite::Assert {
                annotations: stored,
            } = previous.write
            else {
                return Err(unproven_retry(call));
            };
            let run = stored
                .last()
                .and_then(|a| a.value.as_ref())
                .ok_or_else(|| unproven_retry(call))?;
            let run: RubricRun = serde_json::from_value(run.clone()).map_err(Failure::internal)?;
            let Some(reference @ Reference::Annotation(_)) = run.rubric else {
                return Err(unproven_retry(call));
            };
            let Reference::Annotation(revision) = &reference else {
                unreachable!()
            };
            let fact = stored_annotation(reader, revision)?.fact;
            if fact.kind != AnnotationKind::Rubric || fact.key.as_ref() != Some(name) {
                return Err(unproven_retry(call));
            }
            if let [definition, _] = stored.as_slice() {
                annotations.push(definition.clone());
            }
            reference
        } else if let Some(local) = reader.named_rubric(name)? {
            local.fact.reference()
        } else {
            let definition = polylogue_model::rubrics::named(name)
                .ok_or_else(|| Failure::not_found(format!("unknown rubric {name}")))?;
            annotations.push(NewAnnotation {
                kind: AnnotationKind::Rubric,
                key: Some(name.clone()),
                value: Some(serde_json::to_value(definition).map_err(Failure::internal)?),
                links: Vec::new(),
                valid_until: None,
            });
            let first = polylogue_model::page::write_id(call.request_id, 1, 2);
            Reference::Annotation(RevisionReference::exact(first.clone(), first))
        };
        let run = RubricRun {
            rubric: Some(reference),
            population: Some(result.clone()),
            counts: Default::default(),
        };
        annotations.push(NewAnnotation {
            kind: AnnotationKind::RubricRun,
            key: None,
            value: Some(serde_json::to_value(run).map_err(Failure::internal)?),
            links: Vec::new(),
            valid_until: None,
        });
        Ok(UserWrite::Assert { annotations })
    })
}
