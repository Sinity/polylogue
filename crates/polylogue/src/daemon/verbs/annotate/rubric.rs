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
    write_once(call, |reader| {
        let mut annotations = Vec::new();
        let reference = if let Some(local) = reader.named_rubric(name)? {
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
