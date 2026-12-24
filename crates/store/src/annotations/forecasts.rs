//! How a forecast came out: the outcome recorded as a reply to it.
use super::*;
use polylogue_model::annotation::values;

impl crate::Reader<'_> {
    pub fn forecast_resolution(
        &self,
        forecast: &AnnotationFact,
    ) -> Result<polylogue_model::read::ForecastResolution> {
        use polylogue_model::read::ForecastResolution as Resolution;
        let mut answers = std::collections::BTreeMap::new();
        let family = Reference::Annotation(RevisionReference {
            root: forecast.root.clone(),
            revision: None,
        });
        for target in [forecast.reference(), family] {
            let complete = self.visit_annotation_references_linked(
                &target,
                &[LinkRole::RepliesTo],
                |revision| {
                    if let Some(row) = self.annotation(&revision)?
                        && row.fact.kind == AnnotationKind::Outcome
                    {
                        answers.insert(row.fact.id.clone(), row.fact);
                    }
                    Ok(ControlFlow::Continue(()))
                },
            )?;
            debug_assert!(complete.is_continue());
        }
        let Some((_, reply)) = answers.pop_first() else {
            return Ok(Resolution::Unresolved);
        };
        if !answers.is_empty() {
            return Ok(Resolution::Conflicting);
        }
        let (Some(written), Some(at)) = (forecast.created_at, reply.created_at) else {
            return Ok(Resolution::Undated);
        };
        if written >= at {
            return Ok(Resolution::AlreadyResolved);
        }
        let values::Value::Outcome(outcome) = reply.validate().map_err(StoreError::stored_data)?
        else {
            return Err(StoreError::stored_data("expected outcome"));
        };
        Ok(Resolution::Eligible {
            resolution: reply.reference(),
            at,
            outcome,
        })
    }
}
