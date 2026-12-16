//! Runs address occurrences of an immutable result. Two appearances of a
//! session are distinct review targets, even when their content is equal.
use super::*;
use polylogue_model::{annotation::values, read::RubricProgress};

row! {
    struct Population { rows: u64, }
    statements {
        const SIZE = "SELECT row_count AS rows FROM authored.saved_result WHERE id=?1";
    }
}
row! {
    struct Answer { root:String, id:String, target:String, }
    statements {
        const OF_RUN = "SELECT a.root,a.id,t.ref AS target FROM authored.annotation_link o
            JOIN authored.annotation a ON a.id=o.annotation
            JOIN authored.revision_standing s ON s.kind='annotation' AND s.id=a.id AND s.state='current'
            JOIN authored.annotation_link t ON t.annotation=a.id AND t.role='about'
            WHERE o.role='origin' AND o.ref=?1 AND a.kind='rubric_value' ORDER BY a.id";
    }
}

pub(super) fn population_size(conn: &Connection, id: &str) -> Result<u64> {
    conn.maybe(&Population::SIZE, [id])?
        .map(|p| p.rows)
        .ok_or_else(|| StoreError::NotFound(format!("result:{id}")))
}

pub(crate) fn answers(conn: &Connection, run: &Reference) -> Result<Vec<Reference>> {
    Ok(conn
        .all(&Answer::OF_RUN, [run.to_string()])?
        .into_iter()
        .map(|r| Reference::Annotation(RevisionReference::exact(r.root, r.id)))
        .collect())
}

impl crate::Reader<'_> {
    pub fn named_rubric(&self, name: &str) -> Result<Option<Annotation>> {
        single_named_current(self.conn()?, AnnotationKind::Rubric, name)
    }
    pub fn rubric_progress(&self, run: &AnnotationFact) -> Result<Option<RubricProgress>> {
        let values::Value::RubricRun(value) = run.validate().map_err(StoreError::stored_data)?
        else {
            return Ok(None);
        };
        let Some(Reference::Result { id, row: None }) = &value.population else {
            return Ok(None);
        };
        let conn = self.conn()?;
        let Some(population) = conn.maybe(&Population::SIZE, [id])? else {
            return Ok(None);
        };
        let mut answered = BTreeSet::new();
        for row in conn.all(&Answer::OF_RUN, [run.reference().to_string()])? {
            self.check()?;
            if let Reference::Result {
                id: target,
                row: Some(n),
            } = Reference::parse(&row.target).map_err(StoreError::stored_data)?
                && target == *id
                && n < population.rows
            {
                answered.insert(n);
            }
        }
        let answered = answered.len() as u64;
        Ok(Some(RubricProgress {
            rows: population.rows,
            answered,
            remaining: population.rows - answered,
        }))
    }
}

#[cfg(test)]
pub(super) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<Population>();
    check.row::<Answer>();
}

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
