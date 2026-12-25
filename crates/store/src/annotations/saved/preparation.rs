//! Saved query text is prepared against the index the request resolves on.
//! Each accepted plan becomes visible to subsequent references in this request.
use super::*;
use crate::{
    selection::{Plan, ProvisionalQueries},
    user_writes::PreparationContext,
};
use polylogue_query::{QueryError, plan::CheckedQuery};
use query_language::identity::QueryId;

pub(crate) struct SavedPreparation<'a> {
    original: &'a Connection,
    authored: &'a Connection,
    context: &'a PreparationContext,
    pending: &'a mut ProvisionalQueries,
}
impl<'a> SavedPreparation<'a> {
    pub(crate) fn new(
        original: &'a Connection,
        authored: &'a Connection,
        context: &'a PreparationContext,
        pending: &'a mut ProvisionalQueries,
    ) -> Self {
        Self {
            original,
            authored,
            context,
            pending,
        }
    }
    fn prepare(&mut self, text: &str) -> Result<Plan> {
        // A saved `self` stays symbolic: each later caller binds it.
        let plan = crate::selection::prepare_query_plan_on(
            self.original,
            self.authored,
            text,
            &self.context.bindings().origins,
            Some(self.pending),
        )?;
        self.pending.record(&plan)?;
        Ok(plan)
    }
    fn saved_plan(&mut self, hash: QueryId) -> Result<Plan> {
        let stored = crate::query_objects::query_object_on(self.original, &hash.to_string())?;
        let checked = match stored {
            Some(object) => CheckedQuery::check(object)?,
            None => self.pending.object(hash).cloned().ok_or_else(|| {
                StoreError::ReferenceUnavailable {
                    reference: format!("query:{hash}"),
                    reason: "the saved query object is missing".into(),
                }
            })?,
        };
        self.pending.keep(checked.clone())?;
        Ok(checked.into_plan())
    }
    fn denominator(&mut self, reference: Option<&str>) -> Result<Option<QueryId>> {
        reference
            .map(|reference| {
                let hash = polylogue_query::plan::query_id_from_reference(reference)?;
                self.saved_plan(hash)?;
                Ok(hash)
            })
            .transpose()
    }
    fn figure_denominator(plan: &Plan, denominator: Option<QueryId>) -> Result<()> {
        if plan.requires_denominator() && denominator.is_none() {
            return Err(QueryError::Invalid {
                message: "a saved measure or aggregate needs the rows its figure is out of: add --denominator 'QUERY'".into(),
                position: 0,
            }
            .into());
        }
        Ok(())
    }
    pub(crate) fn resolve(&mut self, input: SavedInput<'_>) -> Result<values::SavedQuery> {
        match input {
            SavedInput::Text { text, denominator } => {
                let plan = self.prepare(text)?;
                let denominator = denominator
                    .map(|text| self.prepare(text).map(|plan| plan.query_id()))
                    .transpose()?;
                Self::figure_denominator(&plan, denominator)?;
                Ok(values::SavedQuery {
                    text: text.into(),
                    hash: BlobHash(plan.query_id().0),
                    denominator: denominator.map(|hash| format!("query:{hash}")),
                })
            }
            SavedInput::Stored { value, changed } => {
                let expected = QueryId(value.hash.0);
                let plan = if changed {
                    self.prepare(&value.text)?
                } else {
                    self.saved_plan(expected)?
                };
                if plan.query_id() != expected {
                    return Err(crate::StoreError::internal(
                        "saved_query hash does not identify its prepared text",
                    ));
                }
                let denominator = self.denominator(value.denominator.as_deref())?;
                Self::figure_denominator(&plan, denominator)?;
                Ok(value.clone())
            }
        }
    }
}
