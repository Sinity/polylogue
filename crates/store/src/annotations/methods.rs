//! A method is checked at the calling reader's cut. Limit the source
//! population before ordering, aggregation and other transformations.
use crate::{
    Reader, Result, StoreError,
    query::{
        Options, Shape,
        compile::{Methods, lower_with_methods},
        execute::present,
    },
};
use polylogue_model::{
    annotation::values::{Check, Expectation, Method},
    read::{Applicability, ClaimCheck, MethodAssessment},
};
use std::collections::BTreeMap;

impl Reader<'_> {
    pub(crate) fn method_states(&self, target: &str, options: &Options) -> Result<String> {
        let mut states = BTreeMap::new();
        let mut records = self.conn()?.prepare_cached(
            "SELECT id,value FROM authored.annotation WHERE kind='method' ORDER BY id",
        )?;
        let mut rows = records.query([])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let id: String = row.get(0)?;
            let value: String = row.get(1)?;
            let method: Method = serde_json::from_str(&value).map_err(StoreError::stored_data)?;
            let state = self.assess_method(&method, target, options)?.state;
            states.insert(
                id,
                match state {
                    Applicability::Applicable => Some(true),
                    Applicability::NotApplicable => Some(false),
                    Applicability::Unassessed => None,
                },
            );
        }
        Ok(serde_json::to_string(&states)?)
    }

    pub fn assess_method(
        &self,
        method: &Method,
        target: &str,
        options: &Options,
    ) -> Result<MethodAssessment> {
        let mut conditions = BTreeMap::new();
        for condition in &method.conditions {
            self.check()?;
            let checked = self
                .method_condition(&condition.check, target, options)
                .unwrap_or_else(|reason| ClaimCheck::Unknown { reason });
            self.check()?;
            conditions.insert(condition.name.clone(), checked);
        }
        Ok(MethodAssessment::new(conditions))
    }

    fn method_condition(
        &self,
        check: &Check,
        target: &str,
        options: &Options,
    ) -> std::result::Result<ClaimCheck, String> {
        let mut opts = options.clone();
        opts.fields.clear();
        opts.page_size = Some(8);
        opts.embeddings = false;
        let expectation = check.expectation()?;
        let plan = self
            .prepare_query_plan(&check.query, &opts)
            .map_err(|error| error.to_string())?;
        opts.saved_results = plan.bindings().saved_results.clone();
        let program = lower_with_methods(&plan, None, &opts, Methods::Condition(target))
            .map_err(|error| error.to_string())?;
        if !program.incomplete.is_empty() {
            return Err(program.incomplete.join(", "));
        }
        self.validate_selection(&program)
            .map_err(|error| error.to_string())?;
        let mut page = self
            .query_page(&program, None)
            .map_err(|error| error.to_string())?;
        let count = if matches!(expectation, Expectation::Count(_)) {
            self.query_count(&program)
                .map_err(|error| error.to_string())?
                .map(|(n, _)| n)
        } else {
            None
        };
        let mut rows = Vec::new();
        for row in &mut page.rows {
            present(&program, row).map_err(|error| error.to_string())?;
            rows.push(
                row.as_object()
                    .ok_or("condition did not return rows")?
                    .clone(),
            );
        }
        ClaimCheck::assess(
            expectation,
            rows,
            page.more,
            count,
            program.shape == Shape::Summary,
        )
    }
}
