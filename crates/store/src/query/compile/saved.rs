//! Saved queries (`query:NAME`) and saved results (`result:<id>`): a
//! saved query where a condition stands is the relation binding bound it
//! to, and a saved result reads back the rows it stored.

use super::*;

impl Compiler<'_> {
    /// `query:NAME` where a condition stands, bound to its saved relation:
    /// the relation binds the unit's defaults by its own top-level
    /// conditions, wherever it stands.
    pub(super) fn saved_relation(
        &mut self,
        relation: &polylogue_query::filter::SavedRelation,
        scope: &RowContext,
        cx: LoweringContext<'_>,
    ) -> Result<String, QueryError> {
        let selection = &relation.selection;
        let defaults = selection.defaults.get(cx.measured);
        let mut parts = self.defaults(scope, defaults);
        if let Some(filter) = &selection.filter {
            let condition = self.lower(filter, scope, cx.inner()).map_err(|error| {
                error.inside_saved(&relation.name, &relation.text, relation.span.start)
            })?;
            parts.push(condition);
        }
        self.sessions_within_bounds(scope, defaults, &mut parts, selection.filter.is_some());
        let used = Definition {
            name: relation.name.clone(),
            revision: relation.revision.clone(),
        };
        if !self.definitions.contains(&used) {
            self.definitions.push(used);
        }
        Ok(if parts.is_empty() {
            "1".into()
        } else {
            format!("({})", chain(&parts, " AND "))
        })
    }
}

/// Decode the same declared identity for membership and projection.
fn saved_key(unit: Unit, alias: &str, index: usize) -> String {
    let count = units::spec(unit).identity.len();
    let nullable = u8::from(units::none_identifies(unit, index));
    format!("pl_saved_identity({alias}.identity_json, {index}, {count}, {nullable})")
}

impl Compiler<'_> {
    /// `in:result:ID`: the row's identity is one the result kept.
    pub(super) fn kept_rows(&mut self, result: &str, scope: &RowContext) -> String {
        let id = self.text_param(result);
        let terms = units::spec(scope.unit).identity;
        let mut row = Vec::new();
        let mut kept = Vec::new();
        for (index, term) in terms.iter().enumerate() {
            // IN can use the entire tuple as a lookup key, but SQL NULL
            // never equals NULL there. Blobs are outside the scalar key
            // domain, so an empty blob represents absence without taking
            // a value away from a real (even empty) text or numeric key.
            let key = |sql: String| {
                if units::none_identifies(scope.unit, index) {
                    format!("coalesce({sql}, X'')")
                } else {
                    sql
                }
            };
            row.push(key(units::identity_value(
                scope.unit, index, term, &scope.a,
            )));
            kept.push(key(saved_key(scope.unit, "k", index)));
        }
        format!(
            "({}) IN (SELECT {} FROM authored.saved_result_row k WHERE k.result={id} AND k.part='rows')",
            row.join(", "),
            kept.join(", ")
        )
    }
}

/// A query whose source is a saved result (`result:<id>`, `.rows` or
/// `.matches`): its stored values, read as they were kept, never re-run.
/// Only stages may follow.
impl Compiler<'_> {
    pub(super) fn saved_result_relation(
        &mut self,
        bound: &QueryBinding,
    ) -> Result<Relation, QueryError> {
        let query = bound.query();
        let Source::Result {
            reference,
            part,
            condition,
            ..
        } = &query.source
        else {
            return Err(QueryError::Invalid {
                message: "a saved result source is required".into(),
                position: 0,
            });
        };
        if condition.is_some() || !query.attach.is_empty() {
            return Err(QueryError::Invalid {
                message: "A saved result takes transforms, not conditions or attached rows".into(),
                position: 0,
            });
        }
        let id = reference.strip_prefix("result:").unwrap_or(reference);
        let saved_result = self
            .saved_results
            .get(id)
            .ok_or_else(|| QueryError::Unavailable {
                reason: format!("saved result {id:?} is unavailable"),
            })?;
        let schema = saved_result.output_schema(*part);
        let matched = *part == ResultPart::Matches;
        let part = if matched { "matches" } else { "rows" };
        let columns = if matched {
            &saved_result.match_columns
        } else {
            &saved_result.columns
        };
        if matched && columns.is_empty() {
            return Err(QueryError::Invalid {
                message: format!("result:{id} kept no match rows"),
                position: 0,
            });
        }
        let unit = Unit::from_name(&saved_result.unit).ok_or_else(|| QueryError::Unavailable {
            reason: format!(
                "saved result {id:?} has unknown unit {:?}",
                saved_result.unit
            ),
        })?;
        let shape = if matched {
            Shape::Matches
        } else {
            saved_result.shape.unwrap_or(Shape::Rows)
        };
        let id_param = self.text_param(id);
        let mut select = vec!["j.ordinal AS _pk".to_owned()];
        let mut projected = Vec::with_capacity(columns.len());
        for (index, column) in columns.iter().enumerate() {
            let path = self.text_param(&format!(
                "$.{}",
                serde_json::to_string(&column.name).expect("column name is JSON text")
            ));
            let value = if matches!(column.kind, ColKind::Ids | ColKind::Json) {
                format!("j.values_json -> {path}")
            } else if column.kind == ColKind::Money {
                // SavedResultSource as exact dollars; read back as nano-USD from its text.
                format!("pl_saved_money(j.values_json -> {path})")
            } else {
                format!("json_extract(j.values_json, {path})")
            };
            let slot = format!("_kept_value{index}");
            select.push(format!("{value} AS {}", column_sql(&slot)));
            let mut compiled = RelationColumn::new(column.clone(), slot);
            if let Some(declaration) = schema.fields.get(index) {
                compiled.use_declaration(declaration);
            }
            compiled.saved_time = column.kind == ColKind::Time;
            projected.push(compiled);
        }
        // Bind names once, before a projection can hide or rename the keys.
        let row_kind = if shape == Shape::Summary {
            RowKind::Summary
        } else if shape == Shape::Rows && saved_result.row_identity {
            let mut identity = vec![];
            let count = units::spec(unit).identity.len();
            for index in 0..count {
                let slot = format!("_kept_identity{index}");
                let part = saved_key(unit, "j", index);
                select.push(format!("{part} AS {slot}"));
                identity.push(slot);
            }
            RowKind::UnitRows {
                unit,
                columns: identity,
            }
        } else if !matched
            && !saved_result.output_metadata.keys.is_empty()
            && let Some(columns) = saved_result
                .output_metadata
                .keys
                .iter()
                .map(|name| {
                    projected
                        .iter()
                        .find(|field| field.name == *name)
                        .map(|field| field.slot.clone())
                })
                .collect::<Option<Vec<_>>>()
        {
            RowKind::Group { columns }
        } else {
            select.push(format!("json_array({id_param}, '{part}') AS _saved_source"));
            RowKind::Distinct {
                columns: vec!["_saved_source".into(), "_pk".into()],
            }
        };
        let sql = format!(
            "SELECT {} FROM authored.saved_result_row j WHERE j.result={id_param} AND j.part='{part}' ORDER BY j.ordinal",
            select.join(", ")
        );
        let mut relation = Relation::new(RowSql::Derived(sql), unit, shape, row_kind);
        relation.columns = projected;
        relation.identity.saved(id);
        if !matched {
            // The saved count covers the primary rows only. Matches have
            // their own population and must still be counted separately.
            relation.count = Some(format!(
                "SELECT row_count, 0 FROM authored.saved_result WHERE id={id_param}"
            ));
            relation.kept = Some(relations::KeptRows {
                result: id.to_owned(),
                basis: saved_result.output_metadata.basis.clone(),
            });
        }
        relation.order = vec![OrderKey {
            not_null: true,
            ..OrderKey::ascending("_pk")
        }];
        if self.explains {
            self.why.1 = format!(
                "SELECT count(*) FROM authored.saved_result_row j WHERE j.result={id_param} AND j.part='{part}'"
            );
        }
        Ok(relation)
    }
}
