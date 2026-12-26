//! Named-query identity and ordered, fragmentable history from one pinned reader.
use super::*;
use polylogue_model::saved_queries::{DependentSavedQuery, SavedQueryRecord};
use polylogue_model::{BlobHash, Reference, RevisionReference};

pub(super) struct SavedQuery {
    pub header: SavedQueryHeader,
    pub seed: BlobHash,
    query: SavedQueryRecord,
    selection_query_id: query_language::identity::QueryId,
    dependents: Vec<DependentSavedQuery>,
}

fn seed(operation: &Context) -> Result<BlobHash, Error> {
    if let Some(request) = operation.invocation().accepted_request() {
        let hash = canonical_json::canonical_hash(
            "saved-query-reading",
            &(
                &operation.invocation().machine,
                &operation.invocation().authorship,
                &request.request_id,
            ),
        )
        .map_err(Error::internal)?;
        Ok(BlobHash(*hash.as_bytes()))
    } else {
        Ok(BlobHash::of(
            crate::operation::new_run_id().to_string().as_bytes(),
        ))
    }
}

pub(super) fn prepare(
    reader: &Reader<'_>,
    selection: &ReadSelection<'_>,
    operation: &Context,
) -> Result<Option<SavedQuery>, Error> {
    let definition = match selection {
        ReadSelection::Query { selection, .. } => {
            selection.plan().saved_source().and_then(|name| {
                selection
                    .definitions()
                    .iter()
                    .find(|definition| definition.name == name)
            })
        }
        ReadSelection::Fixed(selection) => selection.saved_definition(),
    };
    let Some(definition) = definition else {
        return Ok(None);
    };
    let bare_name = definition
        .name
        .rsplit_once('@')
        .map_or(definition.name.as_str(), |(name, _)| name);
    let Some(mut query) = reader.saved_query_record(bare_name)? else {
        return Ok(None);
    };
    let selected_revision = Reference::Annotation(RevisionReference::exact(
        definition.root.clone(),
        definition.revision.clone(),
    ))
    .to_string();
    if !query
        .revisions
        .iter()
        .any(|revision| revision.reference == selected_revision)
    {
        // A withdrawn authored saved query may leave its built-in saved query in force.
        return Ok(None);
    }
    let dependents = reader.dependent_saved_queries(&query.dependents)?;
    let self_query_id = format!("query:{}", selection.query_id());
    if !dependents
        .iter()
        .any(|dependent| format!("query:{}", dependent.value.hash) == self_query_id)
    {
        // Queuing this read's own query must not change its own history.
        // A current saved query remains a real dependent with its Save call.
        query
            .dependents
            .retain(|reference| *reference != self_query_id);
    }
    Ok(Some(SavedQuery {
        seed: seed(operation)?,
        header: SavedQueryHeader {
            name: query.name.clone(),
            selected_revision,
            query_id: Reference::Query {
                key: definition.query_id.to_string(),
                parameters: vec![],
            },
        },
        selection_query_id: selection.query_id(),
        query,
        dependents,
    }))
}

impl SavedQuery {
    /// Immutable authored revisions and saved result and query IDs stand for their complete
    /// bodies. Version work follows their count, never the length of their text.
    fn version_material(&self) -> Result<Vec<u8>, Error> {
        serde_json::to_vec(&(
            &self.header,
            self.selection_query_id,
            self.query
                .revisions
                .iter()
                .map(|revision| (&revision.reference, &revision.standing))
                .collect::<Vec<_>>(),
            self.query
                .saved_rows
                .iter()
                .map(|saved_result| &saved_result.result)
                .collect::<Vec<_>>(),
            &self.query.watch,
            &self.query.dependents,
            self.dependents
                .iter()
                .map(|dependent| (&dependent.name, dependent.revision.to_string()))
                .collect::<Vec<_>>(),
        ))
        .map_err(Error::internal)
    }
    pub(super) fn version(&self) -> Result<BlobHash, Error> {
        Ok(BlobHash::of(&self.version_material()?))
    }
    pub(super) fn item_count(&self) -> usize {
        self.query.revisions.len() + self.query.saved_rows.len() + 1 + self.query.dependents.len()
    }
    pub(super) fn item(&self, ordinal: usize, seed: BlobHash) -> Result<ReadItem, Error> {
        let (reference, item) = if ordinal < self.query.revisions.len() {
            let revision = self.query.revisions[ordinal].clone();
            (
                revision.reference.clone(),
                SavedQueryItem::Revision(revision),
            )
        } else {
            let ordinal = ordinal - self.query.revisions.len();
            if ordinal < self.query.saved_rows.len() {
                let saved_result = self.query.saved_rows[ordinal].clone();
                (
                    saved_result.result.clone(),
                    SavedQueryItem::SavedResult(saved_result),
                )
            } else {
                let ordinal = ordinal - self.query.saved_rows.len();
                if ordinal == 0 {
                    (
                        format!("query:{}", self.query.name),
                        SavedQueryItem::Watch {
                            reference: self.query.watch.clone(),
                        },
                    )
                } else {
                    let reference = self.query.dependents.get(ordinal - 1).ok_or_else(|| {
                        Error::stale_cursor("the saved-query history item no longer exists")
                    })?;
                    let mut resave = Vec::new();
                    for dependent in &self.dependents {
                        if *reference != format!("query:{}", dependent.value.hash) {
                            continue;
                        }
                        let mut step = serde_json::json!({"verb":"save","name":dependent.name});
                        if let Some(denominator) = &dependent.value.denominator {
                            step["denominator"] = serde_json::Value::String(denominator.clone());
                        }
                        let arguments =
                            serde_json::json!({"selection":dependent.value.text,"steps":[step]});
                        let identity = canonical_json::canonical_hash(
                            "saved-query-resave",
                            &(seed, dependent.revision.to_string(), &arguments),
                        )
                        .map_err(Error::internal)?;
                        resave.push(ReadyCall {
                            request: command_surface::RunnableRequest::new(
                                "rows",
                                arguments,
                                format!("saved-query-resave-{}", identity.to_hex()),
                            ),
                        });
                    }
                    (
                        reference.clone(),
                        SavedQueryItem::Dependent {
                            reference: reference.clone(),
                            resave,
                        },
                    )
                }
            }
        };
        Ok(ReadItem {
            source: Source::record(reference),
            kind: ItemKind::Card {
                card: Box::new(Card::SavedQuery {
                    item: Box::new(item),
                }),
            },
        })
    }
}

#[cfg(test)]
mod tests;
