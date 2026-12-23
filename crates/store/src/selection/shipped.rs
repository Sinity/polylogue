//! Prepared built-in definitions, shared by readers with the same origin catalog.
use super::*;
use polylogue_query::{Bindings, Definitions, plan::CheckedQuery};
use std::sync::{Arc, Mutex};

static SHIPPED: Mutex<BTreeMap<Vec<String>, Arc<Definitions>>> = Mutex::new(BTreeMap::new());

pub fn shipped_bindings(origins: &[String]) -> Result<Arc<Definitions>, StoreError> {
    let mut cache = SHIPPED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(definitions) = cache.get(origins) {
        return Ok(Arc::clone(definitions));
    }
    let bindings = Bindings {
        origins: origins.to_vec(),
        ..Default::default()
    };
    let mut definitions = Definitions::new();
    for shipped in polylogue_model::saved_queries::SHIPPED_QUERIES {
        let plan = polylogue_query::plan::prepare(shipped.text, &bindings)?;
        let nodes = CheckedQuery::check(plan.query_object()?)?.saved_queries()?;
        let definition = nodes[&plan.query_id().to_string()].clone();
        definitions.insert(shipped.name.into(), definition);
        definitions.extend(nodes);
    }
    let definitions = Arc::new(definitions);
    cache.insert(origins.to_vec(), Arc::clone(&definitions));
    Ok(definitions)
}
