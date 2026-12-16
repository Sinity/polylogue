//! The built-in annotation questions. A run records the exact definition it
//! used, so installing a newer collection cannot reinterpret earlier answers.
use crate::annotation::values::Rubric;
use std::{collections::BTreeMap, sync::LazyLock};

pub fn named(name: &str) -> Option<&'static Rubric> {
    static QUESTIONS: LazyLock<BTreeMap<String, Rubric>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("rubrics.json")).expect("built-in rubric data")
    });
    QUESTIONS.get(name)
}

#[cfg(test)]
mod tests;
