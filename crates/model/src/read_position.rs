//! A read position, `INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`: the index
//! instance, the index's commit number, and the commit numbers of the three
//! archive files a read saw. Each archive file counts its own commits.
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReadPosition {
    pub index_instance: String,
    pub index: i64,
    pub inputs: i64,
    pub authored: i64,
    pub queries: i64,
}

impl ReadPosition {
    /// The text form; `None` for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split(':');
        let index_instance = parts.next()?;
        let mut number = || parts.next()?.parse::<i64>().ok().filter(|n| *n >= 0);
        let (index, inputs, authored, queries) = (number()?, number()?, number()?, number()?);
        if index_instance.is_empty()
            || index_instance.chars().any(char::is_whitespace)
            || parts.next().is_some()
        {
            return None;
        }
        Some(Self {
            index_instance: index_instance.into(),
            index,
            inputs,
            authored,
            queries,
        })
    }
}

impl fmt::Display for ReadPosition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}:{}:{}",
            self.index_instance, self.index, self.inputs, self.authored, self.queries
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_form_round_trips_and_refuses_other_text() {
        let position = ReadPosition::parse("i1:7:40:3:12").unwrap();
        assert_eq!(position.inputs, 40);
        assert_eq!(position.to_string(), "i1:7:40:3:12");
        for bad in [
            "",
            "i1:7:40",
            "i1:7:40:3:12:9",
            ":1:2:3:4",
            "i1:-1:2:3:4",
            "i 1:1:2:3:4",
        ] {
            assert_eq!(ReadPosition::parse(bad), None, "{bad}");
        }
    }
}
