//! A read position, `INDEX_INSTANCE:INDEX:INPUTS:AUTHORED:QUERIES`: the index
//! instance, the index's commit number, and the commit numbers of the three
//! archive files a read saw. Each archive file counts its own commits.
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;

/// Built only by [`ReadPosition::new`], which the text form, the JSON form
/// and stored values all go through, so every position holds a nonempty
/// index instance without whitespace or colons and non-negative commit
/// numbers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct ReadPosition {
    pub index_instance: String,
    pub index: i64,
    pub inputs: i64,
    pub authored: i64,
    pub queries: i64,
}

impl ReadPosition {
    /// The position with these parts; `None` when one is outside its domain.
    pub fn new(
        index_instance: String,
        index: i64,
        inputs: i64,
        authored: i64,
        queries: i64,
    ) -> Option<Self> {
        let instance_ok = !index_instance.is_empty()
            && !index_instance
                .chars()
                .any(|c| c == ':' || c.is_whitespace());
        let numbers_ok = [index, inputs, authored, queries].iter().all(|n| *n >= 0);
        (instance_ok && numbers_ok).then_some(Self {
            index_instance,
            index,
            inputs,
            authored,
            queries,
        })
    }

    /// The text form; `None` for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split(':');
        let index_instance = parts.next()?;
        let mut number = || parts.next()?.parse::<i64>().ok();
        let (index, inputs, authored, queries) = (number()?, number()?, number()?, number()?);
        if parts.next().is_some() {
            return None;
        }
        Self::new(index_instance.into(), index, inputs, authored, queries)
    }
}

/// The JSON object's fields, before [`ReadPosition::new`] checks them.
#[derive(Deserialize)]
struct ReadPositionFields {
    index_instance: String,
    index: i64,
    inputs: i64,
    authored: i64,
    queries: i64,
}

impl<'de> Deserialize<'de> for ReadPosition {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let f = ReadPositionFields::deserialize(deserializer)?;
        Self::new(f.index_instance, f.index, f.inputs, f.authored, f.queries).ok_or_else(|| {
            serde::de::Error::custom(
                "a read position needs a nonempty index instance without whitespace or colons \
                 and non-negative commit numbers",
            )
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

/// A feed can resume authored changes only if the commit at the saved
/// number still belongs to the same history. Plain read positions carry
/// no such proof. Commit zero always names the empty prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedPosition {
    pub read: ReadPosition,
    pub authored_identity: Option<String>,
}

impl FeedPosition {
    pub fn parse(text: &str) -> Option<Self> {
        if let Some(read) = ReadPosition::parse(text) {
            return Some(Self {
                read,
                authored_identity: None,
            });
        }
        let (prefix, identity) = text.rsplit_once(':')?;
        let read = ReadPosition::parse(prefix)?;
        (read.authored > 0
            && identity.len() == 32
            && identity.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| Self {
            read,
            authored_identity: Some(identity.to_ascii_uppercase()),
        })
    }
}

impl fmt::Display for FeedPosition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.read.fmt(f)?;
        if let Some(identity) = &self.authored_identity {
            write!(f, ":{identity}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
