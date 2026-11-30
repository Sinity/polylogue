//! Where each new chain of an input stops agreeing with what came before.
//!
//! When a chain is stored, the record keeps the earlier chain of the same
//! input its bytes begin like for longest (the newest of equals), and
//! through which byte. Each chain names one earlier chain, so an input's
//! chains form a tree, and how far any two of them are known to agree is
//! the smallest agreement on the path between them: a lower bound, never
//! longer than the true one.
//!
//! The comparison that finds a new chain's agreement reads bytes only where
//! arithmetic over recorded values cannot decide. The new bytes are
//! compared with the input's latest chain first, which gives their exact
//! agreement `d`. For every other earlier chain the known agreement `a`
//! with the latest is a lower bound: either chain may have grown by appends
//! after it was recorded. When `a` exceeds `d`, the new bytes agree with
//! that chain exactly through `d`. Otherwise they agree through at least
//! `a` and possibly further, and those bytes are compared from `a` on.
use crate::Result;
use crate::row::{Rows as _, row};
use std::collections::BTreeMap;
use std::io::Read as _;

/// One chain's record: the earlier chain it begins like and through which
/// byte.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct Agreement {
    pub begins_like: Option<i64>,
    pub agrees_to: u64,
}

impl Agreement {
    pub const NONE: Self = Self {
        begins_like: None,
        agrees_to: 0,
    };
}

/// The recorded chains of one input, by chain number.
#[derive(Debug, Clone, Default)]
pub struct Chains(pub BTreeMap<i64, Agreement>);

impl Chains {
    /// The chains connected to `chain` by agreements that reach `end`.
    /// Each edge proves the bytes from zero through that bound are alike.
    pub(crate) fn matching_through(&self, chain: i64, end: u64) -> std::collections::BTreeSet<i64> {
        use std::collections::BTreeSet;

        let mut children = BTreeMap::<_, Vec<_>>::new();
        for (&child, agreement) in &self.0 {
            if let Some(parent) = agreement.begins_like.filter(|_| agreement.agrees_to >= end) {
                children.entry(parent).or_default().push(child);
            }
        }
        let mut pending = vec![chain];
        let mut matching = BTreeSet::new();
        while let Some(current) = pending.pop() {
            if !matching.insert(current) {
                continue;
            }
            if let Some(children) = children.get(&current) {
                pending.extend(children);
            }
            if let Some(agreement) = self.0.get(&current)
                && let Some(parent) = agreement.begins_like.filter(|_| agreement.agrees_to >= end)
            {
                pending.push(parent);
            }
        }
        matching.remove(&chain);
        matching
    }

    /// How far chains `a` and `b` are known to agree: the smallest
    /// agreement on the path between them; `None` when either is unknown.
    pub fn known(&self, a: i64, b: i64) -> Option<u64> {
        if a == b {
            return Some(u64::MAX);
        }
        let path = |mut chain: i64| {
            let mut path = vec![(chain, u64::MAX)];
            while let Some(Agreement {
                begins_like: Some(parent),
                agrees_to,
            }) = self.0.get(&chain).copied()
            {
                path.push((parent, agrees_to));
                chain = parent;
            }
            path
        };
        let (from_a, from_b) = (path(a), path(b));
        // The weights on each path from a chain up to an ancestor; the first
        // ancestor both reach joins them.
        let mut least = u64::MAX;
        for (n, (chain, weight)) in from_a.iter().enumerate() {
            if n > 0 {
                least = least.min(*weight);
            }
            let mut other = u64::MAX;
            for (m, (shared, weight)) in from_b.iter().enumerate() {
                if m > 0 {
                    other = other.min(*weight);
                }
                if shared == chain {
                    return Some(least.min(other));
                }
            }
        }
        None
    }

    /// The agreement of new bytes with the earlier chains of this input.
    /// `latest` is the input's newest earlier chain and `compare(chain,
    /// from)` the first byte at which the new bytes and `chain` differ,
    /// comparing from `from` (bytes before it are known to be alike), or the
    /// shorter length when one begins the other.
    pub fn agreement(
        &self,
        latest: Option<i64>,
        mut compare: impl FnMut(i64, u64) -> Result<u64>,
    ) -> Result<Agreement> {
        let Some(latest) = latest else {
            return Ok(Agreement::NONE);
        };
        let exact = compare(latest, 0)?;
        let mut best = (exact, latest);
        for (&chain, _) in self.0.iter().rev() {
            if chain == latest {
                continue;
            }
            // Chains in another tree of the input are known to agree on nothing.
            let known = self.known(latest, chain).unwrap_or(0);
            let value = if known > exact {
                exact
            } else {
                compare(chain, known)?
            };
            // Newest of equals: chains are visited newest first.
            if value > best.0 {
                best = (value, chain);
            }
        }
        Ok(if best.0 == 0 {
            Agreement::NONE
        } else {
            Agreement {
                begins_like: Some(best.1),
                agrees_to: best.0,
            }
        })
    }
}

row! {
    /// One chain's stored agreement with the earlier chain it begins like.
    struct ChainRow {
        number: i64,
        begins_like: Option<i64>,
        agrees_to: i64,
    }
    statements {
        const OF_INPUT = "SELECT number, agrees_with_chain AS begins_like, agrees_through AS agrees_to FROM inputs.chain
            WHERE input = ?1 ORDER BY number";
    }
}

/// The recorded chains of `input`, on a connection with the archive's
/// source names.
pub fn recorded(conn: &rusqlite::Connection, input: &str) -> Result<Chains> {
    let mut chains = Chains::default();
    for row in conn.all(&ChainRow::OF_INPUT, [input])? {
        let agrees_to = u64::try_from(row.agrees_to)
            .map_err(|_| crate::StoreError::stored(2, "negative chain agreement"))?;
        chains.0.insert(
            row.number,
            Agreement {
                begins_like: row.begins_like,
                agrees_to,
            },
        );
    }
    Ok(chains)
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ChainRow>();
}

/// Where two streams of bytes first differ, both read from `from` on (the
/// bytes before it are known to be alike); the shorter length when one
/// begins the other.
pub fn first_difference(
    mut a: impl std::io::Read,
    mut b: impl std::io::Read,
    from: u64,
) -> Result<u64> {
    std::io::copy(&mut (&mut a).take(from), &mut std::io::sink())?;
    std::io::copy(&mut (&mut b).take(from), &mut std::io::sink())?;
    let (mut left, mut right) = (vec![0; 64 << 10], vec![0; 64 << 10]);
    let mut at = from;
    loop {
        let n = fill(&mut a, &mut left)?;
        let m = fill(&mut b, &mut right)?;
        let both = n.min(m);
        if let Some(differs) = left[..both]
            .iter()
            .zip(&right[..both])
            .position(|(x, y)| x != y)
        {
            return Ok(at + differs as u64);
        }
        at += both as u64;
        if n != m || n < left.len() {
            return Ok(at);
        }
    }
}

/// Reads until `buffer` is full or the stream ends.
fn fill(reader: &mut impl std::io::Read, buffer: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

#[cfg(test)]
mod tests;
