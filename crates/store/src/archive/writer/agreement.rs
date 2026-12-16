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
    /// The longest prefix proved by any path from one of the given chains.
    /// Every parent is older. Carry the strongest bound up the forest in
    /// descending order, then down to all other branches in ascending order.
    /// A path can prove only as much as its weakest link.
    pub(crate) fn known_from(&self, chains: impl IntoIterator<Item = i64>) -> BTreeMap<i64, u64> {
        let mut bounds: BTreeMap<_, _> = chains.into_iter().map(|n| (n, u64::MAX)).collect();
        let mut extend = |from, to, length| {
            if let Some(&prefix) = bounds.get(&from) {
                let bound = bounds.entry(to).or_insert(0);
                *bound = (*bound).max(prefix.min(length));
            }
        };
        for (&child, edge) in self.0.iter().rev() {
            if let Some(parent) = edge.begins_like {
                if parent >= child || !self.0.contains_key(&parent) {
                    return BTreeMap::new();
                }
                extend(child, parent, edge.agrees_to);
            }
        }
        for (&child, edge) in &self.0 {
            if let Some(parent) = edge.begins_like {
                extend(parent, child, edge.agrees_to);
            }
        }
        bounds
    }

    /// The agreement of new bytes with the earlier chains of this input.
    /// `latest` is the chain of the most recent revision. Ties go to the chain
    /// that started newest. `compare(chain, from)` returns the first differing
    /// byte at or after `from`, or the shorter length when one begins the other.
    pub fn agreement(
        &self,
        latest: Option<i64>,
        size: u64,
        lengths: &BTreeMap<i64, u64>,
        mut compare: impl FnMut(i64, u64) -> Result<u64>,
    ) -> Result<Agreement> {
        let Some(latest) = latest.filter(|_| size > 0) else {
            return Ok(Agreement::NONE);
        };
        // A bad link can invalidate every bound that crosses it. Use the
        // bytes directly if the recorded links do not form a valid forest.
        let usable_bounds = self.0.iter().all(|(&chain, edge)| {
            edge.begins_like.is_none_or(|parent| {
                [chain, parent].into_iter().all(|end| {
                    lengths
                        .get(&end)
                        .is_some_and(|&length| edge.agrees_to <= length)
                })
            })
        });
        let bounds = if usable_bounds {
            self.known_from([latest])
        } else {
            BTreeMap::new()
        };
        let exact = if lengths.get(&latest).is_some_and(|&length| length > 0) {
            compare(latest, 0)?
        } else {
            0
        };
        let mut best = (exact, latest);
        for &chain in self.0.keys().rev() {
            let Some(&length) = lengths.get(&chain) else {
                continue;
            };
            let end = size.min(length);
            if chain == latest || (end, chain) <= best {
                continue;
            }
            // Chains in another tree of the input are known to agree on nothing.
            let known = bounds.get(&chain).copied().unwrap_or(0);
            let value = if known > exact {
                exact
            } else if known == end {
                end
            } else {
                compare(chain, known)?
            };
            best = best.max((value, chain));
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
        let agrees_to = u64::try_from(row.agrees_to).map_err(|error| {
            crate::StoreError::stored(2, format!("negative chain agreement: {error}"))
        })?;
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

/// Where two streams positioned at `from` first differ, or the shorter
/// length when one begins the other. Bytes before `from` are known to agree.
pub(crate) fn first_difference(
    mut a: impl std::io::Read,
    mut b: impl std::io::Read,
    from: u64,
) -> Result<u64> {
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
