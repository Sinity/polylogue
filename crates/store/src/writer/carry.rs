//! Parses a new parser version leaves as they are. An origin can declare
//! what the latest change of a parser part reads otherwise
//! ([`polylogue_sources::origin::NarrowChange`]). At the index's open, a
//! chain parsed under a covered version that states nothing the change
//! touches takes the new version, with what its records held restated under
//! the new declarations. It is then what parsing it again would give. Every
//! other chain keeps its version, and catch-up reads it again.

use crate::Result;
use polylogue_model::{Block, HeldFields, UnexpectedField};
use polylogue_sources::fields::Fields;
use polylogue_sources::origin::{NarrowChange, ORIGINS};
use rusqlite::{Connection, TransactionBehavior, params};
use std::collections::HashSet;

/// An input's key and one of its chains.
type Chain = (i64, i64);

pub(super) fn carry_unchanged_parses(index: &mut Connection, inputs: u64) -> Result<()> {
    let versions = crate::stored_chains::parser_versions_at(index, inputs)?;
    for origin in ORIGINS {
        for (before, changes) in origin.narrow_predecessors() {
            if versions
                .as_ref()
                .is_some_and(|seen| !seen.contains(&before))
            {
                continue;
            }
            carry(
                index,
                origin.name,
                &before,
                &origin.parse_version(),
                &changes,
            )?;
        }
    }
    Ok(())
}

fn carry(
    index: &mut Connection,
    origin: &str,
    before: &str,
    now: &str,
    changes: &[&NarrowChange],
) -> Result<()> {
    let started = std::time::Instant::now();
    let tx = index.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let chains: HashSet<Chain> = tx
        .prepare(
            "SELECT p.input_pk, p.chain FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
             WHERE k.origin = ?1 AND p.parser_version = ?2 AND p.state = 'parsed'
               AND p.force_reparse = 0 AND (NOT ?3 OR p.unreadable = 0)",
        )?
        .query_map(
            params![
                origin,
                before,
                changes.iter().any(|change| change.retry_unreadable)
            ],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?
        .collect::<rusqlite::Result<_>>()?;
    if chains.is_empty() {
        return Ok(());
    }
    let touched = chains_stating(&tx, origin, &chains, changes)?;
    let fields: Vec<_> = changes
        .iter()
        .flat_map(|change| change.fields)
        .map(|&(counted, fields)| FieldChange::new(counted, fields))
        .collect();
    let mut carried = 0_u64;
    for chain in chains.difference(&touched) {
        if restate_fields(&tx, *chain, &fields)? {
            take_version(&tx, *chain, before, now)?;
            carried += 1;
        }
    }
    crate::archive::bump_counter(&tx)?;
    tx.commit()?;
    crate::log!(
        info,
        "writer: {origin} parser {before} -> {now}: {carried} of {} files keep their parse, checked in {:.3} s; the others are read again",
        chains.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The `chains` that state a user message whose text a change may affect.
/// Every statement of such a message is read, shown or not: a chain can
/// state other content than the message shows.
fn chains_stating(
    tx: &Connection,
    origin: &str,
    chains: &HashSet<Chain>,
    changes: &[&NarrowChange],
) -> Result<HashSet<Chain>> {
    let prompts = changes.iter().filter_map(|change| change.prompt);
    if prompts.clone().next().is_none() {
        return Ok(HashSet::new());
    }
    let wanted = |text: &str| prompts.clone().any(|matches| matches(text));
    // `message_told` and `message_marked` hold the few user messages of a
    // session, so its other messages are not read.
    let mut statements: Vec<(i64, i64, Chain)> = tx
        .prepare(
            "WITH told(pk) AS (
                 SELECT m.pk FROM session s CROSS JOIN message m ON m.session_pk = s.pk
                 WHERE s.origin = ?1 AND m.role = 'user' AND m.written_by IN ('human', 'model')
                   AND m.duplicate_of IS NULL
                 UNION
                 SELECT m.pk FROM session s CROSS JOIN message m ON m.session_pk = s.pk
                 WHERE s.origin = ?1 AND m.role = 'user' AND m.duplicate_of IS NOT NULL)
             SELECT p.content_group, p.pk, p.input_pk, p.chain
             FROM told CROSS JOIN message_parse p ON p.message_pk = told.pk
             UNION ALL
             SELECT p.content_group, p.pk, p.input_pk, p.chain
             FROM message_parse p WHERE p.message_pk IS NULL",
        )?
        .query_map([origin], |row| {
            Ok((row.get(0)?, row.get(1)?, (row.get(2)?, row.get(3)?)))
        })?
        .filter(|row| {
            row.as_ref()
                .map_or(true, |(_, _, chain)| chains.contains(chain))
        })
        .collect::<rusqlite::Result<_>>()?;
    // Statements of one content group are decompressed once.
    statements.sort_unstable();
    let mut reader = crate::content::Reader::with_group_cache();
    // A previous parser may have accepted a sender link even on an
    // unattributed prompt, outside the human/model partial index above.
    let mut found: HashSet<Chain> = tx
        .prepare("SELECT input_pk, source_chain FROM session_link WHERE reason='send'")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (_, statement, chain) in statements {
        if found.contains(&chain) {
            continue;
        }
        let stated = crate::read::read_statement(tx, &mut reader, statement)?;
        let holds = |block: &Block| matches!(block, Block::Text { text } if wanted(text.as_str()));
        if stated.message.blocks.iter().any(holds) {
            found.insert(chain);
        }
    }
    Ok(found)
}

/// The same declaration applies to every eligible chain. Compute the
/// diagnostic names once, including the counted kind (which can differ
/// from the declaration's record kind).
struct FieldChange {
    fields: &'static Fields,
    kind: &'static str,
    prefix: String,
    read: HashSet<&'static str>,
}

impl FieldChange {
    fn new(counted: &str, fields: &'static Fields) -> Self {
        Self {
            fields,
            kind: fields.kind(counted),
            prefix: format!("field:{counted}."),
            read: fields.read_paths().collect(),
        }
    }

    /// The primary key groups unread fields by chain and counted kind.
    /// Seek to that prefix and stop at the first other kind. Finish
    /// reading before deleting any row under the cursor.
    fn clear_read(&self, tx: &Connection, chain: Chain) -> Result<()> {
        let mut remove = Vec::new();
        {
            let mut query = tx.prepare_cached(
                "SELECT item FROM parse_unused
                 WHERE input_pk=?1 AND chain=?2 AND item>=?3 ORDER BY item",
            )?;
            let mut rows = query.query(params![chain.0, chain.1, self.prefix])?;
            while let Some(row) = rows.next()? {
                let item: String = row.get(0)?;
                let Some(path) = item.strip_prefix(&self.prefix) else {
                    break;
                };
                if self.read.contains(path) {
                    remove.push(item);
                }
            }
        }
        for item in remove {
            tx.prepare_cached(
                "DELETE FROM parse_unused WHERE input_pk = ?1 AND chain = ?2 AND item = ?3",
            )?
            .execute(params![chain.0, chain.1, item])?;
        }
        Ok(())
    }
}

/// Restates what a chain's records held under the changed declarations.
/// False, with nothing written, when the stored facts do not say it.
fn restate_fields(tx: &Connection, chain: Chain, changed: &[FieldChange]) -> Result<bool> {
    let mut restated = Vec::new();
    for change in changed {
        let kind = change.kind;
        let held = crate::unexpected_fields::held(tx, chain, kind)?;
        let [held] = held.as_slice() else {
            if held.is_empty() {
                continue;
            }
            return Ok(false);
        };
        let unexpected = crate::unexpected_fields::unexpected(tx, chain, kind)?;
        let Some(now) = change.fields.restate(held, unexpected) else {
            return Ok(false);
        };
        restated.push((change, now));
    }
    for (change, (held, unexpected)) in restated {
        replace_fields(tx, chain, &held, &unexpected)?;
        change.clear_read(tx, chain)?;
    }
    Ok(true)
}

fn replace_fields(
    tx: &Connection,
    chain: Chain,
    held: &HeldFields,
    unexpected: &[UnexpectedField],
) -> Result<()> {
    for table in ["held_field", "unexpected_field"] {
        tx.prepare_cached(&format!(
            "DELETE FROM {table} WHERE input_pk = ?1 AND chain = ?2 AND record_kind = ?3
               AND source_table = ''"
        ))?
        .execute(params![chain.0, chain.1, held.record_kind])?;
    }
    crate::unexpected_fields::write_held(tx, chain.0, chain.1, held)?;
    for field in unexpected {
        crate::unexpected_fields::write_unexpected(tx, chain.0, chain.1, field, 0)?;
    }
    Ok(())
}

/// Records `now` as the version a chain was parsed under, and as the version
/// of the copies its own records declare. A copy another store's bundle
/// declares keeps the version that store read it under.
fn take_version(tx: &Connection, chain: Chain, before: &str, now: &str) -> Result<()> {
    tx.prepare_cached(
        "UPDATE parse_state SET parser_version = ?3 WHERE input_pk = ?1 AND chain = ?2",
    )?
    .execute(params![chain.0, chain.1, now])?;
    tx.prepare_cached(
        "UPDATE shared_prefix SET source_version = ?4
         WHERE input_pk = ?1 AND chain = ?2 AND source_version = ?3 AND source_chain = chain
           AND source_input = (SELECT id FROM input_key WHERE pk = shared_prefix.input_pk)",
    )?
    .execute(params![chain.0, chain.1, before, now])?;
    Ok(())
}

#[cfg(test)]
mod tests;
