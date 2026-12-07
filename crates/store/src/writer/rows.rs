//! What one parse step writes in `index.db`: its rows into its chain's
//! reading ([`super::parses`]), the parse position they cover and the
//! step's counts and field shapes, all in the transaction that commits them.
//! The session rows of what the transaction's parses state are computed
//! when it ends ([`finish`]).

use super::parses::{self, ChangedNames};
use super::*;
use crate::change_summary::ChangeSummary;
use polylogue_model::chain::ChainState;

mod state;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppendMode {
    Step,
    ReplacementStart,
    ReplacementPart,
}

/// How a step's rows are written.
pub(crate) struct AppendWrite<'a> {
    /// The chain the step's bytes were stored in.
    pub chain: i64,
    /// The record commit that holds the step's bytes.
    pub source_commit: &'a crate::wire_shapes::ParseCommit,
    /// inputs.db, on a connection outside the index transaction: inside
    /// the writer's open batch nothing reads the attached archive files,
    /// whose state the transaction would then keep for its whole length.
    pub inputs: &'a Connection,
    pub mode: AppendMode,
    pub changes: &'a ChangeSummary,
}

/// Writes a parse step's rows into its chain's parse, recording what they
/// state in `touched`; returns the chain's state after the step.
pub(crate) fn write_append(
    tx: &Connection,
    b: &Batch,
    p: &ParsePart,
    w: AppendWrite<'_>,
    touched: &mut ChangedNames,
) -> Result<ChainState> {
    p.counts.check()?;
    // Also validates the stated hook fields against the prepared messages.
    p.prepared.validate(&p.output)?;
    let chain = w.chain;
    validate_range(b, p)?;
    if !crate::wire_shapes::admit_export(tx, &b.input.id, chain, b.length, p)? {
        return crate::parse_state::state_of_input(tx, &b.input.id, chain);
    }
    let known: Option<(i64, bool)> = tx
        .prepare_cached(
            "SELECT pk, origin IS NOT ?2 OR route IS NOT ?3 FROM input_key WHERE id=?1",
        )?
        .query_row(
            params![b.input.id, b.input.format, b.input.route.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let (input_pk, previous) = match known {
        Some((pk, changed)) => {
            if changed {
                tx.prepare_cached("UPDATE input_key SET origin=?2,route=?3 WHERE pk=?1")?
                    .execute(params![pk, b.input.format, b.input.route.as_str()])?;
            }
            (pk, crate::parse_state::state(tx, pk, chain)?)
        }
        None => {
            let pk = tx
                .prepare_cached(
                    "INSERT INTO input_key(id,origin,route) VALUES (?1,?2,?3) RETURNING pk",
                )?
                .query_row(
                    params![b.input.id, b.input.format, b.input.route.as_str()],
                    |row| row.get(0),
                )?;
            (pk, ChainState::Unparsed)
        }
    };
    let first_replacement = w.mode == AppendMode::ReplacementStart;
    if first_replacement && previous.seen_to() > b.length {
        return Err(StoreError::SourceChanged(
            "a longer reading of this chain committed before its replacement",
        ));
    }
    state::check_start(&b.input.id, chain, &previous, p)?;
    if let Some(update) = &p.comparison {
        update.write(tx, input_pk)?;
    }
    let source_commit = w.source_commit;
    let next = state::next(&previous, p, b.length)?;
    // A new input has no parse rows to retract. A known input can have
    // rows to retract even when its chain has no saved parse position.
    if p.reset && known.is_some() {
        parses::delete(tx, w.changes, input_pk, chain, first_replacement, touched)?;
    }
    let committed = Some(source_commit.sequence).filter(|n| *n > 0);
    parses::write(
        tx,
        &parses::Chain {
            input_pk,
            input: &b.input.id,
            route: b.input.route,
            chain,
            committed,
            changes: w.changes,
            holds_changed: matches!(previous, ChainState::Parsed { .. })
                != matches!(next, ChainState::Parsed { .. }),
            chains_change: matches!(previous, ChainState::Unparsed)
                != matches!(next, ChainState::Unparsed),
            comparing_replacement: w.mode != AppendMode::Step,
        },
        b,
        p,
        touched,
    )?;
    let apply_wire = if first_replacement {
        crate::wire_shapes::replace
    } else {
        crate::wire_shapes::apply
    };
    apply_wire(
        tx,
        crate::wire_shapes::Source {
            input_pk,
            input: &b.input.id,
            format: &b.input.format,
            chain,
            length: b.length,
            commit_sequence: source_commit.sequence,
            commit_id: source_commit.id.as_deref(),
            observation: source_commit.observation.as_deref(),
            observed_at_ms: source_commit.observed_at_ms,
        },
        p,
    )?;
    let latest_revision = crate::parse_state::latest_revision(w.inputs, &b.input.id, chain)?;
    crate::parse_state::write(tx, input_pk, chain, &next, latest_revision)?;
    // An export's activity time is the newest message time it states
    // (layout/ENGINE-LOOP.md, decision 1), its file's time until then.
    if p.delivery.is_some()
        && let Some(latest) = p
            .output
            .messages
            .iter()
            .filter_map(|row| row.message.at.map(Timestamp::unix_ms))
            .max()
    {
        tx.prepare_cached(
            "UPDATE catch_up_order SET observed_at = ?2
             WHERE input = ?1 AND (observed_at IS NULL OR observed_at < ?2 OR ?3)",
        )?
        .execute(params![b.input.id, latest, p.reset])?;
    }
    let mut attachment_faults = std::collections::BTreeMap::new();
    for failure in p
        .output
        .messages
        .iter()
        .flat_map(|row| &row.message.blocks)
        .chain(
            p.output
                .documents
                .iter()
                .flat_map(|row| &row.document.blocks),
        )
        .flat_map(polylogue_model::Block::attachments)
        .filter_map(|attachment| attachment.failure)
    {
        *attachment_faults
            .entry(failure.describe().to_owned())
            .or_default() += 1;
    }
    let a = &p.counts;
    let groups = [
        ("fault:attachment: ", &attachment_faults, 0),
        ("skipped:", &a.skipped, 1),
        ("unreadable:", &a.unreadable, 0),
        ("field:", &a.unread_fields, 0),
    ];
    for (prefix, map, counted_only) in groups {
        for (what, count) in map {
            let changed = tx
                .prepare_cached(concat!(
                    "INSERT INTO parse_unused(input_pk, chain, origin, item, count, counted_only)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(input_pk, chain, item) DO UPDATE SET count = count + excluded.count
                 WHERE excluded.count <> 0 RETURNING ",
                    crate::read::capture_count_item!()
                ))?
                .query_row(
                    params![
                        input_pk,
                        chain,
                        b.input.format,
                        format!("{prefix}{what}"),
                        *count as i64,
                        counted_only,
                    ],
                    |row| row.get::<_, bool>(0),
                )
                .optional()?
                .unwrap_or(false);
            touched.capture_counts_changed |= changed;
        }
    }
    Ok(next)
}

/// Ends a transaction that wrote parses: computes the session rows of what
/// they state and marks the sessions it touched pending their summaries.
/// Returns the messages written.
pub(crate) fn finish(
    tx: &Connection,
    mut touched: ChangedNames,
    changes: &ChangeSummary,
    counter: i64,
) -> Result<(u64, super::plan::TxWrites)> {
    if touched.capture_counts_changed {
        crate::meta_set(tx, crate::read::CAPTURE_COUNTS_POSITION, counter)?;
    }
    // A chain replaced in this transaction has made its new statements:
    // what it stated before and not again leaves.
    for ((input_pk, chain), restated) in std::mem::take(&mut touched.replaced) {
        super::session_rows::withdraw_unrestated_events(
            tx,
            input_pk,
            chain,
            &restated,
            &mut touched,
        )?;
    }
    // The names the transaction wrote under beyond those its parts state
    // (a deleted parse's sessions and messages, another chain's messages,
    // sessions composed whole): a plan read before this commit was made
    // without them. An event writes nothing a plan reads of its session;
    // its own ID is what another statement of it meets.
    let mut wrote = std::mem::take(&mut touched.planning).tx;
    wrote.sessions.extend(touched.whole.iter().cloned());
    for (session, message) in touched.messages.keys() {
        wrote.sessions.insert(session.clone());
        wrote.messages.insert(message.clone());
    }
    for event in touched.events.keys() {
        wrote.messages.insert(super::plan::event_name(event));
    }
    wrote
        .sessions
        .extend(touched.calls.iter().map(|(session, _)| session.clone()));
    wrote.texts_removed = !touched.released_texts.is_empty();
    let written = super::session_rows::compose(
        &super::session_rows::Context {
            tx,
            counter,
            changes,
        },
        touched,
    )?;
    finish_summaries(tx, changes, counter)?;
    crate::meta_set(tx, "parsing_position", counter)?;
    Ok((written, wrote))
}

/// Marks the sessions a transaction's session rows changed due for their
/// summaries. Nothing of a summary is computed here.
pub(crate) fn finish_summaries(
    tx: &Connection,
    changes: &ChangeSummary,
    counter: i64,
) -> Result<()> {
    changes.mark_pending(tx, counter)?;
    changes.finish_links(tx)
}

fn validate_range(batch: &Batch, step: &ParsePart) -> Result<()> {
    if step.start > step.parsed_upto
        || step.parsed_upto > batch.length
        || i64::try_from(batch.length).is_err()
    {
        return Err(StoreError::Invalid(
            "reading range is outside its stored input".into(),
        ));
    }
    Ok(())
}
