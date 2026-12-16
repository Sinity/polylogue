//! What one parse step writes in `index.db`: its rows into its chain's
//! reading ([`super::parses`]), the parse position they cover and the
//! step's counts and field shapes, all in the transaction that commits them.
//! The session rows of what the transaction's parses state are computed
//! when it ends ([`Pending::finish`]).

use super::parses::{self, ChangedNames};
use super::statements::Scope;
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

/// The refusals [`write_append`] would meet for `parts` of `chain`, read
/// from the stored state before the unit changes a row: a part that does
/// not start where the state ends, a replacement that a longer reading
/// overtook, a range outside the stored input. An export delivery's state
/// follows what is already applied, so the check stops at the first one.
pub(crate) fn preflight<'p>(
    tx: &Connection,
    b: &Batch,
    chain: i64,
    mode: AppendMode,
    parts: impl IntoIterator<Item = &'p PreparedPart>,
) -> Result<()> {
    let mut previous = crate::parse_state::state_of_input(tx, &b.input.id, chain)?;
    for (n, p) in parts.into_iter().enumerate() {
        validate_range(b, p)?;
        if p.delivery.is_some() {
            break;
        }
        if n == 0 && mode == AppendMode::ReplacementStart && previous.seen_to() > b.length {
            return Err(longer_reading());
        }
        state::check_start(&b.input.id, chain, &previous, p)?;
        previous = state::next(&previous, p, b.length)?;
    }
    Ok(())
}

fn longer_reading() -> StoreError {
    StoreError::SourceChanged("a longer reading of this chain committed before its replacement")
}

/// Writes a parse step's rows into its chain's parse, recording what they
/// state in `touched`; returns the chain's state after the step.
pub(crate) fn write_append(
    tx: &Connection,
    b: &Batch,
    p: &PreparedPart,
    w: AppendWrite<'_>,
    touched: &mut ChangedNames,
) -> Result<ChainState> {
    let chain = w.chain;
    validate_range(b, p)?;
    let Some(accepted) = crate::wire_shapes::check_part(tx, &b.input.id, chain, b.length, p)?
    else {
        return crate::parse_state::state_of_input(tx, &b.input.id, chain);
    };
    let known: Option<(i64, bool, bool)> = tx
        .prepare_cached("SELECT pk, origin IS NOT ?2, route IS NOT ?3 FROM input_key WHERE id=?1")?
        .query_row(
            params![b.input.id, b.input.format, b.input.route.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    let (input_pk, previous) = match known {
        Some((pk, origin_changed, route_changed)) => {
            if origin_changed || route_changed {
                tx.prepare_cached("UPDATE input_key SET origin=?2,route=?3 WHERE pk=?1")?
                    .execute(params![pk, b.input.format, b.input.route.as_str()])?;
            }
            // Background outcomes take their rank from this input's route
            // even when the chain being written states no outcome.
            if route_changed {
                Scope::Input(pk).affect_call_outcomes(tx, touched)?;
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
        return Err(longer_reading());
    }
    state::check_start(&b.input.id, chain, &previous, p)?;
    let source_commit = w.source_commit;
    let next = state::next(&previous, p, b.length)?;
    // A new input has no parse rows to retract. A known input can have
    // rows to retract even when its chain has no saved parse position.
    if p.reset && known.is_some() {
        parses::start_replacement(tx, w.changes, input_pk, chain, touched)?;
        if previous.version().is_some_and(|prior| {
            prior != p.parse_version
                && (b.input.format == "chatgpt"
                    || (prior.is_empty()
                        && matches!(
                            b.input.format.as_str(),
                            "browser-capture" | "polylogue-bundle"
                        )))
        }) {
            recompose_shared_chatgpt(tx, input_pk, chain, touched)?;
        }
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
        },
        b,
        p,
        touched,
    )?;
    crate::wire_shapes::apply_accepted(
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
        accepted,
        first_replacement,
    )?;
    let latest_revision = crate::parse_state::latest_revision(w.inputs, &b.input.id, chain)?;
    // A replacement can change names without moving the parser cursor.
    crate::parse_state::write(tx, input_pk, chain, &next, latest_revision, touched.counter)?;
    // An export's activity time is the newest time its whole scan found
    // (its records' headers, else the messages it states), never later than
    // when the export was read; its file's time until its first delivery.
    // Every delivery carries the same time, so it is settled before any of
    // the export's conversations is composed and ranks two exports of one
    // conversation the same however their deliveries interleave. It is kept
    // with the chain's parse, so the catch-up order can be computed again
    // from the parses present.
    // A scan can arrive on any route. A reset without deliveries must
    // withdraw its clock, even if the new parse is a copy.
    if p.delivery.is_some() || (p.reset && known.is_some()) {
        let stated = p.delivery.and(p.export_newest_at).map(|newest| {
            source_commit
                .observed_at_ms
                .map_or(newest, |read| newest.min(read))
        });
        let changed = tx
            .prepare_cached(
                "UPDATE parse_state SET stated_activity_at = ?3
             WHERE input_pk = ?1 AND chain = ?2 AND stated_activity_at IS NOT ?3",
            )?
            .execute(params![input_pk, chain, stated])?;
        // A correction anywhere in the export can change the chosen statement of
        // an unchanged message. Sole statements have no rival to outrank.
        if changed != 0 && known.is_some() {
            reselect_shared_messages(tx, input_pk, chain, touched)?;
        }
        if changed != 0 || p.delivery.is_some() {
            super::capture::take_in_stated_activity(tx, w.inputs, &b.input.id)?;
        }
    }
    let a = &p.counts;
    let groups = [
        ("fault:", &a.field_faults, 0),
        ("fault:attachment: ", &p.rows.attachment_faults, 0),
        ("skipped:", &a.skipped, 1),
        ("unreadable:", &a.unreadable, 0),
        ("field:", &a.unread_fields, 0),
    ];
    for (prefix, map, counted_only) in groups {
        for (what, count) in map {
            tx.prepare_cached(
                "INSERT INTO parse_unused(input_pk, chain, origin, item, count, counted_only)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(input_pk, chain, item) DO UPDATE SET count = count + excluded.count
                 WHERE excluded.count <> 0",
            )?
            .execute(params![
                input_pk,
                chain,
                b.input.format,
                format!("{prefix}{what}"),
                count,
                counted_only,
            ])?;
        }
    }
    Ok(next)
}

fn reselect_shared_messages(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut query = tx.prepare_cached(
        "SELECT p.message_id FROM message_parse p
         WHERE p.input_pk=?1 AND p.chain=?2
           AND (p.message_pk IS NULL OR EXISTS (
               SELECT 1 FROM message_parse other
                WHERE other.message_pk=p.message_pk AND other.pk<>p.pk))",
    )?;
    for id in query.query_map(params![input_pk, chain], |row| row.get::<_, String>(0))? {
        touched.messages.entry(id?).or_default();
    }
    Ok(())
}

/// A parser-version transition can change which conversation owns a shared
/// node even when both records state the same bytes as before. Name only
/// nodes this chain already stated in more than one conversation's archive.
fn recompose_shared_chatgpt(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut query = tx.prepare_cached(
        "SELECT p.message_id FROM message_parse p JOIN message m ON m.pk=p.message_pk
         WHERE p.input_pk=?1 AND p.chain=?2
           AND p.message_id >= 'chatgpt:' AND p.message_id < 'chatgpt;' AND p.message_id=m.id
           AND EXISTS(SELECT 1 FROM message_parse other
                      WHERE other.message_pk=p.message_pk AND other.message_id=p.message_id
                        AND other.session_id<>p.session_id)",
    )?;
    for id in query.query_map(params![input_pk, chain], |row| row.get::<_, String>(0))? {
        touched.messages.entry(id?).or_default();
    }
    Ok(())
}

/// A unit collects only its own changes. Once it succeeds
/// they join the work of the enclosing transaction. All statement bytes
/// stay in the ordinary index tables.
#[derive(Default)]
pub(super) struct Pending {
    pub names: ChangedNames,
    pub changes: ChangeSummary,
    pub settling: Settling,
}

impl Pending {
    /// Complete each chain inside its unit. A refusal must leave
    /// neither a withdrawn statement nor a pending change in the batch.
    pub fn finish_chains(&mut self, tx: &Connection) -> Result<()> {
        let touched = &mut self.names;
        for (source, prior) in std::mem::take(&mut touched.replaced) {
            parses::finish_replacement(tx, source, prior, touched)?;
        }
        super::session_rows::fold_order(tx, touched)?;
        super::session_rows::validate_sparse(tx, touched)?;
        crate::meta_set(tx, "parsing_position", touched.counter)
    }

    pub fn merge(&mut self, unit: Self) {
        self.names.merge(unit.names);
        self.changes.merge(unit.changes);
        self.settling.settled.extend(unit.settling.settled);
        self.settling.waiting.extend(unit.settling.waiting);
        self.settling.background.extend(unit.settling.background);
    }

    /// Resolve the final names and dependencies together, before publication.
    pub fn finish(
        self,
        tx: &Connection,
        work: &mut record::MessageWork,
        foreground: &HashSet<i64>,
        defer: bool,
    ) -> Result<std::collections::BTreeSet<i64>> {
        let counter = self.names.counter;
        let context = super::session_rows::Context {
            tx,
            counter,
            changes: &self.changes,
        };
        *work = if defer {
            super::session_rows::defer(&context, self.names)?
        } else {
            super::session_rows::compose(&context, self.names)?
        };
        finish_summaries(tx, &self.changes, counter)?;
        super::record::composition_pending(tx)?;
        crate::summary::settle(
            tx,
            &self.settling.settled,
            &self.settling.waiting,
            &self.settling.background,
            foreground,
        )
    }
}

/// Frees the content groups deferred withdrawals released, when no
/// composition is pending.
pub(super) fn release_composed(index: &mut Connection) -> Result<()> {
    let tx = index.transaction()?;
    super::session_rows::component::release_unless_pending(&tx)?;
    super::record::composition_pending(&tx)?;
    Ok(tx.commit()?)
}

/// Applies components composed on read snapshots in one transaction of
/// the writer `index`: whether each was applied, or discarded because a
/// mark of it moved since its snapshot (its marks stay).
pub(super) fn apply_composed(
    index: &mut Connection,
    composed: Vec<super::session_rows::component::RowSet>,
) -> Result<(Vec<bool>, u64)> {
    let messages: Vec<u64> = composed
        .iter()
        .map(|rows| rows.messages.len() as u64)
        .collect();
    // Like any unit, it writes the main database first, so it waits for the
    // write lock where a transaction that has read cannot.
    let tx = crate::unit::Unit::begin(index)?;
    let counter = crate::archive::bump_counter(&tx)?;
    let changes = ChangeSummary::default();
    let context = super::session_rows::Context {
        tx: &tx,
        counter,
        changes: &changes,
    };
    let applied = composed
        .into_iter()
        .map(|rows| super::session_rows::component::apply(&context, rows))
        .collect::<Result<Vec<_>>>()?;
    finish_summaries(&tx, &changes, counter)?;
    super::record::composition_pending(&tx)?;
    let violations: Vec<(String, i64, String)> = tx
        .prepare("SELECT \"table\", rowid, parent FROM pragma_foreign_key_check")?
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get::<_, Option<i64>>(1)?.unwrap_or(-1),
                r.get(2)?,
            ))
        })?
        .collect::<rusqlite::Result<_>>()?;
    if !violations.is_empty() {
        return Err(StoreError::internal(format_args!(
            "composed rows name rows that are gone: {violations:?}"
        )));
    }
    tx.commit()?;
    let written = applied
        .iter()
        .zip(messages)
        .filter(|(applied, _)| **applied)
        .map(|(_, n)| n)
        .sum();
    Ok((applied, written))
}

/// Publish transcripts once after composition and leave the remaining
/// summaries pending in the same transaction.
pub(crate) fn finish_summaries(
    tx: &Connection,
    changes: &ChangeSummary,
    counter: i64,
) -> Result<()> {
    changes.mark_pending(tx, counter)?;
    changes.finish_links(tx)
}

fn validate_range(batch: &Batch, step: &PreparedPart) -> Result<()> {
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
