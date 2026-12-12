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
    pub earlier: Option<&'a ChangedNames>,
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
    pub prices: &'a crate::archive::Prices,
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
    let Some(admitted) = crate::wire_shapes::admit(tx, &b.input.id, chain, b.length, p)? else {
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
        return Err(StoreError::SourceChanged(
            "a longer reading of this chain committed before its replacement",
        ));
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
            earlier: w.earlier,
            input_pk,
            input: &b.input.id,
            route: b.input.route,
            chain,
            committed,
            changes: w.changes,
            prices: w.prices,
            holds_changed: matches!(previous, ChainState::Parsed { .. })
                != matches!(next, ChainState::Parsed { .. }),
        },
        b,
        p,
        touched,
    )?;
    crate::wire_shapes::apply_admitted(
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
        admitted,
        first_replacement,
    )?;
    let latest_revision = crate::parse_state::latest_revision(w.inputs, &b.input.id, chain)?;
    crate::parse_state::write(tx, input_pk, chain, &next, latest_revision)?;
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
        // A correction anywhere in the export can change the winner of
        // an unchanged message. Sole statements have no rival to outrank.
        if changed != 0 && known.is_some() {
            reselect_shared_messages(tx, input_pk, chain, touched)?;
        }
        if changed != 0 || p.delivery.is_some() {
            super::capture::take_in_stated_activity(tx, &b.input.id)?;
        }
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

fn reselect_shared_messages(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut query = tx.prepare_cached(
        "SELECT coalesce(m.stated_id, m.id) FROM message m
         WHERE m.input_pk=?1 AND m.source_chain=?2
           AND EXISTS (SELECT 1 FROM message_other_parse o WHERE o.message_pk=m.pk)
         UNION ALL
         SELECT message_id FROM message_other_parse WHERE input_pk=?1 AND chain=?2",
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
        "SELECT m.id FROM message m JOIN session s ON s.pk=m.session_pk
         WHERE m.input_pk=?1 AND m.source_chain=?2
           AND m.id >= 'chatgpt:' AND m.id < 'chatgpt;' AND m.stated_id IS NULL
           AND EXISTS(SELECT 1 FROM message_other_parse o
                      WHERE o.message_pk=m.pk AND o.message_id=m.id
                        AND o.session_id<>coalesce(m.stated_session,s.id))
         UNION
         SELECT m.id FROM message_other_parse o JOIN message m ON m.pk=o.message_pk
         JOIN session s ON s.pk=m.session_pk
         WHERE o.input_pk=?1 AND o.chain=?2
           AND o.message_id >= 'chatgpt:' AND o.message_id < 'chatgpt;' AND o.message_id=m.id
           AND o.session_id<>coalesce(m.stated_session,s.id)",
    )?;
    for id in query.query_map(params![input_pk, chain], |row| row.get::<_, String>(0))? {
        touched.messages.entry(id?).or_default();
    }
    Ok(())
}

/// A unit collects only its own changes. Once its savepoint succeeds
/// they join the work of the enclosing transaction. All statement bytes
/// stay in the ordinary index tables.
#[derive(Default)]
pub(super) struct Pending {
    pub names: ChangedNames,
    pub changes: ChangeSummary,
    pub settling: Settling,
}

impl Pending {
    /// Complete each chain inside its own savepoint. A refusal must leave
    /// neither a withdrawn claim nor a pending change in the batch.
    pub fn admit(&mut self, tx: &Connection, earlier: Option<&ChangedNames>) -> Result<()> {
        let touched = &mut self.names;
        for (source, prior) in std::mem::take(&mut touched.replaced) {
            parses::finish_replacement(tx, source, prior, earlier, touched)?;
        }
        super::session_rows::validate_sparse(tx, earlier, touched)?;
        if touched.capture_counts_changed {
            crate::meta_set(tx, crate::read::CAPTURE_COUNTS_POSITION, touched.counter)?;
        }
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
        catalog: &polylogue_model::Catalog,
        work: &mut record::MessageWork,
        foreground: &HashSet<i64>,
    ) -> Result<std::collections::BTreeSet<i64>> {
        let counter = self.names.counter;
        work.sessions_composed_whole = self.names.whole.len() as u64;
        let (composed, written) = super::session_rows::compose(
            &super::session_rows::Context {
                tx,
                counter,
                changes: &self.changes,
                catalog,
            },
            self.names,
        )?;
        work.composed_messages = composed;
        work.written_messages += written;
        finish_summaries(tx, &self.changes, counter)?;
        crate::summary::settle(
            tx,
            &self.settling.settled,
            &self.settling.waiting,
            &self.settling.background,
            foreground,
        )
    }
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
