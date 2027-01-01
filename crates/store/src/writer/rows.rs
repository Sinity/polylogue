//! What one parse step writes in `index.db`: its rows into its chain's
//! reading ([`super::parses`]), the parse position they cover and the
//! step's counts and unexpected fields, all in the transaction that commits them.
//! The session rows of what the transaction's parses state are computed
//! when it ends ([`Pending::finish`]).

use super::parses::{self, ChangedNames};
use super::statements::Scope;
use super::*;
use crate::change_summary::ChangeSummary;
use crate::parse_state::Read as StateRead;
use polylogue_model::chain::ChainState;

mod state;

/// How a step's rows are written.
pub(crate) struct AppendWrite<'a> {
    /// The chain the step's bytes were stored in.
    pub chain: i64,
    pub latest_revision: Option<i64>,
    /// The record commit that holds the step's bytes.
    pub source_commit: &'a crate::source::ParseCommit,
    /// inputs.db, on a connection outside the index transaction: inside
    /// the writer's open batch nothing reads the attached archive files,
    /// whose state the transaction would then keep for its whole length.
    pub inputs: &'a Connection,
    /// The step belongs to a parse that replaces the chain's whole.
    pub replacement: bool,
    pub changes: &'a ChangeSummary,
    /// What the replaced chain states, if a worker has compared the
    /// replacement with it ([`super::compare`]).
    pub compared: Option<super::statements::Restated>,
}

fn before(part: Option<&PreparedPart>) -> StateRead {
    if part.is_some_and(|p| p.delivery.is_some() && !p.reset) {
        StateRead::Complete
    } else {
        StateRead::Position
    }
}

/// The refusals [`write_append`] would meet for `parts` of `chain`, read
/// from the stored state before the unit changes a row: a part that does
/// not start where the state ends, or a range outside the stored input.
pub(crate) fn preflight(
    tx: &Connection,
    b: &ParsedChain,
    chain: i64,
    parts: &[PreparedPart],
) -> Result<()> {
    let mut previous = before(parts.first()).recorded(tx, &b.input.id, chain)?;
    for (i, p) in parts.iter().enumerate() {
        validate_range(b, p)?;
        state::check_start(&b.input.id, chain, b.length, &previous, p)?;
        previous = state::next(&previous, p, b.length, before(parts.get(i + 1)))?;
    }
    Ok(())
}

/// Writes a parse step's rows into its chain's parse, recording what they
/// state in `touched`; returns the chain's state after the step.
pub(crate) fn write_append(
    tx: &Connection,
    b: &ParsedChain,
    p: &PreparedPart,
    w: AppendWrite<'_>,
    touched: &mut ChangedNames,
) -> Result<ChainState> {
    let chain = w.chain;
    validate_range(b, p)?;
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
            (pk, before(Some(p)).scheduled(tx, pk, chain)?)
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
    if w.replacement && p.reset && previous.seen_to() > b.length {
        return Err(StoreError::SourceChanged(
            "a longer reading of this chain committed before its replacement",
        ));
    }
    state::check_start(&b.input.id, chain, b.length, &previous, p)?;
    let source_commit = w.source_commit;
    let next = state::next(&previous, p, b.length, StateRead::Complete)?;
    // A new input has no parse rows to retract. A known input can have
    // rows to retract even when its chain has no saved parse position.
    if p.reset && known.is_some() {
        parses::start_replacement(tx, w.changes, input_pk, chain, w.compared, touched)?;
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
            new_input: known.is_none(),
            source: parses::ChainSource {
                input_pk,
                input: &b.input.id,
                route: b.input.route,
                chain,
            },
            committed,
            changes: w.changes,
            holds_changed: matches!(previous, ChainState::Parsed { .. })
                != matches!(next, ChainState::Parsed { .. }),
        },
        b,
        p,
        touched,
    )?;
    // What a session's records repeat follows from their descriptions and
    // from its receipts too, which are events.
    if [
        polylogue_sources::cloud_snapshot::ORIGIN,
        polylogue_sources::cloud_session::ORIGIN,
    ]
    .contains(&b.input.format.as_str())
    {
        touched.remarked.extend(p.rows.stated_sessions());
    }
    crate::unexpected_fields::write(tx, input_pk, chain, p)?;
    // A replacement can change names without moving the parser cursor.
    crate::parse_state::write(
        tx,
        input_pk,
        chain,
        &next,
        w.latest_revision,
        touched.counter,
    )?;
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
        ("fault:", &a.field_faults),
        ("fault:attachment: ", &p.rows.attachment_faults),
        ("skipped:", &a.skipped),
        ("unreadable:", &a.unreadable),
        ("unreadable:", &p.rows.refused),
        ("field:", &a.unread_fields),
    ];
    for (prefix, map) in groups {
        for (what, count) in map {
            tx.prepare_cached(
                "INSERT INTO parse_unused(input_pk, chain, origin, item, count)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(input_pk, chain, item) DO UPDATE SET count = count + excluded.count
                 WHERE excluded.count <> 0",
            )?
            .execute(params![
                input_pk,
                chain,
                b.input.format,
                format!("{prefix}{what}"),
                count,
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
/// they join the work of the enclosing transaction. Complete the links
/// combined across parts before handing the changes to composition.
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
        super::session_rows::validate_sparse(tx, touched)
    }

    pub fn merge(&mut self, unit: Self) {
        debug_assert_eq!(self.names.storing, unit.names.storing);
        if self.names.storing {
            // Session projections wait until the end of the fill. Directory
            // changes and releases still settle with this transaction.
            self.names.directories.extend(unit.names.directories);
            self.names.released_texts.extend(unit.names.released_texts);
            self.names
                .released_groups
                .extend(unit.names.released_groups);
            return;
        }
        self.names.merge(unit.names);
        self.changes.merge(unit.changes);
        self.settling.settled.extend(unit.settling.settled);
        self.settling.waiting.extend(unit.settling.waiting);
        self.settling.background.extend(unit.settling.background);
    }

    /// Resolve the final names and dependencies together, before publication.
    /// Returns how many message rows changed, and the sessions to summarize
    /// first.
    pub fn finish(
        self,
        tx: &Connection,
        foreground: &HashSet<i64>,
    ) -> Result<(u64, std::collections::BTreeSet<i64>)> {
        crate::places::compose(tx, &self.names.directories)?;
        let counter = self.names.counter;
        let context = super::session_rows::Context {
            tx,
            counter,
            changes: &self.changes,
        };
        if self.names.storing {
            // The end of the fill composes every session.
            parses::remove_released_texts(tx, &self.names.released_texts)?;
            parses::remove_released_groups(tx, &self.names.released_groups)?;
            return Ok(Default::default());
        }
        let messages = super::session_rows::compose(&context, self.names)?;
        finish_summaries(tx, &self.changes, counter)?;
        let foreground = crate::summary::settle(
            tx,
            &self.settling.settled,
            &self.settling.waiting,
            &self.settling.background,
            foreground,
        )?;
        Ok((messages, foreground))
    }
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

fn validate_range(batch: &ParsedChain, step: &PreparedPart) -> Result<()> {
    if step.start > step.parsed_upto
        || step.parsed_upto > batch.length
        || i64::try_from(batch.length).is_err()
    {
        return Err(StoreError::Internal(
            "reading range is outside its stored input".into(),
        ));
    }
    Ok(())
}

#[test]
fn directory_changes_settle_once_for_all_units_of_an_unread_fill() {
    use crate::fixture::writer::{WriterArchive, prose};
    use polylogue_model::{DirectoryStatement, RepositoryIdentity};
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 0, 1000, "text"));
    w.writer.stop();
    let db =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    let tx = db.unchecked_transaction().unwrap();
    let input: i64 = tx
        .query_row("SELECT pk FROM input_key LIMIT 1", [], |row| row.get(0))
        .unwrap();
    let mut batch = Pending::default();
    batch.names.storing = true;
    let revision = || crate::meta_get(&tx, crate::places::REVISION).unwrap();
    let before = revision();
    for chain in 1..=4 {
        let mut unit = Pending::default();
        unit.names.storing = true;
        let statement = DirectoryStatement::inside(
            "/work",
            Timestamp::from_unix_ms(chain),
            RepositoryIdentity::of_remote("https://example.org/op/a"),
        );
        crate::places::state(&tx, &statement, (input, chain), &mut unit.names.directories).unwrap();
        unit.finish_chains(&tx).unwrap();
        batch.merge(unit);
    }
    assert_eq!(revision(), before);
    assert_eq!(batch.names.directories.len(), 1);
    batch.finish(&tx, &HashSet::new()).unwrap();
    assert_ne!(revision(), before);
    assert_eq!(
        tx.query_row(
            "SELECT record_from, record_until FROM checkout WHERE path='/work'",
            [],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
        )
        .unwrap(),
        (1, 4)
    );
}
