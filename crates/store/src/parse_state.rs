//! A chain's state as `parse_state` stores it: one row for a chain with a
//! parse, none for one without, and what its parser carries in
//! `parser_checkpoint`. Every reader reads the row back as the
//! model's [`ChainState`] through [`ParseStateRow`], and the index writer writes it
//! through [`write`], so the columns are interpreted in one place.

use crate::row::{Rows as _, row};
use crate::{Result, StoreError};
use polylogue_model::chain::{ChainState, Outcomes};
use polylogue_model::{ChainFailure, ChainFailureKind};
use rusqlite::{Connection, params};

/// The parser version a checkpoint can continue under (parse_state as p).
/// A requested reread invalidates every kind of continuation together,
/// while readers of the committed rows still see their original version.
macro_rules! checkpoint_version {
    () => {
        "CASE WHEN p.force_reparse=1 THEN '' ELSE p.parser_version END"
    };
}
pub(crate) use checkpoint_version;

polylogue_model::stored_names! {
    /// The stored word of a chain that has a row.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum StateWord {
        Parsed => "parsed",
        Failed => "failed",
    }
}

row! {
    /// One chain's row of `parse_state`.
    pub(crate) struct ParseStateRow {
        pub input_pk: i64,
        pub chain: i64,
        pub state: StateWord,
        pub parser_version: String,
        pub parsed_length: u64,
        pub waiting: u64,
        pub used: u64,
        pub skipped: u64,
        pub unreadable: u64,
        pub resumes: bool,
        pub failure_kind: Option<ChainFailureKind>,
        pub failure_detail: Option<String>,
        pub commit_number: i64,
    }
    statements {
        pub(crate) const OF_CHAIN = concat!("SELECT input_pk, chain, state, ",
            checkpoint_version!(), " AS parser_version, parsed_length,
            waiting, used, skipped, unreadable, resumes, failure_kind, failure_detail, commit_number
            FROM parse_state p WHERE input_pk = ?1 AND chain = ?2");
        pub(crate) const OF_INPUT_CHAIN = "SELECT p.input_pk, p.chain, p.state, p.parser_version,
            p.parsed_length, p.waiting, p.used, p.skipped, p.unreadable, p.resumes, p.failure_kind,
            p.failure_detail, p.commit_number
            FROM parse_state p JOIN input_key r ON r.pk = p.input_pk WHERE r.id = ?1 AND p.chain = ?2";
        pub(crate) const UPSERT = "INSERT INTO parse_state(input_pk, chain, state, parser_version,
            parsed_length, waiting, used, skipped, unreadable, resumes, failure_kind, failure_detail, commit_number)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            ON CONFLICT(input_pk, chain) DO UPDATE SET state = excluded.state,
            parser_version = excluded.parser_version, parsed_length = excluded.parsed_length,
            waiting = excluded.waiting, used = excluded.used, skipped = excluded.skipped,
            unreadable = excluded.unreadable, resumes = excluded.resumes,
            failure_kind = excluded.failure_kind, failure_detail = excluded.failure_detail, commit_number = excluded.commit_number, force_reparse = 0";
    }
}

/// The columns of a `parse_state` row aliased `p`, in [`ParseStateRow`]'s
/// order: what planning needs, which is whether a chain has a checkpoint and
/// not the checkpoint.
pub(crate) const PLANNED_COLUMNS: &str = concat!(
    "p.input_pk, p.chain, p.state, ",
    checkpoint_version!(),
    ",
    p.parsed_length, p.waiting, p.used, p.skipped, p.unreadable, p.resumes,
    p.failure_kind, p.failure_detail, p.commit_number"
);

impl ParseStateRow {
    /// The state of a joined `parse_state` row whose [`PLANNED_COLUMNS`]
    /// start at column `first` of `row`; a chain with no row reads as
    /// unparsed. The planning read records only whether it can resume.
    pub(crate) fn planned(row: &rusqlite::Row<'_>, first: usize) -> Result<ChainState<()>> {
        use crate::row::read;
        if read::<Option<i64>>(row, first, "input_pk")?.is_none() {
            return Ok(ChainState::Unparsed);
        }
        Self {
            input_pk: read(row, first, "input_pk")?,
            chain: read(row, first + 1, "chain")?,
            state: read(row, first + 2, "state")?,
            parser_version: read(row, first + 3, "parser_version")?,
            parsed_length: read(row, first + 4, "parsed_length")?,
            waiting: read(row, first + 5, "waiting")?,
            used: read(row, first + 6, "used")?,
            skipped: read(row, first + 7, "skipped")?,
            unreadable: read(row, first + 8, "unreadable")?,
            resumes: read(row, first + 9, "resumes")?,
            failure_kind: read(row, first + 10, "failure_kind")?,
            failure_detail: read(row, first + 11, "failure_detail")?,
            commit_number: read(row, first + 12, "commit_number")?,
        }
        .state_with(|_, _| Ok(()))
    }

    /// The state this row stores, including the checkpoint when it has one.
    fn state(self, conn: &Connection) -> Result<ChainState> {
        self.state_with(|input_pk, chain| {
            let packed: Vec<u8> = conn
                .prepare_cached(
                    "SELECT state FROM parser_checkpoint WHERE input_pk = ?1 AND chain = ?2",
                )?
                .query_row(params![input_pk, chain], |row| row.get(0))?;
            crate::encoding::unpack_json(&packed)
        })
    }

    /// The state this row stores, with its checkpoint read by `checkpoint`,
    /// which is called only for a row that has one.
    fn state_with<Resume>(
        self,
        checkpoint: impl FnOnce(i64, i64) -> Result<Resume>,
    ) -> Result<ChainState<Resume>> {
        let counts = Outcomes {
            used: self.used,
            skipped: self.skipped,
            unreadable: self.unreadable,
        };
        let seen_to = self
            .parsed_length
            .checked_add(self.waiting)
            .ok_or_else(|| StoreError::stored(5, "a stored parse length overflows"))?;
        // The table holds a failure exactly for a failed chain.
        Ok(match self.failure_kind.zip(self.failure_detail) {
            None => ChainState::Parsed {
                version: self.parser_version,
                parsed_to: self.parsed_length,
                seen_to,
                resume: self
                    .resumes
                    .then(|| checkpoint(self.input_pk, self.chain))
                    .transpose()?,
                counts,
            },
            Some((kind, detail)) => ChainState::Failed {
                version: self.parser_version,
                parsed_to: self.parsed_length,
                seen_to,
                failure: ChainFailure { kind, detail },
                counts,
            },
        })
    }

    /// The row that stores `state` for chain `chain` of input `input_pk`;
    /// `None` for a chain without a parse.
    pub(crate) fn of(
        input_pk: i64,
        chain: i64,
        state: &ChainState,
        commit_number: i64,
    ) -> Result<Option<Self>> {
        let (word, version, parsed_to, seen_to, counts, resumes, failure) = match state {
            ChainState::Unparsed => return Ok(None),
            ChainState::Parsed {
                version,
                parsed_to,
                seen_to,
                resume,
                counts,
            } => (
                StateWord::Parsed,
                version,
                *parsed_to,
                *seen_to,
                counts,
                resume.is_some(),
                None,
            ),
            ChainState::Failed {
                version,
                parsed_to,
                seen_to,
                failure,
                counts,
            } => (
                StateWord::Failed,
                version,
                *parsed_to,
                *seen_to,
                counts,
                false,
                Some(failure),
            ),
        };
        let waiting = seen_to
            .checked_sub(parsed_to)
            .ok_or_else(|| StoreError::internal("a chain state was seen to before its parse"))?;
        Ok(Some(Self {
            input_pk,
            chain,
            state: word,
            commit_number,
            parser_version: version.clone(),
            parsed_length: parsed_to,
            waiting,
            used: counts.used,
            skipped: counts.skipped,
            unreadable: counts.unreadable,
            resumes,
            failure_kind: failure.map(|failure| failure.kind),
            failure_detail: failure.map(|failure| failure.detail.clone()),
        }))
    }
}

/// A byte continuation is fenced by version and offset. Export deliveries
/// also require the previous checkpoint to recover their ordinal.
#[derive(Clone, Copy)]
pub(crate) enum Read {
    Position,
    Complete,
}

impl Read {
    fn state(self, conn: &Connection, row: Option<ParseStateRow>) -> Result<ChainState> {
        let Some(mut row) = row else {
            return Ok(ChainState::Unparsed);
        };
        if matches!(self, Self::Position) {
            row.resumes = false;
        }
        row.state(conn)
    }

    /// A requested reread blocks an older continuation, while readers of
    /// the committed rows still see their original parser version.
    pub(crate) fn scheduled(
        self,
        conn: &Connection,
        input_pk: i64,
        chain: i64,
    ) -> Result<ChainState> {
        self.state(
            conn,
            conn.maybe(&ParseStateRow::OF_CHAIN, params![input_pk, chain])?,
        )
    }

    pub(crate) fn recorded(self, conn: &Connection, input: &str, chain: i64) -> Result<ChainState> {
        self.state(
            conn,
            conn.maybe(&ParseStateRow::OF_INPUT_CHAIN, params![input, chain])?,
        )
    }
}

/// The complete state of chain `chain` of the archived input named `input`.
pub(crate) fn state_of_input(conn: &Connection, input: &str, chain: i64) -> Result<ChainState> {
    Read::Complete.recorded(conn, input, chain)
}

/// The number of the latest revision inputs.db holds of chain `chain` of
/// `input`, read on `inputs` (a connection with inputs.db attached).
pub(crate) fn latest_revision(inputs: &Connection, input: &str, chain: i64) -> Result<Option<i64>> {
    Ok(inputs
        .prepare_cached("SELECT max(number) FROM inputs.revision WHERE input = ?1 AND chain = ?2")?
        .query_row(params![input, chain], |row| row.get(0))?)
}

/// Stores `state` as chain `chain`'s state, with the number of its latest
/// revision ([`latest_revision`]); an unparsed chain has no row.
pub(crate) fn write(
    conn: &Connection,
    input_pk: i64,
    chain: i64,
    state: &ChainState,
    latest_revision: Option<i64>,
    commit_number: i64,
) -> Result<()> {
    match ParseStateRow::of(input_pk, chain, state, commit_number)? {
        Some(row) => {
            conn.insert(&ParseStateRow::UPSERT, &row)?;
            conn.prepare_cached(
                "UPDATE parse_state SET latest_revision = ?3
                 WHERE input_pk = ?1 AND chain = ?2 AND latest_revision IS NOT ?3",
            )?
            .execute(params![input_pk, chain, latest_revision])?;
        }
        None => {
            conn.prepare_cached("DELETE FROM parse_state WHERE input_pk = ?1 AND chain = ?2")?
                .execute(params![input_pk, chain])?;
        }
    }
    match state {
        ChainState::Parsed {
            resume: Some(resume),
            ..
        } => conn
            .prepare_cached(
                "INSERT INTO parser_checkpoint(input_pk, chain, state) VALUES (?1, ?2, ?3)
                 ON CONFLICT(input_pk, chain) DO UPDATE SET state = excluded.state",
            )?
            .execute(params![
                input_pk,
                chain,
                crate::encoding::pack_json(resume)?
            ])?,
        _ => conn
            .prepare_cached("DELETE FROM parser_checkpoint WHERE input_pk = ?1 AND chain = ?2")?
            .execute(params![input_pk, chain])?,
    };
    Ok(())
}

/// Records in chain `chain`'s state the number of its latest revision in
/// inputs.db (`latest_revision`, how recent the chain is); returns whether
/// it moved. The connection has inputs.db attached.
pub(crate) fn take_in_latest_revision(
    conn: &Connection,
    input_pk: i64,
    chain: i64,
) -> Result<bool> {
    Ok(conn
        .prepare_cached(
            "UPDATE parse_state SET latest_revision = (
                 SELECT max(v.number) FROM inputs.revision v JOIN input_key k ON k.id = v.input
                 WHERE k.pk = ?1 AND v.chain = ?2)
             WHERE input_pk = ?1 AND chain = ?2 AND latest_revision IS NOT (
                 SELECT max(v.number) FROM inputs.revision v JOIN input_key k ON k.id = v.input
                 WHERE k.pk = ?1 AND v.chain = ?2)",
        )?
        .execute(params![input_pk, chain])?
        > 0)
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ParseStateRow>();
}
