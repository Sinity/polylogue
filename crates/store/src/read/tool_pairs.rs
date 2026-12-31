//! One selected call and its recorded counterpart, inside the Reader snapshot.
//! The indexed foreign-key relation decides pairing; neither arrival order nor
//! a matching name elsewhere in the archive supplies a result.
use crate::row::{BlockPk, Rows as _, Statement, row};
use crate::{Reader, Result, StoreError};
use polylogue_model::{
    Block, ErrorReason, MessageId, PromptKind, Reference, Role, SessionId, ToolOutcome,
    read::{Source, SourceBlock, ToolPair, ValueState},
};
use rusqlite::{Connection, params};

row! {
    pub(super) struct CallSource {
        pub(super) message: MessageId,
        ordinal: String,
    }
}

row! {
    /// A session's side file and where it was last seen.
    struct SideFileAt {
        input: String,
        path: Vec<u8>,
    }
    statements {
        const OF_SESSION = "SELECT side.input,
                (SELECT path_bytes FROM inputs.observation seen WHERE seen.input=side.input
                 ORDER BY seen.id DESC LIMIT 1) AS path
             FROM main.side_file side WHERE side.session_id=?1 AND side.kind=?2
             ORDER BY side.input";
    }
}

impl CallSource {
    pub(super) fn block(&self) -> Result<u64> {
        self.ordinal.parse().map_err(|error| {
            StoreError::internal(format!("invalid original block ordinal: {error}"))
        })
    }
}

pub(super) fn call_source(
    conn: &Connection,
    session: &SessionId,
    call: &str,
) -> Result<Option<CallSource>> {
    let session_text = session.to_string();
    let keys = params![session_text, call];
    let members = crate::session_sql::tool_call_membership(
        "?1",
        "?2",
        session.origin().as_str() == "chatgpt",
    );
    let rows = conn.all(
        &Statement::<CallSource>::built(format!(
            "SELECT m.id AS message, coalesce(b.source_position,cast(b.position AS TEXT)) AS ordinal
             FROM ({members}) picked JOIN tool_call t ON t.pk=picked.pk
             JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
             ORDER BY t.pk LIMIT 2"
        )),
        keys,
    )?;
    if rows.len() > 1 {
        return Err(StoreError::Ambiguous {
            reference: Reference::ToolCall(session.clone(), call.into()).to_string(),
            candidates: rows
                .into_iter()
                .map(|row: CallSource| polylogue_model::message_reference(&row.message.to_string()))
                .collect(),
        });
    }
    Ok(rows.into_iter().next())
}

/// The original result block addressed by a unique stored call.
pub(crate) fn tool_result_reference(
    conn: &Connection,
    session: &SessionId,
    call: &str,
) -> Result<Option<Reference>> {
    let Some(source) = call_source(conn, session, call)? else {
        return Ok(None);
    };
    let Some(result) =
        tool_pair_fact(conn, &source.message, source.block()?)?.and_then(|pair| pair.result)
    else {
        return Err(StoreError::ReferenceUnavailable {
            reference: Reference::ToolCall(session.clone(), call.into()).to_string(),
            reason: "the call has no recorded result available".into(),
        });
    };
    Ok(Some(Reference::Block {
        message: result.message,
        n: result.ordinal,
    }))
}

/// The line beneath a failed call: the first output line that names the
/// failure (error, failed, failure, fatal, panicked, exception or denied, in
/// any case), else the first non-blank line.
fn failure_line(output: &str) -> Option<String> {
    const NAMES: [&str; 7] = [
        "error",
        "failed",
        "failure",
        "fatal",
        "panicked",
        "exception",
        "denied",
    ];
    let mut lines = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let first = lines.next()?;
    let names = |line: &str| {
        let line = line.to_lowercase();
        NAMES.iter().any(|name| line.contains(name))
    };
    Some(
        std::iter::once(first)
            .chain(lines)
            .find(|line| names(line))
            .unwrap_or(first)
            .to_owned(),
    )
}
/// The columns of one shown block of a pair, before `matched`.
macro_rules! block_columns {
    ($block:literal, $message:literal, $session:literal, $statement:literal, $as:literal) => {
        concat!(
            $block,
            ".pk AS ",
            $as,
            "pk, ",
            $block,
            ".position AS ",
            $as,
            "position, ",
            "coalesce(",
            $block,
            ".source_position, cast(",
            $block,
            ".position AS TEXT)) AS ",
            $as,
            "ordinal, ",
            $message,
            ".id AS ",
            $as,
            "message, ",
            $session,
            ".id AS ",
            $as,
            "session, ",
            $block,
            ".call_id AS ",
            $as,
            "call_id, ",
            $statement,
            ".hash AS ",
            $as,
            "version, ",
            $message,
            ".original_blocks AS ",
            $as,
            "original_blocks"
        )
    };
}

row! {
    /// A shown block at an original position.
    struct BlockAt {
        pk: BlockPk,
        position: usize,
        ordinal: String,
        message: MessageId,
        session: SessionId,
        call_id: Option<String>,
        version: Option<Vec<u8>>,
        original_blocks: Option<String>,
    }
    statements {
        const OF_MESSAGE = concat!(
            "SELECT ",
            block_columns!("b", "m", "s", "p", ""),
            " FROM message m JOIN session s ON s.pk=m.session_pk
            JOIN message_parse p ON p.pk=m.statement_pk
            JOIN block b ON b.session_pk=m.session_pk AND b.pk IN (",
            crate::ordered_blocks::block_ids_at_source_position!("m.pk"),
            ") WHERE m.id=?1 AND m.duplicate_of IS NULL"
        );
    }
}

row! {
    /// A recorded call, the block its result names, and whether the two
    /// belong together.
    struct CallAndResult {
        pk: BlockPk,
        position: usize,
        ordinal: String,
        message: MessageId,
        session: SessionId,
        call_id: Option<String>,
        version: Option<Vec<u8>>,
        original_blocks: Option<String>,
        result_pk: Option<BlockPk>,
        result_position: Option<usize>,
        result_ordinal: Option<String>,
        result_message: Option<MessageId>,
        result_session: Option<SessionId>,
        result_call_id: Option<String>,
        result_version: Option<Vec<u8>>,
        result_original_blocks: Option<String>,
        call_role: Role,
        call_prompt_kind: Option<PromptKind>,
        matched: Option<bool>,
        outcome: String,
        outcome_reason: Option<String>,
        exit_code: Option<i64>,
        reported_duration_ms: Option<u64>,
    }
    statements {
        // Find both directions by key before joining the evidence. An OR
        // across the two keys lets SQLite start by scanning every block.
        const OF_BLOCK = concat!(
            "SELECT ",
            block_columns!("cb", "cm", "cs", "cp", ""),
            ", ",
            block_columns!("rb", "rm", "rs", "rp", "result_"),
            ", cm.role AS call_role, cm.prompt_kind AS call_prompt_kind,
              rb.kind='tool_result' AND rb.session_pk=t.session_pk AND rm.session_pk=t.session_pk
              AND rm.duplicate_of IS NULL AND cb.call_id IS NOT NULL AND rb.call_id=cb.call_id AS matched,
              t.outcome, t.outcome_reason, t.exit_code, t.reported_duration_ms
            FROM tool_call t
            JOIN block cb ON cb.pk=t.call_block_pk AND cb.session_pk=t.session_pk AND cb.kind='tool_call'
            JOIN message cm ON cm.pk=cb.message_pk AND cm.session_pk=t.session_pk
            JOIN message_parse cp ON cp.pk=cm.statement_pk
            JOIN session cs ON cs.pk=cm.session_pk
            LEFT JOIN message rm ON rm.id=t.result_message_id
            LEFT JOIN message_parse rp ON rp.pk=rm.statement_pk
            LEFT JOIN block rb ON rb.message_pk=rm.pk AND rb.position=t.result_position
            LEFT JOIN session rs ON rs.pk=rm.session_pk
            WHERE t.pk IN (
                SELECT pk FROM tool_call WHERE call_block_pk=?1
                UNION ALL
                SELECT t2.pk FROM block b2 JOIN message m2 ON m2.pk=b2.message_pk
                JOIN tool_call t2 ON t2.result_message_id=m2.id AND t2.result_position=b2.position WHERE b2.pk=?1)
              AND cm.duplicate_of IS NULL AND t.call_id IS cb.call_id"
        );
    }
}

/// Keep the coordinates without retaining the version and placement proof.
struct BlockFact {
    pk: BlockPk,
    ordinal: u64,
    message: MessageId,
    session: SessionId,
    call_id: Option<String>,
}
impl BlockFact {
    fn visible(block: BlockAt) -> Result<Option<Self>> {
        let ordinal = block.ordinal.parse::<u64>().map_err(|error| {
            StoreError::stored_data(format!(
                "block ordinal {:?} is not a number: {error}",
                block.ordinal
            ))
        })?;
        let Some(version) = block.version else {
            return Ok(None);
        };
        crate::encoding::source_version(&version)?;
        let shown = match block.original_blocks {
            Some(count) => ordinal < crate::encoding::source_ordinal(&count)?,
            None => ordinal == block.position as u64,
        };
        Ok(shown.then_some(Self {
            pk: block.pk,
            ordinal,
            message: block.message,
            session: block.session,
            call_id: block.call_id,
        }))
    }
    fn source(&self) -> Source {
        Source::block(&self.message, &self.session, self.ordinal, false)
    }
}
/// The indexed relationship in one pinned read. Keep only the facts
/// needed to load one pair when its turn on the page arrives.
pub struct SelectedToolPair<'r, 'a> {
    reader: &'r Reader<'a>,
    fact: PairFact,
}

/// Which payloads the selected position shows.
#[derive(Clone, Copy)]
pub enum PairDetail {
    Headers,
    Result,
    Full,
}

struct PairFact {
    call_role: Role,
    call_prompt_kind: Option<PromptKind>,
    call: BlockFact,
    result: Option<BlockFact>,
    /// How the call ended, as its row says.
    outcome: Option<ToolOutcome>,
    reported_duration_ms: Option<u64>,
}
impl<'a> Reader<'a> {
    /// The whole output a result names, from the file its tool keeps beside
    /// the session; `None` when no file of that name is stored for it.
    pub fn output_file(&self, file: &polylogue_model::OutputFile) -> Result<Option<Vec<u8>>> {
        let kind = polylogue_sources::locations::SideKind::ToolOutput.as_str();
        let conn = self.conn()?;
        let files = conn.all(
            &SideFileAt::OF_SESSION,
            params![file.session.to_string(), kind],
        )?;
        self.check()?;
        let Some(stored) = files
            .iter()
            .find(|stored| stored.path.rsplit(|b| *b == b'/').next() == Some(file.name.as_bytes()))
        else {
            return Ok(None);
        };
        let Some(newest) = super::RevisionPoint::latest(conn, &stored.input)? else {
            return Ok(None);
        };
        if newest.length == 0 {
            return Ok(Some(Vec::new()));
        }
        let blobs = self.blob_reader()?;
        self.stored_range(&stored.input, newest.chain, 0, newest.length, &blobs)
            .map(Some)
    }

    /// The text a search read of the result in `block`, when it is more than
    /// the `part` the transcript holds.
    pub(crate) fn whole_output(&self, block: i64, part: &str) -> Result<Option<String>> {
        let conn = self.conn()?;
        let named: Option<i64> = conn.value(
            "SELECT text_id FROM output_file WHERE block_pk = ?1",
            [block],
        )?;
        let Some(source) = named
            .map(|text| crate::text_rows::entry_source(conn, text))
            .transpose()?
            .flatten()
            .filter(crate::text_rows::EntrySource::has_file)
        else {
            return Ok(None);
        };
        let (text, _) =
            crate::text_rows::whole_output(Some(&self.pool.archive), &source, part.to_owned())?;
        Ok(Some(text))
    }

    /// One selected original call or result position. An unavailable
    /// or orphan result stays absent; only current shown blocks are read.
    /// The caller releases this pair before preparing another call's payload.
    pub fn message_tool_pair(
        &self,
        message: &MessageId,
        original_block_ordinal: u64,
    ) -> Result<Option<ToolPair>> {
        self.select_tool_pair(message, original_block_ordinal)?
            .map(|pair| pair.read(PairDetail::Full))
            .transpose()
    }

    /// A collapsed view restores the recorded block header only. Remote
    /// output text, structured data and attachment bodies remain unread.
    pub fn message_tool_pair_header(
        &self,
        message: &MessageId,
        original_block_ordinal: u64,
    ) -> Result<Option<ToolPair>> {
        self.select_tool_pair(message, original_block_ordinal)?
            .map(|pair| pair.read(PairDetail::Headers))
            .transpose()
    }

    pub fn select_tool_pair(
        &self,
        message: &MessageId,
        ordinal: u64,
    ) -> Result<Option<SelectedToolPair<'_, 'a>>> {
        let fact = tool_pair_fact(self.conn()?, message, ordinal)?;
        self.check()?;
        Ok(fact.map(|fact| SelectedToolPair { reader: self, fact }))
    }
}

impl SelectedToolPair<'_, '_> {
    pub fn call(&self) -> (Source, Role, Option<PromptKind>) {
        (
            self.fact.call.source(),
            self.fact.call_role,
            self.fact.call_prompt_kind,
        )
    }

    pub fn result(&self) -> Option<Source> {
        self.fact.result.as_ref().map(BlockFact::source)
    }

    /// The result's emitted shape, without restoring output or structured
    /// payloads. Data presence checks SQL nullness; attachments come only from
    /// the packed stored header before a collapsed view clears them.
    pub fn result_shape(&self) -> Result<Option<(bool, u64)>> {
        self.reader.check()?;
        let Some(result) = &self.fact.result else {
            return Ok(None);
        };
        let conn = self.reader.conn()?;
        let piece = conn.one(&crate::content::ContentPiece::BLOCK, [result.pk])?;
        let data = piece.data_length.is_some();
        let block = crate::ordered_blocks::body(
            conn,
            &mut crate::content::Reader::default(),
            piece,
            false,
        )?;
        indexed_as(&block, &self.fact.call.call_id, true)?;
        let count = u64::try_from(block.attachments().len()).map_err(|error| {
            crate::StoreError::stored(
                0,
                format!("attachment count exceeds its address space: {error}"),
            )
        })?;
        self.reader.check()?;
        Ok(Some((data, count)))
    }

    pub fn read(&self, detail: PairDetail) -> Result<ToolPair> {
        self.reader.check()?;
        let fact = &self.fact;
        let full_call = matches!(detail, PairDetail::Full);
        let full_result = !matches!(detail, PairDetail::Headers);
        let call = self.reader.tool_pair_block(&fact.call, full_call)?;
        indexed_as(&call.block, &fact.call.call_id, false)?;
        let result = fact
            .result
            .as_ref()
            .map(|result| self.reader.tool_pair_block(result, full_result))
            .transpose()?;
        if let Some(result) = &result {
            indexed_as(&result.block, &fact.call.call_id, true)?;
        }
        let stated = match result.as_ref().map(|result| &result.block) {
            Some(Block::ToolResult {
                reported_duration_ms,
                ..
            }) => *reported_duration_ms,
            _ => None,
        };
        let duration_ms = match stated.or(fact.reported_duration_ms) {
            Some(duration) => ValueState::known(duration),
            None => ValueState::Unknown {
                reason: Some("no reported duration".into()),
            },
        };
        // The conflict between the error flag and exit 0 is its own line; any
        // other failure shows the output line that names it. A collapsed read
        // leaves output unread, except to name a failure.
        let error_line = match (
            &fact.result,
            result.as_ref().map(|result| &result.block),
            &fact.outcome,
        ) {
            (
                Some(result_fact),
                Some(Block::ToolResult { output, .. }),
                Some(ToolOutcome::Error { reason }),
            ) if *reason != Some(ErrorReason::ExitCode(0)) => {
                if full_result {
                    output.as_deref().and_then(failure_line)
                } else {
                    match crate::ordered_blocks::one(self.reader.conn()?, result_fact.pk.0)? {
                        Block::ToolResult { output, .. } => {
                            output.as_deref().and_then(failure_line)
                        }
                        _ => None,
                    }
                }
            }
            _ => None,
        };
        let pair = ToolPair {
            emit_at: call.source.reference.clone(),
            call,
            result,
            outcome: fact.outcome.clone(),
            duration_ms,
            error_line,
            output_file: None,
        };
        pair.validate()
            .map_err(|error| crate::StoreError::stored(0, error.to_string()))?;
        self.reader.check()?;
        Ok(pair)
    }
}
impl Reader<'_> {
    fn tool_pair_block(&self, fact: &BlockFact, full: bool) -> Result<SourceBlock> {
        let conn = self.conn()?;
        let mut block = if full {
            crate::ordered_blocks::one_with(conn, fact.pk.0, true)?
        } else {
            let piece = conn.one(&crate::content::ContentPiece::BLOCK, [fact.pk])?;
            crate::ordered_blocks::body(conn, &mut crate::content::Reader::default(), piece, false)?
        };
        if !full {
            match &mut block {
                Block::ToolCall { input, .. } => *input = serde_json::Value::Null,
                Block::ToolResult {
                    output,
                    data,
                    attachments,
                    ..
                } => {
                    *output = None;
                    *data = None;
                    attachments.clear();
                }
                _ => {}
            }
        }
        self.check()?;
        Ok(SourceBlock {
            source: fact.source(),
            block,
        })
    }
}

/// Checks that a stored block is the call (or, with `result`, the result)
/// the index names for `call_id`.
fn indexed_as(block: &Block, call_id: &Option<String>, result: bool) -> Result<()> {
    let (stored, kind) = match block {
        Block::ToolCall { call_id, .. } if !result => (call_id, "call"),
        Block::ToolResult { call_id, .. } if result => (call_id, "result"),
        _ if result => return Err(StoreError::stored(0, "indexed result is not a tool result")),
        _ => return Err(StoreError::stored(0, "indexed call is not a tool call")),
    };
    if stored != call_id {
        return Err(StoreError::stored(
            0,
            format!("indexed {kind} identity differs from its stored block"),
        ));
    }
    Ok(())
}

fn tool_pair_fact(
    conn: &Connection,
    message: &MessageId,
    ordinal: u64,
) -> Result<Option<PairFact>> {
    let resolved = crate::chain_names::resolved_message(conn, message)?;
    let message = &resolved;

    let mut blocks = conn
        .all(
            &BlockAt::OF_MESSAGE,
            params![
                message.to_string(),
                ordinal.to_string(),
                i64::try_from(ordinal).ok()
            ],
        )?
        .into_iter();
    let Some(input) = blocks.next() else {
        return Ok(None);
    };
    if blocks.next().is_some() {
        return Err(crate::StoreError::stored(
            0,
            "one original block ordinal has conflicting current rows",
        ));
    }
    let Some(input) = BlockFact::visible(input)? else {
        return Ok(None);
    };
    let mut pairs = conn.all(&CallAndResult::OF_BLOCK, [input.pk])?.into_iter();
    let Some(pair) = pairs.next() else {
        return Ok(None);
    };
    let matched_row = pair.matched.unwrap_or(false);
    let outcome = crate::writer::session_rows::outcome_of(
        &pair.outcome,
        pair.outcome_reason.as_deref(),
        pair.exit_code,
    );
    let result = match (
        pair.result_pk,
        pair.result_position,
        pair.result_ordinal,
        pair.result_message,
        pair.result_session,
    ) {
        (Some(pk), Some(idx), Some(ordinal), Some(message), Some(session)) if matched_row => {
            BlockFact::visible(BlockAt {
                pk,
                position: idx,
                ordinal,
                message,
                session,
                call_id: pair.result_call_id,
                version: pair.result_version,
                original_blocks: pair.result_original_blocks,
            })?
        }
        _ => None,
    };
    let call = BlockFact::visible(BlockAt {
        pk: pair.pk,
        position: pair.position,
        ordinal: pair.ordinal,
        message: pair.message,
        session: pair.session,
        call_id: pair.call_id,
        version: pair.version,
        original_blocks: pair.original_blocks,
    })?;
    if pairs.next().is_some() {
        return Err(crate::StoreError::stored(
            0,
            "one source block has conflicting current tool relations",
        ));
    }
    let Some(call) = call else {
        return Ok(None);
    };
    if input.pk != call.pk && result.is_none() {
        return Ok(None);
    }
    Ok(Some(PairFact {
        call_role: pair.call_role,
        call_prompt_kind: pair.call_prompt_kind,
        call,
        result,
        outcome,
        reported_duration_ms: pair.reported_duration_ms,
    }))
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<crate::content::ContentPiece>();
    check.row::<BlockAt>();
    check.row::<CallAndResult>();
    check.row::<SideFileAt>();
}

#[cfg(test)]
mod tests;
