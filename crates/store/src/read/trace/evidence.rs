//! Call and result are distinct observations. Neither binds the source
//! session to a Git identity or proves which edits reached the index.
pub(super) mod git;
use super::*;
use crate::places::attribution::Checkouts;
use crate::row::Columns as _;
use polylogue_model::{
    BlobHash, CallOutcome, ToolAction, command::Invocation, place::invocation_directories,
};

impl Reader<'_> {
    pub(super) fn invocations(
        &self,
        reference: &Reference,
        message: &MessageId,
        card: &mut TraceCard,
    ) -> Result<()> {
        let selected = match reference {
            Reference::Message(_) => None,
            Reference::Block { n, .. } => Some(*n),
            Reference::ToolCall(session, id) => {
                let Some(row) = call_source(self.conn()?, session, id)? else {
                    return Ok(());
                };
                Some(row.block()?)
            }
            _ => return Ok(()),
        };
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT coalesce(b.source_position,cast(b.position AS TEXT)),s.id,m.written_by,t.action,
             t.directory,t.path,t.command,t.outcome,t.exit_code,s.cwd,coalesce(t.at,m.at),t.run_by_script
             FROM message m JOIN session s ON s.pk=m.session_pk JOIN block b ON b.message_pk=m.pk
             JOIN tool_call t ON t.call_block_pk=b.pk WHERE m.id=?1 ORDER BY b.position")?;
        let mut rows = statement.query([message.to_string()])?;
        let mut checkouts = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            let n = ordinal(row.get(0)?)?;
            if selected.is_some_and(|wanted| wanted != n) {
                continue;
            }
            let action = row
                .get::<_, Option<String>>(3)?
                .unwrap_or_else(|| "unknown".into());
            let directory: Option<String> = row.get(4)?;
            let path: Option<String> = row.get(5)?;
            let command = row.get::<_, Option<String>>(6)?.map(Invocation::from);
            let outcome: String = row.get(7)?;
            let exit_code: Option<i64> = row.get(8)?;
            let at: Option<i64> = row.get(10)?;
            let script: bool = row.get(11)?;
            let stages = command
                .as_ref()
                .map(Invocation::effective)
                .unwrap_or_default();
            let git: Vec<_> = stages
                .iter()
                .filter(|s| s.program == "git")
                .filter_map(|s| s.subcommand().map(str::to_owned))
                .collect();
            let direct = !script
                && stages.len() == 1
                && (matches!(
                    git.first().map(String::as_str),
                    Some("commit" | "cherry-pick" | "revert")
                ) || command
                    .as_ref()
                    .is_some_and(|c| git::inspection(c.source())))
                && outcome == "ok"
                && exit_code.is_none_or(|c| c == 0);
            let pair = if direct {
                self.message_tool_pair(message, n)?
            } else {
                self.message_tool_pair_header(message, n)?
            };
            let result = pair.as_ref().and_then(|p| p.result.as_ref());
            let mut reported_commits = Vec::new();
            if direct
                && let Some(Block::ToolResult {
                    outcome,
                    output: Some(output),
                    ..
                }) = result.map(|r| &r.block)
                && outcome.stored() == CallOutcome::Ok
                && matches!(
                    git.first().map(String::as_str),
                    Some("commit" | "cherry-pick" | "revert")
                )
            {
                reported_commits = crate::summary::links::committed(output);
            }
            card.chain.push(TraceStep::Invocation {
                call: Reference::Block {
                    message: message.clone(),
                    n,
                },
                session: row.id(1)?,
                written_by: row.get(2)?,
                action: action.clone(),
                git,
                result: result.map(|r| source_ref(&r.source)).transpose()?,
                outcome,
                exit_code,
                reported_commits,
                session_cwd: row.get(9)?,
            });
            if direct
                && let Some(pair) = pair.as_ref()
                && let Some(result) = result
                && let Some((command, stdout)) =
                    polylogue_sources::claude_code::blocks::bash_stdout(
                        &pair.call.block,
                        &result.block,
                    )
                    .or_else(|| {
                        polylogue_sources::codex::exec_output(&pair.call.block, &result.block)
                    })
                && let Some(step) = git::observation(
                    command,
                    stdout,
                    source_ref(&pair.call.source)?,
                    source_ref(&result.source)?,
                )
            {
                card.chain.push(step);
            }
            let places = invocation_directories(
                ToolAction::from_name(&action).unwrap_or(ToolAction::Other),
                directory.as_deref(),
                path.as_deref(),
                command.as_ref(),
            );
            for (basis, paths) in [
                ("working or write directory", places.worked),
                ("read or search", places.mentioned),
                ("argument only", places.arguments),
            ] {
                for path in paths {
                    if checkouts.is_none() {
                        checkouts = Some(Checkouts::read(conn)?)
                    }
                    if let Some(known) = &checkouts {
                        card.chain.push(known.trace_directory(path, basis, at));
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn line_writes(
        &self,
        path: &str,
        line: usize,
        content: Option<&str>,
    ) -> Result<Vec<TraceStep>> {
        // A checkout path can be shared or reused. Even a full match is
        // a comparison, never a choice of writer by timestamp.
        let mut statement=self.conn()?.prepare_cached(&format!(
            "SELECT m.id,coalesce(b.source_position,cast(b.position AS TEXT)),s.id,m.written_by,t.path
             FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
             JOIN session s ON s.pk=m.session_pk
             WHERE t.action IN ('file_write','file_edit') AND t.outcome='ok' AND coalesce(t.exit_code,0)=0
             AND (t.path=?1 OR (substr(t.path,1,1)='/' AND substr(t.path,-length(?1)-1)='/'||?1))
             AND NOT ({}) ORDER BY s.id,t.path,m.session_order DESC,b.position DESC",crate::query::fields::hidden("s")))?;
        let mut rows = statement.query([path])?;
        let mut writes = Vec::new();
        while let Some(row) = rows.next()? {
            self.check()?;
            let session: SessionId = row.id(2)?;
            let path: String = row.get(4)?;
            // Without a revision, keep the last recorded addition at this
            // position in each transcript. Sessions have no shared order.
            if content.is_none()
                && matches!(writes.last(), Some(TraceStep::MatchingWrite {
                session: s, path: p, ..
            }) if s == &session && p == &path)
            {
                continue;
            }
            let message: MessageId = row.id(0)?;
            let n = ordinal(row.get(1)?)?;
            let Some(pair) = self.message_tool_pair(&message, n)? else {
                continue;
            };
            let Some(result) = pair.result else { continue };
            let Some((text, patch_hash)) = patch_line(&pair.call.block, &result.block, line) else {
                continue;
            };
            if content.is_some_and(|expected| text != expected) {
                continue;
            }
            writes.push(TraceStep::MatchingWrite {
                call: Reference::Block { message, n },
                result: source_ref(&result.source)?,
                session,
                written_by: row.get(3)?,
                path,
                line,
                line_hash: BlobHash::of(text.as_bytes()),
                patch_hash,
            });
        }
        Ok(writes)
    }
}

pub(super) fn ordinal(value: String) -> Result<u64> {
    value
        .parse()
        .map_err(|error| StoreError::stored_data(format!("tool block: {error}")))
}
fn source_ref(source: &Source) -> Result<Reference> {
    Reference::parse(&source.reference)
        .map_err(|error| StoreError::stored_data(format!("tool source: {error}")))
}

fn patch_line<'a>(call: &'a Block, result: &'a Block, line: usize) -> Option<(&'a str, BlobHash)> {
    let Block::ToolCall {
        tool: Some(tool),
        written_text,
        run_by_script: false,
        ..
    } = call
    else {
        return None;
    };
    let Block::ToolResult { outcome, data, .. } = result else {
        return None;
    };
    if outcome.stored() != CallOutcome::Ok {
        return None;
    }
    match tool.as_str() {
        "Write" => {
            let text = written_text.as_deref()?;
            Some((
                text.split_terminator('\n').nth(line - 1)?,
                BlobHash::of(text.as_bytes()),
            ))
        }
        "Edit" | "MultiEdit" => {
            let data = data.as_ref()?;
            let hunks = data
                .get("structuredPatch")
                .or_else(|| data.pointer("/toolUseResult/structuredPatch"))?
                .as_array()?;
            for hunk in hunks {
                let mut next = usize::try_from(hunk.get("newStart")?.as_u64()?).ok()?;
                for entry in hunk.get("lines")?.as_array()? {
                    let entry = entry.as_str()?;
                    if entry.starts_with('-') {
                        continue;
                    }
                    if !entry.starts_with(['+', ' ']) {
                        return None;
                    }
                    if next == line {
                        return Some((
                            entry.strip_prefix('+')?,
                            BlobHash::of(&serde_json::to_vec(hunk).ok()?),
                        ));
                    }
                    next = next.checked_add(1)?;
                }
            }
            None
        }
        _ => None,
    }
}
