//! Call and result are distinct observations. Neither binds the source
//! session to a Git identity or proves which edits reached the index.
use super::*;
use crate::places::attribution::Checkouts;
use crate::row::Columns as _;
use polylogue_model::{
    BlobHash, CallOutcome, ToolAction, command::effective_commands, place::call_directories,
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
            let command: Option<String> = row.get(6)?;
            let outcome: String = row.get(7)?;
            let exit_code: Option<i64> = row.get(8)?;
            let at: Option<i64> = row.get(10)?;
            let script: bool = row.get(11)?;
            let stages = command
                .as_deref()
                .map(effective_commands)
                .unwrap_or_default();
            let git: Vec<_> = stages
                .iter()
                .filter(|s| s.program == "git")
                .filter_map(|s| s.subcommand().map(str::to_owned))
                .collect();
            let direct = !script
                && stages.len() == 1
                && matches!(
                    git.first().map(String::as_str),
                    Some("commit" | "cherry-pick" | "revert" | "show")
                )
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
                && git.first().is_some_and(|stage| stage != "show")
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
                && let Some((command, stdout)) = polylogue_sources::claude_code::blocks::bash_stdout(
                    &pair.call.block,
                    &result.block,
                )
                && let Some((commit, parents)) = inspect_commit(command, stdout)
            {
                card.chain.push(TraceStep::CommitObject {
                    call: source_ref(&pair.call.source)?,
                    result: source_ref(&result.source)?,
                    commit,
                    parents,
                });
            }
            let places = call_directories(
                ToolAction::from_name(&action).unwrap_or(ToolAction::Other),
                directory.as_deref(),
                path.as_deref(),
                command.as_deref(),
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

    pub(super) fn matching_writes(
        &self,
        path: &str,
        line: usize,
        content: &str,
        card: &mut TraceCard,
    ) -> Result<()> {
        // A checkout path can be shared or reused. Even a full match is
        // a comparison, never a choice of writer by timestamp.
        let mut statement=self.conn()?.prepare_cached(&format!(
            "SELECT m.id,coalesce(b.source_position,cast(b.position AS TEXT)),s.id,m.written_by,t.path
             FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
             JOIN session s ON s.pk=m.session_pk
             WHERE t.action IN ('file_write','file_edit') AND t.outcome='ok' AND coalesce(t.exit_code,0)=0
             AND (t.path=?1 OR (substr(t.path,1,1)='/' AND substr(t.path,-length(?1)-1)='/'||?1))
             AND NOT ({}) ORDER BY m.id,b.position",crate::query::fields::hidden("s")))?;
        let mut rows = statement.query([path])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let message: MessageId = row.id(0)?;
            let n = ordinal(row.get(1)?)?;
            let Some(pair) = self.message_tool_pair(&message, n)? else {
                continue;
            };
            let Some(result) = pair.result else { continue };
            let Some(patch_hash) = matching_patch(&pair.call.block, &result.block, line, content)
            else {
                continue;
            };
            card.chain.push(TraceStep::MatchingWrite {
                call: Reference::Block { message, n },
                result: source_ref(&result.source)?,
                session: row.id(2)?,
                written_by: row.get(3)?,
                path: row.get(4)?,
                line,
                line_hash: BlobHash::of(content.as_bytes()),
                patch_hash,
            });
        }
        Ok(())
    }
}

fn ordinal(value: String) -> Result<u64> {
    value
        .parse()
        .map_err(|error| StoreError::stored_data(format!("tool block: {error}")))
}
fn source_ref(source: &Source) -> Result<Reference> {
    Reference::parse(&source.reference)
        .map_err(|error| StoreError::stored_data(format!("tool source: {error}")))
}

fn matching_patch(call: &Block, result: &Block, line: usize, content: &str) -> Option<BlobHash> {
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
            (text.split_terminator('\n').nth(line - 1) == Some(content))
                .then(|| BlobHash::of(text.as_bytes()))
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
                    if next == line && entry.strip_prefix('+') == Some(content) {
                        return Some(BlobHash::of(&serde_json::to_vec(hunk).ok()?));
                    }
                    next = next.checked_add(1)?;
                }
            }
            None
        }
        _ => None,
    }
}

fn inspect_commit(command: &str, stdout: &str) -> Option<(String, Vec<String>)> {
    let id = command.strip_prefix("git show -s --format=%H%x20%P ")?;
    if !matches!(id.len(), 40 | 64) || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut fields = stdout
        .strip_suffix('\n')
        .unwrap_or(stdout)
        .split_ascii_whitespace();
    if !fields.next()?.eq_ignore_ascii_case(id) {
        return None;
    }
    let parents = fields
        .map(|p| {
            (p.len() == id.len() && p.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| p.to_ascii_lowercase())
        })
        .collect::<Option<Vec<_>>>()?;
    Some((id.to_ascii_lowercase(), parents))
}
