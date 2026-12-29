//! The message's recorded source routes, without guessing a byte range or blob.
mod evidence;
mod occurrences;
use super::{tool_pairs::call_source, *};
use polylogue_model::{
    FieldGroup, Reference, Route,
    read::{Source, TraceCard, TraceStep},
};
use std::collections::{BTreeMap, BTreeSet};

row! {
    /// A statement of a message and the field credits attached to it.
    struct TraceSource {
        input: String,
        chain: i64,
        source_start: u64,
        source_end: u64,
        route: Route,
        shown: bool,
        stated_message: MessageId,
        stated_session: SessionId,
        renamed: bool,
        sparse: bool,
        field_groups: Json<Vec<FieldGroup>>,
    }
    statements {
        const OF_MESSAGE = "SELECT i.id AS input, claim.chain, claim.source_start,
            claim.source_start + claim.source_length AS source_end, claim.route,
            (claim.pk=m.statement_pk) AS shown, claim.message_id AS stated_message,
            claim.session_id AS stated_session, (claim.message_id<>m.id OR claim.session_id<>s.id) AS renamed,
            (claim.pk=m.statement_pk AND typeof(claim.block_shape)='blob') AS sparse,
            (SELECT json_group_array(r.field_group ORDER BY r.field_group)
             FROM message_route r
             WHERE r.message_pk=m.pk AND r.statement_pk=claim.pk) AS field_groups
        FROM message m JOIN message_parse claim ON claim.message_pk=m.pk
        JOIN input_key i ON i.pk=claim.input_pk JOIN session s ON s.pk=m.session_pk
        WHERE m.id=?1 ORDER BY shown DESC, input, claim.chain, claim.message_id, claim.session_id";
    }
}

row! {
    /// A stored extent under a byte range of a chain, and its blob's size.
    struct TraceExtent {
        blob: [u8; 32],
        size: u64,
        offset: u64,
        length: u64,
        blob_offset: u64,
    }
    statements {
        const COVERING = "SELECT e.blob, b.length AS size, e.chain_offset AS offset, e.length, e.blob_offset
            FROM inputs.extent e JOIN inputs.blob b ON b.hash=e.blob
            WHERE e.input=?1 AND e.chain=?2 AND e.chain_offset<?3 AND e.chain_offset+e.length>?4
              AND e.chain_offset>=coalesce((SELECT max(prior.chain_offset) FROM inputs.extent prior WHERE prior.input=?1 AND prior.chain=?2 AND prior.chain_offset<=?4),?4)
            ORDER BY e.chain_offset";
    }
}

impl Reader<'_> {
    /// A literal object read identifies its own revision. A nearby prompt
    /// or the current checkout cannot establish what a tool actually saw.
    pub fn file_line_trace(
        &self,
        path: &str,
        commit: Option<&str>,
        line: usize,
    ) -> Result<Option<TraceCard>> {
        if line == 0 || path.is_empty() {
            return Err(StoreError::ReferenceUnavailable {
                reference: format!("file:{path}#L{line}"),
                reason: "a file trace needs a path and a positive line number".into(),
            });
        }
        use crate::row::Columns as _;
        let mut reads = BTreeMap::new();
        let mut query = self.conn()?.prepare_cached(&format!(
            "SELECT m.id,coalesce(b.source_position,cast(b.position AS TEXT)),t.command
             FROM tool_call t JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
             JOIN session s ON s.pk=m.session_pk
             WHERE t.outcome='ok' AND coalesce(t.exit_code,0)=0 AND t.run_by_script=0
               AND t.command GLOB 'git show *' AND instr(t.command, ?1)>0 AND NOT ({})
             ORDER BY m.at DESC, m.id DESC, b.position DESC",
            crate::query::fields::hidden("s")
        ))?;
        let mut rows = query.query([path])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let recorded: String = row.get(2)?;
            let Some(hash) = evidence::git::file_revision(&recorded, path) else {
                continue;
            };
            if commit.is_some_and(|wanted| !wanted.eq_ignore_ascii_case(hash)) {
                continue;
            }
            let message: MessageId = row.id(0)?;
            let ordinal = evidence::ordinal(row.get(1)?)?;
            let Some(pair) = self.message_tool_pair(&message, ordinal)? else {
                continue;
            };
            let Some((command, stdout)) = pair.result.as_ref().and_then(|result| {
                polylogue_sources::claude_code::blocks::bash_stdout(&pair.call.block, &result.block)
                    .or_else(|| {
                        polylogue_sources::codex::exec_output(&pair.call.block, &result.block)
                    })
            }) else {
                continue;
            };
            let Some(content) = stdout.split_terminator('\n').nth(line - 1) else {
                continue;
            };
            if command != recorded {
                continue;
            }
            let (observed, _) = reads.entry(hash.to_ascii_lowercase()).or_insert_with(|| {
                (
                    content.to_owned(),
                    Reference::Block {
                        message,
                        n: ordinal,
                    },
                )
            });
            if observed.as_str() != content {
                return Err(StoreError::ReferenceUnavailable {
                    reference: format!("file:{path}@{hash}#L{line}"),
                    reason: "recorded reads disagree about the content of this line".into(),
                });
            }
        }
        if reads.len() > 1 {
            return Err(StoreError::Ambiguous {
                reference: format!("file:{path}#L{line}"),
                candidates: reads
                    .into_keys()
                    .map(|commit| {
                        format!(
                            "{}#L{line}",
                            Reference::File {
                                path: path.into(),
                                commit
                            }
                        )
                    })
                    .collect(),
            });
        }
        let Some((commit, (content, source))) = reads.pop_first() else {
            if commit.is_some() {
                return Ok(None);
            }
            let writes = self.line_writes(path, line, None)?;
            if writes.is_empty() {
                return Ok(None);
            }
            let [TraceStep::MatchingWrite { call, .. }] = writes.as_slice() else {
                return Err(StoreError::Ambiguous {
                    reference: format!("file:{path}#L{line}"),
                    candidates: writes
                        .iter()
                        .filter_map(|step| match step {
                            TraceStep::MatchingWrite { call, .. } => Some(call.to_string()),
                            _ => None,
                        })
                        .collect(),
                });
            };
            let Some(mut card) = self.record_chain(call)? else {
                return Ok(None);
            };
            card.chain.extend(writes);
            card.chain.push(TraceStep::Unavailable {
                reason: "Last recorded write at this line in transcript order. No recorded revision establishes that it survived".into(),
            });
            return Ok(Some(card));
        };
        let Some(mut card) = self.record_chain(&source)? else {
            return Ok(None);
        };
        card.item = Reference::File {
            path: path.into(),
            commit: commit.clone(),
        };
        card.chain
            .extend(self.line_writes(path, line, Some(&content))?);
        card.chain.push(TraceStep::Unavailable {reason: "A matching write cannot establish which bytes were staged or who originated this line".into()});
        card.chain.insert(
            0,
            TraceStep::FileRead {
                path: path.into(),
                commit,
                line,
            },
        );
        Ok(Some(card))
    }

    /// A selected item and the original coordinates at which it is read.
    pub fn reading_item(&self, reference: &Reference) -> Result<Option<Source>> {
        let (message, block) = match reference {
            Reference::ToolCall(session, call) => {
                let Some(row) = call_source(self.conn()?, session, call)? else {
                    return Ok(None);
                };
                return Ok(Some(Source {
                    reference: reference.to_string(),
                    ..Source::block(&row.message, session, row.block()?, false)
                }));
            }
            Reference::Block { n, .. } => (self.trace_message(reference)?, Some(*n)),
            Reference::Span { .. } if reference.is_message_item() => {
                let Some((message, block)) = self.span_start(reference)? else {
                    return Ok(None);
                };
                (Some(message), block)
            }
            _ => return Ok(None),
        };
        let Some(message) = message else {
            return Ok(None);
        };
        let Some(session) = self.message_session(&message)? else {
            return Ok(None);
        };
        Ok(Some(Source {
            reference: reference.to_string(),
            message: Some(message),
            block,
            text_start: None,
            source_session: Some(session),
            inherited: false,
        }))
    }

    /// The concrete message containing a traceable item. Unsupported families
    /// remain outside this API rather than masquerading as missing records.
    fn trace_message(&self, reference: &Reference) -> Result<Option<MessageId>> {
        match reference {
            Reference::Message(id) | Reference::Block { message: id, .. } => {
                let conn = self.conn()?;
                let id = crate::chain_names::resolved_message(conn, id)?;
                let pk: Option<MessagePk> =
                    conn.scalar_optional("SELECT pk FROM message WHERE id=?1", [id.to_string()])?;
                let Some(pk) = pk else { return Ok(None) };
                if let Reference::Block { n, .. } = reference {
                    let present = conn.exists(
                        concat!(
                            "SELECT EXISTS(",
                            crate::ordered_blocks::block_ids_at_source_position!("?1"),
                            ")",
                        ),
                        params![pk, n.to_string(), i64::try_from(*n).ok()],
                    )?;
                    if !present {
                        return Err(StoreError::ReferenceUnavailable {
                            reference: reference.to_string(),
                            reason: "the original block is unavailable".into(),
                        });
                    }
                }
                Ok(Some(id))
            }
            Reference::Span { .. } => Ok(self
                .reading_item(reference)?
                .and_then(|source| source.message)),
            Reference::ToolCall(session, call) => {
                Ok(call_source(self.conn()?, session, call)?.map(|row| row.message))
            }
            _ => Err(polylogue_model::Reason::TraceTarget {}.into()),
        }
    }

    /// Source ranges and their backing extents for a concrete recorded item.
    /// Checkpoint progress is reported as observed, not invented historical parser evidence.
    pub fn record_chain(&self, reference: &Reference) -> Result<Option<TraceCard>> {
        let Some(message) = self.trace_message(reference)? else {
            return Ok(None);
        };
        let conn = self.conn()?;
        let mut card = TraceCard {
            item: reference.clone(),
            chain: vec![TraceStep::Record {
                reference: reference.clone(),
            }],
        };
        let message_ref = Reference::Message(message.clone());
        if &message_ref != reference {
            card.chain.push(TraceStep::Record {
                reference: message_ref,
            });
        }
        let message = crate::chain_names::resolved_message(conn, &message)?;
        let sources = conn.all(&TraceSource::OF_MESSAGE, [message.to_string()])?;
        if sources.is_empty() {
            card.chain.push(TraceStep::Unavailable {
                reason: "record source is unavailable".into(),
            });
        }
        let matching = self.matching_input_bytes(&sources)?;
        let multiple = sources.len() > 1;
        for TraceSource {
            input,
            chain,
            source_start: start,
            source_end: end,
            route,
            shown,
            stated_message,
            stated_session,
            renamed,
            sparse,
            field_groups: Json(field_groups),
        } in sources
        {
            let state = crate::parse_state::state_of_input(conn, &input, chain)?;
            let stored = crate::source::chain_length(conn, &input, chain)?.unwrap_or(0);
            if end < start {
                return Err(StoreError::stored_data(
                    "record source byte end precedes its start",
                ));
            }
            if sparse {
                card.chain.push(TraceStep::Unavailable {
                    reason: "per-block origins for sparse content".into(),
                });
            }
            let identify = multiple || renamed;
            card.chain.push(TraceStep::InputRecord {
                input: input.clone(),
                chain,
                start,
                end,
                route,
                shown,
                stated_message: identify.then_some(stated_message),
                stated_session: identify.then_some(stated_session),
                field_groups,
            });
            if end == start {
                card.chain.push(TraceStep::Unavailable {
                    reason: format!("record byte end is not recorded for {input} chain {chain}"),
                });
            } else {
                self.check_bytes_present(&input, chain, start..end)?;
                for extent in conn.all(&TraceExtent::COVERING, params![input, chain, end, start])? {
                    card.chain.push(TraceStep::StoredBytes {
                        blob: polylogue_model::BlobHash(extent.blob),
                        size: extent.size,
                        offset: extent.offset,
                        length: extent.length,
                        blob_offset: extent.blob_offset,
                    });
                }
            }
            if let Some(parse_version) = state.version().map(str::to_owned) {
                let parsed_upto = state.parsed_to();
                // Shown under its own parser version: the trace names the
                // version that read the record.
                let status = polylogue_model::chain::status(
                    &state,
                    &polylogue_model::chain::ChainFacts {
                        not_expanded: None,
                        stored,
                        parser: Some(parse_version.clone()),
                        finished: false,
                    },
                )
                .name()
                .as_str()
                .to_owned();
                if end > start && parsed_upto < end {
                    card.chain.push(TraceStep::Unavailable{reason:"the current reader checkpoint does not cover this record; its original reader version is unavailable".into()});
                }
                card.chain.push(TraceStep::ReaderVersion {
                    parse_version,
                    status,
                    parsed_upto,
                });
            } else {
                card.chain.push(TraceStep::Unavailable {
                    reason: format!("reader version is unavailable for {input} chain {chain}"),
                });
            }
        }
        if matches!(reference, Reference::Message(_)) {
            card.chain.push(TraceStep::Unavailable {
                reason: "paste origins are not traced".into(),
            });
        }
        card.chain.extend(matching);
        self.invocations(reference, &message, &mut card)?;
        self.occurrences(reference, &message, &mut card)?;
        Ok(Some(card))
    }

    /// The other chains of each cited input that hold the same bytes at the
    /// same place, found by reading them: a rewrite or an appended copy that
    /// still contains the record.
    fn matching_input_bytes(&self, sources: &[TraceSource]) -> Result<Vec<TraceStep>> {
        let mut parse_ranges = BTreeMap::<(&str, u64, u64), BTreeSet<i64>>::new();
        for source in sources {
            if source.source_end > source.source_start {
                parse_ranges
                    .entry((&source.input, source.source_start, source.source_end))
                    .or_default()
                    .insert(source.chain);
            }
        }
        let conn = self.conn()?;
        let mut steps = Vec::new();
        for ((input, start, end), read_chains) in parse_ranges {
            let others: Vec<i64> = conn
                .prepare_cached(&format!(
                    "SELECT number FROM inputs.chain c WHERE input = ?1 AND {} >= ?2 ORDER BY number",
                    crate::source::chain_length_sql("c.input", "c.number")
                ))?
                .query_map(params![input, end], |row| row.get(0))?
                .filter(|chain| chain.as_ref().map_or(true, |n| !read_chains.contains(n)))
                .collect::<rusqlite::Result<_>>()?;
            if others.is_empty() {
                continue;
            }
            let store = self.blob_reader()?;
            let mut cited = Vec::new();
            for &chain in &read_chains {
                cited.push(self.stored_range(input, chain, start, end, &store)?);
            }
            let mut chains = Vec::new();
            for chain in others {
                self.check()?;
                if cited.contains(&self.stored_range(input, chain, start, end, &store)?) {
                    chains.push(chain);
                }
            }
            if !chains.is_empty() {
                steps.push(TraceStep::MatchingInputBytes {
                    input: input.to_owned(),
                    chains,
                    start,
                    end,
                });
            }
        }
        Ok(steps)
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<TraceSource>();
    check.row::<TraceExtent>();
}

#[cfg(test)]
mod tests;
