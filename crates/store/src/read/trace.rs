//! The message's recorded source routes, without guessing a byte range or blob.
use super::{tool_pairs::call_source, *};
use crate::archive::writer::agreement;
use polylogue_model::{
    FieldGroup, Reference, Route,
    bundle::fragments::seek::SourceTextPiece,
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
        const OF_MESSAGE = "WITH statements AS (
            SELECT m.pk AS message_pk, m.input_pk, m.source_chain AS chain,
                m.source_start, m.source_start + m.source_length AS source_end, m.route,
                1 AS shown, coalesce(m.stated_id,m.id) AS stated_message,
                coalesce(m.stated_session,s.id) AS stated_session,
                m.stated_id IS NOT NULL OR m.stated_session IS NOT NULL AS renamed,
                typeof(m.block_shape)='blob' AS sparse
            FROM message m JOIN session s ON s.pk=m.session_pk WHERE m.id=?1
            UNION ALL
            SELECT m.pk, o.input_pk, o.chain, o.source_start, o.source_start + o.source_length,
                o.route, 0, o.message_id, o.session_id, 0, 0
            FROM message m JOIN message_other_parse o ON o.message_pk=m.pk WHERE m.id=?1
        )
        SELECT i.id AS input, claim.chain, claim.source_start, claim.source_end,
            claim.route, claim.shown, claim.stated_message, claim.stated_session, claim.renamed, claim.sparse,
            (SELECT json_group_array(r.field_group ORDER BY r.field_group)
             FROM message_route r
             WHERE r.message_pk=claim.message_pk AND r.input_pk=claim.input_pk AND r.chain=claim.chain
               AND r.message_id=claim.stated_message AND r.session_id=claim.stated_session) AS field_groups
        FROM statements claim JOIN input_key i ON i.pk=claim.input_pk
        ORDER BY claim.shown DESC, input, claim.chain, claim.stated_message, claim.stated_session";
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
            Reference::Span { container, .. }
                if matches!(
                    container.as_ref(),
                    Reference::Message(_) | Reference::Block { .. } | Reference::ToolCall(..)
                ) =>
            {
                let Some(span) = self.select_span_source(reference)? else {
                    return Ok(None);
                };
                let message = self.trace_message(span.container())?;
                let block = match span.seek().start.piece {
                    SourceTextPiece::Body { body } => Some(body.block),
                    SourceTextPiece::Separator { before, .. } => Some(before.block),
                    SourceTextPiece::Empty => None,
                };
                (message, block)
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
            missing: vec![
                "quote origins".into(),
                "paste origins".into(),
                "file-line lineage".into(),
            ],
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
        let matching = matching_input_bytes(conn, &sources)?;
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
                card.missing
                    .push("per-block origins for sparse content".into());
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
        card.chain.extend(matching);
        Ok(Some(card))
    }
}

fn matching_input_bytes(conn: &Connection, sources: &[TraceSource]) -> Result<Vec<TraceStep>> {
    let mut parse_ranges = BTreeMap::<(&str, u64, u64), BTreeSet<i64>>::new();
    for source in sources {
        if source.source_end > source.source_start {
            parse_ranges
                .entry((&source.input, source.source_start, source.source_end))
                .or_default()
                .insert(source.chain);
        }
    }
    let mut by_input = BTreeMap::new();
    let mut steps = Vec::new();
    for ((input, start, end), read_chains) in parse_ranges {
        let agreements = match by_input.entry(input) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(agreement::recorded(conn, input)?)
            }
        };
        let chains: Vec<_> = agreements
            .known_from(read_chains.iter().copied())
            .into_iter()
            .filter_map(|(chain, prefix)| {
                (prefix >= end && !read_chains.contains(&chain)).then_some(chain)
            })
            .collect();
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

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<TraceSource>();
    check.row::<TraceExtent>();
}

#[cfg(test)]
mod tests;
