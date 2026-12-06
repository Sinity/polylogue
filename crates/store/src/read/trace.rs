//! The message's recorded source routes, without guessing a byte range or blob.
use super::{tool_pairs::call_source, *};
use crate::archive::writer::agreement;
use polylogue_model::{
    Reference, Route,
    bundle::fragments::seek::SourceTextPiece,
    read::{Source, TraceCard, TraceStep},
};
use std::collections::{BTreeMap, BTreeSet};

row! {
    /// A parse of a message: its input and byte range, whether it is the
    /// shown one, and its chain's parse standing.
    struct TraceSource {
        input: String,
        chain: i64,
        source_start: u64,
        source_end: u64,
        route: Route,
        shown: bool,
    }
    statements {
        // Resolve the selected message's names before looking up its current
        // parses. The archive-wide composition view can scan every parse.
        const OF_MESSAGE = "WITH selected AS MATERIALIZED (
                SELECT m.id, m.input_pk, m.source_chain, s.id AS session_id,
                    coalesce(m.source_message_id, m.id) AS source_message_id
                FROM message m LEFT JOIN session s ON s.pk=m.session_pk WHERE m.id=?1
            ), names AS MATERIALIZED (
                SELECT m.id AS lookup, NULL AS stated_session, m.input_pk, m.source_chain, m.source_message_id
                FROM selected m
                UNION ALL
                SELECT DISTINCT pl_renamed_message(m.id, m.session_id, a.alias),
                    a.alias, m.input_pk, m.source_chain, m.source_message_id
                FROM selected m CROSS JOIN session_alias a ON a.session_id=m.session_id
                WHERE a.alias<>m.session_id AND NOT EXISTS (
                    SELECT 1 FROM session_alias b
                    WHERE b.alias=a.alias AND b.session_id<>b.alias AND b.session_id<>a.session_id
                )
            )
            SELECT i.id AS input, r.chain, r.source_start, r.source_start + r.source_length AS source_end, r.route,
                (r.input_pk=m.input_pk AND r.chain=m.source_chain AND r.message_id=m.source_message_id) AS shown
            FROM names m CROSS JOIN current_message_parse r ON r.message_id=m.lookup
            JOIN input_key i ON i.pk=r.input_pk
            WHERE m.stated_session IS NULL OR r.session_id=m.stated_session
            ORDER BY shown DESC, i.id, r.chain";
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
        for TraceSource {
            input,
            chain,
            source_start: start,
            source_end: end,
            route,
            shown,
        } in sources
        {
            let state = crate::parse_state::state_of_input(conn, &input, chain)?;
            let stored = crate::source::chain_length(conn, &input, chain)?.unwrap_or(0);
            if end < start {
                return Err(StoreError::stored_data(
                    "record source byte end precedes its start",
                ));
            }
            card.chain.push(TraceStep::InputRecord {
                input: input.clone(),
                chain,
                start,
                end,
                route,
                shown,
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
                        repeated_by: None,
                        own_from: 0,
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
        let mut chains = BTreeSet::new();
        for chain in &read_chains {
            if !chains.contains(chain) {
                chains.extend(agreements.matching_through(*chain, end));
            }
        }
        chains.retain(|chain| !read_chains.contains(chain));
        if !chains.is_empty() {
            steps.push(TraceStep::MatchingInputBytes {
                input: input.to_owned(),
                chains: chains.into_iter().collect(),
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
