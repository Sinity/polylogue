//! Export order is metadata over the full own session, before any
//! query, parent prefix or view subset. Source coordinates remain separate.
use super::*;
use crate::OptionExt as _;

pub(super) fn checked(value: i64) -> Result<u64> {
    u64::try_from(value).map_err(|error| {
        StoreError::stored(0, format!("negative message snapshot ordinal: {error}"))
    })
}

row! {
    /// A message of a range, by ID.
    struct RangeMember {
        id: MessageId,
    }
}

impl Reader<'_> {
    /// The message's physical session is metadata; resolving it never loads
    /// an endpoint body or expands inherited parents.
    pub fn message_session(&self, id: &MessageId) -> Result<Option<SessionId>> {
        let id = crate::chain_names::resolved_message(self.conn()?, id)?;
        self.conn()?.value(
            "SELECT s.id FROM message m JOIN session s ON s.pk=m.session_pk WHERE m.id=?1 AND m.duplicate_of IS NULL",
            [id.to_string()],
        )
    }

    #[cfg(any(test, feature = "fixture"))]
    pub fn message_order(&self, id: &MessageId) -> Result<Option<u64>> {
        let conn = self.conn()?;
        let id = crate::chain_names::resolved_message(conn, id)?;
        let Some((owner, session_pk, pk)) = conn
            .query_row(
                "SELECT s.id, s.pk, m.pk FROM message m JOIN session s ON s.pk=m.session_pk
             WHERE m.id=?1 AND m.duplicate_of IS NULL",
                [id.to_string()],
                |row| Ok((row.get::<_, String>(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?
        else {
            return Ok(None);
        };
        let owner = SessionId::parse(&owner).map_err(StoreError::stored_data)?;
        self.source_ordinal(&owner, session_pk, MessagePk(pk), None)
    }

    /// Every unit starts with the counts preceding it. A selected block
    /// has the same physical ordinal as its header, even after reordering.
    pub(super) fn source_ordinal(
        &self,
        owner: &SessionId,
        session_pk: i64,
        pk: MessagePk,
        at: Option<TranscriptPosition>,
    ) -> Result<Option<u64>> {
        let conn = self.conn()?;
        let counts: Option<Vec<u8>> = if let Some(at) = at {
            if at.session_pk != session_pk {
                return Ok(None);
            }
            conn.value(
                "SELECT counts FROM (SELECT message_pk, counts FROM transcript_line
                 WHERE session_pk=?1 AND position<=?2 AND source_key IS NOT NULL
                 ORDER BY position DESC LIMIT 1) WHERE message_pk=?3",
                params![at.session_pk, at.seq, pk],
            )?
        } else {
            if self.item_state(owner)?.is_none() {
                return Ok(None);
            }
            conn.value(
                "SELECT counts FROM transcript_line WHERE session_pk=?1 AND message_pk=?2",
                params![session_pk, pk],
            )?
        };
        let Some(counts) = counts else {
            return Ok(None);
        };
        Ok(Some(
            crate::items::decode_counts(&counts)?
                .classes
                .iter()
                .filter(|(class, _)| class.is_header())
                .map(|(_, count)| count)
                .sum(),
        ))
    }

    /// The messages of `first..last` in reading order, starting at ordinal
    /// `from` of the range. Only identities are read.
    pub fn visit_message_range(
        &self,
        first: &MessageId,
        last: &MessageId,
        from: u64,
        mut visit: impl FnMut(MessageId) -> Result<std::ops::ControlFlow<()>>,
    ) -> Result<()> {
        let mut params = Vec::new();
        let members = crate::query::references::membership(
            polylogue_query::ast::Unit::Messages,
            &polylogue_model::Reference::MessageRange {
                first: first.clone(),
                last: last.clone(),
            },
            &mut |value| {
                params.push(value);
                format!("?{}", params.len())
            },
        )
        .or_stored("a message range has message membership")?;
        let from = crate::ResultExt::or_stored(
            i64::try_from(from),
            "range ordinal exceeds SQLite's integer range",
        )?;
        let statement = Statement::<RangeMember>::built(format!(
            "SELECT m.id FROM message m WHERE m.pk IN ({members}) AND m.duplicate_of IS NULL
             ORDER BY m.session_order,m.id LIMIT -1 OFFSET {from}"
        ));
        let _flow =
            self.conn()?
                .each(&statement, rusqlite::params_from_iter(&params), |member| {
                    self.check()?;
                    visit(member.id)
                })?;
        self.check()
    }
}

#[cfg(test)]
mod tests;
