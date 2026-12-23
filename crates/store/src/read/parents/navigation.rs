//! Metadata-only positions for the shared reader.
use super::*;
use crate::ResultExt as _;

fn message_count(count: i64) -> Result<usize> {
    usize::try_from(count).or_internal("the message count exceeds address space")
}

impl MessageSelection<'_, '_> {
    /// Seek this selection's metadata order without hydrating skipped bodies.
    /// Physical selections share the session order used by message bundles.
    pub fn locate_ordinal(&self, ordinal: u64) -> Result<Option<MessagePosition>> {
        self.reader.check()?;
        let Ok(message) = usize::try_from(ordinal) else {
            return Ok(None);
        };
        if let Some(keys) = &self.with_parents {
            return Ok(keys.get(message).map(|key| MessagePosition {
                message,
                key: Some(key.message_pk),
            }));
        }
        let Some((session, _)) = &self.own else {
            return Ok(None);
        };
        let Ok(ordinal) = i64::try_from(ordinal) else {
            return Ok(None);
        };
        let key: Option<MessagePk> = self.reader.conn()?.value(
            concat!(
                super::super::order::record_ranks!(),
                "SELECT pk FROM record_ranks WHERE record_order=?2"
            ),
            params![session, ordinal],
        )?;
        Ok(key.map(|key| MessagePosition {
            message,
            key: Some(key),
        }))
    }

    pub fn len(&self) -> Result<usize> {
        if let Some(keys) = &self.with_parents {
            return Ok(keys.len());
        }
        match &self.own {
            Some((pk, _)) => message_count(self.reader.conn()?.scalar(
                "SELECT count(*) FROM message WHERE session_pk=?1 AND duplicate_of IS NULL",
                [pk],
            )?),
            None => Ok(0),
        }
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    pub fn message_key(&self, id: &polylogue_model::MessageId) -> Result<Option<MessagePk>> {
        let id = crate::chain_names::resolved_message(self.reader.conn()?, id)?.to_string();
        if let Some(keys) = &self.with_parents {
            return Ok(keys
                .iter()
                .find(|key| key.id == id)
                .map(|key| key.message_pk));
        }
        let Some((pk, _)) = &self.own else {
            return Ok(None);
        };
        self.reader.conn()?.scalar_optional(
            "SELECT pk FROM message WHERE session_pk=?1 AND id=?2 AND duplicate_of IS NULL",
            params![pk, id],
        )
    }

    /// A message's place in this selection, without reading bodies; `None`
    /// when the selection does not hold it.
    pub fn locate(&self, id: &polylogue_model::MessageId) -> Result<Option<MessagePosition>> {
        let conn = self.reader.conn()?;
        if let Some(keys) = &self.with_parents {
            let id = crate::chain_names::resolved_message(conn, id)?.to_string();
            return Ok(keys.iter().enumerate().find(|(_, key)| key.id == id).map(
                |(message, key)| MessagePosition {
                    message,
                    key: Some(key.message_pk),
                },
            ));
        }
        let Some((pk, _)) = &self.own else {
            return Ok(None);
        };
        let Some(key) = self.message_key(id)? else {
            return Ok(None);
        };
        let count = conn.scalar::<i64>(
            "SELECT count(*) FROM message m JOIN message target ON target.pk=?2
            WHERE m.session_pk=?1 AND m.duplicate_of IS NULL
            AND (m.session_order,m.id) < (target.session_order,target.id)",
            params![pk, key],
        )?;
        Ok(Some(MessagePosition {
            message: message_count(count)?,
            key: Some(key),
        }))
    }
}
