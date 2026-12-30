//! Metadata-only positions for the shared reader.
use super::*;
use crate::ResultExt as _;

fn message_count(count: i64) -> Result<usize> {
    usize::try_from(count).or_internal("the message count exceeds address space")
}

impl MessageSelection<'_, '_> {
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
}
