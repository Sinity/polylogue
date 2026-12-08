//! The index's prose texts, as the embedding fill reads them: newest first
//! by message time, and the texts that arrived since a text ID. A prose
//! text is a text in the prose full-text index that a message holds in a
//! block other than a tool call or a tool result.

use crate::read::Reader;
use crate::row::{Rows as _, Statement, TextKey, row};
use crate::{ConnExt as _, Result, StoreError};
use rusqlite::params;
use std::ops::ControlFlow;

/// A cursor's session order before the first undated message: longer than
/// any stored order, which starts with a time.
const AFTER_EVERY_ORDER: [u8; 64] = [0xFF; 64];

row! {
    struct WalkedText {
        at: Option<i64>,
        session_order: Vec<u8>,
        message_id: String,
        id: Option<TextKey>,
        hash: Option<Vec<u8>>,
        bytes: Option<i64>,
    }
    statements {
        // A page is whole messages: a message's texts never straddle two
        // pages, and a page of messages without prose still moves the cursor.
        const DATED = "WITH page AS MATERIALIZED (SELECT m.pk, m.at, m.session_order, m.id FROM message m
               WHERE m.at IS NOT NULL AND (m.at, m.session_order, m.id) < (?1, ?2, ?3)
                 AND (?5 IS NULL OR m.session_pk IN (SELECT s.pk FROM session s WHERE s.id IN (SELECT value FROM json_each(?5))))
               ORDER BY m.at DESC, m.session_order DESC, m.id DESC LIMIT ?4)
             SELECT page.at, page.session_order, page.id AS message_id, t.id, t.hash, t.length AS bytes
             FROM page LEFT JOIN block b ON b.message_pk = page.pk AND b.text_id IS NOT NULL AND b.kind NOT IN ('tool_call', 'tool_result')
             LEFT JOIN text t ON t.id = b.text_id AND t.indexed & 1
             ORDER BY page.at DESC, page.session_order DESC, page.id DESC";
        const UNDATED = "WITH page AS MATERIALIZED (SELECT m.pk, m.at, m.session_order, m.id FROM message m
               WHERE m.at IS NULL AND (m.session_order, m.id) < (?2, ?3)
                 AND (?5 IS NULL OR m.session_pk IN (SELECT s.pk FROM session s WHERE s.id IN (SELECT value FROM json_each(?5))))
               ORDER BY m.session_order DESC, m.id DESC LIMIT ?4)
             SELECT page.at, page.session_order, page.id AS message_id, t.id, t.hash, t.length AS bytes
             FROM page LEFT JOIN block b ON b.message_pk = page.pk AND b.text_id IS NOT NULL AND b.kind NOT IN ('tool_call', 'tool_result')
             LEFT JOIN text t ON t.id = b.text_id AND t.indexed & 1
             ORDER BY page.session_order DESC, page.id DESC";
    }
}

row! {
    struct ArrivedText {
        id: TextKey,
        hash: Vec<u8>,
        bytes: i64,
    }
    statements {
        const BETWEEN = "SELECT t.id, t.hash, t.length AS bytes FROM text t
             WHERE t.id > ?1 AND t.id <= ?2 AND t.indexed & 1
               AND EXISTS (SELECT 1 FROM block b WHERE b.text_id = t.id AND b.kind NOT IN ('tool_call', 'tool_result'))
             ORDER BY t.id DESC LIMIT ?3";
    }
}

row! {
    struct TextBody {
        body: Option<Vec<u8>>,
        start: i64,
        length: i64,
    }
    statements {
        const OF_TEXT = "SELECT pl_group_body(g.body, g.at, g.length) AS body, t.start, t.length
             FROM text t JOIN content_group g ON g.id = t.group_id WHERE t.id = ?1";
    }
}

row! {
    struct SessionMember {
        id: String,
    }
    statements {
        const OF_ROOTS = "SELECT s.id FROM session s WHERE (?2) IN
             (SELECT r.pk FROM session r WHERE r.id IN (SELECT value FROM json_each(?1)))
             ORDER BY s.id";
    }
}

#[cfg(test)]
pub(super) fn declared_rows(index: &mut crate::row::Check<'_>) {
    index.row::<WalkedText>();
    index.row::<ArrivedText>();
    index.row::<TextBody>();
    index.row::<SessionMember>();
}

/// One prose text of the index: its row, the hash vectors are keyed by, and
/// its length in bytes, which bounds its characters and its tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProseText {
    pub id: i64,
    pub hash: Vec<u8>,
    pub bytes: u64,
}

/// Where a newest-first walk of the prose texts stands: after the message
/// it names, among dated messages or, after them, among undated ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProseCursor {
    at: Option<i64>,
    session_order: Vec<u8>,
    message_id: String,
}

impl Default for ProseCursor {
    /// Before the newest message.
    fn default() -> Self {
        Self {
            at: Some(i64::MAX),
            session_order: Vec::new(),
            message_id: String::new(),
        }
    }
}

impl Reader<'_> {
    /// Physical members of the selected logical sessions, using the same
    /// known-root predicate as session query folding. Unresolved ancestry
    /// belongs to the session itself, not to an assumed ancestor.
    pub fn logical_session_members(&self, roots: &[String]) -> Result<Vec<String>> {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn()?;
        let statement = Statement::<SessionMember>::built(SessionMember::OF_ROOTS.sql().replacen(
            "(?2)",
            &crate::query::fields::logical_root("s"),
            1,
        ));
        let roots = serde_json::to_string(roots)?;
        Ok(conn
            .all(&statement, [roots])?
            .into_iter()
            .map(|row| row.id)
            .collect())
    }

    /// The prose texts of the next `messages` messages after `cursor`,
    /// newest message first, and the cursor after them; `None` once every
    /// message has been walked. With `sessions`, only those sessions'
    /// messages. A text several of the page's messages hold is listed once.
    pub fn prose_after(
        &self,
        cursor: &ProseCursor,
        messages: u64,
        sessions: Option<&[String]>,
    ) -> Result<(Vec<ProseText>, Option<ProseCursor>)> {
        let conn = self.conn()?;
        let sessions = sessions.map(serde_json::to_string).transpose()?;
        let mut texts = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut walked = 0u64;
        let mut last: Option<ProseCursor> = None;
        let statement = if cursor.at.is_some() {
            &WalkedText::DATED
        } else {
            &WalkedText::UNDATED
        };
        let _ = conn.each(
            statement,
            params![
                // The undated statement does not read the time.
                cursor.at,
                cursor.session_order,
                cursor.message_id,
                messages as i64,
                sessions
            ],
            |row| {
                if last.as_ref().is_none_or(|last| {
                    last.session_order != row.session_order || last.message_id != row.message_id
                }) {
                    walked += 1;
                    last = Some(ProseCursor {
                        at: row.at,
                        session_order: row.session_order,
                        message_id: row.message_id,
                    });
                }
                if let (Some(id), Some(hash), Some(bytes)) = (row.id, row.hash, row.bytes)
                    && seen.insert(id.0)
                {
                    texts.push(ProseText {
                        id: id.0,
                        hash,
                        bytes: bytes.max(0) as u64,
                    });
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        let next = match last {
            Some(last) if walked == messages => Some(last),
            // The dated messages ended: the undated ones follow.
            _ if cursor.at.is_some() => Some(ProseCursor {
                at: None,
                session_order: AFTER_EVERY_ORDER.to_vec(),
                message_id: String::new(),
            }),
            _ => None,
        };
        Ok((texts, next))
    }

    /// The highest text ID of the index, 0 when it holds no text. Text IDs
    /// are never reused, so the texts above one are those that arrived
    /// since it was read.
    pub fn last_text(&self) -> Result<i64> {
        self.conn()?
            .scalar("SELECT coalesce(max(id), 0) FROM text", [])
    }

    /// The prose texts with IDs above `after` and up to `through`, highest
    /// first, at most `limit`.
    pub fn prose_between(&self, after: i64, through: i64, limit: u64) -> Result<Vec<ProseText>> {
        Ok(self
            .conn()?
            .all(
                &ArrivedText::BETWEEN,
                params![TextKey(after), TextKey(through), limit as i64],
            )?
            .into_iter()
            .map(|row| ProseText {
                id: row.id.0,
                hash: row.hash,
                bytes: row.bytes.max(0) as u64,
            })
            .collect())
    }

    /// The text of text row `id`.
    pub fn prose_text(&self, id: i64) -> Result<String> {
        let row = self
            .conn()?
            .maybe(&TextBody::OF_TEXT, [TextKey(id)])?
            .ok_or_else(|| StoreError::internal(format!("text {id} is not in the index")))?;
        let body = row
            .body
            .as_deref()
            .ok_or_else(|| StoreError::stored(0, "a text row has no group"))?;
        crate::content::text(body, row.start, row.length)
    }
}
