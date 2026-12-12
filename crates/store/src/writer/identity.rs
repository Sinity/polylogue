//! Which session an ID names, decided from the parses present each time
//! sessions are composed (docs/sessions.md, sessions). A route that knows a
//! session's own ID records the IDs its copies carry when they have no
//! native ID; an ID exactly one session records names that session, and an
//! ID no session or several sessions record names itself. A copy's rows are
//! then shown in the session, its content-named messages, call IDs and
//! events taking the session's ID in their names.
use crate::Result;
use polylogue_model::{Event, MessageId, SessionId};
use rusqlite::Connection;
use std::collections::HashMap;

struct SessionName {
    shown: String,
    unaliased: bool,
}

pub(crate) struct Identities<'c> {
    conn: &'c Connection,
    shown: HashMap<String, SessionName>,
    copies: HashMap<String, Vec<String>>,
}

impl<'c> Identities<'c> {
    pub(crate) fn new(conn: &'c Connection) -> Self {
        Self {
            conn,
            shown: HashMap::new(),
            copies: HashMap::new(),
        }
    }

    /// The session a stated session ID is shown as.
    pub(crate) fn session(&mut self, stated: &str) -> Result<String> {
        if let Some(shown) = self.shown.get(stated) {
            return Ok(shown.shown.clone());
        }
        let recorded = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT session_id FROM session_alias WHERE alias=?1 AND session_id<>?1 LIMIT 2",
            )?
            .query_map([stated], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let unaliased = recorded.is_empty();
        let shown = match <[String; 1]>::try_from(recorded) {
            Ok([session]) => session,
            Err(_) => stated.to_owned(),
        };
        self.shown.insert(
            stated.to_owned(),
            SessionName {
                shown: shown.clone(),
                unaliased,
            },
        );
        Ok(shown)
    }

    /// No other session claims this ID as a copy. An ambiguous claim is
    /// shown under its original ID but cannot certify an unaliased session.
    pub(crate) fn session_unaliased(&mut self, stated: &str) -> Result<bool> {
        if !self.shown.contains_key(stated) {
            self.session(stated)?;
        }
        Ok(self.shown[stated].unaliased)
    }

    /// The copies shown as `session`: the IDs it records that no other
    /// session records.
    pub(crate) fn copies(&mut self, session: &str) -> Result<Vec<String>> {
        if let Some(copies) = self.copies.get(session) {
            return Ok(copies.clone());
        }
        let recorded: Vec<String> = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT alias FROM session_alias WHERE session_id=?1 AND alias<>?1 ORDER BY alias",
            )?
            .query_map([session], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut copies = Vec::new();
        for copy in recorded {
            if self.session(&copy)? == session {
                copies.push(copy);
            }
        }
        self.copies.insert(session.to_owned(), copies.clone());
        Ok(copies)
    }

    /// Every stated session ID shown as `session`.
    pub(crate) fn stated(&mut self, session: &str) -> Result<Vec<String>> {
        let mut stated = self.copies(session)?;
        if self.session(session)? == session {
            stated.insert(0, session.to_owned());
        }
        Ok(stated)
    }

    /// The ID a stated message ID is shown with.
    pub(crate) fn message(&mut self, stated: &str) -> Result<String> {
        if let Some(copy) = message_session(stated) {
            let session = self.session(&copy)?;
            if session != copy
                && let Some(renamed) = renamed(stated, &copy, &session)
            {
                return Ok(renamed);
            }
        }
        Ok(stated.to_owned())
    }

    /// The ID a row shown in `session` names a message by. A copy's
    /// message is named by the ID it has in the session that records the
    /// copy where the row naming it is shown in that session: the copy's
    /// own rows and the recording session's. A row of any other session
    /// names the copy's message as its source did, so what it names does
    /// not depend on which session records the copy.
    pub(crate) fn named_in(&mut self, session: &str, stated: &str) -> Result<String> {
        let shown = self.message(stated)?;
        Ok(
            if shown != stated && message_session(&shown).as_deref() == Some(session) {
                shown
            } else {
                stated.to_owned()
            },
        )
    }

    /// The stated message IDs shown as `shown`.
    pub(crate) fn stated_messages(&mut self, shown: &str) -> Result<Vec<String>> {
        let mut stated = vec![shown.to_owned()];
        if let Some(session) = message_session(shown) {
            for copy in self.copies(&session)? {
                if let Some(id) = renamed(shown, &session, &copy) {
                    stated.push(id);
                }
            }
        }
        Ok(stated)
    }

    /// The call ID a block of a message shown in `session` is shown with:
    /// a call ID a copy's message names after itself (`<message>:code1`)
    /// takes its message's ID in the session, as the message does
    /// ([`Self::named_in`]).
    pub(crate) fn call(&mut self, session: &str, origin: &str, call: &str) -> Result<String> {
        let id = format!("{origin}:{call}");
        let shown = self.named_in(session, &id)?;
        Ok(if shown == id {
            call.to_owned()
        } else {
            shown
                .strip_prefix(origin)
                .and_then(|rest| rest.strip_prefix(':'))
                .unwrap_or(call)
                .to_owned()
        })
    }

    /// An event as shown: in the session its stated session is shown as,
    /// following the message as shown, and with the ID it has there when it
    /// is named by its content. `id` is its stated ID.
    pub(crate) fn event(&mut self, event: &Event, id: &str) -> Result<(Option<Event>, String)> {
        let Some(session) = &event.session else {
            return Ok((None, id.to_owned()));
        };
        let after = event.after.as_ref().map(ToString::to_string);
        let Some((shown, after)) = self.moved_event(&session.to_string(), after.as_deref())? else {
            return Ok((None, id.to_owned()));
        };
        let invalid = |e: polylogue_model::IdError| crate::StoreError::Invalid(e.to_string());
        let mut moved = event.clone();
        moved.session = Some(SessionId::parse(&shown).map_err(invalid)?);
        moved.after = after
            .map(|after| MessageId::parse(&after).map_err(invalid))
            .transpose()?;
        let id = if crate::encoding::event_content_id(event)? == id {
            crate::encoding::event_content_id(&moved)?
        } else {
            id.to_owned()
        };
        Ok((Some(moved), id))
    }

    /// The shown coordinates when either of an event's names changes.
    pub(super) fn moved_event(
        &mut self,
        session: &str,
        after: Option<&str>,
    ) -> Result<Option<(String, Option<String>)>> {
        let shown = self.session(session)?;
        let shown_after = after.map(|id| self.named_in(&shown, id)).transpose()?;
        Ok((shown != session || shown_after.as_deref() != after).then_some((shown, shown_after)))
    }
}

/// The session a content-derived message ID names: `origin:<session>~…`,
/// or `origin:<length>:<session>#…` for a native ID scoped to its session.
pub(crate) fn message_session(id: &str) -> Option<String> {
    let (origin, native) = id.split_once(':')?;
    if let Some((session, _)) = native.split_once('~') {
        return Some(format!("{origin}:{session}"));
    }
    let (length, rest) = native.split_once(':')?;
    let length: usize = length.parse().ok()?;
    let session = rest.get(..length)?;
    rest[length..]
        .starts_with('#')
        .then(|| format!("{origin}:{session}"))
}

/// `id` with its session part `from` replaced by `to`, when it has one.
pub(crate) fn renamed(id: &str, from: &str, to: &str) -> Option<String> {
    let (origin, native) = id.split_once(':')?;
    let from = from.strip_prefix(origin)?.strip_prefix(':')?;
    let to = to.strip_prefix(origin)?.strip_prefix(':')?;
    if let Some(rest) = native.strip_prefix(from).and_then(|r| r.strip_prefix('~')) {
        return Some(format!("{origin}:{to}~{rest}"));
    }
    let scoped = format!("{}:{from}#", from.len());
    native
        .strip_prefix(&scoped)
        .map(|rest| format!("{origin}:{}:{to}#{rest}", to.len()))
}
