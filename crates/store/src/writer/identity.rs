//! Which session an ID names, decided from the parses present each time
//! sessions are composed (docs/sessions.md, sessions). A route that knows a
//! session's own ID records the IDs its copies carry; the view
//! `session_binding` binds each recorded ID to the one session that records
//! it, and an ID no session or several sessions record to itself. A copy's
//! rows are then shown in the session. A message name follows the binding
//! only when a statement of it declares it carries its session (a content
//! or scoped ID, [`IdKind::session_prefix`]) and the name starts with
//! exactly that session's prefix; a native ID is the source's and is never
//! rewritten, whatever it is spelled like. A reference (a parent, the
//! message an event follows, a call named after its message) is rebound by
//! the same rule applied to the message it names.
//!
//! Every lookup is remembered for one `Identities`, which lives inside one
//! transaction.
use crate::Result;
use polylogue_model::{IdKind, MessageId, SessionId};
use rusqlite::{Connection, OptionalExtension};
use std::collections::HashMap;

pub(crate) struct Identities<'c> {
    conn: &'c Connection,
    shown: HashMap<String, String>,
    claimed: HashMap<String, bool>,
    stated: HashMap<String, Vec<String>>,
    names: HashMap<String, Option<Named>>,
}

/// A message name a statement declares to carry its session.
#[derive(Clone)]
struct Named {
    session: String,
    kind: IdKind,
}

impl<'c> Identities<'c> {
    pub(crate) fn new(conn: &'c Connection) -> Self {
        Self {
            conn,
            shown: HashMap::new(),
            claimed: HashMap::new(),
            stated: HashMap::new(),
            names: HashMap::new(),
        }
    }

    /// The session a stated session ID is shown as (`session_binding`).
    pub(crate) fn session(&mut self, stated: &str) -> Result<String> {
        if let Some(shown) = self.shown.get(stated) {
            return Ok(shown.clone());
        }
        let bound: Option<String> = self
            .conn
            .prepare_cached("SELECT session_id FROM session_binding WHERE alias=?1 LIMIT 1")?
            .query_row([stated], |row| row.get(0))
            .optional()?;
        let shown = bound.unwrap_or_else(|| stated.to_owned());
        self.shown.insert(stated.to_owned(), shown.clone());
        Ok(shown)
    }

    /// Whether another session records `session` as an alias, whether or
    /// not the claim binds it. Only an unclaimed ID is sure to keep naming
    /// itself when a claim is added or withdrawn.
    pub(crate) fn claimed(&mut self, session: &str) -> Result<bool> {
        if let Some(&claimed) = self.claimed.get(session) {
            return Ok(claimed);
        }
        let claimed: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM session_binding WHERE alias=?1)",
            [session],
            |row| row.get(0),
        )?;
        self.claimed.insert(session.to_owned(), claimed);
        Ok(claimed)
    }

    /// Every stated session ID shown as `session`, its own first when it
    /// is one (`session_names!`).
    pub(crate) fn stated(&mut self, session: &str) -> Result<Vec<String>> {
        if let Some(stated) = self.stated.get(session) {
            return Ok(stated.clone());
        }
        let mut names: Vec<String> = self
            .conn
            .prepare_cached(concat!(
                "WITH ",
                crate::session_sql::session_names!(),
                " SELECT stated_id FROM names ORDER BY stated_id"
            ))?
            .query_map([session], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<_>>()?;
        if let Some(own) = names.iter().position(|name| name == session) {
            let own = names.remove(own);
            names.insert(0, own);
        }
        self.stated.insert(session.to_owned(), names.clone());
        Ok(names)
    }

    /// The copies shown as `session`: the IDs it records that bind to it.
    pub(crate) fn copies(&mut self, session: &str) -> Result<Vec<String>> {
        let mut copies = self.stated(session)?;
        copies.retain(|name| name != session);
        Ok(copies)
    }

    /// The session a message name's statement declares it carries, when
    /// the name starts with exactly that session's prefix for its kind and
    /// another session claims that session: only a claimed session can bind
    /// elsewhere, so a name of an unclaimed session is never looked up.
    /// Of several declaring sessions whose prefixes the name starts with,
    /// the longest prefix (the most specific session) wins, then the
    /// session ID and kind, so the answer never depends on row order.
    fn named(&mut self, id: &str) -> Result<Option<Named>> {
        if let Some(named) = self.names.get(id) {
            return Ok(named.clone());
        }
        let mut candidates = Vec::new();
        for (session, kind) in spelled_sessions(id) {
            if self.claimed(&session)? {
                candidates.push((session, kind));
            }
        }
        let mut named = None;
        if !candidates.is_empty() {
            let mut declared = self.conn.prepare_cached(
                "SELECT 1 FROM message_parse
                 WHERE pl_id_key(message_id)=pl_id_key(?1) AND message_id=?1
                   AND session_id=?2 AND id_kind=?3 LIMIT 1",
            )?;
            // Longest prefix first; `spelled_sessions` gives each once.
            candidates.sort_by(|(a, ak), (b, bk)| {
                b.len()
                    .cmp(&a.len())
                    .then_with(|| a.cmp(b))
                    .then_with(|| ak.as_str().cmp(bk.as_str()))
            });
            for (session, kind) in candidates {
                if declared.exists(rusqlite::params![id, session, kind.as_str()])? {
                    named = Some(Named { session, kind });
                    break;
                }
            }
        }
        self.names.insert(id.to_owned(), named.clone());
        Ok(named)
    }

    /// The session a stated message ID binds to and the ID it is shown
    /// with there, when the binding moves it.
    fn bound(&mut self, stated: &str) -> Result<Option<(String, String)>> {
        let Some(named) = self.named(stated)? else {
            return Ok(None);
        };
        let session = self.session(&named.session)?;
        if session == named.session {
            return Ok(None);
        }
        Ok(rebind(stated, named.kind, &named.session, &session).map(|shown| (session, shown)))
    }

    /// The ID a stated message ID is shown with.
    pub(crate) fn message(&mut self, stated: &str) -> Result<String> {
        Ok(self
            .bound(stated)?
            .map_or_else(|| stated.to_owned(), |(_, shown)| shown))
    }

    /// The ID a row shown in `session` names a message by. A copy's
    /// message is named by the ID it has in the session that records the
    /// copy where the row naming it is shown in that session: the copy's
    /// own rows and the recording session's. A row of any other session
    /// names the copy's message as its source did, so what it names does
    /// not depend on which session records the copy.
    pub(crate) fn named_in(&mut self, session: &str, stated: &str) -> Result<String> {
        Ok(match self.bound(stated)? {
            Some((bound, shown)) if bound == session => shown,
            _ => stated.to_owned(),
        })
    }

    /// The stated message IDs shown as `shown`: itself and each copy's
    /// statement that binds to it. The session a shown name would belong
    /// to is only a candidate read from its spelling; every stated name
    /// returned besides `shown` is one a typed statement declares and
    /// [`Self::message`] binds to `shown`.
    pub(crate) fn stated_messages(&mut self, shown: &str) -> Result<Vec<String>> {
        let mut stated = vec![shown.to_owned()];
        for (session, kind) in candidates(shown) {
            for copy in self.copies(&session)? {
                if let Some(id) = rebind(shown, kind, &session, &copy)
                    && self.message(&id)? == shown
                {
                    stated.push(id);
                }
            }
        }
        Ok(stated)
    }

    /// The call ID a block of a message shown in `session` is shown with.
    /// A source that names a call after its message (`<message>:code1`)
    /// names a message a statement declares; the call takes that message's
    /// ID in the session as the message does ([`Self::named_in`]). Any
    /// other call ID is the source's.
    pub(crate) fn call(&mut self, session: &str, origin: &str, call: &str) -> Result<String> {
        let Some((message, suffix)) = call_message(origin, call) else {
            return Ok(call.to_owned());
        };
        let shown = self.named_in(session, &message)?;
        Ok(if shown == message {
            call.to_owned()
        } else {
            format!("{}:{suffix}", native(&shown))
        })
    }

    /// The call ID a copy shown as `session` states for the call shown
    /// there as `call`, when the call is named after a message of the copy.
    pub(crate) fn call_as_stated(
        &mut self,
        session: &str,
        copy: &str,
        origin: &str,
        call: &str,
    ) -> Result<Option<String>> {
        let Some((message, suffix)) = call_message(origin, call) else {
            return Ok(None);
        };
        for stated in self.stated_messages(&message)? {
            if stated != message
                && self
                    .named(&stated)?
                    .is_some_and(|named| named.session == copy)
                && self.named_in(session, &stated)? == message
            {
                return Ok(Some(format!("{}:{suffix}", native(&stated))));
            }
        }
        Ok(None)
    }

    /// The shown coordinates when either of an event's names changes.
    pub(super) fn moved_event(
        &mut self,
        session: Option<&str>,
        after: Option<&str>,
    ) -> Result<Option<(SessionId, Option<MessageId>)>> {
        let Some(session) = session else {
            return Ok(None);
        };
        let shown = self.session(session)?;
        let shown_after = after.map(|id| self.named_in(&shown, id)).transpose()?;
        if shown == session && shown_after.as_deref() == after {
            return Ok(None);
        }
        let invalid = |e: polylogue_model::IdError| crate::StoreError::Invalid(e.to_string());
        Ok(Some((
            SessionId::parse(&shown).map_err(invalid)?,
            shown_after
                .as_deref()
                .map(MessageId::parse)
                .transpose()
                .map_err(invalid)?,
        )))
    }
}

/// How a name of `kind` starts in the session whose ID is `session`.
/// Every (session, kind) whose prefix `id` starts with by its spelling:
/// a content name `origin:<session>~…` for each `~`, and a scoped ID
/// `origin:<len>:<session>#…`. These are only candidates; a statement of
/// that session and kind must declare the name ([`Identities::named`]).
fn spelled_sessions(id: &str) -> Vec<(String, IdKind)> {
    let Some((origin, native)) = id.split_once(':') else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for (at, _) in native.match_indices('~') {
        let session = format!("{origin}:{}", &native[..at]);
        if prefix(IdKind::Content, &session).is_some_and(|p| id.starts_with(&p)) {
            found.push((session, IdKind::Content));
        }
    }
    if let Some((length, rest)) = native.split_once(':')
        && let Ok(length) = length.parse::<usize>()
        && let Some(stated) = rest.get(..length)
    {
        let session = format!("{origin}:{stated}");
        if prefix(IdKind::Scoped, &session).is_some_and(|p| id.starts_with(&p)) {
            found.push((session, IdKind::Scoped));
        }
    }
    found
}

fn prefix(kind: IdKind, session: &str) -> Option<String> {
    let (origin, native) = session.split_once(':')?;
    Some(format!("{origin}:{}", kind.session_prefix(native)?))
}

/// `id`, which starts as a `kind` name of session `from` does, with that
/// start replaced by the one it has in `to`.
fn rebind(id: &str, kind: IdKind, from: &str, to: &str) -> Option<String> {
    if from.split_once(':')?.0 != to.split_once(':')?.0 {
        return None;
    }
    let rest = id.strip_prefix(&prefix(kind, from)?)?;
    Some(format!("{}{rest}", prefix(kind, to)?))
}

/// The sessions a shown message name could carry, by its spelling: only
/// candidates for [`Identities::stated_messages`], which keeps a stated
/// name only when its statement declares it.
fn candidates(id: &str) -> Vec<(String, IdKind)> {
    let Some((origin, native)) = id.split_once(':') else {
        return Vec::new();
    };
    let mut found = Vec::new();
    if let Some((session, _)) = native.split_once('~') {
        found.push((format!("{origin}:{session}"), IdKind::Content));
    }
    if let Some((length, rest)) = native.split_once(':')
        && let Ok(length) = length.parse::<usize>()
        && let Some(session) = rest.get(..length)
        && rest[length..].starts_with('#')
    {
        found.push((format!("{origin}:{session}"), IdKind::Scoped));
    }
    found
}

/// The message a call ID names itself after (`<message>:<suffix>`, the
/// suffix holding no colon) and the suffix.
fn call_message<'a>(origin: &str, call: &'a str) -> Option<(String, &'a str)> {
    let (message, suffix) = call.rsplit_once(':')?;
    Some((format!("{origin}:{message}"), suffix))
}

/// A message ID without its origin.
fn native(id: &str) -> &str {
    id.split_once(':').map_or(id, |(_, native)| native)
}
