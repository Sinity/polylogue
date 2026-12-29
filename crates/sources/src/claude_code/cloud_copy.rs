//! What a transcript holds of a session that ran at the provider.
//!
//! `claude --teleport` writes the records it received of a cloud session
//! into a new local transcript and goes on there. It marks each of them
//! (`remoteSourced`) and stamps it with its own session, directory, branch
//! and version. The marked records are the cloud session's own. The others
//! belong to the local session, which continues it.
//!
//! One marked record states the page of the cloud session, and it need not
//! be the first. So the marked records are stated under a name made of the
//! local session's ([`part_of`]), which the cloud session claims as one of
//! its own names once it is stated ([`polylogue_model::Session::aliases`]).
//! Each copy is made by another local session and keeps the IDs of the
//! records, so the copies of one cloud session join in it. Without a page
//! the marked records are a session of their own.
//!
//! Only a marked record states whose copy a file is. A local session can
//! have a page too, and any text can name one.

use super::*;

/// The field that marks a copied record, which is also the evidence of the
/// link to the session that goes on from it.
pub(super) const MARK: &str = polylogue_model::cloud::COPIED_OUT;

/// Whether a record came out of a cloud session.
pub(crate) fn is_marked(v: &Json) -> bool {
    v.bool(MARK) == Some(true)
}

/// Whether a record says that the harness ran at the provider.
pub(crate) fn ran_remotely(v: &Json) -> bool {
    v.text("entrypoint")
        .is_some_and(|entry| entry.starts_with("remote"))
}

/// Whether a record is a prompt that a person or a program gave the harness,
/// so that a turn begins with it.
pub(crate) fn is_prompt(v: &Json) -> bool {
    let Some(message) = v.get("message").filter(|_| v.str("type") == Some("user")) else {
        return false;
    };
    let content = message.get("content").unwrap_or(&Json::Null);
    v.bool("isCompactSummary") != Some(true)
        && matches!(
            blocks::prompt_kind(v, content),
            PromptKind::Prose | PromptKind::Model
        )
}

/// Whether a record is the cloud session's in this file. A fork of the local
/// session repeats such records too, and says where it has them from.
pub(super) fn is_copy(v: &Json) -> bool {
    is_marked(v) && v.get("forkedFrom").is_none()
}

/// The name under which a file states what the local session `local` copied.
pub(super) fn part_of(local: &str) -> String {
    format!("{local}~cloud")
}

/// The cloud session a marked record says it is from.
fn stated_session(v: &Json) -> Option<SessionId> {
    let attachment = v.get("attachment").filter(|_| is_marked(v))?;
    let url = attachment
        .str("url")
        .filter(|_| attachment.str("type") == Some("remote_session_change"))?;
    polylogue_model::cloud::session_of_page(url)
}

/// The ID of the `n`-th event of its kind that a marked record yields: every
/// copy of the record has its `uuid`.
fn event_id(uuid: &str, kind: &str, n: usize) -> String {
    crate::content_ids::shared_event_id(&[ORIGIN, uuid, kind, &n.to_string()])
}

/// [`event_id`] for the one event a record of `kind` yields; `None` for a
/// record that is not marked or has no `uuid`.
pub(super) fn sole_event_id(v: &Json, kind: &str) -> Option<String> {
    let uuid = v.text("uuid").filter(|_| is_copy(v))?;
    Some(event_id(uuid, kind, 0))
}

/// What a file has held so far of the copy a local session was started with.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Copied {
    /// The latest message of the copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last: Option<MessageId>,
    /// The local session has a message of its own after it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    continued: bool,
}

/// Where a record's rows begin among those of its step.
#[derive(Clone, Copy)]
pub(super) struct Before {
    events: usize,
    messages: usize,
}

impl Before {
    pub(super) fn of(out: &Output) -> Self {
        Self {
            events: out.events.len(),
            messages: out.messages.len(),
        }
    }
}

impl ClaudeCode {
    /// Whether the file can hold records of a cloud session.
    pub(super) fn holds_copies(&self) -> bool {
        matches!(self.file, File::Main { .. } | File::Retrieved { .. })
    }

    /// Relates the rows of one record to the copy its file holds: the cloud
    /// session claims it, and the local session goes on after its last
    /// message.
    pub(super) fn relate_copy(
        &self,
        parser_state: &mut ParserState,
        v: &Json,
        before: Before,
        out: &mut Output,
    ) {
        if !self.holds_copies() {
            return;
        }
        if let Some(session) = stated_session(v) {
            // A fork's record is one of the copy that it was forked from.
            let forked_from = v.get("forkedFrom").and_then(|fork| fork.text("sessionId"));
            if let Some(local) = forked_from.or(self.local_session(v)) {
                claim(&part_of(local), session, out);
            }
        }
        let Some(local) = self.local_session(v) else {
            return;
        };
        if is_copy(v) {
            if !parser_state.copied.contains_key(local) {
                self.begin_copy(v, local, out);
            }
            let part = session_id(&part_of(local));
            let copied = parser_state.copied.entry(local.to_owned()).or_default();
            let mut stated = out.messages[before.messages..].iter().rev();
            if let Some(row) = stated.find(|row| Some(&row.message.session) == part.as_ref()) {
                copied.last = Some(row.message.id.clone());
            }
            name_events(v, local, &mut out.events[before.events..]);
        } else if let Some(copied) = parser_state.copied.get_mut(local)
            && !copied.continued
            && let Some(last) = &copied.last
            && let Some((part, local)) = session_id(&part_of(local)).zip(session_id(local))
            && out.messages[before.messages..]
                .iter()
                .any(|row| row.message.session == local)
        {
            let last = Some(last.clone());
            link_at(out, LinkKind::Resume, part, local, last, None, MARK);
            copied.continued = true;
        }
    }

    /// What the first record of a copy says of the sessions it is about.
    fn begin_copy(&self, v: &Json, local: &str, out: &mut Output) {
        // Whoever retrieved a file for the session says whose it is, and the
        // client that made it is of no interest until it goes on by itself.
        if let File::Retrieved { session } = &self.file {
            return claim(&part_of(local), session.clone(), out);
        }
        let Some((part, id)) = session_id(&part_of(local)).zip(session_id(local)) else {
            return;
        };
        // The local session is there even when nothing was added to it, and
        // what the client wrote about itself into the copy is about that.
        let mut client = Session::new(id.clone(), SessionKind::Main);
        if let Some(cwd) = v.text("cwd") {
            client.offer_cwd(cwd);
        }
        client.git_branch = v.text("gitBranch").map(str::to_owned);
        client.tool_version = v.text("version").map(str::to_owned);
        state(out, client);
        link(out, LinkKind::Resume, part, id, MARK);
    }
}

/// States that `name` names `session` too.
pub(crate) fn claim(name: &str, session: SessionId, out: &mut Output) {
    let mut claimant = Session::new(session, SessionKind::Main);
    claimant.aliases.extend(session_id(name));
    state(out, claimant);
}

/// Gives the events of a marked record the IDs every copy of it gives them.
fn name_events(v: &Json, local: &str, events: &mut [EventRow]) {
    let Some(uuid) = v.text("uuid") else {
        return;
    };
    let part = part_of(local);
    let mut earlier = BTreeMap::<String, usize>::new();
    for row in events.iter_mut().filter(|row| row.id.is_none()) {
        let session = row.event.session.as_ref();
        if session.is_some_and(|session| session.native().as_str().starts_with(&part)) {
            let n = earlier.entry(row.event.kind.clone()).or_default();
            row.id = Some(event_id(uuid, &row.event.kind, *n));
            *n += 1;
        }
    }
}
