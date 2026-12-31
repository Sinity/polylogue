//! What a session's text says about other sessions: the ones a message
//! mentions, and the ones a Polylogue delivery came from. Both use the local
//! recorded evidence, so a link is the same whether or not the session
//! it names has arrived.
//!
//! Shared rules are versioned by [`crate::content_ids::PART`]. Codex delivery
//! confirmation belongs to [`crate::codex::ROLLOUT_PART`].

use crate::origin::{Support, by_name, conversation_reference, conversation_session};
use polylogue_model::delivery::{HandedOver, handed_over};
use polylogue_model::{
    Author, Block, Link, LinkKind, Message, PromptKind, Reference, ReferenceReason, Role,
    SessionId, WrittenBy, is_uuid,
};

/// The words of a text that can hold a reference, without the punctuation
/// and markup around them.
pub fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_whitespace() || "`'\"()[]<>,;".contains(c))
        .map(|word| word.trim_matches('*').trim_end_matches(['.', ':']))
}

/// The session a word names in full: a session reference, a conversation
/// page of a supported web origin, or `origin:native` of an origin whose
/// sessions are read.
pub fn named(word: &str) -> Option<SessionId> {
    if word.starts_with("https://") {
        return conversation_reference(word);
    }
    let session = if word.starts_with("session:") {
        match Reference::parse(word).ok()? {
            Reference::Session(session) => session,
            _ => return None,
        }
    } else {
        // Most words of a text have no colon, and most of the rest no origin.
        let (origin, _) = word.split_once(':')?;
        by_name(origin)?;
        SessionId::parse(word).ok()?
    };
    by_name(session.origin().as_str())
        .is_some_and(|origin| origin.support == Support::Parsed)
        .then_some(session)
}

/// A mention in a message. Prose holds words like `codex:latest`, so a bare
/// `origin:native` counts only with a provider's full UUID; an ID written
/// with an ellipsis names no session.
fn mentioned(word: &str) -> Option<SessionId> {
    let session = if word.starts_with("https://") {
        conversation_session(word.split('#').next()?)
    } else {
        named(word)
    }
    .filter(|_| !word.contains('…'))?;
    let explicit = word.starts_with("session:") || word.starts_with("https://");
    (explicit || is_uuid(session.native().as_str())).then_some(session)
}

/// The reference links a message states. A delivered text states the one
/// relation its opening names; what else it holds was shown to the session,
/// not said in it.
pub(crate) fn links(message: &Message) -> Vec<Link> {
    let texts = message.blocks.iter().filter_map(|block| match block {
        Block::Text { text } => Some(text.as_str()),
        _ => None,
    });
    match (message.role, message.prompt_kind) {
        (_, Some(PromptKind::InjectedContext)) => {
            return texts
                .flat_map(|text| injected(&message.session, text))
                .collect();
        }
        (Role::User, None | Some(PromptKind::Prose | PromptKind::Model)) => {
            let opening = texts.clone().next().unwrap_or_default();
            // Codex can emit the prompt in a step before the completed item.
            // Never publish a link that a later mismatch would have to undo.
            if message.session.origin().as_str() == "codex"
                && crate::codex::names_delivery(opening)
                && !message.attrs.contains_key("delivery_id")
            {
                return Vec::new();
            }
            // Claude Code puts a line of its own over another process's message.
            let under_heading = opening
                .split_once('\n')
                .filter(|_| message.prompt_kind == Some(PromptKind::Model))
                .map(|(_, rest)| rest);
            if let Some(handed) = handed_over(opening).or(under_heading.and_then(handed_over)) {
                return delivered(&message.session, handed).into_iter().collect();
            }
        }
        _ => {}
    }
    if matches!(WrittenBy::of(message), WrittenBy::Harness | WrittenBy::Tool) {
        return Vec::new();
    }
    let mut sessions = Vec::new();
    // Polylogue marks every line of archived text it shows, so a pasted
    // reading does not mention what the passages in it mention.
    for word in texts
        .flat_map(str::lines)
        .filter(|line| !line.trim_start().starts_with('┃'))
        .flat_map(words)
    {
        if let Some(session) = mentioned(word)
            && session != message.session
            && !sessions.contains(&session)
        {
            sessions.push(session);
        }
    }
    sessions
        .into_iter()
        .map(|session| Link {
            reason: Some(ReferenceReason::Mention),
            branch_point: Some(message.id.clone()),
            ..Link::new(
                LinkKind::Reference,
                message.session.clone(),
                session,
                "a session named in the message's text",
            )
        })
        .collect()
}

/// The links of a text a harness put in `session`'s context. One such text
/// can hold several deliveries, each after an empty line.
pub(crate) fn injected(session: &SessionId, text: &str) -> Vec<Link> {
    std::iter::once(text)
        .chain(text.match_indices("\n\n").map(|(at, _)| &text[at + 2..]))
        .filter_map(handed_over)
        .filter_map(|handed| delivered(session, handed))
        .collect()
}

/// The link from the session a delivery came from to its recipient. A
/// message from a person or a rule has no session at its other end.
fn delivered(recipient: &SessionId, handed: HandedOver<'_>) -> Option<Link> {
    let (from, reason, evidence) = match handed {
        HandedOver::Message { author } => (
            match Author::parse(author).ok()? {
                Author::Agent(Some(session)) => session,
                _ => return None,
            },
            ReferenceReason::Send,
            "the author in the delivered message's header",
        ),
        HandedOver::Takeover { session } => (
            SessionId::parse(session).ok()?,
            ReferenceReason::Briefing,
            "the session in the delivered brief's title",
        ),
    };
    (from != *recipient && by_name(from.origin().as_str()).is_some()).then(|| Link {
        reason: Some(reason),
        ..Link::new(LinkKind::Reference, from, recipient.clone(), evidence)
    })
}

#[cfg(test)]
mod tests;
