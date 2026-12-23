use super::*;
use polylogue_model::{
    Author,
    authorship::{Authorship, Channel},
};

fn operator() -> Authorship {
    Authorship {
        author: Author::Operator,
        via: Channel::Cli,
    }
}

fn request(conversation: Option<&str>, submit: bool) -> ChatRequest {
    ChatRequest {
        provider: "chatgpt".into(),
        conversation: conversation.map(str::to_owned),
        project: None,
        text: "summarize this".into(),
        model: Some("X".into()),
        effort: None,
        submit,
    }
}

fn turn(
    request: ChatRequest,
    files: Vec<ChatAttachment>,
    author: &Authorship,
) -> Result<ChatTurn, ChatActionRefusal> {
    new_turn(request, files, author).map(|delivery| *delivery.chat.unwrap())
}

#[test]
fn a_request_is_checked_and_held_by_its_destination_and_author() {
    let draft = turn(request(None, false), vec![], &operator()).unwrap();
    assert!(!draft.submit && !draft.needs_approval);
    let reply = new_turn(request(Some("c1"), true), vec![], &operator()).unwrap();
    assert_eq!(reply.recipient_id.as_deref(), Some("chatgpt:c1"));
    assert_eq!(reply.text, "summarize this");
    let reply = reply.chat.unwrap();
    assert!(reply.needs_approval && reply.submit);
    let started = turn(request(None, true), vec![], &operator()).unwrap();
    assert!(!started.needs_approval);
    let agent = Authorship {
        author: Author::Agent(None),
        via: Channel::Cli,
    };
    let agent = turn(request(None, true), vec![], &agent).unwrap();
    assert!(agent.needs_approval && agent.submit);

    let mut other = request(None, false);
    other.provider = "grok".into();
    assert_eq!(
        turn(other, vec![], &operator()).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::UnsupportedProvider)
    );
    // The page keeps its selected model, but an effort is chosen in the
    // model's menu.
    let mut unnamed = request(None, false);
    unnamed.model = None;
    assert!(turn(unnamed.clone(), vec![], &operator()).is_ok());
    unnamed.effort = Some("Standard".into());
    assert_eq!(
        turn(unnamed, vec![], &operator()).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::ModelRequired)
    );

    let file = ChatAttachment {
        blob: polylogue_model::BlobHash::of(b"bytes"),
        name: "../escape".into(),
        media_type: "text/plain".into(),
        size: 5,
    };
    assert_eq!(
        turn(request(None, false), vec![file], &operator()).unwrap_err(),
        ChatActionRefusal(polylogue_model::Code::AttachmentNameNotABasename)
    );
}
