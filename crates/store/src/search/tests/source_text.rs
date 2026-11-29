use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, PromptKind, Role, Session, SessionId, SessionKind};

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

/// A message of `session` (a full ID) holding `text`.
fn said(session: &str, id: &str, role: Role, text: &str) -> polylogue_model::Message {
    message_in(
        session,
        id,
        role,
        1_000,
        vec![Block::Text { text: text.into() }],
    )
}

#[test]
fn chosen_hit_batches_preserve_source_text_and_ignore_unselected_corruption() {
    let mut fixture = WriterArchive::new();
    let mut header = said(
        "claude-code:snippets",
        "claude-code:snippets/header",
        Role::Assistant,
        "-----BEGIN PRIVATE KEY-----private prefix",
    );
    header.prompt_kind = Some(PromptKind::Harness);
    fixture.write_session(
        session("claude-code:snippets"),
        vec![
            header,
            said(
                "claude-code:snippets",
                "claude-code:snippets/hit",
                Role::User,
                "one two three four five six seven eight nine ten eleven twelve thirteen fourteen needleprivate -----END PRIVATE KEY----- visible",
            ),
            said(
                "claude-code:snippets",
                "claude-code:snippets/late",
                Role::Assistant,
                "later unrelated body",
            ),
        ],
    );
    fixture.write_session(
        session("claude-code:unrelated"),
        vec![said(
            "claude-code:unrelated",
            "claude-code:unrelated/body",
            Role::User,
            "unselected unrelated body",
        )],
    );
    let session = fixture.session_pk("claude-code:snippets");
    let [header, message, late, unrelated] = [
        "claude-code:snippets/header",
        "claude-code:snippets/hit",
        "claude-code:snippets/late",
        "claude-code:unrelated/body",
    ]
    .map(|id| fixture.message_pk(id));
    let write =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(&write, "block", "message_pk IN (?1,?2)", [late, unrelated])
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let scopes = [
        HitScope::Message(message),
        HitScope::Message(message),
        HitScope::Session(session),
    ];
    let terms = [polylogue_query::search::SnippetTerms::Word {
        text: "needleprivate".into(),
        index: SnippetIndex::Prose,
    }];
    let queries = [SnippetQuery {
        index: SnippetIndex::Prose,
        terms: &terms,
    }];
    let snippets = reader.snippets(&queries, &scopes).unwrap();
    assert_eq!(snippets.len(), 3);
    let first = snippets[0].as_ref().unwrap();
    assert_eq!(
        first.text,
        "…eleven twelve thirteen fourteen needleprivate -----END PRIVATE KEY----- visible"
    );
    assert_eq!(first.marks, vec![(33, 46)]);
    assert_eq!(first.session, "claude-code:snippets");
    assert_eq!(first.message, "claude-code:snippets/hit");
    assert!(
        snippets
            .iter()
            .all(|snippet| snippet.as_ref() == Some(first))
    );

    // Unselected earlier rows do not affect a snippet; the original reader
    // also keeps its consistent selected source snapshot.
    let header_text: i64 = write
        .query_row(
            "SELECT text_id FROM block WHERE message_pk=?1 LIMIT 1",
            [header],
            |r| r.get(0),
        )
        .unwrap();
    crate::text_rows::tests::replace_text(&write, header_text, "ordinary header");
    let fresh = pool.reader().unwrap();
    let changed = fresh.snippets(&queries, &scopes).unwrap();
    assert_eq!(changed, snippets);
    drop(fresh);
    assert_eq!(reader.snippets(&queries, &scopes).unwrap(), snippets);
    crate::content::poison_bodies(&write, "block", "message_pk=?1", [header]).unwrap();
    let fresh = pool.reader().unwrap();
    assert_eq!(fresh.snippets(&queries, &scopes).unwrap(), snippets);
    drop(fresh);
    crate::content::poison_bodies(&write, "block", "message_pk=?1", [message]).unwrap();
    let fresh = pool.reader().unwrap();
    assert!(
        fresh.snippets(&queries, &scopes).is_err(),
        "corruption in the selected hit must refuse the read"
    );
    assert_eq!(reader.snippets(&queries, &scopes).unwrap(), snippets);
}

#[test]
fn credential_shaped_hits_keep_their_text_even_after_an_open_key_header() {
    let mut fixture = WriterArchive::new();
    let text = |id: &str, text: &str| said("claude-code:alone", id, Role::User, text);
    fixture.write_session(
        session("claude-code:alone"),
        vec![
            text(
                "claude-code:alone/1",
                "wombat token AKIAIOSFODNN7EXAMPLE here",
            ),
            text("claude-code:alone/2", "-----BEGIN PRIVATE KEY-----open"),
            text("claude-code:alone/3", "wombat keybody continues"),
        ],
    );
    let first = fixture.message_pk("claude-code:alone/1");
    let after = fixture.message_pk("claude-code:alone/3");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let terms = [polylogue_query::search::SnippetTerms::Word {
        text: "wombat".into(),
        index: SnippetIndex::Prose,
    }];
    let queries = [SnippetQuery {
        index: SnippetIndex::Prose,
        terms: &terms,
    }];
    let snippets = reader
        .snippets(
            &queries,
            &[HitScope::Message(first), HitScope::Message(after)],
        )
        .unwrap();
    let first = snippets[0].as_ref().unwrap();
    assert_eq!(first.text, "wombat token AKIAIOSFODNN7EXAMPLE here");
    let after = snippets[1].as_ref().unwrap();
    assert_eq!(after.text, "wombat keybody continues");
}
