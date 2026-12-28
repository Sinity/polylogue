use super::*;
use crate::fixture::writer::{WriterArchive, event, link, message_in};
use polylogue_model::{Block, LinkKind, PromptKind, Role, Session, SessionId, SessionKind};

/// A message of `session` (a full ID) holding `text`, written by `by`
/// (`human`, `model` or `harness`).
fn said(session: &str, id: &str, text: &str, by: &str) -> polylogue_model::Message {
    let role = if by == "model" {
        Role::Assistant
    } else {
        Role::User
    };
    let mut message = message_in(
        session,
        id,
        role,
        1_000,
        vec![Block::Text { text: text.into() }],
    );
    if by == "harness" {
        message.prompt_kind = Some(PromptKind::Harness);
    }
    message
}

#[test]
fn batched_hits_keep_priority_scope_and_cyclic_ancestry() {
    let mut fixture = WriterArchive::new();
    let session = |id: &str, kind| Session::new(SessionId::parse(id).unwrap(), kind);
    let (root, leaf, empty) = (
        "claude-code:snippet-root",
        "claude-code:snippet-leaf",
        "claude-code:snippet-empty",
    );
    fixture.write_session(
        session(root, SessionKind::Main),
        vec![
            said(root, "claude-code:cedar", "cedar", "human"),
            said(root, "claude-code:harness", "cedar", "harness"),
        ],
    );
    // The leaf's source marks `needle` as its active leaf, which leaves
    // `inactive` off the active path. The leaf also names the root as its
    // own spawner: a cycle in the spawn links.
    fixture.links = vec![
        link(LinkKind::Spawn, root, leaf),
        link(LinkKind::Spawn, leaf, root),
    ];
    fixture.events = vec![event(
        leaf,
        "active_leaf",
        2_000,
        Some("claude-code:needle"),
    )];
    fixture.write_session(
        session(leaf, SessionKind::Subagent),
        vec![
            said(leaf, "claude-code:needle", "needle", "model"),
            said(leaf, "claude-code:inactive", "cedar", "human"),
        ],
    );
    // A session whose only message holds neither word.
    fixture.write_session(
        session(empty, SessionKind::Main),
        vec![said(empty, "claude-code:empty-m", "unrelated", "human")],
    );
    let (root, empty) = (fixture.session_pk(root), fixture.session_pk(empty));
    let [cedar, needle, inactive, harness] = [
        "claude-code:cedar",
        "claude-code:needle",
        "claude-code:inactive",
        "claude-code:harness",
    ]
    .map(|id| fixture.message_pk(id));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let terms = [
        [polylogue_query::search::SnippetTerms::Word {
            text: "cedar".into(),
            index: SnippetIndex::Prose,
        }],
        [polylogue_query::search::SnippetTerms::Word {
            text: "needle".into(),
            index: SnippetIndex::Prose,
        }],
    ];
    let queries = [
        SnippetQuery {
            index: SnippetIndex::Prose,
            terms: &terms[0],
        },
        SnippetQuery {
            index: SnippetIndex::Prose,
            terms: &terms[1],
        },
    ];
    let scopes = [
        HitScope::Session(root),
        HitScope::Message(needle),
        HitScope::Session(empty),
        HitScope::Message(inactive),
        HitScope::Message(harness),
        HitScope::Session(root),
        HitScope::Message(cedar),
    ];
    let snippets = reader.snippets(&queries, &scopes).unwrap();
    let chosen = snippets
        .iter()
        .map(|hit| hit.as_ref().map(|hit| hit.message.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        chosen,
        [
            Some("claude-code:cedar"),
            Some("claude-code:needle"),
            None,
            Some("claude-code:inactive"),
            None,
            Some("claude-code:cedar"),
            Some("claude-code:cedar")
        ]
    );
    assert_eq!(snippets[0], snippets[5]);
    assert!(reader.snippets(&queries, &[]).unwrap().is_empty());
    assert_eq!(
        reader.snippets(&[], &scopes).unwrap(),
        vec![None; scopes.len()]
    );
}

#[test]
fn a_large_scope_uses_index_hits_and_preserves_unicode_prefixes_and_nested_index_terms() {
    use polylogue_query::search::SnippetTerms;
    let mut fixture = WriterArchive::new();
    let id = "claude-code:large-snippet";
    let mut messages: Vec<_> = (0..300)
        .map(|i| {
            said(
                id,
                &format!("claude-code:filler-{i}"),
                "ordinary filler",
                "human",
            )
        })
        .collect();
    messages.push(said(
        id,
        "claude-code:unicode-hit",
        "needle Łódźharbor",
        "human",
    ));
    fixture.write_session(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        messages,
    );
    let session = fixture.session_pk(id);
    let terms = [SnippetTerms::All(
        vec![
            SnippetTerms::Word {
                text: "needle".into(),
                index: SnippetIndex::Prose,
            },
            SnippetTerms::Word {
                text: "lodz*".into(),
                index: SnippetIndex::Prose,
            },
            SnippetTerms::Any(
                vec![SnippetTerms::Word {
                    text: "not-in-this-index".into(),
                    index: SnippetIndex::Output,
                }]
                .into(),
            ),
        ]
        .into(),
    )];
    let queries = [SnippetQuery {
        index: SnippetIndex::Prose,
        terms: &terms,
    }];
    for analyzed in [false, true] {
        let write = crate::archive::open_write(&fixture.archive.index_db(), 1024).unwrap();
        if analyzed {
            write.execute_batch("ANALYZE").unwrap();
        }
        drop(write);
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let result = reader
            .snippets(
                &queries,
                &[HitScope::Session(session), HitScope::Session(session)],
            )
            .unwrap();
        assert_eq!(result[0], result[1]);
        let hit = result[0].as_ref().unwrap();
        assert_eq!(hit.message, "claude-code:unicode-hit");
        assert_eq!(hit.text, "needle Łódźharbor");
        assert_eq!(
            hit.marks
                .iter()
                .map(|&(a, b)| hit.text.chars().skip(a).take(b - a).collect::<String>())
                .collect::<Vec<_>>(),
            ["needle", "Łódźharbor"]
        );
    }
}
