//! What an archive shows, as values two archives are compared by.
use crate::ClaudeHome;
use polylogue_model::{
    SessionId,
    bundle::{
        ImportedEventIdentity, InputEventRecord, LinkRecord, MessageRecord, Record, SessionRecord,
        StatedSource,
    },
};
use polylogue_store::{
    Reader, Result, StoreError,
    read::{MessageParse, MessagePosition},
};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

/// Compare complete sessions, messages, events and links in reading order.
/// Source observations and sidecars are outside this fixture's comparison;
/// local commits and event coordinates use deterministic synthetic values.
pub fn session_bundle(reader: &Reader<'_>, id: &SessionId) -> Result<Vec<Record>> {
    let session = reader
        .session(id)?
        .ok_or_else(|| StoreError::NotFound(id.to_string()))?;
    let mut records = vec![Record::Session(SessionRecord {
        reference: format!("session:{id}"),
        commit: 0,
        copy_sources: Vec::new(),
        session,
    })];
    let selected = reader.select_messages(id, false)?;
    selected.require_complete()?;
    let mut order = 0;
    selected.visit_with_sources(
        MessagePosition::default(),
        |message, MessageParse { blocks, .. }| {
            records.push(Record::Message(Box::new(MessageRecord {
                reference: polylogue_model::Reference::Message(message.id.clone()).to_string(),
                commit: 0,
                owner: id.clone(),
                order,
                source_version: blocks.source_version,
                block_count: blocks.block_count,
                block_ordinals: blocks.block_ordinals,
                injections: Vec::new(),
                bindings: Vec::new(),
                copied_for: Vec::new(),
                message,
            })));
            order += 1;
            ControlFlow::Continue(())
        },
    )?;
    for (ordinal, event) in reader.events(id)?.into_iter().enumerate() {
        let identity = format!("fixture:{id}:{ordinal}");
        records.push(Record::Event(InputEventRecord {
            reference: format!("event:{identity}"),
            commit: 0,
            identity: ImportedEventIdentity {
                id: identity,
                sources: vec![StatedSource {
                    input: "fixture".into(),
                    source: "fixture".into(),
                    source_chain: 1,
                    source_start: None,
                    source_end: None,
                }],
            },
            event,
        }));
    }
    reader.visit_links(id, 0, |(link, recorded_copy)| {
        records.push(Record::Link(LinkRecord {
            reference: LinkRecord::reference(&link),
            commit: 0,
            link,
            recorded_copy,
        }));
        ControlFlow::Continue(())
    })?;
    Ok(records)
}

/// Built or kept current, the index names only rows it holds.
pub fn assert_references_hold(reader: &Reader<'_>) {
    assert_eq!(
        reader
            .query(
                "SELECT \"table\", rowid, parent FROM pragma_foreign_key_check",
                &[]
            )
            .unwrap(),
        Vec::<serde_json::Value>::new()
    );
}

/// Everything a reader sees for every session, in session order.
pub fn every_session(home: &ClaudeHome) -> Vec<Vec<Record>> {
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    assert_references_hold(&reader);
    polylogue_store::fixture::assert_figures(&polylogue_store::paths::HomePaths::of(&home.root));
    let ids = reader
        .query("SELECT id FROM session ORDER BY id", &[])
        .unwrap();
    ids.iter()
        .map(|row| {
            let id = SessionId::parse(row["id"].as_str().unwrap()).unwrap();
            session_bundle(&reader, &id).unwrap()
        })
        .collect()
}

/// What the search indexes hold, by content rather than row id: their
/// entries, and each term's entry and occurrence counts. A first build
/// writes them after it composes and a live pass through the search queue;
/// both must give the same index.
pub fn search_index(home: &ClaudeHome) -> Vec<(String, Vec<String>)> {
    [
        "search prose",
        "search prose terms",
        "search output_fts",
        "search output_fts terms",
    ]
    .map(|name| {
        let rows = polylogue_store::index_rows::rows(&home.index_db(), name).unwrap();
        (name.to_owned(), rows)
    })
    .into()
}

/// The rows only one of two indexes holds, as text; empty when both hold
/// the same ([`polylogue_store::index_rows`]).
pub fn index_differences(first: &Path, second: &Path) -> String {
    polylogue_store::index_rows::compare(first, second, 5)
        .expect("compare the indexes")
        .differences
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// Moves the index of a closed archive aside with its full-text files, to
/// compare the one built next with it.
pub fn set_index_aside(home: &ClaudeHome) -> PathBuf {
    let index = home.index_db();
    let aside = home.dir.path().join("index-aside");
    std::fs::rename(index.parent().expect("a directory"), &aside).expect("keep the index");
    aside.join(index.file_name().expect("a file name"))
}
