use super::*;
use polylogue_model::{Document, DocumentId, DocumentPurpose, DocumentRow};
use serde_json::json;
use std::ops::ControlFlow;

pub(super) fn document(id: &str, body: &str, time: i64) -> Document {
    let mut doc = Document::new(
        DocumentId::parse(&format!("claude-ai:{id}")).unwrap(),
        DocumentPurpose::Context,
    );
    doc.blocks = vec![Block::Text { text: body.into() }];
    doc.title = Some(String::new());
    doc.source_time = Timestamp::from_unix_ms(time);
    doc.source_time_quality = polylogue_model::TimeQuality::Intrinsic;
    doc.source_time_precision = Some(polylogue_model::Precision::Instant);
    doc.metadata =
        json!({"source_kind":"project_document","supplied":false,"empty":"","opaque":null});
    doc
}

#[test]
fn document_block_visitors_seek_original_ordinals_and_stop_before_corrupt_bodies() {
    let w = test_archive();
    let mut original = document("lazy-blocks", "first", 1);
    original.blocks.extend([
        Block::Text {
            text: "second".into(),
        },
        Block::Text {
            text: "third".into(),
        },
    ]);
    w.store_reading(
        doc_batch("lazy-source", original.clone()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    index
        .execute("UPDATE document_block SET body=x'00' WHERE position=2", [])
        .unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader.select_document(&original.id).unwrap().unwrap();
    let mut first = Vec::new();
    selected
        .visit_blocks(crate::read::VisitFrom::At(0), |ordinal, block| {
            first.push((ordinal, block));
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(first, vec![(0, original.blocks[0].clone())]);
    let mut previous = Vec::new();
    selected
        .visit_blocks(
            Some(2).map_or(crate::read::VisitFrom::Last, crate::read::VisitFrom::Before),
            |ordinal, block| {
                previous.push((ordinal, block));
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(
        previous,
        vec![
            (1, original.blocks[1].clone()),
            (0, original.blocks[0].clone())
        ]
    );
    assert!(selected.document().is_err());
    drop(reader);
    index
        .execute("UPDATE document_block SET body=x'00' WHERE position=0", [])
        .unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader.select_document(&original.id).unwrap().unwrap();
    let mut middle = Vec::new();
    selected
        .visit_blocks(crate::read::VisitFrom::At(1), |ordinal, block| {
            middle.push((ordinal, block));
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(middle, vec![(1, original.blocks[1].clone())]);
    let mut reverse = Vec::new();
    selected
        .visit_blocks(
            Some(2).map_or(crate::read::VisitFrom::Last, crate::read::VisitFrom::Before),
            |ordinal, block| {
                reverse.push((ordinal, block));
                ControlFlow::Break(())
            },
        )
        .unwrap();
    assert_eq!(reverse, middle);
}

pub(super) fn doc_batch(input: &str, doc: Document) -> Batch {
    let mut batch = batch(input, Route::Capture, 0, Vec::new(), &[]);
    batch.input.format = "claude-ai".into();
    batch.parse[0].output.documents.push(DocumentRow {
        offset: 11,
        end: 83,
        document: doc,
    });
    batch.parse[0].counts = counts(1);
    batch
}

#[test]
fn a_joined_reset_releases_text_from_the_parse_it_replaces() {
    let w = test_archive();
    let original = document("project:morrow:doc:notes", "original", 1);
    let stored = w
        .store_reading(doc_batch("morrow", original.clone()), Some(&SOURCE_RECORD))
        .unwrap();

    let mut replacement = doc_batch(
        "morrow",
        document("project:morrow:doc:notes", "temporary", 2),
    );
    replacement = replacement.into_parsed(&stored);
    replacement.parse[0].parse_version = "synthetic=2".into();
    let mut empty = replacement.clone();
    empty.parse[0].output.documents.clear();
    empty.parse[0].counts = counts(0);
    empty.parse[0].parse_version = "synthetic=3".into();
    let replies = w
        .writer
        .store_group(
            [replacement, empty]
                .into_iter()
                .map(|batch| crate::fixture::changes::PreparedBatch::new(batch, Vec::new()))
                .collect(),
        )
        .unwrap();
    assert_eq!(replies.len(), 2);
    for reply in replies {
        reply.unwrap();
    }

    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(pool.reader().unwrap().document(&original.id).unwrap(), None);
    assert_eq!(
        crate::fixture::arrivals::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
}

#[test]
fn documents_keep_values_and_source_versions_without_chat_rows() {
    let w = test_archive();
    let original = document("project:a:doc:native", "Exact document λ🙂\nsecond line", 1);
    w.store_reading(doc_batch("a", original.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    w.store_reading(doc_batch("b", original.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.document(&original.id).unwrap(),
        Some(original.clone())
    );
    let selected = reader.select_document(&original.id).unwrap().unwrap();
    let sources = selected.sources().unwrap();
    assert_eq!(sources.len(), 2);
    assert!(
        sources
            .iter()
            .all(|s| s.start == 11 && s.end == 83 && !s.locations.is_empty())
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM session", &[])
            .unwrap()[0]["n"],
        0
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM message", &[])
            .unwrap()[0]["n"],
        0
    );
    drop(selected);
    drop(reader);
    drop(pool);
    let changed = document("project:a:doc:native", "Changed supplied text", 2);
    w.store_reading(doc_batch("c", changed.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.document(&original.id).unwrap(), Some(changed));
    let sources = reader
        .select_document(&original.id)
        .unwrap()
        .unwrap()
        .sources()
        .unwrap();
    assert_eq!(sources.iter().filter(|s| s.shown).count(), 1);
    assert_eq!(
        sources
            .iter()
            .map(|s| s.version.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        2
    );
}

#[test]
fn a_later_document_observation_without_a_sequence_does_not_lose_to_an_older_guarded_read() {
    for order in [[0, 1, 2, 3], [2, 1, 0, 3], [3, 2, 1, 0]] {
        let w = test_archive();
        let mut earlier = document("page_scope", "Earlier sequenced", 1);
        earlier.source_sequence = Some(12);
        let mut first_projection = document("page_scope", "First projection at the same time", 1);
        first_projection.source_revision = Some(13);
        let mut second_projection = document("page_scope", "Second projection at the same time", 1);
        second_projection.source_revision = Some(14);
        let mut later = document("page_scope", "Later observation without a sequence", 1);
        later.source_time = Timestamp::from_unix_ns(1_000_001);
        let versions = [earlier, first_projection, second_projection, later.clone()];
        for (index, version) in order.into_iter().enumerate() {
            w.store_reading(
                doc_batch(&format!("capture-{version}"), versions[version].clone()),
                Some(&SOURCE_RECORD),
            )
            .unwrap();
            if index == 2 && order[3] == 3 {
                assert!(w.writer.flush().unwrap().errors.is_empty());
                let pool = ReadPool::open(&w.archive).unwrap();
                assert_eq!(
                    pool.reader().unwrap().document(&later.id).unwrap(),
                    Some(versions[2].clone())
                );
            }
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(reader.document(&later.id).unwrap(), Some(later.clone()));
        let sources = reader
            .select_document(&later.id)
            .unwrap()
            .unwrap()
            .sources()
            .unwrap();
        assert_eq!(sources.len(), 4);
        assert_eq!(
            sources.iter().find(|source| source.shown).unwrap().input,
            "capture-3"
        );
    }
}

#[test]
fn documents_are_searched_by_their_own_content() {
    let w = test_archive();
    for (input, id, body, time) in [
        (
            "one",
            "project:a:doc:words",
            "the supplied words of a document",
            1,
        ),
        ("two", "project:a:doc:other", "an unrelated body", 2),
    ] {
        w.store_reading(
            doc_batch(input, document(id, body, time)),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    }
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut options = crate::fixture::options::query_options(
        "2026-10-29T12:00:00Z",
        "Etc/UTC",
        0,
        &["claude-ai"],
    );
    options.page_size = None;
    options.fields = vec!["id".into()];
    let ids = |text: &str| -> Vec<String> {
        let program = crate::query::compile(text, &options).unwrap();
        reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        ids("documents where purpose:context \"supplied words\""),
        ["claude-ai:project:a:doc:words"]
    );
    assert_eq!(
        ids("documents where purpose:context unrelated"),
        ["claude-ai:project:a:doc:other"]
    );
    assert_eq!(
        ids("documents where purpose:memory \"supplied words\""),
        Vec::<String>::new()
    );
}

#[test]
fn equal_text_with_distinct_document_ids_keeps_both_records_and_shared_text() {
    let w = test_archive();
    let a = document("project:a:doc:a", "Shared supplied text", 0);
    let b = document("project:a:doc:b", "Shared supplied text", 0);
    w.store_reading(doc_batch("one", a.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    w.store_reading(doc_batch("two", b.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.document(&a.id).unwrap(), Some(a));
    assert_eq!(reader.document(&b.id).unwrap(), Some(b));
    let rows = reader
        .query(
            "SELECT count(*) AS documents,count(DISTINCT text_id) AS texts FROM document_block",
            &[],
        )
        .unwrap();
    assert_eq!(rows[0]["documents"], 2);
    assert_eq!(rows[0]["texts"], 1);
}

#[test]
fn document_hash_uses_sorted_json_and_does_not_change_message_hash_domain() {
    let mut a = document("project:a:doc:a", "Source text", 0);
    let mut first = serde_json::Map::new();
    first.insert("z".into(), json!({"b":2,"a":1}));
    first.insert("a".into(), json!([{"z":false,"a":null}]));
    let mut second = serde_json::Map::new();
    second.insert("a".into(), json!([{"a":null,"z":false}]));
    second.insert("z".into(), json!({"a":1,"b":2}));
    a.metadata = Json::Object(first);
    let mut b = a.clone();
    b.metadata = Json::Object(second);
    let pa = PreparedDocument::new(&a).unwrap();
    let pb = PreparedDocument::new(&b).unwrap();
    assert_eq!(pa.hash, pb.hash);
    let message = text_message(
        "same",
        "session",
        Role::Assistant,
        "Source text",
        Some("end_turn"),
    );
    let prepared = PreparedMessage::new(
        &mut message.clone(),
        &[],
        &mut crate::content::Packer::default(),
    )
    .unwrap();
    let mut archive_conn = serde_json::to_value(&message).unwrap();
    archive_conn.sort_all_objects();
    assert_eq!(
        prepared.hash,
        *blake3::hash(&serde_json::to_vec(&archive_conn).unwrap()).as_bytes()
    );
}

#[test]
fn a_started_document_read_keeps_one_generation_after_rewrite_and_pool_close() {
    use std::ops::ControlFlow;
    let w = test_archive();
    let mut original = document("native", "old first block", 1);
    original.blocks.push(Block::Text {
        text: "old second block".into(),
    });
    w.store_reading(doc_batch("a", original.clone()), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader.select_document(&original.id).unwrap().unwrap();
    pool.close();
    let mut blocks = Vec::new();
    selected
        .visit_blocks(crate::read::VisitFrom::First, |_, block| {
            blocks.push(block);
            if blocks.len() == 1 {
                let mut changed = original.clone();
                changed.source_time = Timestamp::from_unix_ms(2);
                changed.blocks = vec![Block::Text {
                    text: "new generation".into(),
                }];
                w.store_reading(doc_batch("b", changed), Some(&SOURCE_RECORD))
                    .unwrap();
                assert!(w.writer.flush().unwrap().errors.is_empty());
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(blocks, original.blocks);
    assert_eq!(selected.document().unwrap(), original);
    drop(selected);
    drop(reader);
    let fresh = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        fresh
            .reader()
            .unwrap()
            .document(&original.id)
            .unwrap()
            .unwrap()
            .blocks,
        [Block::Text {
            text: "new generation".into()
        }]
    );
}

#[test]
fn shared_message_document_text_keeps_vectors_after_both_sources_disappear() {
    let w = test_archive();
    let body = "Shared message and document text λ🙂";
    let message = text_message("m", "s", Role::User, body, None);
    w.store_reading(
        batch(
            "message-input",
            Route::Capture,
            0,
            vec![MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: 0,
                end: 90,
                message,
                attributes: Default::default(),
            }],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let doc = document("kept", body, 1);
    w.store_reading(
        doc_batch("document-input", doc.clone()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let hash: Vec<u8> = index
        .query_row(
            "SELECT t.hash FROM document_block b JOIN text t ON t.id=b.text_id",
            [],
            |r| r.get(0),
        )
        .unwrap();
    drop(index);
    let vectors = rusqlite::Connection::open(w.archive.paths.vectors_db()).unwrap();
    vectors.execute("INSERT INTO vector(text_hash,embedding_key,chunk,chunk_chars,dims,vector,embedded_at) VALUES (?1,'synthetic/model/1/document/unit',0,4000,1,?2,1)",rusqlite::params![hash,1.25f32.to_le_bytes().to_vec()]).unwrap();
    drop(vectors);
    for input in ["message-input", "document-input"] {
        let mut gone = batch(input, Route::Capture, 0, vec![], &[]);
        gone.change = Change::Disappeared;
        gone.parse.clear();
        w.writer
            .archive()
            .commit_batches(vec![PreparedBatch::new(gone, vec![])])
            .unwrap()
            .outcome
            .pop()
            .unwrap()
            .unwrap();
    }
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let vectors = rusqlite::Connection::open(w.archive.paths.vectors_db()).unwrap();
    assert_eq!(
        vectors
            .query_row("SELECT count(*) FROM vector", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        1
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(pool.reader().unwrap().document(&doc.id).unwrap(), Some(doc));
}

#[test]
fn a_same_chain_document_cannot_override_a_newer_source_time() {
    let w = test_archive();
    let stored = w
        .store_reading(
            doc_batch("a", document("ordered", "newer source", 2000)),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let mut older = doc_batch("a", document("ordered", "older source", 1000));
    older = older.into_parsed(&stored);
    older.parse[0].reset = false;
    // Planned from before the newer source was parsed: refused, and the
    // newer document stays.
    assert!(matches!(
        w.store_reading(older, None),
        Err(crate::StoreError::StalePart { .. })
    ));
    let reads = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .document(&DocumentId::parse("claude-ai:ordered").unwrap())
            .unwrap()
            .unwrap()
            .blocks,
        [Block::Text {
            text: "newer source".into()
        }]
    );
}

#[test]
fn a_later_record_of_the_same_chain_can_supply_a_newer_document_time() {
    let w = test_archive();
    let stored = w
        .store_reading(
            doc_batch("a", document("ordered", "older", 1000)),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let mut newer = doc_batch("a", document("ordered", "newer", 2000));
    newer.change = Change::Appended {
        from: stored.length,
    };
    newer.length = stored.length + SOURCE_RECORD.len() as u64;
    newer.parse[0].reset = false;
    newer.parse[0].start = stored.length;
    newer.parse[0].parsed_upto = newer.length;
    newer.parse[0].output.documents[0].offset = 120;
    newer.parse[0].output.documents[0].end = 130;
    w.store_reading(newer, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let reads = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .document(&DocumentId::parse("claude-ai:ordered").unwrap())
            .unwrap()
            .unwrap()
            .blocks,
        [Block::Text {
            text: "newer".into()
        }]
    );
}

/// The search worker can hold a prepared batch while ordinary summaries
/// and more parsed rows commit. An explicit finish takes the already
/// committed range, publishes its change, and leaves later text to catch-up.
#[test]
fn search_completion_leaves_later_rows_to_upkeep() {
    use crate::fault::{self, Action};

    let w = test_archive();
    fault::clear();
    let _release = crate::fault::ReleaseOnDrop;
    fault::arm("search.before_apply", "background", Action::Hold, 0, 1);
    let write = |name, text| {
        w.store_reading(
            doc_batch(name, document(name, text, 1)),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    };
    write("project:a:doc:first", "walrus tusk");
    assert!(fault::wait_held_within(std::time::Duration::from_secs(30)));
    // Each full-text file has its own search thread; the others' ordinary
    // catch-up is kept from running too, so only a finish request writes
    // entries from here on.
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);

    w.store_reading(
        batch(
            "recent",
            Route::Live,
            0,
            vec![row(
                0,
                text_message("m", "recent", Role::User, "recent title", None),
            )],
            &["recent"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    // The summary worker runs after the commit while search is held; `derive`
    // would wait for search too, so this waits for the summaries alone.
    let started = std::time::Instant::now();
    while w.writer.summaries_pending().unwrap() > 0 {
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "the summary worker did not finish while search was held"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.status().unwrap().sessions, 1);
    assert!(reader.status().unwrap().search_pending > 0);
    drop(reader);

    let (reply, finished) = sync_channel(1);
    w.writer
        .sender()
        .index
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    // This follows the writer taking the boundary while search remains held.
    w.writer.flush_rows().unwrap();
    assert!(matches!(finished.try_recv(), Err(TryRecvError::Empty)));
    write("project:a:doc:later", "porpoise fin");
    let commits = w.writer.completion_commits();
    fault::release();
    finished
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap()
        .unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(search_matches(&reader, "walrus"), 1);
    assert_eq!(search_matches(&reader, "recent"), 1);
    assert_eq!(search_matches(&reader, "porpoise"), 0);
    assert!(reader.status().unwrap().search_pending > 0);
    assert!(commits.try_recv().is_ok_and(|change| change.content));
    drop(reader);

    // Each file's thread walks its own part of the queue: each fails.
    fault::arm(
        "search.read_queue",
        "finish",
        Action::Fail,
        0,
        crate::search::files::FILES as u32 + 1,
    );
    assert!(w.writer.finish_search().is_err());
    assert!(pool.reader().unwrap().status().unwrap().search_pending > 0);

    assert!(w.writer.flush().unwrap().errors.is_empty());
    let reader = pool.reader().unwrap();
    assert_eq!(search_matches(&reader, "porpoise"), 1);
    assert_eq!(reader.status().unwrap().search_pending, 0);
    fault::clear();
}

fn search_matches(reader: &crate::Reader<'_>, word: &str) -> u64 {
    let terms = crate::search::matching_rows(crate::search::SnippetIndex::Prose, "?1");
    reader
        .conn()
        .unwrap()
        .query_row(&format!("SELECT count(*) FROM ({terms})"), [word], |row| {
            row.get::<_, u64>(0)
        })
        .unwrap()
}

/// If search stops after the FTS commit and before retiring pending work,
/// the same generation has work to resume when opened again.
#[test]
fn stopped_search_completion_replays_the_pending_entry_on_reopen() {
    use crate::fault::{self, Action};

    let mut w = test_archive();
    fault::clear();
    let _release = crate::fault::ReleaseOnDrop;
    fault::arm("search.read_queue", "background", Action::Fail, 0, 30);
    w.store_reading(
        doc_batch("resumable", document("resumable", "dolphin", 1)),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush_rows().unwrap();
    fault::arm("search.before_queue", "", Action::Fail, 0, 1);
    assert!(w.writer.finish_search().is_err());

    let (reply, finished) = sync_channel(1);
    fault::arm("search.before_apply", "finish", Action::Hold, 0, 1);
    w.writer
        .sender()
        .index
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    assert!(fault::wait_held_within(std::time::Duration::from_secs(30)));
    w.archive.stop().cancel();
    fault::release();
    assert!(matches!(
        finished
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap(),
        Err(StoreError::Stopped)
    ));

    let root = w.archive.root.clone();
    w.writer.stop();
    let (writer, archive, _lock, _dir) = w.into_parts();
    drop(writer);
    drop(archive);
    drop(_lock);
    fault::clear();
    let (archive, _lock) = Archive::open_or_create(&root).unwrap();
    let pool = ReadPool::open(&archive).unwrap();
    assert_eq!(pool.reader().unwrap().status().unwrap().search_pending, 1);

    let writer = Writer::start(&archive).unwrap();
    writer.finish_search().unwrap();
    assert_eq!(pool.reader().unwrap().status().unwrap().search_pending, 0);
}

/// A later commit may remove text after a completion request prepared it.
/// The earlier request can finish without restoring the superseded match or
/// waiting for unrelated text that arrived in the later transaction.
#[test]
fn search_completion_does_not_resurrect_a_superseded_entry() {
    for pause in ["search.read_queue", "search.before_apply"] {
        superseded_search_entry(pause);
    }
}

fn superseded_search_entry(pause: &str) {
    use crate::fault::{self, Action};

    let w = test_archive();
    fault::clear();
    let _release = crate::fault::ReleaseOnDrop;
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    let stored = w
        .store_reading(
            doc_batch("changing", document("changing", "walrus", 1)),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    w.writer.flush_rows().unwrap();

    let (reply, finished) = sync_channel(1);
    // Every file thread is held at its first step of the finish walk, so
    // none writes an entry before the later write supersedes it.
    fault::arm(
        pause,
        "finish",
        Action::Hold,
        0,
        crate::search::files::FILES as u32 + 1,
    );
    w.writer
        .sender()
        .index
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    assert!(fault::wait_held_within(std::time::Duration::from_secs(30)));

    let mut newer = doc_batch("changing", document("changing", "porpoise", 2));
    newer.change = Change::Appended {
        from: stored.length,
    };
    newer.length = stored.length + SOURCE_RECORD.len() as u64;
    newer.parse[0].reset = false;
    newer.parse[0].start = stored.length;
    newer.parse[0].parsed_upto = newer.length;
    newer.parse[0].output.documents[0].offset = 120;
    newer.parse[0].output.documents[0].end = 130;
    w.store_reading(newer, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush_rows().unwrap();

    fault::release();
    finished
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap()
        .unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(search_matches(&reader, "walrus"), 0);
    // A request that had not read the document yet writes it as it now is.
    let late = pause == "search.read_queue";
    assert_eq!(search_matches(&reader, "porpoise"), u64::from(late));
    assert_eq!(reader.status().unwrap().search_pending > 0, !late);
    drop(reader);

    w.writer.finish_search().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(search_matches(&reader, "walrus"), 0);
    assert_eq!(search_matches(&reader, "porpoise"), 1);
    assert_eq!(reader.status().unwrap().search_pending, 0);
    fault::clear();
}

#[test]
fn a_thinking_summary_standing_alone_reads_back_as_a_summary() {
    let w = test_archive();
    let mut original = document("summary-only", "first", 1);
    original.blocks.push(Block::Thinking {
        text: None,
        summary: Some("a summary of withheld reasoning".into()),
        signature: None,
        redacted: true,
    });
    w.store_reading(
        doc_batch("summary-source", original.clone()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.document(&original.id).unwrap(), Some(original));
}

#[test]
fn document_locations_preserve_non_utf8_bytes() {
    let w = test_archive();
    let original = document("project:a:doc:native", "body", 1);
    let mut batch = doc_batch("a", original.clone());
    let seen = batch.observation.as_mut().unwrap();
    seen.path_bytes = b"/p/\xff".to_vec();
    seen.path = "/p/�".into();
    w.store_reading(batch, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader.select_document(&original.id).unwrap().unwrap();
    let location = &selected.sources().unwrap()[0].locations[0];
    assert_eq!(location["path_hex"], "2f702fff");
    assert!(location["path"].is_null());
}
