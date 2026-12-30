use super::*;

/// Refusing a source row leaves synced bytes catalogued before the pass
/// answers. A later pass can still capture the original file.
#[test]
fn refused_watched_capture_keeps_its_blob_and_commits_no_source_rows() {
    for image in [false, true] {
        let home = ClaudeHome::new();
        let path = home.file("pool-stored.jsonl");
        let decoded = vec![b'A'; 64 << 10];
        let bytes = if image {
            let encoded = "QUFB".repeat(decoded.len() / 3 + 1);
            format!(
                "{}\n",
                serde_json::json!({"type":"user","uuid":"pool-image","sessionId":"pool-stored","message":{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":encoded}}]}})
            )
        } else {
            claude_user("pool-user", "pool-stored", &"x".repeat(decoded.len()))
        };
        std::fs::write(&path, &bytes).unwrap();
        let raw = hashed_blobs::Hash::of(bytes.as_bytes());
        let (mut engine, _lock) = engine(&home, 1 << 20);
        let input = engine.capture.location_id(&path);
        let conn = rusqlite::Connection::open(home.root.join("archive/inputs.db")).unwrap();
        conn.execute_batch(&format!("CREATE TRIGGER reject_pool BEFORE INSERT ON input WHEN NEW.id='{input}' BEGIN SELECT RAISE(ABORT,'synthetic pool first write rejection'); END;")).unwrap();
        let pass = engine.run_until_idle().unwrap();
        assert!(!pass.errors.is_empty());
        assert_catalogued(&engine, &raw, true);
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.extent"), 0);
        conn.execute_batch("DROP TRIGGER reject_pool").unwrap();
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        assert_catalogued(&engine, &raw, true);
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 1);
    }
}

fn image_record(id: &str, session: &str, marker: &str, base64: &str) -> String {
    format!(
        "{}\n",
        serde_json::json!({"type":"user","uuid":id,"sessionId":session,"message":{"role":"user","content":[{"type":"text","text":marker},{"type":"image","source":{"type":"base64","media_type":"image/png","data":base64}}]}})
    )
}
fn image_payload(letter: char) -> (String, Vec<u8>) {
    let (word, bytes) = match letter {
        'A' => ("QUFB", b"AAA".as_slice()),
        _ => ("QkJC", b"BBB".as_slice()),
    };
    let count = 32 << 10;
    (word.repeat(count), bytes.repeat(count))
}
fn assert_blob(engine: &Engine, hash: polylogue_model::BlobHash, expected: &[u8]) {
    use std::io::Read;
    let mut reader = engine
        .blobs
        .read_plain(
            &hashed_blobs::Hash(hash.0),
            expected.len() as u64,
            || Ok(()),
        )
        .unwrap();
    let mut actual = Vec::new();
    reader.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn decoded_bytes_survive_a_failed_index_write_and_a_rebuild_without_the_provider_file() {
    let home = ClaudeHome::new();
    let (encoded, decoded) = image_payload('A');
    let path = home.file("decoded-stored.jsonl");
    std::fs::write(
        &path,
        image_record(
            "image-user",
            "decoded-stored",
            "synthetic decoded content",
            &encoded,
        ),
    )
    .unwrap();
    let hash = polylogue_model::BlobHash::of(&decoded);
    {
        let (mut engine, _lock) = engine(&home, 1 << 20);
        let index = rusqlite::Connection::open(home.index_db()).unwrap();
        index.execute_batch("CREATE TRIGGER reject_decoded_message BEFORE INSERT ON message BEGIN SELECT RAISE(ABORT,'synthetic derived write refusal'); END;").unwrap();
        let pass = engine.run_until_idle().unwrap();
        assert!(!pass.errors.is_empty());
        assert_eq!(home.count("SELECT count(*) AS n FROM message"), 0);
        assert_blob(&engine, hash, &decoded);
    }
    std::fs::remove_file(path).unwrap();
    polylogue_testkit::delete_index(&home.root);
    let (mut engine, _lock) = engine(&home, 1 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(home.count("SELECT count(*) AS n FROM message"), 1);
    assert_blob(&engine, hash, &decoded);
}

#[test]
fn an_index_being_replaced_follows_the_archive_and_then_serves() {
    let home = ClaudeHome::new();
    let first = home.file("serving.jsonl");
    std::fs::write(&first, claude_user("first", "serving", "serving text")).unwrap();
    let (mut serving, _lock) = engine(&home, 1 << 20);
    let pass = serving.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    std::fs::remove_file(first).unwrap();

    let selected = polylogue_store::ReadPool::open(&serving.archive).unwrap();
    let reader = selected.reader().unwrap();
    let before = reader.read_position().unwrap();
    let first = polylogue_model::SessionId::parse("claude-code:serving").unwrap();
    assert_eq!(reader.messages(&first, false).unwrap().len(), 1);

    let path = home.file("archived-only.jsonl");
    let (encoded, decoded) = image_payload('A');
    let bytes = image_record("image", "archived-only", "from the archive", &encoded);
    let prepared = serving.archive.prepare_bytes(bytes.as_bytes()).unwrap();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let step = serving
        .file_import()
        .import_step(&path, origin, None, prepared)
        .unwrap();
    let stored = serving.writer.archive().commit_group(vec![step]).unwrap();
    stored.outcome.into_iter().for_each(|one| {
        one.unwrap();
    });
    serving.writer.followed(stored.position, None).unwrap();
    let hash = polylogue_model::BlobHash::of(&decoded);
    assert_catalogued(&serving, &hashed_blobs::Hash(hash.0), false);
    assert!(!path.exists());

    let (reply, replaced) = std::sync::mpsc::sync_channel(1);
    serving.build_new_index(None, reply);
    // What the archive commits while the new index is built is in it when
    // it serves.
    let request = polylogue_store::fixture::authored::operator_request(
        "replacement-setting".into(),
        polylogue_model::user::UserWrite::SetSetting {
            key: "browser.actions".into(),
            value: "on".into(),
            machine: None,
        },
    );
    serving.writer.archive().user(request).unwrap();
    let through = serving.writer.archive().committed_position();
    assert!(through.authored > u64::try_from(before.authored).unwrap());
    let mut pass = Report::default();
    serving
        .drive(&mut pass, None, |engine| engine.new_index.is_none())
        .unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let selected = replaced.recv().unwrap().unwrap();
    selected.sync.unwrap();
    assert!(selected.through.index_covers(&through));
    assert_blob(&serving, hash, &decoded);
    let session = polylogue_model::SessionId::parse("claude-code:archived-only").unwrap();
    let rebuilt = serving.reads.reader().unwrap();
    assert!(
        rebuilt
            .projected_archive_position()
            .unwrap()
            .index_covers(&through)
    );
    assert!(
        rebuilt
            .user_request("replacement-setting")
            .unwrap()
            .is_some()
    );
    assert_ne!(
        rebuilt.read_position().unwrap().index_instance,
        before.index_instance
    );
    assert_eq!(rebuilt.messages(&session, false).unwrap().len(), 1);
    assert_eq!(rebuilt.messages(&first, false).unwrap().len(), 1);
    // The read that began on the earlier index keeps its files.
    assert_eq!(
        reader.read_position().unwrap().index_instance,
        before.index_instance
    );
    drop(rebuilt);
    drop(reader);

    let after = home.file("after.jsonl");
    std::fs::write(
        &after,
        claude_user("after", "after", "captured after the replacement"),
    )
    .unwrap();
    let pass = serving.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(home.texts("after"), ["captured after the replacement"]);
}

#[cfg(feature = "faults")]
#[test]
fn failed_uncommitted_bytes_retry_the_current_file_without_preserving_a_stale_tail() {
    use polylogue_store::fault::{self, Action};
    for edited in [false, true] {
        fault::clear();
        let home = ClaudeHome::new();
        let (encoded, decoded) = image_payload('A');
        let (next_encoded, next_decoded) = image_payload('B');
        let path = home.file("interrupted-pool.jsonl");
        let original = image_record(
            "original-image",
            "original-image",
            "Original image",
            &encoded,
        );
        std::fs::write(&path, &original).unwrap();
        let raw = hashed_blobs::Hash::of(original.as_bytes());
        let image = hashed_blobs::Hash::of(&decoded);
        {
            let (mut engine, _lock) = engine(&home, 1 << 20);
            fault::arm("segment.after_sync", "", Action::Fail, 0, 1);
            assert!(!engine.run_until_idle().unwrap().errors.is_empty());
            assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 0);
            assert_catalogued(&engine, &raw, false);
            assert_catalogued(&engine, &image, false);
            fault::clear();
        }
        if edited {
            std::fs::write(
                &path,
                image_record(
                    "edited-image",
                    "edited-image",
                    "Edited image",
                    &next_encoded,
                ),
            )
            .unwrap();
        }
        let (mut engine, _lock) = engine(&home, 1 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{edited}: {:?}", pass.errors);
        assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 1);
        assert_catalogued(&engine, &raw, !edited);
        assert_catalogued(&engine, &image, !edited);
        if edited {
            assert_blob(
                &engine,
                polylogue_model::BlobHash::of(&next_decoded),
                &next_decoded,
            );
            assert_eq!(home.texts("edited-image"), ["Edited image"]);
        } else {
            assert_blob(&engine, polylogue_model::BlobHash(image.0), &decoded);
            assert_eq!(home.texts("original-image"), ["Original image"]);
        }
    }
    fault::clear();
}

/// Every chain waits to be parsed again under a new parser version when a
/// new index is asked for. The new index parses them; the serving one,
/// which is about to be replaced, parses none of them again.
#[test]
fn chains_a_new_index_will_hold_are_not_parsed_again_into_the_serving_one() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let w = ClaudeHome::new();
    for n in 0..6 {
        let session = format!("s{n}");
        w.append(
            &format!("{session}.jsonl"),
            &claude_user(&format!("u{n}"), &session, "stored text"),
        );
    }
    let (mut serving, _lock) = engine(&w, 64 << 20);
    assert!(serving.run_until_idle().unwrap().errors.is_empty());
    polylogue_store::fixture::older_parse(&serving.archive, "claude-code").unwrap();
    serving.catch_up.walk_again();

    let (reply, replaced) = std::sync::mpsc::sync_channel(1);
    serving.build_new_index(None, reply);
    let mut report = Report::default();
    serving
        .drive(&mut report, None, |engine| engine.new_index.is_none())
        .unwrap();
    replaced.recv().unwrap().unwrap().sync.unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        report.bytes_read, 0,
        "the index that was replaced parsed its chains again"
    );
    // The index that serves holds them under the current version.
    let idle = serving.run_until_idle().unwrap();
    assert!(idle.errors.is_empty(), "{:?}", idle.errors);
    assert_eq!(idle.bytes_read, 0);
    assert_eq!(w.texts("s3"), ["stored text"]);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM parse_state WHERE parser_version = 'older parse'"),
        0
    );
}

// ---- The pool's rules (crates/engine/src/pool.rs, module docs) ----

use crate::pool::{Context, Cut, Found, Kind, Pool, Rank, Reply, Task, Turn, Work};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

type Step = Box<dyn for<'a> FnMut(&crate::pool::Hand<'a>) + Send>;

/// Work whose parts a test writes: each part runs the next step.
struct Scripted {
    name: usize,
    bytes: u64,
    steps: std::collections::VecDeque<Step>,
    /// Told how the task ended: `None` after its last part.
    ended: Sender<(usize, Option<&'static str>)>,
    /// What ending it does first, for a test of a panic there.
    ending: Option<Box<dyn FnOnce() + Send>>,
}

impl Work<Context> for Scripted {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn part(&mut self, _: &Context, hand: &crate::pool::Hand<'_>) -> bool {
        if let Some(mut step) = self.steps.pop_front() {
            step(hand);
        }
        !self.steps.is_empty()
    }

    fn end(mut self: Box<Self>, cut: Option<Cut>) -> Reply {
        if let Some(ending) = self.ending.take() {
            ending();
        }
        let how = match cut {
            None => None,
            Some(Cut::Stopped) => Some("stopped"),
            Some(Cut::Panicked(_)) => Some("panicked"),
        };
        let (ended, name) = (self.ended.clone(), self.name);
        Box::new(move || {
            ended.send((name, how)).expect("task completion receiver");
        })
    }
}

fn parse_rank(walked: bool, at: i64) -> Rank {
    Rank::Parse(if walked {
        Found::Listed(Turn {
            at: at as u64,
            early: false,
        })
    } else {
        Found::Committed(std::cmp::Reverse(Some(at)))
    })
}

/// A pool of `workers` over `limit` bytes, and what its tasks end into.
struct Tested {
    pool: Pool,
    ended: Sender<(usize, Option<&'static str>)>,
    ends: std::sync::Mutex<Receiver<(usize, Option<&'static str>)>>,
    lost: Arc<std::sync::Mutex<Vec<usize>>>,
    _home: ClaudeHome,
    _lock: polylogue_store::ArchiveLock,
}

impl Tested {
    fn new(workers: usize, limit: u64) -> Self {
        let home = ClaudeHome::new();
        let (engine, lock) = engine(&home, 1 << 20);
        let (answered, _answers) = crossbeam_channel::unbounded();
        let (ended, ends) = channel();
        Self {
            pool: Pool::new(workers, limit, engine.worker_context(), answered),
            ended,
            ends: std::sync::Mutex::new(ends),
            lost: Arc::default(),
            _home: home,
            _lock: lock,
        }
    }

    fn task(&self, name: usize, kind: Kind, rank: Rank, bytes: u64, steps: Vec<Step>) -> Task {
        let lost = Arc::clone(&self.lost);
        Task {
            kind,
            rank,
            long: false,
            keeps: false,
            doing: ("running a test's task", name.to_string()),
            work: Box::new(Scripted {
                name,
                bytes,
                steps: steps.into(),
                ended: self.ended.clone(),
                ending: None,
            }),
            lost: Box::new(move |_| lost.lock().unwrap().push(name)),
        }
    }

    /// Queues `task` once the pool has room for it.
    fn queue(&self, task: Task) {
        while !self.pool.has_room(task.kind, task.rank).unwrap() {
            std::thread::yield_now();
        }
        self.pool.submit(task);
    }
}

/// Tasks of every rank and size, at a limit only a few of them fit under,
/// handing parts to a writer that takes its time, all end, on one worker
/// and on several; nothing stays counted.
#[test]
fn tasks_with_bytes_at_a_tight_limit_all_end() {
    for workers in [1, 2, 4] {
        let t = Tested::new(workers, 6);
        // What stands for the writer: it lets go of each part a little
        // after it was handed over.
        let (hand, handed) = channel::<polylogue_store::InFlight>();
        let writer = std::thread::spawn(move || {
            for part in handed {
                std::thread::sleep(Duration::from_micros(200));
                drop(part);
            }
        });
        let tasks = 240;
        std::thread::scope(|scope| {
            let (t, hand) = (&t, hand.clone());
            scope.spawn(move || {
                for n in 0..tasks {
                    let bytes = 1 + (n as u64 * 7) % 5;
                    let (kind, rank) = match n % 4 {
                        0 => (Kind::Other, Rank::Changed),
                        1 => (Kind::Other, parse_rank(false, n as i64)),
                        2 => (Kind::Walk, parse_rank(true, n as i64)),
                        _ => (Kind::Long, Rank::New(n as u64)),
                    };
                    let steps = (0..1 + n % 4)
                        .map(|_| {
                            let hand = hand.clone();
                            Box::new(move |part: &crate::pool::Hand<'_>| {
                                assert!(hand.send(crate::pool::hold(part, bytes)).is_ok());
                            }) as Step
                        })
                        .collect();
                    t.queue(t.task(n, kind, rank, bytes, steps));
                }
            });
            for task in 0..tasks {
                let ended = t.ends.lock().unwrap().recv_timeout(Duration::from_secs(60));
                assert!(
                    ended.is_ok(),
                    "{workers} workers: task {task} of {tasks} never ended"
                );
            }
        });
        drop(hand);
        writer.join().unwrap();
        let (in_flight, places, waiting, threads) = t.pool.figures();
        assert_eq!(
            (in_flight, places, waiting),
            (0, [0, 0, 0], 0),
            "{workers} workers"
        );
        assert_eq!(threads, workers + 1);
    }
}

/// A part handed to a writer is counted once: the bytes its task was
/// counted for while the part ran are the writer's from the hand-over, and
/// are let go when the writer is done with them.
#[test]
fn a_part_handed_to_a_writer_is_counted_once() {
    let t = Tested::new(2, 100);
    let (handed, parts) = channel::<polylogue_store::InFlight>();
    let (go, going) = channel::<()>();
    let step: Step = Box::new(move |hand: &crate::pool::Hand<'_>| {
        assert!(handed.send(crate::pool::hold(hand, 10)).is_ok());
        going.recv().expect("test releases the held part");
    });
    let mut task = t.task(1, Kind::Other, parse_rank(false, 1), 10, vec![step]);
    task.doing = ("handing a part to the writer", "held part".into());
    let active = || {
        polylogue_store::activity::threads(Duration::MAX)
            .iter()
            .any(|thread| {
                thread.doing.iter().any(|entry| {
                    entry.what == "handing a part to the writer"
                        && entry.subject.as_deref() == Some("held part")
                })
            })
    };
    t.queue(task);
    let part = parts.recv_timeout(Duration::from_secs(60)).unwrap();
    let running = active();
    assert_eq!(t.pool.figures().0, 10, "the part runs after its hand-over");
    go.send(()).unwrap();
    let ended = t.ends.lock().unwrap().recv_timeout(Duration::from_secs(60));
    assert_eq!(ended.unwrap(), (1, None));
    assert!(running);
    assert!(
        !active(),
        "the worker finished even though the writer still holds the bytes"
    );
    assert_eq!(t.pool.figures().0, 10, "the writer holds the part");
    drop(part);
    assert_eq!(t.pool.figures().0, 0);
}

/// A message names an attachment by the hash of its whole bytes. An import of
/// the same bytes is stored in chunks and has no body under that hash; the
/// message still shows, reads and verifies its own, whichever came first.
#[test]
fn an_attachment_is_found_although_an_import_of_its_bytes_is_cut() {
    let decoded = large_body();
    let encoded = base64(&decoded);
    let hash = polylogue_model::BlobHash::of(&decoded);
    for import_first in [true, false] {
        let home = ClaudeHome::new();
        let (mut engine, _lock) = engine(&home, 1 << 20);
        if import_first {
            import_in_chunks(&engine, &decoded);
            assert_catalogued(&engine, &hashed_blobs::Hash(hash.0), false);
        }
        let path = home.file("names-a-picture.jsonl");
        std::fs::write(
            &path,
            image_record("image", "names-a-picture", "a picture", &encoded),
        )
        .unwrap();
        engine.run_until_idle().unwrap();
        if !import_first {
            import_in_chunks(&engine, &decoded);
        }

        let named = home.count(&format!(
            "SELECT count(*) AS n FROM block WHERE lower(hex(blob_hash)) = '{hash}'"
        ));
        assert_eq!(named, 1);
        assert_named_body(&engine, hash, &decoded);
    }
}
