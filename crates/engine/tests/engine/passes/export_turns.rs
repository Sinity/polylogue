//! An export does not hold up other origins: while its delivery is held, a
//! watched file that changes is captured and read.

use super::*;
use polylogue_engine::{Lifetime, LoopMsg, SharedLoopStatus};
use polylogue_store::fault::{self, Action};
use std::sync::Arc;

/// A ChatGPT export of `count` one-message conversations.
pub(super) fn chatgpt_export(count: usize) -> String {
    let conversations: Vec<_> = (0..count)
        .map(|n| {
            let id = format!("m{n}");
            serde_json::json!({
                "id": format!("conversation-{n}"),
                "create_time": 1_700_000_000 + n as u64,
                "current_node": id,
                "mapping": {id.clone(): {"id": id, "parent": null, "children": [],
                    "message": {"id": id, "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": [format!("export text {n} ").repeat(20)]},
                        "create_time": 1_700_000_000 + n as u64}}}
            })
        })
        .collect();
    serde_json::to_string(&conversations).unwrap()
}

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !ready() {
        assert!(
            std::time::Instant::now() < until,
            "timed out waiting for {what}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[test]
fn a_watched_file_is_read_while_an_export_delivery_is_held() {
    let w = ClaudeHome::new();
    let export = w.dir.path().join("conversations.json");
    fs::write(&export, chatgpt_export(60)).unwrap();
    // Small batches: the export takes several deliveries.
    let config = w.config(4096);
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(config, archive).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    fault::clear();
    fault::arm("export.delivery", "", Action::Hold, 1, 1);
    let looping = {
        let (tx, status) = (tx.clone(), Arc::clone(&status));
        std::thread::spawn(move || {
            let summary = engine.run(tx, rx, &status, Lifetime::UntilStopped, || {});
            drop(lock);
            summary
        })
    };
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::Import {
        paths: vec![export.clone()],
        format: None,
        dry_run: false,
        authorship: polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Script("test".into()),
            via: polylogue_model::authorship::Channel::Import,
        },
        parent: None,
        reply,
    })
    .unwrap();
    let report = answer
        .recv_timeout(std::time::Duration::from_secs(60))
        .unwrap()
        .map_err(|_| "the import failed")
        .unwrap()
        .into_report();
    assert_eq!(report.imported, std::slice::from_ref(&export));
    let member = report.members[0].accepted.as_ref().unwrap();
    assert_eq!(
        member.input,
        blake3::hash(&fs::read(&export).unwrap()).to_hex().as_str()
    );
    assert_eq!(member.bytes, fs::metadata(&export).unwrap().len());
    assert!(report.position.inputs > 0);
    assert_eq!(report.work.bytes_read, 0);
    assert_eq!(report.work.messages_written, 0);
    assert!(matches!(
        report.readable,
        polylogue_engine::Readable::Incomplete { pending, failed }
            if pending == [export] && failed.is_empty()
    ));
    let exported =
        |w: &ClaudeHome| w.count("SELECT count(*) AS n FROM session WHERE id LIKE 'chatgpt:%'");
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(60)),
        "the export never reached its second delivery"
    );
    w.append(
        "live.jsonl",
        &(user("u1", "live", "written while the export is held")
            + &assistant("a1", "live", "reply")),
    );
    wait_until("the watched session", || {
        w.count("SELECT count(*) AS n FROM session WHERE id = 'claude-code:live'") == 1
    });
    assert!(
        exported(&w) < 60,
        "the export finished before its held delivery was released"
    );
    fault::release();
    wait_until("the whole export", || exported(&w) == 60);
    fault::clear();
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    assert!(summary.work.errors.is_empty(), "{:?}", summary.work.errors);
}
