use super::*;
use crate::import::tests::engine;
use polylogue_testkit::ClaudeHome;
use std::io::Write;

pub(super) fn rollout(session_id: &str) -> String {
    format!(
        "{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"{session_id}\"}}}}\n{{\"type\":\"response_item\",\"payload\":{{\"id\":\"m1\",\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"independent payload\"}}]}}}}\n"
    )
}
/// Whether the compressed file is recorded as a zstd container; its own
/// bytes are not stored.
fn recorded_container(w: &ClaudeHome, encoded: &[u8]) -> bool {
    w.count(&format!(
        "SELECT count(*) AS n FROM inputs.container c
         JOIN inputs.container_member m ON m.container=c.hash
         JOIN inputs.observation o ON o.input=m.input AND o.commit_number=m.commit_number
         WHERE c.hash=x'{}' AND c.format='zstd' AND c.length={} AND c.member_count=1
           AND m.commit_number=c.commit_number AND m.position=0 AND m.kind='file' AND m.stored_length=c.length
           AND o.file_length=c.length AND o.length=m.length",
        blake3::hash(encoded).to_hex(),
        encoded.len()
    )) == 1
}

fn captured(e: &Engine, id: &str) -> Vec<u8> {
    let r = e.reads.reader().unwrap();
    let p = r.latest_chain(id).unwrap().unwrap();
    r.stored_range(id, p.chain, 0, p.stored, &e.blobs).unwrap()
}

#[test]
fn moved_and_reencoded_rollouts_share_one_input() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = rollout("same-native");
    let plain = dir.join("rollout-first.jsonl");
    std::fs::write(&plain, &bytes).unwrap();
    let (mut e, lock) = engine(&w, 64);
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    assert_eq!(
        captured(&e, "codex:rollout:same-native@test-machine"),
        bytes.as_bytes()
    );
    let sessions = polylogue_model::SessionId::parse("codex:same-native").unwrap();
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .messages(&sessions, false)
            .unwrap()
            .iter()
            .map(polylogue_model::Message::text)
            .collect::<Vec<_>>(),
        ["independent payload"]
    );
    let moved = w.home.join(".codex/archived_sessions");
    std::fs::create_dir_all(&moved).unwrap();
    std::fs::remove_file(&plain).unwrap();
    let archive = moved.join("rollout-moved.jsonl.zst");
    let encoded = zstd::stream::encode_all(bytes.as_bytes(), 1).unwrap();
    std::fs::write(&archive, &encoded).unwrap();
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    assert!(recorded_container(&w, &encoded));
    let encoded2 = zstd::stream::encode_all(bytes.as_bytes(), 9).unwrap();
    assert_ne!(encoded, encoded2);
    std::fs::write(&archive, &encoded2).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(recorded_container(&w, &encoded2));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:same-native@test-machine'"),
        1
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.container_member WHERE kind = 'file'"),
        2
    );
    drop(e);
    drop(lock);
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        captured(&e, "codex:rollout:same-native@test-machine"),
        bytes.as_bytes()
    );
}

#[test]
fn appended_rollout_extends_chain_but_corrupt_does_not() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-native.jsonl");
    let bytes = rollout("append-native");
    std::fs::write(&path, &bytes).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    file.write_all(b"{\"type\":\"event_msg\",\"payload\":{\"type\":\"turn_aborted\"}}\n")
        .unwrap();
    let appended = e.run_until_idle().unwrap();
    assert!(appended.errors.is_empty(), "{appended:?}");
    assert_eq!(
        appended.bytes_stored,
        b"{\"type\":\"event_msg\",\"payload\":{\"type\":\"turn_aborted\"}}\n".len() as u64
    );
    assert_eq!(w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:append-native@test-machine'"),1);
    std::fs::write(dir.join("rollout-corrupt.jsonl.zst"), b"not zstd").unwrap();
    let before = w.count("SELECT count(*) AS n FROM inputs.input");
    let p = e.run_until_idle().unwrap();
    assert_eq!(p.errors.len(), 1);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), before);
}

#[test]
fn a_large_compressed_record_has_no_decoded_size_cap() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let header=serde_json::json!({"type":"session_meta","payload":{"id":"large-native","instructions":"x".repeat(17*1024*1024)}}).to_string()+"\n";
    let encoded = zstd::stream::encode_all(header.as_bytes(), 1).unwrap();
    std::fs::write(dir.join("rollout-large.jsonl.zst"), encoded).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    let p = e.run_until_idle().unwrap();
    assert!(p.errors.is_empty(), "{p:?}");
    assert_eq!(
        captured(&e, "codex:rollout:large-native@test-machine"),
        header.as_bytes()
    );
}

#[test]
fn stale_alias_keeps_old_revision_and_the_input() {
    let w = ClaudeHome::new();
    let sessions = w.home.join(".codex/sessions");
    let archived = w.home.join(".codex/archived_sessions");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::create_dir_all(&archived).unwrap();
    let path = sessions.join("rollout-live.jsonl");
    let original = rollout("alias-native");
    std::fs::write(&path, &original).unwrap();
    let (mut e, lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let extra=b"{\"type\":\"response_item\",\"payload\":{\"id\":\"m2\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"newer native tail\"}]}}\n";
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(extra)
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let copy = archived.join("rollout-stale.jsonl.zst");
    let encoded = zstd::stream::encode_all(original.as_bytes(), 1).unwrap();
    std::fs::write(&copy, &encoded).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(recorded_container(&w, &encoded));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:alias-native@test-machine'"),
        2
    );
    let rows=e.reads.reader().unwrap().query("SELECT revision=(SELECT min(number) FROM inputs.revision) AS first,length FROM inputs.observation WHERE input='codex:rollout:alias-native@test-machine' ORDER BY id DESC LIMIT 1",&[]).unwrap();
    assert_eq!(rows[0]["first"], 1);
    assert_eq!(rows[0]["length"], original.len() as u64);
    let reencoded = zstd::stream::encode_all(original.as_bytes(), 9).unwrap();
    std::fs::write(&copy, &reencoded).unwrap();
    drop(e);
    drop(lock);
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(recorded_container(&w, &reencoded));
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:alias-native@test-machine'"),
        2
    );
    let id = polylogue_model::SessionId::parse("codex:alias-native").unwrap();
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .messages(&id, false)
            .unwrap()
            .iter()
            .map(polylogue_model::Message::text)
            .collect::<Vec<_>>(),
        ["independent payload", "newer native tail"]
    );
    std::fs::write(
        &path,
        original.replace("independent payload", "genuine divergent rewrite"),
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:alias-native@test-machine'"),2);
}

#[test]
fn an_equal_compressed_copy_stores_no_byte_and_no_revision() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-body.jsonl");
    let original = rollout("body-native");
    std::fs::write(&path, &original).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let tail = b"{\"type\":\"event_msg\",\"payload\":{\"type\":\"turn_aborted\"}}\n";
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(tail)
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let whole: Vec<u8> = original.bytes().chain(tail.iter().copied()).collect();
    let hash = hashed_blobs::Hash(*blake3::hash(&whole).as_bytes());
    // This chain comprises two blobs; its content hash is not a Blob address.
    assert!(matches!(
        e.blobs.extent(&hash),
        Err(polylogue_store::StoreError::NotFound(_))
    ));
    let compressed = dir.join("rollout-body-copy.jsonl.zst");
    std::fs::write(
        &compressed,
        zstd::stream::encode_all(whole.as_slice(), 1).unwrap(),
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    // The chain holds the copy's bytes already, so it is the copy's original.
    assert!(matches!(
        e.blobs.extent(&hash),
        Err(polylogue_store::StoreError::NotFound(_))
    ));
    let (head, chain) = e
        .archive
        .open_latest_chain("codex:rollout:body-native@test-machine")
        .unwrap()
        .unwrap();
    let stored = chain.read_range(&e.blobs, 0, head.length).unwrap();
    assert_eq!(stored, whole);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:body-native@test-machine'"),
        2
    );
}

fn frames(parts: &[&[u8]]) -> Vec<u8> {
    parts
        .iter()
        .flat_map(|part| zstd::stream::encode_all(*part, 3).unwrap())
        .collect()
}

#[test]
fn a_zstd_append_records_the_whole_container_only_after_the_last_frame_decodes() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-growing.jsonl.zst");
    let head = rollout("growing");
    let tail = answer("second", "appended frame");
    let first = frames(&[head.as_bytes()]);
    let last = frames(&[tail.as_bytes()]);
    let whole = [first.as_slice(), &last].concat();
    let input = "codex:rollout:growing@test-machine";
    let observations = || {
        w.count("SELECT count(*) AS n FROM inputs.observation WHERE input='codex:rollout:growing@test-machine' AND kind<>'deleted'")
    };
    {
        std::fs::write(&path, &first).unwrap();
        let (mut e, _lock) = engine(&w, 64);
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        assert!(recorded_container(&w, &first));

        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        let (partial, end) = last.split_at(last.len() - 1);
        file.write_all(partial).unwrap();
        let refused = e.run_until_idle().unwrap();
        assert_eq!(refused.errors.len(), 1, "{refused:?}");
        assert_eq!(captured(&e, input), head.as_bytes());
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.container"), 1);
        assert_eq!(observations(), 1);

        file.write_all(end).unwrap();
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(pass.bytes_stored, tail.len() as u64);
        assert!(recorded_container(&w, &whole));
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.observation WHERE input='{input}'
                 AND kind='appended'
                 AND revision=(SELECT max(number) FROM inputs.revision) AND length={}",
                head.len() + tail.len()
            )),
            1
        );
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(observations(), 2);
    }
    std::fs::remove_file(&path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 64);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(captured(&e, input), (head + &tail).as_bytes());
    assert_eq!(
        texts(&e, "codex:growing"),
        ["independent payload", "appended frame"]
    );
    assert!(recorded_container(&w, &first));
    assert!(recorded_container(&w, &whole));
    assert_eq!(observations(), 2);
}

#[cfg(feature = "faults")]
#[test]
fn a_zstd_append_and_its_observation_survive_interruption_together() {
    use polylogue_store::fault::{self, Action};

    for (point, committed) in [
        ("write.archive_commit", false),
        ("capture.after_commit", true),
    ] {
        let w = ClaudeHome::new();
        let dir = w.home.join(".codex/sessions");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rollout-interrupted.jsonl.zst");
        let head = rollout("interrupted");
        let tail = answer("next", "after restart");
        let first = frames(&[head.as_bytes()]);
        let last = frames(&[tail.as_bytes()]);
        let whole = [first.as_slice(), &last].concat();
        std::fs::write(&path, &first).unwrap();
        {
            let (mut e, _lock) = engine(&w, 64);
            assert!(e.run_until_idle().unwrap().errors.is_empty());
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(&last)
                .unwrap();
            // Stop at the worker's answer, before the capture loop can retry.
            let found = collect::FoundFile {
                path: path.clone(),
                origin: polylogue_sources::origin::by_name("codex-compressed").unwrap(),
            };
            let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
            let work = e
                .capture
                .compare_file(&found, facts, false, &mut Report::default())
                .unwrap()
                .expect("the append is seen");
            fault::arm(point, "", Action::Fail, 0, 1);
            let captured = work.run(&e.worker_context(), e.pool.shared());
            fault::clear();
            assert!(captured.result.is_err(), "{point}");
            assert_eq!(
                w.count("SELECT count(*) AS n FROM inputs.revision"),
                1 + i64::from(committed)
            );
            assert_eq!(
                w.count("SELECT count(*) AS n FROM inputs.container"),
                1 + i64::from(committed)
            );
            assert_eq!(recorded_container(&w, &whole), committed);
        }
        let (mut e, _lock) = engine(&w, 64);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{point}: {pass:?}");
        assert_eq!(pass.inputs_changed, u64::from(!committed));
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 2);
        assert!(recorded_container(&w, &whole));
        assert_eq!(
            texts(&e, "codex:interrupted"),
            ["independent payload", "after restart"]
        );
    }
}

#[test]
fn distinct_zstd_copies_found_together_keep_their_own_file_facts() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("rollout-a.jsonl.zst");
    let b = dir.join("rollout-b.jsonl.zst");
    let head = rollout("copies");
    let first = frames(&[head.as_bytes()]);
    let second = frames(&[head.as_bytes(), b""]);
    std::fs::write(&a, &first).unwrap();
    std::fs::write(&b, &second).unwrap();
    {
        let (mut e, _lock) = engine(&w, 64);
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        assert!(recorded_container(&w, &first));
        assert!(recorded_container(&w, &second));
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 1);
        let tail = frames(&[answer("next", "new bytes").as_bytes()]);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&b)
            .unwrap()
            .write_all(&tail)
            .unwrap();
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        assert!(recorded_container(&w, &[second, tail].concat()));
    }
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.inputs_changed, 0);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 3);
    for path in [&a, &b] {
        let known = e
            .reads
            .reader()
            .unwrap()
            .known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(
            known.facts,
            Some(FileFacts::of(&std::fs::metadata(path).unwrap()))
        );
    }
}

#[test]
fn codex_compressing_a_plain_rollout_in_place_keeps_one_input_and_its_newer_tail() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions/2026/10/17");
    std::fs::create_dir_all(&dir).unwrap();
    let plain = dir.join("rollout-2026-10-17T07-27-03-in-place.jsonl");
    let first = rollout("in-place-native");
    std::fs::write(&plain, &first).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let tail = b"{\"type\":\"response_item\",\"payload\":{\"id\":\"m2\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"written before compression\"}]}}\n";
    let whole: Vec<u8> = first.bytes().chain(tail.iter().copied()).collect();
    let encoded = zstd::stream::encode_all(whole.as_slice(), 3).unwrap();
    std::fs::write(plain.with_extension("jsonl.zst"), &encoded).unwrap();
    std::fs::remove_file(&plain).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        captured(&e, "codex:rollout:in-place-native@test-machine"),
        whole
    );
    assert!(recorded_container(&w, &encoded));
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:in-place-native@test-machine'"),
        1
    );
    let id = polylogue_model::SessionId::parse("codex:in-place-native").unwrap();
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .messages(&id, false)
            .unwrap()
            .iter()
            .map(polylogue_model::Message::text)
            .collect::<Vec<_>>(),
        ["independent payload", "written before compression"]
    );
}

#[test]
fn a_rollout_written_as_several_zstd_frames_decodes_across_every_frame() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions/2026/10/18");
    std::fs::create_dir_all(&dir).unwrap();
    let head = rollout("multi-frame-native");
    let tail = b"{\"type\":\"response_item\",\"payload\":{\"id\":\"m2\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"second frame\"}]}}\n";
    let encoded = frames(&[head.as_bytes(), tail]);
    std::fs::write(dir.join("rollout-multi-frame.jsonl.zst"), &encoded).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let whole: Vec<u8> = head.bytes().chain(tail.iter().copied()).collect();
    assert_eq!(
        captured(&e, "codex:rollout:multi-frame-native@test-machine"),
        whole
    );
    assert!(recorded_container(&w, &encoded));
}

#[test]
fn a_truncated_compressed_rollout_stores_nothing_until_the_whole_file_arrives() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions/2026/10/19");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-truncated.jsonl.zst");
    let bytes = rollout("truncated-native");
    let encoded = zstd::stream::encode_all(bytes.as_bytes(), 3).unwrap();
    std::fs::write(&path, &encoded[..encoded.len() - 4]).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let before = w.count("SELECT count(*) AS n FROM inputs.input");
    let pass = e.run_until_idle().unwrap();
    assert_eq!(pass.errors.len(), 1, "{pass:?}");
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), before);
    std::fs::write(&path, &encoded).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        captured(&e, "codex:rollout:truncated-native@test-machine"),
        bytes.as_bytes()
    );
}

#[test]
fn an_unrecognized_rollout_header_keeps_bytes_and_a_refusal_after_rebuild() {
    use polylogue_model::chain::ChainState;

    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let (mut e, lock) = engine(&w, 64);
    let bad = b"{\"type\":\"future_header\",\"payload\":{\"id\":\"unrecognized\"}}\n";
    let body = [bad.as_slice(), rollout("late-header").as_bytes()].concat();
    let plain = dir.join("rollout-unrecognized.jsonl");
    let decoded_path = dir.join("rollout-unrecognized-compressed.jsonl");
    let compressed = decoded_path.with_extension("jsonl.zst");
    let encoded = zstd::stream::encode_all(&body[..], 1).unwrap();
    std::fs::write(&plain, &body).unwrap();
    std::fs::write(&compressed, &encoded).unwrap();
    let ids = [&plain, &decoded_path]
        .map(|path| format!("codex:unidentified-rollout:{}", e.capture.location_id(path)));
    let verify = |e: &Engine| {
        for id in &ids {
            assert_eq!(captured(e, id), body);
            let reader = e.reads.reader().unwrap();
            let progress = reader.latest_chain(id).unwrap().unwrap();
            let ChainState::Failed {
                parsed_to, failure, ..
            } = progress.state
            else {
                panic!("expected a refusal for {id}");
            };
            assert_eq!(parsed_to, 0);
            assert_eq!(
                failure,
                polylogue_model::ChainFailure::refused(
                    "first complete Codex rollout record does not name a session"
                )
            );
        }
        assert!(recorded_container(&w, &encoded));
        assert_eq!(w.count("SELECT count(*) AS n FROM session"), 0);
    };
    assert_eq!(e.run_until_idle().unwrap().errors.len(), 2);
    verify(&e);
    assert!(e.run_until_idle().unwrap().errors.is_empty());

    drop(e);
    drop(lock);
    std::fs::remove_file(&plain).unwrap();
    std::fs::remove_file(&compressed).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 64);
    e.run_until_idle().unwrap();
    verify(&e);
}

#[test]
fn rollout_without_session_meta_grows_one_input() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-growing.jsonl");
    let complete = rollout("grow-native");
    // Codex has created the file and not finished its first record.
    std::fs::write(&path, &complete.as_bytes()[..20]).unwrap();
    let (mut e, _lock) = engine(&w, 64);
    let inputs = |w: &ClaudeHome| w.count("SELECT count(*) AS n FROM inputs.input");
    let before = inputs(&w);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(inputs(&w), before, "a rollout without its session ID waits");
    std::fs::write(&path, &complete).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        captured(&e, "codex:rollout:grow-native@test-machine"),
        complete.as_bytes()
    );
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    file.write_all(b"{\"type\":\"event_msg\",\"payload\":{\"type\":\"turn_aborted\"}}\n")
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(inputs(&w), before + 1);
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:grow-native@test-machine'"),
        1
    );
}

#[test]
fn location_input_id_matches_documented_bytes() {
    // archive.md and archive.sql: the first 32 hex digits of
    // BLAKE3(machine, a zero byte, the path's bytes).
    let path = std::path::Path::new("/home/op/.claude/projects/p/s.jsonl");
    let expected = blake3::hash(b"synthetic-machine\0/home/op/.claude/projects/p/s.jsonl").to_hex();
    assert_eq!(
        crate::location_id("synthetic-machine", path),
        &expected.as_str()[..32]
    );
}

#[test]
fn a_file_reached_through_a_linked_directory_is_one_location() {
    let dir = tempfile::tempdir().unwrap();
    let real = dir.path().join("config/claude/projects/p");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(real.join("s.jsonl"), b"{}\n").unwrap();
    std::os::unix::fs::symlink(dir.path().join("config/claude"), dir.path().join("linked"))
        .unwrap();
    let through_link = dir.path().join("linked/projects/p/s.jsonl");
    let direct = real.join("s.jsonl");
    assert_eq!(
        crate::location_id("synthetic-machine", &through_link),
        crate::location_id("synthetic-machine", &direct)
    );
    // Once deleted, the file keeps its ID: only its directory is resolved.
    std::fs::remove_file(&direct).unwrap();
    assert_eq!(
        crate::location_id("synthetic-machine", &through_link),
        crate::location_id("synthetic-machine", &direct)
    );
}

/// A rollout of `answers` assistant answers after its session header.
fn long_rollout(session_id: &str, answers: usize) -> String {
    let mut bytes = rollout(session_id);
    for i in 0..answers {
        bytes.push_str(&answer(&format!("a{i}"), &format!("answer {i}")));
    }
    bytes
}

fn answer(id: &str, text: &str) -> String {
    format!(
        "{{\"type\":\"response_item\",\"payload\":{{\"id\":\"{id}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{text}\"}}]}}}}\n"
    )
}

fn texts(e: &Engine, session: &str) -> Vec<String> {
    e.reads
        .reader()
        .unwrap()
        .messages(&polylogue_model::SessionId::parse(session).unwrap(), false)
        .unwrap()
        .iter()
        .map(polylogue_model::Message::text)
        .collect()
}

/// Compare the stored prefix once, then store and parse only the new
/// records. The resulting index agrees with reading the whole file
/// (docs/architecture.md, the index is a function of the record).
#[test]
fn an_append_to_a_stored_rollout_checks_its_prefix_and_parses_only_new_bytes() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-00000000000a.jsonl");
    let first = long_rollout("append-cost", 400);
    std::fs::write(&path, &first).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    let stored = e.run_until_idle().unwrap();
    assert!(stored.errors.is_empty(), "{stored:?}");
    let appended = answer("late", "written later") + &answer("later", "written last");
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(appended.as_bytes())
        .unwrap();
    let before = e.blobs.bytes_read();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, appended.len() as u64);
    assert_eq!(pass.messages_written, 2);
    // The comparison saw the terminating newline, so the local-file
    // scan needs no lookback. Parsing reads just the appended records.
    assert_eq!(e.blobs.bytes_read() - before, appended.len() as u64);
    assert_eq!(pass.file_capture.prefix_stored_bytes, 0);
    assert_eq!(pass.file_capture.prefix_bytes, first.len() as u64);
    assert!(
        (first.len() as u64..=(first.len() + 2 * appended.len()) as u64).contains(&pass.bytes_read),
        "read {} bytes for an append of {} to a file of {}",
        pass.bytes_read,
        appended.len(),
        first.len() + appended.len()
    );
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:append-cost@test-machine'"),
        1
    );
    let whole = ClaudeHome::new();
    let whole_dir = whole.home.join(".codex/sessions");
    std::fs::create_dir_all(&whole_dir).unwrap();
    std::fs::copy(&path, whole_dir.join(path.file_name().unwrap())).unwrap();
    let (mut once, _whole_lock) = engine(&whole, 1 << 20);
    let read_once = once.run_until_idle().unwrap();
    assert!(read_once.errors.is_empty(), "{read_once:?}");
    let session = "codex:append-cost";
    assert_eq!(texts(&e, session).len(), 403);
    assert_eq!(texts(&e, session), texts(&once, session));
    assert_eq!(w.export(session), whole.export(session));
}

/// Each append is a separate blob, even when the source switches to
/// concatenated zstd frames. Only parsing the suffix needs archive bytes.
#[test]
fn plain_and_compressed_appends_prove_every_prior_rollout_extent() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions/2026/10/17");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-live.jsonl");
    let mut whole = rollout("live") + &answer("large", &"a".repeat(150_000));
    std::fs::write(&path, &whole).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    for i in 0..3 {
        let suffix = answer(&format!("next-{i}"), &format!("answer {i}"));
        if i < 2 {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(suffix.as_bytes())
                .unwrap();
        } else {
            let (head, tail) = whole.as_bytes().split_at(70_000);
            std::fs::write(
                path.with_extension("jsonl.zst"),
                frames(&[head, tail, suffix.as_bytes()]),
            )
            .unwrap();
            std::fs::remove_file(&path).unwrap();
        }
        let before = e.blobs.bytes_read();
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(pass.file_capture.prefix_bytes, whole.len() as u64);
        assert_eq!(pass.file_capture.prefix_stored_bytes, 0);
        assert!(pass.file_capture.prefix_encoded_bytes > 0);
        assert_eq!(pass.bytes_stored, suffix.len() as u64);
        assert_eq!(e.blobs.bytes_read() - before, suffix.len() as u64);
        whole.push_str(&suffix);
    }
    assert_eq!(
        captured(&e, "codex:rollout:live@test-machine"),
        whole.as_bytes()
    );
}

/// Distinct occurrences still consume every source byte. Deduplicated
/// segment ranges are checked once per comparison, even on a long file.
#[test]
fn growing_provider_rechecks_each_distinct_blob_on_every_whole_comparison() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-distinct.jsonl");
    let mut whole = rollout("distinct");
    std::fs::write(&path, &whole).unwrap();
    let (mut e, _lock) = engine(&w, 16 << 20);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    let repeated = format!(
        "{{\"type\":\"synthetic\",\"payload\":\"{}\"}}\n",
        "abcdefgh".repeat(1 << 17)
    );
    let mut compared = 0;
    let mut checked = 0;
    let mut reused = 0;
    for i in 0..7 {
        let suffix = if i < 5 {
            repeated.clone()
        } else {
            answer(&format!("item-{i}"), "new")
        };
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(suffix.as_bytes())
            .unwrap();
        // As after a restart: it is compared whole, however long it is.
        e.capture.locations.get_mut(&path).unwrap().comparison = Default::default();
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        let work = pass.file_capture;
        assert_eq!(work.provider_prefix_bytes, whole.len() as u64);
        assert!(work.prefix_encoded_bytes > 0);
        compared += work.provider_prefix_bytes;
        checked += work.prefix_encoded_bytes;
        reused += work.prefix_encoded_reused_bytes;
        whole.push_str(&suffix);
    }
    assert!(reused > 0);
    assert_eq!(
        captured(&e, "codex:rollout:distinct@test-machine"),
        whole.as_bytes()
    );
    eprintln!(
        "provider growing={} prefix={compared} encoded={checked} reused={reused}",
        whole.len()
    );

    // A previous successful comparison must not mask later segment damage.
    let distinct = "codex:rollout:distinct@test-machine";
    let number = w.count(&format!(
        "SELECT min(number) AS n FROM inputs.chain WHERE input='{distinct}'"
    ));
    let chain = e
        .archive
        .stored_chain(distinct, number, whole.len() as u64)
        .unwrap();
    let extents = chain.extents().unwrap();
    let duplicate = extents
        .iter()
        .enumerate()
        .find(|(i, part)| {
            part.blob.is_some() && extents[..*i].iter().any(|other| other.same_encoding(part))
        })
        .unwrap()
        .1;
    let segment = e.blobs.root().join(duplicate.segment());
    let mut bytes = std::fs::read(&segment).unwrap();
    bytes[duplicate.stored_end() as usize - 1] ^= 1;
    std::fs::write(&segment, bytes).unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(answer("after", "damage").as_bytes())
        .unwrap();
    e.capture.locations.get_mut(&path).unwrap().comparison = Default::default();
    let pass = e.run_until_idle().unwrap();
    assert_eq!(pass.errors.len(), 1);
    assert_eq!(pass.bytes_stored, 0);
}

#[test]
fn an_unavailable_blob_cannot_confirm_a_rollout() {
    enum Damage {
        Missing,
        Truncated,
        Corrupt,
        CorruptPartial,
    }
    for damage in [
        Damage::Missing,
        Damage::Truncated,
        Damage::Corrupt,
        Damage::CorruptPartial,
    ] {
        let w = ClaudeHome::new();
        let dir = w.home.join(".codex/sessions");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rollout-unavailable.jsonl");
        let head = rollout("unavailable");
        let first = head.clone() + &answer("a", "first");
        std::fs::write(&path, &first).unwrap();
        let (mut e, _lock) = engine(&w, 1 << 20);
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        let blob = e
            .blobs
            .extent(&hashed_blobs::Hash(
                *blake3::hash(first.as_bytes()).as_bytes(),
            ))
            .unwrap();
        let segment = e.blobs.root().join(&blob.segment);
        let held = w.root.join("aside");
        std::fs::rename(&segment, &held).unwrap();
        let mut bytes = std::fs::read(&held).unwrap();
        let end = blob.end() as usize;
        match damage {
            Damage::Missing => (),
            Damage::Truncated => std::fs::write(&segment, &bytes[..end - 1]).unwrap(),
            Damage::Corrupt | Damage::CorruptPartial => {
                bytes[end - 1] ^= 1;
                std::fs::write(&segment, bytes).unwrap();
            }
        }
        if matches!(damage, Damage::CorruptPartial) {
            std::fs::write(&path, &head).unwrap();
        } else {
            std::fs::write(&path, first.clone() + &answer("b", "later")).unwrap();
        }
        let pass = e.run_until_idle().unwrap();
        std::fs::rename(&held, &segment).unwrap();
        assert_eq!(pass.errors.len(), 1, "{pass:?}");
        assert_eq!(pass.bytes_stored, 0);
        assert_eq!(
            captured(&e, "codex:rollout:unavailable@test-machine"),
            first.as_bytes()
        );
        assert_eq!(
            w.count("SELECT count(*) AS n FROM inputs.observation WHERE kind='back'"),
            0
        );
    }
}

/// A stored rollout changed before its old end and then grown is not taken
/// as an append: it starts a chain of its own.
#[test]
fn a_rollout_rewritten_in_place_and_grown_is_not_an_append() {
    rewritten_rollout(false);
}

#[test]
fn a_longer_rollout_copy_with_an_early_edit_is_not_an_append() {
    rewritten_rollout(true);
}

fn rewritten_rollout(moved: bool) {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-2026-03-01T10-00-00-019a0000-0000-7000-8000-00000000000b.jsonl");
    let first = long_rollout("rewrite-prefix", 80);
    std::fs::write(&path, &first).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    let stored = e.run_until_idle().unwrap();
    assert!(stored.errors.is_empty(), "{stored:?}");
    let rewritten = first.replacen("answer 0", "ANSWER 0", 1) + &answer("late", "written later");
    assert_eq!(
        &first[first.len() - 4096..],
        &rewritten[first.len() - 4096..first.len()]
    );
    let input = "codex:rollout:rewrite-prefix@test-machine";
    assert_eq!(captured(&e, input), first.as_bytes());
    if moved {
        std::fs::remove_file(&path).unwrap();
        std::fs::write(dir.join("rollout-copy.jsonl"), &rewritten).unwrap();
    } else {
        std::fs::write(&path, &rewritten).unwrap();
    }
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:rewrite-prefix@test-machine'"),
        2
    );
    let reader = e.reads.reader().unwrap();
    let before = w.count(&format!(
        "SELECT min(number) AS n FROM inputs.chain WHERE input='{input}'"
    ));
    assert_eq!(
        reader
            .stored_range(input, before, 0, first.len() as u64, &e.blobs)
            .unwrap(),
        first.as_bytes()
    );
    drop(reader);
    assert_eq!(captured(&e, input), rewritten.as_bytes());
    let texts = texts(&e, "codex:rewrite-prefix");
    assert_eq!(texts.len(), 82);
    assert_eq!(texts[1], "ANSWER 0");
    assert_eq!(texts[81], "written later");
}

/// No two machines write chains of one input: every origin names its inputs
/// by the machine and the location, by its own ID with the machine, or by
/// the bytes alone (docs/archive.md, stored inputs).
#[test]
fn every_input_identity_contains_its_machine_or_is_its_content_hash() {
    use polylogue_sources::origin::{InputIdentity, ORIGINS};
    let path = std::path::Path::new("/home/op/.codex/sessions/rollout.jsonl");
    for origin in ORIGINS {
        match origin.input_identity {
            InputIdentity::Location => assert_ne!(
                crate::location_id("machine-one", path),
                crate::location_id("machine-two", path),
                "{}",
                origin.name
            ),
            InputIdentity::ProviderId(_) => {
                let one = InputIdentity::provider_named("codex:rollout:session", "machine-one");
                let two = InputIdentity::provider_named("codex:rollout:session", "machine-two");
                assert_ne!(one, two, "{}", origin.name);
                assert!(one.ends_with("@machine-one"), "{one}");
            }
            InputIdentity::Content => {}
        }
    }
}

/// A stored rollout read at its first record, then grown by two.
fn stored_then_grown(
    w: &ClaudeHome,
    native: &str,
) -> (Engine, polylogue_store::ArchiveLock, Vec<String>) {
    let sessions = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::create_dir_all(w.home.join(".codex/archived_sessions")).unwrap();
    let path = sessions.join("rollout-live.jsonl");
    let first = rollout(native);
    std::fs::write(&path, &first).unwrap();
    let (mut e, lock) = engine(w, 64);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let turns: Vec<String> = ["second turn", "third turn"]
        .iter()
        .enumerate()
        .map(|(i, text)| format!("{{\"type\":\"response_item\",\"payload\":{{\"id\":\"m{}\",\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"{text}\"}}]}}}}\n", i + 2))
        .collect();
    let mut live = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    for turn in &turns {
        live.write_all(turn.as_bytes()).unwrap();
    }
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    (e, lock, [vec![first], turns].concat())
}

fn session_texts(e: &Engine, native: &str) -> Vec<String> {
    let id = polylogue_model::SessionId::parse(&format!("codex:{native}")).unwrap();
    e.reads
        .reader()
        .unwrap()
        .messages(&id, false)
        .unwrap()
        .iter()
        .map(polylogue_model::Message::text)
        .collect()
}

/// A compressed copy of a rollout holding only the first bytes of the chain
/// already stored, ending at no revision's length, is the stored chain seen
/// back with what it held: it starts no chain and no revision, and the
/// session keeps every message.
#[test]
fn a_shorter_compressed_copy_is_seen_back_and_starts_no_chain() {
    let w = ClaudeHome::new();
    let (mut e, _lock, parts) = stored_then_grown(&w, "shorter-native");
    let stale = format!("{}{}", parts[0], parts[1]);
    let encoded = frames(&[stale.as_bytes()]);
    std::fs::write(
        w.home
            .join(".codex/archived_sessions/rollout-stale.jsonl.zst"),
        &encoded,
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(recorded_container(&w, &encoded));
    let input = "codex:rollout:shorter-native@test-machine";
    assert_eq!(
        w.count(&format!(
            "SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='{input}'"
        )),
        1
    );
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.revision WHERE input='{input}'"
        )),
        2
    );
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.observation o WHERE input='{input}' AND kind='back'
               AND revision IS NULL AND length={}
               AND EXISTS(SELECT 1 FROM inputs.chain c WHERE c.input=o.input AND c.number=o.chain)",
            stale.len()
        )),
        1
    );
    assert_eq!(captured(&e, input), parts.concat().into_bytes());
    assert_eq!(
        session_texts(&e, "shorter-native"),
        ["independent payload", "second turn", "third turn"]
    );
    // The copy written again whole is the stored chain at its length: still
    // one chain, the same current revision, nothing rewritten.
    std::fs::write(
        w.home
            .join(".codex/archived_sessions/rollout-stale.jsonl.zst"),
        zstd::stream::encode_all(parts.concat().as_bytes(), 1).unwrap(),
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.revision WHERE input='{input}'"
        )),
        2
    );
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM inputs.revision WHERE input='{input}' AND kind='rewritten'"
        )),
        0
    );
    assert_eq!(
        session_texts(&e, "shorter-native"),
        ["independent payload", "second turn", "third turn"]
    );
}

/// EOF in a later buffer has to prove the earlier buffers in that
/// unfinished extent too. The preceding complete extent needs no read.
#[test]
fn a_short_rollout_checks_only_the_partial_blob_and_detects_an_early_edit() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-cut.jsonl");
    let first = rollout("cut");
    std::fs::write(&path, &first).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    let part = answer("part", &"a".repeat(150_000));
    let whole = first.clone() + &part + &answer("last", "last answer");
    std::fs::write(&path, &whole).unwrap();
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    let copy = dir.join("rollout-short.jsonl.zst");
    let mut short = first.clone() + &part;
    let input = "codex:rollout:cut@test-machine";
    for edited in [false, true] {
        if edited {
            short.replace_range(first.len() + 500..first.len() + 501, "b");
        }
        std::fs::write(
            &copy,
            zstd::stream::encode_all(short.as_bytes(), 1).unwrap(),
        )
        .unwrap();
        let before = e.blobs.bytes_read();
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(pass.file_capture.prefix_bytes, short.len() as u64);
        assert_eq!(pass.file_capture.prefix_stored_bytes, part.len() as u64);
        if edited {
            assert_eq!(pass.bytes_stored, short.len() as u64);
            assert_eq!(captured(&e, input), short.as_bytes());
        } else {
            assert_eq!(pass.bytes_stored, 0);
            assert_eq!(e.blobs.bytes_read() - before, part.len() as u64);
            assert_eq!(captured(&e, input), whole.as_bytes());
        }
    }
}

/// A shorter copy that differs from the stored chain in one byte inside the
/// stored length is another parse of the rollout: it starts a chain.
#[test]
fn a_shorter_copy_differing_inside_the_stored_length_starts_a_chain() {
    let w = ClaudeHome::new();
    let (mut e, _lock, parts) = stored_then_grown(&w, "differing-native");
    let stale = format!(
        "{}{}",
        parts[0],
        parts[1].replace("second turn", "SECOND turn")
    );
    std::fs::write(
        w.home
            .join(".codex/archived_sessions/rollout-stale.jsonl.zst"),
        zstd::stream::encode_all(stale.as_bytes(), 1).unwrap(),
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='codex:rollout:differing-native@test-machine'"),
        2
    );
}

/// A compressed copy that decodes to nothing names no session (a rollout
/// is named by its first record), so nothing is stored for it and the
/// stored chain stays current.
#[test]
fn an_empty_compressed_copy_stores_nothing() {
    let w = ClaudeHome::new();
    let (mut e, _lock, parts) = stored_then_grown(&w, "empty-native");
    std::fs::write(
        w.home
            .join(".codex/archived_sessions/rollout-empty.jsonl.zst"),
        zstd::stream::encode_all(&b""[..], 1).unwrap(),
    )
    .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let input = "codex:rollout:empty-native@test-machine";
    assert_eq!(
        w.count(&format!(
            "SELECT count(DISTINCT chain) AS n FROM inputs.revision WHERE input='{input}'"
        )),
        1
    );
    assert_eq!(captured(&e, input), parts.concat().into_bytes());
    assert_eq!(
        session_texts(&e, "empty-native"),
        ["independent payload", "second turn", "third turn"]
    );
}

#[test]
fn a_rollout_that_moved_while_it_was_read_is_looked_at_again() {
    let home = ClaudeHome::new();
    let dir = home.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let origin = polylogue_sources::origin::by_name("codex").unwrap();
    let moving = collect::FoundFile {
        path: dir.join("rollout-moving.jsonl"),
        origin,
    };
    let other = collect::FoundFile {
        path: dir.join("rollout-other.jsonl"),
        origin,
    };
    let moving_bytes = rollout("moving");
    let stable_bytes = moving_bytes.replace("independent payload", "replacement payload");
    let other_bytes = rollout("other");
    std::fs::write(&moving.path, &moving_bytes).unwrap();
    std::fs::write(&other.path, &other_bytes).unwrap();
    let (mut engine, _lock) = engine(&home, 1 << 20);
    let facts = FileFacts::of(&std::fs::metadata(&moving.path).unwrap());
    let mut pass = Report::default();
    let first = engine
        .capture
        .compare_file(&moving, facts, false, &mut pass)
        .unwrap()
        .expect("a new rollout is captured");
    // Invalidate the compared sample without a size increase: the changed
    // file needs a new sample.
    std::fs::write(&moving.path, &stable_bytes).unwrap();
    let first = first.run(&engine.worker_context(), engine.pool.shared());
    assert!(
        first
            .result
            .as_ref()
            .is_err_and(crate::EngineError::source_changed)
    );
    // Nothing is stored, no failure is reported, and the path is looked at
    // again.
    engine.capture.stored_file(first, &mut pass);
    assert!(engine.capture.waits());
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:moving@test-machine'"
        ),
        0
    );
    // Change the file again so the next look must sample it afresh; the
    // other rollout is stored beside it.
    std::fs::write(&moving.path, &moving_bytes).unwrap();
    let next = engine.run_until_idle().unwrap();
    assert!(next.errors.is_empty(), "{next:?}");
    assert_eq!(
        captured(&engine, "codex:rollout:other@test-machine"),
        other_bytes.as_bytes()
    );
    assert_eq!(
        captured(&engine, "codex:rollout:moving@test-machine"),
        moving_bytes.as_bytes()
    );
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:moving@test-machine'"
        ),
        1
    );
}

#[test]
fn repeated_media_across_rollout_extents() {
    use polylogue_model::bundle::Record;
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let mut media = vec![0; 4 << 20];
    blake3::Hasher::new().finalize_xof().fill(&mut media);
    for b in &mut media {
        *b = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            [usize::from(*b % 64)];
    }
    let audio = String::from_utf8(media).unwrap();
    let boundary = |n: u8, data: &str| {
        let media = serde_json::json!({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}});
        let item =
            serde_json::json!({"type": "message", "role": "user", "id": "m1", "content": [media]});
        let record = serde_json::json!({
            "type": "compacted", "timestamp": format!("2026-01-01T00:00:0{n}Z"),
            "payload": {"message": "", "replacement_history": [item]}
        });
        record.to_string() + "\n"
    };
    let path = dir.join("rollout-parent.jsonl");
    let first = rollout("parent") + &boundary(1, &audio);
    let mut altered = audio.clone();
    altered.replace_range(
        1234567..1234568,
        if &audio[1234567..1234568] == "A" {
            "B"
        } else {
            "A"
        },
    );
    let more = boundary(2, &audio) + &boundary(3, &altered);
    let fork = rollout("fork")
        .replace("m1", "m2")
        .replace(r#""id":"fork""#, r#""id":"fork","forked_from_id":"parent""#)
        + &boundary(4, &audio);
    let encoded = zstd::stream::encode_all(fork.as_bytes(), 1).unwrap();
    std::fs::write(&path, &first).unwrap();
    let (mut e, lock) = engine(&w, 128 << 10);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    file.write_all(&more.as_bytes()[..more.len() - 1]).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    file.write_all(b"\n").unwrap();
    std::fs::write(dir.join("rollout-fork.jsonl.zst"), &encoded).unwrap();
    // As after a restart: all of the long prefix is compared.
    e.capture.locations.get_mut(&path).unwrap().comparison = Default::default();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    // The one-byte append then proves the whole old prefix. A repeated
    // media range need only be read from its segment once in this pass.
    let verified = pass.file_capture;
    assert_eq!(
        verified.provider_prefix_bytes,
        (first.len() + more.len() - 1) as u64
    );
    assert!(verified.prefix_encoded_reused_bytes > 0);
    eprintln!(
        "media append prefix={} encoded={} reused={}",
        verified.provider_prefix_bytes,
        verified.prefix_encoded_bytes,
        verified.prefix_encoded_reused_bytes
    );
    let id = "codex:rollout:parent@test-machine";
    // A copy ending inside the media is an observation of a prefix.
    let cut = first.len() - 230_000;
    std::fs::write(dir.join("rollout-short.jsonl"), &first.as_bytes()[..cut]).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, 0);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.revision WHERE input='codex:rollout:parent@test-machine'"),
        3
    );
    let all = first.clone() + &more;
    let check = |e: &Engine| {
        assert!(captured(e, id) == all.as_bytes());
        assert!(captured(e, "codex:rollout:fork@test-machine") == fork.as_bytes());
        let r = e.reads.reader().unwrap();
        let split = first.len() as u64;
        let chain = r.latest_chain(id).unwrap().unwrap().chain;
        assert!(r.stored_range(id, chain, 0, split, &e.blobs).unwrap() == first.as_bytes());
        assert_eq!(
            r.stored_range(id, chain, split - 30, split + 27, &e.blobs)
                .unwrap(),
            &all.as_bytes()[first.len() - 30..first.len() + 27]
        );
        drop(r);
        for (session, expected) in [
            (
                "codex:parent",
                &[audio.as_str(), audio.as_str(), altered.as_str()][..],
            ),
            ("codex:fork", &[audio.as_str()][..]),
        ] {
            let rows = w.export(session);
            assert_eq!(
                rows.iter()
                    .filter(|r| matches!(r, Record::Message(_)))
                    .count(),
                1
            );
            let mut histories = rows.iter().filter_map(|row| match row {
                Record::Event(row) if row.event.kind == "compaction" => Some(&row.event.data),
                _ => None,
            });
            for data in expected {
                let actual = histories
                    .next()
                    .unwrap()
                    .pointer("/replacement_history/0/content/0/input_audio/data")
                    .and_then(|v| v.as_str());
                assert!(actual == Some(*data));
            }
            assert!(histories.next().is_none());
        }
    };
    check(&e);
    drop(e);
    drop(lock);
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 128 << 10);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    check(&e);
    let stored = w.count("SELECT sum(stored_length) AS n FROM inputs.blob");
    // Four occurrences should cost less than two even before compression.
    assert!(w.count("SELECT sum(length) AS n FROM inputs.blob") < 2 * audio.len() as i64);
    assert!(stored < 2 * audio.len() as i64);
}

#[test]
fn rollout_window_limit_applies_to_history_distance_not_decoded_length() {
    // Zstd frame with an explicit window, no content size and a final raw block.
    // The window descriptor has a zero mantissa and exponent log2(size) - 10.
    let frame = |log: u8, bytes: &[u8]| {
        let mut encoded = vec![0x28, 0xb5, 0x2f, 0xfd, 0, (log - 10) << 3];
        let last = (bytes.len() as u32) << 3 | 1;
        encoded.extend_from_slice(&last.to_le_bytes()[..3]);
        encoded.extend_from_slice(bytes);
        encoded
    };
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions");
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = rollout("window");
    let path = dir.join("rollout-window.jsonl.zst");
    let encoded = frame(27, bytes.as_bytes());
    std::fs::write(&path, &encoded).unwrap();
    let (mut e, _lock) = engine(&w, 1 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert!(recorded_container(&w, &encoded));
    let mut invalid = encoded;
    invalid.extend(frame(28, answer("next", "too far").as_bytes()));
    std::fs::write(&path, &invalid).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert_eq!(pass.errors.len(), 1, "{pass:?}");
    assert!(!recorded_container(&w, &invalid));
    assert_eq!(
        captured(&e, "codex:rollout:window@test-machine"),
        bytes.as_bytes()
    );
}
