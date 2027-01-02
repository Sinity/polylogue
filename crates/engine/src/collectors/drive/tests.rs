use super::fake::FakeDrive;
use super::*;

/// A prompt whose one chunk says `text`.
fn body(text: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "runSettings": {},
        "chunkedPrompt": {"chunks": [{"role": "user", "text": text}]}
    }))
    .unwrap()
}

/// A Drive whose folder holds the prompt `1AbC` with `revisions` (ID and
/// modification time, in Drive's list order), each revision's chunk saying
/// its ID.
fn drive(revisions: &[(&str, &str)]) -> FakeDrive {
    let drive = FakeDrive::start();
    drive.create("1AbC", "Electrons", "2026-05-17T12:00:00Z");
    for (id, at) in revisions {
        drive.save("1AbC", id, at, &body(id));
    }
    drive
}

fn revision(id: &str) -> DriveRevision {
    DriveRevision {
        revision: id.to_owned(),
        modified: None,
    }
}

fn collector(drive: &FakeDrive, dir: &Path) -> Drive {
    let token_path = dir.join("token.json");
    std::fs::write(
        &token_path,
        r#"{"client_id":"c","client_secret":"s","refresh_token":"r","token":"old"}"#,
    )
    .unwrap();
    Drive {
        endpoints: drive.endpoints(),
        token_path,
        spool: dir.join("spool"),
    }
}

/// A collector whose requests fail: for tests that never reach Drive.
fn offline(dir: &Path) -> Drive {
    Drive {
        endpoints: Endpoints {
            api: "http://127.0.0.1:1".into(),
            token: "http://127.0.0.1:1".into(),
        },
        token_path: dir.join("token.json"),
        spool: dir.join("spool"),
    }
}

/// The text of the prompt's first chunk as published in the spool.
fn published(c: &Drive, id: &str) -> String {
    let prompt: Json =
        serde_json::from_slice(&std::fs::read(c.spool.join(format!("{id}.json"))).unwrap())
            .unwrap();
    prompt
        .pointer("/chunkedPrompt/chunks/0/text")
        .and_then(Json::as_str)
        .unwrap()
        .to_owned()
}

/// The listing's entries by ID.
fn listing(c: &Drive) -> BTreeMap<String, Json> {
    c.load_listing().unwrap()
}

/// Whether a request listed the folder or looked it up.
fn relisted(paths: &[String]) -> bool {
    paths.iter().any(|path| path.starts_with("/drive/files?"))
}

#[test]
fn revision_survives_repeated_sync_and_restart_until_archive_acceptance() {
    let drive = drive(&[
        ("r2", "2026-05-17T12:30:00Z"),
        ("r1", "2026-05-17T12:20:00Z"),
    ]);
    drive.page_size(1);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    let prompt = c.spool.join("1AbC.json");

    let first = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!(first.revisions_written, 1);
    assert_eq!(first.pending, 2);
    assert_eq!(published(&c, "1AbC"), "r1");
    assert_eq!(listing(&c)["1AbC"]["name"], "Electrons");

    let original = std::fs::read(&prompt).unwrap();
    let kept = c.pending_revisions().unwrap().remove("1AbC").unwrap();
    assert_eq!(std::fs::read(&kept.body).unwrap(), original);
    assert!(c.load_state().unwrap().accepted.is_empty());
    assert_eq!(c.sync(&AtomicBool::default()).unwrap().revisions_written, 0);
    assert_eq!(std::fs::read(&prompt).unwrap(), original);
    let c = collector(&drive, dir.path());
    c.advance(&|_, _, _| Ok(false)).unwrap();
    let DriveError::Io(error) = c
        .advance(&|_, _, _| Err("archive rejected".into()))
        .unwrap_err()
    else {
        panic!("expected the archive error");
    };
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
    assert_eq!(error.to_string(), "archive rejected");
    assert_eq!(c.sync(&AtomicBool::default()).unwrap().revisions_written, 0);
    assert_eq!(std::fs::read(&prompt).unwrap(), original);
    assert_eq!(std::fs::read(&kept.body).unwrap(), original);
    assert!(c.load_state().unwrap().accepted.is_empty());
    let seen = drive.seen();
    assert_eq!(
        seen.iter()
            .filter(|path| path.starts_with("/drive/files/1AbC/revisions/r1?"))
            .count(),
        1
    );
    assert!(seen.iter().any(|path| path.contains("pageToken=1")));

    c.advance(&|path, hash, length| {
        assert_eq!(path, prompt);
        assert_eq!(hash, polylogue_model::BlobHash::of(&original));
        assert_eq!(length, original.len() as u64);
        Ok(true)
    })
    .unwrap();
    assert_eq!(c.load_state().unwrap().accepted.get("1AbC").unwrap(), "r1");
    assert!(!kept.body.exists());
    assert_eq!(std::fs::read(&prompt).unwrap(), original);
    let second = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!((second.revisions_written, second.pending), (1, 1));
    assert_eq!(published(&c, "1AbC"), "r2");

    c.advance(&|_, _, _| Ok(true)).unwrap();
    let third = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!(third.revisions_written, 0);
}

#[test]
fn drive_follows_the_changes_feed_from_the_stored_token() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    drive.page_size(2);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    let first = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!((first.prompts, first.revisions_written), (1, 1));
    assert!(relisted(&drive.seen()));
    // The token was taken before the listing: the feed starts after the
    // two changes that created the prompt and saved its first revision.
    assert_eq!(c.load_state().unwrap().change_token.as_deref(), Some("2"));
    c.advance(&|_, _, _| Ok(true)).unwrap();

    drive.save("1AbC", "r2", "2026-05-17T12:30:00Z", &body("r2"));
    drive.create("2Def", "Muons", "2026-05-17T13:00:00Z");
    drive.save("2Def", "m1", "2026-05-17T13:00:00Z", &body("m1"));
    drive.create_elsewhere("3Ghi", "Shopping list", "2026-05-17T13:10:00Z");
    let before = drive.seen().len();
    // A restart keeps the token: it is in the collector's state.
    let c = collector(&drive, dir.path());
    let second = c.sync(&AtomicBool::default()).unwrap();
    let requests = drive.seen()[before..].to_vec();
    assert!(!relisted(&requests), "{requests:?}");
    assert!(
        requests
            .iter()
            .any(|path| path.starts_with("/drive/changes?pageToken=2&")),
        "{requests:?}"
    );
    // Four changes in pages of two.
    assert!(
        requests
            .iter()
            .any(|path| path.starts_with("/drive/changes?pageToken=4&"))
    );
    assert_eq!((second.prompts, second.revisions_written), (2, 2));
    let entries = listing(&c);
    assert_eq!(entries.keys().collect::<Vec<_>>(), ["1AbC", "2Def"]);
    assert_eq!(entries["1AbC"]["headRevisionId"], "r2");
    assert_eq!(entries["2Def"]["name"], "Muons");
    assert!(entries["2Def"].get("parents").is_none());
    assert_eq!(published(&c, "1AbC"), "r2");
    assert_eq!(published(&c, "2Def"), "m1");
    assert_eq!(c.load_state().unwrap().change_token.as_deref(), Some("6"));
}

#[test]
fn a_deleted_prompt_stays_in_the_listing_marked_removed() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    drive.create("2Def", "Muons", "2026-05-17T13:00:00Z");
    drive.save("2Def", "m1", "2026-05-17T13:00:00Z", &body("m1"));
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    c.sync(&AtomicBool::default()).unwrap();
    c.advance(&|_, _, _| Ok(true)).unwrap();
    drive.save("1AbC", "r2", "2026-05-17T12:30:00Z", &body("r2"));
    drive.delete("1AbC");
    let before = drive.seen().len();
    let report = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!((report.prompts, report.removed), (1, 1));
    assert_eq!(report.revisions_written, 0);
    assert!(
        !drive.seen()[before..]
            .iter()
            .any(|path| path.starts_with("/drive/files/1AbC")),
        "a removed prompt's revisions are not asked for"
    );
    let entries = listing(&c);
    assert_eq!(entries["1AbC"]["removed"], true);
    assert_eq!(entries["1AbC"]["name"], "Electrons");
    assert!(entries["2Def"].get("removed").is_none());
    // The revision the archive holds stays in the spool.
    assert_eq!(published(&c, "1AbC"), "r1");

    // A first sync after an older build's listing marks what the folder
    // no longer holds.
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    std::fs::create_dir_all(&c.spool).unwrap();
    std::fs::write(
        c.spool.join(polylogue_sources::ai_studio::LISTING),
        br#"{"files":[{"id":"1AbC","name":"Electrons"}]}"#,
    )
    .unwrap();
    c.sync(&AtomicBool::default()).unwrap();
    let entries = listing(&c);
    assert_eq!(entries["1AbC"]["removed"], true);
    assert!(entries["2Def"].get("removed").is_none());
}

#[test]
fn revisions_order_by_time_whatever_the_fraction_width() {
    // As text, `12:00:00.5Z` sorts before `12:00:00Z`; as instants it is
    // half a second after it.
    let drive = drive(&[
        ("c", "2026-05-17T12:00:01.25Z"),
        ("a", "2026-05-17T12:00:00Z"),
        ("b", "2026-05-17T12:00:00.5Z"),
    ]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    c.sync(&AtomicBool::default()).unwrap();
    assert_eq!(published(&c, "1AbC"), "a");
    c.advance(&|_, _, _| Ok(true)).unwrap();
    // Drive prunes the accepted revision: the walk continues at the first
    // revision after it in time.
    drive.prune("1AbC", |id| id != "a");
    assert_eq!(walk(&c), ["b", "c"]);
}

#[test]
fn a_bad_revision_reply_preserves_the_cursor_and_other_prompts_are_fetched() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    drive.create("2Def", "Photons", "2026-05-17T12:00:00Z");
    drive.save("2Def", "r2", "2026-05-17T12:05:00Z", &body("r2"));
    drive.answer_when(
        |target| target.starts_with("/drive/files/1AbC/revisions?"),
        r#"{"nextPageToken":null}"#,
    );
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    assert!(matches!(
        c.sync(&AtomicBool::default()),
        Err(DriveError::Unreadable(url, reason))
            if url.ends_with("/files/1AbC/revisions") && reason == "no `revisions` array"
    ));
    assert!(!c.spool.join("1AbC.json").exists());
    assert_eq!(published(&c, "2Def"), "r2");
    assert_eq!(c.load_state().unwrap().change_token, None);
    c.advance(&|_, _, _| Ok(true)).unwrap();
    assert_eq!(c.load_state().unwrap().revision("2Def"), Some("r2"));
    assert_eq!(c.load_state().unwrap().revision("1AbC"), None);
}

#[test]
fn uploaded_assets_are_kept_in_the_listing_without_requesting_prompt_revisions() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    let stop = AtomicBool::default();
    let at = "2026-05-17T12:00:00Z";
    drive.create("0Asset", "notes.txt", at);
    drive.mime("0Asset", "text/plain");
    drive.save("0Asset", "asset", at, b"Some text");
    assert_eq!(c.sync(&stop).unwrap().prompts, 1);
    assert_eq!(listing(&c)["0Asset"]["mimeType"], "text/plain");
    assert_eq!(published(&c, "1AbC"), "r1");
    assert!(!c.spool.join("0Asset.json").exists());
    let old_pending = c
        .keep_revision("0Asset", Some(revision("asset")), b"Some text")
        .unwrap()
        .body;

    drive.create("2Json", "saved.JSON", at);
    drive.mime("2Json", "text/plain");
    drive.save("2Json", "copied", at, &body("copied"));
    drive.create("3Asset", "notes.pdf", at);
    drive.mime("3Asset", "application/pdf");
    drive.save("3Asset", "asset", at, b"Some PDF bytes");
    assert_eq!(c.sync(&stop).unwrap().prompts, 2);
    assert_eq!(published(&c, "2Json"), "copied");
    assert!(!c.spool.join("0Asset.json").exists());
    assert_eq!(std::fs::read(old_pending).unwrap(), b"Some text");
    assert!(drive.seen().iter().all(|request| {
        !request.starts_with("/drive/files/0Asset/revisions")
            && !request.starts_with("/drive/files/3Asset/revisions")
    }));
}

#[test]
fn an_unreadable_revision_time_is_refused() {
    let drive = drive(&[("r1", "17 May 2026")]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    assert!(matches!(
        c.sync(&AtomicBool::default()),
        Err(DriveError::Unreadable(..))
    ));
    assert!(!c.spool.join("1AbC.json").exists());
}

#[test]
fn a_missing_token_is_a_typed_error() {
    let dir = tempfile::tempdir().unwrap();
    let c = Drive {
        endpoints: Endpoints::default(),
        token_path: dir.path().join("absent.json"),
        spool: dir.path().join("spool"),
    };
    assert!(matches!(
        c.sync(&AtomicBool::default()),
        Err(DriveError::Token(..))
    ));
}

#[test]
fn an_unpublished_body_is_reused_and_conflicting_bytes_are_refused() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    let body = br#"{"runSettings":{},"chunkedPrompt":{"chunks":[]}}"#;
    let kept = c.keep_revision("1AbC", Some(revision("r1")), body).unwrap();
    assert!(!c.spool.join("1AbC.json").exists());
    let again = c.keep_revision("1AbC", Some(revision("r1")), body).unwrap();
    assert_eq!(again.body, kept.body);
    assert!(matches!(
        c.keep_revision("1AbC", Some(revision("r1")), b"changed"),
        Err(DriveError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidData
    ));
    assert_eq!(c.sync(&AtomicBool::default()).unwrap().revisions_written, 0);
    assert_eq!(std::fs::read(c.spool.join("1AbC.json")).unwrap(), body);
    assert_eq!(std::fs::read(kept.body).unwrap(), body);
}

#[test]
fn an_accepted_cursor_survives_restart_before_pending_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let c = offline(dir.path());
    let kept = c
        .keep_revision("1AbC", Some(revision("r1")), b"original")
        .unwrap();
    c.publish(&kept).unwrap();
    c.save_state(&Cursor {
        accepted: BTreeMap::from([("1AbC".into(), "r1".into())]),
        ..Cursor::default()
    })
    .unwrap();
    c.advance(&|_, _, _| panic!("acceptance was already saved"))
        .unwrap();
    assert!(!kept.body.exists());
    assert_eq!(
        std::fs::read(c.spool.join("1AbC.json")).unwrap(),
        b"original"
    );
    assert_eq!(c.load_state().unwrap().accepted.get("1AbC").unwrap(), "r1");
}

/// A state file that is not the current cursor (corrupt, a newer version, or
/// another tool's bare map of revisions) is kept as it is and refused.
#[test]
fn corrupt_or_newer_revision_state_is_preserved_and_refused() {
    let drive = drive(&[]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    std::fs::create_dir_all(&c.spool).unwrap();
    for state in [
        b"broken".as_slice(),
        br#"{"version":2,"accepted":{}}"#,
        br#"{"1AbC":"r1"}"#,
    ] {
        std::fs::write(c.spool.join(STATE), state).unwrap();
        assert!(matches!(
            c.sync(&AtomicBool::default()),
            Err(DriveError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidData
        ));
        assert_eq!(std::fs::read(c.spool.join(STATE)).unwrap(), state);
    }
}

#[test]
fn a_listing_reply_without_files_keeps_the_saved_listing() {
    let drive = drive(&[("r1", "2026-05-17T12:20:00Z")]);
    drive.answer_when(
        |target| target.starts_with("/drive/files?") && target.contains("nextPageToken"),
        "{}",
    );
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    std::fs::create_dir_all(&c.spool).unwrap();
    let saved = br#"{"files":[{"id":"1AbC"}]}"#;
    std::fs::write(c.spool.join("files.json"), saved).unwrap();
    assert!(matches!(
        c.sync(&AtomicBool::default()),
        Err(DriveError::Unreadable(..))
    ));
    assert_eq!(std::fs::read(c.spool.join("files.json")).unwrap(), saved);
}

#[test]
fn a_missing_folder_is_reported() {
    let drive = FakeDrive::start();
    drive.without_folder();
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    assert!(matches!(
        c.sync(&AtomicBool::default()),
        Err(DriveError::NoFolder)
    ));
}

#[test]
fn a_prompt_id_cannot_leave_the_spool_or_name_the_listing() {
    let dir = tempfile::tempdir().unwrap();
    let c = offline(dir.path());
    for (id, valid) in [
        ("", "a"),
        ("../escape", "..-escape"),
        ("a/b", "a-b"),
        ("a\\b", "a-b"),
        (".", ".a"),
        ("..", "..a"),
        ("files", "file"),
    ] {
        let kept = c.keep_revision(id, Some(revision("r1")), b"x");
        let Err(keep_error) = kept else {
            panic!("kept a revision for {id:?}");
        };
        for error in [c.prompt_path(id).unwrap_err(), keep_error] {
            let DriveError::Io(error) = error else {
                panic!("expected an invalid ID for {id:?}, got {error:?}");
            };
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{id:?}");
            assert_eq!(error.to_string(), "invalid Drive prompt ID", "{id:?}");
        }
        assert_eq!(
            c.prompt_path(valid).unwrap(),
            c.spool.join(format!("{valid}.json"))
        );
        let pending = c.keep_revision(valid, Some(revision("r1")), b"x").unwrap();
        assert_eq!(pending.file, valid);
        assert_eq!(std::fs::read(pending.body).unwrap(), b"x");
    }
    assert!(!dir.path().join("escape.json").exists());
    assert!(!c.spool.join("files.json").exists());
}

/// Accepts every pending revision and syncs again, until no revision is
/// left; returns the revision texts in the order they were published.
fn walk(c: &Drive) -> Vec<String> {
    let mut texts = Vec::new();
    loop {
        c.advance(&|_, _, _| Ok(true)).unwrap();
        if c.sync(&AtomicBool::default()).unwrap().revisions_written == 0 {
            return texts;
        }
        texts.push(published(c, "1AbC"));
    }
}

fn minute(n: usize) -> String {
    format!("2026-05-17T{:02}:{:02}:00Z", n / 60, n % 60)
}

#[test]
fn two_pages_of_revisions_all_captured() {
    let drive = FakeDrive::start();
    drive.create("1AbC", "Electrons", "2026-05-17T00:00:00Z");
    let expected: Vec<String> = (0..250).map(|n| format!("r{n:03}")).collect();
    for (n, id) in expected.iter().enumerate() {
        drive.save("1AbC", id, &minute(n), &body(id));
    }
    drive.page_size(100);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    let first = c.sync(&AtomicBool::default()).unwrap();
    assert_eq!((first.revisions_written, first.pending), (1, 250));
    let mut texts = vec![published(&c, "1AbC")];
    texts.extend(walk(&c));
    assert_eq!(texts, expected);
    assert!(
        drive
            .seen()
            .iter()
            .any(|path| path.starts_with("/drive/files/1AbC/revisions?")
                && path.contains("pageToken=200"))
    );
}

#[test]
fn resume_after_pruned_revision_continues_from_next_newer() {
    let drive = drive(&[
        ("r1", "2026-05-17T12:10:00Z"),
        ("r2", "2026-05-17T12:20:00Z"),
        ("r3", "2026-05-17T12:30:00Z"),
        ("r4", "2026-05-17T12:40:00Z"),
    ]);
    let dir = tempfile::tempdir().unwrap();
    let c = collector(&drive, dir.path());
    c.sync(&AtomicBool::default()).unwrap();
    c.advance(&|_, _, _| Ok(true)).unwrap();
    assert_eq!(c.sync(&AtomicBool::default()).unwrap().revisions_written, 1);
    c.advance(&|_, _, _| Ok(true)).unwrap();
    assert_eq!(c.load_state().unwrap().revision("1AbC"), Some("r2"));
    // Drive prunes the accepted revision and one older than it.
    drive.prune("1AbC", |id| id != "r1" && id != "r2");
    assert_eq!(walk(&c), ["r3", "r4"]);
}

#[test]
fn a_token_beside_the_archive_does_not_authorize_the_collector_or_advance_pending_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("archive");
    let state = dir.path().join("state/polylogue");
    let spool = state.join("drive/ai-studio");
    std::fs::create_dir_all(&archive).unwrap();
    std::fs::create_dir_all(&spool).unwrap();
    // Where an earlier build kept the credential: no longer read.
    let beside = archive.join("drive-token.json");
    let bytes = br#"{"type":"authorized_user","client_id":"earlier","client_secret":"earlier-secret","refresh_token":"earlier-refresh"}"#;
    std::fs::write(&beside, bytes).unwrap();
    let pending = Drive {
        endpoints: Endpoints::default(),
        token_path: token_path(&state),
        spool: spool.clone(),
    }
    .keep_revision("1AbC", Some(revision("r1")), b"retained pending body")
    .unwrap()
    .body;
    let paths = crate::collectors::CollectorPaths {
        home: dir.path().to_path_buf(),
        state: state.clone(),
        spool: spool.clone(),
    };
    let messages = (COLLECTOR.sync)(&paths, &std::sync::atomic::AtomicBool::new(false));
    assert!(
        messages.is_empty(),
        "not signing in is not a collector fault: {messages:?}"
    );
    assert!(needs_authorization(&state));
    (COLLECTOR.advance.unwrap())(&paths, &mut |_, _, _| {
        panic!("unauthorized collector must not publish pending bytes")
    })
    .unwrap();
    assert_eq!(std::fs::read(beside).unwrap(), bytes);
    assert_eq!(std::fs::read(pending).unwrap(), b"retained pending body");
    assert!(!token_path(&state).exists());
}

#[test]
fn invalid_present_credentials_are_reported_instead_of_treated_as_unauthorized() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("polylogue");
    let spool = state.join("drive/ai-studio");
    std::fs::create_dir_all(&spool).unwrap();
    std::fs::write(token_path(&state), b"not a credential record").unwrap();
    assert!(!needs_authorization(&state));
    let paths = crate::collectors::CollectorPaths {
        home: dir.path().to_path_buf(),
        state: state.clone(),
        spool: spool.clone(),
    };
    let errors = (COLLECTOR.sync)(&paths, &std::sync::atomic::AtomicBool::new(false));
    assert_eq!(errors.len(), 1);
    assert!(
        errors[0].starts_with(&format!("Drive token {}: ", token_path(&state).display())),
        "{errors:?}"
    );
}

#[test]
fn pending_names_decode_only_plain_hex_pairs() {
    assert_eq!(decode("3141"), Some("1A".to_owned()));
    assert_eq!(decode("+1"), None);
    assert_eq!(decode("3"), None);
    assert_eq!(decode("zz"), None);
}

#[test]
fn attachments_fetch_only_the_prompt_head_and_keep_exact_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let provider = FakeDrive::start();
    provider.create("prompt", "A synthetic prompt", "2026-09-01T00:00:00Z");
    provider.create_elsewhere("asset", "A synthetic blob", "2026-09-01T00:00:00Z");
    provider.mime("asset", "application/octet-stream");
    provider.save(
        "asset",
        "asset-revision",
        "2026-09-01T01:00:00Z",
        b"\0sample\xff",
    );
    let document = |text| {
        serde_json::to_vec(&serde_json::json!({
        "chunkedPrompt": {"chunks": [{"role":"user", "text":text, "driveDocument":{"fileId":"asset"}}]}
    })).unwrap()
    };
    let old = document("earlier text");
    let head = document("current text");
    provider.save("prompt", "old", "2026-09-01T02:00:00Z", &old);
    provider.save("prompt", "head", "2026-09-01T03:00:00Z", &head);
    let mut drive = collector(&provider, dir.path());
    drive.spool = dir.path().join("polylogue/drive/ai-studio");
    let stop = AtomicBool::new(false);

    drive.sync(&stop).unwrap();
    assert_eq!(std::fs::read(drive.spool.join("prompt.json")).unwrap(), old);
    assert!(
        !provider
            .seen()
            .iter()
            .any(|request| request.contains("/files/asset?"))
    );
    drive.advance(&|_, _, _| Ok(true)).unwrap();
    drive.sync(&stop).unwrap();

    let receipt = polylogue_sources::ai_studio::drive_attachments::AssetBody {
        prompt: polylogue_sources::ai_studio::drive_attachments::PromptBody {
            id: "prompt".into(),
            revision: "head".into(),
            hash: polylogue_model::BlobHash::of(&head),
            size: head.len() as u64,
        },
        id: "asset".into(),
        version: "asset-revision".into(),
        mime: "application/octet-stream".into(),
        hash: polylogue_model::BlobHash::of(b"\0sample\xff"),
        size: 8,
    };
    let path = receipt.path(&drive.spool);
    assert_eq!(
        std::fs::read(drive.spool.join("prompt.json")).unwrap(),
        head
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"\0sample\xff");
    assert_eq!(
        polylogue_sources::ai_studio::drive_attachments::AssetBody::from_path(&path)
            .unwrap()
            .version,
        "asset-revision"
    );

    drive
        .advance(&|path, _, _| Ok(path.extension().is_some_and(|ext| ext == "json")))
        .unwrap();
    assert!(path.exists());
    drive
        .advance(&|_, hash, size| {
            assert_eq!((hash, size), (receipt.hash, receipt.size));
            Ok(true)
        })
        .unwrap();
    assert!(!path.exists());
    let count = provider
        .seen()
        .iter()
        .filter(|path| path.contains("/files/asset?alt=media"))
        .count();
    drive.sync(&stop).unwrap();
    assert_eq!(
        provider
            .seen()
            .iter()
            .filter(|path| path.contains("/files/asset?alt=media"))
            .count(),
        count
    );
}

const REVISION_DENIED: &str =
    r#"{"error":{"code":403,"errors":[{"reason":"cannotDownloadRevision"}]}}"#;

#[test]
fn a_confirmed_old_revision_gap_survives_retry_and_the_head_reaches_the_archive() {
    let temp = tempfile::tempdir().unwrap();
    let provider = drive(&[
        ("old", "2026-05-17T12:01:00Z"),
        ("middle", "2026-05-17T12:02:00Z"),
        ("head", "2026-05-17T12:03:00Z"),
    ]);
    provider.answer_status_when(
        |target| target.starts_with("/drive/files/1AbC/revisions/old?"),
        "403 Forbidden",
        REVISION_DENIED,
    );
    let fail_once = AtomicBool::new(true);
    provider.answer_status_when(
        move |target| {
            target.starts_with("/drive/files/1AbC/revisions/middle?")
                && fail_once.swap(false, Ordering::Relaxed)
        },
        "403 Forbidden",
        r#"{"error":{"code":403,"errors":[{"reason":"rateLimitExceeded"}]}}"#,
    );
    let stop = AtomicBool::new(false);
    let collector = collector(&provider, temp.path());
    assert!(matches!(
        collector.sync(&stop),
        Err(DriveError::Status {
            code: 403,
            revision_download_denied: false,
            ..
        })
    ));
    let state = collector.load_state().unwrap();
    assert_eq!(
        state.undownloadable_revisions,
        BTreeMap::from([(
            "1AbC".into(),
            BTreeMap::from([("old".into(), "2026-05-17T12:01:00Z".into())])
        )])
    );
    assert!(state.accepted.is_empty());
    assert!(!collector.spool.join("1AbC.json").exists());

    // A restart resumes past the durable gap while retrying the rate error.
    let restarted = Drive {
        endpoints: provider.endpoints(),
        token_path: collector.token_path,
        spool: collector.spool,
    };
    assert_eq!(restarted.sync(&stop).unwrap().pending, 2);
    assert_eq!(published(&restarted, "1AbC"), "middle");
    restarted.advance(&|_, _, _| Ok(true)).unwrap();
    assert_eq!(
        restarted.load_state().unwrap().revision("1AbC"),
        Some("middle")
    );
    assert_eq!(restarted.sync(&stop).unwrap().pending, 1);
    assert_eq!(published(&restarted, "1AbC"), "head");
    assert_eq!(
        restarted.load_state().unwrap().revision("1AbC"),
        Some("middle")
    );
    restarted.advance(&|_, _, _| Ok(true)).unwrap();
    let state = restarted.load_state().unwrap();
    assert_eq!(state.revision("1AbC"), Some("head"));
    assert_eq!(state.undownloadable_revisions.len(), 1);
    assert_eq!(
        provider
            .seen()
            .iter()
            .filter(|path| path.starts_with("/drive/files/1AbC/revisions/old?"))
            .count(),
        1
    );
}

#[test]
fn a_denied_head_or_unconfirmed_later_head_remains_due() {
    for revisions in [
        vec![("denied", "2026-05-17T12:01:00Z")],
        vec![
            ("denied", "2026-05-17T12:01:00Z"),
            ("later", "2026-05-17T12:02:00Z"),
        ],
    ] {
        let temp = tempfile::tempdir().unwrap();
        let provider = drive(&revisions);
        provider.answer_when(
            |target| target.starts_with("/drive/files/1AbC?fields="),
            r#"{"headRevisionId":"not-in-revision-list"}"#,
        );
        provider.answer_status_when(
            |target| target.starts_with("/drive/files/1AbC/revisions/denied?"),
            "403 Forbidden",
            REVISION_DENIED,
        );
        let stop = AtomicBool::new(false);
        let collector = collector(&provider, temp.path());
        for _ in 0..2 {
            assert!(matches!(
                collector.sync(&stop),
                Err(DriveError::Status {
                    code: 403,
                    revision_download_denied: true,
                    ..
                })
            ));
            let state = collector.load_state().unwrap();
            assert!(state.undownloadable_revisions.is_empty());
            assert!(state.accepted.is_empty());
        }
        let requests = provider.seen();
        assert_eq!(
            requests
                .iter()
                .filter(|path| path.starts_with("/drive/files/1AbC/revisions/denied?"))
                .count(),
            2
        );
        assert!(
            !requests
                .iter()
                .any(|path| path.starts_with("/drive/files/1AbC/revisions/later?"))
        );
    }
}

#[test]
fn a_denied_revision_is_saved_before_a_later_pending_revision_can_be_acknowledged() {
    let temp = tempfile::tempdir().unwrap();
    let provider = drive(&[
        ("old", "2026-05-17T12:01:00Z"),
        ("head", "2026-05-17T12:02:00Z"),
    ]);
    provider.answer_status_when(
        |target| target.starts_with("/drive/files/1AbC/revisions/old?"),
        "403 Forbidden",
        REVISION_DENIED,
    );
    let drive = collector(&provider, temp.path());
    std::fs::create_dir_all(&drive.spool).unwrap();
    let mut cursor = Cursor {
        change_token: Some("last-saved-token".into()),
        ..Cursor::default()
    };
    drive.save_state(&cursor).unwrap();
    let stop = AtomicBool::new(false);
    let api = Api {
        stop: &stop,
        client: Client::new(),
        token: "synthetic".into(),
        base: provider.endpoints().api,
    };
    assert_eq!(drive.fetch_next(&api, &mut cursor, "1AbC").unwrap(), 1);
    assert_eq!(published(&drive, "1AbC"), "head");

    // Stop before the rest of sync can write its final cursor. Startup
    // acknowledges the durable pending body before listing revisions again.
    drop(cursor);
    let restarted = collector(&provider, temp.path());
    let before = restarted.load_state().unwrap();
    assert_eq!(before.revision("1AbC"), None);
    assert_eq!(before.change_token.as_deref(), Some("last-saved-token"));
    assert_eq!(
        before.undownloadable_revisions,
        BTreeMap::from([(
            "1AbC".into(),
            BTreeMap::from([("old".into(), "2026-05-17T12:01:00Z".into())])
        )])
    );
    assert!(restarted.pending_revisions().unwrap().contains_key("1AbC"));
    restarted
        .advance(&|_, hash, size| {
            let expected = body("head");
            Ok(hash == polylogue_model::BlobHash::of(&expected) && size == expected.len() as u64)
        })
        .unwrap();
    let after = restarted.load_state().unwrap();
    assert_eq!(after.revision("1AbC"), Some("head"));
    assert_eq!(after.change_token, before.change_token);
    assert_eq!(
        after.undownloadable_revisions,
        before.undownloadable_revisions
    );
}

mod killed_handoff;

#[test]
fn two_historical_drive_gaps_remain_distinct_after_restart_and_later_edits() {
    let dir = tempfile::tempdir().unwrap();
    let provider = drive(&[
        ("a", "2026-05-17T12:01:00Z"),
        ("b", "2026-05-17T12:02:00Z"),
        ("head", "2026-05-17T12:03:00Z"),
    ]);
    for id in ["a", "b"] {
        provider.answer_status_when(
            move |path| path.starts_with(&format!("/drive/files/1AbC/revisions/{id}?")),
            "403 Forbidden",
            REVISION_DENIED,
        );
    }
    let stop = AtomicBool::new(false);
    let mut c = collector(&provider, dir.path());
    c.spool = dir.path().join("drive/ai-studio");
    c.sync(&stop).unwrap();
    assert_eq!(published(&c, "1AbC"), "head");
    c.advance(&|_, _, _| Ok(true)).unwrap();
    assert_eq!(revision_coverage(dir.path()).unwrap(), Some(2));
    let restarted = Drive {
        spool: c.spool,
        ..collector(&provider, dir.path())
    };
    provider.save("1AbC", "next", "2026-05-17T12:04:00Z", &body("next"));
    restarted.sync(&stop).unwrap();
    assert_eq!(published(&restarted, "1AbC"), "next");
    restarted.advance(&|_, _, _| Ok(true)).unwrap();
    let state = restarted.load_state().unwrap();
    assert_eq!(state.revision("1AbC"), Some("next"));
    for (id, time) in [("a", "2026-05-17T12:01:00Z"), ("b", "2026-05-17T12:02:00Z")] {
        assert_eq!(state.undownloadable_revisions["1AbC"][id], time);
        assert_eq!(
            provider
                .seen()
                .iter()
                .filter(|path| path.starts_with(&format!("/drive/files/1AbC/revisions/{id}?")))
                .count(),
            1
        );
    }
}

#[test]
fn progressing_drive_body_can_outlast_one_read_deadline() {
    use std::io::{BufRead, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        for line in std::io::BufReader::new(&stream).lines() {
            if line.unwrap().is_empty() {
                break;
            }
        }
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\na")
            .unwrap();
        for byte in b"bcdef" {
            std::thread::sleep(Duration::from_millis(100));
            if stream.write_all(&[*byte]).is_err() {
                break;
            }
        }
    });
    let api = Api {
        stop: &AtomicBool::new(false),
        client: Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(350))
            .build()
            .unwrap(),
        token: "test".into(),
        base,
    };
    let result = api.bytes("/test", &[]);
    server.join().unwrap();
    assert_eq!(result.unwrap(), b"abcdef");
}

#[test]
fn retry_uses_accepted_prompt_bytes_or_verifies_the_pinned_revision() {
    for with_proof in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let provider = FakeDrive::start();
        let at = "2026-09-01T00:00:00Z";
        provider.create("prompt", "Synthetic prompt", at);
        let document = |id: &str| {
            serde_json::to_vec(&serde_json::json!({
            "chunkedPrompt":{"chunks":[{"role":"user","text":"read","driveDocument":{"fileId":id}}]}
        })).unwrap()
        };
        let original = document("asset");
        provider.save("prompt", "r1", at, &original);
        provider.create_elsewhere("asset", "Synthetic asset", at);
        provider.mime("asset", "application/octet-stream");
        provider.save("asset", "v1", at, b"file");
        let fail = AtomicBool::new(true);
        provider.answer_status_when(
            move |path| {
                path.contains("/files/asset?alt=media") && fail.swap(false, Ordering::Relaxed)
            },
            "503 Service Unavailable",
            "busy",
        );
        let start = || {
            let mut drive = collector(&provider, dir.path());
            drive.spool = dir.path().join("polylogue/drive/ai-studio");
            drive
        };
        let count = |part: &str| {
            provider
                .seen()
                .iter()
                .filter(|url| url.contains(part))
                .count()
        };
        let stop = AtomicBool::new(false);
        let drive = start();
        assert!(matches!(
            drive.sync(&stop),
            Err(DriveError::Status { code: 503, .. })
        ));
        let watched = drive.prompt_path("prompt").unwrap();
        drive
            .advance(&|path, hash, size| {
                Ok(path == watched
                    && hash == BlobHash::of(&original)
                    && size == original.len() as u64)
            })
            .unwrap();
        assert!(drive.pending_revisions().unwrap().is_empty());
        if !with_proof {
            // A known revision ID on its own says nothing about local bytes.
            let mut cursor = drive.load_state().unwrap();
            cursor.attachments.clear();
            drive.save_state(&cursor).unwrap();
        }
        drop(drive);
        let changed = document("other");
        assert_eq!(changed.len(), original.len());
        std::fs::write(&watched, changed).unwrap();
        start().sync(&stop).unwrap();
        assert_eq!(count("/files/other?"), 0);
        assert_eq!(count("/files/asset?alt=media"), 1);
        assert!(!start().load_state().unwrap().complete("prompt", "r1"));
        std::fs::write(&watched, &original).unwrap();
        start().sync(&stop).unwrap();
        assert!(start().load_state().unwrap().complete("prompt", "r1"));
        start().sync(&stop).unwrap();
        assert_eq!(count("/files/asset?alt=media"), 2);
        let prompts = count("/files/prompt/revisions/r1?alt=media");
        eprintln!(
            "accepted proof {with_proof}: {prompts} prompt downloads including initial capture"
        );
        assert_eq!(prompts, if with_proof { 1 } else { 3 });
    }
}
