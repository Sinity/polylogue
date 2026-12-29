use super::*;
use command_surface::{Answer, Outcome};

/// A rollback keeps later writes, including the only copy of a prompt.
/// Replaying its pack must neither send the queued action nor buy again.
#[test]
fn a_pack_restores_later_writes_once_without_repeating_their_effects() {
    let dir = tempfile::tempdir().unwrap();
    let first = crate::Fixture::under(&dir.path().join("first"));
    let second = crate::Fixture::under(&dir.path().join("second"));
    let project = dir.path().join("export/.claude/projects/-p");
    std::fs::create_dir_all(&project).unwrap();
    let transcript = project.join("moved.jsonl");
    std::fs::write(&transcript, line("u1", "moved", "the tide tables")).unwrap();
    let pack = dir.path().join("evidence.pack");
    let file = pack.to_str().unwrap();

    let daemon = start_daemon(&first);
    for args in [
        &["import", transcript.to_str().unwrap()][..],
        &["claude-code:moved", "note", "Ask the harbour office"],
        &["claude-code:moved", "tag", "tides"],
    ] {
        let out = cli(&first, args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {out:?}");
    }
    drop(daemon);
    std::fs::remove_file(transcript).unwrap();
    later_effects(first.archive());
    let daemon = start_daemon(&first);
    let out = cli(&first, &["dev", "pack", file]);
    assert!(out.status.success(), "{out:?}");
    let again = cli(&first, &["dev", "pack", file]);
    assert_eq!(again.status.code(), Some(2), "{again:?}");
    drop(daemon);

    let daemon = start_daemon(&second);
    let damaged = dir.path().join("damaged.pack");
    let mut bytes = std::fs::read(&pack).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    std::fs::write(&damaged, bytes).unwrap();
    let out = cli(&second, &["import", damaged.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let import = |args: &[&str]| -> polylogue_engine::ImportReport {
        let out = cli(&second, &[&["--json", "import", file], args].concat());
        let answer: Answer<polylogue_engine::ImportReport> =
            serde_json::from_slice(&out.stdout).unwrap();
        match answer.outcome {
            Outcome::Ok(report) => report,
            Outcome::Degraded { value, .. } => value,
            other => panic!("{other:?}"),
        }
    };
    let checked = import(&["--dry-run"]);
    assert!(checked.imported.is_empty() && checked.packs[0].outcomes.is_empty());
    let (before, empty) = live_acts::delivery_feed(&second, None);
    assert!(empty.is_empty());
    let report = import(&[]);
    assert_eq!(report.imported, std::slice::from_ref(&pack));
    assert_eq!(report.packs[0].records, checked.packs[0].records);
    assert_eq!(report.packs[0].records["entry"], 1);
    // Two command lines with one write each, and two deliveries.
    assert_eq!(report.packs[0].records["request"], 6);
    assert_eq!(report.packs[0].records["provider_call"], 1);
    assert_eq!(report.packs[0].records["query_vector"], 1);
    assert_eq!(
        report.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["accepted"]
    );
    // Resume from this archive's own position, never a cursor from the
    // other side of a rollback with a different commit history.
    wait_caught_up(&second);
    let (position, deliveries) = live_acts::delivery_feed(&second, Some(&before));
    assert_eq!(deliveries.len(), 2);
    assert_ne!(deliveries[0], deliveries[1]);
    let repeated = import(&[]);
    assert_eq!(repeated.already_stored, [pack]);
    assert_eq!(
        repeated.packs[0].outcomes.keys().collect::<Vec<_>>(),
        ["repeated"]
    );
    drop(daemon);
    let daemon = start_daemon(&second);
    wait_caught_up(&second);
    let (_, new) = live_acts::delivery_feed(&second, Some(&position));
    assert!(new.is_empty(), "{new:?}");
    let out = cli(&second, &["claude-code:moved", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("the tide tables"), "{text}");
    let out = cli(&second, &["annotations", "read"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Ask the harbour office"), "{text}");
    assert!(text.contains("tides"), "{text}");
    let live = json(&cli(&second, &["status", "--verify", "--json"]));
    let live = &live["verification"]["recovery"];
    assert_eq!(live["complete"], true, "{live}");
    drop(daemon);
    // A rescue machine need not have the service's time zone, client
    // directory, daemon or index.
    let out = command(&second)
        .env("TZ", "UTC0")
        .env_remove("XDG_RUNTIME_DIR")
        .args([
            "dev",
            "verify",
            second.archive().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let verified: polylogue_store::verify::Verification =
        serde_json::from_slice(&out.stdout).unwrap();
    let recovered = verified.recovery.unwrap();
    assert!(recovered.complete);
    assert_eq!(recovered.annotations, 2);
    assert_eq!(recovered.packs, 1);
    assert_eq!(recovered.purchases, 1);
    assert_eq!(recovered.query_vectors, 1);
    assert_eq!(recovered.deliveries, 2);
    assert_eq!(verified.counts.revisions, 1);
    let paths = polylogue_store::paths::HomePaths::of(second.archive());
    let db = polylogue_store::archive::open_read(&paths.authored_db()).unwrap();
    let counts: (i64, i64) = db.query_row(
        "SELECT count(*) FILTER (WHERE execution='historical'), (SELECT count(*) FROM delivery_event) FROM delivery",
        [], |row| Ok((row.get(0)?, row.get(1)?))).unwrap();
    assert_eq!(counts, (2, 1));
    let db = polylogue_store::archive::open_read(&paths.vectors_db()).unwrap();
    let paid: (i64, Vec<u8>) = db
        .query_row(
            "SELECT cost_nusd, vector FROM provider_call CROSS JOIN query_vector",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(paid, (140, vec![0, 0, 128, 63, 0, 0, 0, 0]));
    drop(db);

    // Every original blob is still readable. The pack cannot be called
    // complete once an outcome and its independent purchase are lost.
    for (path, table) in [
        (paths.authored_db(), "delivery_event"),
        (paths.vectors_db(), "provider_call"),
    ] {
        let db = polylogue_store::archive::open_write(&path, 1).unwrap();
        assert_eq!(db.execute(&format!("DELETE FROM {table}"), []).unwrap(), 1);
    }
    let out = cli(
        &second,
        &[
            "dev",
            "verify",
            second.archive().to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(5), "{out:?}");
    let lost: polylogue_store::verify::Verification = serde_json::from_slice(&out.stdout).unwrap();
    assert!(!lost.recovery.unwrap().complete);
    assert!(lost.problems.iter().any(|p| p.detail.contains("delivery")));
    assert!(lost.problems.iter().any(|p| p.subject == "provider_call"));
}

/// Use the production writers with a synthetic provider response. The
/// sending archive is stopped, so no network endpoint or credential exists.
fn later_effects(root: &Path) {
    use polylogue_model::user::{Delivery, UserWrite};
    use polylogue_store::vectors::{ProviderCall, Vectors};

    let (archive, _lock) = polylogue_store::Archive::open_or_create(root).unwrap();
    let writer = polylogue_store::Writer::start(&archive).unwrap();
    for complete in [false, true] {
        let body = Delivery {
            recipient_kind: "operator".into(),
            recipient_id: None,
            sender: polylogue_model::DeliverySender::Hook,
            event: polylogue_model::DeliveryEvent::Advice,
            cwd: None,
            text: format!("Later advice, delivered {complete}"),
            refs: vec![],
            left_out: vec![],
            read_position: None,
            channel: None,
            control: None,
            chat: None,
        };
        let request = polylogue_store::fixture::authored::operator_request(
            polylogue_store::user_writes::new_request_id(),
            if complete {
                UserWrite::Delivered(body)
            } else {
                UserWrite::Deliver(body)
            },
        );
        writer.sender().archive().user(request).unwrap();
    }
    let vectors = Vectors::writer(&archive, 256).unwrap();
    let receipt = ProviderCall {
        provider: "synthetic".into(),
        model: "model".into(),
        query: true,
        inputs: 1,
        tokens: 7,
        reported: true,
        free_allowance: 0,
        pico_usd_per_token: 20_000,
    };
    vectors
        .put_bought_query_vector(
            "synthetic/model/2/query/unit",
            "tides",
            &[1., 0.],
            Some(&receipt),
            &polylogue_model::WallClock::fixed(jiff::Timestamp::from_millisecond(6).unwrap()),
        )
        .unwrap();
}
