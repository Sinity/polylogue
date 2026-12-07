use super::*;
use polylogue_store::fault::{self, Action};

#[test]
fn interrupted_import_keeps_committed_bytes_across_restart() {
    for point in ["segment.after_sync", "capture.after_commit"] {
        fault::clear();
        let home = ClaudeHome::new();
        let path = home.dir.path().join("manual.jsonl");
        let original = claude_user(
            "stored-user",
            "stored-session",
            &format!("synthetic capture at {point}"),
        );
        std::fs::write(&path, &original).unwrap();
        let hash = hashed_blobs::Hash::of(original.as_bytes());
        let committed = point == "capture.after_commit";
        {
            let (mut engine, _lock) = engine(&home, 64);
            fault::arm(point, "", Action::Fail, 0, 1);
            let report = engine
                .import_with_options(
                    std::slice::from_ref(&path),
                    &ImportOptions {
                        origin: Some("claude-code".into()),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(!report.work.errors.is_empty(), "{point}");
            assert_catalogued(&engine, &hash, committed);
            assert_eq!(
                home.count("SELECT count(*) AS n FROM inputs.revision"),
                i64::from(committed)
            );
            fault::clear();
        }
        std::fs::write(
            &path,
            claude_user(
                "replacement-user",
                "replacement-session",
                "synthetic replacement",
            ),
        )
        .unwrap();
        let (mut engine, _lock) = engine(&home, 64);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        if committed {
            assert_eq!(
                home.texts("stored-session"),
                [format!("synthetic capture at {point}")]
            );
        } else {
            assert_eq!(home.count("SELECT count(*) AS n FROM message"), 0);
        }
        let replacement = engine
            .import_with_options(
                std::slice::from_ref(&path),
                &ImportOptions {
                    origin: Some("claude-code".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            replacement.work.errors.is_empty(),
            "{:?}",
            replacement.work.errors
        );
        assert_eq!(home.texts("replacement-session"), ["synthetic replacement"]);
        assert_catalogued(&engine, &hash, committed);
    }
    fault::clear();
}
