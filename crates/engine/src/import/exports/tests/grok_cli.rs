use super::*;

#[test]
fn grok_history_admission_uses_valid_records_beyond_the_first_line_and_field() {
    for (live, named) in [(true, false), (false, false), (false, true)] {
        let w = ClaudeHome::new();
        let base = if live { &w.home } else { w.dir.path() };
        let root = base.join(".grok/sessions/%2Fexample");
        let long_prompt = "a".repeat(16 * 1024);
        let files = [
            (
                "damaged",
                format!(
                    "{{{}\n{{\"type\":\"user\",\"content\":\"recovered question\"}}\n",
                    "x".repeat(16 * 1024)
                ),
            ),
            (
                "reordered",
                format!("{{\"content\":\"{long_prompt}\",\"type\":\"user\"}}\n"),
            ),
            (
                "clean",
                "{\"type\":\"user\",\"content\":\"ordinary question\"}\n".to_owned(),
            ),
            (
                "future",
                "{\"type\":\"future_event\",\"content\":\"future evidence\"}\n".to_owned(),
            ),
            (
                "foreign",
                "{\"category\":\"configuration\",\"content\":\"not a turn\"}\n".to_owned(),
            ),
        ];
        let paths: Vec<_> = files
            .iter()
            .map(|(id, bytes)| {
                let path = root.join(id).join("chat_history.jsonl");
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(&path, bytes).unwrap();
                path
            })
            .collect();

        let (mut e, _lock) = engine(&w, 64 * 1024);
        if live {
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        } else {
            let report = e
                .import_with_options(
                    &paths,
                    &crate::ImportOptions {
                        origin: named.then(|| "grok-cli".into()),
                        ..Default::default()
                    },
                )
                .unwrap();
            let classification = |path: &std::path::Path| {
                report
                    .members
                    .iter()
                    .find(|member| member.path == path)
                    .and_then(|member| member.origin.as_deref())
            };
            for path in &paths[..4] {
                assert!(report.imported.contains(path), "{report:?}");
                assert_eq!(classification(path), Some("grok-cli"), "{path:?}");
            }
            let foreign = &paths[4];
            if named {
                assert_eq!(report.refused.len(), 1, "{report:?}");
                assert_eq!(&report.refused[0].path, foreign);
                assert!(!report.imported.contains(foreign), "{report:?}");
            } else {
                assert!(report.refused.is_empty(), "{report:?}");
                assert!(report.imported.contains(foreign), "{report:?}");
                assert_eq!(classification(foreign), Some("pi"));
            }
            assert!(report.work.errors.is_empty(), "{report:?}");
            assert_eq!(report.record_outcomes.len(), 2, "{report:?}");
            let outcome = |path: &std::path::Path| {
                &report
                    .record_outcomes
                    .iter()
                    .find(|row| row.path == path)
                    .unwrap()
                    .records
            };
            assert_eq!(outcome(&paths[0]).counts.unreadable, 1);
            assert_eq!(
                outcome(&paths[3]).skipped_reasons["future_event: record type future_event"],
                1
            );
        }

        let reader = e.reads.reader().unwrap();
        let foreign = polylogue_model::SessionId::parse("grok-cli:foreign").unwrap();
        assert!(reader.session(&foreign).unwrap().is_none());
        for (id, expected) in [
            ("damaged", "recovered question"),
            ("reordered", long_prompt.as_str()),
            ("clean", "ordinary question"),
        ] {
            let sid = polylogue_model::SessionId::parse(&format!("grok-cli:{id}")).unwrap();
            let messages = reader.messages(&sid, false).unwrap();
            assert_eq!(messages.len(), 1, "{sid}, live={live}");
            assert_eq!(messages[0].text(), expected);
        }
        assert_eq!(
            reader
                .query(
                    "SELECT p.used, p.skipped, p.unreadable FROM parse_state p
                     JOIN input_key i ON p.input_pk=i.pk
                     WHERE i.origin='grok-cli' ORDER BY p.used, p.unreadable",
                    &[],
                )
                .unwrap(),
            [
                json!({"used":0,"skipped":1,"unreadable":0}),
                json!({"used":1,"skipped":0,"unreadable":0}),
                json!({"used":1,"skipped":0,"unreadable":0}),
                json!({"used":1,"skipped":0,"unreadable":1}),
            ]
        );
    }
}
