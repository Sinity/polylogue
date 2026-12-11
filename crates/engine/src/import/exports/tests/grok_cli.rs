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
                "foreign",
                "{\"type\":\"configuration\",\"content\":\"not a turn\"}\n".to_owned(),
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
            assert_eq!(report.refused.len(), 1, "{report:?}");
            assert_eq!(report.refused[0].path, paths[3]);
            assert!(report.work.errors.is_empty(), "{report:?}");
            assert_eq!(report.record_outcomes.len(), 1, "{report:?}");
            assert_eq!(report.record_outcomes[0].path, paths[0]);
            assert_eq!(report.record_outcomes[0].records.counts.unreadable, 1);
        }

        let reader = e.reads.reader().unwrap();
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
                    "SELECT p.used, p.unreadable FROM parse_state p
                     JOIN input_key i ON p.input_pk=i.pk
                     WHERE i.origin='grok-cli' ORDER BY p.unreadable",
                    &[],
                )
                .unwrap(),
            [
                json!({"used":1,"unreadable":0}),
                json!({"used":1,"unreadable":0}),
                json!({"used":1,"unreadable":1}),
            ]
        );
    }
}
