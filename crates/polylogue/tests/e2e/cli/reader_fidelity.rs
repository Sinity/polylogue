use super::claude_account_text::{import_report, joined_items_with_options, reading};
use super::*;
use serde_json::json;

#[test]
fn indexed_branches_and_provider_sources_survive_cli_reading() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("conversations.json");
    let reply = |id: &str, body: &str, metadata: serde_json::Value| {
        json!({
            "id":id,"parent":"ask","children":[],"message":{
                "id":id,"author":{"role":"assistant"},"create_time":1700000001,
                "content":{"content_type":"text","parts":[body]},"metadata":metadata
            }
        })
    };
    let capture = json!([{"id":"study","title":"Synthetic study","current_node":"active","mapping":{
        "ask":{"id":"ask","parent":null,"children":["discarded","active"],"message":{
            "id":"ask","author":{"role":"user"},"create_time":1700000000,
            "content":{"content_type":"text","parts":["Which account?"]},"metadata":{}
        }},
        "discarded":reply("discarded","Earlier account",json!({})),
        "active":reply("active","Revised account",json!({
            "content_references":[{"type":"grouped_webpages","items":[
                {"title":"Research report","url":"https://example.org/report","snippet":"unshown metadata"},
                {"title":"Unsafe example","url":"javascript:alert(1)"}
            ]}],
            "citations":[{"metadata":{"title":"Field notes","url":"https://example.org/notes"}}]
        }))
    }}]);
    std::fs::write(&source, serde_json::to_vec(&capture).unwrap()).unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let imported = cli(&env, &["--json", "import", source.to_str().unwrap()]);
    let _ = import_report(&env, &imported);
    let target = "session:chatgpt:study";
    let all = reading(&env, target, &["--show", "branches"]);
    assert_eq!(
        joined_items_with_options(&env, target, "240", &["--show", "branches"]),
        all.document.items
    );
    let discarded: Vec<_> = all
        .document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::MessageHeader { header }
                if matches!(
                    header.branch,
                    polylogue_model::read::BranchState::Abandoned { .. }
                ) =>
            {
                Some(item.source.reference.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(discarded, ["message:chatgpt:discarded"]);
    assert!(all.document.items.iter().any(|item| item.source.reference == "message:chatgpt:active"
        && matches!(&item.kind, polylogue_model::read::ItemKind::MessageHeader { header } if matches!(header.branch, polylogue_model::read::BranchState::Active))));
    for args in [
        vec![target, "read", "--show", "branches"],
        vec!["message:chatgpt:discarded", "read"],
    ] {
        let out = cli(&env, &args);
        assert!(out.status.success(), "{out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            text.contains("abandoned branch") && text.contains("Earlier account"),
            "{text}"
        );
    }
    for view in ["transcript", "dialogue"] {
        for format in ["terminal", "html"] {
            let out = cli(&env, &[target, "read", "--view", view, "--format", format]);
            assert!(out.status.success(), "{out:?}");
            let text = String::from_utf8(out.stdout).unwrap();
            for label in [
                "Research report",
                "https://example.org/report",
                "Field notes",
                "https://example.org/notes",
            ] {
                assert!(text.contains(label), "{view} {format}: {text}");
            }
            assert!(!text.contains("Earlier account") && !text.contains("unshown metadata"));
            if format == "html" {
                assert!(text.contains("href=\"https://example.org/report\""));
                assert!(!text.contains("href=\"javascript:"));
            }
        }
    }
}
