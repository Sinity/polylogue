use super::*;
use std::io::Write as _;
use std::path::Path;

/// One ChatGPT conversation with `turns` user messages, each its own node.
fn conversation(id: &str, turns: usize) -> serde_json::Value {
    let mut mapping = serde_json::Map::new();
    for turn in 0..turns {
        let node = format!("{id}-node-{turn}");
        mapping.insert(
            node.clone(),
            serde_json::json!({
                "id": node,
                "parent": (turn > 0).then(|| format!("{id}-node-{}", turn - 1)),
                "children": if turn + 1 < turns { vec![format!("{id}-node-{}", turn + 1)] } else { vec![] },
                "message": {
                    "id": format!("{id}-message-{turn}"),
                    "create_time": 1_700_000_000 + turn,
                    "author": {"role": "user"},
                    "content": {"content_type": "text", "parts": [format!("Synthetic turn {turn}")]},
                    "metadata": {}
                }
            }),
        );
    }
    serde_json::json!({
        "id": id,
        "title": format!("Synthetic {id}"),
        "current_node": format!("{id}-node-{}", turns - 1),
        "mapping": mapping,
    })
}

/// A ZIP export holding `conversations` as its `conversations.json`.
fn export(path: &Path, conversations: &[serde_json::Value]) {
    let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(&serde_json::to_vec(conversations).unwrap())
        .unwrap();
    zip.finish().unwrap();
}

/// Two cumulative exports (the second repeats the first's conversation and
/// adds one) and one long Claude Code session: the copies are the repeated
/// conversation's messages, each session is counted once by its distinct
/// messages, and nothing is left behind.
#[test]
fn a_census_counts_copies_across_cumulative_exports_and_a_long_session_in_its_band() {
    let home = polylogue_testkit::ClaudeHome::new();
    for turn in 0..120 {
        home.append(
            "long.jsonl",
            &polylogue_testkit::claude_user(&format!("u{turn}"), "long", "Synthetic long turn"),
        );
    }
    let first = home.dir.path().join("first.zip");
    let second = home.dir.path().join("second.zip");
    export(&first, &[conversation("kept", 2)]);
    export(
        &second,
        &[conversation("kept", 2), conversation("added", 3)],
    );
    let base = Config::new(
        home.home.clone(),
        BTreeMap::new(),
        "synthetic-machine".into(),
        "synthetic-host".into(),
        1,
        polylogue_model::WallClock::fixed("2026-11-29T12:00:00Z".parse().unwrap()),
    )
    .unwrap();
    let census = census(std::slice::from_ref(&home.home), &[first, second], &base, 2).unwrap();
    assert!(census.refused.is_empty(), "{:?}", census.refused);

    let chatgpt = &census.origins["chatgpt"];
    assert_eq!(chatgpt.members, 2);
    assert_eq!(chatgpt.files, 0);
    assert_eq!(chatgpt.failed_inputs, 0);
    assert_eq!(chatgpt.rows.messages, 2 + 2 + 3);
    assert_eq!(chatgpt.copies, 2);
    assert_eq!(chatgpt.sessions.count, 2);
    assert_eq!(chatgpt.sessions.messages, 5);
    assert_eq!(chatgpt.sessions.max, 3);
    assert_eq!(chatgpt.sessions.bands[0].sessions, 2);
    assert_eq!(chatgpt.sessions.bands[0].messages, 5);
    assert!(chatgpt.searchable_chars > 0);
    assert!(chatgpt.text_bytes > 0);
    assert_eq!(chatgpt.rows.transcript_lines, None);

    let claude = &census.origins["claude-code"];
    assert_eq!(claude.files, 1);
    assert_eq!(claude.rows.messages, 120);
    assert_eq!(claude.copies, 0);
    assert_eq!(claude.sessions.count, 1);
    assert_eq!(claude.sessions.max, 120);
    assert_eq!(
        claude.sessions.bands[2].messages_per_session,
        "101 to 1,000"
    );
    assert_eq!(claude.sessions.bands[2].sessions, 1);
    assert_eq!(claude.records, 120);

    assert!(
        census
            .notes
            .iter()
            .any(|note| note.contains("not measured"))
    );
    assert!(census.notes.iter().any(|note| note.contains("probability")));
}
