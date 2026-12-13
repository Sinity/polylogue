use polylogue_store::archive::writer::agreement::{Agreement, recorded};
use polylogue_testkit::{ClaudeHome, claude_user};
use std::{collections::BTreeMap, fs};

#[test]
fn file_rewrites_record_the_longest_shared_prefix() {
    let home = ClaudeHome::new();
    let path = home.file("agreement.jsonl");

    // Each line has 127 bytes of JSON and newline with a three-digit ID,
    // plus 897 bytes of text. The original has 200 × 1,024 = 204,800 bytes.
    let text = "a".repeat(897);
    let original: String = (0..200)
        .map(|n| claude_user(&format!("{n:03}"), "agreement", &text))
        .collect();
    assert_eq!(original.len(), 204_800);

    // Shorten to 100 lines and change byte 97 × 1,024 + 672 = 100,000,
    // inside the text of line 98. The change is 2,400 bytes from the new
    // end, so restoring the original changes the stored tail as it grows.
    let mut rewritten = original[..102_400].to_owned();
    rewritten.replace_range(100_000..100_001, "b");
    // JSON allows leading space. The earlier versions all start with `{`.
    let different = format!(" {}", &original[..1_024]);

    let (mut engine, _lock) = home.engine(1 << 20);
    for bytes in [&original, &rewritten, &original, &different] {
        fs::write(&path, bytes).unwrap();
        assert_eq!(engine.run_until_idle().unwrap().errors, []);
    }

    let input = home
        .read(|reader| {
            reader.known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
        })
        .expect("the engine stored the watched file");
    // The typed agreement reader names the inputs database as `inputs`.
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute(
        "ATTACH DATABASE ?1 AS inputs",
        [engine.archive.paths().inputs_db().to_str().unwrap()],
    )
    .unwrap();
    let agreements = recorded(&conn, &input.input_id).unwrap();
    let no_agreement = Agreement {
        begins_like: None,
        agrees_to: 0,
    };
    assert_eq!(
        agreements.0,
        BTreeMap::from([
            (1, no_agreement),
            (
                2,
                Agreement {
                    begins_like: Some(1),
                    agrees_to: 100_000,
                },
            ),
            // Version 3 is exactly version 1: it continues chain 1 with a
            // revision and starts no chain. Chains are numbered by the
            // revision that starts them.
            (4, no_agreement),
        ]),
        "stored agreement for the four file versions"
    );
}

#[test]
fn transcript_and_store_compose_the_same_copied_prefix() {
    use polylogue_model::read::{CompositionPart, EntryKind};
    use polylogue_testkit::{Morrow, MorrowSet, session};
    let archive = Morrow::build(MorrowSet::Main);
    let pool = archive.reads();
    let reader = pool.reader().unwrap();
    let id = session(4);
    let mut expected = Vec::new();
    let selection = reader.select_messages(&id, true).unwrap();
    selection
        .visit(Default::default(), |message| {
            expected.push(message.id.clone());
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    let (mut parts, parents, unstored) = reader.parent_parts(&id).unwrap();
    assert!(parents.issues.is_empty());
    assert!(!unstored);
    parts.push(CompositionPart {
        session: id.clone(),
        start: 0,
        end: reader.item_state(&id).unwrap().unwrap().entries as usize,
        inherited: false,
        inherited_branch: None,
        joined_by: None,
    });
    let mut actual = Vec::new();
    for part in parts {
        let items = reader.item_index(&part.session).unwrap().unwrap();
        for entry in &items.entries[part.start..part.end] {
            if entry.kind == EntryKind::Header {
                actual.push(entry.key.message().unwrap().clone());
            }
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 29);
}
