//! A search never says that nothing matches while results it covers keep
//! words it did not read.
use super::*;
use polylogue_model::{OutputFile, SessionId, ToolOutcome};

fn archive(files: &[(&str, Option<&str>)]) -> WriterArchive {
    let mut w = WriterArchive::new();
    for (name, file) in files {
        let id = SessionId::parse(name).unwrap();
        let result = Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("call".into()),
            outcome: ToolOutcome::Ok,
            output: Some("the opening lines".into()),
            data: None,
            attachments: Vec::new(),
            output_file: file.map(|file| {
                Box::new(OutputFile {
                    session: id.clone(),
                    name: file.into(),
                })
            }),
        };
        w.write_session(
            Session::new(id, SessionKind::Main),
            vec![message_in(
                name,
                &format!("{name}-result"),
                Role::User,
                OCT1,
                vec![result],
            )],
        );
    }
    w
}

#[test]
fn words_only_in_an_output_file_leave_the_answer_incomplete() {
    let w = archive(&[
        ("test:kept", Some("a.txt")),
        ("test:kept-too", Some("b.txt")),
        ("test:whole", None),
    ]);
    let unread = "2 tool results in the archive name output files the archive does not hold; a search reads only the parts in the transcripts";
    let v = q(&w, "messages where output:\"closing lines\"");
    assert_eq!(v["outcome"], "incomplete", "{v}");
    assert_eq!(v["incomplete"], json!([unread]));
    let v = q(
        &w,
        "messages where session:test:kept output:\"closing lines\"",
    );
    assert_eq!(v["outcome"], "incomplete", "{v}");
    assert_eq!(
        v["incomplete"],
        json!([
            "1 tool result in this session names an output file the archive does not hold; a search reads only the part in the transcript"
        ])
    );
    // This session's results hold all they returned.
    let v = q(
        &w,
        "messages where session:test:whole output:\"closing lines\"",
    );
    assert_eq!(v["outcome"], "empty", "{v}");
    // Rows stand; the note says what else could match.
    let v = q(&w, "messages where output:\"opening lines\"");
    assert_eq!(v["outcome"], "rows", "{v}");
    assert_eq!(v["rows"].as_array().unwrap().len(), 3);
    assert!(
        v["notes"].as_array().unwrap().contains(&json!(unread)),
        "{v}"
    );
}

#[test]
fn words_nowhere_are_an_empty_answer_when_every_output_was_read() {
    let w = archive(&[("test:whole", None)]);
    let v = q(&w, "messages where output:\"closing lines\"");
    assert_eq!(v["outcome"], "empty", "{v}");
    assert_eq!(v["incomplete"], json!([]));
}

/// Stores the output file `name` of session `test:kept`'s tool beside its
/// transcript, `held` bytes of it already being there. As in a capture, an
/// append at the known path records no observation.
fn keep(w: &WriterArchive, name: &str, held: &str, more: impl AsRef<[u8]>) {
    let more = more.as_ref();
    let path = format!("/home/user/.claude/projects/-work/kept/tool-results/{name}");
    w.store_step(polylogue_store::fixture::writer::SourceStep {
        input: &format!("file-{name}"),
        format: "claude-code-side",
        change: if held.is_empty() {
            polylogue_store::Change::First
        } else {
            polylogue_store::Change::Appended {
                from: held.len() as u64,
            }
        },
        observation: held
            .is_empty()
            .then(|| polylogue_store::fixture::writer::seen("m", &path, OCT1)),
        bytes: more,
        length: (held.len() + more.len()) as u64,
    });
    w.writer.flush().unwrap();
}

fn result_of(file: &str) -> Vec<Message> {
    let id = SessionId::parse("claude-code:kept").unwrap();
    vec![message_in(
        "claude-code:kept",
        "claude-code:kept-result",
        Role::User,
        OCT1,
        vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("call".into()),
            outcome: ToolOutcome::Ok,
            output: Some("the opening lines".into()),
            data: None,
            attachments: Vec::new(),
            output_file: Some(Box::new(OutputFile {
                session: id,
                name: file.into(),
            })),
        }],
    )]
}

fn kept() -> Session {
    Session::new(
        SessionId::parse("claude-code:kept").unwrap(),
        SessionKind::Main,
    )
}

#[test]
fn a_search_reads_the_whole_file_whichever_comes_first() {
    let whole = "the opening lines\nmany more\nthe closing lines";
    for file_first in [true, false] {
        let mut w = WriterArchive::new();
        if file_first {
            keep(&w, "a.txt", "", whole);
        }
        w.write_session(kept(), result_of("a.txt"));
        if !file_first {
            let v = q(&w, "messages where output:\"closing lines\"");
            assert_eq!(v["outcome"], "incomplete", "{v}");
            keep(&w, "a.txt", "", whole);
        }
        let v = q(&w, "messages where output:\"closing lines\"");
        assert_eq!(v["outcome"], "rows", "file first: {file_first}: {v}");
        assert_eq!(v["rows"].as_array().unwrap().len(), 1);
        assert!(v["rows"][0].to_string().contains("closing lines"), "{v}");
        // Everything was read, so words that stand nowhere are absent.
        let v = q(&w, "messages where output:\"no such words\"");
        assert_eq!(v["outcome"], "empty", "{v}");
    }
}

#[test]
fn a_file_that_grew_is_read_again() {
    let mut w = WriterArchive::new();
    w.write_session(kept(), result_of("a.txt"));
    keep(&w, "a.txt", "", "the first half\n");
    let v = q(&w, "messages where output:\"second half\"");
    assert_eq!(v["outcome"], "empty", "{v}");
    keep(&w, "a.txt", "the first half\n", "the second half\n");
    for words in ["first half", "second half"] {
        let v = q(&w, &format!("messages where output:\"{words}\""));
        assert_eq!(v["outcome"], "rows", "{v}");
    }
}

#[test]
fn a_very_long_file_is_read_in_part_and_the_answer_says_so() {
    let mut w = WriterArchive::new();
    w.write_session(kept(), result_of("a.txt"));
    // Longer than the 8 MiB that a search reads of a file.
    let mut long = String::from("the first words\n");
    long.push_str(&format!("{}\n", "x".repeat(1_023)).repeat(9 * 1024));
    long.push_str("the closing lines\n");
    keep(&w, "a.txt", "", &long);
    let said =
        "1 tool result in the archive has an output file of which a search reads only a part";
    let v = q(&w, "messages where output:\"first words\"");
    assert_eq!(v["outcome"], "rows", "{v}");
    assert!(v["notes"].as_array().unwrap().contains(&json!(said)), "{v}");
    let v = q(&w, "messages where output:\"closing lines\"");
    assert_eq!(v["outcome"], "incomplete", "{v}");
    assert_eq!(v["incomplete"], json!([said]));
}

#[test]
fn a_file_that_is_not_text_is_not_read_and_the_answer_says_so() {
    let mut w = WriterArchive::new();
    w.write_session(kept(), result_of("a.bin"));
    keep(&w, "a.bin", "", b"\x7fELF\0\0 closing lines");
    let v = q(&w, "messages where output:\"opening lines\"");
    assert_eq!(v["outcome"], "rows", "{v}");
    let v = q(&w, "messages where output:\"closing lines\"");
    assert_eq!(v["outcome"], "incomplete", "{v}");
    assert_eq!(
        v["incomplete"],
        json!([
            "1 tool result in the archive has an output file that is not text, which a search does not read"
        ])
    );
}
