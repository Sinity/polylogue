use super::*;
use serde_json::json;

const THREAD: &str = "019b8d99-6900-7000-8000-0000000000a1";
const NAME: &str = "2026-12-20T10-00-00Z-0123456789ab.md";
const RECORD: &[u8] = b"# Codex conversation\n\n## User\n\nList the open tasks.\n";

fn description(session: &str, bytes: &[u8]) -> Json {
    use sha2::Digest as _;
    json!({
        "schema": "hosted-snapshot/1",
        "provider": "codex",
        "session_id": session,
        "retrieved_at": "2026-12-20T10:00:00Z",
        "digest": format!("sha256:{}", hex::encode(sha2::Sha256::digest(bytes))),
    })
}

/// A delivery directory with one record of `THREAD`, and where its
/// description goes.
struct Delivered {
    _root: tempfile::TempDir,
    record: PathBuf,
    description: PathBuf,
}

fn delivered() -> Delivered {
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("codex").join(THREAD);
    std::fs::create_dir_all(&directory).unwrap();
    let record = directory.join(NAME);
    std::fs::write(&record, RECORD).unwrap();
    Delivered {
        description: directory.join(format!("{NAME}.json")),
        record,
        _root: root,
    }
}

impl Delivered {
    fn describe(&self, description: &Json) -> Option<&'static str> {
        std::fs::write(&self.description, description.to_string()).unwrap();
        self.withheld()
    }

    /// Both files wait for the same reason.
    fn withheld(&self) -> Option<&'static str> {
        let reason = withheld(&self.record).unwrap();
        assert_eq!(withheld(&self.description).unwrap(), reason);
        reason
    }
}

#[test]
fn a_record_is_read_once_its_description_agrees_with_it() {
    let delivered = delivered();
    assert_eq!(
        withheld(&delivered.record).unwrap(),
        Some("its description has not arrived")
    );
    let agreeing = description(THREAD, RECORD);
    assert_eq!(delivered.describe(&agreeing), None);

    let other = "019b8d99-6900-7000-8000-0000000000b2";
    let mut other_provider = agreeing.clone();
    other_provider["provider"] = "claude".into();
    other_provider["session_id"] = "session_example0001".into();
    let mut later_version = agreeing.clone();
    later_version["schema"] = "hosted-snapshot/2".into();
    let mut undated = agreeing.clone();
    undated["retrieved_at"] = "yesterday".into();
    for (description, reason) in [
        (
            description(other, RECORD),
            "its description names another session",
        ),
        (other_provider, "its description names another session"),
        (
            description(THREAD, b"other bytes"),
            "its bytes are not those its description names",
        ),
        (
            later_version,
            "its description is in a version not read here",
        ),
        (undated, "its description lacks a required field"),
    ] {
        assert_eq!(delivered.describe(&description), Some(reason));
    }
    std::fs::write(&delivered.description, "{\"schema\":").unwrap();
    assert_eq!(delivered.withheld(), Some("its description is not JSON"));
    std::fs::write(&delivered.description, agreeing.to_string()).unwrap();
    std::fs::remove_file(&delivered.record).unwrap();
    assert_eq!(
        delivered.withheld(),
        Some("the file it describes is not there")
    );
}

#[test]
fn a_place_names_the_provider_the_session_and_the_record() {
    let place = |path: &str| {
        Place::of(Path::new(path)).map(|place| {
            (
                place.session.to_string(),
                place.format,
                place.name,
                place.describes,
            )
        })
    };
    let codex = format!("codex:{THREAD}");
    assert_eq!(
        place(&format!("/d/codex/{THREAD}/a.md")),
        Some((codex.clone(), Format::Export, "a.md".into(), false))
    );
    assert_eq!(
        place(&format!("/d/codex/{THREAD}/a.jsonl.json")),
        Some((codex, Format::Record, "a.jsonl".into(), true))
    );
    assert_eq!(
        place("/d/claude/session_example0001/a.jsonl"),
        Some((
            "claude-code:session_example0001".into(),
            Format::Transcript,
            "a.jsonl".into(),
            false
        ))
    );
    for path in [
        // A task's ID is not a thread's.
        "/d/codex/task_e_0123456789abcdef/a.md",
        "/d/claude/session_example0001/a.md",
        "/d/other/session_example0001/a.jsonl",
        "/d/claude/session_example0001/a.txt",
    ] {
        assert_eq!(place(path), None, "{path}");
    }
}

#[test]
fn a_description_is_kept_as_written_under_the_name_of_its_record() {
    let mut written = description(THREAD, RECORD);
    written["completeness"] = json!({"start": "complete", "end": "missing"});
    written["running"] = true.into();
    written["disconnected"] = false.into();
    written["client"] = json!({"name": "example-client", "version": "1.2.3"});
    written["later_key"] = "kept".into();
    let path = PathBuf::from(format!("/d/codex/{THREAD}/{NAME}.json"));
    let Some(Parse::Document(parser)) = open(&path) else {
        panic!("a description is a document");
    };
    let read = |bytes: &[u8]| crate::parse::run_document(&*parser, bytes).unwrap();
    let step = read(written.to_string().as_bytes());
    assert_eq!(
        step.counts.used,
        [(CLOUD_SNAPSHOT_EVENT.to_owned(), 1)].into()
    );
    let [row] = &step.output.events[..] else {
        panic!("one event");
    };
    assert_eq!(
        row.event.session.as_ref().unwrap().to_string(),
        format!("codex:{THREAD}")
    );
    assert_eq!(row.event.kind, CLOUD_SNAPSHOT_EVENT);
    let (name, snapshot) = Snapshot::of_event(&row.event.data).unwrap();
    assert_eq!(name, NAME);
    assert_eq!(row.event.data["description"], written);
    assert_eq!(snapshot.completeness.start, Extent::Complete);
    assert_eq!(snapshot.completeness.middle, Extent::Unknown);
    assert_eq!(snapshot.completeness.end, Extent::Missing);
    assert_eq!(snapshot.running, Some(true));
    assert_eq!(snapshot.disconnected, Some(false));
    assert_eq!(snapshot.client.as_deref(), Some("example-client 1.2.3"));

    // One about another session states nothing here.
    let other = description("019b8d99-6900-7000-8000-0000000000b2", RECORD);
    let step = read(other.to_string().as_bytes());
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    assert!(step.output.events.is_empty() && step.output.sessions.is_empty());
}

#[test]
fn markdown_keeps_repeated_sections_and_never_treats_code_as_a_prompt() {
    let parse = |text: &str| {
        let path = PathBuf::from(format!("/d/codex/{THREAD}/{NAME}"));
        let mut parser = open(&path).unwrap();
        crate::export::fixture::parse(&mut parser, text.as_bytes())
            .unwrap()
            .output
            .messages
    };
    let first = "# Codex conversation\n\n## User\n\nAgain\n\n## User\n\nAgain\n";
    let rows = parse(first);
    assert_eq!(rows.len(), 2);
    assert_ne!(rows[0].message.id, rows[1].message.id);
    let more = parse(&format!(
        "{first}\n## Assistant\n\n~~~text\n## User\n~~~\n\n## Activity\n\nRead a file\n"
    ));
    assert_eq!(more.len(), 4);
    assert_eq!(more[1].message.id, rows[1].message.id);
    assert_eq!(more[2].message.role, polylogue_model::Role::Assistant);
    assert_eq!(more[3].message.role, polylogue_model::Role::System);
    assert!(
        more.iter()
            .all(|row| row.message.at.is_none() && row.message.attrs["inferred_boundary"] == true)
    );
    assert!(parse("## User\n\nNot a Codex export").is_empty());
}
