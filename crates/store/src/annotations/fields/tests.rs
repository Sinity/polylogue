use super::*;
use crate::{Archive, ReadPool, writer::Writer};
use polylogue_model::{
    Origin,
    annotation::NewAnnotation,
    authorship::{Author, Authorship, Channel},
    user::UserWrite,
};
use serde_json::json;

struct Answered {
    _dir: tempfile::TempDir,
    _archive: Archive,
    _lock: crate::ArchiveLock,
    writer: Writer,
    reads: ReadPool,
    written: std::cell::Cell<u32>,
}

impl Answered {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        let reads = ReadPool::open(&archive).unwrap();
        Self {
            _dir: dir,
            _archive: archive,
            _lock: lock,
            writer,
            reads,
            written: Default::default(),
        }
    }

    fn write(&self, author: &str, annotations: Vec<NewAnnotation>) -> String {
        self.written.set(self.written.get() + 1);
        let id = format!("write-{}", self.written.get());
        let mut request = crate::fixture::authored::operator_request(
            id.clone(),
            UserWrite::Assert { annotations },
        );
        if author != "operator" {
            request.authorship = Authorship {
                author: Author::AgentOrigin(Origin::new(author).unwrap()),
                via: Channel::Mcp,
            };
        }
        self.writer.archive().user(request).unwrap();
        id
    }

    fn word(&self, instruction: &str, meaning: Option<&str>) {
        let mut value = json!({
            "type":"enum","values":["yes","no"],"on":["sessions"],"instruction":instruction
        });
        if let Some(meaning) = meaning {
            value["meaning"] = meaning.into();
        }
        self.write(
            "operator",
            vec![NewAnnotation {
                kind: AnnotationKind::Field,
                key: Some("work/done".into()),
                value: Some(value),
                valid_until: None,
                links: vec![],
            }],
        );
    }

    fn say(&self, author: &str, session: &str, value: polylogue_model::Json) -> String {
        self.write(author, vec![answer(session, value)])
    }

    /// The settled answer for `session`, and why it stands so.
    fn settled(&self, session: &str) -> (Option<String>, String) {
        let cells = format!("c.field='work/done' AND c.target='session:codex:{session}'");
        let reader = self.reads.reader().unwrap();
        reader
            .conn()
            .unwrap()
            .query_row(
                &format!("SELECT {}, {}", settled(&cells), standing(&cells)),
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap()
    }
}

fn answer(session: &str, value: polylogue_model::Json) -> NewAnnotation {
    NewAnnotation {
        kind: AnnotationKind::Value,
        key: Some("work/done".into()),
        value: Some(value),
        valid_until: None,
        links: vec![NewAnnotationLink {
            role: LinkRole::About,
            reference: Reference::parse(&format!("session:codex:{session}")).unwrap(),
        }],
    }
}

fn yes() -> polylogue_model::Json {
    json!({"value":"yes"})
}
fn no() -> polylogue_model::Json {
    json!({"value":"no"})
}

#[test]
fn the_operators_answer_settles_what_others_disagree_on() {
    let archive = Answered::new();
    archive.word("Is it done?", None);
    let settled = |answer: Option<&str>, why: &str| (answer.map(str::to_owned), why.to_owned());
    assert_eq!(archive.settled("a"), settled(None, "not_asked"));
    archive.say("codex", "a", json!({"abstain":"cut off"}));
    assert_eq!(archive.settled("a"), settled(None, "cannot_say"));
    archive.say("claude-code", "a", yes());
    assert_eq!(archive.settled("a"), settled(Some("yes"), "answered"));
    archive.say("codex", "a", no());
    assert_eq!(archive.settled("a"), settled(None, "disagree"));
    archive.say("operator", "a", no());
    assert_eq!(archive.settled("a"), settled(Some("no"), "answered"));
    archive.say("operator", "a", json!({"abstain":"unclear"}));
    assert_eq!(archive.settled("a"), settled(None, "cannot_say"));
}

#[test]
fn an_answer_under_another_meaning_no_longer_counts() {
    let archive = Answered::new();
    archive.word("Is it done?", None);
    archive.say("codex", "a", yes());
    archive.word("Is it finished?", Some("same"));
    assert_eq!(archive.settled("a").1, "answered");
    archive.word("Is it merged?", Some("changed"));
    assert_eq!(archive.settled("a"), (None, "earlier_wording".into()));
    archive.say("codex", "a", yes());
    assert_eq!(archive.settled("a").1, "answered");
}

#[test]
fn rebuilding_the_lookup_gives_the_same_rows() {
    let archive = Answered::new();
    archive.word("Is it done?", None);
    archive.say("codex", "a", yes());
    archive.say("claude-code", "a", no());
    archive.say("codex", "b", json!({"abstain":"cut off"}));
    archive.word("Is it merged?", Some("changed"));
    archive.say("codex", "a", no());
    let reader = archive.reads.reader().unwrap();
    let source = reader.conn().unwrap();
    let path: String = source
        .query_row(
            "SELECT file FROM pragma_database_list WHERE name='authored'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    drop(reader);
    let copy = tempfile::NamedTempFile::new().unwrap();
    std::fs::remove_file(copy.path()).unwrap();
    Connection::open(&path)
        .unwrap()
        .execute("VACUUM INTO ?1", [copy.path().to_str().unwrap()])
        .unwrap();
    let rebuilt = crate::authored_records::test_db::archive();
    rebuilt.execute_batch("DETACH authored").unwrap();
    rebuilt
        .execute("ATTACH ?1 AS authored", [copy.path().to_str().unwrap()])
        .unwrap();
    let rows = |conn: &Connection| -> Vec<String> {
        conn.prepare(
            "SELECT json_array(field,target,annotation,author,state,value)
             FROM authored.value_cell ORDER BY field,target,annotation",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
    };
    let kept = rows(&rebuilt);
    assert_eq!(kept.len(), 3, "{kept:?}");
    rebuilt
        .execute("DELETE FROM authored.value_cell", [])
        .unwrap();
    let roots: Vec<String> = rebuilt
        .prepare("SELECT DISTINCT root FROM authored.annotation")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    refresh(&rebuilt, &roots).unwrap();
    assert_eq!(rows(&rebuilt), kept);
}
