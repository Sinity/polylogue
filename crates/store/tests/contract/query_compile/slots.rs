//! Several families in one single-value slot (each written first where the
//! other was not yet seen, then merged) are a conflict on every reader, and
//! one write or revision naming every head resolves them.
use super::*;
use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use polylogue_model::user::UserWrite;
use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, message_in};

fn count(fixture: &WriterArchive, text: &str) -> usize {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .query_rows(&compile(text, &opts(&[])).unwrap())
        .unwrap()
        .len()
}

#[test]
fn two_titles_written_apart_show_conflict_until_one_write_names_every_head() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        Session::new(
            SessionId::parse("claude-code:titled").unwrap(),
            SessionKind::Main,
        ),
        vec![message_in(
            "claude-code:titled",
            "claude-code:titled-prompt",
            Role::User,
            1000,
            vec![Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    // Two first titles for the same session, as two archives would each have
    // written them, both through the apply path.
    for title in ["From the laptop", "From the desktop"] {
        fixture.restore_note("title", None, Some(title), "session:claude-code:titled");
    }
    assert_eq!(
        count(&fixture, "annotations where kind:title conflict:true"),
        2
    );
    assert_eq!(count(&fixture, "sessions where has:conflict"), 1);
    // The next title written from a command revises every head of both.
    fixture
        .user(UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Title,
                key: None,
                value: Some(serde_json::json!("Settled")),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: polylogue_model::Reference::parse("session:claude-code:titled")
                        .unwrap(),
                }],
            }],
        })
        .unwrap();
    assert_eq!(
        count(&fixture, "annotations where kind:title conflict:true"),
        0
    );
    assert_eq!(count(&fixture, "annotations where kind:title"), 1);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = compile("annotations where kind:title | fields value", &opts(&[])).unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    for row in &mut rows {
        polylogue_store::query::execute::present(&program, row).unwrap();
    }
    assert_eq!(rows, [serde_json::json!({"value": "Settled"})]);
    assert_eq!(count(&fixture, "sessions where has:conflict"), 0);
}
