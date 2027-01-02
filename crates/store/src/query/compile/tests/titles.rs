//! One displayed title everywhere: the authored title, else the recorded
//! one, else the derived one; a conflict shows every current value.
use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::SessionId;
use polylogue_model::{Block, Role, Session, SessionKind, Title, TitleSource};

/// One session whose source records its title.
fn fixture() -> WriterArchive {
    let mut fixture = WriterArchive::new();
    fixture.write_session(
        Session {
            title: Some(Title {
                text: "Recorded title".into(),
                source: TitleSource::Generated,
            }),
            ..Session::new(
                SessionId::parse("claude-code:titled").unwrap(),
                SessionKind::Main,
            )
        },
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
    fixture
}

/// The title as the list, the `title` field, a single read and the SQL view
/// each give it.
fn shown_titles(fixture: &WriterArchive) -> [String; 4] {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = compile("sessions", &opts()).unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    crate::query::execute::present(&program, &mut rows[0]).unwrap();
    let listed = rows[0]["title"].as_str().unwrap().to_owned();
    let program = compile("sessions | fields id, title", &opts()).unwrap();
    let mut rows = reader.query_rows(&program).unwrap();
    crate::query::execute::present(&program, &mut rows[0]).unwrap();
    let field = rows[0]["title"].as_str().unwrap().to_owned();
    let read = reader
        .display_title(&SessionId::parse("claude-code:titled").unwrap())
        .unwrap()
        .unwrap();
    let view: String = reader
        .conn()
        .unwrap()
        .query_row("SELECT title FROM v1_sessions", [], |row| row.get(0))
        .unwrap();
    [listed, field, read, view]
}

fn matches(fixture: &WriterArchive, text: &str) -> usize {
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .query_rows(&compile(text, &opts()).unwrap())
        .unwrap()
        .len()
}

#[test]
fn authored_title_wins_in_list_read_and_title_field() {
    let fixture = fixture();
    fixture.writer.summarize().unwrap();
    let db = crate::archive::open_write(&fixture.archive.index_db(), 64).unwrap();
    db.execute_batch(
        "UPDATE summary_state SET version='old' WHERE name='title';
                      UPDATE session SET prompt_title='Obsolete prompt',title=NULL,title_source=NULL",
    )
    .unwrap();
    let id = SessionId::parse("claude-code:titled").unwrap();
    assert_eq!(
        fixture
            .reads()
            .unwrap()
            .reader()
            .unwrap()
            .display_title(&id)
            .unwrap(),
        None
    );
    db.execute(
        "UPDATE session SET title='Recorded title', title_source='generated'",
        [],
    )
    .unwrap();
    drop(db);
    assert_eq!(
        shown_titles(&fixture),
        ["Recorded title"; 4].map(String::from)
    );
    fixture.note(
        "title",
        None,
        Some("Authored title"),
        "session:claude-code:titled",
    );
    assert_eq!(
        shown_titles(&fixture),
        ["Authored title"; 4].map(String::from)
    );
    assert_eq!(matches(&fixture, "sessions where title:authored"), 1);
    assert_eq!(matches(&fixture, "sessions where title:recorded"), 0);
}

#[test]
fn conflicting_authored_titles_are_both_shown() {
    let fixture = fixture();
    // Two first titles for one session, as two archives each write one.
    for title in ["Second view", "First view"] {
        fixture.restore_note("title", None, Some(title), "session:claude-code:titled");
    }
    assert_eq!(
        shown_titles(&fixture),
        ["First view | Second view"; 4].map(String::from)
    );
    assert_eq!(matches(&fixture, "sessions where title:second"), 1);
}

/// Naming a unit's own fields in a last `fields` stage asks for what the
/// listing's `fields` asks for, and reads its rows the same way: a page of
/// keys, then those rows.
#[test]
fn a_last_fields_stage_reads_a_page_like_the_listings_fields() {
    let mut listed = opts();
    listed.fields = vec!["id".into(), "tool".into()];
    for (stages, listing) in [
        ("| fields id, tool", ""),
        ("| fields id, tool | limit 5", "| limit 5"),
        (
            "| sort by tool | limit 5 | fields id, tool",
            "| sort by tool | limit 5",
        ),
    ] {
        let source = "tool_calls where command:cargo";
        let written = compile(&format!("{source} {stages}"), &opts()).unwrap();
        let asked = compile(&format!("{source} {listing}"), &listed).unwrap();
        assert!(asked.statements.hydration.is_some());
        assert_eq!(written.statements, asked.statements, "{stages}");
        assert_eq!(written.columns, asked.columns, "{stages}");
    }
    // An expression is a column of its own: its rows are computed.
    let computed = compile("tool_calls | fields text(id) as id", &opts()).unwrap();
    assert!(computed.statements.hydration.is_none());
}
