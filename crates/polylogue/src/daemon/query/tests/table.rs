//! Query lines and their answers, written by hand, over a small archive:
//! one the real engine built from tools' files, or one of the shared
//! fixtures. [`check`] also reads each answer in pages of every size and as
//! a kept result: it is one answer whichever way it is read.

use super::language::save_definition;
use super::*;
use polylogue_engine::Engine;
use polylogue_store::{ArchiveLock, ReadPool};
use polylogue_testkit::schedule::{Schedule, deliver};
use polylogue_testkit::{ClaudeHome, File, claude_assistant, claude_file, claude_user};

enum Gives {
    /// Rows with these IDs, in this order; a fixture's session by its
    /// number.
    Ids(&'static [&'static str]),
    /// The same in an order the line does not state.
    AnyOrder(&'static [&'static str]),
    /// Rows holding these cells, in this order.
    Cells(Value),
    /// This failure code.
    Fails(&'static str),
}
use Gives::{AnyOrder, Cells, Fails, Ids};

/// An archive to ask, and to keep results in.
trait Asked {
    fn pool(&self) -> ReadPool;
    fn keep(&self, id: &str, query: &str, rows: &Value);
}

impl Asked for WriterArchive {
    fn pool(&self) -> ReadPool {
        self.reads().unwrap()
    }

    fn keep(&self, id: &str, query: &str, rows: &Value) {
        self.keep_result(id, query, &rows.to_string());
    }
}

/// An archive the real engine built from tools' files.
struct Ingested {
    engine: Engine,
    _lock: ArchiveLock,
    home: ClaudeHome,
}

impl Ingested {
    fn new(files: &[File]) -> Self {
        let home = ClaudeHome::new();
        let (engine, _lock) = deliver(&home, files, &Schedule::whole(files));
        Self {
            engine,
            _lock,
            home,
        }
    }
}

impl Asked for Ingested {
    fn pool(&self) -> ReadPool {
        self.home.reads()
    }

    fn keep(&self, id: &str, query: &str, rows: &Value) {
        let save = polylogue_model::user::Save {
            origin: None,
            name: None,
            query: query.into(),
            denominator: None,
            rows_json: rows.to_string(),
            read_position: "{}".into(),
            watch: None,
            outcomes: None,
        };
        let save = polylogue_store::fixture::authored::operator_request(
            id.into(),
            polylogue_model::user::UserWrite::Save(Box::new(save)),
        );
        self.engine
            .writer()
            .archive()
            .user(save)
            .expect("keep the result");
    }
}

fn sized<'a>(text: &'a str, size: u64, cursor: Option<&'a str>) -> QueryRequest<'a> {
    QueryRequest {
        page_size: Some(size),
        cursor,
        ..ask(text)
    }
}

/// Tries every line, and fails once with those that gave something else.
fn check(archive: &impl Asked, lines: &[(&str, Gives)]) {
    let wrong: Vec<&str> = lines
        .iter()
        .enumerate()
        .filter(|(n, (text, gives))| {
            let line = std::panic::AssertUnwindSafe(|| check_line(archive, *n, text, gives));
            std::panic::catch_unwind(line).is_err()
        })
        .map(|(_, (text, _))| *text)
        .collect();
    assert!(wrong.is_empty(), "wrong, each shown above: {wrong:#?}");
}

fn check_line(archive: &impl Asked, n: usize, text: &str, gives: &Gives) {
    let read = |request: QueryRequest<'_>| run(&archive.pool().reader().unwrap(), request);
    let whole = read(sized(text, 1000, None));
    if let Fails(code) = gives {
        match whole {
            Ok(answer) => panic!("{text} answered {answer}"),
            Err(failure) => assert_eq!(failure.code(), *code, "{text}"),
        }
        return;
    }
    let whole = whole.unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message));
    let rows = whole["rows"].as_array().unwrap();
    let mut found: Vec<String> = rows
        .iter()
        .map(|row| short(row["id"].as_str().unwrap_or_default()))
        .collect();
    match gives {
        Ids(ids) => assert_eq!(found, *ids, "{text}"),
        AnyOrder(ids) => {
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            found.sort_unstable();
            assert_eq!(found, ids, "{text}");
        }
        Cells(expected) => {
            let expected = expected.as_array().unwrap();
            assert_eq!(rows.len(), expected.len(), "{text}: {whole}");
            for (row, cells) in rows.iter().zip(expected) {
                for (name, cell) in cells.as_object().unwrap() {
                    assert_eq!(&row[name], cell, "{text}: {name}");
                }
            }
        }
        Fails(_) => unreachable!(),
    }
    assert_eq!(whole["count"], rows.len(), "{text}");
    for size in 1..=rows.len() as u64 + 1 {
        let mut paged = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = read(sized(text, size, cursor.as_deref()))
                .unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message));
            assert_eq!(page["count"], whole["count"], "{text}, pages of {size}");
            paged.extend(page["rows"].as_array().unwrap().iter().cloned());
            cursor = page["next"].as_str().map(str::to_owned);
            if cursor.is_none() {
                break;
            }
        }
        assert_eq!(&paged, rows, "{text}, pages of {size}");
    }
    let id = format!("kept-{n}");
    let kept = save_rows(&archive.pool().reader().unwrap(), ask(text)).unwrap();
    archive.keep(&id, text, &kept);
    let kept = format!("result:{id}");
    let kept = read(sized(&kept, 1000, None))
        .unwrap_or_else(|f| panic!("{text}, kept: {} {}", f.code(), f.message));
    assert_eq!(kept["count"], whole["count"], "{text}, kept");
    // A reply leaves out the snippet of a row that has none; a kept one has
    // it as an empty cell of its column.
    let mut kept = kept["rows"].as_array().unwrap().clone();
    for (row, live) in kept.iter_mut().zip(rows) {
        let cells = row.as_object_mut().unwrap();
        cells.retain(|name, cell| {
            !(name == "snippet" && cell.is_null() && live.get(name).is_none())
        });
    }
    assert_eq!(&kept, rows, "{text}, kept");
}

/// Two sessions: `work` asks about a parser and runs a test that fails,
/// `talk` asks about chrono.
fn two_sessions() -> [File; 2] {
    let record = |id: &str, role: &str, second: u8, content: Value| {
        let mut message = json!({"role": role, "content": content});
        if role == "assistant" {
            message["id"] = json!(format!("msg_{id}"));
            message["stop_reason"] = json!("tool_use");
        }
        let line = json!({
            "type": role, "uuid": id, "sessionId": "work",
            "timestamp": format!("2026-03-01T10:00:0{second}Z"), "message": message,
        });
        format!("{line}\n")
    };
    let work = claude_user("w1", "work", "please fix the parser")
        + &record(
            "w2",
            "assistant",
            2,
            json!([{"type": "tool_use", "id": "call-1", "name": "Bash",
                "input": {"command": "cargo test"}}]),
        )
        + &record(
            "w3",
            "user",
            3,
            json!([{"type": "tool_result", "tool_use_id": "call-1",
                "content": "one test failed", "is_error": true}]),
        );
    let talk = claude_user("t1", "talk", "why chrono?")
        + &claude_assistant("t2", "talk", "chrono has the parser we need");
    [
        claude_file("work.jsonl", &work),
        claude_file("talk.jsonl", &talk),
    ]
}

#[test]
fn files_answer_whichever_way_they_are_read() {
    check(
        &Ingested::new(&two_sessions()),
        &[
            (
                "sessions | sort by id",
                Ids(&["claude-code:talk", "claude-code:work"]),
            ),
            (
                // The record of a tool's result has the user role.
                "messages where role:user | sort by id",
                Ids(&["claude-code:t1", "claude-code:w1", "claude-code:w3"]),
            ),
            (
                "messages where parser | union (messages where chrono) | sort by id",
                Ids(&["claude-code:t1", "claude-code:t2", "claude-code:w1"]),
            ),
            (
                "messages where parser | except (messages where chrono) | sort by id",
                Ids(&["claude-code:w1"]),
            ),
            (
                "tool_calls where outcome:error",
                Cells(json!([{"message": "claude-code:w2", "command": "cargo test"}])),
            ),
            ("tool_calls where outcome:ok", Ids(&[])),
            ("sessions | count", Cells(json!([{"count": 2}]))),
            ("sessions where nosuchfield:1", Fails("unknown_field")),
            ("result:nope", Fails("not_found")),
        ],
    );
}

/// Combining stages, counted conditions, `in` and saved queries with
/// parameters.
#[test]
fn queries_inside_queries_give_their_rows() {
    let w = morrow();
    save_definition(&w, "by-outcome", "tool_calls where outcome:$outcome");
    save_definition(&w, "costly", "sessions where cost > $over");
    save_definition(&w, "literal", "messages where \"$HOME\"");
    let clippy_and_test = || Cells(json!([{"command": "cargo clippy"}, {"command": "cargo test"}]));
    let test_only = || Cells(json!([{"command": "cargo test"}]));
    check(
        &w,
        &[
            // #3 is a subagent, #4 goes on from #2 and #6 from #5. A kind
            // lists the sessions as they are stored.
            (
                "kind:*",
                AnyOrder(&["#1", "#2", "#3", "#4", "#5", "#6", "#7", "#8"]),
            ),
            (
                "sessions | sort by cost desc",
                AnyOrder(&["#1", "#2", "#5", "#7", "#8"]),
            ),
            (
                "sessions where cost > 0 | sort by cost desc",
                Ids(&["#2", "#1"]),
            ),
            // A union without ranks is in identity order.
            (
                "origin:claude-code | union (origin:codex)",
                Ids(&["#1", "#2", "#5"]),
            ),
            (
                "origin:(claude-code|codex) | sort by id",
                Ids(&["#1", "#2", "#5"]),
            ),
            (
                "origin:codex | union (origin:claude-code | distinct)",
                Ids(&["#1", "#2", "#5"]),
            ),
            ("origin:claude-code | intersect (cost > 2)", Ids(&["#2"])),
            ("origin:claude-code | except (cost > 2)", Ids(&["#1"])),
            // Conditions without a unit are on the rows they combine with.
            (
                "tool_calls where outcome:error | sort by command",
                clippy_and_test(),
            ),
            (
                "tool_calls where outcome:error | except (command:\"cargo clippy\")",
                test_only(),
            ),
            (
                "tool_calls where outcome:error -command:\"cargo clippy\"",
                test_only(),
            ),
            // Each side keeps its own defaults: the subagent joins only by name.
            (
                "origin:codex | union (model:claude-opus-5-5 kind:*)",
                Ids(&["#3", "#5"]),
            ),
            // Later stages see the combined rows.
            (
                "origin:claude-code | union (origin:codex) | count",
                Cells(json!([{"count": 3}])),
            ),
            (
                "messages where parser | union (messages where chrono)",
                AnyOrder(&[
                    "claude-code:m1p0",
                    "claude-code:m1p1",
                    "claude-code:m1p2",
                    "claude-code:m2p0",
                    "claude-code:m2a0",
                    "claude-code:m3a0",
                    "claude-ai:m8p0",
                ]),
            ),
            (
                "messages where parser | union (messages where chrono) | union (messages where continue)",
                AnyOrder(&[
                    "claude-code:m1p0",
                    "claude-code:m1p1",
                    "claude-code:m1p2",
                    "claude-code:m2p0",
                    "claude-code:m2a0",
                    "claude-code:m3a0",
                    "claude-ai:m8p0",
                    "claude-code:m4p0",
                    "claude-code:m4p1",
                    "claude-code:m4p2",
                ]),
            ),
            (
                "origin:codex | union (messages where chrono)",
                Fails("invalid_query"),
            ),
            (
                "origin:codex | union (origin:claude-code | count)",
                Fails("invalid_query"),
            ),
            (
                "origin:codex | count | union (origin:claude-code)",
                Fails("invalid_query"),
            ),
            // A count is known for every session: it and its NOT part them.
            (
                "sessions where count(tool_calls where outcome:error) >= 1",
                Ids(&["#2"]),
            ),
            (
                "sessions where count(tool_calls) > 2 | sort by id",
                Ids(&["#1", "#2"]),
            ),
            (
                "sessions where tool_calls > 2 | sort by id",
                Ids(&["#1", "#2"]),
            ),
            (
                "sessions where physical:true count(tool_calls where outcome:error) >= 1 | sort by id",
                Ids(&["#2", "#4"]),
            ),
            (
                "sessions where physical:true NOT count(tool_calls where outcome:error) >= 1 | sort by id",
                Ids(&["#7", "#8", "#1", "#3", "#5", "#6"]),
            ),
            (
                "sessions where id in (messages where chrono | group by session) | sort by id",
                Ids(&["#8", "#2"]),
            ),
            (
                "sessions where exists messages(chrono) | sort by id",
                Ids(&["#8", "#2"]),
            ),
            (
                "sessions where id in (messages where chrono)",
                Fails("invalid_query"),
            ),
            (
                "query:by-outcome(outcome=error) | sort by command",
                clippy_and_test(),
            ),
            (
                "query:costly(over=2) | union (query:costly(over=1.5)) | sort by id",
                Ids(&["#2"]),
            ),
            // A value is one value: it cannot add a condition.
            (
                "query:by-outcome(outcome=\"error OR outcome:ok\")",
                Fails("bad_value"),
            ),
            ("query:by-outcome", Fails("invalid_query")),
            (
                "query:by-outcome(outcome=error, extra=1)",
                Fails("invalid_query"),
            ),
            (
                "tool_calls where query:by-outcome(result=error)",
                Fails("invalid_query"),
            ),
            // `$word` the caller writes is a word, and quoted in a saved
            // query a phrase, never a parameter.
            ("messages where \"$HOME\"", Ids(&[])),
            ("query:literal", Ids(&[])),
            ("query:literal(HOME=chrono)", Fails("invalid_query")),
        ],
    );
}

/// A row's snippet beside its cells, live and kept alike.
#[test]
fn combined_words_give_each_row_its_snippet() {
    let snippet = |session: &str, message: &str, text: &str, marks: Value| {
        json!({
            "id": format!("claude-code:{message}"),
            "snippet": {
                "text": text, "marks": marks,
                "session": format!("claude-code:{session}"),
                "message": format!("claude-code:{message}"),
            },
        })
    };
    let asked = || snippet("talk", "t1", "why chrono", json!([[4, 10]]));
    let both = |marks| snippet("talk", "t2", "chrono has the parser we need", marks);
    let parser = || snippet("work", "w1", "please fix the parser", json!([[15, 21]]));
    check(
        &Ingested::new(&two_sessions()),
        &[
            (
                "messages where parser | union (messages where chrono) | sort by id",
                Cells(json!([asked(), both(json!([[0, 6], [15, 21]])), parser()])),
            ),
            (
                "messages where parser | except (messages where chrono)",
                Cells(json!([parser()])),
            ),
            // Only the left query's words are looked for.
            (
                "messages where parser | except (messages where please) | sort by id",
                Cells(json!([both(json!([[15, 21]]))])),
            ),
            // The tool call holds no word that was looked for.
            (
                "messages where parser | union (messages where role:assistant) | sort by id",
                Cells(json!([
                    both(json!([[15, 21]])),
                    parser(),
                    {"id": "claude-code:w2", "snippet": null},
                ])),
            ),
        ],
    );
}

/// `kid` is in the archive, `gone` is only named by its link.
#[test]
fn a_link_names_its_child_whether_or_not_it_is_in_the_archive() {
    use polylogue_model::{LinkKind, Session, SessionId, SessionKind};
    use polylogue_store::fixture::writer::{link, prompt_in};
    let mut w = WriterArchive::new();
    for child in ["claude-code:kid", "claude-code:gone"] {
        w.links
            .push(link(LinkKind::Spawn, "claude-code:top", child));
    }
    for id in ["claude-code:top", "claude-code:kid"] {
        w.write_session(
            Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
            vec![prompt_in(id, &format!("{id}-p"), 1_000)],
        );
    }
    let to = |child: &str| json!({"child": child, "reason": null});
    let (gone, kid) = (to("claude-code:gone"), to("claude-code:kid"));
    check(
        &w,
        &[
            ("session_links", Cells(json!([gone, kid]))),
            (
                "session_links where child:claude-code:kid",
                Cells(json!([kid])),
            ),
            (
                "session_links where NOT child:claude-code:kid",
                Cells(json!([gone])),
            ),
            // A condition takes the ID of a session in the archive: no row
            // meets one on any other ID, and every row meets its NOT.
            ("session_links where child:claude-code:gone", Ids(&[])),
            (
                "session_links where NOT child:claude-code:gone",
                Cells(json!([gone, kid])),
            ),
        ],
    );
}
