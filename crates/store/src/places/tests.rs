//! The hand-worked directories of docs/measures.md: which repository and
//! project a session, a call and a response belong to, in any arrival order.

use crate::fixture::query_archives::{HAIKU, priced};
use crate::fixture::writer::{WriterArchive, checkout, message, result_block, shell_block, sid};
use polylogue_model::{
    Block, DirectoryStatement, DirectoryWas, Json, Message, RepositoryIdentity, Role, Session,
    SessionKind, TimeQuality, Timestamp, ToolAction, ToolOutcome,
};

const DAY: i64 = 86_400_000;
/// 2026-01-01T00:00:00Z.
const YEAR: i64 = 1_767_225_600_000;

fn session(id: &str, cwd: &str, day: i64) -> Session {
    let mut s = Session::new(sid(id), SessionKind::Main);
    s.offer_cwd(cwd);
    s.started = Timestamp::from_unix_ms(YEAR + day * DAY);
    s.started_quality = TimeQuality::Intrinsic;
    s.started_precision = Some(polylogue_model::Precision::Instant);
    s
}

fn says(id: &str, session: &str, day: i64, blocks: Vec<Block>) -> Message {
    message(
        id,
        session,
        Role::Assistant,
        YEAR + day * DAY + 60_000,
        blocks,
    )
}

fn asks(id: &str, session: &str, day: i64) -> Message {
    let block = Block::Text {
        text: "a prompt".into(),
    };
    message(id, session, Role::User, YEAR + day * DAY, vec![block])
}

fn file(call: &str, action: ToolAction, path: &str) -> Block {
    Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(call.into()),
        tool: Some("File".into()),
        action,
        input: Json::Null,
        command: None,
        path: Some(path.into()),
    }
}

fn dated(path: &str, day: i64, was: DirectoryWas) -> DirectoryStatement {
    DirectoryStatement {
        path: path.into(),
        at: Timestamp::from_unix_ms(YEAR + day * DAY),
        until: None,
        was,
    }
}

fn holds(remote: &str, main: Option<&str>) -> DirectoryWas {
    DirectoryWas::Checkout {
        repository: RepositoryIdentity {
            remote: Some(remote.into()),
            root_commits: vec![],
        },
        main: main.map(Into::into),
    }
}

/// The native IDs `text` selects, sorted.
fn ids(w: &WriterArchive, text: &str) -> Vec<String> {
    let mut ids: Vec<String> = rows(w, text, &["id"])
        .iter()
        .map(|row| {
            let id = row["id"].as_str().unwrap();
            id.trim_start_matches("claude-code:").to_owned()
        })
        .collect();
    ids.sort();
    ids
}

/// The rows `text` selects, as a reply gives them.
fn rows(w: &WriterArchive, text: &str, fields: &[&str]) -> Vec<Json> {
    let opts = crate::query::Options {
        page_size: Some(100),
        fields: fields.iter().map(|f| (*f).into()).collect(),
        ..crate::fixture::options::query_options("2026-12-29T12:00:00Z", "Etc/UTC", 0, &["test"])
    };
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let plan = crate::query::compile(text, &opts).unwrap_or_else(|e| panic!("{text}: {e}"));
    let mut rows = reader.query_rows(&plan).unwrap();
    for row in &mut rows {
        crate::query::execute::present(&plan, row).unwrap();
    }
    rows
}

/// An amount a reply gives in dollars, in nano-USD.
fn nusd(value: &Json) -> i64 {
    (value.as_f64().unwrap() * 1e9).round() as i64
}

fn lookups(w: &mut WriterArchive, statements: Vec<DirectoryStatement>) {
    w.directories = statements;
    w.write("lookups", vec![]);
}

/// A project directory above its checkout: what worked in the checkout is
/// in its repository wherever it started, and everything is in the project.
#[test]
fn a_project_directory_holds_its_checkout_and_the_notes_beside_it() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![checkout(
            "/home/op/morrow/code",
            Some("https://example.org/op/morrow.git"),
            &[],
        )],
    );
    w.write_session(
        session("workdir", "/home/op/morrow", 1),
        vec![
            asks("p1", "workdir", 1),
            says(
                "a1",
                "workdir",
                1,
                vec![Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some("w1".into()),
                    tool: Some("exec_command".into()),
                    action: ToolAction::Shell,
                    input: serde_json::json!({"cmd": "cargo test", "workdir": "/home/op/morrow/code"}),
                    command: Some("cargo test".into()),
                    path: None,
                }],
            ),
        ],
    );
    w.write_session(
        session("edits", "/home/op/morrow", 2),
        vec![says(
            "a2",
            "edits",
            2,
            vec![file(
                "e1",
                ToolAction::FileEdit,
                "/home/op/morrow/code/x.rs",
            )],
        )],
    );
    w.write_session(
        session("inside", "/home/op/morrow/code", 3),
        vec![asks("p3", "inside", 3)],
    );
    w.write_session(
        session("notes", "/home/op/morrow", 4),
        vec![says(
            "a4",
            "notes",
            4,
            vec![file("e2", ToolAction::FileEdit, "/home/op/morrow/notes.md")],
        )],
    );
    assert_eq!(ids(&w, "repo:morrow"), ["edits", "inside", "workdir"]);
    assert_eq!(ids(&w, "repo:op/morrow"), ["edits", "inside", "workdir"]);
    assert_eq!(
        ids(&w, "project:morrow"),
        ["edits", "inside", "notes", "workdir"]
    );
    assert_eq!(
        ids(&w, "project:/home/op/morrow"),
        ["edits", "inside", "notes", "workdir"]
    );
    assert_eq!(ids(&w, "cwd:/home/op/morrow/code"), ["inside"]);
    // Work here is found from either directory (the brief's selection).
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let under = |directory: &str| {
        let mut ids: Vec<String> = reader
            .sessions_under(&[directory.into()], None, None)
            .unwrap()
            .iter()
            .map(|s| s.session.id.native().as_str().to_owned())
            .collect();
        ids.sort();
        ids
    };
    assert_eq!(
        under("/home/op/morrow/code"),
        ["edits", "inside", "workdir"]
    );
    assert_eq!(
        under("/home/op/morrow"),
        ["edits", "inside", "notes", "workdir"]
    );
}

#[test]
fn a_session_in_two_repositories_is_in_both_and_mostly_in_one() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout(
                "/home/op/acme/api",
                Some("https://example.org/acme/api"),
                &[],
            ),
            checkout(
                "/home/op/acme/web",
                Some("https://example.org/acme/web"),
                &[],
            ),
        ],
    );
    w.write_session(
        session("both", "/home/op/acme", 1),
        vec![
            says(
                "a1",
                "both",
                1,
                vec![
                    file("e1", ToolAction::FileEdit, "/home/op/acme/web/a.ts"),
                    file("e2", ToolAction::FileEdit, "/home/op/acme/web/b.ts"),
                ],
            ),
            says(
                "a2",
                "both",
                1,
                vec![file("e3", ToolAction::FileEdit, "/home/op/acme/api/a.rs")],
            ),
        ],
    );
    w.write_session(
        session("reads", "/home/op/acme/api", 2),
        vec![says(
            "a3",
            "reads",
            2,
            vec![file("r1", ToolAction::FileRead, "/home/op/acme/web/a.ts")],
        )],
    );
    assert_eq!(ids(&w, "repo:api"), ["both", "reads"]);
    // Reading a repository's file is not working in it for the session, but
    // the call that read it names it.
    assert_eq!(ids(&w, "repo:web"), ["both"]);
    assert_eq!(rows(&w, "tool_calls where repo:web", &["tool"]).len(), 3);
    assert_eq!(ids(&w, "project:acme"), ["both", "reads"]);
    assert_eq!(ids(&w, "NOT repo:web"), ["reads"]);
    assert_eq!(
        rows(&w, "sessions | sort by id", &["repo", "project"]),
        [
            serde_json::json!({"repo": "example.org/acme/web", "project": "web"}),
            serde_json::json!({"repo": null, "project": null}),
            serde_json::json!({"repo": "example.org/acme/api", "project": "api"}),
        ]
    );
}

#[test]
fn a_linked_worktree_is_in_its_repository_and_project_but_not_in_its_directory() {
    let mut w = WriterArchive::new();
    let remote = "https://example.org/op/tool";
    lookups(
        &mut w,
        vec![
            dated("/home/op/morrow/code", 0, holds(remote, None)),
            dated(
                "/home/op/worktrees/morrow-fix",
                0,
                holds(remote, Some("/home/op/morrow/code")),
            ),
        ],
    );
    w.write_session(
        session("fix", "/home/op/worktrees/morrow-fix", 1),
        vec![asks("p", "fix", 1)],
    );
    assert_eq!(ids(&w, "repo:tool"), ["fix"]);
    assert_eq!(ids(&w, "project:morrow"), ["fix"]);
    assert!(ids(&w, "cwd:/home/op/morrow").is_empty());
}

/// The checkout moved from `lantern` to `lantern/src` between two records,
/// and its remote's form changed.
fn moved(order: &[usize]) -> Vec<(String, Json)> {
    let mut w = WriterArchive::new();
    let ssh = "git@example.org:op/lantern.git";
    let sessions = [
        session("jan-a", "/home/op/lantern", 5),
        session("jan-b", "/home/op/lantern", 20),
        session("between", "/home/op/lantern", 10),
        session("before", "/home/op/lantern", 1),
        session("gap", "/home/op/lantern", 60),
        session("after", "/home/op/lantern/src", 170),
    ];
    for &n in order {
        if n == sessions.len() {
            lookups(
                &mut w,
                vec![
                    dated("/home/op/lantern", 160, DirectoryWas::Outside),
                    dated(
                        "/home/op/lantern/src",
                        160,
                        holds("https://example.org/op/lantern", None),
                    ),
                ],
            );
        } else {
            let s = sessions[n].clone();
            let id = s.id.native().as_str().to_owned();
            // The headers of the two of January name the repository.
            if id.starts_with("jan-") {
                w.directories.push(DirectoryStatement::inside(
                    &s.cwd[0],
                    s.started,
                    RepositoryIdentity::of_remote(ssh),
                ));
            }
            w.write_session(s, vec![asks("p", &id, 1)]);
        }
    }
    let named = ids(&w, "repo:lantern");
    assert_eq!(named, ["after", "before", "between", "jan-a", "jan-b"]);
    // The global facet uses session starts in time order. It must
    // preserve the same gap as the named lookup through the move.
    let recorded = super::attribution::sessions_and("repo", "recorded");
    let grouped: Vec<_> = w
        .rows(&format!(
            "SELECT native_id FROM session WHERE pk IN
             (SELECT pk FROM ({recorded}) WHERE value='example.org/op/lantern')
             ORDER BY native_id"
        ))
        .into_iter()
        .map(|row| row["native_id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(grouped, named);
    // Two records of January cover what lies between them; before the
    // first the nearest answers. The June lookup reads the inner checkout
    // before the session there started.
    assert_eq!(
        ids(&w, "repo:lantern repo_basis:record"),
        ["between", "jan-a", "jan-b"]
    );
    assert_eq!(
        ids(&w, "repo:lantern repo_basis:nearest"),
        ["after", "before"]
    );
    // Between a checkout and nothing, nothing is known.
    assert_eq!(
        ids(&w, "repo:unknown"),
        if order.contains(&sessions.len()) {
            vec!["gap", "lookups"]
        } else {
            vec![]
        }
    );
    assert_eq!(
        ids(&w, "project:lantern"),
        ["after", "before", "between", "gap", "jan-a", "jan-b"]
    );
    w.rows("SELECT * FROM checkout ORDER BY path, ordinal")
        .into_iter()
        .map(|row| (row["path"].as_str().unwrap().to_owned(), row))
        .collect()
}

#[test]
fn a_moved_checkout_is_one_repository_in_every_arrival_order() {
    let first = moved(&[0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(moved(&[6, 5, 4, 3, 2, 1, 0]), first);
    assert_eq!(moved(&[3, 6, 1, 4, 0, 5, 2]), first);
}

/// A session that names a branch was in a checkout, though it does not say
/// of what. It carries the repository recorded on one side of it, as the
/// nearest record; between two repositories it says nothing.
#[test]
fn a_named_branch_carries_the_repository_recorded_beside_it() {
    let branch = |path: &str, day: i64| {
        dated(
            path,
            day,
            DirectoryWas::Inside {
                repository: RepositoryIdentity::default(),
                main: None,
            },
        )
    };
    let remote = |name: &str| holds(&format!("https://example.org/op/{name}"), None);
    let statements = vec![
        dated("/w/left", 0, remote("left")),
        branch("/w/left", 50),
        dated("/w/left", 100, DirectoryWas::Outside),
        dated("/w/came", 0, DirectoryWas::Outside),
        branch("/w/came", 50),
        dated("/w/came", 100, remote("came")),
        dated("/w/swapped", 0, remote("one")),
        branch("/w/swapped", 50),
        dated("/w/swapped", 100, remote("two")),
        branch("/w/unknown", 50),
    ];
    let build = |statements: Vec<DirectoryStatement>| {
        let mut w = WriterArchive::new();
        // Each from an input of its own, so the order they arrive in differs.
        for (n, statement) in statements.into_iter().enumerate() {
            w.directories.push(statement);
            w.write(&format!("lookup-{n}"), vec![]);
        }
        for (id, directory, day) in [
            ("left-on", "/w/left", 40),
            ("left-after", "/w/left", 60),
            ("came-before", "/w/came", 40),
            ("came-on", "/w/came", 60),
            ("swapped", "/w/swapped", 50),
            ("unknown", "/w/unknown", 50),
        ] {
            w.write_session(session(id, directory, day), vec![]);
        }
        w
    };
    let mut backwards = statements.clone();
    backwards.reverse();
    let w = build(statements);
    let known = |w: &WriterArchive, text: &str| -> Vec<String> {
        ids(w, text)
            .into_iter()
            .filter(|id| !id.starts_with("lookup-"))
            .collect()
    };
    assert_eq!(known(&w, "repo:left repo_basis:nearest"), ["left-on"]);
    assert_eq!(known(&w, "repo:came repo_basis:nearest"), ["came-on"]);
    assert_eq!(
        known(&w, "repo:unknown"),
        ["came-before", "left-after", "swapped", "unknown"]
    );
    let sql = "SELECT * FROM checkout ORDER BY path, ordinal";
    assert_eq!(build(backwards).rows(sql), w.rows(sql));
}

/// A recreated group composes what the writer composed as rows arrived.
#[test]
fn composing_every_directory_again_changes_nothing() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            dated("/w/a", 0, holds("https://example.org/op/a", None)),
            dated("/w/a", 30, holds("https://example.org/op/b", None)),
            dated("/w/a/inner", 50, DirectoryWas::Outside),
        ],
    );
    let sql = "SELECT * FROM checkout ORDER BY path, ordinal";
    let before = w.rows(sql);
    // a, the gap to b, b, the gap to outside, outside.
    assert_eq!(before.len(), 5);
    w.writer.stop();
    let index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    super::compose_all(&index).unwrap();
    drop(index);
    assert_eq!(w.rows(sql), before);
}

#[test]
fn a_repository_without_remote_or_commits_and_an_unrecorded_one_are_unknown() {
    let mut w = WriterArchive::new();
    lookups(&mut w, vec![checkout("/w/empty", None, &[])]);
    let mut gone = session("gone", "/w/removed-worktree", 1);
    gone.git_branch = Some("fix".into());
    let mut detached = session("outside", "/w", 1);
    detached.git_branch = Some("HEAD".into());
    for s in [gone, detached, session("empty", "/w/empty", 1)] {
        w.write_session(s, vec![]);
    }
    assert_eq!(
        ids(&w, "repo:unknown"),
        ["empty", "gone", "lookups", "outside"]
    );
    assert!(ids(&w, "repo:empty").is_empty());
}

/// A checkout without a remote in a directory called `repo` is named after
/// the directory above, where its notes are filed; a remote names it first.
#[test]
fn a_checkout_in_a_directory_called_repo_is_named_after_the_one_above() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/home/op/morrow/repo", None, &["abc"]),
            checkout("/home/op/kestrel", None, &["def"]),
            checkout(
                "/home/op/shelf/repo",
                Some("https://example.org/op/lantern"),
                &[],
            ),
        ],
    );
    w.write_session(session("s", "/home/op/morrow/repo/src", 1), vec![]);
    assert_eq!(ids(&w, "repo:morrow"), ["s"]);
    assert!(ids(&w, "repo:repo").is_empty());
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let names = |directory: &str| reader.names_at(&[directory.into()]).unwrap();
    assert_eq!(names("/home/op/morrow/repo/src"), ["morrow"]);
    assert_eq!(names("/home/op/kestrel"), ["kestrel"]);
    // The same before any lookup has recorded the checkout.
    assert_eq!(names("/home/op/heron/repo"), ["heron"]);
    assert_eq!(
        names("/home/op/shelf/repo"),
        ["lantern", "op/lantern", "example.org/op/lantern"]
    );
}

#[test]
fn responses_tied_at_one_source_position_keep_their_own_directories() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/w/api", Some("https://example.org/acme/api"), &[]),
            checkout("/w/web", Some("https://example.org/acme/web"), &[]),
        ],
    );
    let response = |offset, id, command| {
        let m = says(id, "s", 1, vec![shell_block(id, command)]);
        let mut row = crate::fixture::writer::row(offset, m);
        row.attributes.order = Some(7);
        row
    };
    w.write_output(
        "input-s",
        "claude-code",
        "/p/s",
        polylogue_model::Output {
            sessions: vec![session("s", "/w/web", 1)],
            messages: vec![
                response(0, "z", "cd /w/web && make"),
                response(1, "a", "cd /w/api && make"),
            ],
            ..Default::default()
        },
        2,
    );
    assert_eq!(
        w.rows("SELECT count(DISTINCT session_order) AS n FROM message")[0]["n"],
        1
    );
    assert_eq!(ids(&w, "messages where worked_in:api"), ["s-a"]);
    assert_eq!(ids(&w, "messages where worked_in:web"), ["s-z"]);
}

/// One turn's responses take the turn's own evidence, the next turn's first
/// response what was carried, and one with two repositories is shared.
#[test]
fn responses_take_the_nearest_evidence_and_shared_work_stays_whole() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/w/api", Some("https://example.org/acme/api"), &[]),
            checkout("/w/web", Some("https://example.org/acme/web"), &[]),
        ],
    );
    let text = || {
        vec![Block::Text {
            text: "words".into(),
        }]
    };
    let shell = |call: &str, command: &str| vec![shell_block(call, command)];
    let done = |id: &str, call: &str| {
        message(
            id,
            "s",
            Role::User,
            YEAR + DAY + 90_000,
            vec![result_block(call, ToolOutcome::Ok, "ok")],
        )
    };
    let mut messages = vec![
        asks("p1", "s", 1),
        says("m1", "s", 1, text()),
        asks("p2", "s", 1),
        says("m2", "s", 1, text()),
        says("m3", "s", 1, shell("c1", "cd /w/api && make")),
        done("r1", "c1"),
        says("m4", "s", 1, shell("c2", "cat /tmp/out.txt")),
        done("r2", "c2"),
        asks("p3", "s", 1),
        says("m5", "s", 1, text()),
        asks("p4", "s", 1),
        says(
            "m6",
            "s",
            1,
            shell("c3", "git -C /w/api diff && git -C /w/web diff"),
        ),
    ];
    // Times rise with the order, and each response costs twice the one
    // before, so a sum says which responses it holds.
    let mut cost = 250;
    for (n, m) in messages.iter_mut().enumerate() {
        m.at = Timestamp::from_unix_ms(YEAR + DAY + n as i64 * 1000);
        if m.role == Role::Assistant {
            *m = priced(m.clone(), HAIKU, cost);
            cost *= 2;
        }
    }
    let expected = [
        ("m1", "web", "start"),
        ("m2", "api", "same_turn"),
        ("m3", "api", "stated"),
        ("m4", "api", "same_turn"),
        ("m5", "api", "carried"),
        ("m6", "api + web", "stated"),
    ];
    let answers = |w: &WriterArchive| -> Vec<(String, String, String)> {
        rows(
            w,
            "messages where written_by:model | sort by at",
            &["id", "worked_in", "work_basis"],
        )
        .iter()
        .map(|row| {
            let text = |key: &str| row[key].as_str().unwrap_or("-").to_owned();
            (
                text("id").trim_start_matches("claude-code:s-").to_owned(),
                text("worked_in"),
                text("work_basis"),
            )
        })
        .collect()
    };
    let expected: Vec<_> = expected
        .iter()
        .map(|(id, place, basis)| (id.to_string(), place.to_string(), basis.to_string()))
        .collect();
    w.write_session(session("s", "/w/web", 1), messages.clone());
    assert_eq!(answers(&w), expected);
    // Message by message gives the same answers as all at once.
    let mut one = WriterArchive::new();
    lookups(
        &mut one,
        vec![
            checkout("/w/api", Some("https://example.org/acme/api"), &[]),
            checkout("/w/web", Some("https://example.org/acme/web"), &[]),
        ],
    );
    for m in messages {
        one.write_session(session("s", "/w/web", 1), vec![m]);
    }
    assert_eq!(answers(&one), expected);
    // Work with no evidence, in a session of its own.
    let nowhere = priced(says("u1", "u", 1, text()), HAIKU, 16_000);
    w.write_session(session("u", "/tmp/scratch", 1), vec![nowhere]);
    // A project's responses include the ones it shares.
    let count = |text: &str| rows(&w, text, &["id"]).len();
    assert_eq!(count("messages where worked_in:web"), 2);
    assert_eq!(count("messages where worked_in:\"api + web\""), 1);
    assert_eq!(count("messages where started_in:web written_by:model"), 6);
    // Every response is in exactly one group: shared and unknown work are
    // groups of their own, and together they are the whole cost.
    let mut groups: Vec<(Option<String>, i64)> = rows(
        &w,
        "messages where written_by:model | group by worked_in | agg sum(cost) as spent",
        &[],
    )
    .iter()
    .map(|g| {
        (
            g["worked_in"].as_str().map(str::to_owned),
            nusd(&g["spent"]),
        )
    })
    .collect();
    groups.sort();
    assert_eq!(
        groups,
        [
            (None, 16_000),
            (Some("api".into()), 500 + 1_000 + 2_000 + 4_000),
            (Some("api + web".into()), 8_000),
            (Some("web".into()), 250),
        ]
    );
    let whole = rows(
        &w,
        "messages where written_by:model | agg sum(cost) as spent",
        &[],
    );
    assert_eq!(
        nusd(&whole[0]["spent"]),
        groups.iter().map(|(_, spent)| spent).sum::<i64>()
    );
}

/// A path among a command's arguments says less than where a call ran: it
/// answers under its own basis, and only where nothing else is stated.
#[test]
fn paths_in_commands_have_a_basis_of_their_own() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/w/api", Some("https://example.org/acme/api"), &[]),
            checkout("/w/web", Some("https://example.org/acme/web"), &[]),
        ],
    );
    let shell = |call: &str, command: &str| vec![shell_block(call, command)];
    let mut messages = vec![
        asks("p1", "s", 1),
        says("m1", "s", 1, shell("c1", "cat /w/api/a.rs")),
        says(
            "m2",
            "s",
            1,
            shell("c2", "cd /w/web && diff a.ts /w/api/a.ts"),
        ),
        says(
            "m3",
            "s",
            1,
            vec![
                file("c3", ToolAction::FileRead, "/w/web/a.ts"),
                shell_block("c4", "wc /w/api/a.rs"),
            ],
        ),
        says("m4", "s", 1, shell("c5", "diff /w/api/a.rs /w/web/a.ts")),
    ];
    for (n, m) in messages.iter_mut().enumerate() {
        m.at = Timestamp::from_unix_ms(YEAR + DAY + n as i64 * 1000);
    }
    w.write_session(session("s", "/w/web", 1), messages);
    let answers: Vec<Json> = rows(
        &w,
        "messages where written_by:model | sort by at",
        &["worked_in", "work_basis"],
    );
    let expected = [
        ("api", "command"),
        ("web", "stated"),
        ("web", "stated"),
        ("api + web", "command"),
    ]
    .map(|(place, basis)| serde_json::json!({"worked_in": place, "work_basis": basis}));
    assert_eq!(answers, expected);
    // A call still answers for every directory it names.
    assert_eq!(rows(&w, "tool_calls where repo:api", &["tool"]).len(), 4);
}

/// A project made of a directory inside one repository, the directory its
/// files moved to and a repository elsewhere is stated by tagging the three.
/// Reading follows the tags at once; the index does not change.
#[test]
fn a_project_is_the_places_stated_for_it_old_and_new() {
    let mut w = WriterArchive::new();
    let hall = "https://example.org/op/hall";
    lookups(
        &mut w,
        vec![
            dated("/w/hall", 0, holds(hall, None)),
            dated("/w/trees/hall-fix", 0, holds(hall, Some("/w/hall"))),
            dated("/w/glass", 0, holds("https://example.org/op/glass", None)),
        ],
    );
    let shell = |call: &str, command: &str| vec![shell_block(call, command)];
    let mut messages = vec![
        asks("p1", "s", 1),
        says(
            "old",
            "s",
            1,
            shell("c1", "cd /w/hall/plans/lantern/a && ls"),
        ),
        says(
            "tree",
            "s",
            1,
            shell("c2", "cd /w/trees/hall-fix/plans/lantern && ls"),
        ),
        says("new", "s", 1, shell("c3", "cd /moved/lantern-files && ls")),
        says("glass", "s", 1, shell("c4", "cd /w/glass/src && ls")),
        says("hall", "s", 1, shell("c5", "cd /w/hall/src && ls")),
        says(
            "both",
            "s",
            1,
            shell("c6", "git -C /w/hall diff && git -C /w/glass diff"),
        ),
    ];
    let mut cost = 250;
    for (n, m) in messages.iter_mut().enumerate() {
        m.at = Timestamp::from_unix_ms(YEAR + DAY + n as i64 * 1000);
        if m.role == Role::Assistant {
            *m = priced(m.clone(), HAIKU, cost);
            cost *= 2;
        }
    }
    w.write_session(session("s", "/w/hall", 1), messages);
    let spent = |w: &WriterArchive| -> Vec<(String, i64)> {
        rows(
            w,
            "messages where written_by:model | group by worked_in | agg sum(cost) as spent | sort by worked_in",
            &[],
        )
        .iter()
        .map(|g| {
            (
                g["worked_in"].as_str().unwrap().to_owned(),
                nusd(&g["spent"]),
            )
        })
        .collect()
    };
    let costs = |expected: &[(&str, i64)]| -> Vec<(String, i64)> {
        expected
            .iter()
            .map(|(name, nusd)| ((*name).to_owned(), *nusd))
            .collect()
    };
    let (old, tree, new, glass, in_hall, both) = (250, 500, 1_000, 2_000, 4_000, 8_000);
    let unstated = costs(&[
        ("glass", glass),
        ("glass + hall", both),
        ("hall", old + tree + in_hall),
        ("lantern-files", new),
    ]);
    assert_eq!(spent(&w), unstated);

    let spans = "SELECT places, basis FROM work_span ORDER BY from_order";
    let stored = w.rows(spans);
    let tags = [
        "cwd:/w/hall/plans/lantern",
        "cwd:/moved/lantern-files",
        "repo:glass",
    ]
    .map(|place| w.note("tag", Some("project:lantern"), None, place));
    assert_eq!(
        spent(&w),
        costs(&[
            ("hall", in_hall),
            ("hall + lantern", both),
            ("lantern", old + tree + new + glass),
        ])
    );
    assert_eq!(w.rows(spans), stored);
    let count = |text: &str| rows(&w, text, &["id"]).len();
    assert_eq!(count("messages where worked_in:lantern"), 5);
    assert_eq!(count("messages where worked_in:hall"), 2);
    assert_eq!(ids(&w, "project:lantern"), ["s"]);
    assert_eq!(ids(&w, "project:hall"), ["s"]);
    // The repository is still itself, and has no project of its own name.
    assert_eq!(ids(&w, "repo:glass"), ["s"]);
    assert!(ids(&w, "project:glass").is_empty());

    // A second project for one place shares its work; the total stays.
    w.note("tag", Some("project:kestrel"), None, "repo:glass");
    let shared = spent(&w);
    assert_eq!(
        shared,
        costs(&[
            ("hall", in_hall),
            ("hall + kestrel + lantern", both),
            ("kestrel + lantern", glass),
            ("lantern", old + tree + new),
        ])
    );
    let total = |groups: &[(String, i64)]| groups.iter().map(|(_, n)| n).sum::<i64>();
    assert_eq!(total(&shared), total(&unstated));

    // Withdrawing the first tag takes the old place back to its repository.
    w.user(polylogue_model::user::UserWrite::WithdrawAnnotations {
        targets: vec![
            polylogue_model::Reference::parse(&format!("annotation:{}", tags[0])).unwrap(),
        ],
        reason: None,
    })
    .unwrap();
    assert_eq!(
        spent(&w)[0],
        ("hall".to_owned(), old + tree + in_hall),
        "{:?}",
        spent(&w)
    );
}

/// A temporary directory says nothing, not even as the start.
#[test]
fn work_with_no_evidence_is_unknown() {
    let mut w = WriterArchive::new();
    w.write_session(
        session("s", "/tmp/scratch", 1),
        vec![
            asks("p", "s", 1),
            says("m", "s", 1, vec![shell_block("c", "cd /tmp/x && ls")]),
        ],
    );
    let rows = rows(
        &w,
        "messages where work_basis:unknown written_by:model",
        &["id", "worked_in"],
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["worked_in"], Json::Null);
}

#[test]
fn repository_ranges_check_nested_owners_and_whole_directory_names() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/work/app", Some("https://example.org/op/app.git"), &[]),
            checkout(
                "/work/app/vendor",
                Some("https://example.org/op/widget.git"),
                &[],
            ),
            checkout("/other/app", Some("https://example.org/op/app.git"), &[]),
        ],
    );
    for (id, path) in [
        ("exact", "/work/app"),
        ("below", "/work/app/src"),
        ("nested", "/work/app/vendor/src"),
        ("beside", "/work/app-old"),
        ("second", "/other/app/"),
    ] {
        w.write_session(
            session(id, path, 1),
            vec![asks(&format!("ask-{id}"), id, 1)],
        );
    }
    assert_eq!(ids(&w, "repo:app"), ["below", "exact", "second"]);
    assert_eq!(ids(&w, "repo:widget"), ["nested"]);
    assert!(ids(&w, "repo:absent").is_empty());
}

/// A later turn cannot erase an earlier turn's use of the starting
/// directory. Within the same turn, a later statement replaces it.
#[test]
fn worked_projects_include_the_start_only_when_a_turn_used_it() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![
            checkout("/w/start", Some("https://example.org/acme/start"), &[]),
            checkout("/w/other", Some("https://example.org/acme/other"), &[]),
        ],
    );
    for id in ["same", "later"] {
        let mut messages = vec![
            asks("p1", id, 1),
            says(
                "a1",
                id,
                1,
                vec![Block::Text {
                    text: "thinking".into(),
                }],
            ),
        ];
        if id == "later" {
            messages.push(asks("p2", id, 2));
        }
        messages.push(says(
            "a2",
            id,
            2,
            vec![file("edit", ToolAction::FileEdit, "/w/other/x.rs")],
        ));
        messages.push(asks("p3", id, 3));
        messages.push(says(
            "a3",
            id,
            3,
            vec![Block::Text {
                text: "done".into(),
            }],
        ));
        w.write_session(session(id, "/w/start", 1), messages);
    }
    assert_eq!(ids(&w, "project:start"), ["later"]);
    assert_eq!(ids(&w, "project:other"), ["later", "same"]);
}

#[test]
fn worked_membership_dates_the_start_and_the_call_separately() {
    let mut w = WriterArchive::new();
    let old = "https://example.org/op/old";
    let new = "https://example.org/op/new";
    lookups(
        &mut w,
        vec![
            dated("/w/tree", 0, holds(old, None)),
            dated("/w/tree", 2, holds(old, None)),
            dated("/w/tree", 3, holds(new, None)),
            dated("/w/tree", 5, holds(new, None)),
        ],
    );
    for id in ["both", "call"] {
        let mut messages = vec![asks("p1", id, 1)];
        if id == "both" {
            messages.push(says(
                "a1",
                id,
                1,
                vec![Block::Text {
                    text: "thinking".into(),
                }],
            ));
            messages.push(asks("p2", id, 4));
        }
        messages.push(says(
            "a2",
            id,
            4,
            vec![file("edit", ToolAction::FileEdit, "/w/tree/x.rs")],
        ));
        w.write_session(session(id, "/w/tree", 1), messages);
    }
    assert_eq!(ids(&w, "project:old"), ["both"]);
    assert_eq!(ids(&w, "project:new"), ["both", "call"]);
}

#[test]
fn unchanged_observations_and_named_children_do_not_reread_a_shared_checkout() {
    fn cost(n: i64) -> (u64, u64) {
        let mut w = WriterArchive::new();
        let checkout = holds("https://example.org/op/a", None);
        lookups(&mut w, vec![dated("/w", 2, checkout.clone())]);
        w.writer.stop();
        let db = crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
        let tx = db.unchecked_transaction().unwrap();
        let input: i64 = tx
            .query_row("SELECT input_pk FROM directory_statement", [], |row| {
                row.get(0)
            })
            .unwrap();
        let mut changed = std::collections::BTreeSet::new();
        for chain in 10..10 + n {
            super::state(
                &tx,
                &dated("/w", 2, checkout.clone()),
                (input, chain),
                &mut changed,
            )
            .unwrap();
        }
        let mut range = dated("/w", 0, checkout.clone());
        range.until = Timestamp::from_unix_ms(YEAR + 10 * DAY);
        super::state(&tx, &range, (input, 5), &mut changed).unwrap();
        super::compose(&tx, &changed).unwrap();
        let apply = |s: DirectoryStatement| {
            crate::fixture::steps(&*tx, |_| {
                let mut affected = std::collections::BTreeSet::new();
                super::state(&tx, &s, (input, 5), &mut affected).unwrap();
                super::compose(&tx, &affected).unwrap();
            })
            .1
        };
        let same = apply(dated("/w", 7, checkout.clone()));
        let child = apply(dated("/w/sub", 4, checkout.clone()));
        apply(dated("/w", -1, checkout.clone()));
        apply(dated("/w", 11, checkout));
        apply(dated("/w/sub", 20, DirectoryWas::Outside));
        let before = ["/w", "/w/sub"].map(|p| super::stretches(&tx, p).unwrap());
        super::compose_all(&tx).unwrap();
        assert_eq!(
            before,
            ["/w", "/w/sub"].map(|p| super::stretches(&tx, p).unwrap())
        );
        assert_eq!(before[0][0].recorded, Some((YEAR - DAY, YEAR + 11 * DAY)));
        (same, child)
    }
    let small = cost(8);
    let large = cost(1024);
    eprintln!("shared directory {small:?} -> {large:?}");
    assert_eq!(small, large);
}

#[test]
fn withdrawing_an_outside_observation_reopens_the_parent_checkout() {
    let mut w = WriterArchive::new();
    lookups(
        &mut w,
        vec![dated("/w", 1, holds("https://example.org/op/a", None))],
    );
    let sql = "SELECT * FROM checkout WHERE path='/w' ORDER BY ordinal";
    let before = w.rows(sql);
    assert!(!before.is_empty());
    let child = || session("child", "/w/sub", 4);
    let messages = || vec![asks("prompt", "child", 4)];
    w.directories = vec![dated("/w/sub", 4, DirectoryWas::Outside)];
    w.write_session(child(), messages());
    assert_ne!(w.rows(sql), before);
    w.reparse_session("input-child", child(), messages());
    assert_eq!(w.rows(sql), before);
}
