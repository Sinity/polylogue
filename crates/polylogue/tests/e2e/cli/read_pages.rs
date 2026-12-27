use super::*;
use polylogue_model::read::ReadPage;

#[test]
fn cli_read_pages_cover_utf8_once_and_refuse_malformed_and_revoked_cursors() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let project = home.join(".claude/projects/-pages");
    std::fs::create_dir_all(&project).unwrap();
    let expected = "λ🙂 synthetic prompt with several pages";
    std::fs::write(project.join("pages.jsonl"), line("u1", "pages", expected)).unwrap();
    let env = crate::Fixture::under(dir.path());
    let daemon = start_daemon(&env);
    wait_status(&env, |status| {
        status["store"]["messages"] == 1 && status["store"]["search_pending"] == 0
    });
    let whole = cli(
        &env,
        &[
            "--deadline",
            "none",
            "--json",
            "session:claude-code:pages",
            "read",
            "--budget",
            "100000",
        ],
    );
    assert!(whole.status.success(), "{whole:?}");
    let whole: ReadPage = read_page(json(&whole));
    let finite_source = serde_json::to_vec(&whole.document.items).unwrap().len();
    let args = [
        "--deadline".into(),
        "none".into(),
        "--json".into(),
        "session:claude-code:pages".into(),
        "read".into(),
        "--budget".into(),
        "1".into(),
    ];
    let mut joined = Items::default();
    let mut seen = std::collections::BTreeSet::new();
    let mut first_next = None;
    let mut complete = false;
    let out = cli(&env, &args.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(out.status.success(), "{out:?}");
    let mut page = read_page(json(&out));
    for _ in 0..=finite_source {
        assert!(
            !page.document.items.is_empty(),
            "continuation made no item progress"
        );
        joined.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            complete = true;
            break;
        };
        assert!(
            seen.insert(serde_json::to_string(&next.request).unwrap()),
            "repeated continuation"
        );
        first_next.get_or_insert_with(|| next.clone());
        page = followed_page(&env, &next);
    }
    assert!(complete, "finite source delivery did not terminate");
    let complete = joined.finish();
    assert_eq!(read_text(&complete), expected);
    assert_eq!(complete, whole.document.items);
    let next = first_next.expect("one-token page must continue");
    let mut invalid = next.clone();
    assert!(
        !invalid.request.arguments["steps"][0]["cursor"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    invalid.request.arguments["steps"][0]["cursor"] = "broken".into();
    let invalid = read_failure(follow(&env, &invalid));
    assert_eq!(
        serde_json::to_value(invalid).unwrap()["kind"],
        "invalid_query"
    );
    drop(daemon);
    polylogue_testkit::delete_index(&archive);
    let _rebuilt: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |status| {
        status["store"]["messages"] == 1 && status["store"]["search_pending"] == 0
    });
    // A cursor from an earlier index instance is `stale_cursor`, never
    // restarted and never confused with a broken one (docs/query.md, Paging).
    let stale = read_failure(follow(&env, &next));
    assert_eq!(serde_json::to_value(stale).unwrap()["kind"], "stale_cursor");
}

/// A session of three short prompts, read in pages too small for all three.
pub(super) fn three_prompts(dir: &std::path::Path) -> (crate::Fixture, super::Daemon) {
    let home = dir.join("home");
    let project = home.join(".claude/projects/-pager");
    std::fs::create_dir_all(&project).unwrap();
    let lines: String = [
        ("u1", "opening question"),
        ("u2", "second marker beta"),
        ("u3", "third marker gamma"),
    ]
    .iter()
    .map(|(uuid, text)| line(uuid, "pager", text))
    .collect();
    std::fs::write(project.join("pager.jsonl"), lines).unwrap();
    let env = crate::Fixture::under(dir);
    let daemon = start_daemon(&env);
    wait_status(&env, |status| {
        status["store"]["messages"] == 3 && status["store"]["search_pending"] == 0
    });
    (env, daemon)
}

const SMALL_PAGE: &[&str] = &[
    "--deadline",
    "none",
    "session:claude-code:pager",
    "read",
    "--budget",
    "12",
];

/// The continue command a piped read printed on standard error.
pub(super) fn continue_command(out: &std::process::Output) -> Option<String> {
    let stderr = String::from_utf8(out.stderr.clone()).unwrap();
    let command = stderr
        .lines()
        .find_map(|line| line.strip_prefix("continue: "))?;
    Some(command.to_owned())
}

#[test]
fn printed_kept_read_resumes_the_same_ordinal_after_resave_and_restart() {
    use polylogue_model::read::ReadDocument;
    let dir = tempfile::tempdir().unwrap();
    let (env, daemon) = three_prompts(dir.path());
    let save = |id, selection| {
        let out = cli(
            &env,
            &["--request-id", id, "--all", selection, "save", "kept"],
        );
        assert!(out.status.success(), "{out:?}");
    };
    save("original|branch#part%23", "messages | sort by id");
    let read = |budget| {
        let out = cli(
            &env,
            &[
                "result:kept#1",
                "read",
                "--format",
                "json",
                "--budget",
                budget,
            ],
        );
        assert!(out.status.success(), "{out:?}");
        out
    };
    let first = read("1");
    let command = continue_command(&first).unwrap();
    let first: ReadDocument = serde_json::from_slice(&first.stdout).unwrap();
    save("replacement", "messages | sort by id | offset 1");
    drop(daemon);
    let _reopened: crate::cli::Daemon = start_daemon(&env);
    let mut current = Items::default();
    let current_document: polylogue_model::read::ReadDocument =
        serde_json::from_slice(&read("4000").stdout).unwrap();
    current.extend(&current_document.items);
    assert_eq!(read_text(&current.finish()), "third marker gamma");

    let resumed = printed_cli(&env, &command);
    assert!(resumed.status.success(), "{resumed:?}");
    let second: ReadDocument = serde_json::from_slice(&resumed.stdout).unwrap();
    let mut original = Items::default();
    original.extend(&first.items);
    original.extend(&second.items);
    if let Some(mut rest) = second.footer.next {
        rest.request.arguments["steps"][0]["budget"] = 4000.into();
        original.extend(&followed_page(&env, &rest).document.items);
    }
    assert_eq!(read_text(&original.finish()), "second marker beta");
    let back = followed_page(&env, &second.footer.previous.unwrap());
    assert_eq!(back.document.items, first.items);
}

#[test]
fn read_without_json_on_pipe_prints_continue_command_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = three_prompts(dir.path());
    let out = cli(&env, SMALL_PAGE);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout.clone()).unwrap();
    assert!(stdout.contains("opening question"), "{stdout}");
    assert!(!stdout.contains("third marker gamma"), "{stdout}");
    assert!(!stdout.contains("--cursor"), "the page alone is on stdout");
    let next = continue_command(&out).expect("a continue command on stderr");
    assert!(next.contains("--cursor"), "{next}");
    // The first page named no format, so neither does the line that
    // continues it, and that line prints the next page as text again.
    assert!(!next.contains("--format"), "{next}");
    let continued = printed_cli(&env, &next);
    assert!(continued.status.success(), "{continued:?}");
    let text = String::from_utf8(continued.stdout.clone()).unwrap();
    assert!(
        serde_json::from_str::<serde_json::Value>(&text).is_err(),
        "the continued page is text: {text}"
    );
    assert!(text.contains("session:claude-code:pager"), "{text}");

    // The cursor's place is one in the pages a terminal shows, so JSON pages
    // do not continue it: the answer is a refusal and holds no page.
    let refused = printed_cli(&env, &next.replacen("polylogue ", "polylogue --json ", 1));
    assert!(!refused.status.success(), "{refused:?}");
    let answer: command_surface::Answer<serde_json::Value> =
        serde_json::from_slice(&refused.stdout).unwrap();
    let failure = answer.failure().expect("a refused cursor");
    assert_eq!(failure.code.as_deref(), Some("invalid_query"));
    assert_eq!(
        failure.message,
        "the read cursor belongs to another reading: its options or format differ; repeat those of its first page, or read again without the cursor"
    );
    // Naming the page's own format gives the same page as data.
    let named = next.replacen("polylogue ", "polylogue --json ", 1) + " --format terminal";
    let named = printed_cli(&env, &named);
    assert!(named.status.success(), "{named:?}");
    let page = read_page(json(&named));
    let mut shown = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        polylogue_render::Format::Terminal,
        polylogue_render::EncodeOptions {
            commands: None,
            ..Default::default()
        },
        &mut shown,
    )
    .unwrap();
    assert_eq!(String::from_utf8(shown).unwrap(), text);
}

/// Runs a read on a terminal of `rows` rows and answers its result with
/// what the terminal showed.
fn on_terminal(
    env: &crate::Fixture,
    rows: u16,
    pager: &str,
    args: &[&str],
) -> (std::process::Output, String) {
    use rustix::pty::{OpenptFlags, grantpt, ioctl_tiocgptpeer, openpt, unlockpt};
    use std::io::Read;
    let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
    let master = openpt(flags).unwrap();
    grantpt(&master).unwrap();
    unlockpt(&master).unwrap();
    rustix::termios::tcsetwinsize(
        &master,
        rustix::termios::Winsize {
            ws_row: rows,
            ws_col: 80,
            ws_xpixel: 0,
            ws_ypixel: 0,
        },
    )
    .unwrap();
    let slave = ioctl_tiocgptpeer(&master, flags).unwrap();
    let mut command = env.command();
    command
        .env("PAGER", pager)
        .env("NO_COLOR", "")
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::fs::File::from(slave))
        .stderr(std::process::Stdio::piped());
    let child = command.spawn().unwrap();
    drop(command);
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Err(error) = std::fs::File::from(master).read_to_end(&mut bytes) {
            assert_eq!(error.raw_os_error(), Some(5));
        }
        bytes
    });
    let output = child.wait_with_output().unwrap();
    (output, String::from_utf8(reader.join().unwrap()).unwrap())
}

#[test]
fn the_pager_starts_only_for_output_longer_than_the_screen() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = three_prompts(dir.path());
    let read = &["claude-code:pager", "read"];
    let failing = "cat >/dev/null; exit 3";
    let (short, shown) = on_terminal(&env, 200, failing, read);
    assert!(short.status.success(), "{short:?}");
    assert!(shown.contains("third marker gamma"), "{shown}");
    let (long, _) = on_terminal(&env, 3, failing, read);
    assert!(!long.status.success(), "{long:?}");
    let error = String::from_utf8(long.stderr).unwrap();
    assert!(
        error.contains("pager exited with exit status: 3"),
        "{error}"
    );
    for args in [&["sessions"][..], &["claude-code:pager", "brief"][..]] {
        let (output, _) = on_terminal(&env, 1, failing, args);
        assert!(!output.status.success(), "{args:?}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("pager exited with exit status: 3"),
            "{args:?}: {output:?}"
        );
    }
    let (quit, _) = on_terminal(&env, 1, "exit 0", SMALL_PAGE);
    assert!(quit.status.success(), "{quit:?}");
    let (asked, _) = on_terminal(
        &env,
        200,
        failing,
        &["claude-code:pager", "read", "--to", "pager"],
    );
    assert!(!asked.status.success(), "{asked:?}");
}

#[test]
fn read_on_terminal_shows_whole_session_through_pager() {
    let dir = tempfile::tempdir().unwrap();
    let (env, _daemon) = three_prompts(dir.path());
    let (output, shown) = on_terminal(&env, 3, "cat", SMALL_PAGE);
    assert!(output.status.success(), "{output:?}");
    // One document under one header, every message once.
    assert_eq!(
        shown
            .matches("session:claude-code:pager · transcript")
            .count(),
        1,
        "{shown}"
    );
    assert!(shown.contains("opening question"), "{shown}");
    for marker in ["second marker beta", "third marker gamma"] {
        assert_eq!(shown.matches(marker).count(), 1, "{marker} in {shown}");
    }
    let order: Vec<_> = [
        "opening question",
        "second marker beta",
        "third marker gamma",
    ]
    .iter()
    .map(|marker| shown.find(marker).unwrap())
    .collect();
    assert!(order.is_sorted(), "messages out of order: {shown}");
    assert!(!String::from_utf8_lossy(&output.stderr).contains("continue:"));
    assert_eq!(
        super::seen::count(&env),
        1,
        "all pager pages acknowledge display"
    );
    let after = cli(
        &env,
        &["--json", "claude-code:pager", "read", "--from", "seen"],
    );
    let page = read_page(json(&after));
    assert!(
        !page
            .document
            .items
            .iter()
            .any(|item| item.source.message.is_some())
    );
}

#[test]
fn cli_flags_and_mcp_arguments_carry_read_budgets_none_zero_and_default() {
    use polylogue_model::read::{ItemKind, PageEnd, ReadDocument};
    use serde_json::{Value, json};

    const BYTE_LIMIT: u64 = 21_000;
    const TOKEN_LIMIT: u64 = 4_000;
    const TOKENS: &str = "session:claude-code:tokens";
    const FRAMING: &str = "session:claude-code:budget";
    const LARGE: &str = "session:claude-code:large";

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-budget");
    std::fs::create_dir_all(&project).unwrap();
    // 3,600 short words cost 4,680 estimated tokens in 7,200 text bytes.
    // Use two messages so the default cannot admit the whole body as a
    // single first entry. The full signed page must fit with tokens lifted.
    let dense = "a ".repeat(1800);
    std::fs::write(
        project.join("tokens.jsonl"),
        line("t1", "tokens", &dense) + &line("t2", "tokens", &dense),
    )
    .unwrap();
    // Many short messages put pressure on complete-page framing even
    // though the original text bytes alone fit.
    let short = "a ".repeat(500);
    let lines: String = (0..12)
        .map(|n| line(&format!("u{n}"), "budget", &short))
        .collect();
    std::fs::write(project.join("budget.jsonl"), lines).unwrap();
    let large = "λ🙂 finite transfer ".repeat(2500);
    std::fs::write(
        project.join("large.jsonl"),
        line("large-u", "large", &large),
    )
    .unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    wait_status(&env, |s| {
        s["store"]["messages"] == 15 && s["store"]["search_pending"] == 0
    });
    let run = |selection, budget: Option<&str>| {
        let mut args = vec!["--deadline", "none", selection, "read", "--format", "json"];
        if let Some(budget) = budget {
            args.extend(["--budget", budget]);
        }
        let out = cli(&env, &args);
        assert!(out.status.success(), "{out:?}");
        let document: ReadDocument = serde_json::from_slice(&out.stdout).unwrap();
        (out, document)
    };
    let (_, default) = run(TOKENS, None);
    assert_eq!(
        default.footer.ended_by,
        Some(PageEnd::Tokens { limit: TOKEN_LIMIT })
    );
    let default_next = default.footer.next.as_ref().expect("the default stops");
    assert!(
        default_next.request.arguments["steps"][0]
            .get("budget")
            .is_none()
    );
    let (_, unlimited) = run(TOKENS, Some("none"));
    assert!(
        unlimited.footer.next.is_none(),
        "the dense fixture fits the byte and item bounds"
    );
    assert_eq!(unlimited.footer.ended_by, None);
    let mut whole = Items::default();
    whole.extend(&unlimited.items);
    assert_eq!(read_text(&whole.finish()), dense.repeat(2));
    let (zero_out, zero) = run(TOKENS, Some("0"));
    assert_eq!(zero.footer.ended_by, Some(PageEnd::Tokens { limit: 0 }));
    let [item] = zero.items.as_slice() else {
        panic!("zero must yield one minimum progress item");
    };
    match &item.kind {
        ItemKind::Fragment {
            position, until, ..
        }
        | ItemKind::TextPiece {
            position, until, ..
        } => assert_eq!(*until, position.character + 1),
        kind => panic!("expected a partial item with one scalar, got {kind:?}"),
    }
    let zero_next = zero
        .footer
        .next
        .as_ref()
        .expect("zero must not become the default");
    assert_eq!(zero_next.request.arguments["steps"][0]["budget"], 0);
    let zero_command = continue_command(&zero_out).unwrap();
    assert!(zero_command.contains("--budget 0"), "{zero_command}");
    let mut mcp = super::query_surfaces::Mcp::start(&env);
    for (budget, expected) in [
        (None, &default),
        (Some(Value::Null), &unlimited),
        (Some(json!(0)), &zero),
        (Some(json!(TOKEN_LIMIT)), &default),
    ] {
        let mut step = json!({"verb":"read"});
        if let Some(value) = &budget {
            step["budget"] = value.clone();
        }
        let reply = mcp.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":{
                "operation":"rows", "arguments":{"selection":TOKENS, "steps":[step]},
                "request_id":uuid::Uuid::now_v7().to_string(), "deadline":null, "format":"json"
            }}),
        );
        assert!(reply["error"].is_null(), "{reply}");
        let answer: command_surface::Answer<Value> =
            serde_json::from_value(reply["result"]["structuredContent"].clone()).unwrap();
        assert_eq!(answer.exit_code(), 0, "{answer:?}");
        let page = read_page(answer.value().unwrap().clone());
        assert_eq!(page.document.footer.ended_by, expected.footer.ended_by);
        assert_eq!(
            page.document.footer.next.is_some(),
            expected.footer.next.is_some()
        );
        if let Some(next) = &page.document.footer.next {
            assert_eq!(
                next.request.arguments["steps"][0].get("budget"),
                budget.as_ref()
            );
        }
        assert!(polylogue_render::json_bytes(&page).unwrap().len() as u64 <= BYTE_LIMIT);
        // Fresh invocations own different query references on transfer fragments.
        // Their encoded source item and advancing coordinates are the same.
        assert_eq!(
            page.document
                .items
                .iter()
                .map(|item| &item.kind)
                .collect::<Vec<_>>(),
            expected
                .items
                .iter()
                .map(|item| &item.kind)
                .collect::<Vec<_>>()
        );
        for item in &page.document.items {
            if matches!(item.kind, ItemKind::Fragment { .. }) {
                assert_eq!(item.source.reference, page.document.header.target);
            }
        }
    }
    let framed = cli(
        &env,
        &[
            "--deadline",
            "none",
            "--json",
            FRAMING,
            "read",
            "--format",
            "json",
            "--budget",
            "none",
        ],
    );
    assert!(framed.status.success(), "{framed:?}");
    let mut page = read_page(json(&framed));
    assert_eq!(
        page.document.footer.ended_by,
        Some(PageEnd::Bytes { limit: BYTE_LIMIT }),
        "the complete signed page for the short prompts hits the byte bound"
    );
    assert!(page.document.footer.next.is_some());
    let mut uncut = page.clone();
    let mut items = Items::default();
    let mut calls = std::collections::BTreeSet::new();
    loop {
        assert!(polylogue_render::json_bytes(&page).unwrap().len() as u64 <= BYTE_LIMIT);
        assert!(!page.document.items.is_empty());
        items.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            break;
        };
        assert_eq!(
            next.request.arguments["steps"][0].get("budget"),
            Some(&Value::Null)
        );
        let cursor = next.request.arguments["steps"][0]["cursor"]
            .as_str()
            .unwrap();
        assert!(calls.insert(cursor.to_owned()), "continuation must advance");
        page = followed_page(&env, &next);
    }
    uncut.document.items = items.finish();
    assert_eq!(read_text(&uncut.document.items), short.repeat(12));
    // Measure the putative one-page reply with the initial header and
    // snapshot, joined payload, and the terminal page's signed follow call.
    let footer = &mut uncut.document.footer;
    footer.ended_by = None;
    footer.next = None;
    footer.follow = page.document.footer.follow;
    footer.shown = uncut.document.items.len() as u64;
    let uncut_bytes = polylogue_render::json_bytes(&uncut).unwrap().len() as u64;
    assert!(
        uncut_bytes > BYTE_LIMIT,
        "the original fixture would fit in one signed page of {uncut_bytes} bytes"
    );

    let (mut output, mut document) = run(LARGE, Some("none"));
    assert_eq!(
        document.footer.ended_by,
        Some(PageEnd::Bytes { limit: BYTE_LIMIT }),
        "unlimited tokens retain the transfer bound"
    );
    assert!(document.footer.next.is_some());
    let mut items = Items::default();
    let mut calls = std::collections::BTreeSet::new();
    loop {
        items.extend(&document.items);
        let Some(command) = continue_command(&output) else {
            assert!(document.footer.next.is_none());
            break;
        };
        assert!(command.contains("--budget none"), "{command}");
        assert!(calls.insert(command.clone()), "continuation must advance");
        output = printed_cli(&env, &command);
        assert!(output.status.success(), "{output:?}");
        document = serde_json::from_slice(&output.stdout).unwrap();
    }
    assert_eq!(read_text(&items.finish()), large);
}

#[test]
fn fixed_read_preserves_separated_repeated_occurrences_across_daemon_restart() {
    use polylogue_model::read::ItemKind;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-fixed");
    std::fs::create_dir_all(&project).unwrap();
    let a = "first source message";
    let b = "second source message λ🙂 ".repeat(160);
    std::fs::write(
        project.join("fixed.jsonl"),
        line("a", "fixed", a) + &line("b", "fixed", &b),
    )
    .unwrap();
    let env = crate::Fixture::under(dir.path());
    let daemon = start_daemon(&env);
    wait_status(&env, |status| status["store"]["messages"] == 2);

    let mut child = command(&env)
        .args([
            "--json",
            "--deadline",
            "none",
            "-",
            "read",
            "--view",
            "dialogue",
            "--budget",
            "256",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"message:claude-code:b\nmessage:claude-code:a\nmessage:claude-code:b\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let first = read_page(json(&output));
    let next = first
        .document
        .footer
        .next
        .as_ref()
        .expect("fixed read spans pages");
    let second = followed_page(&env, next);

    let walk = |second: ReadPage| {
        let mut items = Items::default();
        items.extend(&first.document.items);
        let mut page = second;
        let mut cursors = std::collections::BTreeSet::new();
        for _ in 0..128 {
            assert!(
                !page.document.items.is_empty(),
                "fixed page made no progress"
            );
            items.extend(&page.document.items);
            let Some(next) = page.document.footer.next else {
                return items.finish();
            };
            assert!(
                cursors.insert(serde_json::to_string(&next.request).unwrap()),
                "repeated continuation"
            );
            page = followed_page(&env, &next);
        }
        panic!("fixed read did not finish");
    };
    let complete = walk(second.clone());
    let text: Vec<_> = complete
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some((
                item.source.message.as_ref().unwrap().to_string(),
                text.as_str(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        text,
        [
            ("claude-code:b".to_owned(), b.as_str()),
            ("claude-code:a".to_owned(), a),
            ("claude-code:b".to_owned(), b.as_str()),
        ]
    );

    drop(daemon);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let resumed = followed_page(&env, next);
    assert_eq!(resumed.document.items, second.document.items);
    let previous = resumed
        .document
        .footer
        .previous
        .as_ref()
        .expect("return to the start");
    let returned = followed_page(&env, previous);
    assert_eq!(returned.document.items, first.document.items);
    let forward = returned
        .document
        .footer
        .next
        .as_ref()
        .expect("return to the boundary");
    let reopened = followed_page(&env, forward);
    assert_eq!(reopened.document.items, resumed.document.items);
    assert_eq!(walk(reopened), complete);
}

#[test]
fn fixed_1050_references_continue_with_one_run_across_daemon_restart() {
    use std::io::Write as _;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let project = home.join(".claude/projects/-fixed");
    std::fs::create_dir_all(&project).unwrap();
    let capture: String = (0..1049)
        .map(|n| {
            line(
                &format!("fixed-{n:04}"),
                "fixed",
                &format!("Fixed selection marker {n:04}."),
            )
        })
        .collect();
    std::fs::write(project.join("fixed.jsonl"), capture).unwrap();
    let env = crate::Fixture::under(dir.path());
    let daemon = start_daemon(&env);
    wait_status(&env, |status| status["store"]["messages"] == 1049);
    let mut child = command(&env)
        .args([
            "--json",
            "--deadline",
            "none",
            "-",
            "read",
            "--view",
            "dialogue",
            "--budget",
            "none",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut input = child.stdin.take().unwrap();
        // Descending order, with an adjacent repeated occurrence at its head.
        writeln!(input, "message:claude-code:fixed-1048").unwrap();
        for n in (0..1049).rev() {
            writeln!(input, "message:claude-code:fixed-{n:04}").unwrap();
        }
    }
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success(), "{result:?}");
    let first = read_page(json(&result));
    let next = first
        .document
        .footer
        .next
        .as_ref()
        .expect("first page continues");
    let arguments = &next.request.arguments;
    let run = arguments["steps"][0]["fixed_run"].as_str().unwrap();
    assert!(arguments["references"].is_null());
    assert!(arguments["selection"].is_null());
    assert_eq!(next.request.deadline, command_surface::Deadline::None);
    assert!(serde_json::to_vec(next).unwrap().len() < 4096);
    let first_body = serde_json::to_string(&first.document.items).unwrap();
    assert!(first_body.matches("Fixed selection marker 1048.").count() >= 2);
    assert!(first_body.find("marker 1048").unwrap() < first_body.find("marker 1047").unwrap());

    drop(daemon);
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let second = followed_page(&env, next);
    assert_ne!(second.document.items, first.document.items);
    let previous = second.document.footer.previous.as_ref().unwrap();
    assert_eq!(previous.request.arguments["steps"][0]["fixed_run"], run);
    let returned = followed_page(&env, previous);
    assert_eq!(returned.document.items, first.document.items);
    let restarted = cli(
        &env,
        &[
            "--json",
            "--deadline",
            "none",
            "read",
            "--fixed-run",
            run,
            "--view",
            "dialogue",
            "--budget",
            "none",
        ],
    );
    assert!(restarted.status.success(), "{restarted:?}");
    let restarted = read_page(json(&restarted));
    assert_eq!(restarted.document.items, first.document.items);
    assert_eq!(restarted.document.header, first.document.header);
}

#[test]
fn redirected_rows_preserve_the_last_displayed_listing() {
    use rustix::pty::{OpenptFlags, grantpt, ioctl_tiocgptpeer, openpt, unlockpt};
    let dir = tempfile::tempdir().unwrap();
    let (env, daemon) = three_prompts(dir.path());
    let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
    let master = openpt(flags).unwrap();
    grantpt(&master).unwrap();
    unlockpt(&master).unwrap();
    let slave = std::fs::File::from(ioctl_tiocgptpeer(&master, flags).unwrap());
    let tty = || slave.try_clone().unwrap();
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Err(error) = std::io::Read::read_to_end(&mut std::fs::File::from(master), &mut bytes)
        {
            assert_eq!(error.raw_os_error(), Some(5));
        }
        bytes
    });
    let shown = env
        .command()
        .stdin(tty())
        .stdout(tty())
        .env("PAGER", "cat")
        .arg("sessions")
        .output()
        .unwrap();
    assert!(shown.status.success(), "{shown:?}");
    let redirected = env
        .command()
        .stdin(tty())
        .stderr(tty())
        .stdout(std::fs::File::create(dir.path().join("rows")).unwrap())
        .arg("messages")
        .output()
        .unwrap();
    assert!(redirected.status.success(), "{redirected:?}");
    let read = env
        .command()
        .stdin(tty())
        .stdout(tty())
        .env("PAGER", "cat")
        .args(["@1", "read"])
        .output()
        .unwrap();
    assert!(read.status.success(), "{read:?}");
    drop(slave);
    drop(daemon);
    let shown = String::from_utf8(reader.join().unwrap()).unwrap();
    assert!(
        shown.contains("opening question") && shown.contains("third marker gamma"),
        "{shown}"
    );
}
