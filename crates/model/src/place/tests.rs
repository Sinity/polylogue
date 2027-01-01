use super::*;

fn shell(command: &str) -> (Vec<String>, Vec<String>) {
    let found = call_directories(ToolAction::Shell, None, None, Some(command));
    (
        found.worked.into_iter().collect(),
        found.arguments.into_iter().collect(),
    )
}

#[test]
fn one_remote_in_every_form_is_one_repository() {
    for form in [
        "https://example.org/op/morrow.git",
        "https://token@example.org/op/morrow",
        "git@example.org:op/morrow.git",
        "ssh://git@example.org:22/op/Morrow.git/",
    ] {
        assert_eq!(
            normalize_remote(form).as_deref(),
            Some("example.org/op/morrow"),
            "{form}"
        );
    }
    assert_eq!(
        normalize_remote("/srv/git/morrow.git").as_deref(),
        Some("/srv/git/morrow")
    );
    assert_eq!(normalize_remote("  "), None);
}

#[test]
fn an_empty_repository_has_no_identity() {
    assert_eq!(RepositoryIdentity::default().key(), None);
    let rooted = RepositoryIdentity {
        remote: None,
        root_commits: vec!["b".into(), "a".into()],
    };
    assert_eq!(rooted.key().as_deref(), Some("root:a"));
}

#[test]
fn a_command_works_where_it_changes_to_and_mentions_what_it_names() {
    let one = |dir: &str| (vec![dir.to_owned()], Vec::new());
    assert_eq!(
        shell("cd /home/op/morrow/code && cargo test"),
        one("/home/op/morrow/code")
    );
    assert_eq!(
        shell("git -C /home/op/morrow/code status"),
        one("/home/op/morrow/code")
    );
    assert_eq!(
        shell("cd /home/op/morrow && cd code/../notes && ls"),
        (
            vec!["/home/op/morrow".into(), "/home/op/morrow/notes".into()],
            vec![]
        )
    );
    assert_eq!(
        shell("cat /home/op/acme/api/main.rs /home/op/acme/web"),
        (
            vec![],
            vec!["/home/op/acme/api".into(), "/home/op/acme/web".into()]
        )
    );
    assert_eq!(
        shell("rg '/start/of' --glob=/home/op/acme/api/*.rs /home/op/acme/web/src"),
        (
            vec![],
            vec!["/home/op/acme/api".into(), "/home/op/acme/web/src".into()]
        )
    );
}

#[test]
fn loops_and_heredocs_are_read_up_to_their_data() {
    assert_eq!(
        shell("for f in a b; do cd /home/op/acme/api; done").0,
        ["/home/op/acme/api"]
    );
    assert_eq!(
        shell("cd /home/op/acme/api\ncat > x <<'E'\ncd /home/op/acme/web\nE"),
        (vec!["/home/op/acme/api".into()], vec![])
    );
}

#[test]
fn what_cannot_be_resolved_or_is_no_place_says_nothing() {
    for command in [
        "cargo test",
        "cd code && cargo test",
        "cd $DIR && ls",
        "cd ~/morrow",
        "cat /tmp/x/out.txt /usr/lib/y /proc/1/stat",
        "echo /home/op/acme/api",
        "sed -n '/start/,/home/p' notes.md",
        "ls /home/op/tmp/claude-1000/scratch/a",
        "cat /home/op/.claude/projects/morrow/a/tool.txt",
    ] {
        assert_eq!(shell(command), (vec![], vec![]), "{command}");
    }
}

#[test]
fn a_calls_own_directory_counts_unless_the_command_leaves_it() {
    let run = |command| {
        call_directories(
            ToolAction::Shell,
            Some("/home/op/acme/api"),
            None,
            Some(command),
        )
        .worked
        .into_iter()
        .collect::<Vec<_>>()
    };
    assert_eq!(run("cargo test"), ["/home/op/acme/api"]);
    assert_eq!(run("cd ../web && npm test"), ["/home/op/acme/web"]);
}

#[test]
fn a_file_tool_works_in_the_files_directory_only_when_it_writes() {
    let path = Some("/home/op/morrow/notes.md");
    let edit = call_directories(ToolAction::FileEdit, None, path, None);
    assert!(edit.worked.contains("/home/op/morrow") && edit.mentioned.is_empty());
    let read = call_directories(ToolAction::FileRead, None, path, None);
    assert!(read.mentioned.contains("/home/op/morrow") && read.worked.is_empty());
}

#[test]
fn git_directories_are_the_start_and_what_cd_and_git_name() {
    let of = |command: &str| {
        let found = git_directories(Some("/start"), command);
        (found.named, found.unresolved)
    };
    let named = |rest: &[&str]| {
        let all = std::iter::once(&"/start").chain(rest);
        all.map(|d| (*d).to_owned()).collect::<Vec<_>>()
    };
    assert_eq!(of("git commit -qm x"), (named(&[]), false));
    assert_eq!(
        of("cd /w/a && git add . && git commit -q"),
        (named(&["/w/a"]), false)
    );
    assert_eq!(
        of("cd sub; git -C ../../b log"),
        (named(&["/start/sub", "/b"]), false)
    );
    assert_eq!(
        of("(cd /w/a && git commit -qm x)"),
        (named(&["/w/a"]), false)
    );
    // The message is data, whatever it says; what follows it is not.
    assert_eq!(
        of("cd /w/a; git commit -q -F - <<'E'\ncd /no && git x\nE\ngit -C /w/b status"),
        (named(&["/w/a", "/w/b"]), false)
    );
}

#[test]
fn git_where_the_text_does_not_say_is_unresolved() {
    let unresolved = |command: &str| git_directories(Some("/start"), command).unresolved;
    assert!(unresolved("cd $W && git commit -qm x"));
    assert!(unresolved("git -C \"$W\" commit -qm x"));
    assert!(unresolved(
        "for d in a b; do\ncd $d; git commit -qm x\ndone"
    ));
    assert!(unresolved("git --git-dir=/x/.git commit-tree"));
    assert!(git_directories(None, "git status").unresolved);
    // Without Git there, where it is does not matter.
    assert!(!unresolved("cd $W && ls"));
    assert!(!unresolved("cd $W; cd /w/a; git status"));
}

#[test]
fn runner_directories_survive_quoting_and_heredoc_removal() {
    let command = "nix develop --command git -C '/home/op/work tree' status";
    let dir = "/home/op/work tree";
    assert_eq!(shell(command), (vec![dir.to_owned()], vec![]));
    assert_eq!(git_directories(None, command).named, [dir]);
    let script = format!("cat <<'EOF'\ngit -C /home/op/wrong status\nEOF\n{command}");
    assert_eq!(git_directories(None, &script).named, [dir]);
}

#[test]
fn shared_invocations_keep_the_directory_rules_for_scripts() {
    for source in [
        "cd /home/op/work && git status",
        "flock lock git -C '/home/op/work tree' status",
        "for dir in x; do cd /home/op/code; done",
        "git -C /home/op/code commit -F - <<EOF\ncd /home/op/data\nEOF",
        "if true; then git -C /home/op/code status; fi",
        "echo '<<not a heredoc' && cd /home/op/code",
        "cat <<< here",
    ] {
        let call = Invocation::from(source.to_owned());
        let places = invocation_directories(ToolAction::Shell, None, None, Some(&call));
        assert_eq!(
            places,
            call_directories(ToolAction::Shell, None, None, Some(source)),
            "{source}"
        );
        assert_eq!(call.effective(), effective_commands(source), "{source}");
    }
}
