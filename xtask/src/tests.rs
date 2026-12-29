use super::*;
use std::path::Path;
use std::{fs, io::Write};

fn owned(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| (*arg).to_owned()).collect()
}

#[test]
fn a_host_without_the_counter_leaves_out_what_needs_it_in_every_filter() {
    let left = |args: &[&str]| without_instructions(owned(args));
    let none = format!("not {BY_INSTRUCTIONS}");
    assert_eq!(
        left(&["-p", "one", "--", "--exact"]),
        owned(&["-p", "one", "-E", &none, "--", "--exact"])
    );
    assert_eq!(
        left(&["-E", "test(a)", "--filterset=test(b) | test(c)"]),
        owned(&[
            "-E",
            &format!("(test(a)) & {none}"),
            &format!("--filterset=(test(b) | test(c)) & {none}"),
        ])
    );
}

#[test]
fn only_known_unrelated_changes_skip_nix_and_extension_checks() {
    let mut files = owned(&[
        "crates/store/src/lib.rs",
        "xtask/src/main.rs",
        "docs/index.md",
    ]);
    assert!(!needs_nix_and_extension(&files));
    assert!(needs_nix_and_extension(&[]));
    for input in [
        "flake.lock",
        "crates/store/src/schema/inputs/0002.sql",
        "extension/src/providers.js",
        "docs/example.nix",
        "Cargo.toml",
        "new-input",
    ] {
        files.push(input.into());
        assert!(needs_nix_and_extension(&files), "{input}");
        files.pop();
    }
}

fn lock_fixture(root: &Path) {
    // Disk scratch may be under target/. A parent link-common config would
    // otherwise direct generate-lockfile into the real checkout's linked lock.
    fs::create_dir(root.join(".cargo")).unwrap();
    fs::write(
        root.join(".cargo/config.toml"),
        "[resolver]\nlockfile-path = 'Cargo.lock'\n",
    )
    .unwrap();
    let lockfile = devkit::cargo_command()
        .args(["generate-lockfile", "--offline"])
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        lockfile.status.success(),
        "{}",
        String::from_utf8_lossy(&lockfile.stderr)
    );
    assert!(root.join("Cargo.lock").is_file());
}

fn landing_tests(root: &Path) -> Vec<devkit::TestOutcome> {
    let mut run = Run::unrecorded("landing", "test", &[]);
    run.root = root.into();
    run.tree = devkit::Tree::observe(root);
    let changes = Changes::capture(root, "HEAD", &run.tree).unwrap();
    let filter = merge_tests(changes.files());
    let args = ["--base", "HEAD", "-E", &filter];
    let mut options = nextest(test_arguments(&owned(&args)));
    options.env.push((
        "CARGO_TARGET_DIR".into(),
        root.join("target").display().to_string(),
    ));
    options.allow_no_tests = true;
    run.nextest("test", &options).unwrap();
    run.tests
}

#[test]
fn landing_checks_the_consumers_of_settings_and_the_generated_manual() {
    let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let root = dir.path();
    let write = |path: &str, text: &str| {
        let path = root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    };
    write(
        "Cargo.toml",
        "[workspace]\nmembers=['crates/*']\nresolver='3'\n",
    );
    write(".gitignore", "/target/\n");
    write(
        "crates/model/Cargo.toml",
        "[package]\nname='polylogue-model'\nversion='0.1.0'\nedition='2024'\n",
    );
    write("crates/model/src/lib.rs", "pub mod settings;");
    let settings = "crates/model/src/settings.rs";
    let declaration = |path, text: &str| write(path, &format!("pub const TEXT: &str = {text:?};"));
    declaration(settings, "old");
    write(
        "crates/polylogue/Cargo.toml",
        "[package]\nname='polylogue'\nversion='0.1.0'\nedition='2024'\n[dependencies]\npolylogue-model={path='../model'}\n",
    );
    let steps = "crates/polylogue/src/protocol/steps.rs";
    let verbs = "crates/polylogue/src/protocol/verbs.rs";
    let annotate = "crates/polylogue/src/daemon/verbs/annotate.rs";
    declaration(steps, "note(text)");
    declaration(verbs, "note");
    write(annotate, "pub fn note() {}");
    write(
        "crates/polylogue/src/lib.rs",
        r#"
mod protocol { pub mod steps; pub mod verbs; #[cfg(test)] mod tests; }
fn manual() -> String { format!("{} {}", protocol::steps::TEXT, protocol::verbs::TEXT) }
mod brief;
#[cfg(test)] mod tests;
"#,
    );
    write("crates/polylogue/src/protocol/tests.rs", "");
    write(
        "crates/polylogue/src/tests.rs",
        r#"
#[test] fn every_catalog_key_changes_an_output() {
    assert_eq!(polylogue_model::settings::TEXT, "page.look");
}
#[test] fn ordinary() {}
"#,
    );
    write(
        "crates/polylogue/src/brief.rs",
        "mod directory; mod fit; mod notes; #[cfg(test)] mod tests;",
    );
    for module in ["directory", "fit", "notes"] {
        write(&format!("crates/polylogue/src/brief/{module}.rs"), "");
    }
    write(
        "crates/polylogue/src/brief/tests.rs",
        r#"
#[test] fn a_directory_of_many_sessions_lists_whole_titles() {
    assert!(crate::manual().contains("alternatives"));
}
#[test] fn ordinary() {}
"#,
    );
    lock_fixture(root);
    git(root, &["init", "-q"]);
    git(root, &["add", "."]);
    git(root, &["commit", "-qm", "baseline"]);
    let selected = || {
        let mut names: Vec<_> = landing_tests(root)
            .into_iter()
            .filter(|test| test.status == TestStatus::Passed)
            .map(|test| test.name)
            .collect();
        names.sort();
        names
    };

    let catalog = "tests::every_catalog_key_changes_an_output";
    let brief = "brief::tests::a_directory_of_many_sessions_lists_whole_titles";
    declaration(settings, "page.look");
    assert_eq!(selected(), [catalog]);

    // Earlier files already select both packages in a mixed change.
    write(
        "crates/model/src/lib.rs",
        "pub mod settings; pub mod page {}",
    );
    write(annotate, "pub fn note(alternatives: &[String]) {}");
    write("docs/pages.md", "Page arrangements");
    declaration(steps, "note(text, alternatives?)");
    declaration(verbs, "note --alternatives x");
    assert_eq!(selected(), [brief, catalog]);

    declaration(settings, "old");
    declaration(verbs, "note");
    assert_eq!(selected(), [brief]);
    declaration(steps, "note(text)");
    assert!(selected().is_empty());
    declaration(verbs, "note --alternatives x");
    assert_eq!(selected(), [brief]);

    // With both inputs in place, change just one consumer file at a time.
    declaration(settings, "page.look");
    git(root, &["add", "."]);
    git(root, &["commit", "-qm", "updated declarations"]);
    for (module, expected) in [
        ("tests.rs", Some(catalog)),
        ("brief/tests.rs", Some(brief)),
        ("brief.rs", Some(brief)),
        ("brief/directory.rs", Some(brief)),
        ("brief/fit.rs", Some(brief)),
        ("brief/notes.rs", None),
        ("protocol/tests.rs", None),
        ("lib.rs", None),
    ] {
        let path = format!("crates/polylogue/src/{module}");
        let original = fs::read_to_string(root.join(&path)).unwrap();
        write(&path, &format!("{original}\npub fn added() {{}}"));
        assert_eq!(selected(), expected.as_slice(), "{module}");
        write(&path, &original);
    }
}

#[test]
fn landing_skips_example_readers_but_builds_and_runs_the_affected_recovery_test() {
    let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("app/src")).unwrap();
    fs::create_dir(root.join("docs")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers=['app']\nresolver='3'\n",
    )
    .unwrap();
    fs::write(
        root.join("app/Cargo.toml"),
        "[package]\nname='polylogue'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    fs::write(root.join("app/src/lib.rs"), r#"
#[test]
fn every_docs_example_parses() { std::fs::read_dir("../docs").unwrap(); }
#[test]
fn published_mcp_calls_parse_with_the_serving_declarations() { std::fs::read_dir("../docs").unwrap(); }
#[test]
fn recovery() { assert_eq!(include_str!("../../docs/state.md"), "revised"); }
"#).unwrap();
    fs::write(root.join("docs/cli.md"), "example").unwrap();
    fs::write(root.join("docs/state.md"), "fixture").unwrap();
    fs::write(root.join(".gitignore"), "/target/\n").unwrap();
    lock_fixture(root);
    git(root, &["init", "-q"]);
    git(root, &["add", "."]);
    git(root, &["commit", "-qm", "baseline"]);
    let deferred = || {
        let mut run = Run::unrecorded("doc-examples", "check", &[]);
        run.root = root.into();
        run.tree = devkit::Tree::observe(root);
        let selected = run
            .select_tests("test", nextest(owned(&["--base", "HEAD"])))
            .unwrap();
        deferred_examples(selected.comparison().unwrap())
    };
    fs::write(root.join("docs/cli.md"), "revised").unwrap();
    assert!(deferred());
    let tests = landing_tests(root);
    assert_eq!(tests.len(), 3);
    assert!(tests.iter().all(|t| t.status.as_str() == "filtered"));
    fs::write(root.join("docs/state.md"), "revised").unwrap();
    assert!(!deferred());
    assert!(
        landing_tests(root)
            .iter()
            .any(|t| t.name == "recovery" && t.status == TestStatus::Passed)
    );
    fs::write(root.join("docs/state.md"), "fixture").unwrap();
    fs::write(root.join("app/src/main.rs"), "fn main() {}").unwrap();
    assert!(!deferred());
}

#[test]
fn the_workspace_hack_is_skipped_while_linked() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    assert_eq!(workspace_hack_skip_reason(root), None);

    fs::create_dir(root.join(".cargo")).unwrap();
    fs::write(
        root.join(".cargo/local.toml"),
        "[patch.'https://github.com/Sinity/polylogue-sinex-common']\ndevkit = { path = '../common/crates/devkit' }\n",
    )
    .unwrap();
    assert_eq!(
        workspace_hack_skip_reason(root),
        Some("Skipped the workspace-hack because the shared crates are linked.")
    );
}

#[test]
fn a_test_command_builds_the_marked_targets_unless_it_names_some() {
    for (args, expected) in [
        (&[][..], &["--locked", "--tests"][..]),
        (
            &["-p", "polylogue-store", "--lib"],
            &["--locked", "-p", "polylogue-store", "--lib"],
        ),
        (&["--test=e2e"], &["--locked", "--test=e2e"]),
        (
            &["--test-threads", "2", "--", "--lib"],
            &["--locked", "--tests", "--test-threads", "2", "--", "--lib"],
        ),
    ] {
        assert_eq!(test_arguments(&owned(args)), owned(expected));
    }
}

#[test]
fn selections_build_their_packages_with_their_test_features() {
    // A compiler cache server runs outside the test's private mount.
    let fixture = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let root = fixture.path();
    fs::write(root.join("Cargo.toml"), "[workspace]\nmembers=['polylogue-model','polylogue-query','polylogue-sources','polylogue-store','polylogue-engine','polylogue-sinex','polylogue','helper']\nresolver='3'\n").unwrap();
    for (name, manifest, source) in [
        (
            "polylogue-model",
            "[features]\nfixture=[]\n",
            "pub fn assert_fixture() { assert!(cfg!(feature=\"fixture\")); }\n",
        ),
        (
            "polylogue-query",
            "[features]\nfixture=[]\n",
            "pub fn assert_fixture() { assert!(cfg!(feature=\"fixture\")); }\n",
        ),
        ("polylogue-sources", "", "#[test] fn sources_test() {}\n"),
        (
            "polylogue-store",
            r#"[features]
faults=[]
fixture=['polylogue-model/fixture','polylogue-query/fixture']
[dependencies]
helper={path='../helper'}
polylogue-model={path='../polylogue-model'}
polylogue-query={path='../polylogue-query'}
[dev-dependencies]
polylogue-store={path='.',features=['faults','fixture']}
"#,
            r#"
#[cfg(feature="faults")]
pub fn fixture_value() -> u32 { helper::value() }
#[test] #[cfg(feature="faults")]
fn selected_read() { assert_eq!(fixture_value(), 42); }
#[test] #[cfg(feature="fixture")]
fn selected_write() { polylogue_model::assert_fixture(); polylogue_query::assert_fixture(); }
#[test] #[ignore] fn selected_ignored() {}
"#,
        ),
        (
            "polylogue-engine",
            r#"[features]
faults=[]
fixture=[]
[dev-dependencies]
helper={path='../helper'}
polylogue-engine={path='.',features=['faults','fixture']}
"#,
            r#"
#[cfg(all(feature="faults", feature="fixture"))]
pub fn assert_fixture() {}
#[test] #[cfg(all(feature="faults", feature="fixture"))]
fn engine_restart() { assert_fixture(); }
"#,
        ),
        (
            "polylogue-sinex",
            "[dependencies]\npolylogue-store={path='../polylogue-store'}\npolylogue-engine={path='../polylogue-engine'}\n",
            "#[test] fn sinex_kinds() {}\n",
        ),
        (
            "polylogue",
            r#"[dev-dependencies]
polylogue-store={path='../polylogue-store',features=['faults','fixture']}
polylogue-engine={path='../polylogue-engine',features=['faults','fixture']}
"#,
            "#[test] fn application_test() { assert_eq!(polylogue_store::fixture_value(),42); polylogue_engine::assert_fixture(); }\n",
        ),
        (
            "helper",
            "",
            "pub fn value() -> u32 { 42 }\n#[test] fn helper_test() {}\n",
        ),
    ] {
        fs::create_dir_all(root.join(name).join("src")).unwrap();
        fs::write(
            root.join(name).join("Cargo.toml"),
            format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2024'\n{manifest}"),
        )
        .unwrap();
        fs::write(root.join(name).join("src/lib.rs"), source).unwrap();
    }
    let examples = root.join("polylogue-store/examples");
    fs::create_dir(&examples).unwrap();
    fs::write(
        examples.join("unselected.rs"),
        "compile_error!(\"a non-test example must not be compiled by default\");\nfn main() {}\n",
    )
    .unwrap();
    fs::write(
        examples.join("checked.rs"),
        "fn main() {}\n#[test] fn opted_in_example() { assert_eq!(helper::value(),42); }\n",
    )
    .unwrap();
    fs::OpenOptions::new()
        .append(true)
        .open(root.join("polylogue-store/Cargo.toml"))
        .unwrap()
        .write_all(b"\n[[example]]\nname='checked'\ntest=true\nrequired-features=['fixture']\n")
        .unwrap();
    lock_fixture(root);
    let execute = |args: &[&str]| {
        let mut run = Run::unrecorded("selection-fixture", "test", &[]);
        run.root = root.into();
        run.tree = devkit::Tree::observe(root);
        let mut options = nextest(test_arguments(&owned(args)));
        options.env.push((
            "CARGO_TARGET_DIR".into(),
            root.join("build").display().to_string(),
        ));
        options.allow_no_tests = args.contains(&"--partition");
        let result = run.nextest("test", &options);
        (run, result)
    };
    let unfiltered = |run: &Run| {
        let mut results: Vec<_> = run
            .tests
            .iter()
            .filter(|test| test.status.as_str() != "filtered")
            .map(|test| (test.name.clone(), test.status.as_str().to_owned()))
            .collect();
        results.sort();
        results
    };
    let expected = |pairs: &[(&str, &str)]| {
        pairs
            .iter()
            .map(|(name, status)| ((*name).to_owned(), (*status).to_owned()))
            .collect::<Vec<_>>()
    };
    let store = [
        ("opted_in_example", "passed"),
        ("selected_ignored", "ignored"),
        ("selected_read", "passed"),
        ("selected_write", "passed"),
    ];
    // The manifest edges enable the same gated cases in both selections.
    let (run, result) = execute(&[]);
    result.unwrap();
    let mut all = expected(&store);
    all.extend(expected(&[
        ("application_test", "passed"),
        ("engine_restart", "passed"),
        ("helper_test", "passed"),
        ("sinex_kinds", "passed"),
        ("sources_test", "passed"),
    ]));
    all.sort();
    assert_eq!(unfiltered(&run), all);

    // The same binaries still include ordinary tests at landing. Only
    // recovery runs here, while the full check above executes both.
    let (run, result) = execute(&["-E", MERGE_TESTS]);
    result.unwrap();
    let outcomes: Vec<_> = run
        .tests
        .iter()
        .map(|case| (case.name.as_str(), case.status.as_str()))
        .collect();
    assert!(outcomes.contains(&("engine_restart", "passed")));
    assert!(outcomes.contains(&("application_test", "filtered")));
    assert!(outcomes.contains(&("selected_write", "filtered")));

    let (run, result) = execute(&["-p", "polylogue-store"]);
    result.unwrap();
    assert_eq!(unfiltered(&run), expected(&store));

    let (run, result) = execute(&["-p", "polylogue"]);
    result.unwrap();
    assert_eq!(
        unfiltered(&run),
        expected(&[("application_test", "passed")])
    );

    let (run, result) = execute(&["-p", "polylogue-store", "-p", "polylogue-engine"]);
    result.unwrap();
    let mut selected = expected(&store);
    selected.extend(expected(&[("engine_restart", "passed")]));
    selected.sort();
    assert_eq!(unfiltered(&run), selected);

    let (run, result) = execute(&["-p", "polylogue-store", "--example", "unselected"]);
    assert!(result.is_err());
    assert!(run.diagnostics.iter().any(|diagnostic| {
        diagnostic
            .text
            .contains("a non-test example must not be compiled by default")
    }));

    let (run, result) = execute(&["--workspace", "--exclude", "polylogue-engine"]);
    result.unwrap();
    assert!(
        !unfiltered(&run)
            .iter()
            .any(|(name, _)| name == "engine_restart")
    );
    assert_eq!(unfiltered(&run).len(), all.len() - 1);

    // Partitions divide the selection; each part runs, even an empty one.
    let passed = |run: &Run| {
        run.tests
            .iter()
            .filter(|test| test.status == devkit::TestStatus::Passed)
            .map(|test| test.name.clone())
            .collect::<Vec<_>>()
    };
    let mut parts = Vec::new();
    for part in ["hash:1/2", "hash:2/2", "count:20/20"] {
        let (run, result) = execute(&["--partition", part]);
        result.unwrap();
        parts.push(passed(&run));
    }
    let mut divided: Vec<_> = parts[..2].concat();
    divided.sort();
    let mut every: Vec<_> = all
        .iter()
        .filter(|(_, status)| status == "passed")
        .map(|(name, _)| name.clone())
        .collect();
    every.sort();
    assert_eq!(divided, every);
    assert!(parts[2].is_empty(), "{:?}", parts[2]);

    fs::write(root.join(".gitignore"), "/build/\n/target/\n").unwrap();
    git(root, &["init", "-q"]);
    git(root, &["add", "."]);
    git(root, &["commit", "-qm", "baseline"]);
    git(root, &["branch", "upstream"]);
    fs::write(
        root.join("helper/src/lib.rs"),
        "pub fn value() -> u32 { 40 + 2 }\n#[test] fn helper_test() {}\n",
    )
    .unwrap();
    // devkit's selection reaches the store through its dependency on the
    // changed helper, intersected with the explicit package and filterset.
    let (run, result) = execute(&[
        "-ppolylogue-store",
        "-E",
        "test(selected_read)",
        "--base",
        "HEAD",
    ]);
    result.unwrap();
    assert_eq!(
        unfiltered(&run),
        expected(&[("selected_ignored", "ignored"), ("selected_read", "passed")])
    );
    // A selection builds its own packages' targets only: a broken
    // integration target of another package does not stop it.
    fs::create_dir(root.join("polylogue/tests")).unwrap();
    fs::write(
        root.join("polylogue/tests/unrelated.rs"),
        "compile_error!(\"unrelated application integration target\");\n",
    )
    .unwrap();
    fs::write(
        root.join("polylogue/src/main.rs"),
        "fn main() {}\n#[test] fn named_application_target() {}\n",
    )
    .unwrap();
    let (run, result) = execute(&["-p", "polylogue", "--bin", "polylogue"]);
    result.unwrap();
    assert_eq!(
        unfiltered(&run),
        expected(&[("named_application_target", "passed")])
    );
    let (run, result) = execute(&["-p", "polylogue-store", "--lib"]);
    result.unwrap();
    assert_eq!(
        unfiltered(&run),
        expected(&[
            ("selected_ignored", "ignored"),
            ("selected_read", "passed"),
            ("selected_write", "passed"),
        ])
    );
    let (run, result) = execute(&["-p", "polylogue-store"]);
    result.unwrap();
    assert_eq!(unfiltered(&run), expected(&store));
    let (run, result) = execute(&["-p", "polylogue"]);
    assert!(result.is_err());
    assert!(run.diagnostics.iter().any(|diagnostic| {
        diagnostic
            .text
            .contains("unrelated application integration target")
    }));
}

fn git(root: &Path, args: &[&str]) {
    let output = std::process::Command::new("git")
        .current_dir(root)
        .args([
            "-c",
            "user.name=Example",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn development_commands_have_the_shared_surface() {
    use clap::CommandFactory;
    let cli = crate::Cli::command();
    for verb in devkit::cli::tools::VERBS {
        assert!(cli.find_subcommand(verb).is_some(), "missing {verb}");
    }
    cli.debug_assert();
}

#[test]
fn build_parses_the_profile_and_cargo_message_format() {
    let args = [
        "-p",
        "polylogue",
        "--bin",
        "polylogue",
        "--profile",
        "profiling",
        "--message-format=json-render-diagnostics",
    ];
    let Cli::Build { args: parsed } =
        Cli::try_parse_from([&["xtask", "build"][..], &args].concat()).unwrap()
    else {
        panic!("expected build")
    };
    assert_eq!(parsed, args);
}
