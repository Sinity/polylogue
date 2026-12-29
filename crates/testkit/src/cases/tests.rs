use super::facts::list;
use super::runner::changed_since_build;
use super::*;
use std::time::{Duration, SystemTime};

const SMALL: &str = r#"
about = "one prompt"

[[file]]
name = "one"
at = ".claude/projects/-proj/one.jsonl"
claude = [
  { user = "u1", session = "one", says = "a prompt" },
  { user = "u2", session = "one", says = "more" },
]

[facts]
sessions = ["claude-code:one"]

[[facts.session]]
id = "claude-code:one"
texts = ["a prompt", "more"]
"#;

fn directory(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    dir
}

/// What reading `SMALL` with `from` replaced by `to` says.
fn refusal(from: &str, to: &str) -> String {
    assert!(SMALL.contains(from), "{from}");
    let dir = directory(&[("small.toml", &SMALL.replacen(from, to, 1))]);
    cases(dir.path()).expect_err(to).join("\n")
}

#[test]
fn a_case_that_says_something_unknown_twice_or_nothing_is_refused() {
    for (from, to, says) in [
        ("about =", "abuot =", "unknown field `abuot`"),
        ("says = \"more\"", "say = \"more\"", "unknown field `say`"),
        ("texts =", "text =", "unknown field `text`"),
        ("texts = [\"a prompt\", \"more\"]", "", "state nothing"),
        (
            "[facts]",
            "[[file]]\nname = \"one\"\nat = \"b\"\ntext = \"\"\n\n[facts]",
            "two files are named one",
        ),
        (
            "name = \"one\"",
            "name = \"one\"\nname = \"two\"",
            "duplicate key",
        ),
        (
            "name = \"one\"",
            "name = \"one\"\ntext = \"twice\"",
            "give its contents once",
        ),
        (
            "at = \".claude",
            "at = \"../.claude",
            "not a plain relative path",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = []\n\n[facts]",
            "has no steps",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = [\"stoer\"]\n\n[facts]",
            "unknown variant `stoer`",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = [{ write = { file = \"three\" } }]\n\n[facts]",
            "no file is named three",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = [{ write = { file = \"one\", lines = 9 } }]\n\n[facts]",
            "fewer than 9 lines",
        ),
        (
            "[facts]",
            "[[file]]\nname = \"again\"\nat = \".claude/projects/-proj/one.jsonl\"\ntext = \"\"\n\n[[way]]\nname = \"w\"\nsteps = [{ write = { file = \"again\" } }]\n\n[facts]",
            "again is a later contents of its file",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = [{ append_lines = { file = \"one\", from = 1, to = 1 } }]\n\n[facts]",
            "no line of one lies after 1",
        ),
        (
            "[facts]",
            "[[way]]\nname = \"w\"\nsteps = [{ fails_at = { point = \"nowhere\" } }]\n\n[facts]",
            "nowhere is no declared fault point",
        ),
    ] {
        let refused = refusal(from, to);
        assert!(refused.contains(says), "{to}: {refused}");
        assert!(refused.contains("small.toml"), "{refused}");
    }
}

#[test]
fn a_directory_accounts_for_every_file_and_every_name() {
    let asset = SMALL.replace(
        "[facts]",
        "[[file]]\nname = \"side\"\nat = \"side\"\nasset = \"small/side\"\n\n[facts]",
    );
    let dir = directory(&[
        ("small.toml", &asset),
        ("small/side", "x"),
        ("README.md", ""),
    ]);
    let read = cases(dir.path()).unwrap();
    assert_eq!(read[0].files[1].bytes, b"x");
    assert!(
        select(read, &["small".into(), "small".into()])
            .unwrap_err()
            .contains("twice")
    );
    let other = select(cases(dir.path()).unwrap(), &["smal".into()]).unwrap_err();
    assert_eq!(other, "no case is called smal; there are small");

    std::fs::write(dir.path().join("small/left"), "").unwrap();
    assert!(cases(dir.path()).unwrap_err()[0].contains("no case reads this file"));
    assert!(cases(directory(&[]).path()).unwrap_err()[0].contains("no cases"));
}

/// The first difference names the line that states the fact, what is stated
/// and what is shown, and the way that showed it.
#[test]
fn a_wrong_fact_is_shown_with_its_line() {
    let dir = directory(&[
        ("right.toml", SMALL),
        (
            "wrong.toml",
            &SMALL.replace("[\"a prompt\", \"more\"]", "[\"a prompt\", \"less\"]"),
        ),
    ]);
    let read = cases(dir.path()).unwrap();
    assert_eq!(read[0].run(), Ok(()));
    let failure = read[1].run().unwrap_err();
    assert_eq!(failure.way, "each file whole");
    let expected = "wrong.toml:17: the texts of claude-code:one, entry 2 (stated 2, shown 2)\n  stated: \"less\"\n  shown:  \"more\"";
    assert!(failure.what.ends_with(expected), "{failure}");
}

#[test]
fn a_dropped_entry_is_the_difference_and_not_all_after_it() {
    let texts = |list: &[&str]| list.iter().map(ToString::to_string).collect::<Vec<_>>();
    let all = texts(&["a", "b", "b", "c"]);
    let shown = |expected: &[String], shown: &[String]| {
        list("the events", 3, expected, shown).map(|d| d.to_string())
    };
    assert_eq!(shown(&all, &all), None);
    assert_eq!(
        shown(&all, &texts(&["a", "b", "c"])).unwrap(),
        "3: the events, entry 3 (stated 4, shown 3)\n  stated: \"b\"\n  shown:  \"c\"\n  only this entry is missing"
    );
    assert_eq!(
        shown(&texts(&["a"]), &texts(&["a", "a"])).unwrap(),
        "3: the events, entry 2 (stated 1, shown 2)\n  stated: nothing\n  shown:  \"a\"\n  only this entry was added"
    );
}

#[test]
fn a_program_is_older_than_a_file_changed_since_its_build_began() {
    let dir = directory(&[
        ("program", ""),
        ("with space.rs", ""),
        ("b.rs", ""),
        ("lock", ""),
    ]);
    let at = |name: &str| dir.path().join(name);
    let set = |name: &str, seconds: u64| {
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + seconds);
        let file = std::fs::File::options().write(true).open(at(name)).unwrap();
        file.set_modified(time).unwrap();
    };
    for name in ["with space.rs", "b.rs", "lock"] {
        set(name, 10);
    }
    set("program", 30);
    let program = at("program");
    let changed = || changed_since_build(&program, &[at("lock")]);
    assert!(changed().unwrap_err().contains("program.d"));
    let list = format!(
        "{}: {} {}\n",
        program.display(),
        at("with\\ space.rs").display(),
        at("b.rs").display()
    );
    std::fs::write(at("program.d"), list).unwrap();
    assert_eq!(changed().unwrap(), Vec::<PathBuf>::new());
    set("with space.rs", 40);
    assert_eq!(changed().unwrap(), [at("with space.rs")]);
    set("with space.rs", 25);
    assert_eq!(changed().unwrap(), Vec::<PathBuf>::new());
    // The build began at 20: the edit at 25 fell inside it.
    std::fs::write(at("program.built"), "").unwrap();
    set("program.built", 20);
    assert_eq!(changed().unwrap(), [at("with space.rs")]);
    std::fs::remove_file(at("b.rs")).unwrap();
    assert_eq!(changed().unwrap().len(), 2);
}

/// Every planted defect fails the restore case, each for its own reason.
#[test]
fn a_defect_in_the_way_to_a_new_archive_fails_for_its_own_reason() {
    use crate::authored::{Defect, plant};
    let case = Case::read(&case_dir().join("restore-while-live.toml")).unwrap();
    for (defect, says) in [
        (
            Defect::LosesAnEqualEvent,
            &[
                "the events of claude-code:morning, entry 3 (stated 3, shown 2)",
                "only this entry is missing",
            ][..],
        ),
        (
            Defect::RepeatsARecord,
            &[
                "the notes, entry 3 (stated 2, shown 3)",
                "the second binary",
                "only this entry was added",
            ],
        ),
        (
            Defect::CarriesALaterNote,
            &[
                "the notes, entry 3 (stated 2, shown 3)",
                "written after the cut",
                "only this entry was added",
            ],
        ),
        (
            Defect::ReadsTheLeftArchive,
            &[
                "the archive that was left was read: {\"index/generation-",
                "/index.db\"}",
            ],
        ),
        (
            Defect::SendsAgain,
            &[
                "the briefs sent, entry 2 (stated 1, shown 2)",
                "nine minutes",
                "only this entry was added",
            ],
        ),
    ] {
        plant(Some(defect));
        let failure = case.run();
        plant(None);
        let failure = failure.expect_err(&format!("{defect:?}")).to_string();
        for part in says {
            assert!(failure.contains(part), "{defect:?}: {failure}");
        }
        assert!(
            failure.contains("delivered: left while a session goes on"),
            "{failure}"
        );
    }
}

/// The case of two packs fails for its own reason when a record is repeated,
/// a brief is sent again, the archive that was left is read, or a pack lacks
/// a body that a message names.
#[test]
fn a_defect_in_the_way_through_packs_fails_for_its_own_reason() {
    use crate::authored::{Defect, plant};
    let case = Case::read(&case_dir().join("restore-by-pack.toml")).unwrap();
    for (defect, says) in [
        (
            Defect::RepeatsARecord,
            &["the notes, entry", "only this entry was added"][..],
        ),
        (
            Defect::SendsAgain,
            &[
                "the briefs sent, entry 2 (stated 1, shown 2)",
                "only this entry was added",
            ],
        ),
        (
            Defect::ReadsTheLeftArchive,
            &["the archive that was left was read: {\"index/generation-"],
        ),
        (
            Defect::LacksABody,
            &[
                "the restored archive is not whole:\n  BodyMissing message:chatgpt:",
                "body 1f7f4989fd253744027bcf2543ca271171ff2a75488870c84144365bfb00c481 named by",
            ],
        ),
    ] {
        plant(Some(defect));
        let failure = case.run();
        plant(None);
        let failure = failure.expect_err(&format!("{defect:?}")).to_string();
        for part in says {
            assert!(failure.contains(part), "{defect:?}: {failure}");
        }
        assert!(failure.contains("delivered: two packs"), "{failure}");
    }
}

/// The case holds what it is there for: a file first seen at another path
/// with the bytes of an earlier chain, which adds none. The archive that was
/// left and the new one each read it that way, by clocks that stood still.
#[test]
fn a_file_seen_through_another_path_returns_to_its_earlier_chain() {
    let case = Case::read(&case_dir().join("restore-by-pack.toml")).unwrap();
    let mut home = crate::ClaudeHome::new();
    home.root = home.dir.path().join("archive-0");
    let (engine, _lock) =
        crate::schedule::deliver_all(&home, &case.files, &case.authored, &case.ways[0].1, None);
    drop(engine);
    for recorder in [1, 2] {
        assert_eq!(
            home.count(&format!(
                "SELECT count(*) AS n FROM inputs.revision
                 WHERE kind = 'first' AND chain <> number AND recorder = {recorder}"
            )),
            1,
            "{recorder}"
        );
    }
}

#[test]
fn the_restored_query_must_use_the_right_embedding_space() {
    use crate::authored::{Defect, plant};
    let mut case = Case::read(&case_dir().join("restore-while-live.toml")).unwrap();
    case.ways.retain(|(_, way)| {
        way.steps
            .iter()
            .any(|step| matches!(step, crate::schedule::ScheduleStep::CheckVectors))
    });
    assert_eq!(case.ways.len(), 1);
    plant(Some(Defect::StaleVector));
    let failure = case.run();
    plant(None);
    let failure = failure.unwrap_err().to_string();
    assert!(
        failure.contains("the current query vector changed"),
        "{failure}"
    );
}

#[test]
fn the_browser_message_must_still_open_its_attachment() {
    let mut case = Case::read(&case_dir().join("restore-while-live.toml")).unwrap();
    let file = case
        .files
        .iter_mut()
        .find(|f| f.path.extension().is_some_and(|ext| ext == "pfile"))
        .unwrap();
    file.path.set_file_name("held.pfile");
    let error = case.run().unwrap_err().to_string();
    assert!(
        error.contains("the attachments of chatgpt:fixture")
            && error.contains("only this entry is missing"),
        "{error}"
    );
}

#[test]
fn the_claim_and_translation_must_still_refer_to_the_right_original() {
    for (claim, reason) in [
        (true, "the claims, entry 1"),
        (false, "translation does not match the source"),
    ] {
        let mut case = Case::read(&case_dir().join("restore-while-live.toml")).unwrap();
        for record in &mut case.authored {
            match record {
                Authored::Claim { evidence, .. } if claim => {
                    *evidence = "message:claude-code:m1".into()
                }
                Authored::Translation { original, .. } if !claim => {
                    *original = "a different original".into()
                }
                _ => {}
            }
        }
        let failure = case.run().unwrap_err().to_string();
        assert!(failure.contains(reason), "{failure}");
    }
}
