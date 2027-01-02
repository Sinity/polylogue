use super::*;

fn layouts(files: &[(&str, &str)], rules: &[(&str, u64)]) -> Layouts {
    Layouts {
        files: files
            .iter()
            .map(|(path, sql)| ((*path).to_owned(), words(sql)))
            .collect(),
        rules: rules
            .iter()
            .map(|(name, n)| ((*name).to_owned(), *n))
            .collect(),
    }
}

#[test]
fn a_numbered_file_is_never_edited_or_removed() {
    let base = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b); -- one"),
            ("inputs/0002.sql", "CREATE TABLE c (d);"),
            ("index/parse/0001.sql", "CREATE TABLE e (f);"),
        ],
        &[("parse", 6)],
    );
    let head = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b, c);"),
            ("index/parse/0001.sql", "CREATE TABLE e (g);"),
        ],
        &[("parse", 5)],
    );
    assert_eq!(
        steps_back(&base, &head),
        [
            "the rule of index group `parse` went from 6 to 5",
            "inputs/0001.sql was edited: add the next numbered file",
            "inputs/0002.sql was removed",
        ]
    );
    let same_rule = layouts(
        &[("index/parse/0001.sql", "CREATE TABLE e (g);")],
        &[("parse", 6)],
    );
    assert_eq!(steps_back(&base, &same_rule).len(), 3);
}

/// Another comment changes no layout, a later file adds to one, and a raised
/// rule makes the group's tables again. A tree from before numbered files
/// declares nothing to keep.
#[test]
fn a_later_file_a_raised_rule_and_another_comment_go_forward() {
    let base = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b); -- one"),
            ("index/parse/0001.sql", "CREATE TABLE e (f);"),
        ],
        &[("parse", 6), ("live", 1)],
    );
    assert!(steps_back(&base, &base.clone()).is_empty());
    let head = layouts(
        &[
            ("inputs/0001.sql", "-- the first\nCREATE TABLE a (b);"),
            ("inputs/0002.sql", "CREATE TABLE c (d);"),
            ("index/parse/0001.sql", "CREATE TABLE e (g);"),
        ],
        &[("parse", 7), ("search", 1)],
    );
    assert!(steps_back(&base, &head).is_empty());
    assert!(steps_back(&Layouts::default(), &head).is_empty());
}

#[test]
fn comments_and_spacing_are_ignored_only_outside_quoted_values() {
    let layout = |sql: &str| layouts(&[("inputs/0001.sql", sql)], &[]);
    let base = layout("CREATE TABLE a(b TEXT DEFAULT 'it''s --  held');");
    let formatted = layout("/* note */ CREATE TABLE a ( b TEXT DEFAULT 'it''s --  held' ); -- why");
    assert!(steps_back(&base, &formatted).is_empty());
    for sql in [
        "CREATE TABLE a(b TEXT DEFAULT 'it''s -- held');",
        "CREATE TABLE a(b TEXT DEFAULT 'it''s --  gone');",
        "CREATE TABLE a(b TEXT DEFAULT 'it''s --  held' NOT NULL);",
    ] {
        assert_eq!(
            steps_back(&base, &layout(sql)),
            ["inputs/0001.sql was edited: add the next numbered file"]
        );
    }
}

const PERSON: &str = "Example <example@example.invalid>";
const MADE: &str = "CREATE TABLE a (b INTEGER);";

/// Commits a tree with the parse group's `rule` and its one SQL file.
fn commit(root: &Path, rule: u64, sql: &str, author: &str) -> String {
    let schema = root.join(SCHEMA);
    std::fs::create_dir_all(schema.join("index/parse")).unwrap();
    std::fs::write(schema.join(RULES), format!(r#"{{"parse": {rule}}}"#)).unwrap();
    std::fs::write(schema.join("index/parse/0001.sql"), sql).unwrap();
    git(root, &["add", "."]).unwrap();
    git(
        root,
        &[
            "-c",
            "user.name=Example",
            "-c",
            "user.email=example@example.invalid",
            "commit",
            "--no-gpg-sign",
            "--allow-empty",
            "--author",
            author,
            "-qm",
            "record parse layout",
        ],
    )
    .unwrap();
    git(root, &["rev-parse", "HEAD"]).unwrap().trim().to_owned()
}

#[test]
fn a_branch_is_checked_as_the_one_change_it_publishes() {
    let edited = "CREATE TABLE a (b INTEGER, c INTEGER);";
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path();
    git(root, &["init", "-q"]).unwrap();
    let base = commit(root, 1, MADE, PERSON);
    let published = commit(root, 1, edited, PERSON);
    // Once published, the commit is its own merge base.
    assert!(check_head(root, Some(&published)).is_err());
    // An edit stays refused behind a later commit, which alone changes nothing.
    commit(root, 1, edited, PERSON);
    check_head(root, None).unwrap();
    assert!(check_head(root, Some(&base)).is_err());
    // A branch that took its edit back publishes none, though its last commit
    // alone is an edit.
    commit(root, 1, MADE, PERSON);
    check_head(root, Some(&base)).unwrap();
    assert!(check_head(root, None).is_err());
}

#[test]
fn a_staging_batch_checks_intermediate_schema_transitions() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path();
    git(root, &["init", "-q"]).unwrap();
    let base = commit(root, 1, MADE, PERSON);
    let queue = format!("Landing queue <{QUEUE_AUTHOR}>");
    let raised = commit(root, 3, MADE, &queue);
    check_staging(root).unwrap();

    let lowered = commit(root, 2, MADE, &queue);
    let final_head = commit(root, 4, MADE, &queue);
    check_transition(root, &base, &final_head).unwrap();
    let error = check_staging(root).unwrap_err();
    assert!(error.contains(&lowered), "{error}");
    assert!(error.contains(&raised), "{error}");
}

#[test]
fn layout_history_contains_group_files_and_archive_steps_but_not_root_artifacts() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    git(root, &["init", "-q"]).unwrap();
    let schema = root.join(SCHEMA);
    for file in ["helper.sql", "inputs/0001.sql", "index/search/files.sql"] {
        let path = schema.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, MADE).unwrap();
    }
    let base = commit(root, 1, MADE, PERSON);
    for file in ["helper.sql", "inputs/0001.sql", "index/search/files.sql"] {
        std::fs::remove_file(schema.join(file)).unwrap();
    }
    let head = commit(root, 1, MADE, PERSON);
    assert_eq!(
        steps_back(
            &layouts_at(root, &base).unwrap(),
            &layouts_at(root, &head).unwrap()
        ),
        [
            "index/search/files.sql was removed",
            "inputs/0001.sql was removed"
        ]
    );
}
